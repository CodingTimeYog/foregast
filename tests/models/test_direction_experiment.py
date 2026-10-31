"""Leakage and scoring tests for scripts/run_direction_experiment.py.

1. The E2 scaler is fit on the fold's training rows only.
2. Every-row perturbation sweep: for each NEW candidate (E2, E3; E4 reuses
   E2's probabilities), perturb an input series
   at each row s of a synthetic panel, rebuild features, re-run the
   walk-forward, and assert that no prediction at an origin before s changes.
3. The dev stage never hands a 2022+ outcome to any model or scorer.
4. Brier, E4 abstention and the selection rule match hand-computed values.
"""

from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd
import pytest

from src.features.engineer import FEATURE_COLS, TARGET_COLS, build_features

_SCRIPTS = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "scripts"))
if _SCRIPTS not in sys.path:
    sys.path.insert(0, _SCRIPTS)

import run_direction_experiment as rde  # noqa: E402
from evaluate_walkforward import walk_forward  # noqa: E402
from src.models.forecaster import add_direction_labels  # noqa: E402


@pytest.fixture
def no_daily(monkeypatch):
    monkeypatch.setattr(
        "src.features.engineer._load_daily_ng_features",
        lambda daily_source="auto": pd.DataFrame(),
    )


def _panel(n_months: int = 72, seed: int = 5) -> dict:
    idx = pd.date_range("2008-01-01", periods=n_months, freq="MS")
    rng = np.random.default_rng(seed)
    return {
        "ng_spot":      pd.Series(3.0    + rng.normal(0, 0.3, n_months).cumsum() * 0.1, index=idx),
        "urea":         pd.Series(400.0  + rng.normal(0, 15,  n_months).cumsum(),       index=idx),
        "dap":          pd.Series(600.0  + rng.normal(0, 10,  n_months).cumsum(),       index=idx),
        "storage_mmcf": pd.Series(2500.0 + rng.normal(0, 80,  n_months).cumsum(),       index=idx),
    }


def _frame(panel: dict) -> pd.DataFrame:
    return add_direction_labels(build_features(panel).dropna(subset=FEATURE_COLS + TARGET_COLS).copy())


def _run(df: pd.DataFrame, name: str, horizon: int, origins: pd.DatetimeIndex) -> np.ndarray:
    outs, _ = walk_forward(df, horizon, origins, rde.candidate_fit_predict(name, horizon))
    key = "dir" if rde.CANDIDATES[name][2] == "regressor" else "prob_up"
    return np.asarray([o[key] for o in outs])


# ── 1. Scaler fit on training rows only ──────────────────────────────────────

def test_e2_scaler_statistics_come_from_training_rows_only(no_daily):
    df = _frame(_panel())
    train_rows, later = df.iloc[:40], df.iloc[40:]
    pipe = rde.fit_e2(train_rows, np.ones(len(train_rows)), horizon=3)
    scaler = pipe.named_steps["scale"]
    np.testing.assert_allclose(scaler.mean_, train_rows[rde.SMALL_FEATURES].mean().values)
    np.testing.assert_allclose(scaler.scale_, train_rows[rde.SMALL_FEATURES].std(ddof=0).values)
    # The scaler has seen none of the later rows: their stats differ.
    assert not np.allclose(scaler.mean_, df[rde.SMALL_FEATURES].mean().values)
    # And predicting a later row does not refit anything.
    before = scaler.mean_.copy()
    pipe.predict_proba(later[rde.SMALL_FEATURES])
    np.testing.assert_array_equal(scaler.mean_, before)


# ── 2. Every-row perturbation sweep ──────────────────────────────────────────

# E0/E1 are the unchanged production models; their inputs are covered by the
# feature leakage sweep and their fold construction by test_walk_forward.py.
# check_sensitivity: E2 is linear, so any input change must move SOME
# prediction; E3's depth-2 trees on ~40 synthetic rows can legitimately be
# flat in a feature, so the sanity check is skipped there.
@pytest.mark.slow
@pytest.mark.parametrize(
    "name,horizon,series,check_sensitivity",
    [
        ("E2", 1, "urea", True), ("E2", 3, "urea", True),
        ("E2", 3, "ng_spot", True), ("E2", 3, "storage_mmcf", True),
        ("E3", 3, "urea", False), ("E3", 3, "ng_spot", False),
    ],
)
def test_candidate_predictions_never_use_future_rows(no_daily, name, horizon, series, check_sensitivity):
    panel = _panel()
    df = _frame(panel)
    origins = df.index[-4:]
    base = _run(df, name, horizon, origins)

    changed_somewhere = False
    for s in range(len(panel[series])):
        pert = {k: v.copy() for k, v in panel.items()}
        pert[series].iloc[s] += 1e3 if series != "ng_spot" else 50.0
        got = _run(_frame(pert), name, horizon, origins)
        before = np.asarray(origins < panel[series].index[s])
        np.testing.assert_array_equal(
            got[before], base[before],
            err_msg=f"leak: {name} prediction at an origin before row {s} changed when "
                    f"{series} at that row was perturbed (h={horizon})",
        )
        changed_somewhere |= not np.array_equal(got, base)
    if check_sensitivity:
        assert changed_somewhere, "sanity: the perturbation never changed any prediction"


# ── 3. Dev stage never sees a 2022+ outcome ──────────────────────────────────

def _long_frame() -> pd.DataFrame:
    idx = pd.date_range("2013-01-01", "2023-06-01", freq="MS")
    rng = np.random.default_rng(2)
    urea = pd.Series(400 + rng.normal(0, 20, len(idx)).cumsum(), index=idx)
    df = pd.DataFrame(rng.normal(size=(len(idx), len(FEATURE_COLS))), index=idx, columns=FEATURE_COLS)
    df["urea"] = urea
    for h in (1, 2, 3):
        df[f"target_urea_t{h}"] = urea.shift(-h)
    return add_direction_labels(df.dropna())


@pytest.mark.parametrize("horizon", [1, 2, 3])
def test_dev_frame_drops_every_2022_outcome_and_is_blind_to_it(horizon):
    df = _long_frame()
    df_dev, origins = rde.dev_frame(df, horizon)
    assert (df_dev.index + pd.DateOffset(months=horizon)).max() < pd.Timestamp("2022-01-01")
    assert origins.min() == pd.Timestamp("2015-01-01")
    assert origins.max() == pd.Timestamp("2021-12-01") - pd.DateOffset(months=horizon)

    pert = df.copy()
    late = (pert.index + pd.DateOffset(months=horizon)) >= pd.Timestamp("2022-01-01")
    pert.loc[late, :] = pert.loc[late, :] * -7.0           # rewrite every row with a 2022+ target
    df_dev2, origins2 = rde.dev_frame(pert, horizon)
    pd.testing.assert_frame_equal(df_dev, df_dev2)
    assert origins.equals(origins2)


def test_run_dev_never_passes_2022_data_to_any_model(monkeypatch):
    seen = []

    def _fake_fit(train_rows, w, horizon):
        seen.append(train_rows.index.max() + pd.DateOffset(months=horizon))

        class _M:
            def predict(self, X):
                return np.zeros(len(X))

            def predict_proba(self, X):
                seen.append(X.index.max() + pd.DateOffset(months=horizon))
                return np.tile([0.4, 0.6], (len(X), 1))
        return _M()

    monkeypatch.setattr(rde, "CANDIDATES", {
        "E0": (_fake_fit, FEATURE_COLS, "regressor"),
        "E1": (_fake_fit, FEATURE_COLS, "classifier"),
        "E2": (_fake_fit, FEATURE_COLS, "classifier"),
        "E3": (_fake_fit, FEATURE_COLS, "classifier"),
    })
    rde.run_dev(_long_frame(), horizon=3)
    assert seen and max(seen) < pd.Timestamp("2022-01-01")


# ── 4. Scoring + selection arithmetic ────────────────────────────────────────

def test_brier_score_hand_computed_and_skips_ties():
    p = np.array([0.9, 0.2, 0.5, 0.7])
    actual = np.array([1.0, -1.0, 0.0, -1.0])
    # (0.1^2 + 0.2^2 + 0.7^2) / 3
    assert rde.brier_score(p, actual) == pytest.approx((0.01 + 0.04 + 0.49) / 3)


def test_score_horizon_e4_abstention_and_selection_fallback():
    actual = np.array([1.0, -1.0, 1.0, -1.0, 1.0, -1.0])
    e2p = np.array([0.9, 0.55, 0.45, 0.2, 0.62, 0.7])        # |p-0.5| < 0.1 at idx 1, 2
    dirs = {
        "E0": np.ones(6), "E1": np.ones(6),
        "E2": np.where(e2p > 0.5, 1.0, -1.0), "E3": -np.ones(6),
        "persistence": actual.copy(), "majority": np.ones(6),
    }
    probs = {"E1": np.full(6, 0.6), "E2": e2p, "E3": np.full(6, 0.4)}
    r = rde.score_horizon(actual, dirs, probs, horizon=1)

    e4 = r["E4"]
    assert e4["abstention_rate"] == pytest.approx(2 / 6) and e4["n_acted"] == 4
    # acted on idx 0 (up, right), 3 (down, right), 4 (up, right), 5 (up, wrong)
    assert e4["acc_on_acted"] == pytest.approx(3 / 4)
    assert r["methods"]["E2"]["brier"] == pytest.approx(np.mean((e2p - (actual > 0)) ** 2))
    # Persistence is perfect here, so nothing beats it: protocol falls back to persistence.
    assert rde.select(r) == {"selected": "persistence", "cleared_bar": []}


def test_select_picks_lowest_brier_among_candidates_that_clear_the_bar():
    def m(lo, brier):
        return {"diff_vs_persistence_ci95": [lo, lo + 0.2], "brier": brier}
    scores = {"methods": {"E1": m(0.01, 0.24), "E2": m(-0.05, 0.20), "E3": m(0.02, 0.22)}}
    # E2 has the lowest Brier but does not clear the bar; E3 is the best that does.
    assert rde.select(scores) == {"selected": "E3", "cleared_bar": ["E1", "E3"]}


# ── 5. Final stage: window, shock exclusion, selected model only ─────────────

def _frame_to_2026() -> pd.DataFrame:
    idx = pd.date_range("2013-01-01", "2026-06-01", freq="MS")
    rng = np.random.default_rng(4)
    urea = pd.Series(400 + rng.normal(0, 20, len(idx)).cumsum(), index=idx)
    df = pd.DataFrame(rng.normal(size=(len(idx), len(FEATURE_COLS))), index=idx, columns=FEATURE_COLS)
    df["urea"] = urea
    for h in (1, 2, 3):
        df[f"target_urea_t{h}"] = urea.shift(-h)
    return add_direction_labels(df.dropna())


@pytest.mark.parametrize("horizon", [1, 2, 3])
def test_final_frame_is_2022_to_last_preshock_origin(horizon):
    df_final, origins = rde.final_frame(_frame_to_2026(), horizon)
    assert origins.min() == pd.Timestamp("2022-01-01")
    assert origins.max() == pd.Timestamp("2025-12-01") - pd.DateOffset(months=horizon)
    assert (df_final.index + pd.DateOffset(months=horizon)).max() < pd.Timestamp("2026-01-01")


@pytest.mark.parametrize("selected", ["E2", "persistence"])
def test_run_final_fits_only_the_selected_model_on_past_targets(monkeypatch, selected):
    fitted = []

    def _recording_fit(name):
        def _fit(train_rows, w, horizon):
            fitted.append((name, train_rows.index.max() + pd.DateOffset(months=horizon)))

            class _M:
                def predict_proba(self, X):
                    return np.tile([0.3, 0.7], (len(X), 1))
            return _M()
        return _fit

    monkeypatch.setattr(rde, "CANDIDATES", {
        n: (_recording_fit(n), FEATURE_COLS, "classifier") for n in ("E0", "E1", "E2", "E3")
    })
    r = rde.run_final(_frame_to_2026(), horizon=2, selected=selected)

    assert {name for name, _ in fitted} == ({"E2"} if selected == "E2" else set())
    assert all(t < pd.Timestamp("2026-01-01") for _, t in fitted)
    assert r["selected"] == selected and r["origins"][0] == "2022-01"
    assert set(r["methods"]) >= {"persistence", "majority", "coin_flip"}
    if selected == "E2":
        assert "brier" in r["methods"]["E2"]
        assert set(r["diffs"]) == {"E2_minus_persistence", "E2_minus_majority"}
    else:
        assert set(r["diffs"]) == {"persistence_minus_majority"}
