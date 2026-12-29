"""Leakage and rule tests for scripts/run_experiment_v2.py (protocol v2).

1. B2 / B3 helpers match hand-computed values.
2. Every-row perturbation sweep over all four bands (B0-B3), with a fake
   mean-of-targets regressor so each band depends only on its fold's rows.
3. Every-row perturbation sweep for the new-feature direction models: each
   new raw input series perturbed at every row, features rebuilt, walk-forward
   re-run; no prediction at an earlier origin may change.
4. The dev runners never hand a 2022+ outcome to anything.
5. The band selection rule.
"""

from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd
import pytest
import xgboost

from src.features.engineer import FEATURE_COLS, TARGET_COLS, build_features
from src.features.extra import PINKSHEET_EXTRA, build_extra_features
from src.models.bands import conformal_halfwidth, recentred_naive_band
from src.models.forecaster import add_direction_labels

_SCRIPTS = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "scripts"))
if _SCRIPTS not in sys.path:
    sys.path.insert(0, _SCRIPTS)

import run_experiment_v2 as v2  # noqa: E402
from evaluate_walkforward import walk_forward  # noqa: E402


# ── 1. Hand-computed helpers ─────────────────────────────────────────────────

def test_recentred_naive_band_keeps_log_shape_around_center():
    tu = np.full(5, 100.0)
    tt = 100.0 * np.exp([-0.2, -0.1, 0.0, 0.1, 0.3])
    q10, q50, q90 = np.quantile([-0.2, -0.1, 0.0, 0.1, 0.3], [0.1, 0.5, 0.9])
    lo, hi = recentred_naive_band(tu, tt, center=500.0)
    assert lo == pytest.approx(500.0 * np.exp(q10 - q50))
    assert hi == pytest.approx(500.0 * np.exp(q90 - q50))


def test_conformal_halfwidth_is_the_ceil_rank_abs_residual_and_covers_80pct():
    r = np.array([-5.0, 1.0, 2.0, -3.0, 4.0, 10.0, -7.0, 6.0, 8.0])     # n = 9
    # ceil(0.8 * 10) = 8th smallest |r| among 1,2,3,4,5,6,7,8,10 -> 8
    assert conformal_halfwidth(r) == 8.0
    assert np.mean(np.abs(r) <= conformal_halfwidth(r)) >= 0.8


# ── 2. Band sweep (B0-B3) ────────────────────────────────────────────────────

class _MeanRegressor:
    def __init__(self, **_p) -> None:
        pass

    def fit(self, X, y, sample_weight=None, eval_set=None, verbose=None):
        self._m = float(np.mean(y))
        return self

    def predict(self, X):
        return np.full(len(X), self._m)


def _band_frame(urea: pd.Series) -> pd.DataFrame:
    rng = np.random.default_rng(1)
    df = pd.DataFrame(rng.normal(size=(len(urea), len(FEATURE_COLS))), index=urea.index, columns=FEATURE_COLS)
    df["urea"] = urea
    for h in (1, 2, 3):
        df[f"target_urea_t{h}"] = urea.shift(-h)
    return df


def _all_bands(urea: pd.Series, horizon: int, origins) -> np.ndarray:
    df = _band_frame(urea)
    df = df[df[f"target_urea_t{horizon}"].notna()]
    outs, _ = walk_forward(df, horizon, origins, v2.band_fit_predict(horizon))
    return np.asarray([[o[b][i] for b in v2.BAND_IDS for i in (0, 1)] for o in outs])


@pytest.mark.slow
@pytest.mark.parametrize("horizon", [1, 3])
def test_all_bands_never_use_future_rows(monkeypatch, horizon):
    monkeypatch.setattr(xgboost, "XGBRegressor", _MeanRegressor)
    idx = pd.date_range("2010-01-01", periods=48, freq="MS")
    urea = pd.Series(400 + np.random.default_rng(3).normal(0, 20, len(idx)).cumsum(), index=idx)
    origins = idx[-horizon - 6:-horizon]
    base = _all_bands(urea, horizon, origins)
    changed = False
    for s in range(len(urea)):
        pert = urea.copy()
        pert.iloc[s] *= 1.5
        got = _all_bands(pert, horizon, origins)
        before = np.asarray(origins < idx[s])
        np.testing.assert_array_equal(got[before], base[before],
                                      err_msg=f"leak: a band before {idx[s].date()} changed")
        changed |= not np.array_equal(got, base)
    assert changed


# ── 3. New-feature direction models sweep ────────────────────────────────────

def _panel_and_extra(n: int = 72, seed: int = 5):
    idx = pd.date_range("2008-01-01", periods=n, freq="MS")
    rng = np.random.default_rng(seed)
    panel = {
        "ng_spot":      pd.Series(3.0    + np.abs(rng.normal(0, 0.3, n).cumsum() * 0.1), index=idx),
        "urea":         pd.Series(400.0  + rng.normal(0, 15, n).cumsum(),                index=idx),
        "dap":          pd.Series(600.0  + rng.normal(0, 10, n).cumsum(),                index=idx),
        "storage_mmcf": pd.Series(2500.0 + rng.normal(0, 80, n).cumsum(),                index=idx),
    }
    extra = {
        name: pd.Series(base + np.abs(rng.normal(0, base * 0.05, n).cumsum()), index=idx)
        for name, base in zip(PINKSHEET_EXTRA.values(), (8.0, 3.0, 180.0, 220.0, 500.0))
    }
    return panel, extra


def _frame(panel, extra) -> pd.DataFrame:
    df = add_direction_labels(build_features(panel).dropna(subset=FEATURE_COLS + TARGET_COLS).copy())
    return df.join(build_extra_features(extra), how="left").dropna(subset=v2.NEW_FEATURE_COLS)


def _probs(df: pd.DataFrame, name: str, horizon: int, origins) -> np.ndarray:
    outs, _ = walk_forward(df, horizon, origins, v2.candidate_fit_predict(name, horizon))
    return np.asarray([o["prob_up"] for o in outs])


@pytest.mark.slow
@pytest.mark.parametrize(
    "name,series",
    [("E2N", s) for s in PINKSHEET_EXTRA.values()] + [("E1N", "eu_ng")],
)
def test_new_feature_models_never_use_future_rows(monkeypatch, name, series):
    monkeypatch.setattr("src.features.engineer._load_daily_ng_features", lambda daily_source="auto": pd.DataFrame())
    panel, extra = _panel_and_extra()
    df = _frame(panel, extra)
    origins = df.index[-4:]
    base = _probs(df, name, 3, origins)
    changed = False
    for s in range(len(extra[series])):
        pert = {k: v.copy() for k, v in extra.items()}
        pert[series].iloc[s] *= 1.7
        got = _probs(_frame(panel, pert), name, 3, origins)
        before = np.asarray(origins < extra[series].index[s])
        np.testing.assert_array_equal(got[before], base[before],
                                      err_msg=f"leak: {name} before row {s} moved with {series}")
        changed |= not np.array_equal(got, base)
    if name == "E2N":                       # linear: any input change must move something
        assert changed


# ── 4. Dev runners never see 2022+ ───────────────────────────────────────────

def _long_frame() -> pd.DataFrame:
    idx = pd.date_range("2012-01-01", "2023-06-01", freq="MS")
    rng = np.random.default_rng(2)
    urea = pd.Series(400 + rng.normal(0, 20, len(idx)).cumsum(), index=idx)
    cols = FEATURE_COLS + v2.NEW_FEATURE_COLS
    df = pd.DataFrame(rng.normal(size=(len(idx), len(cols))), index=idx, columns=cols)
    df["urea"] = urea
    for h in (1, 2, 3):
        df[f"target_urea_t{h}"] = urea.shift(-h)
    return add_direction_labels(df.dropna())


def test_band_runner_never_sees_2022(monkeypatch):
    seen = []

    def _rec(horizon):
        def fp(train_rows, row, w):
            seen.append(train_rows.index.max() + pd.DateOffset(months=horizon))
            seen.append(row.index[0] + pd.DateOffset(months=horizon))
            u = float(row["urea"].iloc[0])
            return {b: (u - 10, u + 10) for b in v2.BAND_IDS}
        return fp

    monkeypatch.setattr(v2, "band_fit_predict", _rec)
    r = v2.run_bands_dev(_long_frame(), horizon=2)
    assert max(seen) < pd.Timestamp("2022-01-01") and r["origins"] == ["2015-01", "2021-10"]


def test_direction_runner_never_sees_2022(monkeypatch):
    seen = []

    def _fake(train_rows, w, horizon):
        seen.append(train_rows.index.max() + pd.DateOffset(months=horizon))

        class _M:
            def predict_proba(self, X):
                seen.append(X.index.max() + pd.DateOffset(months=horizon))
                return np.tile([0.4, 0.6], (len(X), 1))
        return _M()

    monkeypatch.setattr(v2, "CANDIDATES", {k: (_fake, cols) for k, (_, cols) in v2.CANDIDATES.items()})
    v2.run_direction_dev(_long_frame(), horizon=3)
    assert seen and max(seen) < pd.Timestamp("2022-01-01")


# ── 5. Band selection rule ───────────────────────────────────────────────────

def _res(ci_hi_by_band_and_h: dict, is_by_band: dict) -> dict:
    return {
        f"t{h}": {"bands": {b: {"is_diff_vs_B0_ci95": [-99.0, ci_hi_by_band_and_h[b][h]],
                                 "interval_score": is_by_band[b]} for b in ("B1", "B2", "B3")}}
        for h in (2, 3)
    }


def test_band_must_beat_b0_at_both_t2_and_t3():
    r = _res({"B1": {2: -1.0, 3: +1.0}, "B2": {2: +2.0, 3: -1.0}, "B3": {2: +0.5, 3: +0.5}},
             {"B1": 100, "B2": 90, "B3": 80})
    assert v2.select_band(r) == {"selected": "B0", "qualified": []}


def test_band_selection_picks_lowest_mean_score_among_qualifiers():
    r = _res({"B1": {2: -1.0, 3: -1.0}, "B2": {2: -0.1, 3: -2.0}, "B3": {2: +1.0, 3: -5.0}},
             {"B1": 120, "B2": 110, "B3": 50})
    assert v2.select_band(r) == {"selected": "B2", "qualified": ["B1", "B2"]}
