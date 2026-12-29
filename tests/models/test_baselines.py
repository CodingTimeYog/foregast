"""Directional baselines + block bootstrap.

The leakage tests use the same perturbation idea as
tests/features/test_engineer_leakage.py, but stronger: instead of perturbing
only the last row, they perturb EVERY row s in turn and assert that no
prediction at an origin t < s changes.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.features.engineer import build_features
from src.models.baselines import (
    actual_direction,
    block_bootstrap_indices,
    direction_accuracy_report,
    directional_hits,
    majority_direction,
    persistence_direction,
)
from src.models.forecaster import HOLDOUT_START, _directional_accuracy


def _origins_with_lookback(urea: pd.Series, h: int) -> pd.DatetimeIndex:
    return urea.index[h:]


# ── Persistence: forward-looking-dependence checks ───────────────────────────

@pytest.mark.parametrize("horizon", [1, 2, 3])
@pytest.mark.parametrize("bump", [-1e6, 1e6])
def test_persistence_never_uses_future_rows(synthetic_panel, horizon, bump):
    """Perturb urea at each row s; predictions at every origin t < s must be
    unchanged. Two signs of bump, so any dependence would flip some sign."""
    urea = synthetic_panel["urea"]
    origins = _origins_with_lookback(urea, horizon)
    baseline = persistence_direction(urea, origins, lookback_months=horizon)

    for s in range(len(urea)):
        pert = urea.copy()
        pert.iloc[s] += bump
        got = persistence_direction(pert, origins, lookback_months=horizon)
        before = np.asarray(origins < urea.index[s])
        assert (got[before] == baseline[before]).all(), (
            f"leak: persistence at an origin before {urea.index[s].date()} changed "
            f"when urea at that later row was perturbed (horizon={horizon})"
        )


@pytest.mark.parametrize("horizon", [1, 2, 3])
def test_persistence_does_depend_on_t_and_t_minus_h(synthetic_panel, horizon):
    """Sanity check that the sweep above can fail: the prediction at t must
    react to urea at t and at t-h, the only two inputs it is allowed."""
    urea = synthetic_panel["urea"]
    t = urea.index[20]
    origins = pd.DatetimeIndex([t])
    base = persistence_direction(urea, origins, lookback_months=horizon)[0]
    assert base != 0

    for row in (t, t - pd.DateOffset(months=horizon)):
        pert = urea.copy()
        # Push this row far enough to flip the sign of urea[t] - urea[t-h].
        pert.loc[row] += (-1e6 if (row == t) == (base > 0) else 1e6)
        assert persistence_direction(pert, origins, lookback_months=horizon)[0] == -base


@pytest.mark.parametrize("horizon", [1, 2, 3])
def test_persistence_equals_sign_of_urea_momentum_feature(monkeypatch, synthetic_panel, horizon):
    """At h=3 persistence is sign(urea_mom_3m), a feature already covered by
    the engineer leakage sweep; check the general case against pct_change."""
    monkeypatch.setattr(
        "src.features.engineer._load_daily_ng_features",
        lambda daily_source="auto": pd.DataFrame(),
    )
    df = build_features(synthetic_panel)
    origins = df.index[horizon:]
    got = persistence_direction(df["urea"], origins, lookback_months=horizon)
    expected = np.sign(df["urea"].pct_change(horizon).loc[origins].to_numpy())
    np.testing.assert_array_equal(got, expected)
    if horizon == 3:
        np.testing.assert_array_equal(got, np.sign(df.loc[origins, "urea_mom_3m"].to_numpy()))


def test_persistence_raises_when_lookback_is_missing(synthetic_panel):
    urea = synthetic_panel["urea"]
    with pytest.raises(ValueError, match="t-3"):
        persistence_direction(urea, urea.index[:5], lookback_months=3)


def test_persistence_uses_calendar_months_not_row_positions():
    """A dropped row must not shift which past month t is compared against."""
    idx = pd.date_range("2020-01-01", periods=6, freq="MS")
    urea = pd.Series([10.0, 1.0, 3.0, 4.0, 5.0, 2.0], index=idx).drop(idx[3])   # April missing
    # June (2.0) vs March (3.0) is down; a positional shift(3) would pair June
    # with February (1.0) and call it up.
    got = persistence_direction(urea, pd.DatetimeIndex(["2020-06-01"]), lookback_months=3)
    np.testing.assert_array_equal(got, [-1.0])


# ── Majority: training pool only ─────────────────────────────────────────────

def test_majority_is_computed_from_training_pool_not_holdout():
    """Training pool mostly down, holdout mostly up: the baseline must say
    down, and rewriting every holdout outcome must not change it."""
    idx = pd.date_range("2015-01-01", "2024-12-01", freq="MS")
    horizon = 3
    rng = np.random.default_rng(1)
    prev = pd.Series(500.0, index=idx)
    train_mask = np.asarray(idx + pd.DateOffset(months=horizon) < pd.Timestamp(HOLDOUT_START))
    move = np.where(train_mask, rng.choice([-1.0, -1.0, 1.0], len(idx)), 1.0)
    target = prev + 10 * move

    call = majority_direction(target[train_mask].values, prev[train_mask].values)
    assert call == -1

    flipped = target.copy()
    flipped[~train_mask] = prev[~train_mask] - 10
    assert majority_direction(flipped[train_mask].values, prev[train_mask].values) == call


def test_majority_ignores_zero_changes_and_breaks_ties_up():
    assert majority_direction([1, 1, 1, 2, 0], [1, 1, 1, 1, 1]) == 1     # 1 up, 1 down, 3 ties
    assert majority_direction([0, 0, 2], [1, 1, 1]) == -1
    with pytest.raises(ValueError):
        majority_direction([1, 1], [1, 1])


# ── Scoring: same rule as the model's dir_acc ────────────────────────────────

def test_directional_hits_matches_model_dir_acc_including_ties():
    rng = np.random.default_rng(3)
    y_prev = np.round(rng.normal(500, 5, 200))
    y_true = y_prev + rng.integers(-2, 3, 200)          # plenty of exact ties
    y_pred = y_prev + rng.integers(-2, 3, 200)
    hits = directional_hits(actual_direction(y_true, y_prev), np.sign(y_pred - y_prev))
    assert hits.mean() == pytest.approx(_directional_accuracy(y_true, y_pred, y_prev))


def test_zero_prediction_counts_as_miss_and_zero_actual_is_dropped():
    actual = np.array([1.0, -1.0, 0.0, 1.0])
    pred   = np.array([0.0, -1.0, 1.0, 1.0])
    np.testing.assert_array_equal(directional_hits(actual, pred), [False, True, True])


# ── Block bootstrap ──────────────────────────────────────────────────────────

def test_block_indices_shape_range_and_contiguous_blocks():
    idx = block_bootstrap_indices(n=10, block_len=3, n_resamples=50, seed=0)
    assert idx.shape == (50, 10)
    assert idx.min() >= 0 and idx.max() <= 9
    for row in idx:
        for b in range(0, 9, 3):                    # full blocks at 0-2, 3-5, 6-8
            assert row[b + 1] == row[b] + 1 and row[b + 2] == row[b] + 2


def test_block_indices_are_seeded():
    a = block_bootstrap_indices(45, 3, 2000, seed=42)
    np.testing.assert_array_equal(a, block_bootstrap_indices(45, 3, 2000, seed=42))
    assert not np.array_equal(a, block_bootstrap_indices(45, 3, 2000, seed=43))


@pytest.mark.parametrize("block_len", [0, 11])
def test_block_indices_reject_bad_block_len(block_len):
    with pytest.raises(ValueError):
        block_bootstrap_indices(10, block_len, 5, seed=0)


def _report(actual, preds, **kw):
    return direction_accuracy_report(
        actual, preds, reference="model", block_len=kw.pop("block_len", 3), seed=42, **kw
    )


def test_report_point_estimates_ci_and_paired_diffs():
    rng = np.random.default_rng(7)
    actual = rng.choice([-1.0, 1.0], 45)
    model = np.where(rng.random(45) < 0.7, actual, -actual)
    rep = _report(actual, {"model": model, "same": model.copy(), "always_up": np.ones(45)})

    assert rep["n"] == 45 and rep["n_effective_windows"] == 15
    assert rep["up_rate"] == pytest.approx(np.mean(actual > 0))
    m = rep["methods"]["model"]
    assert m["acc"] == pytest.approx(np.mean(model == actual))
    assert m["ci95_lo"] <= m["acc"] <= m["ci95_hi"]
    # Identical predictions on shared indices -> the paired diff is exactly 0.
    assert rep["diffs"]["same"] == {"diff": 0.0, "ci95_lo": 0.0, "ci95_hi": 0.0}
    assert rep["methods"]["always_up"]["acc"] == pytest.approx(rep["up_rate"])
    assert "model" not in rep["diffs"]


def test_report_constant_hits_give_degenerate_interval():
    actual = np.ones(30)
    rep = _report(actual, {"model": actual.copy()})
    assert rep["methods"]["model"] == {"acc": 1.0, "ci95_lo": 1.0, "ci95_hi": 1.0}


def test_report_drops_zero_actuals_for_every_method():
    actual = np.array([1.0, 0.0, -1.0, 1.0, 0.0, -1.0])
    rep = _report(actual, {"model": np.ones(6), "base": -np.ones(6)}, block_len=2)
    assert rep["n"] == 4
    assert rep["methods"]["model"]["acc"] == 0.5 and rep["methods"]["base"]["acc"] == 0.5
