"""Prediction-band baselines, scoring, and leakage.

1. naive_band and interval_score match hand-computed values.
2. Every-row perturbation sweep over BOTH bands as evaluate_walkforward.py
   builds them (model band = point + Monte Carlo over the fold's CV
   residuals; naive band = urea[t] x the fold's log-change quantiles):
   perturbing urea at row s must not change any band at an origin before s.
   XGBoost is replaced by a mean-of-training-targets fake, so a band depends
   on exactly the rows its fold was given and the sweep stays fast.
3. The dev band evaluation never hands a 2022+ outcome to anything.
"""

from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd
import pytest

from src.features.engineer import FEATURE_COLS
from src.models.bands import covered, interval_score, naive_band

_SCRIPTS = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "scripts"))
if _SCRIPTS not in sys.path:
    sys.path.insert(0, _SCRIPTS)

import evaluate_walkforward as wf  # noqa: E402
import src.models.forecaster as forecaster  # noqa: E402


# ── 1. Hand-computed values ──────────────────────────────────────────────────

def test_naive_band_scales_training_log_change_quantiles():
    train_urea = np.full(5, 100.0)
    train_target = 100.0 * np.exp([-0.2, -0.1, 0.0, 0.1, 0.2])
    lo, hi = naive_band(train_urea, train_target, urea_t=300.0, alpha=0.2)
    q_lo, q_hi = np.quantile([-0.2, -0.1, 0.0, 0.1, 0.2], [0.1, 0.9])     # -0.16, +0.16
    assert lo == pytest.approx(300.0 * np.exp(q_lo))
    assert hi == pytest.approx(300.0 * np.exp(q_hi))


def test_interval_score_width_plus_scaled_miss_penalty():
    lo, hi = np.array([90.0, 90.0, 90.0]), np.array([110.0, 110.0, 110.0])
    y = np.array([100.0, 80.0, 115.0])                 # inside, 10 below, 5 above
    np.testing.assert_allclose(interval_score(lo, hi, y, alpha=0.2), [20.0, 20 + 10 * 10, 20 + 10 * 5])
    np.testing.assert_array_equal(covered(lo, hi, y), [True, False, False])


def test_score_bands_identical_bands_give_zero_paired_diff():
    rng = np.random.default_rng(0)
    y = 400 + rng.normal(0, 30, 40)
    lo, hi = y - 20 + rng.normal(0, 15, 40), y + 20 + rng.normal(0, 15, 40)
    r = wf.score_bands(y, {"model": (lo, hi), "naive": (lo.copy(), hi.copy())}, horizon=3)
    assert r["interval_score_diff_model_minus_naive"] == {"diff": 0.0, "ci95": [0.0, 0.0]}
    b = r["bands"]["model"]
    assert b["coverage"] == pytest.approx(covered(lo, hi, y).mean())
    assert b["interval_score"] == pytest.approx(interval_score(lo, hi, y).mean())
    assert b["coverage_ci95"][0] <= b["coverage"] <= b["coverage_ci95"][1]


# ── 2. Every-row perturbation sweep over both bands ──────────────────────────

class _MeanRegressor:
    def __init__(self, **_p) -> None:
        pass

    def fit(self, X, y, sample_weight=None, eval_set=None, verbose=None):
        self._m = float(np.mean(y))
        return self

    def predict(self, X):
        return np.full(len(X), self._m)


@pytest.fixture
def fake_regressor(monkeypatch):
    monkeypatch.setattr(wf.xgb, "XGBRegressor", _MeanRegressor)
    monkeypatch.setattr(forecaster.xgb, "XGBRegressor", _MeanRegressor)


def _frame(urea: pd.Series) -> pd.DataFrame:
    rng = np.random.default_rng(1)
    df = pd.DataFrame(rng.normal(size=(len(urea), len(FEATURE_COLS))), index=urea.index, columns=FEATURE_COLS)
    df["urea"] = urea
    for h in (1, 2, 3):
        df[f"target_urea_t{h}"] = urea.shift(-h)
    return df


def _bands(urea: pd.Series, horizon: int, origins: pd.DatetimeIndex) -> np.ndarray:
    df = _frame(urea)
    df = df[df[f"target_urea_t{horizon}"].notna()]
    outs, _ = wf.walk_forward(df, horizon, origins, wf._band_fit_predict(horizon))
    return np.asarray([[o["model_lo"], o["model_hi"], o["naive_lo"], o["naive_hi"]] for o in outs])


@pytest.mark.slow
@pytest.mark.parametrize("horizon", [1, 3])
def test_bands_never_use_future_rows(fake_regressor, horizon):
    idx = pd.date_range("2010-01-01", periods=48, freq="MS")
    urea = pd.Series(400 + np.random.default_rng(3).normal(0, 20, len(idx)).cumsum(), index=idx)
    origins = idx[-horizon - 6:-horizon]
    base = _bands(urea, horizon, origins)

    changed_at_origin = False
    for s in range(len(urea)):
        pert = urea.copy()
        pert.iloc[s] *= 1.5
        got = _bands(pert, horizon, origins)
        before = np.asarray(origins < idx[s])
        np.testing.assert_array_equal(
            got[before], base[before],
            err_msg=f"leak: a band at an origin before {idx[s].date()} changed when urea there moved",
        )
        if idx[s] in origins:
            changed_at_origin |= not np.array_equal(got[origins == idx[s]], base[origins == idx[s]])
    assert changed_at_origin, "sanity: moving urea[t] should move the bands at origin t"


# ── 3. Dev band evaluation never sees a 2022+ outcome ────────────────────────

def test_evaluate_bands_dev_drops_2022_outcomes(monkeypatch):
    seen = []

    def _recording(horizon):
        def fp(train_rows, row, w):
            seen.append(train_rows.index.max() + pd.DateOffset(months=horizon))
            seen.append(row.index[0] + pd.DateOffset(months=horizon))
            u = float(row["urea"].iloc[0])
            return {"model_lo": u - 10, "model_hi": u + 10, "naive_lo": u - 20, "naive_hi": u + 20}
        return fp

    monkeypatch.setattr(wf, "_band_fit_predict", _recording)
    idx = pd.date_range("2012-01-01", "2023-06-01", freq="MS")
    urea = pd.Series(400 + np.random.default_rng(5).normal(0, 20, len(idx)).cumsum(), index=idx)
    df = _frame(urea).dropna()
    r = wf.evaluate_bands_dev(df, horizon=3)
    assert max(seen) < pd.Timestamp("2022-01-01")
    assert r["origins"] == ["2015-01", "2021-09"]
