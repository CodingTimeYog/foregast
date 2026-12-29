"""Walk-forward evaluation leakage tests (scripts/evaluate_walkforward.py).

XGBoost is replaced by fakes that record what each fold was trained on and
predict the mean of their training targets, so a prediction is a direct
function of the fold's training data. That makes two checks possible:
  1. structural: every fold trains only on rows whose target month is
     strictly before the origin, and predicts exactly the origin row;
  2. perturbation: changing any target that is not yet known at origin t
     never changes the prediction (or majority call) at t.
"""

from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd
import pytest

from src.features.engineer import FEATURE_COLS

_SCRIPTS = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "scripts"))
if _SCRIPTS not in sys.path:
    sys.path.insert(0, _SCRIPTS)

import evaluate_walkforward as wf  # noqa: E402


class _FakeModel:
    fits: list[dict] = []

    def __init__(self, **_params) -> None:
        pass

    def fit(self, X, y, sample_weight=None):
        self._mean = float(np.mean(y))
        _FakeModel.fits.append({"index": X.index, "weights": np.asarray(sample_weight)})
        return self

    def predict(self, X):
        return np.full(len(X), self._mean)

    def predict_proba(self, X):
        p = min(max(self._mean, 0.0), 1.0)
        return np.tile([1 - p, p], (len(X), 1))


@pytest.fixture
def fake_xgb(monkeypatch):
    _FakeModel.fits = []
    monkeypatch.setattr(wf.xgb, "XGBRegressor", _FakeModel)
    monkeypatch.setattr(wf.xgb, "XGBClassifier", _FakeModel)
    monkeypatch.setattr(wf, "WF_EVAL_START", "2015-01-01")
    return _FakeModel


def _df_train(horizon: int, seed: int = 0) -> tuple[pd.DataFrame, pd.Series]:
    idx = pd.date_range("2010-01-01", "2016-12-01", freq="MS")
    rng = np.random.default_rng(seed)
    urea = pd.Series(400 + rng.normal(0, 20, len(idx)).cumsum(), index=idx)
    df = pd.DataFrame(rng.normal(size=(len(idx), len(FEATURE_COLS))), index=idx, columns=FEATURE_COLS)
    df["urea"] = urea
    for h in (1, 2, 3):
        df[f"target_urea_t{h}"] = urea.shift(-h)
        df[f"dir_t{h}"] = (df[f"target_urea_t{h}"] > urea).astype(int)
    return df.dropna(), urea


@pytest.mark.parametrize("horizon", [1, 2, 3])
def test_every_fold_trains_only_on_targets_known_before_origin(fake_xgb, horizon):
    df, urea = _df_train(horizon)
    wf.walk_forward_eval(df, urea, horizon, pd.Timestamp("2030-01-01"))

    origins = df.index[df.index >= pd.Timestamp("2015-01-01")]
    reg_fits = fake_xgb.fits[0::2]                    # regressor, classifier alternate
    assert len(reg_fits) == len(origins)
    for origin, fit in zip(origins, reg_fits):
        last_target = fit["index"].max() + pd.DateOffset(months=horizon)
        assert last_target < origin, (
            f"fold for origin {origin.date()} trained on a row whose target "
            f"month {last_target.date()} is not before the origin (h={horizon})"
        )
        # Expanding window: the fold is the full purged prefix, nothing skipped.
        expected = df.index[df.index + pd.DateOffset(months=horizon) < origin]
        assert fit["index"].equals(expected)
        assert fit["weights"][0] == 1.0 and fit["weights"][-1] == pytest.approx(1.5)


@pytest.mark.parametrize("horizon", [1, 2, 3])
def test_walk_forward_predictions_ignore_targets_unknown_at_origin(fake_xgb, monkeypatch, horizon):
    """Perturb every target whose month is on/after a cutoff origin T. Any
    prediction or majority call at an origin <= T must be unchanged."""
    captured = {}
    real = wf._holdout_metrics

    def _spy(**kw):
        captured[kw["suffix"]] = kw
        return real(**kw)

    monkeypatch.setattr(wf, "_holdout_metrics", _spy)

    df, urea = _df_train(horizon)
    cutoff = pd.Timestamp("2016-01-01")
    wf.walk_forward_eval(df, urea, horizon, pd.Timestamp("2030-01-01"))
    base = captured["_wf"]

    pert = df.copy()
    unknown = (pert.index + pd.DateOffset(months=horizon)) >= cutoff
    col = f"target_urea_t{horizon}"
    pert.loc[unknown, col] = pert.loc[unknown, col] - 1e6       # flips every unknown direction
    pert.loc[unknown, f"dir_t{horizon}"] = 0
    wf.walk_forward_eval(pert, urea, horizon, pd.Timestamp("2030-01-01"))
    got = captured["_wf"]

    origins = df.index[df.index >= pd.Timestamp("2015-01-01")]
    known = np.asarray(origins <= cutoff)
    np.testing.assert_array_equal(got["preds"][known], base["preds"][known])
    np.testing.assert_array_equal(got["majority_preds"][known], base["majority_preds"][known])
    # Sanity: the perturbation is big enough to matter once it IS known.
    assert not np.array_equal(got["preds"][~known], base["preds"][~known])
