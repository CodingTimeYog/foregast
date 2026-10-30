"""Tie-label consistency for the production direction classifier.

dir_acc (regressor-implied) drops points whose actual change is exactly 0.
The classifier used to label those points 0 ("down") for training AND count
them in clf_acc, so a flat month counted as a correct "down" call. Training
and scoring now use the same tie rule as dir_acc.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import src.models.forecaster as forecaster


def test_classifier_training_drops_tie_rows(monkeypatch):
    seen = {}

    class _Rec:
        def __init__(self, **_p) -> None:
            pass

        def fit(self, X, y, sample_weight=None):
            seen["index"], seen["y"], seen["w"] = X.index, np.asarray(y), np.asarray(sample_weight)
            return self

    monkeypatch.setattr(forecaster.xgb, "XGBClassifier", _Rec)
    idx = pd.date_range("2020-01-01", periods=6, freq="MS")
    urea   = pd.Series([100.0, 100, 100, 100, 100, 100], index=idx)
    target = pd.Series([110.0, 100, 90, 100, 120, 80], index=idx)       # ties at rows 1 and 3
    labels = (target > urea).astype(int)
    X = pd.DataFrame({"f": np.arange(6.0)}, index=idx)
    w = np.linspace(1.0, 1.5, 6)

    forecaster.fit_direction_classifier(X, target, urea, labels, w)

    kept = idx[[0, 2, 4, 5]]
    assert seen["index"].equals(kept)
    np.testing.assert_array_equal(seen["y"], [1, 0, 1, 0])
    np.testing.assert_allclose(seen["w"], w[[0, 2, 4, 5]])


def test_clf_accuracy_ignores_ties_like_dir_acc():
    actual = np.array([1.0, 0.0, -1.0, 0.0, 1.0])
    true_lab = (actual > 0).astype(int)                 # ties labelled 0, as dir_t{h} does
    pred = np.array([1, 0, 1, 0, 1])                    # "down" on both ties: free hits under the old rule
    assert np.mean(pred == true_lab) == pytest.approx(4 / 5)          # old, tie-inflated
    assert forecaster._clf_accuracy(pred, true_lab, actual) == pytest.approx(2 / 3)


def test_holdout_metrics_clf_acc_uses_tie_rule():
    y_prev = np.full(6, 100.0)
    y_true = np.array([110.0, 100, 90, 100, 120, 80])
    clf_true = (y_true > y_prev).astype(int)
    clf_pred = np.array([1, 0, 1, 0, 1, 1])             # right, tie, wrong, tie, right, wrong
    out, ev = forecaster._holdout_metrics(
        horizon=1, suffix="", y_true=y_true, preds=y_true + 1, y_prev=y_prev,
        clf_pred=clf_pred, clf_true=clf_true,
        majority_preds=np.ones(6), persist_dir=np.ones(6), shock=np.zeros(6, dtype=bool),
    )
    assert out["test_clf_acc_t1"] == pytest.approx(2 / 4)


def test_direction_labels_unchanged_for_the_frozen_experiment():
    """The pre-registered experiment trains on dir_t{h} with ties = 0; the
    fix lives in training/scoring, not in the labels."""
    idx = pd.date_range("2020-01-01", periods=5, freq="MS")
    df = pd.DataFrame({"urea": [100.0, 100, 100, 100, 100]}, index=idx)
    for h in (1, 2, 3):
        df[f"target_urea_t{h}"] = [110.0, 100, 90, 100, 120]
    forecaster.add_direction_labels(df)
    np.testing.assert_array_equal(df["dir_t1"].values, [1, 0, 0, 0, 1])
