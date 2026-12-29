"""Training reproducibility guard.

XGBoost results depend on the thread count (multithreaded float summation
order), so n_jobs=-1 gives different models on machines with different core
counts even with a fixed seed. XGB_PARAMS / XGB_CLF_PARAMS pin n_jobs=1.
These tests fail if that pin is removed, on any machine with more than one core.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import xgboost as xgb

from src.features.engineer import FEATURE_COLS, build_features
from src.models.forecaster import XGB_CLF_PARAMS, XGB_PARAMS


@pytest.fixture
def training_frame(monkeypatch) -> tuple[pd.DataFrame, pd.Series, np.ndarray]:
    """120 months of a fixed synthetic panel run through the real feature
    pipeline, so the model sees the real 43-column feature layout."""
    monkeypatch.setattr(
        "src.features.engineer._load_daily_ng_features",
        lambda daily_source="auto": pd.DataFrame(),
    )
    idx = pd.date_range("2010-01-01", periods=120, freq="MS")
    rng = np.random.default_rng(123)
    panel = {
        "ng_spot":      pd.Series(3.0    + rng.normal(0, 0.3, len(idx)).cumsum() * 0.1, index=idx),
        "urea":         pd.Series(400.0  + rng.normal(0, 15,  len(idx)).cumsum(),       index=idx),
        "dap":          pd.Series(600.0  + rng.normal(0, 10,  len(idx)).cumsum(),       index=idx),
        "storage_mmcf": pd.Series(2500.0 + rng.normal(0, 80,  len(idx)).cumsum(),       index=idx),
    }
    df = build_features(panel).dropna(subset=FEATURE_COLS + ["target_urea_t3"])
    w = np.linspace(1.0, 1.5, len(df))
    return df[FEATURE_COLS], df["target_urea_t3"], w


def _fit_predict(params: dict, X, y, w, classifier: bool = False) -> np.ndarray:
    if classifier:
        m = xgb.XGBClassifier(**params).fit(X, (y > X["urea"]).astype(int), sample_weight=w)
        return m.predict_proba(X)[:, 1]
    return xgb.XGBRegressor(**params).fit(X, y, sample_weight=w).predict(X)


@pytest.mark.parametrize("classifier", [False, True], ids=["regressor", "classifier"])
def test_training_twice_gives_identical_predictions(training_frame, classifier):
    params = XGB_CLF_PARAMS if classifier else XGB_PARAMS
    X, y, w = training_frame
    a = _fit_predict(params, X, y, w, classifier)
    b = _fit_predict(params, X, y, w, classifier)
    np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize("classifier", [False, True], ids=["regressor", "classifier"])
def test_configured_params_match_single_threaded_fit(training_frame, classifier):
    """Same-machine reruns with n_jobs=-1 are also identical, so the test above
    alone can't catch the pin being removed. Comparing against an explicit
    single-threaded fit can: any other thread count changes the trees."""
    params = XGB_CLF_PARAMS if classifier else XGB_PARAMS
    X, y, w = training_frame
    configured = _fit_predict(params, X, y, w, classifier)
    single     = _fit_predict({**params, "n_jobs": 1}, X, y, w, classifier)
    np.testing.assert_array_equal(configured, single)
