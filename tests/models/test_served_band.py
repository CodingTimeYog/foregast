"""The served Monte Carlo band must come from out-of-sample residuals.

residual_mean/std_t{h} (what run_monte_carlo() and the app read) used to be
fit on the 2022-25 holdout, the same window the band's coverage was checked
on. They now come from walk-forward CV over the training pool. These tests
run the real train() on a synthetic panel and check that the served keys
equal the CV keys and do not move when every holdout-period price is
rewritten.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import src.models.forecaster as forecaster
from src.features.engineer import build_features

pytestmark = pytest.mark.slow          # two full train() runs (~20s)


class _NoWandb:
    def init(self, *a, **k):
        return None

    def log(self, *a, **k):
        return None

    def finish(self, *a, **k):
        return None


@pytest.fixture
def offline_train(monkeypatch, tmp_path):
    monkeypatch.setattr(forecaster, "wandb", _NoWandb())
    monkeypatch.setattr(forecaster, "MODELS_DIR", str(tmp_path))
    monkeypatch.setattr(
        "src.features.engineer._load_daily_ng_features",
        lambda daily_source="auto": pd.DataFrame(),
    )


def _panel(seed: int = 11) -> dict:
    idx = pd.date_range("1997-01-01", "2026-03-01", freq="MS")
    rng = np.random.default_rng(seed)
    n = len(idx)
    return {
        "ng_spot":      pd.Series(3.0    + np.abs(rng.normal(0, 0.3, n).cumsum() * 0.1), index=idx),
        "urea":         pd.Series(300.0  + np.abs(rng.normal(0, 12,  n).cumsum()),       index=idx),
        "dap":          pd.Series(450.0  + np.abs(rng.normal(0, 10,  n).cumsum()),       index=idx),
        "storage_mmcf": pd.Series(2500.0 + rng.normal(0, 80, n).cumsum(),               index=idx),
    }


def _served_keys(meta: dict) -> dict:
    return {k: meta[k] for h in (1, 2, 3) for k in (f"residual_mean_t{h}", f"residual_std_t{h}")}


def test_served_residuals_are_the_cv_residuals(offline_train):
    meta = forecaster.train(build_features(_panel()))
    for h in (1, 2, 3):
        assert meta[f"residual_mean_t{h}"] == meta[f"cv_residual_mean_t{h}"]
        assert meta[f"residual_std_t{h}"] == meta[f"cv_residual_std_t{h}"]
        assert meta[f"residual_std_t{h}"] != meta[f"holdout_residual_std_t{h}"]


def test_served_residuals_ignore_every_holdout_price(offline_train):
    panel = _panel()
    base = forecaster.train(build_features(panel))

    pert = {k: v.copy() for k, v in panel.items()}
    late = pert["urea"].index >= pd.Timestamp(forecaster.HOLDOUT_START)
    pert["urea"].loc[late] = pert["urea"].loc[late] * 3.0 + 200.0
    moved = forecaster.train(build_features(pert))

    assert _served_keys(moved) == _served_keys(base), (
        "served band parameters changed when only holdout-period prices changed"
    )
    # Sanity: the perturbation does reach the holdout-based reference keys.
    assert moved["holdout_residual_std_t3"] != base["holdout_residual_std_t3"]
