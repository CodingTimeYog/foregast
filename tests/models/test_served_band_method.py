"""The served band follows BAND_METHOD.

With BAND_METHOD = "naive" the served P10/P50/P90 and prob_rising must be the
naive computation, urea[t] x empirical quantiles of the training pool's
h-month changes, computed independently here. With "model" they must be
exactly run_monte_carlo().
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import src.models.bands as bands
from src.simulation.monte_carlo import run_monte_carlo


@pytest.fixture
def pool() -> pd.DataFrame:
    idx = pd.date_range("2000-01-01", periods=200, freq="MS")
    urea = pd.Series(300 + np.abs(np.random.default_rng(7).normal(0, 15, len(idx)).cumsum()), index=idx)
    df = pd.DataFrame({"urea": urea})
    for h in (1, 2, 3):
        df[f"target_urea_t{h}"] = urea.shift(-h)
    return df.dropna()


@pytest.fixture
def forecast() -> dict:
    return {"current": 450.0, "t1": 470.0, "t2": 480.0, "t3": 490.0}


@pytest.fixture
def metadata() -> dict:
    return {f"residual_{s}_t{h}": v for h in (1, 2, 3) for s, v in (("mean", 5.0), ("std", 40.0))}


def test_band_method_constant_is_naive():
    assert bands.BAND_METHOD == "naive"


def test_served_band_equals_independent_naive_computation(pool, forecast, metadata):
    served = bands.served_band(forecast, metadata, pool)
    assert served["band_method"] == "naive"
    for h in (1, 2, 3):
        lc = np.log(pool[f"target_urea_t{h}"].values / pool["urea"].values)
        q10, q50, q90 = np.quantile(lc, [0.1, 0.5, 0.9])
        assert served[f"p10_t{h}"] == pytest.approx(450.0 * np.exp(q10))
        assert served[f"p50_t{h}"] == pytest.approx(450.0 * np.exp(q50))
        assert served[f"p90_t{h}"] == pytest.approx(450.0 * np.exp(q90))
        assert served[f"prob_rising_t{h}"] == pytest.approx(np.mean(lc > 0))
    # The model point forecast plays no part in the naive band.
    moved = bands.served_band({**forecast, "t1": 9e9, "t2": 9e9, "t3": 9e9}, metadata, pool)
    assert moved == served


def test_served_band_naive_matches_what_the_dev_evaluation_scored(pool):
    """P10/P90 are naive_band() itself, the function evaluate_walkforward.py scored."""
    served = bands.naive_served_band(450.0, pool)
    lo, hi = bands.naive_band(pool["urea"].values, pool["target_urea_t2"].values, 450.0)
    assert (served["p10_t2"], served["p90_t2"]) == (lo, hi)


def test_served_band_model_is_run_monte_carlo(pool, forecast, metadata):
    served = bands.served_band(forecast, metadata, pool, method="model")
    assert served == {**run_monte_carlo(forecast, metadata), "band_method": "model"}


def test_served_band_reads_band_method_at_call_time(monkeypatch, pool, forecast, metadata):
    monkeypatch.setattr(bands, "BAND_METHOD", "model")
    assert bands.served_band(forecast, metadata, pool)["band_method"] == "model"
    with pytest.raises(ValueError):
        bands.served_band(forecast, metadata, pool, method="bogus")
