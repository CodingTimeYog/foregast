"""Every-row leakage sweep for the protocol-v2 features (src/features/extra.py).

For each raw input series and each row s: perturb that one value and assert
that no new-feature value at a row before s changes.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.features.extra import NEW_FEATURE_COLS, PINKSHEET_EXTRA, build_extra_features


@pytest.fixture
def extra() -> dict[str, pd.Series]:
    idx = pd.date_range("2010-01-01", periods=48, freq="MS")
    rng = np.random.default_rng(9)
    return {
        name: pd.Series(base + np.abs(rng.normal(0, base * 0.05, len(idx)).cumsum()), index=idx)
        for name, base in zip(PINKSHEET_EXTRA.values(), (8.0, 3.0, 180.0, 220.0, 500.0))
    }


def _eq(a: pd.DataFrame, b: pd.DataFrame) -> bool:
    return bool(((a.isna() & b.isna()) | (a == b)).all().all())


@pytest.mark.parametrize("series", list(PINKSHEET_EXTRA.values()))
def test_new_features_never_use_future_rows(extra, series):
    base = build_extra_features(extra)
    changed = False
    for s in range(len(extra[series])):
        pert = {k: v.copy() for k, v in extra.items()}
        pert[series].iloc[s] *= 1.7
        got = build_extra_features(pert)
        assert _eq(got.iloc[:s], base.iloc[:s]), (
            f"leak: a new feature before row {s} changed when {series} at row {s} was perturbed"
        )
        changed |= not _eq(got, base)
    assert changed, f"sanity: perturbing {series} never changed any feature"


def test_new_feature_columns_and_definitions(extra):
    f = build_extra_features(extra)
    assert list(f.columns) == NEW_FEATURE_COLS
    t = f.index[10]
    eu, us = extra["eu_ng"], extra["us_ng_ps"]
    assert f.loc[t, "eu_ng_mom_3m"] == pytest.approx(eu.loc[t] / eu.iloc[7] - 1)
    assert f.loc[t, "eu_us_ng_spread"] == pytest.approx(np.log(eu.loc[t] / us.loc[t]))
