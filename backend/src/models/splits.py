"""
Chronological split helpers — the one definition of "which rows train, which
rows test" shared by forecaster.train(), scripts/run_experiments.py and
scripts/check_mc_coverage.py.

All masks are built on the feature-row index (origin month t). A row's
target is the urea price at month t + horizon, so a training row is only
allowed if its TARGET month is strictly before the cutoff — the per-horizon
purge. Without it, the last `horizon` training rows would be fit on prices
from the test period.
"""

import numpy as np
import pandas as pd


def target_months(index: pd.DatetimeIndex, horizon: int) -> pd.DatetimeIndex:
    return pd.DatetimeIndex(index) + pd.DateOffset(months=horizon)


def purged_train_mask(index: pd.DatetimeIndex, horizon: int, cutoff: pd.Timestamp) -> np.ndarray:
    """Rows whose target month (t + horizon) lands strictly before `cutoff`."""
    return np.asarray(target_months(index, horizon) < pd.Timestamp(cutoff))


def holdout_split(
    index: pd.DatetimeIndex, horizon: int, holdout_start: pd.Timestamp
) -> tuple[np.ndarray, np.ndarray]:
    """Single fixed cutoff: (train_mask, test_mask). Test = origins on/after
    holdout_start; train = purged rows before it."""
    holdout_start = pd.Timestamp(holdout_start)
    return (
        purged_train_mask(index, horizon, holdout_start),
        np.asarray(pd.DatetimeIndex(index) >= holdout_start),
    )


def shock_mask(index: pd.DatetimeIndex, horizon: int, shock_start: pd.Timestamp) -> np.ndarray:
    """Rows whose TARGET month falls on/after shock_start (bucketed by target,
    so a late-2025 origin forecasting into 2026 counts as shock)."""
    return np.asarray(target_months(index, horizon) >= pd.Timestamp(shock_start))


def recency_weights(index: pd.DatetimeIndex) -> np.ndarray:
    """Linear sample weights from 1.0 (oldest row) to 1.5 (newest row)."""
    index = pd.DatetimeIndex(index)
    t = (index - index.min()).days.astype(float)
    return np.asarray(1.0 + 0.5 * (t / t.max()))


def walk_forward_origins(index: pd.DatetimeIndex, eval_start: pd.Timestamp) -> pd.DatetimeIndex:
    """Expanding-window evaluation origins: every feature row on/after eval_start."""
    index = pd.DatetimeIndex(index)
    return index[index >= pd.Timestamp(eval_start)]


def target_window_origins(
    index: pd.DatetimeIndex, horizon: int, start: pd.Timestamp, target_end: pd.Timestamp
) -> pd.DatetimeIndex:
    """Origins on/after `start` whose target month (t + horizon) is strictly
    before `target_end` — e.g. the dev window, purged per horizon so no score
    uses an outcome at or after target_end."""
    index = pd.DatetimeIndex(index)
    keep = (index >= pd.Timestamp(start)) & (target_months(index, horizon) < pd.Timestamp(target_end))
    return index[np.asarray(keep)]
