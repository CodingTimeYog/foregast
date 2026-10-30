"""
Naive baselines for the directional-accuracy metric, plus a moving-block
bootstrap for confidence intervals.

Every method here is scored with the same direction definition as
forecaster._directional_accuracy:
    actual    = sign(urea[t+h] - urea[t])
    predicted = sign(<method's call> )          in {-1, 0, +1}
and the same tie rule: points where the ACTUAL change is exactly 0 are
dropped; a predicted 0 against a non-zero actual is a miss.

Baselines:
  coin flip   : 0.5, a theoretical reference only (no predictions, no CI).
  majority    : always predict the more frequent direction in the TRAINING
                pool. Takes training arrays only — it has no way to see test data.
  persistence : predict sign(urea[t] - urea[t-h]), i.e. the past h-month
                change continues. Uses only urea at t and t-h.

Test windows overlap (monthly origins, h-month horizon), so consecutive hits
are autocorrelated. The bootstrap resamples contiguous blocks of length h to
keep that dependence; one shared set of block indices is used for every
method so model-minus-baseline differences are paired.
"""

import numpy as np
import pandas as pd

COIN_FLIP_ACC = 0.5


def actual_direction(y_true, y_prev) -> np.ndarray:
    return np.sign(np.asarray(y_true, dtype=float) - np.asarray(y_prev, dtype=float))


def majority_direction(train_y_true, train_y_prev) -> int:
    """+1 or -1: the more frequent non-zero direction in the training pool.
    Ties in the actual change are ignored (same rule as scoring); an exact
    up/down count tie resolves to +1."""
    d = actual_direction(train_y_true, train_y_prev)
    n_up, n_down = int((d > 0).sum()), int((d < 0).sum())
    if n_up + n_down == 0:
        raise ValueError("training pool has no non-zero direction labels")
    return 1 if n_up >= n_down else -1


def persistence_direction(urea: pd.Series, origins: pd.DatetimeIndex, lookback_months: int) -> np.ndarray:
    """sign(urea[t] - urea[t - lookback_months]) for each origin t.

    Date-based lookup (DateOffset), not a positional shift, so a gap or a
    dropped row in `urea` can't silently pair t with the wrong past month.
    Raises if either value is missing rather than scoring NaN as a miss."""
    origins = pd.DatetimeIndex(origins)
    now  = urea.reindex(origins).to_numpy(dtype=float)
    past = urea.reindex(origins - pd.DateOffset(months=lookback_months)).to_numpy(dtype=float)
    missing = np.isnan(now) | np.isnan(past)
    if missing.any():
        raise ValueError(
            f"persistence needs urea at t and t-{lookback_months}; missing for "
            f"{list(origins[missing].strftime('%Y-%m'))}"
        )
    return np.sign(now - past)


def directional_hits(actual: np.ndarray, pred: np.ndarray) -> np.ndarray:
    """Boolean hit per scored point. Drops points with actual == 0, matching
    _directional_accuracy; mean() of the result equals that function's value
    whenever at least one point is scored."""
    actual, pred = np.asarray(actual), np.asarray(pred)
    mask = actual != 0
    return pred[mask] == actual[mask]


def block_bootstrap_indices(n: int, block_len: int, n_resamples: int, seed: int) -> np.ndarray:
    """(n_resamples, n) index matrix for a non-circular moving-block bootstrap:
    each row concatenates ceil(n / block_len) blocks of `block_len` consecutive
    indices, start drawn uniformly from [0, n - block_len], truncated to n."""
    if block_len < 1 or block_len > n:
        raise ValueError(f"block_len must be in [1, n={n}], got {block_len}")
    rng = np.random.default_rng(seed)
    n_blocks = -(-n // block_len)
    starts = rng.integers(0, n - block_len + 1, size=(n_resamples, n_blocks))
    idx = (starts[:, :, None] + np.arange(block_len)).reshape(n_resamples, -1)
    return idx[:, :n]


def _ci95(samples: np.ndarray) -> tuple[float, float]:
    lo, hi = np.quantile(samples, [0.025, 0.975])
    return float(lo), float(hi)


def direction_accuracy_report(
    actual: np.ndarray,
    preds: dict[str, np.ndarray],
    *,
    reference: str,
    block_len: int,
    n_resamples: int = 2000,
    seed: int = 42,
) -> dict:
    """Point accuracy + 95% percentile CI for every method in `preds`, and the
    paired difference `reference` minus each other method, all on one shared
    set of block-bootstrap indices over the scored points."""
    hits = {name: directional_hits(actual, p).astype(float) for name, p in preds.items()}
    n = len(hits[reference])
    idx = block_bootstrap_indices(n, block_len, n_resamples, seed)
    boot = {name: h[idx].mean(axis=1) for name, h in hits.items()}

    scored_actual = np.asarray(actual)[np.asarray(actual) != 0]
    report: dict = {
        "n": n,
        "n_effective_windows": n / block_len,
        "up_rate": float(np.mean(scored_actual > 0)),
        "methods": {},
        "diffs": {},
    }
    for name, h in hits.items():
        lo, hi = _ci95(boot[name])
        report["methods"][name] = {"acc": float(h.mean()), "ci95_lo": lo, "ci95_hi": hi}
    for name, h in hits.items():
        if name == reference:
            continue
        lo, hi = _ci95(boot[reference] - boot[name])
        report["diffs"][name] = {
            "diff": float(hits[reference].mean() - h.mean()), "ci95_lo": lo, "ci95_hi": hi,
        }
    return report
