"""
Prediction-band baselines and scoring.

naive_band: the "no model" band. urea[t] scaled by the empirical quantiles
of historical h-month log changes, log(urea[r+h] / urea[r]), over the
fold's training rows only. If the model's band can't beat this, the model
adds nothing to the uncertainty forecast.

interval_score: the proper scoring rule for a central (1 - alpha) interval
(Gneiting & Raftery 2007). It is the width plus a penalty of 2/alpha times
the miss distance whenever the outcome falls outside. Lower is better. It
rewards narrow bands but punishes misses, so a band can't win by being wide
(perfect coverage) or by being narrow (good width).
"""

import numpy as np

BAND_ALPHA = 0.2                      # nominal 80% central band: P10-P90


def naive_band(
    train_urea, train_target, urea_t: float, alpha: float = BAND_ALPHA
) -> tuple[float, float]:
    """(lower, upper) = urea_t * exp(quantiles of training h-month log changes)."""
    log_change = np.log(np.asarray(train_target, dtype=float) / np.asarray(train_urea, dtype=float))
    q_lo, q_hi = np.quantile(log_change, [alpha / 2, 1 - alpha / 2])
    return float(urea_t * np.exp(q_lo)), float(urea_t * np.exp(q_hi))


def interval_score(lower, upper, y, alpha: float = BAND_ALPHA) -> np.ndarray:
    """Per-point interval score for central (1 - alpha) intervals."""
    lower, upper, y = (np.asarray(v, dtype=float) for v in (lower, upper, y))
    below = (lower - y) * (y < lower)
    above = (y - upper) * (y > upper)
    return (upper - lower) + (2.0 / alpha) * (below + above)


def covered(lower, upper, y) -> np.ndarray:
    lower, upper, y = (np.asarray(v, dtype=float) for v in (lower, upper, y))
    return (lower <= y) & (y <= upper)
