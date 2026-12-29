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
import pandas as pd

from src.simulation.monte_carlo import run_monte_carlo

BAND_ALPHA = 0.2                      # nominal 80% central band: P10-P90

# Which band the app serves: "naive" or "model".
# "naive": urea[t] x empirical quantiles of historical h-month changes over
#          the training pool (prob_rising = share of those changes > 0).
# "model": XGBoost point forecast + Monte Carlo over walk-forward CV residuals.
# Naive is served because on the dev window it beat the model band on interval
# score at every horizon, all paired CIs excluding zero (model - naive:
# +177 / +190 / +157 at t1/t2/t3; docs/walkforward_bands_dev.json).
BAND_METHOD = "naive"


def log_changes(train_urea, train_target) -> np.ndarray:
    """h-month log changes log(urea[r+h] / urea[r]) over the given rows."""
    return np.log(np.asarray(train_target, dtype=float) / np.asarray(train_urea, dtype=float))


def naive_band(
    train_urea, train_target, urea_t: float, alpha: float = BAND_ALPHA
) -> tuple[float, float]:
    """(lower, upper) = urea_t * exp(quantiles of training h-month log changes)."""
    q_lo, q_hi = np.quantile(log_changes(train_urea, train_target), [alpha / 2, 1 - alpha / 2])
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


def naive_served_band(current: float, train_rows: pd.DataFrame) -> dict:
    """The naive band in run_monte_carlo()'s output shape, so it is a drop-in
    for the served payload. `train_rows` is the training pool: rows with a
    known h-month target (the same rows the deployed model is refit on).

    P10/P90 come from naive_band() itself, the function the dev evaluation
    scored. n_simulations is the number of historical 2-month changes behind
    the t2 distribution; sim_t2_distribution is current x exp(each change)."""
    out: dict = {}
    changes = {}
    for h in (1, 2, 3):
        lc = log_changes(train_rows["urea"].values, train_rows[f"target_urea_t{h}"].values)
        changes[h] = lc
        lo, hi = naive_band(train_rows["urea"].values, train_rows[f"target_urea_t{h}"].values, current)
        out[f"p10_t{h}"], out[f"p90_t{h}"] = lo, hi
        out[f"p50_t{h}"] = float(current * np.exp(np.quantile(lc, 0.5)))
        if h in (1, 2):
            out[f"p25_t{h}"] = float(current * np.exp(np.quantile(lc, 0.25)))
            out[f"p75_t{h}"] = float(current * np.exp(np.quantile(lc, 0.75)))
        out[f"prob_rising_t{h}"] = float(np.mean(lc > 0))
    out["prob_10pct_increase_t2"] = float(np.mean(changes[2] > np.log(1.10)))
    out["prob_20pct_increase_t2"] = float(np.mean(changes[2] > np.log(1.20)))
    out["n_simulations"] = int(len(changes[2]))
    out["sim_t2_distribution"] = (current * np.exp(changes[2])).tolist()
    out["band_method"] = "naive"
    return out


def served_band(forecast: dict, metadata: dict, train_rows: pd.DataFrame, method: str | None = None) -> dict:
    """The band the app serves, per BAND_METHOD (read at call time)."""
    method = method or BAND_METHOD
    if method == "naive":
        return naive_served_band(float(forecast["current"]), train_rows)
    if method == "model":
        return {**run_monte_carlo(forecast, metadata), "band_method": "model"}
    raise ValueError(f"BAND_METHOD must be 'naive' or 'model', got {method!r}")


# ── Protocol-v2 band candidates (docs/experiment_protocol_v2.md) ─────────────

def recentred_naive_band(
    train_urea, train_target, center: float, alpha: float = BAND_ALPHA
) -> tuple[float, float]:
    """B2: the naive band's log-shape around `center` (the model point
    forecast) instead of urea_t x exp(median change)."""
    q_lo, q_mid, q_hi = np.quantile(log_changes(train_urea, train_target), [alpha / 2, 0.5, 1 - alpha / 2])
    return float(center * np.exp(q_lo - q_mid)), float(center * np.exp(q_hi - q_mid))


def conformal_halfwidth(residuals, alpha: float = BAND_ALPHA) -> float:
    """B3: split-conformal half-width, the ceil((1 - alpha)(n + 1))-th smallest
    |residual|, so the residuals it is computed from are covered at >= 1 - alpha."""
    r = np.sort(np.abs(np.asarray(residuals, dtype=float)))
    k = int(np.ceil((1 - alpha) * (len(r) + 1)))
    return float(r[min(k, len(r)) - 1])
