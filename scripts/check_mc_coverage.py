"""
Empirical coverage check for the Monte Carlo P10/P90 bands.

README.md's Monte Carlo section claims empirical coverage "lands around
87-92% against a nominal 80%." Nothing in the repo computed that number.

The obvious way to measure it — check whether holdout actuals fall inside
bands built from `residual_mean_t{h}`/`residual_std_t{h}` in
model_metadata.json — is circular: those two scalars are the mean/std of the
holdout's OWN residuals (see forecaster.train(), `mc_residuals = y_test[pre]
- test_preds[pre]`). Testing coverage against the same window that produced
the band's parameters just checks whether a normal fit by method-of-moments
reproduces its own quantiles.

forecaster.train() already computes a residual source that never touches the
holdout: the walk-forward TimeSeriesSplit(5, gap=1) CV loop over the training
pool (kept there only "for reference/comparison" as cv_residual_mean/std_t{h}).
This script rebuilds that same CV residual distribution and the same
training-pool-only evaluation fit, feeds the CV residuals into the real
run_monte_carlo() to build bands, and checks those bands against the actual
chronological holdout — a genuinely out-of-sample coverage check.

Requires the feature store to already exist locally (python
backend/train_models.py, or any run that calls save_feature_store()) since it
reuses run_experiments.py's load_feature_store() convention rather than
touching the database directly.

Usage (from project root):
    python scripts/check_mc_coverage.py
    python scripts/check_mc_coverage.py --n-simulations 20000
"""

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.model_selection import TimeSeriesSplit

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.join(ROOT, "backend"))

from src.features.engineer import FEATURE_COLS, TARGET_COLS, load_feature_store  # noqa: E402
from src.models.forecaster import HOLDOUT_START, SHOCK_TARGET_START, XGB_PARAMS  # noqa: E402
from src.simulation.monte_carlo import run_monte_carlo  # noqa: E402


def wilson_score_interval(hits: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """95% Wilson score interval for a binomial proportion. Better-behaved than
    a normal (Wald) interval at small n / extreme observed proportions — and n
    here is in the 40s, so a point estimate alone would be misleading."""
    if n == 0:
        return (0.0, 0.0)
    phat = hits / n
    denom = 1 + z**2 / n
    center = phat + z**2 / (2 * n)
    margin = z * np.sqrt((phat * (1 - phat) + z**2 / (4 * n)) / n)
    lo = (center - margin) / denom
    hi = (center + margin) / denom
    return (float(max(0.0, lo)), float(min(1.0, hi)))


def summarize_coverage(hits: int, n: int, widths: list[float]) -> dict:
    coverage = hits / n if n else 0.0
    ci_lo, ci_hi = wilson_score_interval(hits, n)
    return {
        "n": n,
        "hits": hits,
        "coverage": coverage,
        "coverage_ci95_lo": ci_lo,
        "coverage_ci95_hi": ci_hi,
        "mean_band_width": float(np.mean(widths)) if widths else 0.0,
    }


def _walk_forward_cv_residuals(X_tv: pd.DataFrame, y_tv: pd.Series, weights_tv: np.ndarray) -> np.ndarray:
    """Mirrors the CV loop in forecaster.train() exactly: 5-fold TimeSeriesSplit
    (gap=1) fit entirely within the training pool. Never touches the holdout."""
    tscv = TimeSeriesSplit(n_splits=5, gap=1)
    residuals = []
    for tr_idx, vl_idx in tscv.split(X_tv):
        X_tr, X_vl = X_tv.iloc[tr_idx], X_tv.iloc[vl_idx]
        y_tr, y_vl = y_tv.iloc[tr_idx], y_tv.iloc[vl_idx]
        w_tr = weights_tv[tr_idx]

        m = xgb.XGBRegressor(**XGB_PARAMS)
        m.fit(X_tr, y_tr, sample_weight=w_tr, eval_set=[(X_vl, y_vl)], verbose=False)
        preds = m.predict(X_vl)
        residuals.extend((y_vl.values - preds).tolist())
    return np.asarray(residuals)


def check_coverage(n_simulations: int = 10_000) -> dict:
    df = load_feature_store().dropna(subset=FEATURE_COLS + TARGET_COLS).copy()
    X_all = df[FEATURE_COLS]
    holdout_start = pd.Timestamp(HOLDOUT_START)
    shock_start = pd.Timestamp(SHOCK_TARGET_START)

    results: dict[str, dict] = {}
    for horizon, target_col in enumerate(TARGET_COLS, start=1):
        y_reg = df[target_col]

        # Same chronological split as forecaster.train() — purged per horizon.
        target_month = X_all.index + pd.DateOffset(months=horizon)
        train_mask = np.asarray(target_month < holdout_start)
        test_mask = np.asarray(X_all.index >= holdout_start)

        X_tv, y_tv = X_all[train_mask], y_reg[train_mask]
        X_test, y_test = X_all[test_mask], y_reg[test_mask]

        t = (X_tv.index - X_tv.index.min()).days.astype(float)
        weights_tv = np.asarray(1.0 + 0.5 * (t / t.max()))

        # Residual source for the bands under test: training-pool-only,
        # walk-forward. Never sees the holdout being scored below.
        cv_residuals = _walk_forward_cv_residuals(X_tv, y_tv, weights_tv)
        cv_mean = float(cv_residuals.mean())
        cv_std = float(cv_residuals.std())

        # Same eval-only fit forecaster.train() performs before its
        # full-history refit for the deployed artifact — never sees the holdout.
        model = xgb.XGBRegressor(**XGB_PARAMS)
        model.fit(X_tv, y_tv, sample_weight=weights_tv)
        test_preds = model.predict(X_test)

        # Pre-shock bucket only, matching the headline metric's window.
        test_target_month = X_test.index + pd.DateOffset(months=horizon)
        pre = np.asarray(test_target_month < shock_start)
        actuals = y_test.values[pre]
        preds = test_preds[pre]

        h_key = f"t{horizon}"
        p10_key, p90_key = f"p10_{h_key}", f"p90_{h_key}"

        hits = 0
        widths: list[float] = []
        for actual, pred in zip(actuals, preds):
            forecast = {"current": pred, "t1": 0.0, "t2": 0.0, "t3": 0.0}
            forecast[h_key] = float(pred)
            metadata = {
                "residual_mean_t1": cv_mean, "residual_std_t1": cv_std,
                "residual_mean_t2": cv_mean, "residual_std_t2": cv_std,
                "residual_mean_t3": cv_mean, "residual_std_t3": cv_std,
            }
            mc = run_monte_carlo(forecast, metadata, n_simulations=n_simulations, random_seed=42)
            lo, hi = mc[p10_key], mc[p90_key]
            widths.append(hi - lo)
            if lo <= actual <= hi:
                hits += 1

        summary = summarize_coverage(hits, len(actuals), widths)
        summary["cv_residual_mean"] = cv_mean
        summary["cv_residual_std"] = cv_std
        results[h_key] = summary

    return results


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--n-simulations", type=int, default=10_000)
    parser.add_argument("--out", default=os.path.join(ROOT, "docs", "mc_coverage_report.json"))
    args = parser.parse_args()

    results = check_coverage(n_simulations=args.n_simulations)

    print(f"\n{'horizon':<8}{'n':>5}{'hits':>6}{'coverage':>11}{'95% CI':>18}{'mean width':>13}")
    print("=" * 65)
    for h_key, r in results.items():
        ci = f"[{r['coverage_ci95_lo']*100:.1f}, {r['coverage_ci95_hi']*100:.1f}]"
        print(
            f"{h_key:<8}{r['n']:>5}{r['hits']:>6}{r['coverage']*100:>10.1f}%{ci:>18}"
            f"{r['mean_band_width']:>13.1f}"
        )
    print("=" * 65)
    print("Nominal band: P10-P90, i.e. 80% coverage.\n")

    payload = {
        "generated_by": "scripts/check_mc_coverage.py",
        "nominal_coverage": 0.80,
        "note": (
            "Bands are built from walk-forward CV residuals (training-pool-only, "
            "never touches the holdout), so coverage measured against the "
            "chronological holdout is out-of-sample, not circular."
        ),
        "results": results,
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"Wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
