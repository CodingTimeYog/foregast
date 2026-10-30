"""
Offline expanding-window walk-forward evaluation of the direction metric.

This is an evaluation job, not part of the serving refresh: train() (and so
backend/refresh.py) only runs the single-cutoff evaluation. Walk-forward costs
one refit per origin month per horizon (~800 fits, a few minutes).

For each origin t from WF_EVAL_START: refit on rows whose target month is
strictly before t (the same per-horizon purge as the single cutoff), with
recency weights over that fold's rows, and predict row t. The majority
baseline is recomputed per fold from that fold's training rows. Scoring,
baselines and the paired block bootstrap are forecaster._holdout_metrics(),
the same code that scores the single cutoff; keys carry a _wf suffix.

Requires the feature store to already exist locally (python
backend/train_models.py), same convention as check_mc_coverage.py.

--bands evaluates prediction bands instead, on the dev window only (origins
from 2015-01 whose target month is before 2022-01, as in
docs/experiment_protocol.md). Two bands per origin, both from that fold's
training rows only:
  model : the served construction — XGBoost point forecast + Monte Carlo
          draws from the fold's walk-forward CV residuals (P10-P90).
  naive : urea[t] x empirical P10/P90 of the fold's h-month log changes.
Scored by coverage of the nominal 80% band, mean width, and interval score
(alpha = 0.2), with paired block-bootstrap CIs on the interval-score
difference.

Usage (from project root):
    python scripts/evaluate_walkforward.py            # direction, 2015-01 onward
    python scripts/evaluate_walkforward.py --bands    # bands, dev window only
"""

import argparse
import json
import os
import sys
import time
from typing import Callable

import numpy as np
import pandas as pd
import xgboost as xgb

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.join(ROOT, "backend"))

from src.features.engineer import FEATURE_COLS, TARGET_COLS, load_feature_store  # noqa: E402
from src.models.bands import BAND_ALPHA, covered, interval_score, naive_band  # noqa: E402
from src.models.baselines import (  # noqa: E402
    block_bootstrap_indices,
    majority_direction,
    persistence_direction,
)
from src.models.forecaster import (  # noqa: E402
    BOOTSTRAP_N_RESAMPLES,
    BOOTSTRAP_SEED,
    SHOCK_TARGET_START,
    XGB_PARAMS,
    _format_baselines,
    _holdout_metrics,
    add_direction_labels,
    fit_direction_classifier,
    walk_forward_cv_residuals,
)
from src.models.splits import (  # noqa: E402
    purged_train_mask,
    recency_weights,
    shock_mask,
    target_months,
    target_window_origins,
    walk_forward_origins,
)
from src.simulation.monte_carlo import run_monte_carlo  # noqa: E402

# Fixed at 2015-01 BEFORE any walk-forward result was seen, so the start date
# is not chosen to flatter the metric. Do not tune it.
WF_EVAL_START = "2015-01-01"

# Dev window for band evaluation — same as docs/experiment_protocol.md.
DEV_TARGET_END = "2022-01-01"
MC_SIMULATIONS = 10_000


def walk_forward(
    df_train: pd.DataFrame,
    horizon: int,
    origins: pd.DatetimeIndex,
    fit_predict: Callable[[pd.DataFrame, pd.DataFrame, np.ndarray], dict],
) -> tuple[list[dict], np.ndarray]:
    """Expanding-window loop. For each origin, `fit_predict(train_rows,
    origin_row, weights)` gets ONLY the purged training rows (target month <
    origin) and the single origin row, and returns that origin's outputs.
    Also returns the per-fold majority direction from the same training rows."""
    outputs, majority = [], []
    target_col = f"target_urea_t{horizon}"
    for origin in origins:
        tr = purged_train_mask(df_train.index, horizon, origin)
        train_rows = df_train[tr]
        w = recency_weights(train_rows.index)
        outputs.append(fit_predict(train_rows, df_train.loc[[origin]], w))
        majority.append(majority_direction(train_rows[target_col].values, train_rows["urea"].values))
    return outputs, np.asarray(majority)


def _xgb_reg_and_clf(horizon: int):
    """The production configuration: XGBoost regressor (price) + classifier
    (direction), on the full FEATURE_COLS."""
    def fit_predict(train_rows: pd.DataFrame, row: pd.DataFrame, w: np.ndarray) -> dict:
        X = train_rows[FEATURE_COLS]
        reg = xgb.XGBRegressor(**XGB_PARAMS).fit(X, train_rows[f"target_urea_t{horizon}"], sample_weight=w)
        clf = fit_direction_classifier(
            X, train_rows[f"target_urea_t{horizon}"], train_rows["urea"], train_rows[f"dir_t{horizon}"], w
        )
        return {
            "pred": float(reg.predict(row[FEATURE_COLS])[0]),
            "clf_pred": int(clf.predict(row[FEATURE_COLS])[0]),
            "prob_up": float(clf.predict_proba(row[FEATURE_COLS])[0][1]),
        }
    return fit_predict


def walk_forward_eval(
    df_train: pd.DataFrame, urea: pd.Series, horizon: int, shock_start: pd.Timestamp
) -> tuple[dict, dict]:
    """Walk-forward evaluation of the production configuration from
    WF_EVAL_START, scored with _holdout_metrics (suffix _wf)."""
    origins = walk_forward_origins(df_train.index, pd.Timestamp(WF_EVAL_START))
    outs, maj = walk_forward(df_train, horizon, origins, _xgb_reg_and_clf(horizon))

    entries, ev = _holdout_metrics(
        horizon=horizon,
        suffix="_wf",
        y_true=df_train.loc[origins, f"target_urea_t{horizon}"].values,
        preds=np.asarray([o["pred"] for o in outs]),
        y_prev=df_train.loc[origins, "urea"].values,
        clf_pred=np.asarray([o["clf_pred"] for o in outs]),
        clf_true=df_train.loc[origins, f"dir_t{horizon}"].values,
        majority_preds=maj,
        persist_dir=persistence_direction(urea, origins, lookback_months=horizon),
        shock=shock_mask(origins, horizon, shock_start),
    )
    entries[f"wf_n_folds_t{horizon}"] = len(origins)
    entries[f"wf_majority_up_share_t{horizon}"] = float(np.mean(maj > 0))
    ev["n_folds"] = len(origins)
    return entries, ev


# ── Prediction bands (dev window) ─────────────────────────────────────────────

def _band_fit_predict(horizon: int):
    """Both bands for one origin, from that fold's training rows only."""
    target_col = f"target_urea_t{horizon}"

    def fit_predict(train_rows: pd.DataFrame, row: pd.DataFrame, w: np.ndarray) -> dict:
        X, y = train_rows[FEATURE_COLS], train_rows[target_col]
        cv = walk_forward_cv_residuals(X, y, w)
        reg = xgb.XGBRegressor(**XGB_PARAMS).fit(X, y, sample_weight=w)
        pred = float(reg.predict(row[FEATURE_COLS])[0])
        urea_t = float(row["urea"].iloc[0])

        stats = {}
        for k in (1, 2, 3):
            stats[f"residual_mean_t{k}"] = float(cv.mean())
            stats[f"residual_std_t{k}"] = float(cv.std())
        mc = run_monte_carlo(
            {"current": urea_t, "t1": pred, "t2": pred, "t3": pred}, stats,
            n_simulations=MC_SIMULATIONS, random_seed=BOOTSTRAP_SEED,
        )
        n_lo, n_hi = naive_band(train_rows["urea"].values, y.values, urea_t)
        return {
            "model_lo": mc[f"p10_t{horizon}"], "model_hi": mc[f"p90_t{horizon}"],
            "naive_lo": n_lo, "naive_hi": n_hi,
        }

    return fit_predict


def _boot_ci(samples: np.ndarray) -> list[float]:
    lo, hi = np.quantile(samples, [0.025, 0.975])
    return [float(lo), float(hi)]


def score_bands(y: np.ndarray, bands: dict, horizon: int) -> dict:
    """Coverage, mean width and mean interval score per band, each with a
    block-bootstrap CI, plus the paired model-minus-naive interval-score
    difference on one shared set of block indices."""
    idx = block_bootstrap_indices(len(y), horizon, BOOTSTRAP_N_RESAMPLES, BOOTSTRAP_SEED)
    out: dict = {"n": int(len(y)), "n_effective_windows": len(y) / horizon,
                 "nominal_coverage": 1 - BAND_ALPHA, "alpha": BAND_ALPHA, "bands": {}}
    per_point = {}
    for name, (lo, hi) in bands.items():
        cov = covered(lo, hi, y).astype(float)
        width = np.asarray(hi) - np.asarray(lo)
        score = interval_score(lo, hi, y)
        per_point[name] = score
        out["bands"][name] = {
            "coverage": float(cov.mean()), "coverage_ci95": _boot_ci(cov[idx].mean(axis=1)),
            "mean_width": float(width.mean()), "mean_width_ci95": _boot_ci(width[idx].mean(axis=1)),
            "interval_score": float(score.mean()), "interval_score_ci95": _boot_ci(score[idx].mean(axis=1)),
        }
    d = per_point["model"] - per_point["naive"]
    out["interval_score_diff_model_minus_naive"] = {
        "diff": float(d.mean()), "ci95": _boot_ci(d[idx].mean(axis=1)),
    }
    return out


def evaluate_bands_dev(df_train: pd.DataFrame, horizon: int) -> dict:
    """Walk-forward band evaluation over the dev window. Rows with a target
    month at/after DEV_TARGET_END are dropped before anything else."""
    end = pd.Timestamp(DEV_TARGET_END)
    df_dev = df_train[np.asarray(target_months(df_train.index, horizon) < end)]
    origins = target_window_origins(df_dev.index, horizon, pd.Timestamp(WF_EVAL_START), end)
    outs, _ = walk_forward(df_dev, horizon, origins, _band_fit_predict(horizon))
    y = df_dev.loc[origins, f"target_urea_t{horizon}"].values
    bands = {
        "model": (np.asarray([o["model_lo"] for o in outs]), np.asarray([o["model_hi"] for o in outs])),
        "naive": (np.asarray([o["naive_lo"] for o in outs]), np.asarray([o["naive_hi"] for o in outs])),
    }
    r = score_bands(y, bands, horizon)
    r["origins"] = [origins.min().strftime("%Y-%m"), origins.max().strftime("%Y-%m")]
    return r


def _main_bands(out_path: str) -> int:
    t0 = time.perf_counter()
    fs = load_feature_store()
    df_train = add_direction_labels(fs.dropna(subset=FEATURE_COLS + TARGET_COLS).copy())
    results = {}
    for h in (1, 2, 3):
        r = evaluate_bands_dev(df_train, h)
        results[f"t{h}"] = r
        print(f"\n=== t{h} bands, dev {r['origins'][0]} -> {r['origins'][1]} | n={r['n']} "
              f"(~{r['n_effective_windows']:.0f} independent) ===")
        for name, b in r["bands"].items():
            print(f"  {name:6s} coverage {b['coverage']*100:5.1f}% [{b['coverage_ci95'][0]*100:.1f}, "
                  f"{b['coverage_ci95'][1]*100:.1f}] | width ${b['mean_width']:.0f} | "
                  f"IS {b['interval_score']:.1f} [{b['interval_score_ci95'][0]:.1f}, "
                  f"{b['interval_score_ci95'][1]:.1f}]")
        d = r["interval_score_diff_model_minus_naive"]
        print(f"  IS model - naive: {d['diff']:+.1f} [{d['ci95'][0]:+.1f}, {d['ci95'][1]:+.1f}]")
    runtime = time.perf_counter() - t0
    print(f"\nruntime: {runtime:.0f}s")
    payload = {
        "generated_by": "scripts/evaluate_walkforward.py --bands",
        "window": "dev: origins from 2015-01 with target month < 2022-01",
        "note": (
            "model = XGBoost point + Monte Carlo over the fold's walk-forward CV residuals "
            "(the served construction); naive = urea[t] x P10/P90 of the fold's h-month log "
            "changes. Interval score alpha=0.2, lower is better."
        ),
        "runtime_seconds": round(runtime, 1),
        "results": results,
    }
    with open(out_path, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"Wrote {out_path}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--bands", action="store_true", help="Evaluate prediction bands on the dev window.")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    if args.bands:
        return _main_bands(args.out or os.path.join(ROOT, "docs", "walkforward_bands_dev.json"))
    args.out = args.out or os.path.join(ROOT, "docs", "walkforward_report.json")

    t0 = time.perf_counter()
    fs = load_feature_store()
    df_train = add_direction_labels(fs.dropna(subset=FEATURE_COLS + TARGET_COLS).copy())

    results: dict[str, dict] = {}
    for horizon in (1, 2, 3):
        entries, ev = walk_forward_eval(df_train, fs["urea"], horizon, pd.Timestamp(SHOCK_TARGET_START))
        results[f"t{horizon}"] = entries
        print(
            f"t{horizon}: {ev['n_folds']} refits | pre-shock rmse=${ev['pre']['rmse']:.1f} "
            f"dir_acc={ev['pre']['dir_acc']*100:.1f}% clf_acc={ev['pre']['clf_acc']*100:.1f}%"
        )
        print(f"    {_format_baselines(ev['bl'])}")
    runtime = time.perf_counter() - t0
    print(f"\nruntime: {runtime:.0f}s")

    payload = {
        "generated_by": "scripts/evaluate_walkforward.py",
        "wf_eval_start": WF_EVAL_START[:7],
        "shock_target_start": SHOCK_TARGET_START[:7],
        "note": (
            "Expanding-window walk-forward: one refit per origin month, trained only "
            "on rows whose target month precedes the origin. Headline keys are the "
            "pre-shock window; CIs are moving-block bootstrap (block = horizon)."
        ),
        "runtime_seconds": round(runtime, 1),
        "results": results,
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"Wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
