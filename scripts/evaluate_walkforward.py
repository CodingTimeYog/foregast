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

Usage (from project root):
    python scripts/evaluate_walkforward.py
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
from src.models.baselines import majority_direction, persistence_direction  # noqa: E402
from src.models.forecaster import (  # noqa: E402
    SHOCK_TARGET_START,
    XGB_PARAMS,
    _format_baselines,
    _holdout_metrics,
    add_direction_labels,
    fit_direction_classifier,
)
from src.models.splits import (  # noqa: E402
    purged_train_mask,
    recency_weights,
    shock_mask,
    walk_forward_origins,
)

# Fixed at 2015-01 BEFORE any walk-forward result was seen, so the start date
# is not chosen to flatter the metric. Do not tune it.
WF_EVAL_START = "2015-01-01"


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


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default=os.path.join(ROOT, "docs", "walkforward_report.json"))
    args = parser.parse_args()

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
