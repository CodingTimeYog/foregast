"""
XGBoost fertilizer price forecasting model.
Trains three separate models — one per horizon (t1=30d, t2=60d, t3=90d).
Uses walk-forward (time-series) cross-validation to prevent data leakage.
"""

import os
import json
import pickle
import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import mean_absolute_error
import xgboost as xgb



from src.features.engineer import FEATURE_COLS, TARGET_COLS
from src.models.baselines import (
    COIN_FLIP_ACC,
    actual_direction,
    direction_accuracy_report,
    directional_hits,
    majority_direction,
    persistence_direction,
)
from src.models.splits import holdout_split, recency_weights, shock_mask

_THIS      = os.path.dirname(os.path.abspath(__file__))
ROOT       = os.path.normpath(os.path.join(_THIS, "..", "..", ".."))
MODELS_DIR = os.path.join(ROOT, "data", "models")

import wandb
from dotenv import load_dotenv
load_dotenv(os.path.join(ROOT, ".env"))

# Chronological evaluation boundaries.
# HOLDOUT_START: first feature-row month of the held-out test window (~15% of
# trainable rows by time). Everything from here on is never seen in training.
# SHOCK_TARGET_START: test observations whose TARGET month falls on/after this
# date are the 2026 supply-shock (out-of-distribution) stretch and are reported
# separately — headline metrics come from the pre-shock window only.
HOLDOUT_START      = "2022-01-01"
SHOCK_TARGET_START = "2026-01-01"

# Moving-block bootstrap for directional-accuracy CIs. Block length is the
# horizon in months (overlapping h-month windows), set per horizon in train().
BOOTSTRAP_N_RESAMPLES = 2000
BOOTSTRAP_SEED        = 42

# n_jobs=1 for reproducibility. XGBoost's multithreaded histogram building
# sums floats in an order that depends on the thread count, so the fitted trees
# change with it. n_jobs=-1 means "all cores", which differs between a laptop,
# the Docker container, and CI: same code + data + seed gave t3 holdout
# directional accuracy of 64% vs 69% depending on thread count. A fixed seed is
# not enough; the thread count must be fixed too.
XGB_PARAMS = {
    "n_estimators":     100,
    "max_depth":        5,
    "learning_rate":    0.05,
    "subsample":        0.8,
    "colsample_bytree": 0.8,
    "min_child_weight": 2,
    "objective":        "reg:squarederror", # <--- Must be squarederror for prices
    "random_state":     42,
    "n_jobs":           1,                   # see comment above — do not set to -1
}

XGB_CLF_PARAMS = {
    "n_estimators":     100,     # Less trees
    "max_depth":        5,       # STUMPS: Forces the model to only look at massive momentum trends
    "learning_rate":    0.05,
    "subsample":        0.8,
    "colsample_bytree": 0.8,
    "objective":        "binary:logistic",
    "random_state":     42,
    "n_jobs":           1,       # same reproducibility reason as XGB_PARAMS
}

def _rmse(y_true, y_pred):
    return float(np.sqrt(np.mean((np.array(y_true) - np.array(y_pred)) ** 2)))


def _directional_accuracy(y_true, y_pred, y_prev):
    """Fraction of periods where the predicted direction matches the actual direction."""
    actual_dir = np.sign(np.array(y_true) - np.array(y_prev))
    pred_dir   = np.sign(np.array(y_pred) - np.array(y_prev))
    mask = actual_dir != 0
    if mask.sum() == 0:
        return 0.5
    return float(np.mean(actual_dir[mask] == pred_dir[mask]))


def walk_forward_cv_residuals(X: pd.DataFrame, y: pd.Series, weights: np.ndarray) -> np.ndarray:
    """Out-of-sample residuals from TimeSeriesSplit(5, gap=1) inside the rows
    given (the training pool). These set the served Monte Carlo band."""
    tscv = TimeSeriesSplit(n_splits=5, gap=1)
    residuals: list[float] = []
    for tr_idx, vl_idx in tscv.split(X):
        X_tr, X_vl = X.iloc[tr_idx], X.iloc[vl_idx]
        y_tr, y_vl = y.iloc[tr_idx], y.iloc[vl_idx]
        m = xgb.XGBRegressor(**XGB_PARAMS)
        m.fit(X_tr, y_tr, sample_weight=weights[tr_idx], eval_set=[(X_vl, y_vl)], verbose=False)
        residuals.extend((y_vl.values - m.predict(X_vl)).tolist())
    return np.asarray(residuals)


def fit_direction_classifier(X, target, urea, labels, sample_weight, params: dict | None = None):
    """Fit the direction classifier on rows with a defined direction only.

    A row whose target equals urea at t has no direction, so it is dropped
    from training. That is the same tie rule _directional_accuracy uses when
    scoring. (dir_t{h} labels such rows 0/"down"; training on them taught the
    classifier that a flat month is a fall.)"""
    keep = np.asarray(target) != np.asarray(urea)
    return xgb.XGBClassifier(**(params or XGB_CLF_PARAMS)).fit(
        X[keep], labels[keep], sample_weight=np.asarray(sample_weight)[keep]
    )


def _clf_accuracy(clf_pred, clf_true, actual_dir) -> float:
    """Classifier accuracy with the same tie rule as _directional_accuracy:
    points whose actual change is exactly 0 are not scored."""
    scored = np.asarray(actual_dir) != 0
    if not scored.any():
        return 0.5
    return float(np.mean(np.asarray(clf_pred)[scored] == np.asarray(clf_true)[scored]))


def _holdout_metrics(
    *,
    horizon: int,
    suffix: str,
    y_true: np.ndarray,
    preds: np.ndarray,
    y_prev: np.ndarray,
    clf_pred: np.ndarray,
    clf_true: np.ndarray,
    majority_preds: np.ndarray,
    persist_dir: np.ndarray,
    shock: np.ndarray,
) -> tuple[dict, dict]:
    """Score one set of out-of-sample predictions (the single-cutoff holdout,
    or the stacked walk-forward predictions) and return (metadata entries,
    per-window summaries). Keys are test_<metric>[_full|_shock]{suffix}_t{h},
    so suffix="" reproduces the original single-cutoff key names exactly.

    Directional baselines use the same rows, horizon, and tie rule as dir_acc.
    The pre-shock window also gets block-bootstrap CIs; the shock bucket is
    too small for a meaningful interval."""
    pre = ~shock
    actual_dir = actual_direction(y_true, y_prev)
    model_dir  = np.sign(preds - y_prev)

    def _baseline_acc(pred: np.ndarray, mask: np.ndarray) -> float:
        hits = directional_hits(actual_dir[mask], pred[mask])
        return float(hits.mean()) if len(hits) else 0.5

    def _window_metrics(mask: np.ndarray) -> dict:
        return {
            "rmse":    _rmse(y_true[mask], preds[mask]),
            "mae":     float(mean_absolute_error(y_true[mask], preds[mask])),
            "dir_acc": _directional_accuracy(y_true[mask], preds[mask], y_prev[mask]),
            "clf_acc": _clf_accuracy(clf_pred[mask], clf_true[mask], actual_dir[mask]),
            "dir_acc_majority":    _baseline_acc(majority_preds, mask),
            "dir_acc_persistence": _baseline_acc(persist_dir, mask),
        }

    m_pre   = _window_metrics(pre)
    m_full  = _window_metrics(np.ones(len(y_true), dtype=bool))
    m_shock = _window_metrics(shock) if shock.any() else None

    bl = direction_accuracy_report(
        actual_dir[pre],
        {"model": model_dir[pre], "majority": majority_preds[pre], "persistence": persist_dir[pre]},
        reference="model",
        block_len=horizon,
        n_resamples=BOOTSTRAP_N_RESAMPLES,
        seed=BOOTSTRAP_SEED,
    )
    assert np.isclose(bl["methods"]["model"]["acc"], m_pre["dir_acc"]), (
        "baseline report scored a different set of points than dir_acc"
    )

    def k(name: str) -> str:
        return f"{name}{suffix}_t{horizon}"

    out = {
        k("test_rmse"):    m_pre["rmse"],
        k("test_mae"):     m_pre["mae"],
        k("test_dir_acc"): m_pre["dir_acc"],
        k("test_clf_acc"): m_pre["clf_acc"],
        k("n_test_preshock"): int(pre.sum()),
        k("n_test_shock"):    int(shock.sum()),
        k("test_dir_acc_coinflip"):    COIN_FLIP_ACC,
        k("test_dir_acc_majority"):    m_pre["dir_acc_majority"],
        k("test_dir_acc_persistence"): m_pre["dir_acc_persistence"],
        k("n_persistence_zero_change"): int((persist_dir[pre] == 0).sum()),
        k("test_up_rate"):        bl["up_rate"],
        k("n_test_dir_scored"):   bl["n"],
        k("n_effective_windows"): bl["n_effective_windows"],
    }
    for name, ci_key in (("model", "test_dir_acc"),
                         ("majority", "test_dir_acc_majority"),
                         ("persistence", "test_dir_acc_persistence")):
        out[k(f"{ci_key}_ci95_lo")] = bl["methods"][name]["ci95_lo"]
        out[k(f"{ci_key}_ci95_hi")] = bl["methods"][name]["ci95_hi"]
    for name, d in bl["diffs"].items():
        out[k(f"test_dir_acc_diff_{name}")]         = d["diff"]
        out[k(f"test_dir_acc_diff_{name}_ci95_lo")] = d["ci95_lo"]
        out[k(f"test_dir_acc_diff_{name}_ci95_hi")] = d["ci95_hi"]
    for window, m in (("full", m_full), ("shock", m_shock)):
        if m is None:
            continue
        out[k(f"test_rmse_{window}")]    = m["rmse"]
        out[k(f"test_mae_{window}")]     = m["mae"]
        out[k(f"test_dir_acc_{window}")] = m["dir_acc"]
        out[k(f"test_clf_acc_{window}")] = m["clf_acc"]
        out[k(f"test_dir_acc_majority_{window}")]    = m["dir_acc_majority"]
        out[k(f"test_dir_acc_persistence_{window}")] = m["dir_acc_persistence"]

    return out, {"pre": m_pre, "full": m_full, "shock": m_shock, "bl": bl}


def _format_baselines(bl: dict) -> str:
    return (
        f"n={bl['n']}, ~{bl['n_effective_windows']:.0f} independent windows | "
        + " | ".join(
            f"{k} {v['acc']*100:.0f}% [{v['ci95_lo']*100:.0f}, {v['ci95_hi']*100:.0f}]"
            for k, v in bl["methods"].items()
        )
        + " | " + " | ".join(
            f"model-{k} {d['diff']*100:+.0f}pt [{d['ci95_lo']*100:+.0f}, {d['ci95_hi']*100:+.0f}]"
            for k, d in bl["diffs"].items()
        )
    )


def add_direction_labels(df: pd.DataFrame) -> pd.DataFrame:
    """Add dir_t{h} classifier labels: did urea rise between now and the
    target month? Ties (no change) are labelled 0 here; production training
    and scoring drop them (fit_direction_classifier, _clf_accuracy). The
    fixed-protocol experiment in scripts/run_direction_experiment.py uses
    these labels as-is, as its protocol specifies, so this function is
    unchanged."""
    for horizon in [1, 2, 3]:
        df.loc[:, f"dir_t{horizon}"] = (df[f"target_urea_t{horizon}"] > df["urea"]).astype(int)
    return df


def train(feature_store: pd.DataFrame) -> dict:
    """
    Trains 3 XGBoost regressors (price level) + 3 XGBoost classifiers (direction)
    and saves models + metadata.

    Evaluation protocol (chronological, no shuffling):
      Training pool : first trainable month -> HOLDOUT_START - 1, additionally
                      purged per horizon so no training row's forward target
                      (month + horizon) lands inside the holdout window.
      Test holdout  : feature rows from HOLDOUT_START onward — strictly after
                      the training pool, never touched during training or CV.
      Within the holdout, observations are bucketed by TARGET month:
        pre-shock (target <= 2025-12) -> headline test_* metrics
        shock     (target >= SHOCK_TARGET_START) -> *_shock_* metrics, reported
                  separately as an out-of-distribution stretch (small n).
      *_full_* metrics cover the whole holdout for reference.

    Directional baselines (src.models.baselines) are scored on the same rows:
    coin flip (0.5), majority direction of the training pool, and persistence
    (sign of the past h-month change). The pre-shock window also gets 95%
    moving-block bootstrap CIs (block = horizon) for the model, each baseline,
    and the paired model-minus-baseline differences.

    Expanding-window walk-forward evaluation is an offline job, not part of
    this serving refresh: see scripts/evaluate_walkforward.py.

    Walk-forward CV (TimeSeriesSplit, 5 folds) runs inside the training pool.
    Its out-of-sample residuals feed the served Monte Carlo band:
    residual_mean/std_t{h} == cv_residual_mean/std_t{h}. The pre-shock
    holdout residuals are kept as holdout_residual_mean/std_t{h} for
    reference only. Using them for the band would mean estimating its width
    on the same window its coverage is checked against.

    Deployed artifacts: after evaluation, models are refit on the FULL
    trainable history (training pool + holdout) with the same recency
    weighting, and those refit models are what gets pickled. All metadata
    metrics refer to the pre-refit chronological-holdout evaluation.

    Recency weighting: training observations are weighted linearly from 1.0
    (oldest) to 1.5 (newest month in the training pool).
    """
    os.makedirs(MODELS_DIR, exist_ok=True)

    # Only rows where ALL features AND ALL targets are defined
    df_train = feature_store.dropna(subset=FEATURE_COLS + TARGET_COLS).copy()

    # Direction labels: did urea rise between now and the target month?
    add_direction_labels(df_train)

    holdout_start = pd.Timestamp(HOLDOUT_START)
    shock_start   = pd.Timestamp(SHOCK_TARGET_START)

    metadata = {
        "training_window_start": df_train.index.min().strftime("%Y-%m"),
        # Nominal boundary; per-horizon purge trims up to `horizon` further months.
        "training_window_end":   (holdout_start - pd.DateOffset(months=1)).strftime("%Y-%m"),
        "holdout_start":         holdout_start.strftime("%Y-%m"),
        "holdout_end":           df_train.index.max().strftime("%Y-%m"),
        "shock_target_start":    shock_start.strftime("%Y-%m"),
        "feature_cols":          FEATURE_COLS,
    }

    for horizon, target_col in enumerate(TARGET_COLS, start=1):
        wandb.init(
            project="foregast",
            name=f"t{horizon}_{pd.Timestamp.now().strftime('%Y%m%d_%H%M%S')}",
            config={
                "horizon_days":     horizon * 30,
                "xgb_params":       XGB_PARAMS,
                "n_cv_splits":      5,
                "test_size":        0.15,
                "training_start":   "1997-01",
            },
            reinit="finish_previous",
        )

        y_reg = df_train[target_col]
        y_clf = df_train[f"dir_t{horizon}"]
        X     = df_train[FEATURE_COLS]

        # Chronological split. Training rows are additionally purged so their
        # forward-looking target (month + horizon) lands strictly before the
        # holdout window — otherwise boundary rows train on test-period prices.
        train_mask, test_mask = holdout_split(X.index, horizon, holdout_start)

        X_tv,   y_tv,   y_tv_cl    = X[train_mask], y_reg[train_mask], y_clf[train_mask]
        X_test, y_test, y_test_dir = X[test_mask],  y_reg[test_mask],  y_clf[test_mask]

        weights_tv = recency_weights(X_tv.index)

        cv_residuals = walk_forward_cv_residuals(X_tv, y_tv, weights_tv)

        # Evaluation regressor / classifier — fit on the training pool only,
        # so holdout metrics below are genuinely out-of-sample.
        model = xgb.XGBRegressor(**XGB_PARAMS)
        model.fit(X_tv, y_tv, sample_weight=weights_tv)

        clf = fit_direction_classifier(
            X_tv, y_tv, df_train.loc[X_tv.index, "urea"], y_tv_cl, weights_tv
        )

# --- Evaluate on the chronological holdout ---
        test_preds  = model.predict(X_test)
        dir_preds   = clf.predict(X_test)
        y_prev      = df_train.loc[X_test.index, "urea"].values

        # Bucket test observations by TARGET month: a late-2025 feature row
        # predicting into 2026 belongs to the shock stretch.
        shock = shock_mask(X_test.index, horizon, shock_start)
        pre   = ~shock

        y_prev_tv = df_train.loc[X_tv.index, "urea"].values
        maj_dir   = majority_direction(y_tv.values, y_prev_tv)
        entries, ev = _holdout_metrics(
            horizon=horizon,
            suffix="",
            y_true=y_test.values,
            preds=test_preds,
            y_prev=y_prev,
            clf_pred=dir_preds,
            clf_true=y_test_dir.values,
            majority_preds=np.full(len(X_test), maj_dir),
            persist_dir=persistence_direction(feature_store["urea"], X_test.index, lookback_months=horizon),
            shock=shock,
        )
        metadata.update(entries)
        metadata[f"majority_direction_t{horizon}"] = maj_dir
        m_pre, m_full, m_shock, bl = ev["pre"], ev["full"], ev["shock"], ev["bl"]

        # Served Monte Carlo band: out-of-sample residuals from the walk-forward
        # CV over the training pool. This is the band check_mc_coverage.py
        # validates against the holdout (80% nominal).
        cv_res = np.asarray(cv_residuals)
        metadata[f"cv_residual_mean_t{horizon}"] = float(cv_res.mean())
        metadata[f"cv_residual_std_t{horizon}"]  = float(cv_res.std())
        metadata[f"residual_mean_t{horizon}"] = metadata[f"cv_residual_mean_t{horizon}"]
        metadata[f"residual_std_t{horizon}"]  = metadata[f"cv_residual_std_t{horizon}"]

        # Pre-shock holdout residuals — reference only, NOT used for the band
        # (fit on the window the band would be checked against).
        holdout_res = y_test.values[pre] - test_preds[pre]
        metadata[f"holdout_residual_mean_t{horizon}"] = float(holdout_res.mean())
        metadata[f"holdout_residual_std_t{horizon}"]  = float(holdout_res.std())

        wandb.log({
            "horizon":                horizon,
            "horizon_days":           horizon * 30,
            "test_rmse":              m_pre["rmse"],
            "test_mae":               m_pre["mae"],
            "directional_acc":        m_pre["dir_acc"],
            "clf_acc":                m_pre["clf_acc"],
            "dir_acc_majority":       m_pre["dir_acc_majority"],
            "dir_acc_persistence":    m_pre["dir_acc_persistence"],
            "dir_acc_ci95_lo":        bl["methods"]["model"]["ci95_lo"],
            "dir_acc_ci95_hi":        bl["methods"]["model"]["ci95_hi"],
            "test_rmse_full":         m_full["rmse"],
            "test_rmse_shock":        m_shock["rmse"] if m_shock else None,
            "n_test_preshock":        int(pre.sum()),
            "n_test_shock":           int(shock.sum()),
            "residual_std":           metadata[f"residual_std_t{horizon}"],
            "residual_mean":          metadata[f"residual_mean_t{horizon}"],
            "cv_residual_std":        metadata[f"cv_residual_std_t{horizon}"],
        })
        wandb.finish()

        # Deployed artifacts: refit on ALL trainable rows (train + holdout) so
        # the served forecast uses the full history. The metrics stored above
        # were measured on the chronological holdout BEFORE this refit and are
        # the honest estimate of this configuration's out-of-sample error.
        weights_all = recency_weights(X.index)

        model = xgb.XGBRegressor(**XGB_PARAMS)
        model.fit(X, y_reg, sample_weight=weights_all)
        clf = fit_direction_classifier(X, y_reg, df_train["urea"], y_clf, weights_all)

        with open(os.path.join(MODELS_DIR, f"xgb_urea_t{horizon}.pkl"), "wb") as f:
            pickle.dump(model, f)
        with open(os.path.join(MODELS_DIR, f"xgb_dir_t{horizon}.pkl"), "wb") as f:
            pickle.dump(clf, f)

        print(
            f"  t{horizon}: pre-shock rmse=${m_pre['rmse']:.1f} "
            f"dir_acc={m_pre['dir_acc']*100:.0f}% clf_acc={m_pre['clf_acc']*100:.0f}% "
            f"(n={int(pre.sum())}) | full rmse=${m_full['rmse']:.1f} | "
            f"shock rmse={'$' + format(m_shock['rmse'], '.1f') if m_shock else 'n/a'} "
            f"(n={int(shock.sum())})"
        )
        print(f"      dir_acc baselines: {_format_baselines(bl)}")

    meta_path = os.path.join(MODELS_DIR, "model_metadata.json")
    with open(meta_path, "w") as f:
        json.dump(metadata, f, indent=2)

    print(f"Models saved -> {MODELS_DIR}")
    return metadata


def load_models() -> tuple[dict, dict]:
    """
    Returns (models_dict, metadata).
    models_dict keys: 't1','t2','t3' (regressors) and 'dir_t1','dir_t2','dir_t3' (classifiers).
    """
    models = {}
    for h in [1, 2, 3]:
        with open(os.path.join(MODELS_DIR, f"xgb_urea_t{h}.pkl"), "rb") as f:
            models[f"t{h}"] = pickle.load(f)
        clf_path = os.path.join(MODELS_DIR, f"xgb_dir_t{h}.pkl")
        if os.path.exists(clf_path):
            with open(clf_path, "rb") as f:
                models[f"dir_t{h}"] = pickle.load(f)

    meta_path = os.path.join(MODELS_DIR, "model_metadata.json")
    with open(meta_path) as f:
        metadata = json.load(f)

    return models, metadata


def predict(models: dict, feature_row: pd.DataFrame) -> dict:
    """
    Given a single-row DataFrame with FEATURE_COLS, returns point forecasts
    and direction probabilities from the classifier.
    """
    X = feature_row[FEATURE_COLS]
    result = {
        "t1": float(models["t1"].predict(X)[0]),
        "t2": float(models["t2"].predict(X)[0]),
        "t3": float(models["t3"].predict(X)[0]),
    }
    # Add classifier probability of price going UP (class 1)
    for h in [1, 2, 3]:
        key = f"dir_t{h}"
        if key in models:
            prob_up = float(models[key].predict_proba(X)[0][1])
            result[f"prob_up_t{h}"] = prob_up
    return result
