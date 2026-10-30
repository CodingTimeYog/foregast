"""
Pre-registered direction-model experiment — docs/experiment_protocol.md.

Two stages:
  --stage dev   (default) Every row whose target month is 2022-01 or later
                is dropped before any fitting or scoring, so no 2022+
                outcome can influence (or be seen in) these results.
  --stage final The one-shot final test (protocol step C3). It evaluates ONLY
                the model the dev stage selected for each horizon, read from
                the committed docs/direction_experiment_dev.json, on origins
                2022-01 -> latest pre-shock. Run once, after the dev
                selection is approved. Do not re-run it to try alternatives.

Candidates (all walk-forward, one refit per origin, fixed hyperparameters):
  E0  XGBoost regressor, direction = sign(yhat - urea_t)   accuracy only
  E1  XGBoost classifier (production params)               Brier-eligible
  E2  L2 logistic regression on SMALL_FEATURES, scaler fit per fold
  E3  shallow regularized XGBoost classifier on SMALL_FEATURES
  E4  E2 with abstention when |p - 0.5| < ABSTAIN_BAND     not eligible

Usage (from project root):
    python scripts/run_direction_experiment.py                  # dev
    python scripts/run_direction_experiment.py --stage final    # once, after approval
"""

import argparse
import json
import os
import sys
import time
import warnings
from typing import Callable

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.join(ROOT, "backend"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from evaluate_walkforward import WF_EVAL_START, walk_forward  # noqa: E402
from src.features.engineer import FEATURE_COLS, TARGET_COLS, load_feature_store  # noqa: E402
from src.models.baselines import (  # noqa: E402
    COIN_FLIP_ACC,
    actual_direction,
    block_bootstrap_indices,
    persistence_direction,
)
from src.models.forecaster import (  # noqa: E402
    BOOTSTRAP_N_RESAMPLES,
    BOOTSTRAP_SEED,
    SHOCK_TARGET_START,
    XGB_CLF_PARAMS,
    XGB_PARAMS,
    add_direction_labels,
)
from src.models.splits import target_months, walk_forward_origins  # noqa: E402

# ── Pre-registered constants (docs/experiment_protocol.md) — do not edit ──────
DEV_TARGET_END = pd.Timestamp("2022-01-01")     # dev targets strictly before this
FINAL_START    = pd.Timestamp("2022-01-01")     # first final-test origin

SMALL_FEATURES = [
    "urea_mom_1m", "urea_mom_3m", "urea_zscore_12m",
    "ng_mom_3m", "ng_mom_6m", "storage_zscore",
    "season_q1", "season_q2", "season_q3", "season_q4",
]

# L2 logistic regression, C=1.0. L2 is sklearn's default penalty in every
# version; the explicit penalty="l2" in the protocol is omitted because
# sklearn 1.8+ deprecates the argument (removed in 1.10). Same model.
E2_LR_PARAMS = {"C": 1.0, "solver": "lbfgs", "max_iter": 1000}

E3_PARAMS = {
    "max_depth":        2,
    "min_child_weight": 20,
    "n_estimators":     200,
    "learning_rate":    0.03,
    "subsample":        0.8,
    "colsample_bytree": 0.8,
    "reg_lambda":       10.0,
    "objective":        "binary:logistic",
    "random_state":     42,
    "n_jobs":           1,
}

ABSTAIN_BAND = 0.10
ELIGIBLE = ("E1", "E2", "E3")


# ── Candidate models: fit on a fold's training rows, score the origin row ───

def fit_e0(train_rows: pd.DataFrame, w: np.ndarray, horizon: int):
    return xgb.XGBRegressor(**XGB_PARAMS).fit(
        train_rows[FEATURE_COLS], train_rows[f"target_urea_t{horizon}"], sample_weight=w
    )


def fit_e1(train_rows: pd.DataFrame, w: np.ndarray, horizon: int):
    return xgb.XGBClassifier(**XGB_CLF_PARAMS).fit(
        train_rows[FEATURE_COLS], train_rows[f"dir_t{horizon}"], sample_weight=w
    )


def fit_e2(train_rows: pd.DataFrame, w: np.ndarray, horizon: int) -> Pipeline:
    """StandardScaler inside the Pipeline, so its mean/std come from this
    fold's training rows only; the origin row is transformed with them."""
    pipe = Pipeline([("scale", StandardScaler()), ("lr", LogisticRegression(**E2_LR_PARAMS))])
    return pipe.fit(train_rows[SMALL_FEATURES], train_rows[f"dir_t{horizon}"], lr__sample_weight=w)


def fit_e3(train_rows: pd.DataFrame, w: np.ndarray, horizon: int):
    return xgb.XGBClassifier(**E3_PARAMS).fit(
        train_rows[SMALL_FEATURES], train_rows[f"dir_t{horizon}"], sample_weight=w
    )


# name -> (fit, feature columns, output kind)
CANDIDATES: dict[str, tuple[Callable, list[str], str]] = {
    "E0": (fit_e0, FEATURE_COLS,   "regressor"),
    "E1": (fit_e1, FEATURE_COLS,   "classifier"),
    "E2": (fit_e2, SMALL_FEATURES, "classifier"),
    "E3": (fit_e3, SMALL_FEATURES, "classifier"),
}


def candidate_fit_predict(name: str, horizon: int):
    fit, cols, kind = CANDIDATES[name]

    def fit_predict(train_rows: pd.DataFrame, row: pd.DataFrame, w: np.ndarray) -> dict:
        model = fit(train_rows, w, horizon)
        if kind == "regressor":
            yhat = float(model.predict(row[cols])[0])
            return {"dir": float(np.sign(yhat - row["urea"].iloc[0])), "prob_up": None}
        p = float(model.predict_proba(row[cols])[0][1])
        return {"dir": 1.0 if p > 0.5 else -1.0, "prob_up": p}

    return fit_predict


# ── Dev window ───────────────────────────────────────────────────────────────

def dev_frame(df_train: pd.DataFrame, horizon: int) -> tuple[pd.DataFrame, pd.DatetimeIndex]:
    """Drop every row whose target month is on/after DEV_TARGET_END, then
    take walk-forward origins from WF_EVAL_START. Nothing downstream ever
    receives a 2022+ outcome."""
    keep = target_months(df_train.index, horizon) < DEV_TARGET_END
    df_dev = df_train[np.asarray(keep)]
    origins = walk_forward_origins(df_dev.index, pd.Timestamp(WF_EVAL_START))
    assert (target_months(origins, horizon) < DEV_TARGET_END).all()
    return df_dev, origins


# ── Scoring ──────────────────────────────────────────────────────────────────

def _ci95(samples: np.ndarray) -> list[float]:
    lo, hi = np.quantile(samples, [0.025, 0.975])
    return [float(lo), float(hi)]


def brier_score(prob_up: np.ndarray, actual: np.ndarray) -> float:
    """Mean (p_up - 1[actual up])^2 over points with a non-zero actual change."""
    scored = actual != 0
    return float(np.mean((prob_up[scored] - (actual[scored] > 0)) ** 2))


def score_horizon(
    actual: np.ndarray,
    dirs: dict[str, np.ndarray],
    probs: dict[str, np.ndarray],
    horizon: int,
) -> dict:
    """Accuracy + CI for every method in `dirs`, Brier for every method in
    `probs`, paired accuracy diffs of each candidate vs persistence and vs
    majority, and the E4 abstention result — all on one shared set of
    block-bootstrap indices over the scored (non-zero actual) points."""
    scored = actual != 0
    a = actual[scored]
    idx = block_bootstrap_indices(len(a), horizon, BOOTSTRAP_N_RESAMPLES, BOOTSTRAP_SEED)
    hits = {k: (d[scored] == a).astype(float) for k, d in dirs.items()}
    boot = {k: h[idx].mean(axis=1) for k, h in hits.items()}

    out: dict = {
        "n": int(scored.sum()),
        "n_effective_windows": scored.sum() / horizon,
        "up_rate": float(np.mean(a > 0)),
        "n_persistence_zero_change": int((dirs["persistence"][scored] == 0).sum()),
        "methods": {},
    }
    for k in dirs:
        row = {"acc": float(hits[k].mean()), "acc_ci95": _ci95(boot[k])}
        if k in probs:
            row["brier"] = brier_score(probs[k], actual)
        if k.startswith("E"):
            for base in ("persistence", "majority"):
                row[f"diff_vs_{base}"] = float(hits[k].mean() - hits[base].mean())
                row[f"diff_vs_{base}_ci95"] = _ci95(boot[k] - boot[base])
        out["methods"][k] = row
    out["methods"]["coin_flip"] = {"acc": COIN_FLIP_ACC}

    # E4: E2 probabilities with an abstention band.
    p = probs["E2"][scored]
    act_on = np.abs(p - 0.5) >= ABSTAIN_BAND
    e4_hits = np.where(act_on, (np.where(p > 0.5, 1.0, -1.0) == a).astype(float), np.nan)
    pers_on = np.where(act_on, hits["persistence"], np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)       # resamples with zero acted-on points
        e4_boot = np.nanmean(e4_hits[idx], axis=1)
    e4_boot = e4_boot[~np.isnan(e4_boot)]
    out["E4"] = {
        "acc_on_acted": float(np.nanmean(e4_hits)) if act_on.any() else None,
        "acc_on_acted_ci95": _ci95(e4_boot) if len(e4_boot) else None,
        "abstention_rate": float(1 - act_on.mean()),
        "n_acted": int(act_on.sum()),
        # Not pre-registered; context only: persistence on the same acted-on points.
        "persistence_acc_on_same_points": float(np.nanmean(pers_on)) if act_on.any() else None,
    }
    return out


def select(scores: dict) -> dict:
    """Protocol selection rule: among E1-E3 whose paired accuracy CI vs
    persistence has lower bound > 0, the lowest dev Brier; else persistence."""
    clears = [k for k in ELIGIBLE if scores["methods"][k]["diff_vs_persistence_ci95"][0] > 0]
    if not clears:
        return {"selected": "persistence", "cleared_bar": []}
    best = min(clears, key=lambda k: scores["methods"][k]["brier"])
    return {"selected": best, "cleared_bar": clears}


def run_dev(df_train: pd.DataFrame, horizon: int) -> dict:
    df_dev, origins = dev_frame(df_train, horizon)
    dirs: dict[str, np.ndarray] = {}
    probs: dict[str, np.ndarray] = {}
    majority = None
    for name in CANDIDATES:
        outs, maj = walk_forward(df_dev, horizon, origins, candidate_fit_predict(name, horizon))
        dirs[name] = np.asarray([o["dir"] for o in outs])
        if CANDIDATES[name][2] == "classifier":
            probs[name] = np.asarray([o["prob_up"] for o in outs])
        majority = maj
    dirs["persistence"] = persistence_direction(df_dev["urea"], origins, lookback_months=horizon)
    dirs["majority"] = majority.astype(float)

    actual = actual_direction(
        df_dev.loc[origins, f"target_urea_t{horizon}"].values, df_dev.loc[origins, "urea"].values
    )
    scores = score_horizon(actual, dirs, probs, horizon)
    scores["origins"] = [origins.min().strftime("%Y-%m"), origins.max().strftime("%Y-%m")]
    scores["n_origins"] = len(origins)
    scores["selection"] = select(scores)
    return scores


# ── Final test (protocol step C3) ──────────────────────────────────────────────

def final_frame(df_train: pd.DataFrame, horizon: int) -> tuple[pd.DataFrame, pd.DatetimeIndex]:
    """Final-test origins: FINAL_START -> latest origin whose target month is
    before the shock window. Rows with a shock-window target are dropped
    entirely, so the 2026 out-of-distribution stretch never enters."""
    pre_shock = np.asarray(target_months(df_train.index, horizon) < pd.Timestamp(SHOCK_TARGET_START))
    df_final = df_train[pre_shock]
    origins = df_final.index[df_final.index >= FINAL_START]
    return df_final, origins


def score_final(
    actual: np.ndarray,
    dirs: dict[str, np.ndarray],
    probs: dict[str, np.ndarray],
    selected: str,
    horizon: int,
) -> dict:
    """Accuracy + CI per method, Brier for the selected model if it has
    probabilities, and paired diffs of the selected model vs each baseline
    (persistence vs majority when persistence is the selected model)."""
    scored = actual != 0
    a = actual[scored]
    idx = block_bootstrap_indices(len(a), horizon, BOOTSTRAP_N_RESAMPLES, BOOTSTRAP_SEED)
    hits = {k: (d[scored] == a).astype(float) for k, d in dirs.items()}
    boot = {k: h[idx].mean(axis=1) for k, h in hits.items()}

    out: dict = {
        "selected": selected,
        "n": int(scored.sum()),
        "n_effective_windows": scored.sum() / horizon,
        "up_rate": float(np.mean(a > 0)),
        "n_persistence_zero_change": int((dirs["persistence"][scored] == 0).sum()),
        "methods": {k: {"acc": float(h.mean()), "acc_ci95": _ci95(boot[k])} for k, h in hits.items()},
        "diffs": {},
    }
    out["methods"]["coin_flip"] = {"acc": COIN_FLIP_ACC}
    if selected in probs:
        out["methods"][selected]["brier"] = brier_score(probs[selected], actual)
    for base in [k for k in dirs if k != selected]:
        out["diffs"][f"{selected}_minus_{base}"] = {
            "diff": float(hits[selected].mean() - hits[base].mean()),
            "ci95": _ci95(boot[selected] - boot[base]),
        }
    return out


def run_final(df_train: pd.DataFrame, horizon: int, selected: str) -> dict:
    df_final, origins = final_frame(df_train, horizon)
    dirs: dict[str, np.ndarray] = {}
    probs: dict[str, np.ndarray] = {}
    if selected == "persistence":
        # No model to fit; the loop still recomputes the per-fold majority.
        _, maj = walk_forward(df_final, horizon, origins, lambda train_rows, row, w: {})
    else:
        outs, maj = walk_forward(df_final, horizon, origins, candidate_fit_predict(selected, horizon))
        dirs[selected] = np.asarray([o["dir"] for o in outs])
        if CANDIDATES[selected][2] == "classifier":
            probs[selected] = np.asarray([o["prob_up"] for o in outs])
    dirs["persistence"] = persistence_direction(df_final["urea"], origins, lookback_months=horizon)
    dirs["majority"] = maj.astype(float)

    actual = actual_direction(
        df_final.loc[origins, f"target_urea_t{horizon}"].values, df_final.loc[origins, "urea"].values
    )
    r = score_final(actual, dirs, probs, selected, horizon)
    r["origins"] = [origins.min().strftime("%Y-%m"), origins.max().strftime("%Y-%m")]
    r["n_origins"] = len(origins)
    return r


def _fmt(x: float) -> str:
    return f"{x*100:.1f}"


def _main_final(out_path: str) -> int:
    dev = json.load(open(os.path.join(ROOT, "docs", "direction_experiment_dev.json")))
    selections = {h: r["selection"]["selected"] for h, r in dev["results"].items()}

    t0 = time.perf_counter()
    fs = load_feature_store()
    df_train = add_direction_labels(fs.dropna(subset=FEATURE_COLS + TARGET_COLS).copy())

    results = {}
    for h in (1, 2, 3):
        r = run_final(df_train, h, selections[f"t{h}"])
        results[f"t{h}"] = r
        print(f"\n=== t{h} FINAL | selected {r['selected']} | origins {r['origins'][0]} -> {r['origins'][1]} "
              f"| n={r['n']} (~{r['n_effective_windows']:.0f} independent) | up-rate {_fmt(r['up_rate'])}% ===")
        for k, m in r["methods"].items():
            if "acc_ci95" in m:
                line = f"  {k:12s} acc {_fmt(m['acc'])} [{_fmt(m['acc_ci95'][0])}, {_fmt(m['acc_ci95'][1])}]"
                if "brier" in m:
                    line += f"  brier {m['brier']:.4f}"
                print(line)
        for k, d in r["diffs"].items():
            print(f"  {k:28s} {d['diff']*100:+.1f} [{d['ci95'][0]*100:+.1f}, {d['ci95'][1]*100:+.1f}]")
    runtime = time.perf_counter() - t0
    print(f"\nruntime: {runtime:.0f}s")

    payload = {
        "generated_by": "scripts/run_direction_experiment.py --stage final",
        "protocol": "docs/experiment_protocol.md",
        "stage": "final",
        "selections_from": "docs/direction_experiment_dev.json",
        "final_start": FINAL_START.strftime("%Y-%m"),
        "runtime_seconds": round(runtime, 1),
        "results": results,
    }
    with open(out_path, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"Wrote {out_path}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stage", choices=("dev", "final"), default="dev")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    if args.stage == "final":
        return _main_final(args.out or os.path.join(ROOT, "docs", "direction_experiment_final.json"))
    args.out = args.out or os.path.join(ROOT, "docs", "direction_experiment_dev.json")

    t0 = time.perf_counter()
    fs = load_feature_store()
    df_train = add_direction_labels(fs.dropna(subset=FEATURE_COLS + TARGET_COLS).copy())

    results = {}
    for h in (1, 2, 3):
        r = run_dev(df_train, h)
        results[f"t{h}"] = r
        print(f"\n=== t{h} dev | origins {r['origins'][0]} -> {r['origins'][1]} | n={r['n']} "
              f"(~{r['n_effective_windows']:.0f} independent) | up-rate {_fmt(r['up_rate'])}% ===")
        for k, m in r["methods"].items():
            if k == "coin_flip":
                continue
            line = f"  {k:12s} acc {_fmt(m['acc'])} [{_fmt(m['acc_ci95'][0])}, {_fmt(m['acc_ci95'][1])}]"
            if "brier" in m:
                line += f"  brier {m['brier']:.4f}"
            if "diff_vs_persistence" in m:
                for b in ("persistence", "majority"):
                    ci = m[f"diff_vs_{b}_ci95"]
                    line += f"  vs {b[:4]} {m[f'diff_vs_{b}']*100:+.1f} [{ci[0]*100:+.1f}, {ci[1]*100:+.1f}]"
            print(line)
        e4 = r["E4"]
        print(f"  E4 acted-on acc {e4['acc_on_acted']} | abstention {e4['abstention_rate']:.3f} | n_acted {e4['n_acted']}")
        print(f"  protocol selects: {r['selection']['selected']} (cleared bar: {r['selection']['cleared_bar']})")
    runtime = time.perf_counter() - t0
    print(f"\nruntime: {runtime:.0f}s")

    payload = {
        "generated_by": "scripts/run_direction_experiment.py",
        "protocol": "docs/experiment_protocol.md",
        "stage": "dev",
        "dev_target_end_exclusive": DEV_TARGET_END.strftime("%Y-%m"),
        "small_features": SMALL_FEATURES,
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
