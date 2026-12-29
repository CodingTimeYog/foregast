"""
Protocol v2 runner — docs/experiment_protocol_v2.md. DEV WINDOW ONLY.

Part A (bands)    : B0 naive (served) vs B1 model band without mean shift,
                    B2 naive width re-centred on the model point, B3
                    split-conformal width. Interval score, paired vs B0.
Part B (direction): E1 / E2 (v1, unchanged) and E1N / E2N (+ the five
                    NEW_FEATURE_COLS). Same scoring and selection as v1.

Every row whose target month is 2022-01 or later is dropped before any
fitting or scoring. There is no code path that scores 2022+; the
labeled second look is a separate step, run only after the dev tables are
reviewed.

Reuses v1's frozen code (scripts/run_direction_experiment.py) for the dev
window, the E1/E2 fits and score_horizon(), so v1's definitions apply as-is.

Usage (from project root):
    python scripts/run_experiment_v2.py
"""

import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.join(ROOT, "backend"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import run_direction_experiment as v1  # noqa: E402
from evaluate_walkforward import WF_EVAL_START, walk_forward  # noqa: E402
from src.features.engineer import FEATURE_COLS, TARGET_COLS, load_feature_store  # noqa: E402
from src.features.extra import NEW_FEATURE_COLS, build_extra_features, load_pinksheet_extra  # noqa: E402
from src.models.bands import (  # noqa: E402
    BAND_ALPHA,
    conformal_halfwidth,
    covered,
    interval_score,
    naive_band,
    recentred_naive_band,
)
from src.models.baselines import actual_direction, block_bootstrap_indices, persistence_direction  # noqa: E402
from src.models.forecaster import (  # noqa: E402
    BOOTSTRAP_N_RESAMPLES,
    BOOTSTRAP_SEED,
    XGB_CLF_PARAMS,
    XGB_PARAMS,
    add_direction_labels,
    walk_forward_cv_residuals,
)
from src.models.splits import target_months, target_window_origins  # noqa: E402
from src.simulation.monte_carlo import run_monte_carlo  # noqa: E402

DEV_TARGET_END = v1.DEV_TARGET_END              # 2022-01-01, exclusive
BAND_IDS = ("B0", "B1", "B2", "B3")
BAND_SELECTION_HORIZONS = (2, 3)
DIRECTION_ELIGIBLE = ("E1", "E1N", "E2", "E2N")


def _ci(samples: np.ndarray) -> list[float]:
    lo, hi = np.quantile(samples, [0.025, 0.975])
    return [float(lo), float(hi)]


# ── Part A: bands ────────────────────────────────────────────────────────────

def band_fit_predict(horizon: int):
    """All four bands for one origin, from that fold's training rows only."""
    target_col = f"target_urea_t{horizon}"

    def fit_predict(train_rows: pd.DataFrame, row: pd.DataFrame, w: np.ndarray) -> dict:
        X, y = train_rows[FEATURE_COLS], train_rows[target_col]
        cv = walk_forward_cv_residuals(X, y, w)
        pred = float(xgb.XGBRegressor(**XGB_PARAMS).fit(X, y, sample_weight=w).predict(row[FEATURE_COLS])[0])
        urea_t = float(row["urea"].iloc[0])
        tu, tt = train_rows["urea"].values, y.values

        stats = {f"residual_{s}_t{k}": v for k in (1, 2, 3) for s, v in (("mean", 0.0), ("std", float(cv.std())))}
        mc = run_monte_carlo({"current": urea_t, "t1": pred, "t2": pred, "t3": pred}, stats,
                             n_simulations=10_000, random_seed=BOOTSTRAP_SEED)
        c = conformal_halfwidth(cv)
        return {
            "B0": naive_band(tu, tt, urea_t),
            "B1": (mc[f"p10_t{horizon}"], mc[f"p90_t{horizon}"]),
            "B2": recentred_naive_band(tu, tt, pred),
            "B3": (pred - c, pred + c),
        }

    return fit_predict


def score_bands(y: np.ndarray, bands: dict[str, tuple[np.ndarray, np.ndarray]], horizon: int) -> dict:
    idx = block_bootstrap_indices(len(y), horizon, BOOTSTRAP_N_RESAMPLES, BOOTSTRAP_SEED)
    out: dict = {"n": int(len(y)), "n_effective_windows": len(y) / horizon, "alpha": BAND_ALPHA, "bands": {}}
    scores = {}
    for name, (lo, hi) in bands.items():
        cov = covered(lo, hi, y).astype(float)
        width = np.asarray(hi) - np.asarray(lo)
        s = interval_score(lo, hi, y)
        scores[name] = s
        out["bands"][name] = {
            "coverage": float(cov.mean()), "coverage_ci95": _ci(cov[idx].mean(axis=1)),
            "mean_width": float(width.mean()),
            "interval_score": float(s.mean()), "interval_score_ci95": _ci(s[idx].mean(axis=1)),
        }
    for name in bands:
        if name == "B0":
            continue
        d = scores[name] - scores["B0"]
        out["bands"][name]["is_diff_vs_B0"] = float(d.mean())
        out["bands"][name]["is_diff_vs_B0_ci95"] = _ci(d[idx].mean(axis=1))
    return out


def run_bands_dev(df_train: pd.DataFrame, horizon: int) -> dict:
    end = DEV_TARGET_END
    df_dev = df_train[np.asarray(target_months(df_train.index, horizon) < end)]
    origins = target_window_origins(df_dev.index, horizon, pd.Timestamp(WF_EVAL_START), end)
    outs, _ = walk_forward(df_dev, horizon, origins, band_fit_predict(horizon))
    y = df_dev.loc[origins, f"target_urea_t{horizon}"].values
    bands = {b: (np.asarray([o[b][0] for o in outs]), np.asarray([o[b][1] for o in outs])) for b in BAND_IDS}
    r = score_bands(y, bands, horizon)
    r["origins"] = [origins.min().strftime("%Y-%m"), origins.max().strftime("%Y-%m")]
    return r


def select_band(results: dict) -> dict:
    """Replace B0 only if the paired IS CI vs B0 is entirely below zero at
    BOTH t2 and t3; ties broken by the lowest mean of t2/t3 interval scores."""
    qualify = [
        b for b in BAND_IDS[1:]
        if all(results[f"t{h}"]["bands"][b]["is_diff_vs_B0_ci95"][1] < 0 for h in BAND_SELECTION_HORIZONS)
    ]
    if not qualify:
        return {"selected": "B0", "qualified": []}
    best = min(qualify, key=lambda b: np.mean(
        [results[f"t{h}"]["bands"][b]["interval_score"] for h in BAND_SELECTION_HORIZONS]))
    return {"selected": best, "qualified": qualify}


# ── Part B: direction ────────────────────────────────────────────────────────

def fit_e1n(train_rows: pd.DataFrame, w: np.ndarray, horizon: int):
    return xgb.XGBClassifier(**XGB_CLF_PARAMS).fit(
        train_rows[FEATURE_COLS + NEW_FEATURE_COLS], train_rows[f"dir_t{horizon}"], sample_weight=w
    )


def fit_e2n(train_rows: pd.DataFrame, w: np.ndarray, horizon: int) -> Pipeline:
    pipe = Pipeline([("scale", StandardScaler()), ("lr", LogisticRegression(**v1.E2_LR_PARAMS))])
    cols = v1.SMALL_FEATURES + NEW_FEATURE_COLS
    return pipe.fit(train_rows[cols], train_rows[f"dir_t{horizon}"], lr__sample_weight=w)


CANDIDATES = {
    "E1":  (v1.fit_e1, FEATURE_COLS),
    "E1N": (fit_e1n,   FEATURE_COLS + NEW_FEATURE_COLS),
    "E2":  (v1.fit_e2, v1.SMALL_FEATURES),
    "E2N": (fit_e2n,   v1.SMALL_FEATURES + NEW_FEATURE_COLS),
}


def candidate_fit_predict(name: str, horizon: int):
    fit, cols = CANDIDATES[name]

    def fit_predict(train_rows: pd.DataFrame, row: pd.DataFrame, w: np.ndarray) -> dict:
        p = float(fit(train_rows, w, horizon).predict_proba(row[cols])[0][1])
        return {"dir": 1.0 if p > 0.5 else -1.0, "prob_up": p}

    return fit_predict


def run_direction_dev(df_train: pd.DataFrame, horizon: int) -> dict:
    df_dev, origins = v1.dev_frame(df_train, horizon)
    dirs, probs, majority = {}, {}, None
    for name in CANDIDATES:
        outs, majority = walk_forward(df_dev, horizon, origins, candidate_fit_predict(name, horizon))
        dirs[name] = np.asarray([o["dir"] for o in outs])
        probs[name] = np.asarray([o["prob_up"] for o in outs])
    dirs["persistence"] = persistence_direction(df_dev["urea"], origins, lookback_months=horizon)
    dirs["majority"] = majority.astype(float)
    actual = actual_direction(
        df_dev.loc[origins, f"target_urea_t{horizon}"].values, df_dev.loc[origins, "urea"].values
    )
    r = v1.score_horizon(actual, dirs, probs, horizon)
    r.pop("E4", None)                          # v1's abstention variant; not a v2 candidate
    clears = [k for k in DIRECTION_ELIGIBLE if r["methods"][k]["diff_vs_persistence_ci95"][0] > 0]
    r["selection"] = (
        {"selected": min(clears, key=lambda k: r["methods"][k]["brier"]), "cleared_bar": clears}
        if clears else {"selected": "persistence", "cleared_bar": []}
    )
    r["origins"] = [origins.min().strftime("%Y-%m"), origins.max().strftime("%Y-%m")]
    return r


# ── Data ─────────────────────────────────────────────────────────────────────

def build_frame() -> pd.DataFrame:
    fs = load_feature_store()
    extra = build_extra_features(load_pinksheet_extra())
    df = add_direction_labels(fs.dropna(subset=FEATURE_COLS + TARGET_COLS).copy())
    df = df.join(extra, how="left")
    missing = df[NEW_FEATURE_COLS].isna().any(axis=1)
    if missing.any():
        raise ValueError(f"new features missing on {int(missing.sum())} trainable rows, "
                         f"e.g. {list(df.index[missing][:3].strftime('%Y-%m'))}")
    return df


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default=os.path.join(ROOT, "docs", "experiment_v2_dev.json"))
    args = parser.parse_args()

    t0 = time.perf_counter()
    df = build_frame()
    bands = {f"t{h}": run_bands_dev(df, h) for h in (1, 2, 3)}
    band_sel = select_band(bands)
    direction = {f"t{h}": run_direction_dev(df, h) for h in (1, 2, 3)}

    v1_dev = json.load(open(os.path.join(ROOT, "docs", "direction_experiment_dev.json")))["results"]
    reproduces = {
        f"{h}/{k}": (abs(direction[h]["methods"][k]["acc"] - v1_dev[h]["methods"][k]["acc"]) < 1e-12
                     and abs(direction[h]["methods"][k]["brier"] - v1_dev[h]["methods"][k]["brier"]) < 1e-12)
        for h in direction for k in ("E1", "E2")
    }
    runtime = time.perf_counter() - t0

    for h, r in bands.items():
        print(f"\n=== bands {h} | dev {r['origins'][0]} -> {r['origins'][1]} | n={r['n']} (~{r['n_effective_windows']:.0f}) ===")
        for b, m in r["bands"].items():
            line = (f"  {b} cov {m['coverage']*100:5.1f}% width ${m['mean_width']:.0f} "
                    f"IS {m['interval_score']:.1f} [{m['interval_score_ci95'][0]:.1f}, {m['interval_score_ci95'][1]:.1f}]")
            if "is_diff_vs_B0" in m:
                ci = m["is_diff_vs_B0_ci95"]
                line += f"  vs B0 {m['is_diff_vs_B0']:+.1f} [{ci[0]:+.1f}, {ci[1]:+.1f}]"
            print(line)
    print(f"\nband selection: {band_sel}")
    for h, r in direction.items():
        print(f"\n=== direction {h} | dev {r['origins'][0]} -> {r['origins'][1]} | n={r['n']} | up-rate {r['up_rate']*100:.1f}% ===")
        for k, m in r["methods"].items():
            if "acc_ci95" not in m:
                continue
            line = f"  {k:12s} acc {m['acc']*100:5.1f} [{m['acc_ci95'][0]*100:.1f}, {m['acc_ci95'][1]*100:.1f}]"
            if "brier" in m:
                line += f" brier {m['brier']:.4f}"
            for b in ("persistence", "majority"):
                if f"diff_vs_{b}" in m:
                    ci = m[f"diff_vs_{b}_ci95"]
                    line += f"  vs {b[:4]} {m[f'diff_vs_{b}']*100:+.1f} [{ci[0]*100:+.1f}, {ci[1]*100:+.1f}]"
            print(line)
        print(f"  selection: {r['selection']}")
    print(f"\nE1/E2 reproduce v1 dev exactly: {all(reproduces.values())} {reproduces}")
    print(f"runtime: {runtime:.0f}s")

    payload = {
        "generated_by": "scripts/run_experiment_v2.py",
        "protocol": "docs/experiment_protocol_v2.md",
        "stage": "dev",
        "dev_target_end_exclusive": DEV_TARGET_END.strftime("%Y-%m"),
        "new_features": NEW_FEATURE_COLS,
        "runtime_seconds": round(runtime, 1),
        "bands": bands,
        "band_selection": band_sel,
        "direction": direction,
        "e1_e2_reproduce_v1_dev": reproduces,
    }
    with open(args.out, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"Wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
