"""
Live forecast log — prospective evaluation that no backtest can game.

    python scripts/log_forecast.py           # append this month's forecasts
    python scripts/log_forecast.py --score   # fill in outcomes that have arrived

Logging reads the cache run_pipeline.py wrote (CACHE_PATH, else the repo
default) and appends one row per horizon (t1, t2, t3) to data/forecast_log.csv:
  - the SERVED values: band method, P10/P50/P90, P(up);
  - the MODEL's values: point forecast, Monte Carlo P10/P50/P90, classifier P(up);
  - a UTC timestamp.
It refuses to write if any row for the same as-of month already exists, so a
forecast can never be revised after the fact. The file is rewritten
atomically (temp file + os.replace), so a crash can't leave half a month.

Scoring fills only the outcome columns, for rows whose target month now has
an observed urea price in the feature store. Forecast columns are never
touched.
"""

import argparse
import json
import os
import sys
from datetime import datetime, timezone

import numpy as np
import pandas as pd

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.join(ROOT, "backend"))

from src.models.bands import BAND_ALPHA, interval_score  # noqa: E402

LOG_PATH = os.path.join(ROOT, "data", "forecast_log.csv")

FORECAST_COLS = [
    "logged_at_utc", "as_of", "horizon", "target_month", "cache_generated_at",
    "served_band_method", "served_p10", "served_p50", "served_p90", "served_prob_up",
    "model_point", "model_p10", "model_p50", "model_p90", "model_prob_up",
]
OUTCOME_COLS = [
    "actual", "actual_up", "served_covered", "served_interval_score",
    "model_covered", "model_interval_score", "scored_at_utc",
]
COLUMNS = FORECAST_COLS + OUTCOME_COLS


class AlreadyLogged(Exception):
    pass


def rows_from_cache(cache: dict, now: datetime) -> pd.DataFrame:
    as_of = pd.Timestamp(cache["as_of_date"] + "-01")
    mc, ref = cache["monte_carlo"], cache.get("model_reference", {})
    rows = []
    for h in (1, 2, 3):
        rows.append({
            "logged_at_utc": now.astimezone(timezone.utc).isoformat(),
            "as_of": as_of.strftime("%Y-%m"),
            "horizon": h,
            "target_month": (as_of + pd.DateOffset(months=h)).strftime("%Y-%m"),
            "cache_generated_at": cache.get("generated_at"),
            "served_band_method": cache.get("band_method", "model"),
            "served_p10": mc[f"p10_t{h}"], "served_p50": mc[f"p50_t{h}"], "served_p90": mc[f"p90_t{h}"],
            "served_prob_up": mc.get(f"prob_rising_t{h}"),
            "model_point": ref.get(f"point_t{h}"),
            "model_p10": ref.get(f"p10_t{h}"), "model_p50": ref.get(f"p50_t{h}"), "model_p90": ref.get(f"p90_t{h}"),
            "model_prob_up": ref.get(f"prob_up_t{h}"),
        })
    return pd.DataFrame(rows).reindex(columns=COLUMNS)


def _read(path: str) -> pd.DataFrame:
    if not os.path.exists(path):
        return pd.DataFrame(columns=COLUMNS)
    text = ("logged_at_utc", "as_of", "target_month", "cache_generated_at", "served_band_method", "scored_at_utc")
    return pd.read_csv(path, dtype={c: "object" for c in text})


def _write_atomic(df: pd.DataFrame, path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    df.to_csv(tmp, index=False)
    os.replace(tmp, path)


def append_month(cache: dict, path: str = LOG_PATH, now: datetime | None = None) -> pd.DataFrame:
    """Append this cache's rows. Raises AlreadyLogged, writing nothing, if the
    as-of month is already in the log."""
    new = rows_from_cache(cache, now or datetime.now(timezone.utc))
    log = _read(path)
    month = new["as_of"].iloc[0]
    if (log["as_of"].astype(str) == month).any():
        raise AlreadyLogged(f"as-of month {month} is already in {path}; refusing to overwrite")
    out = pd.concat([log, new], ignore_index=True) if len(log) else new
    _write_atomic(out, path)
    return out


def score(observed_urea: pd.Series, path: str = LOG_PATH, now: datetime | None = None) -> pd.DataFrame:
    """Fill outcome columns for unscored rows whose target month has an
    observed price. Forecast columns are left exactly as logged."""
    log = _read(path)
    if log.empty:
        return log
    stamp = (now or datetime.now(timezone.utc)).astimezone(timezone.utc).isoformat()
    obs = observed_urea.dropna()
    obs.index = pd.DatetimeIndex(obs.index).strftime("%Y-%m")
    for i, r in log.iterrows():
        if pd.notna(r["actual"]) or r["target_month"] not in obs.index:
            continue
        y = float(obs[r["target_month"]])
        current = float(obs[r["as_of"]]) if r["as_of"] in obs.index else np.nan
        log.loc[i, "actual"] = y
        log.loc[i, "actual_up"] = (np.nan if np.isnan(current) or y == current else float(y > current))
        for who in ("served", "model"):
            lo, hi = r[f"{who}_p10"], r[f"{who}_p90"]
            if pd.isna(lo) or pd.isna(hi):
                continue
            log.loc[i, f"{who}_covered"] = float(lo <= y <= hi)
            log.loc[i, f"{who}_interval_score"] = float(interval_score(lo, hi, y, alpha=BAND_ALPHA))
        log.loc[i, "scored_at_utc"] = stamp
    _write_atomic(log, path)
    return log


def _cache_path() -> str:
    return os.environ.get("CACHE_PATH", "").strip() or os.path.join(ROOT, "data", "processed", "cache.json")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--score", action="store_true", help="Fill in outcomes instead of logging.")
    parser.add_argument("--log", default=LOG_PATH)
    args = parser.parse_args()

    if args.score:
        from src.features.engineer import load_feature_store
        log = score(load_feature_store()["urea"], path=args.log)
        print(f"scored rows: {int(log['actual'].notna().sum())} / {len(log)}")
        return 0

    with open(_cache_path(), encoding="utf-8") as f:
        cache = json.load(f)
    try:
        log = append_month(cache, path=args.log)
    except AlreadyLogged as exc:
        print(f"ERROR: {exc}")
        return 1
    print(f"logged as-of {cache['as_of_date']} (3 horizons) -> {args.log}; {len(log)} rows total")
    return 0


if __name__ == "__main__":
    sys.exit(main())
