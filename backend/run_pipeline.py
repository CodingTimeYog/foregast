"""
run_pipeline.py — Loads trained models, generates forecast + Monte Carlo + signal,
and writes data/processed/cache.json for the FastAPI service and Streamlit app to serve.

Run this after train_models.py. Re-run any time you want fresh forecasts.

Usage (from project root):
    python backend/run_pipeline.py
"""

import sys
import os
import json
from datetime import datetime, timezone

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__))))

_THIS = os.path.dirname(os.path.abspath(__file__))
ROOT  = os.path.normpath(os.path.join(_THIS, ".."))

from src.ingestion.pipeline import load_full_history
from src.features.engineer import load_feature_store, FEATURE_COLS, TARGET_COLS
from src.models.bands import served_band
from src.models.forecaster import load_models, predict
from src.simulation.monte_carlo import run_monte_carlo
from src.signals.engine import generate_signal
from src.signals.range_view import build_range_view

print("=== Gas Forecast Pipeline ===\n")

# ── 1. Load trained models
print("1/5 — Loading models...")
models, metadata = load_models()

# ── 2. Load feature store (built during training)
print("2/5 — Loading feature store...")
fs = load_feature_store()

# Use the last row that has complete features (may not have targets — that's fine)
feature_rows = fs.dropna(subset=FEATURE_COLS)
latest_row   = feature_rows.iloc[[-1]]   # single-row DataFrame
as_of_date   = latest_row.index[0]

print(f"     As-of date: {as_of_date.strftime('%Y-%m')}")

current_urea = float(fs.loc[as_of_date, "urea"])
current_ng   = float(fs.loc[as_of_date, "ng_spot"])

# 30-day nat gas change (1-month momentum)
ng_change_30d = float(fs.loc[as_of_date, "ng_mom_1m"])

# ── 3. Point forecast
print("3/5 — Running XGBoost forecast...")
point = predict(models, latest_row)
pct_change_t2 = (point["t2"] - current_urea) / current_urea

forecast = {
    "current":       current_urea,
    "t1":            point["t1"],
    "t2":            point["t2"],
    "t3":            point["t3"],
    "pct_change_t2": pct_change_t2,
    "ng_current":    current_ng,
}
print(f"     Current urea: ${current_urea:.0f}/mt")
print(f"     Forecast t1:  ${point['t1']:.0f}  t2: ${point['t2']:.0f}  t3: ${point['t3']:.0f}")

# ── 4. Served band (BAND_METHOD in src/models/bands.py)
# Training pool = rows with known targets, the rows the deployed model refits on.
train_pool = fs.dropna(subset=FEATURE_COLS + TARGET_COLS)
mc = served_band(forecast, metadata, train_pool)
print(f"4/5 — Served band: {mc['band_method']}")
print(f"     t2 80% band: ${mc['p10_t2']:.0f} – ${mc['p90_t2']:.0f}/mt")
print(f"     Prob rising: {mc['prob_rising_t2']*100:.0f}%")

# With the naive band served, the signal's 60-day change is the served median,
# not the model point forecast, so the BUY/WAIT call matches what is shown.
# The model point forecast is kept in model_metadata for reference.
model_point = {"t1": point["t1"], "t2": point["t2"], "t3": point["t3"], "pct_change_t2": pct_change_t2}
# The model's own band + direction probabilities, logged alongside the served
# values (scripts/log_forecast.py) so both can be scored prospectively.
model_mc = run_monte_carlo(forecast, metadata)
model_reference = {
    **{f"point_t{h}": point[f"t{h}"] for h in (1, 2, 3)},
    **{f"{q}_t{h}": model_mc[f"{q}_t{h}"] for h in (1, 2, 3) for q in ("p10", "p50", "p90")},
    **{f"prob_up_t{h}": point.get(f"prob_up_t{h}") for h in (1, 2, 3)},
}
if mc["band_method"] == "naive":
    forecast["pct_change_t2"] = (mc["p50_t2"] - current_urea) / current_urea

# ── 5. Signal
print("5/5 — Generating signal...")
signal = generate_signal(forecast, mc, ng_change_30d)
print(f"     Signal: {signal['signal']}  ({signal['urgency']})")

# ── Build forecast months labels
import pandas as pd
t1_date = as_of_date + pd.DateOffset(months=1)
t2_date = as_of_date + pd.DateOffset(months=2)
t3_date = as_of_date + pd.DateOffset(months=3)
fmt = "%b %Y"

# ── Historical chart payload (2018 onwards, aligned where both series exist)
print("\nBuilding history payload...")
history = load_full_history()
ng_hist   = history["ng_spot"]
urea_hist = history["urea"]

# Align to common index where both have data
common_idx = ng_hist.dropna().index.intersection(urea_hist.dropna().index)
common_idx = common_idx[common_idx >= "2018-01-01"]

# ── Assemble cache
cache = {
    "generated_at": datetime.now(timezone.utc).isoformat(),
    "as_of_date":   as_of_date.strftime("%Y-%m"),
    # Latest month with an observed urea price in the data behind this cache.
    "data_snapshot": fs["urea"].dropna().index.max().strftime("%Y-%m"),

    # GET /api/prices/history?commodity=urea
    "urea_history": {
        "labels": [d.strftime(fmt) for d in common_idx],
        "values": [round(float(urea_hist[d]), 2) for d in common_idx],
    },

    # GET /api/prices/natgas/history
    "natgas_history": {
        "labels": [d.strftime(fmt) for d in common_idx],
        "values": [round(float(ng_hist[d]), 3) for d in common_idx],
    },

    # GET /api/prices/forecast
    "forecast": {
        "labels": [t1_date.strftime(fmt), t2_date.strftime(fmt), t3_date.strftime(fmt)],
        "mean":   [round(mc["p50_t1"], 1), round(mc["p50_t2"], 1), round(mc["p50_t3"], 1)],
        "low":    [round(mc["p10_t1"], 1), round(mc["p10_t2"], 1), round(mc["p10_t3"], 1)],
        "high":   [round(mc["p90_t1"], 1), round(mc["p90_t2"], 1), round(mc["p90_t3"], 1)],
    },

    # What the app shows: served P10-P90 per horizon + historical rise rate.
    "range_view": build_range_view(
        mc, current_urea, [t1_date.strftime(fmt), t2_date.strftime(fmt), t3_date.strftime(fmt)]
    ),

    # DEPRECATED: the old BUY/WAIT/NEUTRAL call. Kept until schema_version 2 so
    # existing API consumers don't break; the app no longer displays the call.
    "signal": signal,

    # Which band is served: "naive" (historical changes) or "model" (Monte Carlo).
    "band_method": mc["band_method"],

    # Not served: the model's point, Monte Carlo band and classifier P(up).
    "model_reference": model_reference,

    # Full served-band result for /api/monte-carlo
    "monte_carlo": {k: v for k, v in mc.items() if k not in ("sim_t2_distribution", "band_method")},
    "sim_t2_distribution": mc["sim_t2_distribution"],

    # Model quality info + the model's own point forecast (reference, not served)
    "model_metadata": {
        **{k: v for k, v in metadata.items() if k not in ("feature_cols",)},
        **{f"model_point_{k}": v for k, v in model_point.items()},
    },
}

# Same CACHE_PATH the API reads (blank -> repo default).
out_path = os.environ.get("CACHE_PATH", "").strip() or os.path.join(ROOT, "data", "processed", "cache.json")
os.makedirs(os.path.dirname(out_path), exist_ok=True)
with open(out_path, "w", encoding="utf-8") as f:
    json.dump(cache, f, indent=2, ensure_ascii=False)

print(f"\nCache written -> {out_path}")
print("=== Done. Fresh data is live — no server restart needed. ===")
