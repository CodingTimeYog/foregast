"""
Walk-forward price error: XGBoost model vs a no-change forecast.

    python scripts/check_no_change_baseline.py

The no-change forecast says the price in 1-3 months equals today's price. It is
scored on the same forecasts as docs/walkforward_report.json (origins from 2015-01),
split into the same pre-shock and 2026-shock groups. Model errors are read from that
report; nothing is trained. Writes docs/no_change_baseline.json.
"""

import json
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.join(ROOT, "backend"))

from src.ingestion.pipeline import load_fertilizer_prices  # noqa: E402

FIRST_ORIGIN = pd.Timestamp("2015-01-01")
LAST_ORIGIN = pd.Timestamp("2026-02-01")     # last month with all three targets by 2026-05
SHOCK_START = pd.Timestamp("2026-01-01")     # target months from here are the 2026 shock


def main() -> int:
    urea = load_fertilizer_prices()["urea"]
    with open(os.path.join(ROOT, "docs", "walkforward_report.json")) as f:
        report = json.load(f)["results"]

    results = {}
    for h in (1, 2, 3):
        err = (urea.shift(-h) - urea)[FIRST_ORIGIN:LAST_ORIGIN]
        pre = err[err.index + pd.DateOffset(months=h) < SHOCK_START]
        model = report[f"t{h}"]
        # Same forecasts as the model was scored on, or the comparison means nothing.
        assert len(pre) == model[f"n_test_preshock_wf_t{h}"], (h, len(pre))
        assert len(err) == len(pre) + model[f"n_test_shock_wf_t{h}"], (h, len(err))
        results[f"t{h}"] = {
            name: {
                "n": len(e),
                "model_rmse": round(model[f"test_rmse{key}_wf_t{h}"], 1),
                "no_change_rmse": round(float(np.sqrt((e**2).mean())), 1),
                "model_mae": round(model[f"test_mae{key}_wf_t{h}"], 1),
                "no_change_mae": round(float(e.abs().mean()), 1),
            }
            for name, e, key in (
                ("excluding_shock_months", pre, ""),
                ("including_shock_months", err, "_full"),
            )
        }

    payload = {
        "generated_by": "scripts/check_no_change_baseline.py",
        "note": (
            "Added 2026-12-29, after the model results were known. No confidence interval was "
            "computed for the difference. Units: $/mt."
        ),
        "results": results,
    }
    with open(os.path.join(ROOT, "docs", "no_change_baseline.json"), "w") as f:
        json.dump(payload, f, indent=2)
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
