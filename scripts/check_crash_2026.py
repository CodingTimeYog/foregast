"""
June-August 2026 crash: did the naive band and the previous model band cover it?

    python scripts/check_crash_2026.py

A retrospective check of one episode, not a live forecast. The naive band is
recomputed here with naive_served_band(), the function the app serves, using only
urea prices through 2026-05. The previous model band can't be recomputed from this
branch: it is copied from the API response of the 2026-05 forecast (generated
2026-09-22, commit f41d846's code), which used pre-shock HOLDOUT residuals. It is a
different construction from the model band scored in docs/walkforward_bands_dev.json,
which uses cross-validation residuals.

Writes docs/crash_2026_bands.json. Trains nothing.
"""

import json
import os
import sys

import pandas as pd

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.join(ROOT, "backend"))

from src.ingestion.pipeline import load_fertilizer_prices  # noqa: E402
from src.models.bands import covered, naive_served_band  # noqa: E402

AS_OF = pd.Timestamp("2026-05-01")
POOL_START = pd.Timestamp("1998-12-01")      # first month with every model feature
PREVIOUS_MODEL_BAND = {1: (571.8, 762.6), 2: (320.9, 610.8), 3: (240.2, 597.5)}


def main() -> int:
    urea = load_fertilizer_prices()["urea"]
    known = urea[:AS_OF]                      # nothing after the forecast month
    pool = pd.DataFrame({"urea": known, **{f"target_urea_t{h}": known.shift(-h) for h in (1, 2, 3)}})
    pool = pool[POOL_START:].dropna()
    naive = naive_served_band(float(known.iloc[-1]), pool)

    rows = []
    for h in (1, 2, 3):
        target = AS_OF + pd.DateOffset(months=h)
        actual = float(urea[target])
        n_lo, n_hi = naive[f"p10_t{h}"], naive[f"p90_t{h}"]
        m_lo, m_hi = PREVIOUS_MODEL_BAND[h]
        rows.append({
            "target_month": target.strftime("%Y-%m"),
            "actual": round(actual, 1),
            "naive_band": [round(n_lo, 1), round(n_hi, 1)],
            "naive_covered": bool(covered(n_lo, n_hi, actual)),
            "previous_model_band": [m_lo, m_hi],
            "previous_model_covered": bool(covered(m_lo, m_hi, actual)),
        })

    payload = {
        "generated_by": "scripts/check_crash_2026.py",
        "as_of": AS_OF.strftime("%Y-%m"),
        "price_at_forecast": round(float(known.iloc[-1]), 1),
        "naive_training_rows": len(pool),
        "note": (
            "Retrospective, one episode, three overlapping windows. previous_model_band is copied from "
            "the API response of the 2026-05 forecast, generated 2026-09-22 (after these outcomes, from "
            "data through 2026-05). It used holdout residuals, so it is not the model band scored in "
            "walkforward_bands_dev.json."
        ),
        "rows": rows,
    }
    out = os.path.join(ROOT, "docs", "crash_2026_bands.json")
    with open(out, "w") as f:
        json.dump(payload, f, indent=2)
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
