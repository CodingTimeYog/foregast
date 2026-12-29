"""
Protocol-v2 candidate features (docs/experiment_protocol_v2.md).

Experimental, not in FEATURE_COLS and not served. These series come from the
same World Bank Pink Sheet file the urea/DAP ingest already reads, but are not
yet routed through Postgres/dbt. If a model using them is ever selected,
wiring them into the ingest + mart is a prerequisite for serving it.

Every feature at row t uses only values at or before t (pct_change / ratio of
same-row values), and is covered by the every-row leakage sweep in
tests/features/test_extra_leakage.py.
"""

import os

import numpy as np
import pandas as pd

_THIS = os.path.dirname(os.path.abspath(__file__))
DATA  = os.path.normpath(os.path.join(_THIS, "..", "..", "..", "data"))

# Pink Sheet column -> short name
PINKSHEET_EXTRA = {
    "Natural gas, Europe": "eu_ng",
    "Natural gas, US":     "us_ng_ps",
    "Maize":               "maize",
    "Wheat, US HRW":       "wheat_hrw",
    "DAP":                 "dap_ps",
}

NEW_FEATURE_COLS = [
    "eu_ng_mom_3m",
    "eu_us_ng_spread",
    "corn_mom_3m",
    "wheat_mom_3m",
    "dap_mom_3m",
]


def load_pinksheet_extra(path: str | None = None) -> dict[str, pd.Series]:
    """Monthly series from the Pink Sheet, parsed exactly like
    ingestion.pipeline.load_fertilizer_prices (units row dropped, '1960M01'
    index, forward-fill up to 2 missing months)."""
    if path is None:
        path_2026 = os.path.join(DATA, "raw", "CMO-Historical-Data-Monthly-2026.xlsx")
        path = path_2026 if os.path.exists(path_2026) else os.path.join(DATA, "raw", "CMO-Historical-Data-Monthly.xlsx")
    raw = pd.read_excel(path, sheet_name="Monthly Prices", header=4, index_col=0).iloc[1:]
    df = raw[list(PINKSHEET_EXTRA)].apply(pd.to_numeric, errors="coerce")
    df.columns = list(PINKSHEET_EXTRA.values())

    def _parse(s):
        try:
            year, month = str(s).strip().split("M")
            return pd.Timestamp(f"{year}-{month}-01")
        except Exception:
            return pd.NaT

    df.index = df.index.map(_parse)
    df = df[df.index.notna()].sort_index().ffill(limit=2)
    return {c: df[c] for c in df.columns}


def build_extra_features(extra: dict[str, pd.Series]) -> pd.DataFrame:
    """The five protocol-v2 features, one row per month."""
    df = pd.DataFrame(extra)
    out = pd.DataFrame(index=df.index)
    out["eu_ng_mom_3m"]    = df["eu_ng"].pct_change(3)
    out["eu_us_ng_spread"] = np.log(df["eu_ng"] / df["us_ng_ps"])
    out["corn_mom_3m"]     = df["maize"].pct_change(3)
    out["wheat_mom_3m"]    = df["wheat_hrw"].pct_change(3)
    out["dap_mom_3m"]      = df["dap_ps"].pct_change(3)
    return out[NEW_FEATURE_COLS]
