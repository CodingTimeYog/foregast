"""
Range view: what the app shows instead of the old BUY / WAIT / NEUTRAL call.

Evaluation found no reliable direction edge over naive baselines
(docs/EVALUATION.md), so the app no longer issues a recommendation. Per horizon
it shows the served P10–P90 range and, for the naive band, the historical
rise rate: the share of past h-month periods in which urea rose. That figure
is a historical base rate, not a prediction, and it is labeled that way
wherever it appears.
"""

BASE_RATE_LABEL = "historical base rate, not a prediction"

_BASIS = {
    "naive": (
        "Range = today's price x the 10th-90th percentile of past {h}-month urea price changes. "
        "'Rose in' = the share of past {h}-month periods in which urea rose: a historical base "
        "rate, not a prediction."
    ),
    "model": (
        "Range = model point forecast + Monte Carlo draws from its out-of-sample errors. No "
        "historical rise rate is shown for the model band."
    ),
}


def build_range_view(mc: dict, current_price: float, labels: list[str]) -> dict:
    """Per-horizon served range + historical rise rate, from the served band."""
    method = mc.get("band_method", "model")
    horizons = []
    for h, label in zip((1, 2, 3), labels):
        horizons.append({
            "horizon": h,
            "label": label,
            "p10": round(float(mc[f"p10_t{h}"]), 1),
            "p50": round(float(mc[f"p50_t{h}"]), 1),
            "p90": round(float(mc[f"p90_t{h}"]), 1),
            "historical_rise_rate": (
                round(float(mc[f"prob_rising_t{h}"]), 3) if method == "naive" and f"prob_rising_t{h}" in mc else None
            ),
        })
    return {
        "band_method": method,
        "current_price": round(float(current_price), 1),
        "rise_rate_label": BASE_RATE_LABEL,
        "basis": _BASIS[method].format(h="h"),
        "horizons": horizons,
    }
