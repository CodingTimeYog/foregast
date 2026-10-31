"""The range view that replaces BUY/WAIT/NEUTRAL."""

from __future__ import annotations

from src.signals.range_view import BASE_RATE_LABEL, build_range_view


def _mc(method: str) -> dict:
    mc = {"band_method": method}
    for h in (1, 2, 3):
        mc.update({f"p10_t{h}": 600.0 + h, f"p50_t{h}": 700.0 + h, f"p90_t{h}": 800.0 + h, f"prob_rising_t{h}": 0.5 + h / 100})
    return mc


def test_naive_range_view_carries_served_band_and_base_rate():
    rv = build_range_view(_mc("naive"), 650.0, ["A", "B", "C"])
    assert rv["rise_rate_label"] == BASE_RATE_LABEL == "historical base rate, not a prediction"
    assert rv["horizons"][2] == {"horizon": 3, "label": "C", "p10": 603.0, "p50": 703.0, "p90": 803.0,
                                 "historical_rise_rate": 0.53}
    assert "not a prediction" in rv["basis"]


def test_model_band_never_labels_a_model_probability_as_a_base_rate():
    rv = build_range_view(_mc("model"), 650.0, ["A", "B", "C"])
    assert all(h["historical_rise_rate"] is None for h in rv["horizons"])
