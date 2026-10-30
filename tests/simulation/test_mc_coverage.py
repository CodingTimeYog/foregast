"""Tests for the pure coverage-math helpers in scripts/check_mc_coverage.py —
NOT an assertion that real holdout coverage is 87-92%. That would be asserting
the conclusion; the actual coverage number is a finding, not a spec."""

from __future__ import annotations

import os
import sys

import pytest

_THIS = os.path.dirname(os.path.abspath(__file__))
_SCRIPTS = os.path.normpath(os.path.join(_THIS, "..", "..", "scripts"))
if _SCRIPTS not in sys.path:
    sys.path.insert(0, _SCRIPTS)

from check_mc_coverage import summarize_coverage, wilson_score_interval  # noqa: E402


def test_wilson_interval_matches_known_reference_value():
    """n=100, hits=50 (p=0.5) is a standard textbook Wilson-interval example;
    95% CI is well-known to be approximately (0.404, 0.596)."""
    lo, hi = wilson_score_interval(hits=50, n=100)
    assert lo == pytest.approx(0.404, abs=1e-3)
    assert hi == pytest.approx(0.596, abs=1e-3)


def test_wilson_interval_zero_hits_lower_bound_is_zero():
    lo, hi = wilson_score_interval(hits=0, n=40)
    assert lo == 0.0
    assert hi > 0.0


def test_wilson_interval_all_hits_lower_bound_above_zero():
    """Wilson interval never claims certainty from a finite sample — even with
    a perfect record, the lower bound stays > 0.0, unlike treating hi as proof
    of a 100% rate. (By the formula's symmetry, hi==1.0 exactly when hits==n,
    matching the hits==0 case where lo==0.0 exactly.)"""
    lo, hi = wilson_score_interval(hits=40, n=40)
    assert hi == pytest.approx(1.0)
    assert lo > 0.0


def test_wilson_interval_zero_n_returns_zero_interval():
    assert wilson_score_interval(hits=0, n=0) == (0.0, 0.0)


def test_wilson_interval_contains_observed_proportion():
    for hits, n in [(1, 10), (5, 10), (9, 10), (32, 45), (23, 47)]:
        lo, hi = wilson_score_interval(hits, n)
        phat = hits / n
        assert lo <= phat <= hi


def test_wilson_interval_narrows_as_n_grows_for_fixed_proportion():
    lo_small, hi_small = wilson_score_interval(hits=8, n=10)
    lo_big, hi_big = wilson_score_interval(hits=800, n=1000)
    assert (hi_big - lo_big) < (hi_small - lo_small)


def test_summarize_coverage_synthetic_fixture_known_hits_and_misses():
    """8 hits / 2 misses out of 10, with known band widths — checks the
    aggregation wiring (coverage, mean width) against hand-computed values,
    not real model output."""
    widths = [10.0, 20.0, 30.0, 40.0, 50.0, 10.0, 20.0, 30.0, 40.0, 50.0]
    summary = summarize_coverage(hits=8, n=10, widths=widths)

    assert summary["n"] == 10
    assert summary["hits"] == 8
    assert summary["coverage"] == pytest.approx(0.8)
    assert summary["mean_band_width"] == pytest.approx(30.0)

    expected_lo, expected_hi = wilson_score_interval(8, 10)
    assert summary["coverage_ci95_lo"] == pytest.approx(expected_lo)
    assert summary["coverage_ci95_hi"] == pytest.approx(expected_hi)


def test_summarize_coverage_zero_observations():
    summary = summarize_coverage(hits=0, n=0, widths=[])
    assert summary["coverage"] == 0.0
    assert summary["mean_band_width"] == 0.0
