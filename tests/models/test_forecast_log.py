"""Live forecast log (scripts/log_forecast.py): append-only per month, and the
scorer only ever fills outcome columns."""

from __future__ import annotations

import os
import sys
from datetime import datetime, timezone

import pandas as pd
import pytest

_SCRIPTS = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "scripts"))
if _SCRIPTS not in sys.path:
    sys.path.insert(0, _SCRIPTS)

import log_forecast as lf  # noqa: E402

NOW = datetime(2026, 10, 30, 12, 0, tzinfo=timezone.utc)


class _FrozenDatetime(datetime):
    """datetime whose now() is always NOW, for code paths that read the clock themselves."""

    @classmethod
    def now(cls, tz=None):
        return NOW.astimezone(tz) if tz else NOW.replace(tzinfo=None)


def _cache(as_of: str = "2026-09", shift: float = 0.0) -> dict:
    mc = {}
    for h in (1, 2, 3):
        mc.update({f"p10_t{h}": 700.0 + shift, f"p50_t{h}": 780.0 + shift,
                   f"p90_t{h}": 900.0 + shift, f"prob_rising_t{h}": 0.52})
    ref = {}
    for h in (1, 2, 3):
        ref.update({f"point_t{h}": 600.0, f"p10_t{h}": 500.0, f"p50_t{h}": 650.0,
                    f"p90_t{h}": 800.0, f"prob_up_t{h}": 0.30})
    return {"as_of_date": as_of, "data_snapshot": as_of, "generated_at": "2026-10-30T00:00:00+00:00",
            "band_method": "naive", "monte_carlo": mc, "model_reference": ref}


def test_append_writes_one_row_per_horizon_with_served_and_model_values(tmp_path):
    path = str(tmp_path / "log.csv")
    log = lf.append_month(_cache(), path=path, now=NOW)
    assert list(log["horizon"]) == [1, 2, 3]
    assert list(log["target_month"]) == ["2026-10", "2026-11", "2026-12"]
    # Logged 2026-10-30: October has started (in_progress); Nov and Dec haven't.
    assert list(log["target_month_status"]) == ["in_progress", "future", "future"]
    assert set(log["data_snapshot"]) == {"2026-09"}
    assert set(log["served_band_method"]) == {"naive"}
    assert log["served_p50"].tolist() == [780.0] * 3 and log["model_point"].tolist() == [600.0] * 3
    assert log["served_prob_up"].tolist() == [0.52] * 3 and log["model_prob_up"].tolist() == [0.30] * 3
    assert log["logged_at_utc"].iloc[0] == "2026-10-30T12:00:00+00:00"
    assert log["actual"].isna().all()


def test_same_month_is_refused_and_the_file_is_untouched(tmp_path):
    path = str(tmp_path / "log.csv")
    lf.append_month(_cache(), path=path, now=NOW)
    before = open(path, "rb").read()
    with pytest.raises(lf.AlreadyLogged):
        lf.append_month(_cache(shift=+50.0), path=path, now=NOW)       # revised numbers, same month
    assert open(path, "rb").read() == before


def test_new_month_appends_without_touching_earlier_rows(tmp_path):
    path = str(tmp_path / "log.csv")
    first = lf.append_month(_cache("2026-09"), path=path, now=NOW).copy()
    both = lf.append_month(_cache("2026-10", shift=10.0), path=path, now=NOW)
    assert len(both) == 6
    pd.testing.assert_frame_equal(both.iloc[:3].reset_index(drop=True), lf._read(path).iloc[:3].reset_index(drop=True))
    assert both["served_p50"].iloc[:3].tolist() == first["served_p50"].tolist()


def test_cli_returns_error_on_duplicate_month(tmp_path, monkeypatch, capsys):
    import json
    # main() reads the real clock, and the logger refuses a target month that has
    # ended, so an unfrozen run of this fixed 2026-09 cache fails from 2026-11-01 on.
    monkeypatch.setattr(lf, "datetime", _FrozenDatetime)
    cache_path, log_path = tmp_path / "cache.json", tmp_path / "log.csv"
    cache_path.write_text(json.dumps(_cache()), encoding="utf-8")
    monkeypatch.setenv("CACHE_PATH", str(cache_path))
    monkeypatch.setattr(sys, "argv", ["log_forecast.py", "--log", str(log_path)])
    assert lf.main() == 0
    assert lf.main() == 1
    assert "refusing to overwrite" in capsys.readouterr().out


def test_score_fills_outcomes_only_and_never_rescores(tmp_path):
    path = str(tmp_path / "log.csv")
    lf.append_month(_cache("2026-09"), path=path, now=NOW)
    logged = lf._read(path)[lf.FORECAST_COLS].copy()

    idx = pd.date_range("2026-09-01", "2026-11-01", freq="MS")
    observed = pd.Series([770.0, 820.0, 650.0], index=idx)          # 2026-12 not observed yet
    scored = lf.score(observed, path=path, now=NOW)

    pd.testing.assert_frame_equal(scored[lf.FORECAST_COLS], logged)  # forecasts untouched
    assert scored["actual"].tolist()[:2] == [820.0, 650.0] and pd.isna(scored["actual"].iloc[2])
    assert scored["actual_up"].tolist()[:2] == [1.0, 0.0]
    assert scored["served_covered"].tolist()[:2] == [1.0, 0.0]      # 820 in [700, 900]; 650 below
    assert scored["model_covered"].tolist()[:2] == [0.0, 1.0]       # 820 above 800; 650 inside
    assert scored["served_interval_score"].iloc[1] == pytest.approx(200 + 10 * (700 - 650))

    # A later observation revision must not rewrite an already-scored row.
    again = lf.score(pd.Series([770.0, 999.0, 650.0], index=idx), path=path, now=NOW)
    assert again["actual"].iloc[0] == 820.0



def test_status_boundaries_and_ended_target_is_refused():
    t = pd.Timestamp("2026-11-01")
    assert lf.target_month_status(t, datetime(2026, 10, 31, 23, 59, tzinfo=timezone.utc)) == "future"
    assert lf.target_month_status(t, datetime(2026, 11, 1, 0, 0, tzinfo=timezone.utc)) == "in_progress"
    assert lf.target_month_status(t, datetime(2026, 11, 30, 23, 59, tzinfo=timezone.utc)) == "in_progress"
    with pytest.raises(lf.NotProspective):
        lf.target_month_status(t, datetime(2026, 12, 1, 0, 0, tzinfo=timezone.utc))


def test_stale_cache_whose_targets_have_ended_is_not_logged(tmp_path):
    path = str(tmp_path / "log.csv")
    with pytest.raises(lf.NotProspective):
        lf.append_month(_cache("2026-05"), path=path, now=NOW)      # Jun-Aug 2026 already over
    assert not os.path.exists(path)


def test_summary_reports_future_rows_separately_from_in_progress(tmp_path):
    path = str(tmp_path / "log.csv")
    lf.append_month(_cache("2026-09"), path=path, now=NOW)
    idx = pd.date_range("2026-09-01", "2026-12-01", freq="MS")
    log = lf.score(pd.Series([770.0, 820.0, 650.0, 760.0], index=idx), path=path, now=NOW)
    summary = lf.summarize(log)
    assert summary["in_progress"]["n_scored"] == 1 and summary["future"]["n_scored"] == 2
    # future rows: Nov 650 (served band 700-900 misses), Dec 760 (inside)
    assert summary["future"]["served_coverage"] == pytest.approx(0.5)
    # direction: served P(up)=0.52 -> "up"; Nov down (650<770) wrong, Dec down (760<770) wrong
    assert summary["future"]["served_direction_accuracy"] == pytest.approx(0.0)
    # model P(up)=0.30 -> "down": both right
    assert summary["future"]["model_direction_accuracy"] == pytest.approx(1.0)
