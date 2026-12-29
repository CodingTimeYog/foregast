"""The docs status page must never show a check that didn't run as '0 errors'."""

import json
import os
import sys

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import render_docs_status as rds  # noqa: E402

THRESHOLDS = {"warn_after": {"count": 3, "period": "day"}, "error_after": {"count": 7, "period": "day"}}
MANIFEST = {
    "nodes": {"test.p.not_null_x": {"name": "not_null_x"}, "model.p.m": {"name": "m"}},
    "sources": {
        "source.p.raw.daily": {"name": "daily", "loaded_at_field": "period::timestamp", "freshness": THRESHOLDS},
        # Static file: no freshness check is configured, so its absence is not a failure.
        "source.p.raw.static": {
            "name": "static",
            "loaded_at_field": None,
            "freshness": {"warn_after": {"count": None, "period": None}, "error_after": None},
        },
    },
}
TEST_OK = {"results": [{"unique_id": "test.p.not_null_x", "status": "pass", "execution_time": 0.1}]}


def _fresh(status, **extra):
    return {"results": [{"unique_id": "source.p.raw.daily", "status": status, "criteria": THRESHOLDS, **extra}]}


def _render(tmp_path, monkeypatch, run_results, sources, manifest=MANIFEST):
    argv = ["render_docs_status.py", "--out-dir", str(tmp_path / "site")]
    for flag, payload in (("run-results", run_results), ("sources", sources), ("manifest", manifest)):
        path = tmp_path / f"{flag}.json"
        if payload is not None:
            path.write_text(json.dumps(payload))
        argv += [f"--{flag}", str(path)]
    monkeypatch.setattr(sys, "argv", argv)
    assert rds.main() == 0
    return [(tmp_path / "site" / f).read_text(encoding="utf-8") for f in ("index.html", "results.html")]


def test_all_checks_passing_is_green(tmp_path, monkeypatch):
    index, _ = _render(tmp_path, monkeypatch, TEST_OK, _fresh("pass", max_loaded_at_time_ago_in_s=3600))
    assert 'class="summary ok"' in index
    assert "1 passed, 0 failed, 0 did not run" in index
    assert "1 pass, 0 warn, 0 error, 0 did not run" in index


def test_crashed_freshness_with_empty_results_is_a_failure(tmp_path, monkeypatch):
    """What dbt really writes when the freshness query crashes: a file with no results."""
    index, results = _render(tmp_path, monkeypatch, TEST_OK, {"results": []})
    assert 'class="summary bad"' in index
    assert "0 pass, 0 warn, 0 error, 1 did not run" in index
    assert "daily" in results and "did not run" in results
    assert "static" not in results


def test_runtime_error_is_did_not_run(tmp_path, monkeypatch):
    index, results = _render(tmp_path, monkeypatch, TEST_OK, _fresh("runtime error", error="boom"))
    assert 'class="summary bad"' in index and "1 did not run" in index
    assert "boom" in results


def test_missing_files_are_failures(tmp_path, monkeypatch):
    index, _ = _render(tmp_path, monkeypatch, None, None, manifest=None)
    assert 'class="summary bad"' in index
    assert index.count("1 did not run") == 2


def test_test_without_a_result_is_a_failure(tmp_path, monkeypatch):
    index, _ = _render(tmp_path, monkeypatch, {"results": []}, _fresh("pass"))
    assert 'class="summary bad"' in index
    assert "0 passed, 0 failed, 1 did not run" in index


def test_stale_data_still_shows_as_an_error(tmp_path, monkeypatch):
    index, results = _render(tmp_path, monkeypatch, TEST_OK, _fresh("error", max_loaded_at_time_ago_in_s=8 * 86400))
    assert 'class="summary bad"' in index
    assert "1 error, 0 did not run" in index
    assert "192.0h" in results
