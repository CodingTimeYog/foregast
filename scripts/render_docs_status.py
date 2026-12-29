"""
Render a small hand-written status page from dbt artifacts, because the
standard dbt-docs static site (index.html/manifest.json/catalog.json) does
not surface `dbt test` or `dbt source freshness` results anywhere in its UI
— both are dbt Cloud-only features. Confirmed against dbt-labs/dbt-docs#576.

Reads run_results.json (from `dbt test`) and sources.json (from
`dbt source freshness`), cross-references manifest.json for readable names,
and writes two self-contained HTML files:
  - index.html   landing page with a one-line pass/fail summary banner,
                  linking to the real dbt docs and to results.html
  - results.html full table of test and freshness results

A check that produced no result is shown as "did not run" and counts as a
failure. The workflow runs both steps with continue-on-error, so without this a
crashed step would publish as "0 errors". The expected checks come from
manifest.json; if that lists none, the whole section counts as not run.

Usage (from project root):
    python scripts/render_docs_status.py \
        --run-results foregast_dbt/target/run_results.json \
        --sources foregast_dbt/target/sources.json \
        --manifest foregast_dbt/target/manifest.json \
        --out-dir _site
"""

import argparse
import html
import json
from datetime import datetime, timezone
from pathlib import Path

PASS_STATUSES = {"pass", "success"}
WARN_STATUSES = {"warn"}
FAIL_STATUSES = {"fail", "error", "runtime error"}
DID_NOT_RUN = "did not run"


def _load_json(path: Path) -> dict:
    if not path.exists():
        return {}
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _node_name(manifest: dict, unique_id: str) -> str:
    for key in ("nodes", "sources"):
        node = manifest.get(key, {}).get(unique_id)
        if node:
            return node.get("name", unique_id)
    return unique_id


def _expected_tests(manifest: dict) -> list[str]:
    return [uid for uid in manifest.get("nodes", {}) if uid.startswith("test.")]


def _expected_freshness(manifest: dict) -> list[str]:
    """Sources with a loaded_at_field and at least one freshness threshold."""
    expected = []
    for uid, source in manifest.get("sources", {}).items():
        freshness = source.get("freshness") or {}
        has_threshold = any(
            (freshness.get(k) or {}).get("count") for k in ("warn_after", "error_after")
        )
        if source.get("loaded_at_field") and has_threshold:
            expected.append(uid)
    return expected


def _status_class(status: str) -> str:
    status = (status or "").lower()
    if status in PASS_STATUSES:
        return "ok"
    if status in WARN_STATUSES:
        return "warn"
    if status in FAIL_STATUSES:
        return "bad"
    return "not_run"        # DID_NOT_RUN, "skipped", or a status we don't recognise


def _sort_key(row: dict) -> tuple:
    return (_status_class(row["status"]) not in ("bad", "not_run"), row["name"])


def _test_rows(run_results: dict, manifest: dict) -> list[dict]:
    rows = []
    seen = set()
    for r in run_results.get("results", []):
        uid = r.get("unique_id", "")
        if not uid.startswith("test."):
            continue
        seen.add(uid)
        rows.append(
            {
                "name": _node_name(manifest, uid),
                "status": r.get("status", "unknown"),
                "message": r.get("message") or "",
                "execution_time": r.get("execution_time", 0.0),
            }
        )
    missing = [_node_name(manifest, uid) for uid in _expected_tests(manifest) if uid not in seen]
    if not rows and not missing:
        missing = ["all tests"]
    rows += [
        {"name": n, "status": DID_NOT_RUN, "message": "No result from dbt.", "execution_time": 0.0}
        for n in missing
    ]
    rows.sort(key=_sort_key)
    return rows


def _freshness_rows(sources: dict, manifest: dict) -> list[dict]:
    rows = []
    seen = set()
    for r in sources.get("results", []):
        uid = r.get("unique_id", "")
        seen.add(uid)
        criteria = r.get("criteria", {}) or {}
        rows.append(
            {
                "name": _node_name(manifest, uid),
                # "runtime error" means dbt never got to compare a date.
                "status": DID_NOT_RUN if r.get("status") == "runtime error" else r.get("status", "unknown"),
                "max_loaded_at": r.get("max_loaded_at") or r.get("error") or "",
                "age_hours": (
                    round(r["max_loaded_at_time_ago_in_s"] / 3600, 1)
                    if r.get("max_loaded_at_time_ago_in_s") is not None else None
                ),
                "warn_after": criteria.get("warn_after"),
                "error_after": criteria.get("error_after"),
            }
        )
    missing = [uid for uid in _expected_freshness(manifest) if uid not in seen]
    rows += [
        {
            "name": _node_name(manifest, uid),
            "status": DID_NOT_RUN,
            "max_loaded_at": "No result from dbt.",
            "age_hours": None,
            "warn_after": manifest["sources"][uid]["freshness"].get("warn_after"),
            "error_after": manifest["sources"][uid]["freshness"].get("error_after"),
        }
        for uid in missing
    ]
    if not rows:
        rows.append(
            {"name": "all freshness checks", "status": DID_NOT_RUN, "max_loaded_at": "No result from dbt.",
             "age_hours": None, "warn_after": None, "error_after": None}
        )
    rows.sort(key=_sort_key)
    return rows


def _summarize(rows: list[dict]) -> dict:
    counts = {"ok": 0, "warn": 0, "bad": 0, "not_run": 0}
    for r in rows:
        counts[_status_class(r["status"])] += 1
    return counts


def _badge(status: str) -> str:
    cls = _status_class(status)
    return f'<span class="badge {cls}">{html.escape(status)}</span>'


PAGE_CSS = """
body { font-family: -apple-system, Segoe UI, Helvetica, Arial, sans-serif; margin: 2rem auto; max-width: 900px; color: #1a1a1a; }
h1 { font-size: 1.4rem; }
h2 { font-size: 1.1rem; margin-top: 2rem; }
table { border-collapse: collapse; width: 100%; margin-top: 0.5rem; }
th, td { text-align: left; padding: 0.4rem 0.6rem; border-bottom: 1px solid #e0e0e0; font-size: 0.9rem; }
th { background: #f5f5f5; }
.badge { display: inline-block; padding: 0.1rem 0.5rem; border-radius: 3px; font-size: 0.8rem; font-weight: 600; }
.badge.ok { background: #d4edda; color: #155724; }
.badge.warn { background: #fff3cd; color: #856404; }
.badge.bad { background: #f8d7da; color: #721c24; }
.badge.not_run { background: #f8d7da; color: #721c24; }
.summary { padding: 0.75rem 1rem; border-radius: 4px; background: #f5f5f5; margin: 1rem 0; }
.summary.bad { background: #f8d7da; }
a { color: #0b5ed7; }
.links a { display: inline-block; margin-right: 1.5rem; font-weight: 600; }
.muted { color: #666; font-size: 0.85rem; }
"""


def render_index(test_counts: dict, freshness_counts: dict, generated_at: str) -> str:
    overall_bad = any(c["bad"] or c["not_run"] for c in (test_counts, freshness_counts))
    overall_class = "bad" if overall_bad else ("warn" if freshness_counts["warn"] else "ok")
    summary = (
        f"Tests: {test_counts['ok']} passed, {test_counts['bad']} failed, "
        f"{test_counts['not_run']} did not run"
        f" &middot; Freshness: {freshness_counts['ok']} pass, "
        f"{freshness_counts['warn']} warn, {freshness_counts['bad']} error, "
        f"{freshness_counts['not_run']} did not run"
    )
    return f"""<!doctype html>
<html><head><meta charset="utf-8"><title>foreGASt — dbt docs</title><style>{PAGE_CSS}</style></head>
<body>
<h1>foreGASt dbt docs</h1>
<div class="summary {overall_class}">{summary}<br>
<span class="muted">Generated {html.escape(generated_at)}</span></div>
<div class="links">
<a href="docs/index.html">Browse dbt docs &rarr;</a>
<a href="results.html">Full test &amp; freshness details &rarr;</a>
</div>
</body></html>"""


def render_results(test_rows: list[dict], freshness_rows: list[dict], generated_at: str) -> str:
    test_html = "".join(
        f"<tr><td>{html.escape(r['name'])}</td><td>{_badge(r['status'])}</td>"
        f"<td>{html.escape(r['message'])}</td><td>{r['execution_time']:.2f}s</td></tr>"
        for r in test_rows
    )

    fresh_html = "".join(
        f"<tr><td>{html.escape(r['name'])}</td><td>{_badge(r['status'])}</td>"
        f"<td>{html.escape(str(r['max_loaded_at']))}</td><td>{'' if r['age_hours'] is None else str(r['age_hours']) + 'h'}</td>"
        f"<td>warn {html.escape(str(r['warn_after']))} / error {html.escape(str(r['error_after']))}</td></tr>"
        for r in freshness_rows
    )

    return f"""<!doctype html>
<html><head><meta charset="utf-8"><title>foreGASt — test &amp; freshness results</title><style>{PAGE_CSS}</style></head>
<body>
<p><a href="index.html">&larr; back</a></p>
<h1>Test &amp; freshness results</h1>
<p class="muted">Generated {html.escape(generated_at)}</p>

<h2>dbt test</h2>
<table><thead><tr><th>Test</th><th>Status</th><th>Message</th><th>Time</th></tr></thead>
<tbody>{test_html}</tbody></table>

<h2>dbt source freshness</h2>
<table><thead><tr><th>Source</th><th>Status</th><th>Max loaded at</th><th>Age</th><th>Thresholds</th></tr></thead>
<tbody>{fresh_html}</tbody></table>
</body></html>"""


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-results", required=True, type=Path)
    parser.add_argument("--sources", required=True, type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    args = parser.parse_args()

    manifest = _load_json(args.manifest)
    run_results = _load_json(args.run_results)
    sources = _load_json(args.sources)

    test_rows = _test_rows(run_results, manifest)
    freshness_rows = _freshness_rows(sources, manifest)
    test_counts = _summarize(test_rows)
    freshness_counts = _summarize(freshness_rows)

    generated_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "index.html").write_text(
        render_index(test_counts, freshness_counts, generated_at), encoding="utf-8"
    )
    (args.out_dir / "results.html").write_text(
        render_results(test_rows, freshness_rows, generated_at), encoding="utf-8"
    )

    print(f"tests: {test_counts}  freshness: {freshness_counts}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
