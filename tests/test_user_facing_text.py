"""User-facing text must not bring back claims the evaluation doesn't support."""

import ast
import itertools
import os
import re
import sys

import pytest

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.join(ROOT, "backend"))

from src.signals.engine import generate_signal  # noqa: E402

BANNED = {
    "expected to remain stable": re.compile(r"expected to remain stable", re.I),
    "act if": re.compile(r"\bact if\b", re.I),
    "4-6 months": re.compile(r"\b4 ?(?:-|to) ?6 months", re.I),
    "6-8 weeks": re.compile(r"\b6 ?(?:-|to) ?8 weeks", re.I),
    "RECOMMENDED": re.compile(r"\bRECOMMENDED\b"),      # the old badge; "not a recommendation" is fine
}

# The README may state the original idea, because the same paragraph says it wasn't confirmed.
README_HYPOTHESIS = "so gas prices might lead urea by roughly 4-6 months. That was the hypothesis"


def _normalise(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub("[\u2010-\u2015\u2212]", "-", text))


def _violations(text: str) -> list[str]:
    text = _normalise(text)
    return [name for name, pattern in BANNED.items() if pattern.search(text)]


def _python_files() -> list[str]:
    files = ["app.py", "backend/run_pipeline.py"]
    for folder in ("pages", "backend/api", "backend/src/signals"):
        for base, _, names in os.walk(os.path.join(ROOT, folder)):
            files += [os.path.relpath(os.path.join(base, n), ROOT) for n in names if n.endswith(".py")]
    return sorted(files)


def _strings(source: str) -> list[str]:
    """Every string in the code. ast joins strings split over several lines; comments are skipped."""
    out = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.JoinedStr):
            out.append("".join(v.value if isinstance(v, ast.Constant) else "{}" for v in node.values))
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            out.append(node.value)
    return out


@pytest.mark.parametrize("path", _python_files())
def test_app_and_api_strings(path):
    with open(os.path.join(ROOT, path), encoding="utf-8") as f:
        found = {v for s in _strings(f.read()) for v in _violations(s)}
    assert not found, f"{path} contains {sorted(found)}"


@pytest.mark.parametrize("path", ["README.md", "docs/API.md"])
def test_docs(path):
    with open(os.path.join(ROOT, path), encoding="utf-8") as f:
        text = _normalise(f.read())
    assert not _violations(text.replace(README_HYPOTHESIS, "")), path


@pytest.mark.parametrize("phrase", [
    "Urea prices expected to remain stable.", "Act if nat gas moves", "takes ~4–6 months to pass",
    "changes in 6–8 weeks", "★ RECOMMENDED",
])
def test_the_check_catches_the_old_wording(phrase):
    assert _violations(phrase)
    assert not _violations("The impact iffy text. A scenario, not a recommendation.")


# (60-day change, P(rise)) that trigger each label.
LABELS = {"BUY_NOW": (0.10, 0.70), "CONSIDER_BUYING": (0.05, 0.50), "WAIT": (-0.10, 0.20), "NEUTRAL": (0.0, 0.50)}


@pytest.mark.parametrize("label, gas", itertools.product(LABELS, (0.059, -0.12)))
def test_rationale_is_factual_for_every_label(label, gas):
    change, prob = LABELS[label]
    mc = {k: 400.0 for k in ("p50_t1", "p50_t2", "p50_t3", "p10_t2", "p90_t2")} | {"prob_rising_t2": prob}
    result = generate_signal({"current": 400.0, "pct_change_t2": change, "ng_current": 3.0}, mc, gas)
    assert result["signal"] == label
    direction = "up 6%" if gas > 0 else "down 12%"
    assert result["rationale"] == f"No buy or wait call is made. Gas is {direction} over the last 30 days."
    assert not _violations(" ".join(str(v) for v in result.values()))
