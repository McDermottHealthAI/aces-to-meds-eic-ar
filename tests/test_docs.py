"""The documentation holds: its examples run, and the API's docstrings name what it raises.

``uv run pytest`` with no arguments, as CI runs it, collects docs/.
"""

import inspect
import re
import subprocess
import sys
from pathlib import Path

import pytest
from aces.config import EventConfig, PlainPredicateConfig, TaskExtractorConfig, WindowConfig

from aces_to_meds_eic_ar import (
    EncodeOptions,
    ModelSpec,
    analyze,
    encode,
    is_natively_expressible,
    required_assumptions,
)

ROOT = Path(__file__).parents[1]


def test_docs_doctests_are_collected():
    """Every docs page with a doctest is collected by a bare ``pytest`` run from the repository root."""
    pages = sorted(p for p in (ROOT / "docs").glob("*.md") if ">>> " in p.read_text())
    assert pages, "no docs page carries a doctest"
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "--collect-only", "-q", "-p", "no:cacheprovider"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    collected = result.stdout.splitlines()
    for page in pages:
        item = f"docs/{page.name}::{page.name}"
        assert item in collected, (
            f"{item} is not collected:\n{result.stdout[-2000:]}\n{result.stderr[-2000:]}"
        )


def raises_section(function) -> str:
    """The text of a Google-style docstring's ``Raises:`` section (empty without one)."""
    doc = inspect.getdoc(function) or ""
    if "\nRaises:\n" not in doc:
        return ""
    section = doc.split("\nRaises:\n", 1)[1]
    return " ".join(re.split(r"\n(?=\S)", section, maxsplit=1)[0].split())


def _task(label: str, predicates: dict, *, look_back: bool = False) -> TaskExtractorConfig:
    """``label`` within 30 days of the prediction time (or, with ``look_back``, in the day before it)."""
    start, end = ("end - 1d", "input.end") if look_back else ("input.end", "start + 30d")
    return TaskExtractorConfig(
        predicates={"admission": PlainPredicateConfig("ICU_ADMISSION"), **predicates},
        trigger=EventConfig("admission"),
        windows={
            "input": WindowConfig("trigger", "start + 1d", True, True, index_timestamp="end"),
            "target": WindowConfig(start, end, not look_back, True, label=label),
        },
    )


DEATH = {"death": PlainPredicateConfig("MEDS_DEATH")}
VOCABULARY = ModelSpec(Path("model"), {"vocabulary": ["ICU_ADMISSION", "MEDS_DEATH"]})
REJECTIONS = {
    "future-only": (_task("death", DEATH, look_back=True), VOCABULARY, {}, "not guaranteeably future-only"),
    "static": (
        _task("male", {"male": PlainPredicateConfig("GENDER//M", static=True)}),
        VOCABULARY,
        {},
        "is static",
    ),
    "other columns": (
        _task("text", {"text": PlainPredicateConfig("MEDS_DEATH", other_cols={"text_value": "x"})}),
        VOCABULARY,
        {},
        "matches on other columns",
    ),
    "empty vocabulary": (
        _task("x", {"x": PlainPredicateConfig("X")}),
        ModelSpec(Path("model"), {"vocabulary": []}),
        {},
        "empty vocabulary",
    ),
    "matches no vocabulary code": (
        _task("x", {"x": PlainPredicateConfig("X")}),
        VOCABULARY,
        {"unmatched": "error"},
        "match no vocabulary code",
    ),
    "members outside the vocabulary": (
        _task("either", {"either": PlainPredicateConfig({"any": ["MEDS_DEATH", "HOSPICE"]})}),
        VOCABULARY,
        {"unmatched": "error"},
        "members outside the vocabulary",
    ),
}


@pytest.mark.parametrize("documented", sorted(REJECTIONS))
def test_every_encode_time_rejection_is_documented(documented):
    """Each ``ValueError`` the encoder raises is named in the ``Raises`` sections of what raises it."""
    task, model, options, message = REJECTIONS[documented]
    with pytest.raises(ValueError, match=message):
        encode(task, model, options)
    for function in (encode, analyze):
        assert documented in raises_section(function), f"{function.__name__}: {raises_section(function)!r}"
    for function in (required_assumptions, is_natively_expressible):
        with pytest.raises(ValueError, match=message):
            function(task, model, options=EncodeOptions(**options))
        assert "analyze" in raises_section(function), f"{function.__name__}: {raises_section(function)!r}"
