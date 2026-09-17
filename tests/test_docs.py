"""The documentation's examples run: ``uv run pytest`` with no arguments, as CI runs it, collects docs/."""

import subprocess
import sys
from pathlib import Path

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
