"""Smoke tests for the Hydra command-line entry points."""

import subprocess
import sys
from datetime import datetime
from pathlib import Path

import polars as pl


def test_encode_cli_reaches_translation(sample_task_criteria_fp: Path, tmp_path: Path):
    """The encode CLI loads everything and fails only at the (unimplemented) model-specific translation."""
    index_fp = tmp_path / "index.parquet"
    pl.DataFrame({"subject_id": [1], "prediction_time": [datetime(2020, 1, 1)]}).write_parquet(index_fp)
    (tmp_path / "model").mkdir()

    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "from aces_to_meds_eic_ar.__main__ import encode_cli; encode_cli()",
            f"task.criteria_fp={sample_task_criteria_fp}",
            f"model_dir={tmp_path / 'model'}",
            f"index_fp={index_fp}",
            f"output_dir={tmp_path / 'out'}",
            "relaxations.remove_all_criteria=true",
        ],
        capture_output=True,
        text=True,
    )

    assert result.returncode != 0
    assert "NotImplementedError" in result.stderr
    assert "not yet implemented" in result.stderr
