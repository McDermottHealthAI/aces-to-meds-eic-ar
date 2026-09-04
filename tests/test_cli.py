"""Smoke tests for the Hydra command-line entry points."""

import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import polars as pl


def test_encode_cli_writes_bundle(sample_task_criteria_fp: Path, tmp_path: Path):
    """The encode CLI loads everything and writes a complete bundle."""
    index_fp = tmp_path / "index.parquet"
    pl.DataFrame({"subject_id": [1], "prediction_time": [datetime(2020, 1, 1)]}).write_parquet(index_fp)
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    (model_dir / "metadata.json").write_text(
        json.dumps({"vocabulary": ["ICU_ADMISSION", "ICU_DISCHARGE", "MEDS_DEATH"]})
    )

    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "from aces_to_meds_eic_ar.__main__ import encode_cli; encode_cli()",
            f"task.criteria_fp={sample_task_criteria_fp}",
            f"model_dir={model_dir}",
            f"index_fp={index_fp}",
            f"output_dir={tmp_path / 'out'}",
        ],
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr
    out = tmp_path / "out"
    assert (out / "task_labels" / "index.parquet").is_file()
    query = json.loads((out / "query.json").read_text())
    assert query["unmatched"] == []
