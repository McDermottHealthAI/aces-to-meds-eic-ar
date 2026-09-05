"""Smoke tests for the Hydra command-line entry points."""

import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import polars as pl


def test_encode_cli_writes_bundle(sample_task_criteria_fp: Path, tmp_path: Path):
    """The encode CLI produces a complete generation bundle."""
    index_fp = tmp_path / "index.parquet"
    pl.DataFrame({"subject_id": [1], "prediction_time": [datetime(2020, 1, 1)]}).write_parquet(index_fp)
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    (model_dir / "metadata.json").write_text(
        json.dumps(
            {
                "vocabulary": ["ICU_ADMISSION", "ICU_DISCHARGE", "MEDS_DEATH"],
                "inference_command_template": "sample_trajectories {model_dir} {bundle_dir}",
            }
        )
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
    for name in (
        "index.parquet",
        "query.json",
        "metadata.json",
        "relaxation_report.md",
        "task_tree.txt",
        "task_criteria.yaml",
        "vocabulary.json",
        "inference_command.sh",
    ):
        assert (out / name).is_file(), f"missing {name}"
    query = json.loads((out / "query.json").read_text())
    assert query["horizon_days"] == 31.0
