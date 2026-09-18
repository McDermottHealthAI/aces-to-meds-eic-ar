"""Smoke tests for the Hydra command-line entry points."""

import json
import subprocess
import sys
from datetime import datetime, timedelta
from pathlib import Path

import polars as pl


def test_encode_and_decode_clis(sample_task_criteria_fp: Path, tmp_path: Path):
    """The encode CLI writes a complete generation bundle; the decode CLI scores its trajectories."""
    pt = datetime(2020, 1, 1)
    index_fp = tmp_path / "index.parquet"
    pl.DataFrame({"subject_id": [1], "prediction_time": [pt]}).write_parquet(index_fp)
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
    out = tmp_path / "out"

    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "from aces_to_meds_eic_ar.__main__ import encode_cli; encode_cli()",
            f"task.criteria_fp={sample_task_criteria_fp}",
            f"model_dir={model_dir}",
            f"index_fp={index_fp}",
            f"output_dir={out}",
            "options.n_samples=2",
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    for name in (
        "index.parquet",
        "query.json",
        "request.json",
        "metadata.json",
        "relaxation_report.md",
        "task_tree.txt",
        "vocabulary.json",
        "inference_command.sh",
    ):
        assert (out / name).is_file(), f"missing {name}"
    vocabulary = json.loads((out / "vocabulary.json").read_text())
    assert vocabulary == ["ICU_ADMISSION", "ICU_DISCHARGE", "MEDS_DEATH"]
    query = json.loads((out / "query.json").read_text())
    assert query["horizon_days"] == 31.0
    assert json.loads((out / "request.json").read_text())["n_samples"] == 2

    # play the runner: one death after the gap, one discharge after the gap
    (out / "trajectories").mkdir()
    for i, code in enumerate(["MEDS_DEATH", "ICU_DISCHARGE"]):
        pl.DataFrame(
            {
                "subject_id": [1],
                "prediction_time": [pt],
                "time": [pt + timedelta(days=2)],
                "code": [code],
                "numeric_value": [None],
            },
            schema_overrides={"numeric_value": pl.Float64},
        ).write_parquet(out / "trajectories" / f"{i}.parquet")

    predictions_fp = tmp_path / "predictions.parquet"
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "from aces_to_meds_eic_ar.__main__ import decode_cli; decode_cli()",
            f"inference_output_fp={out}",
            f"output_fp={predictions_fp}",
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    predictions = pl.read_parquet(predictions_fp)
    assert predictions["predicted_boolean_probability"].to_list() == [0.5]
    assert predictions["n_valid"].to_list() == [2]
