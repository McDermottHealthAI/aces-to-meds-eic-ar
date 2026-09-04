"""Trajectory labeling against hand-built trajectories, including sampled codes and value bins."""

from datetime import datetime, timedelta

import numpy as np
import polars as pl
import pytest
from aces.config import EventConfig, PlainPredicateConfig, TaskExtractorConfig, WindowConfig

from aces_to_meds_eic_ar import ArQuery, decode, relax

PT = datetime(2020, 1, 2)


def trajectory(codes: list[str], values: list[float | None] | None = None) -> pl.DataFrame:
    """One trajectory for subject 1 at the shared prediction time, one event per day."""
    values = values or [None] * len(codes)
    return pl.DataFrame(
        {
            "subject_id": [1] * len(codes),
            "prediction_time": [PT] * len(codes),
            "time": [PT + timedelta(days=i + 1) for i in range(len(codes))],
            "code": codes,
            "numeric_value": values,
        },
        schema={
            "subject_id": pl.Int64,
            "prediction_time": pl.Datetime("us"),
            "time": pl.Datetime("us"),
            "code": pl.String,
            "numeric_value": pl.Float64,
        },
    )


INDEX = pl.DataFrame({"subject_id": [1], "prediction_time": [PT]})


def test_probability_is_fraction_of_matching_trajectories_with_label(
    sample_ACES_cfg: TaskExtractorConfig, tmp_path
):
    """Death before the next discharge-or-death, after a clean gap day."""
    files = [
        trajectory(["LAB//A", "MEDS_DEATH"]),  # gap day clean, then death: matches, positive
        trajectory(["LAB//A", "ICU_DISCHARGE"]),  # matches, negative
        trajectory(["ICU_DISCHARGE", "MEDS_DEATH"]),  # discharge in the gap day: criterion fails
        trajectory(["LAB//A", "LAB//B"]),  # never resolves: window unrealizable
    ]
    for i, df in enumerate(files):
        df.write_parquet(tmp_path / f"{i}.parquet")
    predictions = decode(tmp_path, INDEX, ArQuery(relax(sample_ACES_cfg)))
    assert predictions["predicted_boolean_probability"].to_list() == [0.5]
    assert predictions["n_matching_trajectories"].to_list() == [2]
    assert predictions["n_trajectories"].to_list() == [4]


def test_unmatched_predicate_is_sampled_from_vocabulary(tmp_path):
    """A label predicate outside the vocabulary is replaced by sampled codes; the label averages over them."""
    cfg = TaskExtractorConfig(
        predicates={"admission": PlainPredicateConfig("ADMISSION"), "rare": PlainPredicateConfig("RARE//X")},
        trigger=EventConfig("admission"),
        windows={
            "input": WindowConfig("trigger", "start + 1d", True, True, index_timestamp="end"),
            "target": WindowConfig("input.end", "start + 10d", False, True, label="rare"),
        },
    )
    relaxed = relax(cfg, ["ADMISSION", "A", "B"])
    assert relaxed.unmatched == ("rare",)
    trajectory(["A", "A"]).write_parquet(tmp_path / "0.parquet")
    query = ArQuery(relaxed, n_code_samples=400, seed=0)
    predictions = decode(tmp_path, INDEX, query)
    # Each sample picks one of {ADMISSION, A, B}; only A occurs, so the label is 1 about a third of the time.
    assert predictions["predicted_boolean_probability"][0] == pytest.approx(1 / 3, abs=0.08)


def test_value_constraints_resolve_to_bins(tmp_path):
    """A value-constrained predicate matches the quantized bin codes the model generates."""
    cfg = TaskExtractorConfig(
        predicates={
            "admission": PlainPredicateConfig("ADMISSION"),
            "high_hr": PlainPredicateConfig("HR", value_min=100),
        },
        trigger=EventConfig("admission"),
        windows={
            "input": WindowConfig("trigger", "start + 1d", True, True, index_timestamp="end"),
            "target": WindowConfig("input.end", "start + 10d", False, True, label="high_hr"),
        },
    )
    vocab = ["ADMISSION", "HR//value_[0.0,100.0)", "HR//value_[100.0,inf)"]
    relaxed = relax(cfg, vocab)
    assert relaxed.unmatched == ()
    assert relaxed.task.predicates["high_hr"].code == "HR//value_[100.0,inf)"
    trajectory(["HR//value_[0.0,100.0)"], [80.0]).write_parquet(tmp_path / "0.parquet")
    trajectory(["HR//value_[100.0,inf)"], [120.0]).write_parquet(tmp_path / "1.parquet")
    predictions = decode(tmp_path, INDEX, ArQuery(relaxed))
    assert predictions["predicted_boolean_probability"].to_list() == [0.5]


def test_rows_without_events_still_count_when_windows_are_temporal(tmp_path):
    """A trajectory with no events can still match a purely temporal task (and be labeled negative)."""
    cfg = TaskExtractorConfig(
        predicates={
            "admission": PlainPredicateConfig("ADMISSION"),
            "death": PlainPredicateConfig("MEDS_DEATH"),
        },
        trigger=EventConfig("admission"),
        windows={
            "input": WindowConfig("trigger", "start + 1d", True, True, index_timestamp="end"),
            "target": WindowConfig("input.end", "start + 10d", False, True, label="death"),
        },
    )
    trajectory(["LAB//A"]).write_parquet(tmp_path / "0.parquet")
    predictions = decode(tmp_path, INDEX, ArQuery(relax(cfg)))
    assert predictions["predicted_boolean_probability"].to_list() == [0.0]
    assert not np.isnan(predictions["predicted_boolean_probability"][0])
