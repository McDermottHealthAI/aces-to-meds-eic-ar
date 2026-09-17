"""Deterministic checks of the bundle contract: what ``infer`` writes, ``decode_bundle`` reads back."""

from datetime import datetime, timedelta
from pathlib import Path

import polars as pl
import pytest
from aces.config import EventConfig, PlainPredicateConfig, TaskExtractorConfig, WindowConfig

from aces_to_meds_eic_ar import (
    DecodeOptions,
    EncodeOptions,
    ModelSpec,
    decode_bundle,
    encode,
    infer,
    infer_tasks,
)

PT = datetime(2020, 1, 1, 12)


@pytest.mark.parametrize(
    "dtype",
    [pl.Datetime("ms"), pl.Datetime("ns"), pl.Datetime("us", "UTC"), pl.Datetime("us", "America/New_York")],
    ids=str,
)
def test_bundle_decodes_whatever_the_index_time_dtype(sample_ACES_cfg, tmp_path: Path, dtype):
    """An index ``infer`` accepts decodes from its own bundle, whatever its time unit or time zone.

    The runner's trajectories carry the same instants; a time-zone-aware time is read as its UTC wall time on
    both sides.
    """
    model = ModelSpec(Path("model"), {"vocabulary": ["ICU_ADMISSION", "ICU_DISCHARGE", "MEDS_DEATH"]})
    naive = pl.DataFrame({"subject_id": [1, 2], "prediction_time": [PT, PT]})
    if dtype.time_zone is None:
        index = naive.with_columns(pl.col("prediction_time").cast(dtype))
    else:
        index = naive.with_columns(pl.col("prediction_time").dt.replace_time_zone("UTC")).with_columns(
            pl.col("prediction_time").dt.convert_time_zone(dtype.time_zone)
        )
    sample = pl.DataFrame(
        {
            "subject_id": [1, 2],
            "prediction_time": [PT, PT],
            "time": [PT + timedelta(days=3), PT + timedelta(days=3)],
            "code": ["MEDS_DEATH", "ICU_DISCHARGE"],
        }
    )
    tz_sample = sample.with_columns(
        pl.col("prediction_time", "time").dt.replace_time_zone("UTC").dt.convert_time_zone("America/New_York")
    )

    out = infer(encode(sample_ACES_cfg, model), index).write(tmp_path / "bundle")
    (out / "trajectories").mkdir()
    sample.write_parquet(out / "trajectories" / "0.parquet")
    tz_sample.write_parquet(out / "trajectories" / "1.parquet")

    for index_df in (None, index):
        predictions = decode_bundle(out, index_df)
        assert predictions.schema["prediction_time"] == pl.Datetime("us")
        assert predictions["prediction_time"].to_list() == [PT, PT]
        assert predictions["n_trajectories"].to_list() == [2, 2]
        assert predictions["predicted_boolean_probability"].to_list() == [1.0, 0.0]
    assert pl.read_parquet(out / "index.parquet").schema["prediction_time"] == pl.Datetime("us")


def bundle_table_files(readme: Path) -> set[str]:
    """The file names in the README's table of what ``infer`` writes."""
    section = readme.read_text().split("### 2. `infer`", 1)[1].split("\n\n| column", 1)[0]
    rows = [line for line in section.splitlines() if line.startswith("| `")]
    return {row.split("`")[1] for row in rows}


def test_readme_bundle_table_lists_every_file_infer_writes(sample_ACES_cfg, tmp_path: Path):
    """Every file a single-task or shared bundle holds has a row in the README's table, and nothing else."""
    model = ModelSpec(
        Path("model"),
        {"vocabulary": ["ICU_ADMISSION", "MEDS_DEATH"], "inference_command_template": "run {bundle_dir}"},
    )
    encoded = encode(sample_ACES_cfg, model)
    index = pl.DataFrame({"subject_id": [1], "prediction_time": [PT]})
    written = set()
    for out in (
        infer(encoded, index).write(tmp_path / "single"),
        infer_tasks({"a": encoded, "b": encoded}, {"a": index, "b": index}).write(tmp_path / "shared"),
    ):
        for path in out.rglob("*"):
            if path.is_file():
                parts = path.relative_to(out).parts
                written.add("tasks/<name>/..." if parts[0] == "tasks" else parts[0])
    readme = Path(__file__).parents[1] / "README.md"
    assert bundle_table_files(readme) == written


def shared_bundle_task(label: PlainPredicateConfig, days: int) -> TaskExtractorConfig:
    """``label`` within ``days`` after a one-day input window from an ICU admission."""
    return TaskExtractorConfig(
        predicates={"admission": PlainPredicateConfig("ICU_ADMISSION"), "label": label},
        trigger=EventConfig("admission"),
        windows={
            "input": WindowConfig("trigger", "start + 1d", True, True, index_timestamp="end"),
            "target": WindowConfig("input.end", f"start + {days}d", False, True, label="label"),
        },
    )


def test_shared_bundle_decodes_each_task_on_its_own_rows(tmp_path: Path):
    """``infer_tasks`` then ``decode_bundle(task=...)``: each task labels the shared trajectories of its rows.

    The tasks read the vocabulary differently (a code in it, a value constraint on value bins, a code outside
    it decoded as a marginal) and their indexes overlap. Each task's decode equals decoding a bundle of that
    task alone over the same trajectories.
    """
    vocabulary = [
        "ICU_ADMISSION",
        "ICU_DISCHARGE",
        "MEDS_DEATH",
        "HR//value_[-inf,100.0)",
        "HR//value_[100.0,inf)",
    ]
    model = ModelSpec(Path("model"), {"vocabulary": vocabulary})
    options = EncodeOptions(n_samples=2, marginal_draws=4)
    tasks = {
        "death_7d": shared_bundle_task(PlainPredicateConfig("MEDS_DEATH"), 7),
        "death_14d": shared_bundle_task(PlainPredicateConfig("MEDS_DEATH"), 14),
        "high_hr": shared_bundle_task(
            PlainPredicateConfig("HR", value_min=100, value_min_inclusive=True), 14
        ),
        "hospice": shared_bundle_task(PlainPredicateConfig("HOSPICE"), 14),
    }
    encoded = {name: encode(cfg, model, options) for name, cfg in tasks.items()}
    assert [str(a) for a in encoded["hospice"].assumptions] == ["marginal_mixture"]
    assert not encoded["high_hr"].assumptions

    def index(*subjects: int) -> pl.DataFrame:
        return pl.DataFrame({"subject_id": list(subjects), "prediction_time": [PT] * len(subjects)})

    indexes = {
        "death_7d": index(1, 2),
        "death_14d": index(2, 3),
        "high_hr": index(1, 3),
        "hospice": index(1, 2, 3),
    }

    def events(*rows: tuple[int, float, str]) -> pl.DataFrame:
        return pl.DataFrame(
            {
                "subject_id": [s for s, _, _ in rows],
                "prediction_time": [PT] * len(rows),
                "time": [PT + timedelta(days=d) for _, d, _ in rows],
                "code": [c for _, _, c in rows],
                "numeric_value": [None] * len(rows),
            },
            schema_overrides={"numeric_value": pl.Float64},
        )

    samples = [
        events(
            (1, 2.0, "HR//value_[100.0,inf)"),
            (1, 3.0, "ICU_DISCHARGE"),
            (2, 10.0, "MEDS_DEATH"),
            (3, 1.0, "HR//value_[-inf,100.0)"),
        ),
        events((1, 5.0, "MEDS_DEATH"), (2, 2.0, "ICU_DISCHARGE"), (3, 4.0, "HR//value_[100.0,inf)")),
    ]
    decode_options = DecodeOptions(seed=3)

    shared = infer_tasks(encoded, indexes).write(tmp_path / "shared")
    (shared / "trajectories").mkdir()
    for i, frame in enumerate(samples):
        frame.write_parquet(shared / "trajectories" / f"{i}.parquet")
    assert pl.read_parquet(shared / "index.parquet")["subject_id"].to_list() == [1, 2, 3]

    decoded = {}
    for name in tasks:
        predictions = decode_bundle(shared, options=decode_options, task=name)
        assert predictions.select("subject_id", "prediction_time").equals(indexes[name])
        alone = infer(encoded[name], indexes[name]).write(tmp_path / name)
        (alone / "trajectories").mkdir()
        for i, frame in enumerate(samples):
            frame.join(indexes[name], on=["subject_id", "prediction_time"], how="semi").write_parquet(
                alone / "trajectories" / f"{i}.parquet"
            )
        assert predictions.equals(decode_bundle(alone, options=decode_options)), name
        decoded[name] = predictions["predicted_boolean_probability"].to_list()

    assert decoded["death_7d"] == [0.5, 0.0]
    assert decoded["death_14d"] == [0.5, 0.0]
    assert decoded["high_hr"] == [0.5, 0.5]
    assert len(decoded["hospice"]) == 3

    with pytest.raises(ValueError, match=r"holds several tasks; pass task= one of \['death_14d', 'death_7d'"):
        decode_bundle(shared)
    with pytest.raises(ValueError, match=r"No task 'death_30d'"):
        decode_bundle(shared, task="death_30d")
