"""Deterministic checks of the bundle contract: what ``infer`` writes, ``decode_bundle`` reads back."""

from datetime import datetime, timedelta
from pathlib import Path

import polars as pl
import pytest

from aces_to_meds_eic_ar import ModelSpec, decode_bundle, encode, infer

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
