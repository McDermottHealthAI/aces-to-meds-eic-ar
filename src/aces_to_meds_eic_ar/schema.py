"""Index and prediction schemas shared by every ACES-to-model converter.

The *index* is a MEDS label-style dataframe of ``(subject_id, prediction_time)`` rows, optionally carrying a
``boolean_value`` ground-truth label. The *predictions* dataframe returned by ``decode`` is the index plus the
``predicted_boolean_probability`` / ``predicted_boolean_value`` columns used by
[`meds-evaluation`](https://github.com/kamilest/meds-evaluation).
"""

import polars as pl
from meds import LabelSchema

SUBJECT_ID = LabelSchema.subject_id_name
PREDICTION_TIME = LabelSchema.prediction_time_name
BOOLEAN_VALUE = LabelSchema.boolean_value_name
PREDICTED_BOOLEAN_VALUE = "predicted_boolean_value"
PREDICTED_BOOLEAN_PROBABILITY = "predicted_boolean_probability"

INDEX_COLUMNS = [SUBJECT_ID, PREDICTION_TIME]


def has_labels(index_df: pl.DataFrame) -> bool:
    """Returns whether the index dataframe carries ground-truth labels.

    Examples:
        >>> has_labels(pl.DataFrame({"subject_id": [1], "prediction_time": [datetime(2020, 1, 1)]}))
        False
        >>> has_labels(pl.DataFrame({
        ...     "subject_id": [1], "prediction_time": [datetime(2020, 1, 1)], "boolean_value": [True]
        ... }))
        True
    """
    return BOOLEAN_VALUE in index_df.columns


def validate_index(index_df: pl.DataFrame) -> pl.DataFrame:
    """Validates an index dataframe (with or without labels) and returns it with normalized columns.

    Args:
        index_df: A dataframe with ``subject_id`` and ``prediction_time`` columns, and optionally a
            ``boolean_value`` column.

    Returns:
        The dataframe restricted to the index columns (and the label column, if present), with the label cast
        to boolean and ``prediction_time`` normalized to a naive microsecond datetime (``Datetime("us")``, the
        MEDS timestamp type); a time-zone-aware ``prediction_time`` is converted to UTC first.

    Raises:
        ValueError: If a required column is missing, ``prediction_time`` is not a datetime, or the index has
            duplicate ``(subject_id, prediction_time)`` rows.

    Examples:
        >>> validate_index(pl.DataFrame({
        ...     "subject_id": [1, 2],
        ...     "prediction_time": [datetime(2020, 1, 1), datetime(2020, 1, 2)],
        ...     "boolean_value": [1, 0],
        ...     "extra": ["a", "b"],
        ... }))
        shape: (2, 3)
        ┌────────────┬─────────────────────┬───────────────┐
        │ subject_id ┆ prediction_time     ┆ boolean_value │
        │ ---        ┆ ---                 ┆ ---           │
        │ i64        ┆ datetime[μs]        ┆ bool          │
        ╞════════════╪═════════════════════╪═══════════════╡
        │ 1          ┆ 2020-01-01 00:00:00 ┆ true          │
        │ 2          ┆ 2020-01-02 00:00:00 ┆ false         │
        └────────────┴─────────────────────┴───────────────┘
        >>> validate_index(pl.DataFrame({"subject_id": [1], "prediction_time": [datetime(2020, 1, 1)]}))
        shape: (1, 2)
        ┌────────────┬─────────────────────┐
        │ subject_id ┆ prediction_time     │
        │ ---        ┆ ---                 │
        │ i64        ┆ datetime[μs]        │
        ╞════════════╪═════════════════════╡
        │ 1          ┆ 2020-01-01 00:00:00 │
        └────────────┴─────────────────────┘

    A time-zone-aware ``prediction_time`` becomes the naive UTC time, and other time units become
    microseconds:

        >>> noon_in_new_york = pl.Series([datetime(2020, 1, 1, 12)]).dt.replace_time_zone("America/New_York")
        >>> validate_index(pl.DataFrame({"subject_id": [1], "prediction_time": noon_in_new_york}))
        shape: (1, 2)
        ┌────────────┬─────────────────────┐
        │ subject_id ┆ prediction_time     │
        │ ---        ┆ ---                 │
        │ i64        ┆ datetime[μs]        │
        ╞════════════╪═════════════════════╡
        │ 1          ┆ 2020-01-01 17:00:00 │
        └────────────┴─────────────────────┘
        >>> for unit in ("ms", "ns"):
        ...     times = pl.Series([datetime(2020, 1, 1, 12)]).cast(pl.Datetime(unit))
        ...     index = validate_index(pl.DataFrame({"subject_id": [1], "prediction_time": times}))
        ...     print(index.schema["prediction_time"], index["prediction_time"].to_list())
        Datetime(time_unit='us', time_zone=None) [datetime.datetime(2020, 1, 1, 12, 0)]
        Datetime(time_unit='us', time_zone=None) [datetime.datetime(2020, 1, 1, 12, 0)]

    Malformed indexes raise:

        >>> validate_index(pl.DataFrame({"subject_id": [1]}))
        Traceback (most recent call last):
            ...
        ValueError: Index is missing required columns: ['prediction_time'].
        >>> validate_index(pl.DataFrame({"subject_id": [1], "prediction_time": ["2020-01-01"]}))
        Traceback (most recent call last):
            ...
        ValueError: Index column 'prediction_time' must be a datetime; got String.
        >>> validate_index(pl.DataFrame({
        ...     "subject_id": [1, 1], "prediction_time": [datetime(2020, 1, 1), datetime(2020, 1, 1)]
        ... }))
        Traceback (most recent call last):
            ...
        ValueError: Index has 1 duplicate (subject_id, prediction_time) row(s).
    """
    missing = [c for c in INDEX_COLUMNS if c not in index_df.columns]
    if missing:
        raise ValueError(f"Index is missing required columns: {missing}.")

    time_dtype = index_df.schema[PREDICTION_TIME]
    if not isinstance(time_dtype, pl.Datetime):
        raise ValueError(f"Index column '{PREDICTION_TIME}' must be a datetime; got {time_dtype}.")
    if time_dtype != pl.Datetime("us"):
        prediction_time = pl.col(PREDICTION_TIME)
        if time_dtype.time_zone is not None:
            prediction_time = prediction_time.dt.convert_time_zone("UTC").dt.replace_time_zone(None)
        index_df = index_df.with_columns(prediction_time.cast(pl.Datetime("us")))

    n_duplicates = len(index_df) - index_df.select(INDEX_COLUMNS).n_unique()
    if n_duplicates:
        raise ValueError(f"Index has {n_duplicates} duplicate ({SUBJECT_ID}, {PREDICTION_TIME}) row(s).")

    columns = [pl.col(c) for c in INDEX_COLUMNS]
    if has_labels(index_df):
        columns.append(pl.col(BOOLEAN_VALUE).cast(pl.Boolean))

    return index_df.select(columns)
