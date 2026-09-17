"""Decode: evaluate an encoded task's query against sampled trajectories, and attach the predictions.

The decode step is nothing but the evaluation of the evaluable query
(:func:`~aces_to_meds_eic_ar.expression.evaluate`) against an :class:`~aces_to_meds_eic_ar.expression.Oracle`
of sampled futures: for a bundle a runner filled, the parquets under its ``trajectories/``. The file-level
wrapper :func:`decode_bundle` reads a bundle directory, scores it, and joins the probabilities onto the index
in the ``meds-evaluation`` prediction schema, carrying the per-row trajectory counts alongside. A row none of
whose trajectories could be scored *abstains*: null probability and predicted value, flagged by the counts.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import polars as pl

from .encode import EncodedTask, Query
from .expression import (
    COUNT_COLUMNS,
    N_TRAJECTORIES,
    QUERY_FILENAME,
    BundleOracle,
    DecodeOptions,
    TrajectoryQuery,
    evaluate,
)
from .infer import INDEX_FILENAME, TASKS_DIRNAME
from .schema import (
    INDEX_COLUMNS,
    PREDICTED_BOOLEAN_PROBABILITY,
    PREDICTED_BOOLEAN_VALUE,
    validate_index,
)

if TYPE_CHECKING:
    from .expression import Oracle

logger = logging.getLogger(__name__)


def _query(query: TrajectoryQuery | Query | EncodedTask) -> TrajectoryQuery:
    return query if isinstance(query, TrajectoryQuery) else query.query


def score(
    query: TrajectoryQuery | Query | EncodedTask, outputs: Oracle, options: DecodeOptions | None = None
) -> pl.DataFrame:
    """Evaluates the query against sampled futures: per row, the trajectory counts and the probability.

    See :func:`~aces_to_meds_eic_ar.expression.evaluate`; this accepts the query in any of its forms.
    """
    return evaluate(_query(query), outputs, options)


def decode(
    query: TrajectoryQuery | Query | EncodedTask, outputs: Oracle, options: DecodeOptions | None = None
) -> np.ndarray:
    """Evaluates an evaluable query against the model's raw outputs: one probability per output row.

    Args:
        query: The query, as a :class:`~aces_to_meds_eic_ar.expression.TrajectoryQuery`, a
            :class:`~aces_to_meds_eic_ar.encode.Query` read from ``query.json``, or the
            :class:`~aces_to_meds_eic_ar.encode.EncodedTask` itself.
        outputs: The sampled futures (a :class:`~aces_to_meds_eic_ar.expression.BundleOracle`, or any oracle).
        options: Numerical options.

    Returns:
        ``(N,)`` probabilities, row-aligned with ``outputs.index``; NaN where no trajectory could be scored.

    Examples:
        >>> encoded = encode(sample_ACES_cfg, sample_model)
        >>> pt = datetime(2020, 1, 1)
        >>> def future(subject, *events):
        ...     return pl.DataFrame({
        ...         "subject_id": [subject] * len(events), "prediction_time": [pt] * len(events),
        ...         "time": [pt + timedelta(days=d) for d, _ in events], "code": [c for _, c in events],
        ...     })
        >>> samples = [
        ...     pl.concat([future(1, (2.0, "MEDS_DEATH")), future(2, (1.5, "LAB"))]),
        ...     pl.concat([future(1, (3.0, "ICU_DISCHARGE")), future(2, (0.5, "LAB"))]),
        ... ]
        >>> decode(encoded, FrameOracle(samples))
        array([0.5, nan])
    """
    scores = score(query, outputs, options)
    probabilities = scores[PREDICTED_BOOLEAN_PROBABILITY].to_numpy().astype(float)
    n_nan = int(np.isnan(probabilities).sum())
    if n_nan:
        logger.warning(
            "%d of %d rows decoded to NaN: none of their sampled futures could be scored (the label window "
            "never resolved, or every future failed a criterion). attach_predictions leaves them abstaining.",
            n_nan,
            probabilities.size,
        )
    return probabilities


def task_dir(bundle_dir: str | Path, task: str | None = None) -> Path:
    """The directory holding a bundle task's ``query.json`` and ``index.parquet``.

    Args:
        bundle_dir: The bundle directory.
        task: The task name, for a multi-task bundle.

    Raises:
        FileNotFoundError: If ``bundle_dir`` is not a directory.
        ValueError: If ``task`` is missing for a multi-task bundle, or names no task of it.

    Examples:
        >>> tmp = tempfile.TemporaryDirectory()
        >>> bundle = Path(tmp.name)
        >>> for name in ("a", "b"):
        ...     _ = encode(sample_ACES_cfg, sample_model).write_query(bundle / "tasks" / name)
        >>> task_dir(bundle, "a").relative_to(bundle)
        PosixPath('tasks/a')
        >>> task_dir(bundle)
        Traceback (most recent call last):
            ...
        ValueError: ... holds several tasks; pass task= one of ['a', 'b'].
        >>> task_dir(bundle, "c")
        Traceback (most recent call last):
            ...
        ValueError: No task 'c' in ...; its tasks are ['a', 'b'].
        >>> tmp.cleanup()
    """
    bundle_dir = Path(bundle_dir)
    if not bundle_dir.is_dir():
        raise FileNotFoundError(f"Expected a bundle directory; got {bundle_dir}.")
    query_dir = bundle_dir if task is None else bundle_dir / TASKS_DIRNAME / task
    if not (query_dir / QUERY_FILENAME).is_file():
        tasks_dir = bundle_dir / TASKS_DIRNAME
        names = sorted(d.name for d in tasks_dir.iterdir() if d.is_dir()) if tasks_dir.is_dir() else []
        if task is None and names:
            raise ValueError(f"{bundle_dir} holds several tasks; pass task= one of {names}.")
        if task is not None:
            raise ValueError(f"No task '{task}' in {bundle_dir}; its tasks are {names}.")
    return query_dir


def score_bundle(
    bundle_dir: str | Path, options: DecodeOptions | None = None, task: str | None = None
) -> pl.DataFrame:
    """Scores a completed generation bundle: the query evaluated against its trajectories, per row.

    Args:
        bundle_dir: The bundle directory after generation: it holds the ``query.json`` the encode step wrote
            (under ``tasks/<task>/`` for a multi-task bundle) and the ``trajectories/`` the runner filled.
        options: Numerical options.
        task: The task name, for a multi-task bundle (only its rows are labeled).

    Returns:
        A dataframe with the index columns, the trajectory counts, and ``predicted_boolean_probability``, one
        row per ``(subject_id, prediction_time)`` the trajectories cover (the task's rows, for a multi-task
        bundle).

    Examples:
        >>> encoded = encode(sample_ACES_cfg, sample_model)
        >>> index = pl.DataFrame({"subject_id": [1], "prediction_time": [datetime(2020, 1, 1)]})
        >>> pt = datetime(2020, 1, 1)
        >>> sample = pl.DataFrame({
        ...     "subject_id": [1, 1], "prediction_time": [pt, pt],
        ...     "time": [pt + timedelta(days=1.5), pt + timedelta(days=2)], "code": ["LAB", "MEDS_DEATH"],
        ... })
        >>> with tempfile.TemporaryDirectory() as tmp:
        ...     out = infer(encoded, index).write(tmp)
        ...     (out / "trajectories").mkdir()
        ...     sample.write_parquet(out / "trajectories" / "0.parquet")
        ...     scores = score_bundle(out)
        >>> scores.select("subject_id", "n_trajectories", "n_valid", "predicted_boolean_probability").row(0)
        (1, 1, 1, 1.0)
    """
    bundle_dir = Path(bundle_dir)
    query_dir = task_dir(bundle_dir, task)
    query = Query.read(query_dir)
    index_filter = None if task is None else pl.read_parquet(query_dir / INDEX_FILENAME)
    oracle = BundleOracle.of_bundle(bundle_dir, index_filter)
    return score(query, oracle, options)


def attach_predictions(index_df: pl.DataFrame, scores: pl.DataFrame, threshold: float = 0.5) -> pl.DataFrame:
    """Joins per-row scores onto the index, thresholding into predicted labels.

    Rows the model abstains on (no trajectory could be scored) keep a null probability and a null predicted
    value; rows with no trajectories at all raise.

    Args:
        index_df: The validated index dataframe.
        scores: A dataframe with the index columns, the trajectory counts, and
            ``predicted_boolean_probability``.
        threshold: Probabilities at or above this value are predicted ``True``.

    Returns:
        The index with the counts, ``predicted_boolean_probability`` and ``predicted_boolean_value`` appended.

    Raises:
        ValueError: If ``scores`` is missing columns, has duplicate or extra rows, or some index row has no
            trajectories.

    Examples:
        >>> index = pl.DataFrame({
        ...     "subject_id": [1, 2],
        ...     "prediction_time": [datetime(2020, 1, 1), datetime(2020, 1, 2)],
        ... })
        >>> scores = pl.DataFrame({
        ...     "subject_id": [1, 2],
        ...     "prediction_time": [datetime(2020, 1, 1), datetime(2020, 1, 2)],
        ...     "n_trajectories": [4, 4], "n_determinable": [3, 0], "n_valid": [3, 0], "n_positive": [2, 0],
        ...     "predicted_boolean_probability": [2 / 3, None],
        ... })
        >>> attach_predictions(index, scores).select(
        ...     "subject_id", "predicted_boolean_probability", "predicted_boolean_value", "n_valid"
        ... )
        shape: (2, 4)
        ┌────────────┬───────────────────────────────┬─────────────────────────┬─────────┐
        │ subject_id ┆ predicted_boolean_probability ┆ predicted_boolean_value ┆ n_valid │
        │ ---        ┆ ---                           ┆ ---                     ┆ ---     │
        │ i64        ┆ f64                           ┆ bool                    ┆ i64     │
        ╞════════════╪═══════════════════════════════╪═════════════════════════╪═════════╡
        │ 1          ┆ 0.666667                      ┆ true                    ┆ 3       │
        │ 2          ┆ null                          ┆ null                    ┆ 0       │
        └────────────┴───────────────────────────────┴─────────────────────────┴─────────┘
        >>> attach_predictions(index.head(1), scores.head(0))
        Traceback (most recent call last):
            ...
        ValueError: 1 index row(s) have no trajectories at all.
        >>> attach_predictions(index, scores.drop("n_valid"))
        Traceback (most recent call last):
            ...
        ValueError: Scores are missing required columns: ['n_valid'].
    """
    required = [*INDEX_COLUMNS, *COUNT_COLUMNS, PREDICTED_BOOLEAN_PROBABILITY]
    missing = [c for c in required if c not in scores.columns]
    if missing:
        raise ValueError(f"Scores are missing required columns: {missing}.")
    n_duplicates = len(scores) - scores.select(INDEX_COLUMNS).n_unique()
    if n_duplicates:
        raise ValueError(f"Scores have {n_duplicates} duplicate ({', '.join(INDEX_COLUMNS)}) row(s).")
    scores = scores.select(required)
    n_extra = len(scores.join(index_df, on=INDEX_COLUMNS, how="anti"))
    if n_extra:
        raise ValueError(f"{n_extra} score row(s) are not in the index.")
    joined = index_df.join(scores, on=INDEX_COLUMNS, how="left", maintain_order="left")
    n_missing = int((joined[N_TRAJECTORIES].fill_null(0) == 0).sum())
    if n_missing:
        raise ValueError(f"{n_missing} index row(s) have no trajectories at all.")
    return joined.with_columns(
        pl.when(pl.col(PREDICTED_BOOLEAN_PROBABILITY).is_not_null())
        .then(pl.col(PREDICTED_BOOLEAN_PROBABILITY) >= threshold)
        .alias(PREDICTED_BOOLEAN_VALUE)
    )


def decode_bundle(
    bundle_dir: str | Path,
    index_df: pl.DataFrame | None = None,
    threshold: float = 0.5,
    options: DecodeOptions | None = None,
    task: str | None = None,
) -> pl.DataFrame:
    """Decodes a completed generation bundle into MEDS-style predictions over the index.

    Args:
        bundle_dir: The bundle directory after generation (``query.json`` + ``trajectories/``).
        index_df: The ``(subject_id, prediction_time[, boolean_value])`` rows generation ran over; by default
            the bundle's own ``index.parquet`` (the task's, for a multi-task bundle).
        threshold: Probabilities at or above this value are predicted ``True``.
        options: Numerical options.
        task: The task name, for a multi-task bundle.

    Returns:
        The index with the per-row trajectory counts, ``predicted_boolean_probability``, and
        ``predicted_boolean_value`` appended (nulls where the model abstained).

    Raises:
        ValueError: If the index is malformed, some index row has no trajectories, or ``task`` is missing for
            a multi-task bundle (or names no task of it).

    Examples:
        >>> encoded = encode(sample_ACES_cfg, sample_model)
        >>> pt = datetime(2020, 1, 1)
        >>> index = pl.DataFrame({
        ...     "subject_id": [1, 2], "prediction_time": [pt, pt], "boolean_value": [True, False],
        ... })
        >>> sample = pl.DataFrame({
        ...     "subject_id": [1, 2], "prediction_time": [pt, pt],
        ...     "time": [pt + timedelta(days=2), pt + timedelta(days=3)],
        ...     "code": ["MEDS_DEATH", "ICU_DISCHARGE"],
        ... })
        >>> with tempfile.TemporaryDirectory() as tmp:
        ...     out = infer(encoded, index).write(tmp)
        ...     (out / "trajectories").mkdir()
        ...     sample.write_parquet(out / "trajectories" / "0.parquet")
        ...     predictions = decode_bundle(out)
        >>> predictions.select("subject_id", "boolean_value", "predicted_boolean_probability", "n_valid")
        shape: (2, 4)
        ┌────────────┬───────────────┬───────────────────────────────┬─────────┐
        │ subject_id ┆ boolean_value ┆ predicted_boolean_probability ┆ n_valid │
        │ ---        ┆ ---           ┆ ---                           ┆ ---     │
        │ i64        ┆ bool          ┆ f64                           ┆ u32     │
        ╞════════════╪═══════════════╪═══════════════════════════════╪═════════╡
        │ 1          ┆ true          ┆ 1.0                           ┆ 1       │
        │ 2          ┆ false         ┆ 0.0                           ┆ 1       │
        └────────────┴───────────────┴───────────────────────────────┴─────────┘
    """
    bundle_dir = Path(bundle_dir)
    if index_df is None:
        index_df = pl.read_parquet(task_dir(bundle_dir, task) / INDEX_FILENAME)
    index_df = validate_index(index_df)
    scores = score_bundle(bundle_dir, options, task)
    return attach_predictions(index_df, scores, threshold)
