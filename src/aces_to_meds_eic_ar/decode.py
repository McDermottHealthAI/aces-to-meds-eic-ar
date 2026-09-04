"""Decode generated trajectories into MEDS-style predictions over the index.

``MEICAR_generate_trajectories`` writes one parquet per trajectory sample (``$SPLIT/$SAMPLE.parquet``) in the
``GeneratedTrajectorySchema``: MEDS events (``subject_id``, ``time``, ``code``, ``numeric_value``) after each
index row's ``prediction_time``. Each trajectory is labeled with the relaxed task by ACES itself
(``aces_relaxations.extraction.extract_at``, anchored at the prediction time), after re-keying so that the
several prediction times of one subject are separate records.

For predicates that matched no vocabulary code, codes are sampled uniformly from the vocabulary
``n_code_samples`` times; on each sample a trajectory either matches the task (every criterion holds and every
window is realizable) and yields a label, or does not. A trajectory's probability is its mean label over the
samples on which it matched; the index row's probability is the mean over trajectories that matched on at
least one sample. Rows no trajectory ever matched get a null probability.
"""

from pathlib import Path

import numpy as np
import polars as pl
from aces_relaxations import extract_at

from .encode import ArQuery
from .schema import (
    BOOLEAN_VALUE,
    INDEX_COLUMNS,
    PREDICTED_BOOLEAN_PROBABILITY,
    PREDICTED_BOOLEAN_VALUE,
    PREDICTION_TIME,
    SUBJECT_ID,
    validate_index,
)

N_MATCHING = "n_matching_trajectories"
N_TRAJECTORIES = "n_trajectories"
PSEUDO_ID = "__row"


def trajectory_files(trajectories: str | Path | list[Path]) -> list[Path]:
    """The trajectory parquets under a directory (recursively), or a list of files as given.

    Examples:
        >>> with yaml_disk({"held_out": ["0.parquet", "1.parquet"], "tuning": ["0.parquet"]}) as d:
        ...     print([str(p.relative_to(d)) for p in trajectory_files(d)])
        ['held_out/0.parquet', 'held_out/1.parquet', 'tuning/0.parquet']
    """
    if isinstance(trajectories, list):
        return [Path(p) for p in trajectories]
    root = Path(trajectories)
    if root.is_file():
        return [root]
    return sorted(root.rglob("*.parquet"))


def label_trajectory(
    trajectory: pl.DataFrame, index_df: pl.DataFrame, query: ArQuery, rng: np.random.Generator
) -> pl.DataFrame:
    """Labels one trajectory file's rows against the relaxed task, over the code samples.

    Args:
        trajectory: Generated events with ``subject_id``, ``prediction_time``, ``time``, ``code``,
            ``numeric_value``.
        index_df: The validated index; trajectory rows for other ``(subject_id, prediction_time)`` pairs are
            ignored.
        query: The query (relaxed task and sampling settings).
        rng: The generator for code sampling.

    Returns:
        One row per index row with ``n_matched`` (samples on which the trajectory matched) and
        ``label_sum`` (their labels summed).

    Examples:
        >>> index = pl.DataFrame({"subject_id": [1, 2], "prediction_time": [datetime(2020, 1, 2)] * 2})
        >>> trajectory = pl.DataFrame({
        ...     "subject_id": [1, 1, 2, 2],
        ...     "prediction_time": [datetime(2020, 1, 2)] * 4,
        ...     "time": [
        ...         datetime(2020, 1, 4), datetime(2020, 1, 5), datetime(2020, 1, 3), datetime(2020, 1, 4)
        ...     ],
        ...     "code": ["MEDS_DEATH", "ICU_DISCHARGE", "TIMELINE//DELTA", "ICU_DISCHARGE"],
        ...     "numeric_value": [None, None, 0.1, None],
        ... })
        >>> query = ArQuery(relax(sample_ACES_cfg), n_code_samples=1)
        >>> label_trajectory(trajectory, index, query, np.random.default_rng(0))
        shape: (2, 4)
        ┌────────────┬─────────────────────┬───────────┬───────────┐
        │ subject_id ┆ prediction_time     ┆ n_matched ┆ label_sum │
        │ ---        ┆ ---                 ┆ ---       ┆ ---       │
        │ i64        ┆ datetime[μs]        ┆ i64       ┆ i64       │
        ╞════════════╪═════════════════════╪═══════════╪═══════════╡
        │ 1          ┆ 2020-01-02 00:00:00 ┆ 1         ┆ 1         │
        │ 2          ┆ 2020-01-02 00:00:00 ┆ 1         ┆ 0         │
        └────────────┴─────────────────────┴───────────┴───────────┘
    """
    keyed_index = index_df.select(INDEX_COLUMNS).with_row_index(PSEUDO_ID)
    events = (
        trajectory.join(keyed_index, on=INDEX_COLUMNS, how="inner")
        .filter(
            ~pl.any_horizontal(
                [pl.col("code").str.starts_with(p) for p in query.drop_code_prefixes] or [pl.lit(False)]
            )
        )
        .select(pl.col(PSEUDO_ID).cast(pl.Int64).alias(SUBJECT_ID), "time", "code", "numeric_value")
        .sort(SUBJECT_ID, "time")
    )
    anchors = keyed_index.select(pl.col(PSEUDO_ID).cast(pl.Int64).alias(SUBJECT_ID), PREDICTION_TIME)

    n_samples = query.n_code_samples if query.relaxed.unmatched else 1
    n_matched = np.zeros(len(keyed_index), dtype=np.int64)
    label_sum = np.zeros(len(keyed_index), dtype=np.int64)
    for _ in range(n_samples):
        task = query.relaxed.with_sampled_codes(rng) if query.relaxed.unmatched else query.relaxed.task
        labeled = extract_at(task, events, anchors)
        rows = labeled[SUBJECT_ID].to_numpy()
        n_matched[rows] += 1
        label_sum[rows] += labeled[BOOLEAN_VALUE].cast(pl.Int64).to_numpy()

    return keyed_index.drop(PSEUDO_ID).with_columns(
        pl.Series("n_matched", n_matched), pl.Series("label_sum", label_sum)
    )


def parse_inference_output(
    trajectories: str | Path | list[Path], index_df: pl.DataFrame, query: ArQuery
) -> pl.DataFrame:
    """Labels every trajectory file and aggregates into a probability per index row.

    Returns:
        ``subject_id``, ``prediction_time``, ``predicted_boolean_probability`` (null when no trajectory ever
        matched), ``n_matching_trajectories``, ``n_trajectories``.

    Examples:
        >>> index = pl.DataFrame({"subject_id": [1], "prediction_time": [datetime(2020, 1, 2)]})
        >>> def trajectory(codes):
        ...     return pl.DataFrame({
        ...         "subject_id": [1] * len(codes),
        ...         "prediction_time": [datetime(2020, 1, 2)] * len(codes),
        ...         "time": [datetime(2020, 1, 4) + timedelta(days=i) for i in range(len(codes))],
        ...         "code": codes,
        ...         "numeric_value": [None] * len(codes),
        ...     })
        >>> query = ArQuery(relax(sample_ACES_cfg), n_code_samples=1)
        >>> files = [trajectory(["MEDS_DEATH"]), trajectory(["ICU_DISCHARGE"]), trajectory(["LAB//A"])]
        >>> with tempfile.TemporaryDirectory() as tmp:
        ...     paths = []
        ...     for i, df in enumerate(files):
        ...         df.write_parquet(Path(tmp) / f"{i}.parquet")
        ...     scores = parse_inference_output(tmp, index, query)
        >>> scores.row(0, named=True)
        {'subject_id': 1, 'prediction_time': datetime.datetime(2020, 1, 2, 0, 0),
         'predicted_boolean_probability': 0.5, 'n_matching_trajectories': 2, 'n_trajectories': 3}

    The third trajectory never reaches a discharge or death, so its target window cannot be realized and it
    does not count; of the two that match, one is a death.
    """
    files = trajectory_files(trajectories)
    if not files:
        raise ValueError(f"No trajectory files found under {trajectories}.")
    rng = np.random.default_rng(query.seed)

    prob_sum = np.zeros(len(index_df))
    n_matching = np.zeros(len(index_df), dtype=np.int64)
    for fp in files:
        labeled = label_trajectory(pl.read_parquet(fp), index_df, query, rng)
        matched = labeled["n_matched"].to_numpy()
        with np.errstate(invalid="ignore", divide="ignore"):
            p = np.where(matched > 0, labeled["label_sum"].to_numpy() / np.maximum(matched, 1), 0.0)
        prob_sum += p
        n_matching += matched > 0

    with np.errstate(invalid="ignore", divide="ignore"):
        probability = np.where(n_matching > 0, prob_sum / np.maximum(n_matching, 1), np.nan)
    return index_df.select(INDEX_COLUMNS).with_columns(
        pl.Series(PREDICTED_BOOLEAN_PROBABILITY, probability, dtype=pl.Float64).fill_nan(None),
        pl.Series(N_MATCHING, n_matching),
        pl.lit(len(files)).cast(pl.Int64).alias(N_TRAJECTORIES),
    )


def decode(
    trajectories: str | Path | list[Path],
    index_df: pl.DataFrame,
    query: ArQuery | str | Path,
    threshold: float = 0.5,
) -> pl.DataFrame:
    """Decodes generated trajectories into MEDS-style predictions over the index.

    Args:
        trajectories: The generation output directory (searched recursively for parquets), one file, or a
            list of files; each file holds one trajectory per index row.
        index_df: The ``(subject_id, prediction_time[, boolean_value])`` rows generation was run over.
        query: The query, or the bundle directory it was written to.
        threshold: Probabilities at or above this value are predicted ``True``.

    Returns:
        The index with ``predicted_boolean_probability``, ``predicted_boolean_value``,
        ``n_matching_trajectories``, and ``n_trajectories`` appended.

    Examples:
        >>> index = pl.DataFrame({"subject_id": [1], "prediction_time": [datetime(2020, 1, 2)]})
        >>> trajectory = pl.DataFrame({
        ...     "subject_id": [1], "prediction_time": [datetime(2020, 1, 2)], "time": [datetime(2020, 1, 4)],
        ...     "code": ["MEDS_DEATH"], "numeric_value": [None],
        ... })
        >>> query = ArQuery(relax(sample_ACES_cfg))
        >>> with tempfile.TemporaryDirectory() as tmp:
        ...     _ = query.write(tmp)
        ...     trajectory.write_parquet(Path(tmp) / "trajectory_0.parquet")
        ...     predictions = decode([Path(tmp) / "trajectory_0.parquet"], index, tmp)
        >>> predictions["predicted_boolean_probability"].to_list()
        [1.0]
        >>> predictions["predicted_boolean_value"].to_list()
        [True]
    """
    index_df = validate_index(index_df)
    if not isinstance(query, ArQuery):
        query = ArQuery.load(query)
    scores = parse_inference_output(trajectories, index_df, query)
    return index_df.join(scores, on=INDEX_COLUMNS, how="left", maintain_order="left").with_columns(
        (pl.col(PREDICTED_BOOLEAN_PROBABILITY) >= threshold).alias(PREDICTED_BOOLEAN_VALUE)
    )
