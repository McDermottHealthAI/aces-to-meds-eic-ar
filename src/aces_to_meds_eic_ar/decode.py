"""Decode sampled trajectories into MEDS-style predictions over the index.

The inference runner fills the bundle's ``trajectories/`` directory with one parquet per sampled
trajectory index (``0.parquet``, ``1.parquet``, ...; split subdirectories are allowed), each holding
every index row's sampled future as MEDS-like events:

    subject_id | prediction_time | time | code | numeric_value

Each trajectory is labeled with the bundle's relaxed configuration via
``MEDS_trajectory_evaluation.label_trajectories`` — conditions included: a trajectory violating an
inclusion/exclusion criterion is *invalid* and rejected; one that cannot resolve the label window
within its generated span is *undeterminable*. The decoded probability per row is

    P = positives / (valid and determinable trajectories),

with the acceptance and determinability rates reported alongside. A row whose every trajectory is
rejected abstains (null probability and predicted value) — it is flagged, not fabricated.
"""

import copy
import json
from pathlib import Path

import numpy as np
import polars as pl
from aces_relaxations import MARGINAL_CODE
from MEDS_trajectory_evaluation.ACES_config_evaluation.label import label_trajectories

from .encode import EncodeOptions, to_model_query
from .model import ModelSpec
from .query import ARQuery, load_bundled_task
from .schema import (
    INDEX_COLUMNS,
    PREDICTED_BOOLEAN_PROBABILITY,
    PREDICTED_BOOLEAN_VALUE,
    validate_index,
)

TRAJECTORIES_DIRNAME = "trajectories"

N_TRAJECTORIES = "n_trajectories"
N_VALID = "n_valid"
N_DETERMINABLE = "n_determinable"
N_POSITIVE = "n_positive"


def trajectory_files(trajectories_dir: str | Path) -> list[Path]:
    """The trajectory parquets of a directory (recursively; sorted), one file per sample index."""
    return sorted(Path(trajectories_dir).rglob("*.parquet"))


def marginal_predicate_names(relaxed_cfg) -> list[str]:
    """The plain predicates carrying the out-of-vocabulary marginal sentinel."""
    return sorted(name for name, pred in relaxed_cfg.plain_predicates.items() if pred.code == MARGINAL_CODE)


def label_trajectory_samples(
    trajectory_fps: list[Path],
    relaxed_cfg,
    index_filter: pl.DataFrame | None = None,
    vocabulary: list[str] | None = None,
    seed: int = 0,
    marginal_draws: int = 8,
) -> pl.DataFrame:
    """Labels every trajectory sample with the relaxed configuration and aggregates per index row.

    Out-of-vocabulary predicates carrying the marginal sentinel are assumed IID with the vocabulary:
    each trajectory sample is labeled under ``marginal_draws`` independent code substitutions (drawn
    without replacement per sample; each draw fixed across the sample), and every (sample, draw)
    labeling counts as one replicate in the aggregation. Because the decoded probability is a double
    expectation — over trajectories and over the unknown code — and trajectory sampling is by far the
    expensive step, extra code draws per trajectory cheaply shrink the code-draw (within-trajectory)
    variance component: Var = between/N + within/(N*K), and for marginal predicates over
    heterogeneous vocabularies the within term dominates. Labeling cost scales with ``marginal_draws``
    only when the configuration actually carries marginal predicates.

    Args:
        trajectory_fps: One parquet per sampled trajectory.
        relaxed_cfg: The relaxed (future-only, re-rooted) task configuration.
        index_filter: When given, each trajectory frame is restricted to these
            ``(subject_id, prediction_time)`` rows before labeling (a multi-task bundle's shared
            trajectories cover the union index; a task only pays to label its own rows).
        vocabulary: The codes marginal predicates are drawn from; required when the configuration
            carries any marginal predicate.
        seed: The RNG seed for the marginal code draws.
        marginal_draws: Code substitutions per trajectory sample (ignored without marginal
            predicates).

    Returns:
        One row per ``(subject_id, prediction_time)`` with counts (``n_trajectories``, ``n_valid``,
        ``n_determinable``, ``n_positive``) and ``predicted_boolean_probability`` (null when no
        trajectory was valid and determinable).
    """
    marginals = marginal_predicate_names(relaxed_cfg)
    if marginals and not vocabulary:
        raise ValueError(
            f"Predicates {marginals} carry the marginal sentinel but no vocabulary was provided to "
            "draw their substitute codes from."
        )
    n_draws = max(int(marginal_draws), 1) if marginals else 1
    rng = np.random.default_rng(seed)
    per_sample = []
    for i, fp in enumerate(trajectory_fps):
        traj = pl.read_parquet(fp)
        if index_filter is not None:
            traj = traj.join(index_filter.select(INDEX_COLUMNS), on=INDEX_COLUMNS, how="semi")
        draws = {
            name: rng.choice(len(vocabulary), size=n_draws, replace=n_draws > len(vocabulary))
            for name in marginals
        }
        for k in range(n_draws):
            # ACES accumulates into each window bound's offset on every query, so a config reused
            # across calls silently shifts its windows; label each replicate with a fresh deep copy.
            cfg_ik = copy.deepcopy(relaxed_cfg)
            for name in marginals:
                cfg_ik.plain_predicates[name].code = str(vocabulary[draws[name][k]])
            labels = label_trajectories(traj, cfg_ik)
            per_sample.append(labels.with_columns(pl.lit(i * n_draws + k).alias("sample_id")))
    all_labels = pl.concat(per_sample)

    determinable = pl.col("valid") & pl.col("determinable").fill_null(False)
    return (
        all_labels.group_by(INDEX_COLUMNS, maintain_order=True)
        .agg(
            pl.len().alias(N_TRAJECTORIES),
            pl.col("valid").sum().alias(N_VALID),
            determinable.sum().alias(N_DETERMINABLE),
            (determinable & pl.col("label").fill_null(False)).sum().alias(N_POSITIVE),
        )
        .with_columns(
            pl.when(pl.col(N_DETERMINABLE) > 0)
            .then(pl.col(N_POSITIVE) / pl.col(N_DETERMINABLE))
            .alias(PREDICTED_BOOLEAN_PROBABILITY)
        )
    )


def parse_inference_output(
    inference_output: str | Path, options: EncodeOptions | None = None
) -> pl.DataFrame:
    """Scores a completed generation bundle: trajectories labeled with the re-derived relaxed config.

    Args:
        inference_output: The bundle directory after generation — it must contain the encode-time
            ``task_criteria.yaml`` + ``query.json`` and a ``trajectories/`` directory.
        options: Encode options used to re-derive the relaxed configuration; defaults to the options
            recorded in ``query.json``.

    Returns:
        A dataframe with the index columns, per-row trajectory counts, and
        ``predicted_boolean_probability`` (null where every trajectory was rejected).
    """
    bundle = Path(inference_output)
    query = ARQuery.read(bundle)
    task_cfg = load_bundled_task(bundle)
    metadata = json.loads((bundle / "metadata.json").read_text())
    model = ModelSpec(Path(metadata.get("model_dir", ".")), metadata={"vocabulary": None})
    # the bundled config was NOT vocabulary-restricted; re-apply the recorded reduction
    if options is None:
        options = EncodeOptions(
            n_samples=query.n_samples,
            marginal_draws=getattr(query, "marginal_draws", 8),
            unmatched=query.unmatched,
            quantized_values=query.quantized_values,
            remove_post_label_windows=query.remove_post_label_windows,
        )
    vocab_fp = bundle / "vocabulary.json"
    if vocab_fp.is_file():
        model = ModelSpec(model.model_dir, metadata={"vocabulary": json.loads(vocab_fp.read_text())})
    _, relaxed = to_model_query(task_cfg, model, options)

    fps = trajectory_files(bundle / TRAJECTORIES_DIRNAME)
    if not fps:
        raise FileNotFoundError(f"No trajectory parquets under {bundle / TRAJECTORIES_DIRNAME}.")
    vocabulary = model.vocabulary
    return label_trajectory_samples(fps, relaxed, vocabulary=sorted(vocabulary) if vocabulary else None)


def attach_predictions(index_df: pl.DataFrame, scores: pl.DataFrame, threshold: float = 0.5) -> pl.DataFrame:
    """Joins per-row scores onto the index, thresholding into predicted labels.

    Rows the model abstains on (every trajectory rejected) keep null probability and null predicted
    value; rows with no score at all (no trajectories were generated for them) raise.

    Examples:
        >>> index = pl.DataFrame({
        ...     "subject_id": [1, 2],
        ...     "prediction_time": [datetime(2020, 1, 1), datetime(2020, 1, 2)],
        ... })
        >>> scores = pl.DataFrame({
        ...     "subject_id": [1, 2],
        ...     "prediction_time": [datetime(2020, 1, 1), datetime(2020, 1, 2)],
        ...     "n_trajectories": [4, 4], "n_valid": [4, 0], "n_determinable": [3, 0],
        ...     "n_positive": [2, 0],
        ...     "predicted_boolean_probability": [2 / 3, None],
        ... })
        >>> attach_predictions(index, scores).select(
        ...     "subject_id", "predicted_boolean_probability", "predicted_boolean_value", "n_determinable"
        ... )
        shape: (2, 4)
        ┌────────────┬───────────────────────────────┬─────────────────────────┬────────────────┐
        │ subject_id ┆ predicted_boolean_probability ┆ predicted_boolean_value ┆ n_determinable │
        │ ---        ┆ ---                           ┆ ---                     ┆ ---            │
        │ i64        ┆ f64                           ┆ bool                    ┆ i64            │
        ╞════════════╪═══════════════════════════════╪═════════════════════════╪════════════════╡
        │ 1          ┆ 0.666667                      ┆ true                    ┆ 3              │
        │ 2          ┆ null                          ┆ null                    ┆ 0              │
        └────────────┴───────────────────────────────┴─────────────────────────┴────────────────┘
        >>> attach_predictions(index.head(1), scores.head(0))
        Traceback (most recent call last):
            ...
        ValueError: 1 index row(s) have no trajectories at all.
    """
    n_duplicates = len(scores) - scores.select(INDEX_COLUMNS).n_unique()
    if n_duplicates:
        raise ValueError(f"Scores have {n_duplicates} duplicate ({', '.join(INDEX_COLUMNS)}) row(s).")
    n_extra = len(scores.join(index_df, on=INDEX_COLUMNS, how="anti"))
    if n_extra:
        raise ValueError(f"{n_extra} score row(s) are not in the index.")
    joined = index_df.join(scores, on=INDEX_COLUMNS, how="left", maintain_order="left")
    n_missing = joined[N_TRAJECTORIES].null_count()
    if n_missing:
        raise ValueError(f"{n_missing} index row(s) have no trajectories at all.")
    return joined.with_columns(
        pl.when(pl.col(PREDICTED_BOOLEAN_PROBABILITY).is_not_null())
        .then(pl.col(PREDICTED_BOOLEAN_PROBABILITY) >= threshold)
        .alias(PREDICTED_BOOLEAN_VALUE)
    )


def decode(
    inference_output: str | Path,
    index_df: pl.DataFrame,
    threshold: float = 0.5,
    options: EncodeOptions | None = None,
) -> pl.DataFrame:
    """Decodes a completed generation bundle into MEDS-style predictions over the index.

    Args:
        inference_output: The bundle directory after generation.
        index_df: The ``(subject_id, prediction_time[, boolean_value])`` rows generation ran over.
        threshold: Probabilities at or above this value are predicted ``True``.
        options: Overrides for the re-derived relaxed configuration.

    Returns:
        The index with per-row trajectory counts, ``predicted_boolean_probability``, and
        ``predicted_boolean_value`` (nulls where the model abstained).
    """
    index_df = validate_index(index_df)
    scores = parse_inference_output(inference_output, options)
    return attach_predictions(index_df, scores, threshold)
