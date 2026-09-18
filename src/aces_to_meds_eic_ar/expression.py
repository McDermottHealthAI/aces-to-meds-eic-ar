"""The evaluable query of a trajectory model: a labeled expectation over sampled futures, and its evaluation.

A MEDS-EIC-AR model answers a task by *sampling futures*. Its native query is therefore not a probability the
model reports but an expectation the decoder computes: the fraction of sampled trajectories the task labels
positive, among those the task can score at all. Formally, with ``tau`` a sampled future of an index row,

    P = E[ 1{label(tau)} | scored(tau) ]

where ``label`` is ACES's reading of the (normalized) task on the trajectory and ``scored`` means the label
window resolves and every criterion holds (see :mod:`~aces_to_meds_eic_ar.labeler`). A predicate the model
cannot emit is decoded as a *marginal*: an independent process distributed as a uniformly drawn vocabulary
code, realized by splicing the drawn code's events from an independent sample of the same row into the
trajectory (up to the trajectory's own death, events at its very time included) under a sentinel code the
predicate is pointed at, and averaging over ``marginal_draws`` such draws per sample, the code drawn per row:

    P = E_{c_x ~ Uniform(V)} E[ 1{label(tau (+) x:=tau'[c_x])} | scored(tau (+) x:=tau'[c_x]) ]

The :class:`TrajectoryQuery` carries everything the decoder needs to evaluate this (the labeler
configuration, the marginals, the terminal codes) and round-trips through ``query.json``; the model
contributes only an :class:`Oracle` of sampled trajectories, so the same query evaluates against a bundle
directory a runner filled (:class:`BundleOracle`) or against frames held in memory (:class:`FrameOracle`).
"""

from __future__ import annotations

import json
import warnings
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

import numpy as np
import polars as pl

from .labeler import (
    CODE,
    DETERMINABLE,
    LABEL,
    NUMERIC_VALUE,
    SCORED,
    TIME,
    config_from_dict,
    config_to_dict,
    label_replicates,
    normalize_events,
    used_predicates,
)
from .model import MODEL_NAME
from .schema import INDEX_COLUMNS, PREDICTED_BOOLEAN_PROBABILITY, PREDICTION_TIME, SUBJECT_ID
from .vocabulary import MARGINAL_CODE

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence

    from aces.config import TaskExtractorConfig

QUERY_FILENAME = "query.json"
TRAJECTORIES_DIRNAME = "trajectories"

N_TRAJECTORIES = "n_trajectories"
N_DETERMINABLE = "n_determinable"
N_VALID = "n_valid"
N_POSITIVE = "n_positive"
COUNT_COLUMNS = [N_TRAJECTORIES, N_DETERMINABLE, N_VALID, N_POSITIVE]

_ROW = "__row"


@dataclass(frozen=True)
class MarginalDraw:
    """An out-of-vocabulary predicate decoded as a uniformly drawn vocabulary code's process.

    Attributes:
        predicate: The plain predicate's name in the labeler configuration.
        codes: The codes the stand-in is drawn from uniformly (the model's vocabulary).
        member: For a member of a partly matched ``any`` list, that member: the process stands in for it
            alone, and its sentinel joins the list's in-vocabulary codes.

    Examples:
        >>> draw = MarginalDraw("death", ("A", "B", "C"))
        >>> print(draw)
        death := events of c from an independent sample, c ~ Uniform(3 codes)
        >>> draw.sentinel
        '_MARGINAL_death'
        >>> MarginalDraw.from_dict(draw.to_dict()) == draw
        True
        >>> member = MarginalDraw("death", ("A", "B", "C"), member="HOSPICE")
        >>> print(member)
        death[HOSPICE] := events of c from an independent sample, c ~ Uniform(3 codes)
        >>> member.sentinel, MarginalDraw.from_dict(member.to_dict()) == member
        ('_MARGINAL_death//HOSPICE', True)
    """

    predicate: str
    codes: tuple[str, ...]
    member: str | None = None

    @property
    def name(self) -> str:
        """What the process stands in for: the predicate, or the member of its ``any`` list."""
        return self.predicate if self.member is None else f"{self.predicate}[{self.member}]"

    @property
    def sentinel(self) -> str:
        """The code the spliced stand-in events carry (what the predicate is pointed at)."""
        suffix = "" if self.member is None else f"//{self.member}"
        return f"{MARGINAL_CODE}{self.predicate}{suffix}"

    def __str__(self) -> str:
        """Renders the draw."""
        n = len(self.codes)
        return f"{self.name} := events of c from an independent sample, c ~ Uniform({n} codes)"

    def to_dict(self) -> dict[str, Any]:
        """A JSON-serializable representation."""
        d: dict[str, Any] = {"predicate": self.predicate, "codes": list(self.codes)}
        if self.member is not None:
            d["member"] = self.member
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> MarginalDraw:
        """Inverse of ``to_dict``."""
        return cls(d["predicate"], tuple(d["codes"]), d.get("member"))


@dataclass(frozen=True)
class TrajectoryQuery:
    """The evaluable query: what to label sampled futures with, and how to read what the model cannot emit.

    Attributes:
        labeler: The normalized task configuration trajectories are labeled with, serialized
            (:func:`~aces_to_meds_eic_ar.labeler.config_to_dict`); its predicates are already restricted to
            the model's vocabulary, with marginal predicates pointed at their sentinel codes.
        label_windows: The label branch's windows in order from the prediction time (the configuration
            restricted to them decides determinability).
        marginals: The out-of-vocabulary predicates decoded as marginals.
        terminal_codes: Codes at which a trajectory ends; spliced stand-in events are cut there.
        horizon_days: The advisory generation horizon (``None`` = unbounded / to the record's end).
        n_samples: How many futures to sample per index row (advisory to the runner).
        marginal_draws: Code draws per sample for the marginals.
        unsatisfiable: The labeler's criteria no trajectory can meet (see
            :func:`~aces_to_meds_eic_ar.labeler.unsatisfiable_criteria`): when there are any, no trajectory is
            scored and every row abstains.

    Examples:
        >>> encoded = encode(sample_ACES_cfg, sample_model)
        >>> query = encoded.query
        >>> print(query)
        E[ 1{label(tau)} | scored(tau) ], tau ~ model(history), horizon <= 31d, 16 samples
        >>> query.label_windows, query.terminal_codes, sorted(query.config.windows)
        (('gap', 'target'), ('MEDS_DEATH',), ['gap', 'gap_criteria', 'target', 'target_bounding_event',
         'target_bounding_event__gap'])
        >>> with tempfile.TemporaryDirectory() as tmp:
        ...     _ = query.write(tmp)
        ...     print(TrajectoryQuery.read(tmp) == query)
        True

    A predicate outside the vocabulary becomes a marginal draw, and the formula says so:

        >>> restricted = ModelSpec(Path("."), metadata={"vocabulary": ["ICU_ADMISSION", "ICU_DISCHARGE"]})
        >>> print(encode(sample_ACES_cfg, restricted).query)
        E_{c_death ~ Uniform(V)} E[ 1{label(tau (+) death:=tau'[c_death])} | scored(tau (+)
        death:=tau'[c_death]) ], tau ~ model(history), horizon <= 31d, 16 samples, 8 draws
          death := events of c from an independent sample, c ~ Uniform(2 codes)
    """

    labeler: dict[str, Any]
    label_windows: tuple[str, ...]
    marginals: tuple[MarginalDraw, ...] = ()
    terminal_codes: tuple[str, ...] = ()
    horizon_days: float | None = None
    n_samples: int = 16
    marginal_draws: int = 8
    unsatisfiable: tuple[str, ...] = ()

    @cached_property
    def config(self) -> TaskExtractorConfig:
        """The labeler configuration, rebuilt."""
        return config_from_dict(self.labeler)

    def __str__(self) -> str:
        """Renders the query as the expectation the decoder computes."""
        splice = "".join(f" (+) {m.name}:=tau'[c_{m.name}]" for m in self.marginals)
        body = f"E[ 1{{label(tau{splice})}} | scored(tau{splice}) ]"
        if self.marginals:
            draws = ", ".join(f"c_{m.name}" for m in self.marginals)
            body = f"E_{{{draws} ~ Uniform(V)}} {body}"
        horizon = "unbounded" if self.horizon_days is None else f"<= {self.horizon_days:g}d"
        line = f"{body}, tau ~ model(history), horizon {horizon}, {self.n_samples} samples"
        if self.marginals:
            line += f", {self.marginal_draws} draws"
        lines = [line, *(f"  {m}" for m in self.marginals)]
        if self.unsatisfiable:
            lines.append(f"  no trajectory is scored: unsatisfiable {'; '.join(self.unsatisfiable)}")
        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        """A JSON-serializable representation."""
        return {
            "model": MODEL_NAME,
            "formula": str(self),
            "labeler": self.labeler,
            "label_windows": list(self.label_windows),
            "marginals": [m.to_dict() for m in self.marginals],
            "terminal_codes": list(self.terminal_codes),
            "horizon_days": self.horizon_days,
            "n_samples": self.n_samples,
            "marginal_draws": self.marginal_draws,
            "unsatisfiable": list(self.unsatisfiable),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> TrajectoryQuery:
        """Inverse of ``to_dict``."""
        return cls(
            d["labeler"],
            tuple(d["label_windows"]),
            tuple(MarginalDraw.from_dict(m) for m in d.get("marginals", [])),
            tuple(d.get("terminal_codes", [])),
            d.get("horizon_days"),
            int(d.get("n_samples", 16)),
            int(d.get("marginal_draws", 8)),
            tuple(d.get("unsatisfiable", [])),
        )

    def write(self, output_dir: str | Path) -> Path:
        """Writes ``query.json`` into ``output_dir`` and returns the file path."""
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        fp = output_dir / QUERY_FILENAME
        fp.write_text(json.dumps(self.to_dict(), indent=2))
        return fp

    @classmethod
    def read(cls, path: str | Path) -> TrajectoryQuery:
        """Reads a query from ``query.json`` (or a directory containing it)."""
        path = Path(path)
        if path.is_dir():
            path = path / QUERY_FILENAME
        return cls.from_dict(json.loads(path.read_text()))

    @classmethod
    def of(
        cls,
        labeler: TaskExtractorConfig,
        label_windows: Sequence[str],
        marginals: Sequence[MarginalDraw] = (),
        terminal_codes: Sequence[str] = (),
        horizon_days: float | None = None,
        n_samples: int = 16,
        marginal_draws: int = 8,
        unsatisfiable: Sequence[str] = (),
    ) -> TrajectoryQuery:
        """Builds a query from a labeler configuration object.

        Only the predicates the configuration uses are kept (see
        :func:`~aces_to_meds_eic_ar.labeler.used_predicates`): an unused one cannot change a label, and ACES
        would still evaluate it on every trajectory, which a static predicate (no trajectory holds static
        events) or one on other columns cannot survive.
        """
        serialized = config_to_dict(labeler)
        used = used_predicates(labeler)
        serialized["predicates"] = {name: p for name, p in serialized["predicates"].items() if name in used}
        return cls(
            serialized,
            tuple(label_windows),
            tuple(marginals),
            tuple(terminal_codes),
            horizon_days,
            n_samples,
            marginal_draws,
            tuple(unsatisfiable),
        )


# --------------------------------------------------------------------------------------------------- oracles


@runtime_checkable
class Oracle(Protocol):
    """The model's raw outputs: sampled futures of index rows.

    ``index`` lists the ``(subject_id, prediction_time)`` rows any sample covers, in a fixed order (the order
    of the decoded probabilities); ``samples`` yields one frame per sampled future, each holding the futures
    of the rows it covers as MEDS-like events (``subject_id``, ``prediction_time``, ``time``, ``code``,
    ``numeric_value``). A row absent from a sample simply has one sample fewer. A sample therefore cannot
    represent an *empty* future: a row with no event after its prediction time is absent from the frame, and
    so is no sample of that row. A window to the end of the record reads a sample's last event as the end of
    the record.
    """

    @property
    def index(self) -> pl.DataFrame:
        """The ``(subject_id, prediction_time)`` rows the samples cover."""
        ...

    def samples(self) -> Iterator[pl.DataFrame]:
        """One frame per sampled future."""
        ...


def _pairs(frame: pl.DataFrame) -> pl.DataFrame:
    return normalize_events(frame.select(INDEX_COLUMNS).unique(maintain_order=True))


@dataclass
class FrameOracle:
    """Sampled futures held in memory: one frame per sample.

    Examples:
        >>> pt = datetime(2020, 1, 1)
        >>> frame = pl.DataFrame({
        ...     "subject_id": [1, 2], "prediction_time": [pt, pt],
        ...     "time": [pt + timedelta(days=1), pt + timedelta(days=2)], "code": ["A", "B"],
        ... })
        >>> oracle = FrameOracle([frame, frame.head(1)])
        >>> oracle.index["subject_id"].to_list(), len(list(oracle.samples()))
        ([1, 2], 2)
    """

    frames: Sequence[pl.DataFrame]

    @cached_property
    def index(self) -> pl.DataFrame:
        """The rows any frame covers, in order of first appearance."""
        if not self.frames:
            return pl.DataFrame(schema={SUBJECT_ID: pl.Int64, PREDICTION_TIME: pl.Datetime("us")})
        return pl.concat([_pairs(f) for f in self.frames]).unique(maintain_order=True)

    def samples(self) -> Iterator[pl.DataFrame]:
        """The frames, with their event columns normalized."""
        for frame in self.frames:
            yield normalize_events(frame)


@dataclass
class BundleOracle:
    """The trajectories a runner wrote into a bundle: one parquet per sample under ``trajectories/``.

    Attributes:
        trajectories_dir: The directory holding the parquets (searched recursively, sorted by path; split
            subdirectories are allowed).
        index_filter: When given, only these ``(subject_id, prediction_time)`` rows are read (a multi-task
            bundle's shared trajectories cover the union index; a task decodes only its own rows).

    Examples:
        >>> pt = datetime(2020, 1, 1)
        >>> frame = pl.DataFrame({
        ...     "subject_id": [1, 2], "prediction_time": [pt, pt],
        ...     "time": [pt + timedelta(days=1), pt + timedelta(days=2)], "code": ["A", "B"],
        ... })
        >>> with tempfile.TemporaryDirectory() as tmp:
        ...     (Path(tmp) / "trajectories" / "held_out").mkdir(parents=True)
        ...     frame.write_parquet(Path(tmp) / "trajectories" / "held_out" / "0.parquet")
        ...     frame.head(1).write_parquet(Path(tmp) / "trajectories" / "held_out" / "1.parquet")
        ...     oracle = BundleOracle.of_bundle(tmp)
        ...     print(len(oracle.files), oracle.index["subject_id"].to_list())
        ...     print(BundleOracle.of_bundle(tmp, index_filter=frame.head(1)).index["subject_id"].to_list())
        2 [1, 2]
        [1]
        >>> with tempfile.TemporaryDirectory() as tmp:
        ...     BundleOracle.of_bundle(tmp)
        Traceback (most recent call last):
            ...
        FileNotFoundError: No trajectory parquets under .../trajectories.
    """

    trajectories_dir: Path
    index_filter: pl.DataFrame | None = None
    files: list[Path] = field(init=False)

    def __post_init__(self):
        """Lists the trajectory files."""
        self.trajectories_dir = Path(self.trajectories_dir)
        self.files = sorted(self.trajectories_dir.rglob("*.parquet"))
        if not self.files:
            raise FileNotFoundError(f"No trajectory parquets under {self.trajectories_dir}.")
        if self.index_filter is not None:
            self.index_filter = _pairs(self.index_filter)

    @classmethod
    def of_bundle(cls, bundle_dir: str | Path, index_filter: pl.DataFrame | None = None) -> BundleOracle:
        """The oracle over a bundle directory's ``trajectories/``."""
        return cls(Path(bundle_dir) / TRAJECTORIES_DIRNAME, index_filter)

    def _read(self, fp: Path) -> pl.DataFrame:
        frame = normalize_events(pl.read_parquet(fp))
        if self.index_filter is not None:
            frame = frame.join(self.index_filter, on=INDEX_COLUMNS, how="semi")
        return frame

    @cached_property
    def index(self) -> pl.DataFrame:
        """The rows any file covers, in order of first appearance."""
        pairs = [
            _pairs(pl.scan_parquet(fp).select(INDEX_COLUMNS).unique(maintain_order=True).collect())
            for fp in self.files
        ]
        index = pl.concat(pairs).unique(maintain_order=True)
        if self.index_filter is not None:
            index = index.join(self.index_filter, on=INDEX_COLUMNS, how="semi")
        return index

    def samples(self) -> Iterator[pl.DataFrame]:
        """The files' frames, one at a time."""
        for fp in self.files:
            yield self._read(fp)


# ------------------------------------------------------------------------------------------------ evaluation


@dataclass(frozen=True)
class DecodeOptions:
    """Numerical options for evaluating a query.

    Attributes:
        seed: The seed of the marginal code draws.
        marginal_draws: Code draws per sample for the marginals; ``None`` takes the query's own.
        chunk_events: Replicates are labeled in chunks of about this many events (one ACES run each).
    """

    seed: int = 0
    marginal_draws: int | None = None
    chunk_events: int = 1_000_000


def evaluate(query: TrajectoryQuery, oracle: Oracle, options: DecodeOptions | None = None) -> pl.DataFrame:
    """Evaluates the query against sampled futures: per index row, the counts and the decoded probability.

    Every sample of a row is one *replicate*; with marginals, every (sample, draw) pair is. Each replicate is
    labeled with the labeler configuration (all replicates of a chunk in one ACES run), and

        predicted_boolean_probability = n_positive / n_valid   (null when nothing was scored)

    where ``n_trajectories`` counts the replicates, ``n_determinable`` those whose label window resolved,
    ``n_valid`` those that were determinable and satisfied every criterion (the scored ones), and
    ``n_positive`` the scored ones labeled positive.

    Args:
        query: The query.
        oracle: The sampled futures.
        options: Numerical options.

    Returns:
        One row per row of ``oracle.index``, in its order, with the index columns, the four counts, and the
        probability.

    Raises:
        ValueError: If the oracle yields no samples.

    Examples:
        >>> encoded = encode(sample_ACES_cfg, sample_model)
        >>> pt = datetime(2020, 1, 1)
        >>> def future(subject, *events):
        ...     return pl.DataFrame({
        ...         "subject_id": [subject] * len(events), "prediction_time": [pt] * len(events),
        ...         "time": [pt + timedelta(days=d) for d, _ in events], "code": [c for _, c in events],
        ...     })
        >>> samples = [
        ...     pl.concat([future(1, (2.0, "MEDS_DEATH")), future(2, (0.5, "ICU_DISCHARGE"), (2.0, "LAB"),
        ...                (3.0, "ICU_DISCHARGE"))]),
        ...     pl.concat([future(1, (3.0, "ICU_DISCHARGE")), future(2, (1.5, "LAB"), (4.0, "MEDS_DEATH"))]),
        ...     pl.concat([future(1, (1.5, "LAB")), future(2, (2.0, "ICU_DISCHARGE"))]),
        ... ]
        >>> scores = evaluate(encoded.query, FrameOracle(samples))
        >>> scores.columns
        ['subject_id', 'prediction_time', 'n_trajectories', 'n_determinable', 'n_valid', 'n_positive',
         'predicted_boolean_probability']
        >>> scores.drop("prediction_time", "predicted_boolean_probability")
        shape: (2, 5)
        ┌────────────┬────────────────┬────────────────┬─────────┬────────────┐
        │ subject_id ┆ n_trajectories ┆ n_determinable ┆ n_valid ┆ n_positive │
        │ ---        ┆ ---            ┆ ---            ┆ ---     ┆ ---        │
        │ i64        ┆ u32            ┆ u32            ┆ u32     ┆ u32        │
        ╞════════════╪════════════════╪════════════════╪═════════╪════════════╡
        │ 1          ┆ 3              ┆ 2              ┆ 2       ┆ 1          │
        │ 2          ┆ 3              ┆ 3              ┆ 2       ┆ 1          │
        └────────────┴────────────────┴────────────────┴─────────┴────────────┘
        >>> scores["predicted_boolean_probability"].to_list()
        [0.5, 0.5]

        Subject 1's third future never reaches a discharge or death (undeterminable); subject 2's first has
        a discharge inside the one-day gap (determinable, but rejected). The decoded probability averages
        the scored ones.
    """
    options = options or DecodeOptions()
    index = oracle.index.with_row_index(_ROW)
    frames = list(oracle.samples())
    if not frames:
        raise ValueError("The oracle yielded no sampled trajectories.")
    n = len(frames)
    marginals = query.marginals
    draws = options.marginal_draws if options.marginal_draws is not None else query.marginal_draws
    k_draws = max(int(draws), 1) if marginals else 1
    stride = n * k_draws
    rng = np.random.default_rng(options.seed)
    config, label_windows = query.config, query.label_windows
    pairs_by_sample = [_pairs(frame).join(index, on=INDEX_COLUMNS, how="inner") for frame in frames]
    splicer = None
    if marginals:
        splicer = _Splicer.of(marginals, k_draws, query.terminal_codes, frames, pairs_by_sample)

    labeled: list[pl.DataFrame] = []
    counts: list[pl.DataFrame] = []
    pending_events: list[pl.DataFrame] = []
    pending_anchors: list[pl.DataFrame] = []
    pending_rows = 0

    def flush() -> None:
        nonlocal pending_events, pending_anchors, pending_rows
        if not pending_anchors:
            return
        events = pl.concat(pending_events) if pending_events else pl.DataFrame(schema=_EVENT_SCHEMA)
        labeled.append(label_replicates(config, label_windows, events, pl.concat(pending_anchors)))
        pending_events, pending_anchors, pending_rows = [], [], 0

    for i, (frame, pairs) in enumerate(zip(frames, pairs_by_sample, strict=True)):
        if pairs.is_empty():
            continue
        counts.append(pairs.select(pl.col(_ROW), pl.lit(k_draws, dtype=pl.UInt32).alias(N_TRAJECTORIES)))
        own = frame.join(pairs, on=INDEX_COLUMNS, how="inner")
        stand_ins = splicer.splice(i, own, rng) if splicer is not None else {}
        for k in range(k_draws):
            pseudo = (pl.col(_ROW).cast(pl.Int64) * stride + (i * k_draws + k)).alias(SUBJECT_ID)
            parts = [own.select(pseudo, TIME, CODE, NUMERIC_VALUE)]
            if k in stand_ins:
                parts.append(stand_ins[k].select(pseudo, TIME, CODE, NUMERIC_VALUE))
            pending_events.extend(parts)
            pending_anchors.append(pairs.select(pseudo, PREDICTION_TIME))
            pending_rows += sum(len(p) for p in parts)
            if pending_rows >= options.chunk_events:
                flush()
    flush()
    if splicer is not None and splicer.n_alone:
        warnings.warn(
            f"{splicer.n_alone} of {splicer.n_pairs} (row, sample) pairs have no other sample of their row "
            "to take a marginal predicate's events from; their stand-ins were taken from the sample's own "
            "events, which ties the predicate to the drawn code.",
            stacklevel=2,
        )

    empty_labels = pl.DataFrame(
        schema={SUBJECT_ID: pl.Int64, DETERMINABLE: pl.Boolean, SCORED: pl.Boolean, LABEL: pl.Boolean}
    )
    labels = pl.concat([empty_labels, *(f.select(SUBJECT_ID, DETERMINABLE, SCORED, LABEL) for f in labeled)])
    per_row = (
        labels.with_columns((pl.col(SUBJECT_ID) // stride).cast(pl.UInt32).alias(_ROW))
        .group_by(_ROW)
        .agg(
            pl.col(DETERMINABLE).sum().cast(pl.UInt32).alias(N_DETERMINABLE),
            pl.col(SCORED).sum().cast(pl.UInt32).alias(N_VALID),
            (pl.col(SCORED) & pl.col(LABEL).fill_null(False)).sum().cast(pl.UInt32).alias(N_POSITIVE),
        )
    )
    empty_counts = pl.DataFrame(schema={_ROW: pl.UInt32, N_TRAJECTORIES: pl.UInt32})
    n_trajectories = pl.concat([empty_counts, *counts]).group_by(_ROW).agg(pl.col(N_TRAJECTORIES).sum())
    return (
        index.join(n_trajectories, on=_ROW, how="left")
        .join(per_row, on=_ROW, how="left")
        .sort(_ROW)
        .with_columns(pl.col(c).fill_null(0).cast(pl.UInt32) for c in COUNT_COLUMNS)
        .with_columns(
            pl.when(pl.col(N_VALID) > 0)
            .then(pl.col(N_POSITIVE).cast(pl.Float64) / pl.col(N_VALID))
            .alias(PREDICTED_BOOLEAN_PROBABILITY)
        )
        .select(*INDEX_COLUMNS, *COUNT_COLUMNS, PREDICTED_BOOLEAN_PROBABILITY)
    )


_SAMPLE = "__sample"
_RANK = "__rank"
_COUNT = "__count"
_DONOR = "__donor"
_DONOR_RANK = "__donor_rank"
_DRAW = "__draw"
_DRAWN = "__drawn"
_SENTINEL = "__sentinel"
_END = "__end"


@dataclass
class _Splicer:
    """Realizes the marginal predicates of every replicate of one sample (see :func:`evaluate`).

    For a row covered by ``c`` samples, ranked in sample order, the replicate of the sample at rank ``r``
    under draw ``k`` takes marginal ``m``'s stand-in events from the sample at rank
    ``(r + 1 + (k + m) mod (c - 1)) mod c``: always another sample of the same row, the draws cycling through
    them, and distinct marginals taking distinct samples whenever the row has at least as many other samples
    as there are marginals. Each marginal's code is drawn uniformly per (row, sample, draw). A row covered by
    one sample only takes its own events (counted in ``n_alone``). The events are cut after the recipient's
    first terminal event; events at that very time are kept, as they are on the recipient itself.

    Attributes:
        marginals: The marginal draws.
        k_draws: Code draws per sample.
        terminal_codes: The codes at which a trajectory ends.
        coverage: One row per (index row, covering sample): ``__row``, ``__sample``, the sample's rank among
            the row's samples, and their count.
        donor_events: Every sample's events of the marginals' codes, keyed by ``__row`` and ``__sample``.
        n_pairs: The (row, sample) pairs spliced so far.
        n_alone: Those of them whose row no other sample covers.
    """

    marginals: tuple[MarginalDraw, ...]
    k_draws: int
    terminal_codes: tuple[str, ...]
    coverage: pl.DataFrame
    donor_events: pl.DataFrame
    n_pairs: int = 0
    n_alone: int = 0

    @classmethod
    def of(
        cls,
        marginals: Sequence[MarginalDraw],
        k_draws: int,
        terminal_codes: Sequence[str],
        frames: Sequence[pl.DataFrame],
        pairs_by_sample: Sequence[pl.DataFrame],
    ) -> _Splicer:
        """Indexes which samples cover which rows, and the events the stand-ins can be drawn from."""
        samples = [
            pairs.select(_ROW, pl.lit(i, dtype=pl.UInt32).alias(_SAMPLE))
            for i, pairs in enumerate(pairs_by_sample)
        ]
        coverage = (
            pl.concat(samples)
            .sort(_ROW, _SAMPLE)
            .with_columns(
                pl.int_range(pl.len(), dtype=pl.UInt32).over(_ROW).alias(_RANK),
                pl.len().over(_ROW).cast(pl.UInt32).alias(_COUNT),
            )
        )
        codes = sorted(set().union(*(m.codes for m in marginals)))
        donor_events = pl.concat(
            [
                frame.filter(pl.col(CODE).is_in(codes))
                .join(pairs, on=INDEX_COLUMNS, how="inner")
                .select(_ROW, pl.lit(i, dtype=pl.UInt32).alias(_SAMPLE), TIME, CODE, NUMERIC_VALUE)
                for i, (frame, pairs) in enumerate(zip(frames, pairs_by_sample, strict=True))
            ]
        )
        return cls(tuple(marginals), k_draws, tuple(terminal_codes), coverage, donor_events)

    def splice(self, sample: int, own: pl.DataFrame, rng: np.random.Generator) -> dict[int, pl.DataFrame]:
        """The stand-in events of every replicate of ``sample``, by draw: ``__row``, time, sentinel, value.

        Args:
            sample: The recipient sample's position.
            own: The recipient sample's events, with ``__row``.
            rng: The code draws' generator.
        """
        recipients = self.coverage.filter(pl.col(_SAMPLE) == sample).select(_ROW, _RANK, _COUNT).sort(_ROW)
        self.n_pairs += len(recipients)
        self.n_alone += int((recipients[_COUNT] == 1).sum())
        rank, count = pl.col(_RANK).cast(pl.Int64), pl.col(_COUNT).cast(pl.Int64)
        others = pl.max_horizontal(count - 1, pl.lit(1, dtype=pl.Int64))
        assignments = []
        for k in range(self.k_draws):
            for m, marginal in enumerate(self.marginals):
                donor_rank = (
                    pl.when(count > 1).then((rank + 1 + pl.lit(k + m) % others) % count).otherwise(rank)
                )
                drawn = rng.integers(len(marginal.codes), size=len(recipients))
                assignments.append(
                    recipients.select(
                        _ROW,
                        donor_rank.cast(pl.UInt32).alias(_DONOR_RANK),
                        pl.Series(values=marginal.codes, dtype=pl.String).gather(drawn).alias(_DRAWN),
                        pl.lit(k, dtype=pl.Int64).alias(_DRAW),
                        pl.lit(marginal.sentinel).alias(_SENTINEL),
                    )
                )
        donors = self.coverage.select(_ROW, pl.col(_RANK).alias(_DONOR_RANK), pl.col(_SAMPLE).alias(_DONOR))
        spliced = (
            pl.concat(assignments)
            .join(donors, on=[_ROW, _DONOR_RANK], how="inner")
            .join(
                self.donor_events, left_on=[_ROW, _DONOR, _DRAWN], right_on=[_ROW, _SAMPLE, CODE], how="inner"
            )
        )
        if self.terminal_codes:
            ends = (
                own.filter(pl.col(CODE).is_in(self.terminal_codes))
                .group_by(_ROW)
                .agg(pl.col(TIME).min().alias(_END))
            )
            spliced = spliced.join(ends, on=_ROW, how="left").filter(
                pl.col(_END).is_null() | (pl.col(TIME) <= pl.col(_END))
            )
        spliced = spliced.select(_ROW, _DRAW, TIME, pl.col(_SENTINEL).alias(CODE), NUMERIC_VALUE)
        return {key[0]: part for key, part in spliced.partition_by(_DRAW, as_dict=True).items()}


_EVENT_SCHEMA = {
    SUBJECT_ID: pl.Int64,
    TIME: pl.Datetime("us"),
    CODE: pl.String,
    NUMERIC_VALUE: pl.Float64,
}
