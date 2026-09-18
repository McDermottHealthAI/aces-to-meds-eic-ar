"""Encode a future-only ACES task into the evaluable query of a MEDS-EIC-AR model.

Because an autoregressive model answers by *sampling futures and labeling them*, almost none of the task is
given up: the query is the task's own normalized form (criteria included; trajectories failing one are
rejected at decode time), the model's vocabulary having been applied to its predicates. What the encoding
records is which assumptions the reading needs (:mod:`~aces_to_meds_eic_ar.native`) and every note about it.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .expression import QUERY_FILENAME, TrajectoryQuery
from .model import MODEL_NAME
from .native import Analysis, Assumption, EncodeOptions, analyze

if TYPE_CHECKING:
    from aces.config import TaskExtractorConfig

    from .model import ModelSpec


@dataclass
class EncodedTask:
    """An ACES task encoded for MEDS-EIC-AR: the evaluable query, its assumptions, and every note.

    Attributes:
        task: The original task configuration.
        model: The model the task was encoded for.
        query: The evaluable query (the executable contract for the decode step).
        assumptions: The assumptions under which the query's value is the task's answer (empty when the task
            is natively expressible).
        notes: Every assumption and reduction made, in order.
        analysis: The reading behind the query.
        options: The encode options used.
    """

    task: TaskExtractorConfig
    model: ModelSpec
    query: TrajectoryQuery
    assumptions: frozenset[Assumption]
    notes: tuple[str, ...]
    analysis: Analysis
    options: EncodeOptions

    @property
    def horizon_days(self) -> float | None:
        """The advisory generation horizon."""
        return self.query.horizon_days

    @property
    def n_samples(self) -> int:
        """Trajectories to sample per index row."""
        return self.query.n_samples

    @property
    def task_tree(self) -> str:
        """The normalized task configuration (the labeler) rendered as a tree."""
        return self.analysis.task_tree

    def describe(self) -> str:
        """A one-line description of the decoded quantity."""
        text = (
            "fraction of sampled futures the task labels positive, among those it scores (label window "
            "resolved, every criterion held)"
        )
        if self.query.marginals:
            names = ", ".join(m.name for m in self.query.marginals)
            text += f"; {names} read as uniformly drawn vocabulary codes' events from an independent sample"
        return text

    @property
    def report(self) -> str:
        """A human-readable record of the encoding: the decoded quantity, the formula, and every note."""
        assumptions = ", ".join(sorted(map(str, self.assumptions))) or "none: natively expressible"
        lines = [
            f"# {MODEL_NAME} relaxation report",
            "",
            f"Decoded quantity: **{self.describe()}**",
            "",
            f"Formula: `{self.query}`",
            "",
            f"Assumptions: **{assumptions}**",
            "",
            "Labeler (trajectories are labeled with exactly this):",
            "",
            "```",
            self.task_tree.rstrip(),
            "```",
            "",
            f"Generation: {self.n_samples} trajectories/row, advisory horizon {self.horizon_days} days.",
            "",
            "Reductions and consequences:",
            "",
        ]
        lines.extend(f"- {note}" for note in self.notes)
        return "\n".join(lines) + "\n"

    def to_dict(self) -> dict[str, Any]:
        """The ``query.json`` contents: the query and the contract around it."""
        return {
            **self.query.to_dict(),
            "assumptions": sorted(map(str, self.assumptions)),
            "description": self.describe(),
            "notes": list(self.notes),
        }

    def write_query(self, output_dir: str | Path) -> Path:
        """Writes ``query.json`` into ``output_dir`` and returns the file path."""
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        fp = output_dir / QUERY_FILENAME
        fp.write_text(json.dumps(self.to_dict(), indent=2))
        return fp


@dataclass(frozen=True)
class Query:
    """What ``query.json`` holds once read back: the query and the contract around it.

    Examples:
        >>> encoded = encode(sample_ACES_cfg, sample_model)
        >>> with tempfile.TemporaryDirectory() as tmp:
        ...     _ = encoded.write_query(tmp)
        ...     query = Query.read(tmp)
        >>> query.query == encoded.query, sorted(map(str, query.assumptions))
        (True, ['horizon'])
    """

    query: TrajectoryQuery
    assumptions: frozenset[Assumption]
    description: str
    notes: tuple[str, ...]

    @classmethod
    def read(cls, path: str | Path) -> Query:
        """Reads a query from ``query.json`` (or a directory containing it)."""
        path = Path(path)
        if path.is_dir():
            path = path / QUERY_FILENAME
        d = json.loads(path.read_text())
        return cls(
            TrajectoryQuery.from_dict(d),
            frozenset(Assumption(a) for a in d.get("assumptions", [])),
            d.get("description", ""),
            tuple(d.get("notes", [])),
        )


def encode(
    task_cfg: TaskExtractorConfig, model: ModelSpec, options: EncodeOptions | dict | None = None
) -> EncodedTask:
    """Encodes a future-only ACES task into an evaluable query for MEDS-EIC-AR.

    Args:
        task_cfg: The (raw) ACES task configuration. It is not modified. It must be guaranteeably future-only.
        model: The model to encode for.
        options: Encode options (an :class:`~aces_to_meds_eic_ar.native.EncodeOptions` or a mapping of its
            fields).

    Returns:
        The encoded task.

    Raises:
        ValueError: If the task is not guaranteeably future-only; if a predicate the labeler uses is
            static, or matches on other columns than the code and the numeric value (a sampled future carries
            neither); if a predicate the labeler uses is decoded as a marginal but the model declares an empty
            vocabulary to draw its stand-in code from; or, under ``unmatched="error"``, if a predicate the
            labeler uses matches no vocabulary code, or is an ``any`` list with members outside the
            vocabulary.

    Examples:
        >>> encoded = encode(sample_ACES_cfg, sample_model)
        >>> print(encoded.describe())
        fraction of sampled futures the task labels positive, among those it scores (label window resolved,
        every criterion held)
        >>> sorted(map(str, encoded.assumptions)), encoded.horizon_days
        (['horizon'], 31.0)
        >>> print(encoded.task_tree)
        trigger; **Prediction Time**
        ├── (+1 day, 0:00:00) gap.end
        │   └── (next discharge_or_death) target.end; **Label: Presence of death**
        ├── (+1 day, 0:00:00) gap_criteria.end (no discharge_or_death, icu_admission)
        └── (+1 day, 0:00:00) target_bounding_event__gap.end
            └── (next discharge_or_death) target_bounding_event.end (at least 1 discharge_or_death)
        <BLANKLINE>

        A task that is not future-only is rejected:

        >>> from aces.config import EventConfig, PlainPredicateConfig, TaskExtractorConfig, WindowConfig
        >>> cfg = TaskExtractorConfig(
        ...     predicates={"a": PlainPredicateConfig("A"), "b": PlainPredicateConfig("B")},
        ...     trigger=EventConfig("a"),
        ...     windows={
        ...         "input": WindowConfig("trigger", "start + 1d", True, True, index_timestamp="end"),
        ...         "before": WindowConfig("end - 3d", "input.end", True, True, label="b"),
        ...     },
        ... )
        >>> encode(cfg, sample_model)
        Traceback (most recent call last):
            ...
        ValueError: The task configuration is not guaranteeably future-only:...

        A task whose criteria no trajectory can meet is encoded, but nothing is scored under them: here the
        normalized labeler merges two contradictory criteria into one no count meets (ACES itself would
        refuse to run it), the query records that, and every row abstains while its label window still
        resolves. A criterion requiring a predicate the vocabulary leaves unable to occur is recorded the
        same way (:func:`~aces_to_meds_eic_ar.labeler.unsatisfiable_criteria`):

        >>> contradictory = TaskExtractorConfig(
        ...     predicates={"a": PlainPredicateConfig("A"), "b": PlainPredicateConfig("B")},
        ...     trigger=EventConfig("a"),
        ...     windows={
        ...         "input": WindowConfig("trigger", "start + 1d", True, True, index_timestamp="end"),
        ...         "w0": WindowConfig("input.end", "start + 1d", False, True, {"b": "(1, None)"}, label="a"),
        ...         "w1": WindowConfig("input.end", "start + 1d", False, True, {"b": "(None, 0)"}),
        ...     },
        ... )
        >>> encoded = encode(contradictory, ModelSpec(Path("."), {"vocabulary": ["A", "B"]}))
        >>> encoded.query.unsatisfiable
        ('w0__w1: b (1, 0)',)
        >>> print(encoded.notes[-1])
        unsatisfiable criteria: w0__w1: b (1, 0); no trajectory can be scored, so every row abstains
        >>> TrajectoryQuery.from_dict(json.loads(json.dumps(encoded.query.to_dict()))) == encoded.query
        True
        >>> from aces_to_meds_eic_ar.expression import evaluate
        >>> pt = datetime(2020, 1, 1)
        >>> sample = pl.DataFrame({
        ...     "subject_id": [1, 1], "prediction_time": [pt, pt], "code": ["A", "B"],
        ...     "time": [pt + timedelta(hours=6), pt + timedelta(hours=12)],
        ... })
        >>> scores = evaluate(encoded.query, FrameOracle([sample, sample]))
        >>> scores.select("n_trajectories", "n_determinable", "n_valid", "n_positive").row(0)
        (2, 2, 0, 0)
        >>> scores["predicted_boolean_probability"].to_list()
        [None]

        A sampled future carries only codes, values and times, so a predicate the labeler uses is refused when
        it is static (a subject-level fact) or matches on other columns. Declared but unused, a static
        predicate only selects the cohort, which the index already did: the labeler leaves it out, and the
        task decodes.

        >>> from aces.config import DerivedPredicateConfig
        >>> def death_task(label="death", **extra):
        ...     predicates = {
        ...         "admission": PlainPredicateConfig("ICU_ADMISSION"),
        ...         "death": PlainPredicateConfig("MEDS_DEATH"),
        ...         **extra,
        ...     }
        ...     return TaskExtractorConfig(
        ...         predicates=predicates,
        ...         trigger=EventConfig("admission"),
        ...         windows={
        ...             "input": WindowConfig("trigger", "start + 1d", True, True, index_timestamp="end"),
        ...             "target": WindowConfig("input.end", "start + 30d", False, True, label=label),
        ...         },
        ...     )
        >>> male = PlainPredicateConfig("GENDER//M", static=True)
        >>> male_death = DerivedPredicateConfig("and(death, male)")
        >>> encode(death_task("male_death", male=male, male_death=male_death), sample_model)
        Traceback (most recent call last):
            ...
        ValueError: Predicate 'male' is static (a subject-level fact): a sampled future holds no static
        events, so the labeler cannot evaluate it. A static predicate can only select the cohort, which the
        index does.
        >>> text = PlainPredicateConfig("MEDS_DEATH", other_cols={"text_value": "x"})
        >>> encode(death_task("text", text=text), sample_model)
        Traceback (most recent call last):
            ...
        ValueError: Predicate 'text' matches on other columns (['text_value']): a sampled future holds only
        codes, numeric values and times, so the labeler cannot evaluate it.
        >>> encoded = encode(death_task(male=male, text=text), sample_model)
        >>> sorted(encoded.query.labeler["predicates"])
        ['death', 'index_event']
        >>> sample = pl.DataFrame({
        ...     "subject_id": [1, 2], "prediction_time": [pt, pt], "code": ["MEDS_DEATH", "ICU_DISCHARGE"],
        ...     "time": [pt + timedelta(days=2), pt + timedelta(days=3)],
        ... })
        >>> evaluate(encoded.query, FrameOracle([sample]))["predicted_boolean_probability"].to_list()
        [1.0, 0.0]
    """
    if options is None:
        options = EncodeOptions()
    elif not isinstance(options, EncodeOptions):
        options = EncodeOptions(**dict(options))
    analysis = analyze(task_cfg, model, options)
    query = TrajectoryQuery.of(
        analysis.normalized,
        analysis.label_windows,
        analysis.marginals,
        analysis.terminal_codes,
        analysis.horizon_days,
        options.n_samples,
        options.marginal_draws,
        analysis.unsatisfiable,
    )
    return EncodedTask(task_cfg, model, query, analysis.assumptions, analysis.notes, analysis, options)
