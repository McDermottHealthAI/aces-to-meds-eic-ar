"""What a MEDS-EIC-AR model answers natively, and the assumptions that extend it.

An autoregressive trajectory model samples futures given the history. A perfect model samples from the true
conditional law of the future record, so labeling its samples with the task literally is exact for any
future-only task *as far as a sample says what happened*: how codes depend on each other, when death comes
and what precedes it, how often a code recurs, are all in the sample. Death needs nothing: a trajectory that
ends at death is what the task would see on the real record. The assumptions are all about what a sample
cannot say:

- **Past the generated span** (:attr:`Assumption.HORIZON`): an event-bounded window or gap, a window to the
  end of the record, or a temporal reach longer than the span the runner generates. A temporal window past
  the span counts nothing; an event bound past it makes the trajectory undeterminable. Exact only if what was
  not generated would not have changed the label.
- **Value bins** (:attr:`Assumption.VALUE_BINS`): a value-constrained predicate is resolved onto every value
  bin overlapping its constraint, read as ACES reads it (a bound is inclusive only when its flag says so).
  When a bin only partly satisfies the constraint, when a matched code has no value bins (it is read as its
  bare code), without quantized values (the bare code), or on a predicate read as an out-of-vocabulary
  stand-in (whose events are another code's, so nothing can be asked of this code's values), part of the
  constraint is dropped: a one-sided weakening of the predicate, whose effect on the task depends on where
  the predicate is used. A predicate with *no* value constraint is resolved onto its codes' bins too, and
  that costs nothing: a code's bins partition that code's events. A constraint meeting *no* bin of a code the
  vocabulary holds goes the other way: the values it admits fall in no bin, so no event the model emits can
  satisfy it and the predicate is read as never occurring — a strengthening, to the empty set, and not an
  out-of-vocabulary predicate under any ``unmatched`` policy.
- **Out-of-vocabulary predicates** (:attr:`Assumption.MARGINAL_MIXTURE`, :attr:`Assumption.NEVER_OCCURS`): a
  predicate the model cannot emit is decoded as an independent process distributed as a uniformly drawn
  vocabulary code, or as never occurring, per ``EncodeOptions.unmatched``.

The assumptions form a set, not a ladder: :func:`required_assumptions` names the ones a task needs, the empty
set means the task is natively expressible, and :func:`is_natively_expressible` compares against a level.
Every future-only task is expressible under some subset (there is no approximation path: the labeler is ACES
itself), so nothing here ever returns ``None``.
"""

from __future__ import annotations

import copy
from contextlib import redirect_stdout
from dataclasses import dataclass, replace
from datetime import timedelta
from enum import StrEnum
from io import StringIO
from typing import TYPE_CHECKING

from aces.types import TemporalWindowBounds, ToEventWindowBounds
from aces_relaxations import normalize, print_ACES, validate_future_only
from aces_relaxations.predicates import implication

from .expression import MarginalDraw
from .labeler import config_from_dict, config_to_dict, unsatisfiable_criteria, used_predicates
from .vocabulary import (
    UnmatchedPolicy,
    _value_bins,  # the authority on which tokens are value bins, and which only look like one
    matching_codes,
    quantized_codes,
    restrict_to_vocabulary,
    vocabulary_matches,
)

if TYPE_CHECKING:
    from aces.config import PlainPredicateConfig, TaskExtractorConfig
    from aces_relaxations import NormalizedTaskConfig

    from .model import ModelSpec


class Assumption(StrEnum):
    """What a task relies on beyond the model sampling the future truthfully.

    Attributes:
        HORIZON: The task can look past the generated span.
        VALUE_BINS: A value constraint is resolved onto bins (or a bare code) that only partly satisfy it,
            dropped (on a bare code, or on an out-of-vocabulary predicate's stand-in), or met by no bin of a
            code the vocabulary holds, which reads the predicate as never occurring.
        MARGINAL_MIXTURE: An out-of-vocabulary predicate is read as an independent uniform copy of a
            vocabulary code's process.
        NEVER_OCCURS: An out-of-vocabulary predicate is read as never occurring.

    Examples:
        >>> Assumption("horizon")
        <Assumption.HORIZON: 'horizon'>
    """

    HORIZON = "horizon"
    VALUE_BINS = "value_bins"
    MARGINAL_MIXTURE = "marginal_mixture"
    NEVER_OCCURS = "never_occurs"


@dataclass
class EncodeOptions:
    """Options for the encode step.

    Attributes:
        n_samples: Trajectories to sample per index row (advisory to the runner).
        marginal_draws: Code draws per trajectory sample for marginal (out-of-vocabulary) predicates. They
            cost labeling time only, so they are far cheaper than extra trajectories for the same variance
            (``Var = between / N + within / (N K)``).
        event_bound_budget_days: Days budgeted per event-bounded hop when deriving the advisory generation
            horizon.
        unmatched: Out-of-vocabulary predicate policy: ``"marginal"`` (the predicate is an independent process
            distributed as a uniformly drawn vocabulary code, realized at decode time from an independent
            sample's events, its own value constraint dropped), ``"keep"`` (the predicate keeps its code and
            value constraint, and can never match a generated event), or ``"error"``. A predicate whose code
            the vocabulary holds is out of vocabulary under none of them, whatever its value constraint meets.
        quantized_values: Whether to read the vocabulary as quantized, resolving every predicate onto the
            value-bin codes (``HR//value_[100.0,120.0)``) of the codes it matches: a value-constrained
            predicate onto the bins overlapping its constraint (a matched code the vocabulary holds without
            bins is read as its bare code, and one no bin of which meets the constraint never occurs), an
            unconstrained one onto every bin of its codes, which partition those codes' events. Otherwise
            codes are matched literally and value constraints are dropped.
        terminal_codes: Codes at which a trajectory ends; ``None`` takes the model's declaration.
        generated_horizon_days: How far the runner generates, when known: a purely temporal task whose reach
            fits inside it needs nothing from the horizon. Without it, such a task is taken to be generated
            far enough (the advisory horizon is exact for it).
    """

    n_samples: int = 16
    marginal_draws: int = 8
    event_bound_budget_days: float = 30.0
    unmatched: UnmatchedPolicy = "marginal"
    quantized_values: bool = True
    terminal_codes: list[str] | None = None
    generated_horizon_days: float | None = None


@dataclass
class Analysis:
    """How the task reads for the model: the labeler configuration, the marginals, and the assumptions.

    Attributes:
        normalized: The normalized task, with predicates restricted to the model's vocabulary; what the
            trajectories are labeled with.
        label_windows: The label branch's windows, in order from the prediction time.
        marginals: The out-of-vocabulary predicates decoded as marginals.
        terminal_codes: Codes at which a trajectory ends.
        assumptions: The assumptions the task needs.
        notes: What the reading changed, and why, in order.
        horizon_days: The advisory generation horizon (``None`` when a window reaches the record's end).
        needed_days: The exact temporal reach of the task (``inf`` with an event bound, ``None`` at the
            record's end).
        unsatisfiable: The normalized labeler's criteria no trajectory can meet (they contradict each other,
            or require a predicate that can never occur): no trajectory can be scored.
    """

    normalized: NormalizedTaskConfig
    label_windows: tuple[str, ...]
    marginals: tuple[MarginalDraw, ...]
    terminal_codes: tuple[str, ...]
    assumptions: frozenset[Assumption]
    notes: tuple[str, ...]
    horizon_days: float | None
    needed_days: float | None
    unsatisfiable: tuple[str, ...] = ()

    @property
    def task_tree(self) -> str:
        """The normalized task rendered as a tree."""
        strio = StringIO()
        with redirect_stdout(strio):
            print_ACES(self.normalized)
        return strio.getvalue()


def referenced_predicates(task_cfg: TaskExtractorConfig) -> set[str]:
    """The plain predicates a configuration's windows actually use: criteria, labels, and bounding events.

    The trigger is not among them: after the task is re-rooted at the prediction time it only selects the
    cohort, which the index already did (the normalized form's trigger is the synthetic index event).

    Examples:
        >>> from aces_relaxations import normalize
        >>> sorted(referenced_predicates(normalize(sample_ACES_cfg)))
        ['death', 'icu_admission', 'icu_discharge']
    """
    plain = {name for name in used_predicates(task_cfg) if name in task_cfg.plain_predicates}
    return plain - {task_cfg.trigger.predicate}


def _code_only(predicate: PlainPredicateConfig, code: str | dict | None = None) -> PlainPredicateConfig:
    """The predicate's code specification alone (or ``code``'s), with its value constraint dropped.

    Examples:
        >>> from aces.config import PlainPredicateConfig
        >>> _code_only(PlainPredicateConfig("HR", 60, 100, True, True))
        PlainPredicateConfig(code='HR', value_min=None, value_max=None, ...)
        >>> _code_only(PlainPredicateConfig({"any": ["HR", "SBP"]}, value_min=60), "SBP").code
        'SBP'
    """
    return replace(
        predicate,
        code=predicate.code if code is None else code,
        value_min=None,
        value_max=None,
        value_min_inclusive=None,
        value_max_inclusive=None,
    )


def _denotes_a_bin(code: str) -> bool:
    """Whether a vocabulary token denotes a value bin: it is shaped like one, and its bounds are numbers.

    A token that only looks like a bin is an ordinary code, on which no value constraint can be read, exactly
    as :func:`~aces_to_meds_eic_ar.quantized_codes` treats it.

    Examples:
        >>> _denotes_a_bin("HR//value_[0.0,inf)"), _denotes_a_bin("HR"), _denotes_a_bin("N//value_[l,h)")
        (True, False, False)
    """
    return bool(_value_bins([code]))


def _missing_members(predicate: PlainPredicateConfig, vocabulary: list[str], quantized: bool) -> list[str]:
    """The members of an ``any`` list whose code resolves onto no vocabulary code (none for other forms).

    The resolution is the one the rewriter used (:func:`~aces_to_meds_eic_ar.quantized_codes` under
    ``quantized``, literal code matching otherwise), so that a member the labeler can express is never read
    as outside the vocabulary: ``HR`` is outside a bins-only vocabulary literally, and inside it quantized.
    The question is asked of the member's *code* alone: a member the vocabulary holds is in it whatever its
    value constraint meets, so that a value constraint meeting no bin of a member never makes that member an
    out-of-vocabulary code with a stand-in process of its own (:func:`_missed_bins`).

    Examples:
        >>> from aces.config import PlainPredicateConfig
        >>> vocabulary = ["A", "HR//value_[-inf,100.0)", "HR//value_[100.0,inf)"]
        >>> _missing_members(PlainPredicateConfig({"any": ["A", "X", "HR"]}), vocabulary, quantized=False)
        ['HR', 'X']
        >>> _missing_members(PlainPredicateConfig({"any": ["A", "X", "HR"]}), vocabulary, quantized=True)
        ['X']
        >>> high = PlainPredicateConfig({"any": ["A", "X", "HR"]}, value_min=90)
        >>> _missing_members(high, vocabulary, quantized=True)
        ['X']
        >>> bounded = ["A", "HR//value_[0.0,10.0)"]
        >>> _missing_members(PlainPredicateConfig({"any": ["A", "HR"]}, value_min=20), bounded, True)
        []
        >>> _missing_members(PlainPredicateConfig("X"), vocabulary, quantized=False)
        []
    """
    if not (isinstance(predicate.code, dict) and "any" in predicate.code):
        return []
    resolve = quantized_codes if quantized else matching_codes
    return sorted(m for m in predicate.code["any"] if not resolve(_code_only(predicate, m), vocabulary))


def _missed_bins(predicate: PlainPredicateConfig, vocabulary: list[str], quantized: bool) -> list[str]:
    """The bins of a matched code that a value constraint meets *none* of, per code.

    A constraint meeting some of a code's bins and not others is exact: the bins partition that code's
    events, and the events of a bin outside the constraint really do carry a value outside it. Meeting none
    of a code's bins is different — the values the constraint admits fall in no bin of that code, so the
    model can emit no event of it that satisfies the predicate. Reading the constraint on that code
    strengthens it, to the empty set. When that leaves the predicate matching nothing at all, it is still not
    an *out-of-vocabulary* predicate (the vocabulary holds the code it names): it simply never occurs, and no
    stand-in process stands for it.

    Examples:
        >>> from aces.config import PlainPredicateConfig
        >>> vocabulary = ["A", "LAB//value_[0.0,3.0)", "LAB//value_[3.0,5.0)", "KAL//value_[0.0,inf)"]
        >>> _missed_bins(PlainPredicateConfig("LAB", value_min=5), vocabulary, quantized=True)
        ['LAB//value_[0.0,3.0)', 'LAB//value_[3.0,5.0)']
        >>> _missed_bins(PlainPredicateConfig("LAB", value_min=4), vocabulary, quantized=True)
        []
        >>> _missed_bins(PlainPredicateConfig({"regex": "^(LAB|KAL)"}, value_min=5), vocabulary, True)
        ['LAB//value_[0.0,3.0)', 'LAB//value_[3.0,5.0)']

    A predicate with no value constraint misses nothing, nor does one on a code the vocabulary does not hold
    (that one is out of vocabulary) or holds without bins (its constraint is dropped, a weakening), and
    neither does any predicate when the vocabulary is not read as quantized:

        >>> _missed_bins(PlainPredicateConfig("LAB"), vocabulary, quantized=True)
        []
        >>> _missed_bins(PlainPredicateConfig("XX", value_min=5), vocabulary, quantized=True)
        []
        >>> _missed_bins(PlainPredicateConfig("A", value_min=5), vocabulary, quantized=True)
        []
        >>> _missed_bins(PlainPredicateConfig("LAB", value_min=5), vocabulary, quantized=False)
        []
    """
    if not quantized or (predicate.value_min is None and predicate.value_max is None):
        return []
    base_of = {code: base for base, bins in _value_bins(vocabulary).items() for code, _ in bins}
    kept = set(quantized_codes(predicate, vocabulary))
    met = {base_of[code] for code in kept if code in base_of}
    matched = quantized_codes(_code_only(predicate), vocabulary)
    return sorted(c for c in matched if c in base_of and c not in kept and base_of[c] not in met)


def _value_constraint(predicate: PlainPredicateConfig) -> str:
    """Renders a value constraint as ACES reads it: a bound is inclusive only when its flag is set.

    Examples:
        >>> from aces.config import PlainPredicateConfig
        >>> _value_constraint(PlainPredicateConfig("LAB", value_min=5))
        'value > 5.0'
        >>> _value_constraint(PlainPredicateConfig("LAB", value_max=3, value_max_inclusive=True))
        'value <= 3.0'
        >>> _value_constraint(PlainPredicateConfig("LAB", 1, 3, True, False))
        '1.0 <= value < 3.0'
    """
    lo, hi = predicate.value_min, predicate.value_max
    lower = "<=" if predicate.value_min_inclusive else "<"
    upper = "<=" if predicate.value_max_inclusive else "<"
    if lo is None:
        return f"value {upper} {float(hi)}"
    if hi is None:
        return f"value {'>=' if predicate.value_min_inclusive else '>'} {float(lo)}"
    return f"{float(lo)} {lower} value {upper} {float(hi)}"


def drop_vacuous_criteria(task_cfg: TaskExtractorConfig) -> tuple[TaskExtractorConfig, tuple[str, ...]]:
    """Removes the criteria every trajectory meets (at least zero, with no upper bound).

    Such a criterion cannot change a label, but its predicate would still count as one the task uses.

    Returns:
        A copy of the configuration without them, and the dropped criteria described.

    Examples:
        >>> cfg, dropped = drop_vacuous_criteria(sample_ACES_cfg)
        >>> dropped, cfg.windows["gap"].has == sample_ACES_cfg.windows["gap"].has
        ((), True)
        >>> sample_ACES_cfg.windows["gap"].has["icu_discharge"] = (0, None)
        >>> sample_ACES_cfg.windows["target"].has["_ANY_EVENT"] = (None, None)
        >>> cfg, dropped = drop_vacuous_criteria(sample_ACES_cfg)
        >>> dropped
        ('gap: icu_discharge (0, None)', 'target: _ANY_EVENT (None, None)')
        >>> sorted(cfg.windows["gap"].has), cfg.windows["target"].has
        (['discharge_or_death', 'icu_admission'], {})
    """

    def vacuous(lo: int | None, hi: int | None) -> bool:
        return (lo is None or lo <= 0) and hi is None

    dropped = tuple(
        f"{window}: {predicate} ({lo}, {hi})"
        for window, config in task_cfg.windows.items()
        for predicate, (lo, hi) in config.has.items()
        if vacuous(lo, hi)
    )
    if not dropped:
        return copy.deepcopy(task_cfg), dropped
    d = config_to_dict(task_cfg)
    for name, window in task_cfg.windows.items():
        d["windows"][name]["has"] = {
            predicate: f"({lo}, {hi})" for predicate, (lo, hi) in window.has.items() if not vacuous(lo, hi)
        }
    return config_from_dict(d), dropped


def generation_horizon_days(task_cfg: TaskExtractorConfig, event_bound_budget_days: float) -> float | None:
    """How much future time can matter to any window of a (re-rooted) configuration, in days.

    Walks every root-to-leaf path of the window tree summing temporal offsets; a forward event-bounded hop
    contributes ``event_bound_budget_days`` (a budget, not a bound: pass ``inf`` for the exact reach), a
    look-back hop (temporal, or to a prior event) contributes nothing, and a record-end hop makes the horizon
    unbounded (``None``). A forward search that finds the event it starts from contributes nothing either: one
    that includes its anchor (``right_inclusive``), from a position an event search found, for a predicate
    every occurrence of the found one is an occurrence of.

    Examples:
        >>> from aces_relaxations import normalize
        >>> generation_horizon_days(normalize(sample_ACES_cfg), 30.0)
        31.0
        >>> generation_horizon_days(normalize(sample_ACES_cfg), float("inf"))
        inf

        A look-back to a prior event (``end <- P``, which normalization keeps only when that event is
        guaranteed after the prediction time) reaches no further into the future than its anchor, just as a
        temporal look-back does. Unless the window holds both of its ends, normalization also checks that the
        prior event exists, with a search for the next ``P`` from it that includes its anchor: that search
        finds the very event it starts from, so it reaches no further either. Spelled either way, this task
        reaches 35 days, so a runner generating 40 determines it.

        >>> from aces.config import EventConfig, PlainPredicateConfig, WindowConfig
        >>> def since_admission(start_inclusive):
        ...     admitted, undischarged = {"admission": "(1, None)"}, {"discharge": "(None, 0)"}
        ...     return TaskExtractorConfig(
        ...         predicates={
        ...             "admission": PlainPredicateConfig("ICU_ADMISSION"),
        ...             "discharge": PlainPredicateConfig("ICU_DISCHARGE"),
        ...             "death": PlainPredicateConfig("MEDS_DEATH"),
        ...         },
        ...         trigger=EventConfig("admission"),
        ...         windows={
        ...             "input": WindowConfig("trigger", "start + 1d", True, True, index_timestamp="end"),
        ...             "wait": WindowConfig("input.end", "start + 5d", False, True, admitted),
        ...             "target": WindowConfig("wait.end", "start + 30d", False, True, label="death"),
        ...             "since": WindowConfig(
        ...                 "end <- admission", "target.end", start_inclusive, True, undischarged
        ...             ),
        ...         },
        ...     )
        >>> print_ACES(normalize(since_admission(start_inclusive=False), allow_end_rooted=True))
        trigger; **Prediction Time**
        ├── (+5 days, 0:00:00) wait.end
        │   └── (+30 days, 0:00:00) target.end; **Label: Presence of death**
        ├── (+5 days, 0:00:00) wait_criteria.end (at least 1 admission)
        ├── (+35 days, 0:00:00) since__wait__target.end
        │   └── (prior admission) since.start (no discharge)
        └── (+35 days, 0:00:00) since_bounding_event__wait__target.end
            └── (prior admission) since_bounding_event__since.start
                └── (next admission) since_bounding_event.end (at least 1 admission)
        >>> inf = float("inf")
        >>> for start_inclusive in (True, False):
        ...     task = since_admission(start_inclusive)
        ...     normalized = normalize(task, allow_end_rooted=True)
        ...     budgeted, exact = (generation_horizon_days(normalized, days) for days in (30.0, inf))
        ...     fits = required_assumptions(task, sample_model, generated_horizon_days=40.0)
        ...     short = required_assumptions(task, sample_model, generated_horizon_days=30.0)
        ...     print(start_inclusive, budgeted, exact, sorted(map(str, fits)), sorted(map(str, short)))
        True 35.0 35.0 [] ['horizon']
        False 35.0 35.0 [] ['horizon']

        A search from a found event moves forward when it does not include its anchor, or when it searches for
        something the found event need not be:

        >>> def after_admission(end, end_inclusive):
        ...     return TaskExtractorConfig(
        ...         predicates={
        ...             "admission": PlainPredicateConfig("ICU_ADMISSION"),
        ...             "discharge": PlainPredicateConfig("ICU_DISCHARGE"),
        ...         },
        ...         trigger=EventConfig("admission"),
        ...         windows={
        ...             "wait": WindowConfig("trigger", "start + 5d", True, True, {"admission": "(2, None)"}),
        ...             "since": WindowConfig("end <- admission", "wait.end", False, True),
        ...             "after": WindowConfig("since.start", end, True, end_inclusive),
        ...         },
        ...     )
        >>> for end, end_inclusive in (
        ...     ("start -> admission", True), ("start -> admission", False), ("start -> discharge", True)
        ... ):
        ...     print(end, end_inclusive, generation_horizon_days(after_admission(end, end_inclusive), 30.0))
        start -> admission True 5.0
        start -> admission False 35.0
        start -> discharge True 35.0
    """
    root = task_cfg.window_tree
    implies = implication(task_cfg)

    def walk(node) -> float | None:
        best = 0.0
        own = getattr(node, "endpoint_expr", None)
        # the predicate an event occurs of at this node's time, when an event search found the node
        found = own.end_event.lstrip("-") if isinstance(own, ToEventWindowBounds) else None
        for child in node.children:
            bound = getattr(child, "endpoint_expr", None)
            if isinstance(bound, TemporalWindowBounds):
                # a look-back hop reaches no further into the future than its anchor
                step = max(bound.window_size / timedelta(days=1), 0.0)
            elif bound is None:
                step = 0.0
            elif getattr(bound, "end_event", "").lstrip("-").startswith("_RECORD"):
                return None
            elif bound.end_event.startswith("-"):
                # a look-back to a prior event lands between the prediction time and its anchor
                step = 0.0
            elif bound.right_inclusive and found is not None and implies(found, bound.end_event):
                # a search that includes its anchor, for what the event found there is, finds that event
                step = 0.0
            else:
                step = event_bound_budget_days
            sub = walk(child)
            if sub is None:
                return None
            best = max(best, step + sub)
        return best

    return walk(root)


def analyze(
    task_cfg: TaskExtractorConfig, model: ModelSpec, options: EncodeOptions | None = None
) -> Analysis:
    """Reads a future-only task for the model: restricts, normalizes, and names the assumptions.

    Args:
        task_cfg: The ACES task configuration. It is not modified.
        model: The model, whose vocabulary (when declared) restricts the predicates.
        options: Encode options.

    Returns:
        The analysis.

    Raises:
        ValueError: If the task is not guaranteeably future-only; if a predicate the labeler uses is
            static, or matches on other columns than the code and the numeric value (a sampled future carries
            neither); if a predicate the labeler uses is decoded as a marginal but the model declares an empty
            vocabulary to draw its stand-in code from; or, under ``unmatched="error"``, if a predicate the
            labeler uses matches no vocabulary code, or is an ``any`` list with members outside the
            vocabulary.

    Examples:
        >>> analysis = analyze(sample_ACES_cfg, sample_model)
        >>> sorted(map(str, analysis.assumptions)), analysis.horizon_days, analysis.needed_days
        (['horizon'], 31.0, inf)
        >>> print(analysis.task_tree)
        trigger; **Prediction Time**
        ├── (+1 day, 0:00:00) gap.end
        │   └── (next discharge_or_death) target.end; **Label: Presence of death**
        ├── (+1 day, 0:00:00) gap_criteria.end (no discharge_or_death, icu_admission)
        └── (+1 day, 0:00:00) target_bounding_event__gap.end
            └── (next discharge_or_death) target_bounding_event.end (at least 1 discharge_or_death)
        <BLANKLINE>
        >>> for note in analysis.notes: print(f"- {note}")
        - conditions are KEPT: trajectories failing a criterion are rejected at decode time rather than the
          criterion being dropped
        - event-bounded hop(s) budgeted at 30.0 days each in the advisory generation horizon

        What the labeler reads for a value-constrained predicate: the value bins overlapping the constraint
        (never the binned code's own bare token, whose events carry no value the constraint can hold on); the
        bare code, the constraint dropped, for a code the vocabulary holds without bins; for a predicate
        the vocabulary cannot express at all, the original code *and* constraint under ``unmatched="keep"``
        (so that it matches no emitted event, as the never-occurs reading says), or a stand-in sentinel with
        the constraint dropped under ``unmatched="marginal"`` (:attr:`Assumption.VALUE_BINS` again: a
        stand-in's events are another code's, so no constraint on this code's values can be honoured):

        >>> from aces.config import EventConfig, PlainPredicateConfig, WindowConfig
        >>> def labeler_predicate(label_pred, vocabulary, **options):
        ...     cfg = TaskExtractorConfig(
        ...         predicates={"admission": PlainPredicateConfig("ICU_ADMISSION"), "label": label_pred},
        ...         trigger=EventConfig("admission"),
        ...         windows={
        ...             "input": WindowConfig("trigger", "start + 1d", True, True, index_timestamp="end"),
        ...             "target": WindowConfig("input.end", "start + 30d", False, True, label="label"),
        ...         },
        ...     )
        ...     model = ModelSpec(Path("."), {"vocabulary": vocabulary})
        ...     analysis = analyze(cfg, model, EncodeOptions(**options))
        ...     predicate = analysis.normalized.plain_predicates["label"]
        ...     assumptions = sorted(map(str, analysis.assumptions))
        ...     print(predicate.code, predicate.value_min, predicate.value_min_inclusive, assumptions)
        >>> hr_above_100 = PlainPredicateConfig("HR", value_min=100)
        >>> labeler_predicate(hr_above_100, ["HR//value_[-inf,100.0)", "HR//value_[100.0,inf)"])
        HR//value_[100.0,inf) None None ['value_bins']
        >>> labeler_predicate(hr_above_100, ["HR//value_[-inf,100.0]", "HR//value_(100.0,inf)"])
        HR//value_(100.0,inf) None None []
        >>> labeler_predicate(hr_above_100, ["ICU_ADMISSION", "HR"])
        HR None None ['value_bins']
        >>> labeler_predicate(hr_above_100, ["ICU_ADMISSION", "SBP"], unmatched="keep")
        HR 100 None ['never_occurs']
        >>> labeler_predicate(hr_above_100, ["ICU_ADMISSION", "SBP"])
        _MARGINAL_label None None ['marginal_mixture', 'value_bins']

        A task written against the tokenizer's own vocabulary names a value-bin token outright. It resolves
        onto that token, and a value constraint on it is read against that token's own interval, exactly as
        one reached through its base code is: exact for ``>= 100`` on ``[100.0,inf)``, a weakening for a
        constraint the token's interval only partly satisfies:

        >>> bins = ["HR//value_[-inf,100.0)", "HR//value_[100.0,inf)"]
        >>> named = PlainPredicateConfig("HR//value_[100.0,inf)", value_min=100, value_min_inclusive=True)
        >>> labeler_predicate(named, bins)
        HR//value_[100.0,inf) None None []
        >>> labeler_predicate(PlainPredicateConfig("HR//value_[-inf,100.0)", value_min=50), bins)
        HR//value_[-inf,100.0) None None ['value_bins']

        A value constraint meeting *no* bin of a code the vocabulary does hold is not an out-of-vocabulary
        predicate under any policy: the model can emit no event satisfying it, so it is read as never
        occurring, keeping its code and its constraint, with no stand-in process. A code the vocabulary does
        not hold at all is out of vocabulary as before:

        >>> low_bins = ["ICU_ADMISSION", "HR//value_[0.0,60.0)"]
        >>> for policy in ("marginal", "keep", "error"):
        ...     labeler_predicate(hr_above_100, low_bins, unmatched=policy)
        HR 100 None ['value_bins']
        HR 100 None ['value_bins']
        HR 100 None ['value_bins']
        >>> labeler_predicate(PlainPredicateConfig("SBP", value_min=100), low_bins)
        _MARGINAL_label None None ['marginal_mixture', 'value_bins']

        A predicate with *no* value constraint is resolved onto the bins too, which is exact and needs no
        assumption: a code's bins partition that code's events, so "an ``HR`` event" is "an ``HR`` event in
        one of ``HR``'s bins", together with a bare ``HR`` token where the vocabulary keeps one. A vocabulary
        that bins a code without keeping a bare token for it — what a real tokenizer produces — therefore does
        not put that code out of vocabulary; a vocabulary without the code at all still does:

        >>> hr = PlainPredicateConfig("HR")
        >>> labeler_predicate(hr, ["HR//value_[-inf,100.0)", "HR//value_[100.0,inf)"])
        {'any': ['HR//value_[-inf,100.0)', 'HR//value_[100.0,inf)']} None None []
        >>> labeler_predicate(hr, ["HR", "HR//value_[100.0,inf)"])
        {'any': ['HR', 'HR//value_[100.0,inf)']} None None []
        >>> labeler_predicate(hr, ["ICU_ADMISSION", "SBP"])
        _MARGINAL_label None None ['marginal_mixture']

        A criterion every trajectory meets (at least zero events, here of a predicate the model cannot emit)
        cannot change a label: it is dropped before normalizing, and needs no assumption and no marginal:

        >>> vacuous = TaskExtractorConfig(
        ...     predicates={
        ...         "admission": PlainPredicateConfig("ICU_ADMISSION"),
        ...         "death": PlainPredicateConfig("MEDS_DEATH"),
        ...         "x": PlainPredicateConfig("X"),
        ...     },
        ...     trigger=EventConfig("admission"),
        ...     windows={
        ...         "input": WindowConfig("trigger", "start + 1d", True, True, index_timestamp="end"),
        ...         "target": WindowConfig(
        ...             "input.end", "start + 30d", False, True, has={"x": "(0, None)"}, label="death"
        ...         ),
        ...     },
        ... )
        >>> analysis = analyze(vacuous, sample_model)
        >>> analysis.assumptions, analysis.marginals
        (frozenset(), ())
        >>> print(analysis.notes[1])
        vacuous criteria dropped (every trajectory meets them): target: x (0, None)

        A partly matched ``any`` list keeps its in-vocabulary members, and each member outside the vocabulary
        becomes a marginal of its own, with its own sentinel code in the list (under ``unmatched="keep"`` the
        list is its in-vocabulary members alone). An out-of-vocabulary code is one process wherever it
        appears: here the criterion on ``x`` reads the list's ``X`` -- a stand-in process under
        ``"marginal"``, and under ``"keep"`` a predicate nothing emitted matches, which leaves the criterion
        requiring it unsatisfiable.

        >>> a_x_or_y, x = PlainPredicateConfig({"any": ["A", "X", "Y"]}), PlainPredicateConfig("X")
        >>> target = WindowConfig("input.end", "start + 30d", False, True, {"x": "(1, None)"}, label="label")
        >>> partly = TaskExtractorConfig(
        ...     predicates={"a": PlainPredicateConfig("A"), "label": a_x_or_y, "x": x},
        ...     trigger=EventConfig("a"),
        ...     windows={
        ...         "input": WindowConfig("trigger", "start + 1d", True, True, index_timestamp="end"),
        ...         "target": target,
        ...     },
        ... )
        >>> a_and_b = ModelSpec(Path("."), {"vocabulary": ["A", "B"]})
        >>> for policy in ("marginal", "keep"):
        ...     analysis = analyze(partly, a_and_b, EncodeOptions(unmatched=policy))
        ...     predicates = analysis.normalized.plain_predicates
        ...     print(policy, predicates["label"].code, predicates["x"].code)
        ...     for marginal in analysis.marginals:
        ...         print(f"  {marginal.sentinel}: {marginal}")
        ...     for note in analysis.notes[1:]:
        ...         print(f"  - {note}")
        marginal {'any': ['A', '_MARGINAL_label//X', '_MARGINAL_label//Y']} _MARGINAL_label//X
          _MARGINAL_label//X: label[X] := events of c from an independent sample, c ~ Uniform(2 codes)
          _MARGINAL_label//Y: label[Y] := events of c from an independent sample, c ~ Uniform(2 codes)
          - vocabulary: predicate 'label' has members outside the model vocabulary (['X', 'Y']); it is read as
            its in-vocabulary members or one marginal process per member outside it (one per code), each
            assumed IID with the vocabulary: the events of an independently drawn in-vocabulary code, taken
            from an independent sample of the same row and cut at the sample's own death (marginalized by
            Monte Carlo)
          - vocabulary: predicate 'x' stands for the same out-of-vocabulary code (X) as marginal label[X], and
            reads the same stand-in process
        keep A X
          - vocabulary: predicate 'label' has members outside the model vocabulary (['X', 'Y']); they are
            dropped: on generated trajectories they can never occur
          - vocabulary: predicate 'x' matches no emittable code; on generated trajectories it can never occur
            (labels behave as if the event never happens)
          - unsatisfiable criteria: target_criteria: x (1, None), which never occurs; no trajectory can be
            scored, so every row abstains

        Every predicate standing for one out-of-vocabulary code reads one stand-in process, whatever value
        constraint it carries. A stand-in's events are a drawn vocabulary code's, so their numeric values say
        nothing about the values of the code the predicate names: no constraint can be honoured on one, and
        each is dropped (:attr:`Assumption.VALUE_BINS`). ``LAB``, ``LAB > 5`` and ``LAB <= 3`` are therefore
        the same events here, as any ``LAB`` above 5 is a ``LAB`` on a record too:

        >>> labs = TaskExtractorConfig(
        ...     predicates={
        ...         "a": PlainPredicateConfig("A"),
        ...         "lab": PlainPredicateConfig("LAB"),
        ...         "high": PlainPredicateConfig("LAB", value_min=5),
        ...         "low": PlainPredicateConfig("LAB", value_max=3, value_max_inclusive=True),
        ...     },
        ...     trigger=EventConfig("a"),
        ...     windows={
        ...         "input": WindowConfig("trigger", "start + 1d", True, True, index_timestamp="end"),
        ...         "target": WindowConfig(
        ...             "input.end", "start -> low", False, True, {"high": "(1, None)"}, label="lab"
        ...         ),
        ...     },
        ... )
        >>> analysis = analyze(labs, a_and_b)
        >>> [marginal.name for marginal in analysis.marginals]
        ['high']
        >>> for name in ("high", "lab", "low"):
        ...     print(name, analysis.normalized.plain_predicates[name].code)
        high _MARGINAL_high
        lab _MARGINAL_high
        low _MARGINAL_high
        >>> sorted(map(str, analysis.assumptions))
        ['horizon', 'marginal_mixture', 'value_bins']
        >>> for note in analysis.notes[1:]:
        ...     print(f"- {note}")
        - vocabulary: predicate 'high' matches no emittable code; ...
        - value constraint of predicate 'high' (value > 5.0) dropped on its stand-in process for LAB: a
          stand-in's events are a drawn vocabulary code's, whose values say nothing about the constrained
          code's, so every stand-in event counts (a weakening)
        - vocabulary: predicate 'lab' stands for the same out-of-vocabulary code (LAB) as marginal high, and
          reads the same stand-in process
        - vocabulary: predicate 'low' stands for the same out-of-vocabulary code (LAB) as marginal high, and
          reads the same stand-in process
        - value constraint of predicate 'low' (value <= 3.0) dropped on its stand-in process for LAB: ...
        - event-bounded hop(s) budgeted at 30.0 days each in the advisory generation horizon
    """
    options = options or EncodeOptions()
    validate_future_only(task_cfg)
    notes: list[str] = [
        "conditions are KEPT: trajectories failing a criterion are rejected at decode time rather than the "
        "criterion being dropped"
    ]
    cfg, vacuous = drop_vacuous_criteria(task_cfg)
    if vacuous:
        notes.append(f"vacuous criteria dropped (every trajectory meets them): {'; '.join(vacuous)}")
    assumptions: set[Assumption] = set()
    unmatched = Assumption.MARGINAL_MIXTURE if options.unmatched == "marginal" else Assumption.NEVER_OCCURS

    vocabulary = None if model.vocabulary is None else sorted(model.vocabulary)
    matches: dict[str, list[str]] = {}
    missed_bins: dict[str, list[str]] = {}
    # the vocabulary's value-bin tokens: a resolved token outside them denotes no bin, so no value constraint
    # can be read on it (a bare code, or one that only looks like a bin because its bounds are not numbers)
    bin_tokens = {code for code in vocabulary or [] if _denotes_a_bin(code)}
    if vocabulary is not None:
        # the classifier reads the vocabulary exactly as the rewriter below rewrites with it
        matches = vocabulary_matches(cfg, vocabulary, quantized_values=options.quantized_values)
        missed_bins = {
            name: _missed_bins(pred, vocabulary, options.quantized_values)
            for name, pred in cfg.plain_predicates.items()
        }
        # a predicate whose code the vocabulary holds but whose value constraint meets no bin of it can never
        # match a generated event: it is read as never occurring, keeping its code and constraint, and no
        # policy for out-of-vocabulary predicates applies to it — the vocabulary holds the code it names
        never_occurring = [
            name
            for name, missed in missed_bins.items()
            if missed
            and not matches[name]
            and not _missing_members(cfg.plain_predicates[name], vocabulary, options.quantized_values)
        ]
        # "error" refuses only the predicates the labeler uses, which are known after normalizing
        policy = "keep" if options.unmatched == "error" else options.unmatched
        cfg = restrict_to_vocabulary(
            cfg, vocabulary, unmatched=policy, quantized_values=options.quantized_values
        )
        for name in never_occurring:
            cfg.predicates[name] = copy.deepcopy(task_cfg.predicates[name])
    normalized = normalize(cfg, allow_end_rooted=True)
    referenced = sorted(referenced_predicates(normalized))
    for name in referenced:
        original = task_cfg.plain_predicates[name]
        if original.static:
            raise ValueError(
                f"Predicate '{name}' is static (a subject-level fact): a sampled future holds no static "
                "events, so the labeler cannot evaluate it. A static predicate can only select the cohort, "
                "which the index does."
            )
        if original.other_cols:
            columns = sorted(original.other_cols)
            raise ValueError(
                f"Predicate '{name}' matches on other columns ({columns}): a sampled future holds only "
                "codes, numeric values and times, so the labeler cannot evaluate it."
            )

    marginals: list[MarginalDraw] = []
    refused: list[str] = []
    refused_members: dict[str, list[str]] = {}
    by_code: dict[str, MarginalDraw] = {}
    pointers: dict[str, str | list[str]] = {}
    # the predicates no emitted event can match, by either reading that gets there: a criterion requiring
    # one of them is met by no trajectory
    never: set[str] = set()
    for name in referenced:
        original = task_cfg.plain_predicates.get(name)
        if original is None or vocabulary is None:
            continue
        valued = original.value_min is not None or original.value_max is not None
        quantized = options.quantized_values
        # per matched code: under a value constraint the bins meeting it, or the bare code of a code without
        # bins; unconstrained, every bin of the code (its bins partition its events) and its bare code
        resolved: set[str] = set(matches.get(name, []))
        if valued and quantized:
            # the rewriter's own resolution, read under both partial-overlap policies: it is exact when the
            # two agree, and a resolved token that denotes no bin is one the constraint was dropped on
            include = set(quantized_codes(original, vocabulary, partial="include"))
            exclude = set(quantized_codes(original, vocabulary, partial="exclude"))
            bare = sorted(include - bin_tokens)
            if include != exclude:
                assumptions.add(Assumption.VALUE_BINS)
                notes.append(
                    f"value quantization: predicate '{name}' resolved onto quantized value-bin codes; bins "
                    "partly satisfying the constraint are included (a weakening)"
                )
            elif include & bin_tokens:
                notes.append(f"value quantization: predicate '{name}' resolved exactly onto value-bin codes")
            if bare:
                assumptions.add(Assumption.VALUE_BINS)
                notes.append(
                    f"value constraint of predicate '{name}' dropped on {bare}, which the vocabulary holds "
                    "without value-bin codes: every such event counts (a weakening)"
                )
            if missed_bins.get(name):
                assumptions.add(Assumption.VALUE_BINS)
                notes.append(
                    f"value constraint of predicate '{name}' ({_value_constraint(original)}) meets none of "
                    f"the value bins {missed_bins[name]} of the codes it matches: their events can never "
                    "satisfy it (a strengthening)"
                )
        elif valued and resolved:
            assumptions.add(Assumption.VALUE_BINS)
            notes.append(
                f"value constraint of predicate '{name}' dropped: every '{original.code}' event counts (a "
                "weakening)"
            )
        missing = _missing_members(original, vocabulary, quantized)
        if resolved and not missing:
            continue
        if missed_bins.get(name) and not missing:
            # its code is in the vocabulary and only its value constraint matches nothing there: it is read
            # as never occurring under every policy, and no stand-in process stands for it
            never.add(name)
            notes.append(
                f"vocabulary: predicate '{name}' matches no emittable code under its value constraint, but "
                "the vocabulary holds the code it names: it is read as never occurring (labels behave as if "
                "the event never happens), not as an out-of-vocabulary predicate"
            )
            continue
        if options.unmatched == "error":
            if resolved:
                refused_members[name] = missing
            else:
                refused.append(name)
            continue
        assumptions.add(unmatched)
        outside = f"vocabulary: predicate '{name}' has members outside the model vocabulary ({missing})"
        if options.unmatched == "keep":
            if resolved:
                notes.append(f"{outside}; they are dropped: on generated trajectories they can never occur")
            else:
                never.add(name)
                notes.append(
                    f"vocabulary: predicate '{name}' matches no emittable code; on generated trajectories it "
                    "can never occur (labels behave as if the event never happens)"
                )
            continue
        if not vocabulary:
            raise ValueError(
                f"Predicate '{name}' is decoded as a marginal, but the model declares an empty vocabulary to "
                "draw its stand-in code from."
            )
        # one process per out-of-vocabulary code wherever it appears, whatever the value constraints on it (a
        # regex matching nothing is its own): the matched set or one marginal process per unmatched member, so
        # that none is silently dropped
        stands_for = missing or [original.code if isinstance(original.code, str) else None]
        sentinels, shared = [], False
        for code in stands_for:
            draw = None if code is None else by_code.get(code)
            if draw is None:
                draw = MarginalDraw(name, tuple(vocabulary), code if missing else None)
                marginals.append(draw)
                if code is not None:
                    by_code[code] = draw
            elif not missing:
                shared = True
                notes.append(
                    f"vocabulary: predicate '{name}' stands for the same out-of-vocabulary code ({code}) as "
                    f"marginal {draw.name}, and reads the same stand-in process"
                )
            sentinels.append(draw.sentinel)
        pointers[name] = [*sorted(resolved), *sentinels] if missing else sentinels[0]
        iid = (
            "assumed IID with the vocabulary: the events of an independently drawn in-vocabulary code, taken "
            "from an independent sample of the same row and cut at the sample's own death (marginalized by "
            "Monte Carlo)"
        )
        if not missing:
            if not shared:
                notes.append(f"vocabulary: predicate '{name}' matches no emittable code; {iid}")
        elif resolved:
            notes.append(
                f"{outside}; it is read as its in-vocabulary members or one marginal process per member "
                f"outside it (one per code), each {iid}"
            )
        else:
            notes.append(
                f"vocabulary: predicate '{name}' matches no emittable code; it is read as one marginal "
                f"process per member of its list (one per code), each {iid}"
            )
        if valued:
            # a stand-in's events are a drawn vocabulary code's: their values say nothing about this code's
            assumptions.add(Assumption.VALUE_BINS)
            codes = missing or ([original.code] if stands_for[0] else [])
            stand_ins = f" for {', '.join(codes)}" if codes else ""
            notes.append(
                f"value constraint of predicate '{name}' ({_value_constraint(original)}) dropped on its "
                f"stand-in process{'es' if len(sentinels) > 1 else ''}{stand_ins}: a stand-in's events are a "
                "drawn vocabulary code's, whose values say nothing about the constrained code's, so every "
                "stand-in event counts (a weakening)"
            )
    if refused:
        raise ValueError(f"Predicates match no vocabulary code: {refused}.")
    for name, missing in refused_members.items():
        raise ValueError(f"Predicate '{name}' has members outside the vocabulary: {missing}.")
    for name, code in pointers.items():
        normalized.plain_predicates[name].code = code if isinstance(code, str) else {"any": code}
    unsatisfiable = unsatisfiable_criteria(normalized, never)
    if unsatisfiable:
        notes.append(
            f"unsatisfiable criteria: {'; '.join(unsatisfiable)}; no trajectory can be scored, so every row "
            "abstains"
        )

    horizon = generation_horizon_days(normalized, options.event_bound_budget_days)
    needed = generation_horizon_days(normalized, float("inf"))
    generated = options.generated_horizon_days
    if needed is None:
        notes.append(
            "a window reaches the end of the record: the generation horizon is unbounded (the runner's own "
            "budget applies), and a trajectory's last generated event is read as the end of its record"
        )
        assumptions.add(Assumption.HORIZON)
    elif needed == float("inf"):
        notes.append(
            f"event-bounded hop(s) budgeted at {options.event_bound_budget_days} days each in the advisory "
            "generation horizon"
        )
        assumptions.add(Assumption.HORIZON)
    elif generated is not None and needed > generated:
        notes.append(
            f"the task reaches {needed:g} days past the prediction time but the runner generates "
            f"{generated:g}: temporal windows past the generated span count nothing"
        )
        assumptions.add(Assumption.HORIZON)

    terminal = tuple(
        sorted(model.terminal_codes if options.terminal_codes is None else options.terminal_codes)
    )
    return Analysis(
        normalized,
        tuple(e.name for e in normalized.label_branch.edges),
        tuple(marginals),
        terminal,
        frozenset(assumptions),
        tuple(notes),
        horizon,
        needed,
        unsatisfiable,
    )


def required_assumptions(
    task_cfg: TaskExtractorConfig,
    model: ModelSpec,
    options: EncodeOptions | None = None,
    generated_horizon_days: float | None = None,
) -> frozenset[Assumption]:
    """Names the assumptions under which labeling a perfect model's samples answers the task.

    Args:
        task_cfg: The ACES task configuration. It is not modified.
        model: The model, whose vocabulary (when declared) restricts the predicates.
        options: Encode options (``unmatched``, ``quantized_values``, the event-bound budget).
        generated_horizon_days: How far the runner generates, when known; overrides the option.

    Returns:
        The set of :class:`Assumption` the task needs; empty when it is natively expressible.

    Raises:
        ValueError: In the cases :func:`analyze` lists (a task that is not future-only, or one whose labeler
            uses a predicate the options or a sampled future cannot read).

    Examples:
        The sample task ends at the next ICU discharge or death: an event-bounded window, so the generated
        span has to reach it. Everything else is in the vocabulary.

        >>> sorted(map(str, required_assumptions(sample_ACES_cfg, sample_model)))
        ['horizon']

        A fixed-duration window over vocabulary codes needs nothing:

        >>> from aces.config import EventConfig, PlainPredicateConfig, WindowConfig
        >>> def task(label_pred, horizon="start + 30d", trigger="ICU_ADMISSION"):
        ...     return TaskExtractorConfig(
        ...         predicates={"admission": PlainPredicateConfig(trigger), "label": label_pred},
        ...         trigger=EventConfig("admission"),
        ...         windows={
        ...             "input": WindowConfig("trigger", "start + 1d", True, True, index_timestamp="end"),
        ...             "target": WindowConfig("input.end", horizon, False, True, label="label"),
        ...         },
        ...     )
        >>> required_assumptions(task(PlainPredicateConfig("MEDS_DEATH")), sample_model)
        frozenset()

        So does a predicate on a code the vocabulary holds only as value bins (the sample vocabulary keeps no
        bare ``HR``): the bins partition the code's events, so resolving onto them is exact.

        >>> required_assumptions(task(PlainPredicateConfig("HR")), sample_model)
        frozenset()

        A value constraint is read as ACES reads it (a bound is inclusive only when its flag says so) against
        each value bin's own brackets. It is exact when every bin it overlaps lies inside it: ``>= 100`` over
        the sample vocabulary's ``[100.0,inf)``. It is a weakening when a bin only partly satisfies it:
        ``> 100`` (the default flag) against ``[100.0,inf)``, which holds 100; a bound inside a bin; and
        ``<= 60``, which ``[60.0,100.0)`` satisfies only at 60:

        >>> ge_100 = task(PlainPredicateConfig("HR", value_min=100, value_min_inclusive=True))
        >>> required_assumptions(ge_100, sample_model)
        frozenset()
        >>> for label in (
        ...     PlainPredicateConfig("HR", value_min=100),
        ...     PlainPredicateConfig("HR", value_min=110),
        ...     PlainPredicateConfig("HR", value_max=60, value_max_inclusive=True),
        ... ):
        ...     print(sorted(map(str, required_assumptions(task(label), sample_model))))
        ['value_bins']
        ['value_bins']
        ['value_bins']

        A value constraint on a code the vocabulary holds without value bins is read on the bare code, the
        constraint dropped (a weakening): the code is not out of vocabulary, whatever the policy says about
        codes that are:

        >>> bare_hr = ModelSpec(Path("."), {"vocabulary": ["ICU_ADMISSION", "MEDS_DEATH", "HR"]})
        >>> high_hr = task(PlainPredicateConfig("HR", value_min=100))
        >>> for policy in ("marginal", "keep", "error"):
        ...     needed = required_assumptions(high_hr, bare_hr, EncodeOptions(unmatched=policy))
        ...     print(policy, sorted(map(str, needed)))
        marginal ['value_bins']
        keep ['value_bins']
        error ['value_bins']

        A value constraint meeting no bin of a code the vocabulary holds is a strengthening of it, to the
        empty set: the predicate can never occur, but it is not out of vocabulary under any policy either
        (the vocabulary holds the code it names, so no stand-in process stands for it):

        >>> low_bins = ModelSpec(Path("."), {"vocabulary": ["ICU_ADMISSION", "HR//value_[0.0,60.0)"]})
        >>> for policy in ("marginal", "keep", "error"):
        ...     needed = required_assumptions(high_hr, low_bins, EncodeOptions(unmatched=policy))
        ...     print(policy, sorted(map(str, needed)))
        marginal ['value_bins']
        keep ['value_bins']
        error ['value_bins']

        A predicate outside the vocabulary is a mixture (or never occurs, per the options):

        >>> sorted(map(str, required_assumptions(task(PlainPredicateConfig("LAB//X")), sample_model)))
        ['marginal_mixture']
        >>> oov = task(PlainPredicateConfig("LAB//X"))
        >>> sorted(map(str, required_assumptions(oov, sample_model, EncodeOptions(unmatched="keep"))))
        ['never_occurs']
        >>> required_assumptions(oov, ModelSpec(Path("."), {"vocabulary": []}))
        Traceback (most recent call last):
            ...
        ValueError: Predicate 'label' is decoded as a marginal, but the model declares an empty vocabulary to
        draw its stand-in code from.

        Only the predicates the labeler uses count, under every policy: an out-of-vocabulary trigger (the
        index already applied the cohort selection it makes) needs nothing, and ``unmatched="error"`` refuses
        only a predicate the labeler uses:

        >>> oov_trigger = task(PlainPredicateConfig("MEDS_DEATH"), trigger="NOT_IN_VOCABULARY")
        >>> for policy in ("marginal", "keep", "error"):
        ...     options = EncodeOptions(unmatched=policy)
        ...     print(policy, required_assumptions(oov_trigger, sample_model, options))
        marginal frozenset()
        keep frozenset()
        error frozenset()
        >>> required_assumptions(oov, sample_model, EncodeOptions(unmatched="error"))
        Traceback (most recent call last):
            ...
        ValueError: Predicates match no vocabulary code: ['label'].

        An ``any`` list only some of whose members the model can emit is read as its in-vocabulary members
        together with, per the policy, one marginal process per member outside the vocabulary (or those
        members never occurring); ``unmatched="error"`` refuses it:

        >>> death_or_hospice = task(PlainPredicateConfig({"any": ["MEDS_DEATH", "HOSPICE"]}))
        >>> for policy in ("marginal", "keep"):
        ...     needed = required_assumptions(death_or_hospice, sample_model, EncodeOptions(unmatched=policy))
        ...     print(policy, sorted(map(str, needed)))
        marginal ['marginal_mixture']
        keep ['never_occurs']
        >>> required_assumptions(death_or_hospice, sample_model, EncodeOptions(unmatched="error"))
        Traceback (most recent call last):
            ...
        ValueError: Predicate 'label' has members outside the vocabulary: ['HOSPICE'].

        A temporal reach longer than the generated span needs the horizon; one that fits does not:

        >>> cfg = task(PlainPredicateConfig("MEDS_DEATH"))
        >>> sorted(map(str, required_assumptions(cfg, sample_model, generated_horizon_days=20.0)))
        ['horizon']
        >>> required_assumptions(cfg, sample_model, generated_horizon_days=30.0)
        frozenset()
    """
    options = copy.copy(options) if options is not None else EncodeOptions()
    if generated_horizon_days is not None:
        options.generated_horizon_days = generated_horizon_days
    return analyze(task_cfg, model, options).assumptions


def is_natively_expressible(
    task_cfg: TaskExtractorConfig,
    model: ModelSpec,
    level: frozenset[Assumption] | set[Assumption] = frozenset(),
    options: EncodeOptions | None = None,
) -> bool:
    """Whether the task is expressible for the model under (at most) the given assumptions.

    Raises:
        ValueError: In the cases :func:`analyze` lists (a task that is not future-only, or one whose labeler
            uses a predicate the options or a sampled future cannot read).

    Examples:
        >>> is_natively_expressible(sample_ACES_cfg, sample_model)
        False
        >>> is_natively_expressible(sample_ACES_cfg, sample_model, {Assumption.HORIZON})
        True
    """
    return required_assumptions(task_cfg, model, options) <= frozenset(level)
