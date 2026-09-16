"""Which assumptions a task needs before a perfect MEDS-EIC-AR model's samples determine its answer.

An autoregressive trajectory model samples futures given the history. A perfect model samples from the true
conditional law of the future record, so labeling its samples with the task literally is exact for any task
*as far as a sample says what happened*. The converter's assumptions are all about what a sample cannot say:

- **Past the generated span** (:attr:`Assumption.HORIZON`): an event-bounded window or gap, a window to the
  end of the record, or a temporal reach longer than the span the runner generates. A temporal window past
  the span counts nothing; an event bound past it makes the trajectory undeterminable. Exact only if what was
  not generated would not have changed the label.
- **Value bins** (:attr:`Assumption.VALUE_BINS`): a value-constrained predicate whose bounds are not edges of
  the vocabulary's value bins is resolved onto every bin that overlaps the constraint, partly overlapping bins
  included: a weakening, one-sided.
- **Out-of-vocabulary predicates** (:attr:`Assumption.MARGINAL_MIXTURE`, :attr:`Assumption.NEVER_OCCURS`): a
  predicate the model cannot emit is decoded as an independent process distributed as a uniformly drawn
  vocabulary code, or as never occurring, per ``EncodeOptions.unmatched``.

Death needs nothing: a trajectory that ends at death is what the task would see on the real record. The
assumptions form a set, not a ladder; :func:`required_assumptions` names the ones a task needs, and the empty
set means the task is natively expressible.
"""

import copy
from enum import StrEnum

from aces.config import TaskExtractorConfig
from aces_relaxations import restrict_to_vocabulary, validate_future_only, vocabulary_matches
from aces_relaxations.vocabulary import quantized_value_codes

from .decode import referenced_predicates
from .encode import EncodeOptions, strip_to_future_windows
from .model import ModelSpec
from .query import generation_horizon_days


class Assumption(StrEnum):
    """What a task relies on beyond the model sampling the future truthfully.

    Attributes:
        HORIZON: The task can look past the generated span.
        VALUE_BINS: A value constraint is resolved onto bins that only partly satisfy it.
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


def required_assumptions(
    task_cfg: TaskExtractorConfig,
    model: ModelSpec,
    options: EncodeOptions | None = None,
    generated_horizon_days: float | None = None,
) -> frozenset[Assumption]:
    """Names the assumptions under which labeling a perfect model's samples answers the task.

    The configuration is read as :func:`~aces_to_meds_eic_ar.encode.to_model_query` reads it: predicates are
    restricted to the model's vocabulary and the task is re-rooted at the prediction time. Only predicates the
    re-rooted windows use count (the trigger selects the cohort, which the index already did).

    Args:
        task_cfg: The ACES task configuration. It is not modified.
        model: The model, whose vocabulary (when declared) restricts the predicates.
        options: Encode options (``unmatched``, ``quantized_values``, the event-bound budget).
        generated_horizon_days: How far the runner generates, when known. A purely temporal task whose reach
            fits inside it needs nothing from the horizon; without it, such a task is taken to be generated
            far enough (the encode's advisory horizon is exact for it).

    Returns:
        The set of :class:`Assumption` the task needs; empty when it is natively expressible.

    Examples:
        The sample task ends at the next ICU discharge or death: an event-bounded window, so the generated
        span has to reach it. Everything else is in the vocabulary.

        >>> sorted(map(str, required_assumptions(sample_ACES_cfg, sample_model)))
        ['horizon']

        A fixed-duration window over vocabulary codes needs nothing; a value constraint on a bin edge is
        exact, one inside a bin is a weakening; a predicate outside the vocabulary is a mixture (or never
        occurs, per the options):

        >>> from aces.config import EventConfig, PlainPredicateConfig, WindowConfig
        >>> def task(label_pred, horizon="start + 30d"):
        ...     return TaskExtractorConfig(
        ...         predicates={"admission": PlainPredicateConfig("ICU_ADMISSION"), "label": label_pred},
        ...         trigger=EventConfig("admission"),
        ...         windows={
        ...             "input": WindowConfig("trigger", "start + 1d", True, True, index_timestamp="end"),
        ...             "target": WindowConfig("input.end", horizon, False, True, label="label"),
        ...         },
        ...     )
        >>> required_assumptions(task(PlainPredicateConfig("MEDS_DEATH")), sample_model)
        frozenset()
        >>> required_assumptions(task(PlainPredicateConfig("HR", value_min=100)), sample_model)
        frozenset()
        >>> inside = task(PlainPredicateConfig("HR", value_min=110))
        >>> sorted(map(str, required_assumptions(inside, sample_model)))
        ['value_bins']
        >>> sorted(map(str, required_assumptions(task(PlainPredicateConfig("LAB//X")), sample_model)))
        ['marginal_mixture']
        >>> keep = EncodeOptions(unmatched="keep")
        >>> sorted(map(str, required_assumptions(task(PlainPredicateConfig("LAB//X")), sample_model, keep)))
        ['never_occurs']

        A temporal reach longer than the generated span needs the horizon; one that fits does not:

        >>> cfg = task(PlainPredicateConfig("MEDS_DEATH"))
        >>> sorted(map(str, required_assumptions(cfg, sample_model, generated_horizon_days=20.0)))
        ['horizon']
        >>> required_assumptions(cfg, sample_model, generated_horizon_days=30.0)
        frozenset()
    """
    options = options or EncodeOptions()
    validate_future_only(task_cfg)
    original = task_cfg
    task_cfg = copy.deepcopy(task_cfg)
    out: set[Assumption] = set()

    if model.vocabulary is not None:
        matches = vocabulary_matches(task_cfg, model.vocabulary)
        task_cfg = restrict_to_vocabulary(
            task_cfg,
            model.vocabulary,
            unmatched=options.unmatched,
            quantized_values=options.quantized_values,
        )
        relaxed = strip_to_future_windows(task_cfg)
        unmatched = (
            Assumption.MARGINAL_MIXTURE if options.unmatched == "marginal" else Assumption.NEVER_OCCURS
        )
        for name in sorted(referenced_predicates(relaxed)):
            pred = original.plain_predicates.get(name)
            valued = pred is not None and not (pred.value_min is None and pred.value_max is None)
            if valued and options.quantized_values:
                # a value constraint is matched through the value-bin codes, not the bare code
                include = set(quantized_value_codes(pred, model.vocabulary, partial="include"))
                exclude = set(quantized_value_codes(pred, model.vocabulary, partial="exclude"))
                if not include:
                    out.add(unmatched)
                elif include != exclude:
                    out.add(Assumption.VALUE_BINS)
            elif not matches.get(name, [None]):
                out.add(unmatched)
    else:
        relaxed = strip_to_future_windows(task_cfg)

    needed = generation_horizon_days(relaxed, float("inf"))
    if (
        needed is None
        or needed == float("inf")
        or (generated_horizon_days is not None and needed > generated_horizon_days)
    ):
        out.add(Assumption.HORIZON)
    return frozenset(out)
