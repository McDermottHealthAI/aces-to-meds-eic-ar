"""Relax a future-only ACES task for labeling generated MEDS-EIC-AR trajectories.

An autoregressive model needs almost no relaxation: generated trajectories are MEDS data, so the task can be
applied to them with ACES itself. What has to change is the vocabulary:

1. Convert to the universal normalized form (assumption-free; anchored at the prediction time, which is
   where a generated trajectory begins).
2. Restrict every predicate to the codes the model can generate. Value constraints are resolved onto the
   quantized value-bin codes the model emits (``HR//value_[105.1,107.5)``), unless the trajectories have been
   back-resolved to raw values, in which case they apply as they are.
3. A predicate left with no codes cannot be evaluated on a trajectory. At decode time it is stood in for by
   a code sampled uniformly from the vocabulary, repeatedly, and the label is averaged over the samples on
   which the trajectory matches the task.
"""

import copy
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

import numpy as np
from aces.config import TaskExtractorConfig
from aces_relaxations import matching_codes, normalize, restrict_to_vocabulary


@dataclass(frozen=True)
class ArTask:
    """The relaxed task: a normalized, vocabulary-restricted configuration plus what could not be matched.

    Attributes:
        task: The normalized configuration, with predicates restricted to the vocabulary where possible.
        unmatched: The plain predicates that match no vocabulary code, in order.
        vocabulary: The vocabulary (needed at decode time to sample codes for ``unmatched``), or ``None``.
        notes: The approximations made.
    """

    task: TaskExtractorConfig
    unmatched: tuple[str, ...] = ()
    vocabulary: tuple[str, ...] | None = None
    notes: tuple[str, ...] = ()

    def with_sampled_codes(self, rng: np.random.Generator) -> TaskExtractorConfig:
        """A copy of the task in which each unmatched predicate is a code sampled from the vocabulary.

        Examples:
            >>> relaxed = relax(sample_ACES_cfg, vocabulary=["ICU_ADMISSION", "LAB//A", "LAB//B"])
            >>> relaxed.unmatched
            ('icu_discharge', 'death')
            >>> sampled = relaxed.with_sampled_codes(np.random.default_rng(0))
            >>> sampled.predicates["death"].code, sampled.predicates["icu_discharge"].code
            ('LAB//A', 'LAB//B')
        """
        task = copy.deepcopy(self.task)
        for name in self.unmatched:
            task.predicates[name].code = str(rng.choice(self.vocabulary))
        return task


def relax(
    task_cfg: TaskExtractorConfig, vocabulary: Iterable[str] | None = None, quantized_values: bool = True
) -> ArTask:
    """Relaxes a future-only ACES task for labeling generated trajectories.

    Args:
        task_cfg: The task configuration.
        vocabulary: The codes the model can generate. If ``None``, predicates are left as they are.
        quantized_values: Whether the model's trajectories carry quantized value-bin codes, so that value
            constraints must be resolved onto bins; if ``False`` they are applied to ``numeric_value``.

    Returns:
        The relaxed task.

    Examples:
        >>> relaxed = relax(sample_ACES_cfg)
        >>> print_ACES(relaxed.task)
        trigger; **Prediction Time**
        ├── (+1 day, 0:00:00) gap.end
        │   └── (next discharge_or_death) target.end; **Label: Presence of death**
        │       └── (next discharge_or_death) target_bounding_event.end (at least 1 discharge_or_death)
        └── (+1 day, 0:00:00) gap_criteria.end (no discharge_or_death, icu_admission)
        >>> relaxed.unmatched, relaxed.notes
        ((), ())

    With a vocabulary, predicates are restricted to it; a regex predicate becomes the codes it matches, and
    predicates matching nothing are reported so they can be sampled at decode time:

        >>> vocab = ["ICU_ADMISSION", "MEDS_DEATH//HOSPITAL", "MEDS_DEATH//HOME", "LAB//A"]
        >>> relaxed = relax(sample_ACES_cfg, vocab)
        >>> relaxed.task.predicates["death"].code
        {'any': ['MEDS_DEATH//HOME', 'MEDS_DEATH//HOSPITAL']}
        >>> relaxed.unmatched
        ('icu_discharge',)
        >>> for note in relaxed.notes: print(note)
        predicate 'icu_discharge' matches no vocabulary code: stood in for by codes sampled uniformly from the
        vocabulary at decode time
    """
    normalized = normalize(task_cfg, allow_end_rooted=True)
    if vocabulary is None:
        return ArTask(normalized)

    vocab = tuple(sorted(set(vocabulary)))
    notes: list[str] = []
    with_values = [
        n
        for n, p in normalized.plain_predicates.items()
        if p.value_min is not None or p.value_max is not None
    ]
    if with_values and quantized_values:
        notes.append(
            f"value constraints on {with_values} resolved onto quantized value-bin codes (bins partly "
            "overlapping the constraint are included)"
        )
    restricted = restrict_to_vocabulary(
        normalized,
        vocab,
        unmatched="keep",
        drop_value_constraints=quantized_values,
        quantized_values=quantized_values,
    )
    # The normalized configuration's trigger is the synthetic index-event predicate, which is switched on in
    # the predicate table rather than matched against data, so it is never "unmatched".
    unmatched = tuple(
        n
        for n, p in restricted.plain_predicates.items()
        if n != restricted.trigger.predicate and not matching_codes(p, vocab)
    )
    for name in unmatched:
        notes.append(
            f"predicate '{name}' matches no vocabulary code: stood in for by codes sampled uniformly from "
            "the vocabulary at decode time"
        )
    return ArTask(restricted, unmatched, vocab, tuple(notes))


def relaxation_summary(relaxed: ArTask) -> dict[str, Any]:
    """The parts of a relaxed task that are recorded in the query bundle."""
    return {"unmatched": list(relaxed.unmatched), "notes": list(relaxed.notes)}
