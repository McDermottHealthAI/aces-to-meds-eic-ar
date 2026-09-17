"""Deterministic checks of how the decode realizes marginal (out-of-vocabulary) predicates on sampled futures.

Each check builds a handful of trajectory samples by hand, so that the value a correct splice gives is known
exactly (a vocabulary of one code makes every stand-in code draw the same).
"""

from datetime import datetime, timedelta
from pathlib import Path

import polars as pl
import pytest
from aces.config import EventConfig, PlainPredicateConfig, TaskExtractorConfig, WindowConfig

from aces_to_meds_eic_ar import DecodeOptions, EncodeOptions, FrameOracle, ModelSpec, encode, score

PT = datetime(2020, 1, 1)


def sample(*rows: tuple[int, float, str]) -> pl.DataFrame:
    """A trajectory sample: ``(subject_id, day after the prediction time, code)`` events."""
    return pl.DataFrame(
        {
            "subject_id": [s for s, _, _ in rows],
            "prediction_time": [PT] * len(rows),
            "time": [PT + timedelta(days=d) for _, d, _ in rows],
            "code": [c for _, _, c in rows],
            "numeric_value": [None] * len(rows),
        },
        schema_overrides={"subject_id": pl.Int64, "numeric_value": pl.Float64},
    )


def label_task(label: PlainPredicateConfig, days: int = 30) -> TaskExtractorConfig:
    """``label`` within ``days`` of the prediction time."""
    return TaskExtractorConfig(
        predicates={"trigger_event": PlainPredicateConfig("TRIGGER"), "label": label},
        trigger=EventConfig("trigger_event"),
        windows={
            "input": WindowConfig("trigger", "start + 1h", True, True, index_timestamp="end"),
            "target": WindowConfig("input.end", f"start + {days}d", False, True, label="label"),
        },
    )


def probabilities(scores: pl.DataFrame) -> dict[int, float | None]:
    """The decoded probability per subject."""
    return dict(scores.select("subject_id", "predicted_boolean_probability").iter_rows())


def test_partly_matched_any_list_keeps_its_out_of_vocabulary_members():
    """``any(A, HOSPICE)`` with only ``A`` in the vocabulary is not silently ``A``.

    Sample 0 has no ``A``; sample 1 has one. Under ``marginal``, HOSPICE is a uniformly drawn vocabulary
    code's process (always ``A`` here) taken from the other sample, so both samples are positive; under
    ``keep`` HOSPICE never occurs and sample 0 is negative.
    """
    task = label_task(PlainPredicateConfig({"any": ["A", "HOSPICE"]}))
    model = ModelSpec(Path("model"), {"vocabulary": ["A"]})
    oracle = FrameOracle([sample((1, 5.0, "B")), sample((1, 2.0, "A"))])

    marginal = encode(task, model, EncodeOptions(n_samples=2, marginal_draws=2))
    assert [(m.predicate, m.member) for m in marginal.query.marginals] == [("label", "HOSPICE")]
    assert probabilities(score(marginal, oracle)) == {1: 1.0}

    keep = encode(task, model, EncodeOptions(n_samples=2, unmatched="keep"))
    assert keep.query.marginals == ()
    assert probabilities(score(keep, oracle)) == {1: 0.5}


def test_an_out_of_vocabulary_code_is_one_process_wherever_it_appears():
    """``any(B, X)`` up to the first ``X``: the list's ``X`` is the bound's, so a resolved window holds it.

    The vocabulary is ``A`` and ``B``; no sample holds a ``B``. A draw of ``B`` for ``X`` leaves the bound
    unresolved; a draw of ``A`` resolves it at the donor's first ``A``, and that very event is in the label
    list, so every scored replicate is positive. Two independent draws (one for the list's member, one for the
    bound) would score some replicates negative.
    """
    task = TaskExtractorConfig(
        predicates={
            "trigger_event": PlainPredicateConfig("TRIGGER"),
            "label": PlainPredicateConfig({"any": ["B", "X"]}),
            "x": PlainPredicateConfig("X"),
        },
        trigger=EventConfig("trigger_event"),
        windows={
            "input": WindowConfig("trigger", "start + 1h", True, True, index_timestamp="end"),
            "target": WindowConfig("input.end", "start -> x", False, True, label="label"),
        },
    )
    model = ModelSpec(Path("model"), {"vocabulary": ["A", "B"]})
    encoded = encode(task, model, EncodeOptions(n_samples=3, marginal_draws=8))
    assert [m.name for m in encoded.query.marginals] == ["label[X]"]
    oracle = FrameOracle([sample((1, 2.0, "A")), sample((1, 4.0, "A")), sample((1, 6.0, "A"))])
    row = score(encoded, oracle).row(0, named=True)
    assert row["n_valid"] > 0
    assert row["predicted_boolean_probability"] == 1.0


def test_a_list_wholly_outside_the_vocabulary_is_one_process_per_member():
    """``any(X, Y)`` with neither in the vocabulary is the union of two independent stand-in processes."""
    task = label_task(PlainPredicateConfig({"any": ["X", "Y"]}))
    encoded = encode(task, ModelSpec(Path("model"), {"vocabulary": ["A"]}), EncodeOptions(n_samples=2))
    assert [m.name for m in encoded.query.marginals] == ["label[X]", "label[Y]"]
    assert encoded.query.config.plain_predicates["label"].code == {
        "any": ["_MARGINAL_label//X", "_MARGINAL_label//Y"]
    }


def test_the_donor_is_a_sample_that_covers_the_row():
    """A stand-in's events come from another sample *of the same row*, not from whichever file comes next.

    Subject 2 appears only in samples 0 and 3 (the runner emitted nothing for it in 1 and 2), both with an in-
    window ``A``; every stand-in code is ``A``, so every replicate of both subjects is positive.
    """
    task = label_task(PlainPredicateConfig("OOV_CODE"))
    encoded = encode(task, ModelSpec(Path("model"), {"vocabulary": ["A"]}), EncodeOptions(marginal_draws=3))
    both = sample((1, 2.0, "A"), (2, 3.0, "A"))
    oracle = FrameOracle([both, sample((1, 2.0, "A")), sample((1, 2.0, "A")), both])
    scores = score(encoded, oracle)
    assert scores["n_trajectories"].to_list() == [12, 6]
    assert scores["n_valid"].to_list() == [12, 6]
    assert probabilities(scores) == {1: 1.0, 2: 1.0}


def test_a_row_no_other_sample_covers_takes_its_own_events_with_one_warning():
    """With no other sample of its row, a stand-in comes from the row's own sample, with one warning."""
    task = label_task(PlainPredicateConfig("OOV_CODE"))
    encoded = encode(task, ModelSpec(Path("model"), {"vocabulary": ["A"]}), EncodeOptions(marginal_draws=2))
    oracle = FrameOracle([sample((1, 2.0, "A"), (2, 2.0, "A"), (3, 2.0, "A")), sample((1, 5.0, "A"))])
    with pytest.warns(UserWarning, match=r"^2 of 4 \(row, sample\) pairs") as record:
        scores = score(encoded, oracle)
    assert len(record) == 1
    assert probabilities(scores) == {1: 1.0, 2: 1.0, 3: 1.0}


def test_the_code_is_drawn_per_row():
    """Each index row draws its own stand-in codes: rows do not all share one draw per sample.

    Every sample of every row holds one in-window ``A`` and no ``B``, so a replicate is positive exactly when
    its draw is ``A``. With one draw per sample, 60 rows sharing the draws would all decode to the same value.
    """
    task = label_task(PlainPredicateConfig("OOV_CODE"))
    encoded = encode(
        task, ModelSpec(Path("model"), {"vocabulary": ["A", "B"]}), EncodeOptions(marginal_draws=1)
    )
    rows = [(subject, 2.0, "A") for subject in range(1, 61)]
    scores = score(encoded, FrameOracle([sample(*rows), sample(*rows)]), DecodeOptions(seed=0))
    assert set(scores["predicted_boolean_probability"].to_list()) == {0.0, 0.5, 1.0}


def two_marginal_task() -> TaskExtractorConfig:
    """``x`` up to (and including) the first ``y``, both outside the vocabulary."""
    return TaskExtractorConfig(
        predicates={
            "trigger_event": PlainPredicateConfig("TRIGGER"),
            "x": PlainPredicateConfig("X"),
            "y": PlainPredicateConfig("Y"),
        },
        trigger=EventConfig("trigger_event"),
        windows={
            "input": WindowConfig("trigger", "start + 1h", True, True, index_timestamp="end"),
            "target": WindowConfig("input.end", "start -> y", False, True, label="x"),
        },
    )


def test_distinct_marginals_take_distinct_donors_when_the_row_has_enough_samples():
    """Two marginal predicates in one replicate are two independent processes: they take different donors.

    The row is covered by three of four samples, with its ``A`` on days 1, 2 and 3 (every stand-in code is
    ``A``). With two other samples per replicate and two draws, ``x`` and ``y`` take the two donors in both
    orders, so ``x`` falls by the first ``y`` in exactly half the replicates. Sharing one donor would make
    ``x`` and ``y`` the same stream (every replicate positive). With only one other sample, sharing is
    unavoidable.
    """
    encoded = encode(
        two_marginal_task(), ModelSpec(Path("model"), {"vocabulary": ["A"]}), {"marginal_draws": 2}
    )
    oracle = FrameOracle(
        [
            sample((1, 1.0, "A"), (2, 1.0, "A")),
            sample((2, 2.0, "A")),
            sample((1, 2.0, "A")),
            sample((1, 3.0, "A")),
        ]
    )
    row = score(encoded, oracle).row(0, named=True)
    assert (row["subject_id"], row["n_valid"], row["predicted_boolean_probability"]) == (1, 6, 0.5)

    two = FrameOracle([sample((1, 1.0, "A")), sample((1, 2.0, "A"))])
    assert probabilities(score(encoded, two)) == {1: 1.0}


def test_donor_events_at_the_recipients_death_are_kept():
    """The splice is cut at the recipient's death, but an event at the very time of death is observed.

    Sample 0 dies on day 3; sample 1 holds ``A`` on days 3 and 5. As sample 0's stand-in, the day-3 ``A`` is
    kept (ACES reads events at the death timestamp) and the day-5 one is cut; sample 1 takes sample 0's
    events, which hold no ``A``.
    """
    model = ModelSpec(Path("model"), {"vocabulary": ["A"], "terminal_codes": ["MEDS_DEATH"]})
    oracle = FrameOracle([sample((1, 3.0, "MEDS_DEATH")), sample((1, 3.0, "A"), (1, 5.0, "A"))])
    options = EncodeOptions(marginal_draws=1)
    anytime = encode(label_task(PlainPredicateConfig("OOV_CODE")), model, options)
    assert probabilities(score(anytime, oracle)) == {1: 0.5}

    after_day_4 = TaskExtractorConfig(
        predicates={
            "trigger_event": PlainPredicateConfig("TRIGGER"),
            "label": PlainPredicateConfig("OOV_CODE"),
        },
        trigger=EventConfig("trigger_event"),
        windows={
            "input": WindowConfig("trigger", "start + 1h", True, True, index_timestamp="end"),
            "gap": WindowConfig("input.end", "start + 4d", False, True),
            "target": WindowConfig("gap.end", "start + 26d", False, True, label="label"),
        },
    )
    assert probabilities(score(encode(after_day_4, model, options), oracle)) == {1: 0.0}


def test_one_out_of_vocabulary_code_under_different_value_constraints_is_two_processes():
    """``LAB > 5`` and ``LAB < 3`` are different events of one code: two independent processes, not one.

    The label is a high ``LAB`` in a window that must hold no low ``LAB``. On a real record a ``LAB`` of 10
    makes the row positive. Every stand-in code is ``A``; samples 0 and 1 of the row hold an ``A`` and sample
    2 holds none. With three covering samples, the two marginals of a replicate take its two other samples, so
    a replicate of sample 0 or 1 is valid exactly when the low stand-in comes from sample 2, and then the high
    one holds an ``A``: every valid replicate is positive. Read as one process, the criterion would reject
    exactly the replicates in which the label holds, and every valid replicate would be negative.
    """
    task = TaskExtractorConfig(
        predicates={
            "trigger_event": PlainPredicateConfig("TRIGGER"),
            "high_lab": PlainPredicateConfig("LAB", value_min=5),
            "low_lab": PlainPredicateConfig("LAB", value_max=3),
        },
        trigger=EventConfig("trigger_event"),
        windows={
            "input": WindowConfig("trigger", "start + 1h", True, True, index_timestamp="end"),
            "target": WindowConfig(
                "input.end", "start + 30d", False, True, {"low_lab": "(None, 0)"}, label="high_lab"
            ),
        },
    )
    encoded = encode(task, ModelSpec(Path("model"), {"vocabulary": ["A"]}), EncodeOptions(marginal_draws=2))
    assert [m.name for m in encoded.query.marginals] == ["high_lab", "low_lab"]
    oracle = FrameOracle([sample((1, 2.0, "A")), sample((1, 3.0, "A")), sample((1, 4.0, "B"))])
    row = score(encoded, oracle).row(0, named=True)
    assert (row["n_trajectories"], row["n_valid"], row["predicted_boolean_probability"]) == (6, 2, 1.0)


def test_one_out_of_vocabulary_code_under_one_value_constraint_is_one_process():
    """Two predicates on the same code under the same constraint (as ACES reads it) are the same events.

    ``x`` is ``X > 5`` with the flag unset, ``y`` is ``X > 5`` with the flag ``False``: ACES reads both as
    exclusive. The label is ``x`` in a window up to the first ``y``, so a resolved window holds its bound,
    which is an ``x``: every scored replicate is positive.
    """
    task = TaskExtractorConfig(
        predicates={
            "trigger_event": PlainPredicateConfig("TRIGGER"),
            "x": PlainPredicateConfig("X", value_min=5),
            "y": PlainPredicateConfig("X", value_min=5, value_min_inclusive=False),
        },
        trigger=EventConfig("trigger_event"),
        windows={
            "input": WindowConfig("trigger", "start + 1h", True, True, index_timestamp="end"),
            "target": WindowConfig("input.end", "start -> y", False, True, label="x"),
        },
    )
    encoded = encode(
        task, ModelSpec(Path("model"), {"vocabulary": ["A", "B"]}), EncodeOptions(marginal_draws=8)
    )
    assert [m.name for m in encoded.query.marginals] == ["x"]
    oracle = FrameOracle([sample((1, 2.0, "A")), sample((1, 4.0, "A")), sample((1, 6.0, "A"))])
    row = score(encoded, oracle).row(0, named=True)
    assert row["n_valid"] > 0
    assert row["predicted_boolean_probability"] == 1.0
