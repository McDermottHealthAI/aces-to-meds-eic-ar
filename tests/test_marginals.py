"""Deterministic checks of how the decode realizes marginal (out-of-vocabulary) predicates on sampled futures.

Each check builds a handful of trajectory samples by hand, so that the value a correct splice gives is known
exactly (a vocabulary of one code makes every stand-in code draw the same).
"""

from datetime import datetime, timedelta
from pathlib import Path

import polars as pl
import pytest
from aces.config import EventConfig, PlainPredicateConfig, TaskExtractorConfig, WindowConfig

from aces_to_meds_eic_ar import (
    Assumption,
    DecodeOptions,
    EncodeOptions,
    FrameOracle,
    ModelSpec,
    encode,
    score,
)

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


def lab_task(label: str, has: dict[str, str]) -> TaskExtractorConfig:
    """``label`` within 30 days, with the criteria ``has`` held there; every predicate is ``LAB``.

    ``lab`` is any ``LAB``, ``high_lab`` a ``LAB`` above 5, and ``low_lab`` a ``LAB`` below 3.
    """
    return TaskExtractorConfig(
        predicates={
            "trigger_event": PlainPredicateConfig("TRIGGER"),
            "lab": PlainPredicateConfig("LAB"),
            "high_lab": PlainPredicateConfig("LAB", value_min=5),
            "low_lab": PlainPredicateConfig("LAB", value_max=3),
        },
        trigger=EventConfig("trigger_event"),
        windows={
            "input": WindowConfig("trigger", "start + 1h", True, True, index_timestamp="end"),
            "target": WindowConfig("input.end", "start + 30d", False, True, has, label=label),
        },
    )


@pytest.mark.parametrize(
    ("label", "criterion", "constraint", "valid", "probability"),
    [
        pytest.param("lab", "high_lab", "(1, None)", 4, 1.0, id="a LAB above 5 is a LAB"),
        pytest.param("high_lab", "lab", "(None, 0)", 2, 0.0, id="no LAB is no LAB above 5"),
        pytest.param("high_lab", "low_lab", "(None, 0)", 2, 0.0, id="disjoint constraints, dropped"),
    ],
)
def test_an_out_of_vocabulary_code_is_one_process_whatever_the_value_constraints_on_it(
    label, criterion, constraint, valid, probability
):
    """Every predicate standing for ``LAB`` reads one stand-in process, its value constraint dropped.

    A stand-in's events are those of a drawn vocabulary code, whose values say nothing about ``LAB``'s, so no
    value constraint can be honoured on one: each is dropped (``VALUE_BINS``), and the predicates on ``LAB``
    are the same events. A ``LAB`` above 5 in the window is then a ``LAB`` in it, and a window without a
    ``LAB`` holds no ``LAB`` above 5, as on every record; ``LAB > 5`` without ``LAB < 3`` reads as a ``LAB``
    without a ``LAB``. Independent processes per constraint would give neither.

    Every stand-in code is ``A``; samples 0 and 1 of the row hold an ``A`` and sample 2 holds none. With one
    marginal and two draws, a replicate takes its stand-in from each of the other two samples in turn.
    """
    encoded = encode(
        lab_task(label, {criterion: constraint}),
        ModelSpec(Path("model"), {"vocabulary": ["A"]}),
        EncodeOptions(marginal_draws=2),
    )
    assert [m.name for m in encoded.query.marginals] == ["high_lab"]
    assert encoded.assumptions == {Assumption.MARGINAL_MIXTURE, Assumption.VALUE_BINS}
    assert any(
        note.startswith("value constraint of predicate 'high_lab' (value > 5.0) dropped on its stand-in")
        for note in encoded.notes
    )
    oracle = FrameOracle([sample((1, 2.0, "A")), sample((1, 3.0, "A")), sample((1, 4.0, "B"))])
    row = score(encoded, oracle).row(0, named=True)
    assert (row["n_trajectories"], row["n_valid"], row["predicted_boolean_probability"]) == (
        6,
        valid,
        probability,
    )


def test_under_keep_out_of_vocabulary_predicates_keep_their_value_constraints():
    """Under ``unmatched="keep"`` there is no stand-in: each predicate keeps its code and value constraint."""
    encoded = encode(
        lab_task("high_lab", {"low_lab": "(None, 0)"}),
        ModelSpec(Path("model"), {"vocabulary": ["A"]}),
        EncodeOptions(unmatched="keep"),
    )
    assert encoded.query.marginals == ()
    assert encoded.assumptions == {Assumption.NEVER_OCCURS}
    predicates = encoded.query.config.plain_predicates
    assert (predicates["high_lab"].code, predicates["high_lab"].value_min) == ("LAB", 5)
    assert (predicates["low_lab"].code, predicates["low_lab"].value_max) == ("LAB", 3)
    oracle = FrameOracle([sample((1, 2.0, "A")), sample((1, 3.0, "A"))])
    assert probabilities(score(encoded, oracle)) == {1: 0.0}


def test_criteria_that_contradict_each_other_through_one_stand_in_are_reported():
    """Two criteria on one stand-in process contradict each other, and the encoding says so.

    ``high_lab`` and ``low_lab`` are one process once they stand for ``LAB``, so "at least one" and "none" of
    it in the same window is a contradiction no count satisfies: every row abstains, and that must be a named
    consequence of the reading rather than a silent zero. Normalization merges two criteria on *one*
    predicate, but these are two predicates, so nothing merges them.

    Under ``unmatched="keep"`` the predicates keep their disjoint constraints and count different events, so
    neither merging nor grouping pairs them -- but there each is a predicate no emitted event can match, and
    a criterion requiring one of them is unsatisfiable on its own (see the test below).
    """
    task = lab_task("lab", {"high_lab": "(1, None)", "low_lab": "(None, 0)"})
    model = ModelSpec(Path("model"), {"vocabulary": ["A"]})
    encoded = encode(task, model, EncodeOptions(n_samples=2, marginal_draws=2))
    assert encoded.query.unsatisfiable == ("target_criteria: high_lab, low_lab on _MARGINAL_high_lab (1, 0)",)
    assert encoded.notes[-1].startswith(
        "unsatisfiable criteria: target_criteria: high_lab, low_lab on _MARGINAL_high_lab (1, 0); no "
        "trajectory can be scored"
    )
    oracle = FrameOracle([sample((1, 2.0, "A")), sample((1, 3.0, "A"))])
    scores = score(encoded, oracle)
    assert scores.select("n_valid", "n_positive").row(0) == (0, 0)
    assert probabilities(scores) == {1: None}


def test_a_criterion_requiring_a_predicate_kept_out_of_vocabulary_is_reported():
    """Under ``unmatched="keep"`` an out-of-vocabulary predicate never occurs, so requiring one is hopeless.

    The predicate keeps the code the model cannot emit, so no trajectory holds a ``LAB`` above 5 and the
    criterion "at least one" is met by no count -- the same dead end as a pair of contradictory criteria, and
    reported the same way, instead of every row silently abstaining. Requiring *no* such ``LAB`` is satisfied
    by every trajectory, and under ``unmatched="marginal"`` the predicate reads a stand-in process that can
    occur: neither is reported.
    """
    task = lab_task("lab", {"high_lab": "(1, None)"})
    model = ModelSpec(Path("model"), {"vocabulary": ["A"]})
    kept = encode(task, model, EncodeOptions(unmatched="keep", n_samples=2))
    assert kept.assumptions == {Assumption.NEVER_OCCURS}
    assert kept.query.unsatisfiable == ("target_criteria: high_lab (1, None), which never occurs",)
    assert kept.notes[-1] == (
        "unsatisfiable criteria: target_criteria: high_lab (1, None), which never occurs; no trajectory can "
        "be scored, so every row abstains"
    )
    scores = score(kept, FrameOracle([sample((1, 2.0, "A")), sample((1, 3.0, "A"))]))
    assert scores.select("n_determinable", "n_valid").row(0) == (2, 0)
    assert probabilities(scores) == {1: None}

    forbidden = encode(lab_task("lab", {"high_lab": "(None, 0)"}), model, EncodeOptions(unmatched="keep"))
    assert forbidden.query.unsatisfiable == ()
    assert encode(task, model, EncodeOptions(marginal_draws=2)).query.unsatisfiable == ()


def test_one_out_of_vocabulary_code_under_one_value_constraint_is_one_process():
    """Two predicates on the same code under the same constraint are one process, as on a record.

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
