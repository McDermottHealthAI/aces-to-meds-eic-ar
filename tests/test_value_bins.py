"""Deterministic checks of how a value-binned vocabulary resolves the predicates on one code.

A MEDS-EIC-AR tokenizer folds a code's numeric value into the code itself (``LAB//value_[0.0,3.0)``) and need
not keep a bare token for the code at all. A code's bins partition that code's events, so "a ``LAB``" is
exactly "a ``LAB`` in one of ``LAB``'s bins": a predicate with no value constraint resolves onto the bins, and
every predicate on one code stays one process rather than becoming an independent stand-in.

Each check builds the trajectory samples by hand, so the value a correct reading gives is known exactly.
"""

from datetime import datetime, timedelta
from pathlib import Path

import polars as pl
import pytest
from aces.config import (
    DerivedPredicateConfig,
    EventConfig,
    PlainPredicateConfig,
    TaskExtractorConfig,
    WindowConfig,
)

from aces_to_meds_eic_ar import (
    Assumption,
    EncodeOptions,
    FrameOracle,
    ModelSpec,
    encode,
    is_natively_expressible,
    required_assumptions,
    score,
)

PT = datetime(2020, 1, 1)
BIN = "LAB//value_[0.0,3.0)"
# only looks like a value bin: its bounds are not numbers, so it is an ordinary code
LOOKALIKE = "NOTE//value_[low,high)"
MODEL = ModelSpec(Path("model"), {"vocabulary": ["A", BIN]})
NO_LAB = ModelSpec(Path("model"), {"vocabulary": ["A"]})
WITH_LOOKALIKE = ModelSpec(Path("model"), {"vocabulary": ["A", BIN, LOOKALIKE]})


def lab_task(label: str, has: dict[str, str] | None = None) -> TaskExtractorConfig:
    """``label`` within 30 days, with the criteria ``has`` held there.

    ``lab`` is any ``LAB``, ``low_lab`` a ``LAB`` below 3, and ``high_lab`` a ``LAB`` above 5 -- which the
    vocabulary's single bin ``[0.0, 3.0)`` holds no value of.
    """
    return TaskExtractorConfig(
        predicates={
            "trigger_event": PlainPredicateConfig("TRIGGER"),
            "lab": PlainPredicateConfig("LAB"),
            "low_lab": PlainPredicateConfig("LAB", value_max=3),
            "high_lab": PlainPredicateConfig("LAB", value_min=5),
        },
        trigger=EventConfig("trigger_event"),
        windows={
            "input": WindowConfig("trigger", "start + 1h", True, True, index_timestamp="end"),
            "target": WindowConfig("input.end", "start + 30d", False, True, has or {}, label=label),
        },
    )


def one_event_samples() -> FrameOracle:
    """Four samples of one row: a binned ``LAB`` on days 2 and 4, an out-of-window-irrelevant ``A`` else."""
    codes = [BIN, "A", BIN, "A"]
    return FrameOracle(
        [
            pl.DataFrame(
                {
                    "subject_id": [1],
                    "prediction_time": [PT],
                    "time": [PT + timedelta(days=2 + day)],
                    "code": [code],
                    "numeric_value": [None],
                },
                schema_overrides={"subject_id": pl.Int64, "numeric_value": pl.Float64},
            )
            for day, code in enumerate(codes)
        ]
    )


@pytest.mark.parametrize(
    ("label", "criterion", "constraint", "probability"),
    [
        pytest.param("lab", "low_lab", "(1, None)", 1.0, id="a LAB below 3 is a LAB"),
        pytest.param("low_lab", "lab", "(None, 0)", 0.0, id="no LAB is no LAB below 3"),
    ],
)
def test_a_binned_code_is_one_process_whatever_the_value_constraints_on_it(
    label, criterion, constraint, probability
):
    """Both predicates on ``LAB`` resolve onto ``LAB``'s bins, so they read the same events.

    The vocabulary holds ``LAB`` only as the bin ``[0.0, 3.0)``. ``LAB < 3`` resolves onto that bin exactly;
    an unconstrained ``LAB`` resolves onto it too, because the bins partition ``LAB``'s events. A window
    holding at least one ``LAB`` below 3 therefore holds a ``LAB`` (1.0), and a window holding no ``LAB``
    holds no ``LAB`` below 3 (0.0), as on every record. Read as independent processes -- the unconstrained
    predicate as an out-of-vocabulary stand-in -- neither value comes out.

    Two of the row's four samples hold the binned ``LAB``, so exactly two trajectories are scored either way.
    """
    encoded = encode(lab_task(label, {criterion: constraint}), MODEL, EncodeOptions(n_samples=4))
    assert encoded.query.marginals == ()
    assert encoded.assumptions == frozenset()
    codes = encoded.query.config.plain_predicates
    assert (codes["lab"].code, codes["low_lab"].code) == (BIN, BIN)
    row = score(encoded, one_event_samples()).row(0, named=True)
    assert (row["n_trajectories"], row["n_valid"], row["predicted_boolean_probability"]) == (
        4,
        2,
        probability,
    )


def test_a_predicate_on_a_code_held_only_as_bins_is_natively_expressible():
    """A code the vocabulary bins without keeping a bare token for it is in the vocabulary.

    The bins partition the code's events, so the reading is exact: no stand-in process, and no value
    constraint to weaken. Against a vocabulary holding neither the code nor its bins the same predicate is out
    of vocabulary, so it is the bins that make the difference, not the predicate.
    """
    task = lab_task("lab")
    assert required_assumptions(task, MODEL) == frozenset()
    assert is_natively_expressible(task, MODEL)
    assert sorted(map(str, required_assumptions(task, NO_LAB))) == ["marginal_mixture"]


def test_an_any_list_member_held_only_as_bins_is_not_read_as_outside_the_vocabulary():
    """The classifier that decides what is missing from an ``any`` list resolves as the rewriter does."""
    task = lab_task("lab")
    task.predicates["lab"].code = {"any": ["A", "LAB"]}
    encoded = encode(task, MODEL, EncodeOptions(n_samples=4))
    assert encoded.assumptions == frozenset()
    assert encoded.query.marginals == ()
    assert encoded.query.config.plain_predicates["lab"].code == {"any": ["A", BIN]}


@pytest.mark.parametrize(
    "code",
    [
        pytest.param(BIN, id="the token itself"),
        pytest.param({"regex": "^LAB//value_"}, id="a regex matching it"),
        pytest.param({"any": [BIN, "LAB"]}, id="an any list naming it beside its base code"),
    ],
)
def test_a_predicate_naming_a_value_bin_token_resolves_onto_that_token(code):
    """A task written against the tokenizer's own vocabulary names its tokens, and reaches them.

    The predicate's code specification is matched against the whole vocabulary, bin tokens included, so a
    predicate naming ``LAB//value_[0.0,3.0)`` (or matching it with a regex, or listing it beside the base code
    whose bin it is) resolves onto that token rather than onto nothing -- which would make a label raise and a
    criterion silently read a stand-in process.
    """
    task = lab_task("lab")
    task.predicates["lab"].code = code
    encoded = encode(task, MODEL, EncodeOptions(n_samples=4))
    assert encoded.query.config.plain_predicates["lab"].code == BIN
    assert encoded.query.marginals == ()
    assert encoded.assumptions == frozenset()
    row = score(encoded, one_event_samples()).row(0, named=True)
    assert (row["n_trajectories"], row["n_valid"], row["predicted_boolean_probability"]) == (4, 4, 0.5)


def test_a_token_that_only_looks_like_a_value_bin_is_an_ordinary_code():
    """A vocabulary token whose bounds are not numbers is a code, not a malformed bin.

    The bin table is built over the whole vocabulary before any predicate is looked at, so such a token must
    not be parsed: it disturbs no other predicate's resolution (the task here constrains no value at all),
    and a predicate matching it resolves onto it as the code it is.
    """
    encoded = encode(lab_task("lab"), WITH_LOOKALIKE, EncodeOptions(n_samples=4))
    assert encoded.query.config.plain_predicates["lab"].code == BIN
    assert encoded.assumptions == frozenset()

    task = lab_task("lab")
    task.predicates["lab"].code = {"regex": "^NOTE"}
    encoded = encode(task, WITH_LOOKALIKE, EncodeOptions(n_samples=4))
    assert encoded.query.config.plain_predicates["lab"].code == LOOKALIKE
    assert encoded.query.marginals == ()
    assert encoded.assumptions == frozenset()


@pytest.mark.parametrize(
    ("label", "has", "valid", "probability"),
    [
        pytest.param(
            "lab",
            {"low_lab": "(1, None)", "high_lab": "(None, 0)"},
            2,
            1.0,
            id="a LAB below 3, with no LAB above 5, is a LAB",
        ),
        pytest.param(
            "low_lab",
            {"lab": "(None, 0)", "high_lab": "(None, 0)"},
            2,
            0.0,
            id="no LAB is no LAB below 3",
        ),
        pytest.param("high_lab", {"lab": "(None, 0)"}, 2, 0.0, id="no LAB is no LAB above 5"),
        pytest.param("high_lab", {"low_lab": "(None, 0)"}, 2, 0.0, id="disjoint constraints"),
        pytest.param("lab", {"high_lab": "(1, None)"}, 0, None, id="a LAB above 5 is never emitted"),
    ],
)
def test_a_value_constraint_meeting_no_bin_never_occurs(label, has, valid, probability):
    """``LAB > 5`` matches no bin of ``LAB``, so it can never occur -- and is no stand-in process.

    The vocabulary holds ``LAB`` only as the bin ``[0.0, 3.0)``, so no event the model emits carries a
    ``LAB`` value above 5. The predicate's *code* is in the vocabulary, so nothing here is out of vocabulary:
    reading it as an independent stand-in would make two predicates on one binned code two processes, and
    "no LAB is no LAB above 5" would come out positive. It is read as never occurring instead (a
    strengthening of the value constraint, to the empty set, which ``VALUE_BINS`` names), so a criterion
    forbidding it rejects nothing and one requiring it leaves no trajectory scored: the row abstains, which
    is the honest answer when the conditioning event is one the model cannot emit.
    """
    encoded = encode(lab_task(label, has), MODEL, EncodeOptions(n_samples=4))
    assert encoded.query.marginals == ()
    assert encoded.assumptions == {Assumption.VALUE_BINS}
    assert encoded.query.config.plain_predicates["high_lab"].code == "LAB"
    assert encoded.query.config.plain_predicates["high_lab"].value_min == 5
    assert any(
        note.startswith("value constraint of predicate 'high_lab' (value > 5.0) meets none of the value bins")
        and BIN in note
        for note in encoded.notes
    )
    row = score(encoded, one_event_samples()).row(0, named=True)
    assert (row["n_trajectories"], row["n_valid"], row["predicted_boolean_probability"]) == (
        4,
        valid,
        probability,
    )


@pytest.mark.parametrize("policy", ["marginal", "keep", "error"])
def test_a_value_constraint_meeting_no_bin_is_not_an_out_of_vocabulary_predicate(policy):
    """Under every ``unmatched`` policy, a constraint meeting no bin of an in-vocabulary code never occurs."""
    encoded = encode(lab_task("lab", {"high_lab": "(None, 0)"}), MODEL, EncodeOptions(unmatched=policy))
    assert encoded.query.marginals == ()
    assert encoded.assumptions == {Assumption.VALUE_BINS}


@pytest.mark.parametrize("policy", ["marginal", "keep", "error"])
def test_a_code_outside_the_vocabulary_still_follows_the_unmatched_policy(policy):
    """A predicate whose *code* the vocabulary does not hold is out of vocabulary, constraint or not."""
    task = lab_task("lab", {"high_lab": "(None, 0)"})
    task.predicates["high_lab"].code = "XLAB"
    if policy == "error":
        with pytest.raises(ValueError, match="Predicates match no vocabulary code"):
            encode(task, MODEL, EncodeOptions(unmatched=policy))
        return
    encoded = encode(task, MODEL, EncodeOptions(unmatched=policy))
    expected = Assumption.MARGINAL_MIXTURE if policy == "marginal" else Assumption.NEVER_OCCURS
    assert expected in encoded.assumptions
    assert [m.name for m in encoded.query.marginals] == (["high_lab"] if policy == "marginal" else [])


def test_an_any_list_mixing_a_missed_bin_and_a_missing_code_keeps_them_apart():
    """A member the vocabulary bins is no stand-in; one it does not hold is still a marginal of its own."""
    task = lab_task("lab", {"high_lab": "(1, None)"})
    task.predicates["high_lab"].code = {"any": ["LAB", "XLAB"]}
    encoded = encode(task, MODEL, EncodeOptions(n_samples=4))
    assert [m.name for m in encoded.query.marginals] == ["high_lab[XLAB]"]
    assert encoded.query.config.plain_predicates["high_lab"].code == {"any": ["_MARGINAL_high_lab//XLAB"]}
    assert encoded.assumptions == {Assumption.MARGINAL_MIXTURE, Assumption.VALUE_BINS}


def test_a_criterion_requiring_a_never_occurring_predicate_is_reported_as_unsatisfiable():
    """A window that must hold a ``LAB`` above 5 must hold what the model cannot emit: nothing is scored.

    ``LAB > 5`` meets no bin of ``LAB`` the vocabulary holds, so it is read as never occurring -- and a
    criterion requiring at least one of it is met by no count any trajectory can produce. The decoded answer
    (every row abstains, ``n_valid = 0``) is the honest one, but it must be a named consequence of the
    reading rather than a silent null: the encoding's note says so and the query lists the criterion under
    ``unsatisfiable``, as it does for criteria that contradict each other.

    A criterion the count zero meets -- no such ``LAB``, or at most one -- is satisfied by every trajectory,
    and nothing is reported for it.
    """
    encoded = encode(lab_task("lab", {"high_lab": "(1, None)"}), MODEL, EncodeOptions(n_samples=4))
    assert encoded.query.unsatisfiable == ("target_criteria: high_lab (1, None), which never occurs",)
    assert encoded.notes[-1] == (
        "unsatisfiable criteria: target_criteria: high_lab (1, None), which never occurs; no trajectory can "
        "be scored, so every row abstains"
    )
    row = score(encoded, one_event_samples()).row(0, named=True)
    assert (row["n_determinable"], row["n_valid"], row["predicted_boolean_probability"]) == (4, 0, None)

    for satisfiable in ("(None, 0)", "(None, 1)"):
        kept = encode(lab_task("lab", {"high_lab": satisfiable}), MODEL, EncodeOptions(n_samples=4))
        assert kept.query.unsatisfiable == ()
        assert not any(note.startswith("unsatisfiable criteria") for note in kept.notes)


@pytest.mark.parametrize(
    ("expr", "unsatisfiable"),
    [
        pytest.param(
            "and(lab, high_lab)",
            ("target_criteria: derived (1, None), which never occurs",),
            id="a conjunction one part of which never occurs",
        ),
        pytest.param("or(lab, high_lab)", (), id="a disjunction another part of which can occur"),
    ],
)
def test_a_criterion_requiring_a_derived_predicate_that_never_occurs_is_reported(expr, unsatisfiable):
    """A never-occurring predicate carries through a derived one: a conjunction cannot occur without it.

    A disjunction can, as long as one of its parts can: "a ``LAB``, or a ``LAB`` above 5" is a ``LAB``.
    """
    task = TaskExtractorConfig(
        predicates={**lab_task("lab").predicates, "derived": DerivedPredicateConfig(expr)},
        trigger=EventConfig("trigger_event"),
        windows={
            "input": WindowConfig("trigger", "start + 1h", True, True, index_timestamp="end"),
            "target": WindowConfig(
                "input.end", "start + 30d", False, True, {"derived": "(1, None)"}, label="lab"
            ),
        },
    )
    assert encode(task, MODEL).query.unsatisfiable == unsatisfiable
