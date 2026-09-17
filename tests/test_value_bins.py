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
from aces.config import EventConfig, PlainPredicateConfig, TaskExtractorConfig, WindowConfig

from aces_to_meds_eic_ar import (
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

    ``lab`` is any ``LAB`` and ``low_lab`` a ``LAB`` below 3.
    """
    return TaskExtractorConfig(
        predicates={
            "trigger_event": PlainPredicateConfig("TRIGGER"),
            "lab": PlainPredicateConfig("LAB"),
            "low_lab": PlainPredicateConfig("LAB", value_max=3),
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
