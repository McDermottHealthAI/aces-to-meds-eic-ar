"""Deterministic checks of how the decode realizes marginal (out-of-vocabulary) predicates on sampled futures.

Each check builds a handful of trajectory samples by hand, so that the value a correct splice gives is known
exactly (a vocabulary of one code makes every stand-in code draw the same).
"""

from datetime import datetime, timedelta
from pathlib import Path

import polars as pl
from aces.config import EventConfig, PlainPredicateConfig, TaskExtractorConfig, WindowConfig

from aces_to_meds_eic_ar import EncodeOptions, FrameOracle, ModelSpec, encode, score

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
