"""Trajectory-decode correctness on synthetic worlds with known generative processes.

Trajectories are sampled from homogeneous Poisson processes, so every decoded quantity has an analytic value:
the label probability, the condition-rejection (acceptance) rate, and — thanks to memorylessness — conditional
label probabilities equal unconditional ones, letting rejection be tested without confounding the label
estimate.
"""

from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from aces.config import EventConfig, PlainPredicateConfig, TaskExtractorConfig, WindowConfig

from aces_to_meds_eic_ar.decode import label_trajectory_samples
from aces_to_meds_eic_ar.encode import EncodeOptions, to_model_query
from aces_to_meds_eic_ar.model import ModelSpec

N_ROWS = 30
N_SAMPLES = 400
T0 = datetime(2020, 1, 1)
RATE_A = 0.05  # per day
RATE_B = 0.08


def sample_poisson_trajectories(rng, rate_per_day: dict[str, float], horizon_days: float, n_samples: int):
    """One trajectory parquet-frame per sample: iid Poisson events for each code over the horizon."""
    frames = []
    for _ in range(n_samples):
        rows = []
        for row in range(N_ROWS):
            pt = T0 + timedelta(days=row)  # distinct prediction times per index row
            # a sentinel event guarantees every (row, sample) appears in the frame: a real generator
            # always emits something, and a row absent from a trajectory file counts as rejected
            rows.append((row + 1, pt, pt + timedelta(hours=1), "NOOP"))
            for code, rate in rate_per_day.items():
                n = rng.poisson(rate * horizon_days)
                for t in np.sort(rng.uniform(0, horizon_days, n)):
                    rows.append((row + 1, pt, pt + timedelta(days=float(t)), code))
        frames.append(
            pl.DataFrame(
                {
                    "subject_id": [r[0] for r in rows],
                    "prediction_time": [r[1] for r in rows],
                    "time": [r[2] for r in rows],
                    "code": [r[3] for r in rows],
                    "numeric_value": [None] * len(rows),
                },
                schema_overrides={"numeric_value": pl.Float64},
            )
        )
    return frames


def write_frames(tmp_path: Path, frames) -> list[Path]:
    """Writes each frame as <i>.parquet, returning the paths."""
    fps = []
    for i, f in enumerate(frames):
        fp = tmp_path / f"{i}.parquet"
        f.write_parquet(fp)
        fps.append(fp)
    return fps


def make_cfg(gap_constraint: str | None) -> TaskExtractorConfig:
    """1h input -> 7d gap (optionally constrained) -> 14d label window over A."""
    gap = {"start": "input.end", "end": "start + 7d", "start_inclusive": False, "end_inclusive": True}
    if gap_constraint:
        gap["has"] = {gap_constraint: "(None, 0)"}
    return TaskExtractorConfig(
        predicates={"A": PlainPredicateConfig("A"), "B": PlainPredicateConfig("B")},
        trigger=EventConfig("A"),
        windows={
            "input": WindowConfig("trigger", "start + 1h", True, True, index_timestamp="end"),
            "gap": WindowConfig(**gap),
            "target": WindowConfig("gap.end", "start + 14d", False, True, label="A"),
        },
    )


@pytest.fixture(scope="module")
def trajectories(tmp_path_factory):
    """400 sampled 30-day Poisson trajectories for 30 index rows, written to parquet."""
    rng = np.random.default_rng(3)
    frames = sample_poisson_trajectories(
        rng, {"A": RATE_A, "B": RATE_B}, horizon_days=30.0, n_samples=N_SAMPLES
    )
    return write_frames(tmp_path_factory.mktemp("traj"), frames)


def relaxed(cfg):
    """The relaxed labeler config (no vocabulary restriction needed for the synthetic world)."""
    _, r = to_model_query(cfg, ModelSpec(Path(".")), EncodeOptions())
    return r


def agg(scores: pl.DataFrame) -> dict[str, float]:
    """Pooled counts across rows."""
    return {
        "n": int(scores["n_trajectories"].sum()),
        "valid": int(scores["n_valid"].sum()),
        "det": int(scores["n_determinable"].sum()),
        "pos": int(scores["n_positive"].sum()),
    }


def test_unconditioned_label_probability(trajectories):
    """With no criteria, p estimates P(A in (7, 21]) = 1 - exp(-14 a); everything is accepted."""
    scores = label_trajectory_samples(trajectories, relaxed(make_cfg(None)))
    a = agg(scores)
    assert a["valid"] == a["n"] == N_ROWS * N_SAMPLES
    p = a["pos"] / a["det"]
    expected = 1 - np.exp(-14 * RATE_A)
    sigma = np.sqrt(expected * (1 - expected) / a["det"])
    assert abs(p - expected) < 5 * sigma + 1e-3


def test_condition_rejection_rate_and_conditional_label(trajectories):
    """A no-B gap rejects trajectories at rate 1 - exp(-7 b); memorylessness keeps p unchanged."""
    scores = label_trajectory_samples(trajectories, relaxed(make_cfg("B")))
    a = agg(scores)
    acceptance = a["valid"] / a["n"]
    expected_acc = np.exp(-7 * RATE_B)
    sigma = np.sqrt(expected_acc * (1 - expected_acc) / a["n"])
    assert abs(acceptance - expected_acc) < 5 * sigma + 1e-3

    p = a["pos"] / a["det"]
    expected = 1 - np.exp(-14 * RATE_A)
    sigma = np.sqrt(expected * (1 - expected) / a["det"])
    assert abs(p - expected) < 5 * sigma + 2e-3


def test_label_coupled_condition_is_honored_not_dropped(trajectories):
    """A no-A gap (the constraint shares the label code) must reject A-in-gap trajectories.

    This is exactly the case conditional-independence relaxations get provably wrong; the trajectory
    path handles it natively: acceptance = exp(-7 a) and, by memorylessness, p is still the
    unconditional 1 - exp(-14 a).
    """
    scores = label_trajectory_samples(trajectories, relaxed(make_cfg("A")))
    a = agg(scores)
    acceptance = a["valid"] / a["n"]
    expected_acc = np.exp(-7 * RATE_A)
    sigma = np.sqrt(expected_acc * (1 - expected_acc) / a["n"])
    assert abs(acceptance - expected_acc) < 5 * sigma + 1e-3

    p = a["pos"] / a["det"]
    expected = 1 - np.exp(-14 * RATE_A)
    sigma = np.sqrt(expected * (1 - expected) / a["det"])
    assert abs(p - expected) < 5 * sigma + 2e-3


def test_event_bounded_label_window_abstains_when_bound_missing(tmp_path):
    """An event-bounded label window is undeterminable on trajectories that never realize the bound."""
    cfg = TaskExtractorConfig(
        predicates={"A": PlainPredicateConfig("A"), "STOP": PlainPredicateConfig("STOP")},
        trigger=EventConfig("A"),
        windows={
            "input": WindowConfig("trigger", "start + 1h", True, True, index_timestamp="end"),
            "target": WindowConfig("input.end", "start -> STOP", False, True, label="A"),
        },
    )
    pt = T0
    with_stop = pl.DataFrame(
        {
            "subject_id": [1, 1],
            "prediction_time": [pt, pt],
            "time": [pt + timedelta(days=1), pt + timedelta(days=2)],
            "code": ["A", "STOP"],
            "numeric_value": [None, None],
        },
        schema_overrides={"numeric_value": pl.Float64},
    )
    without_stop = with_stop.head(1)
    fps = write_frames(tmp_path, [with_stop, without_stop])
    scores = label_trajectory_samples(fps, relaxed(cfg))
    row = scores.row(0, named=True)
    assert row["n_trajectories"] == 2
    assert row["n_determinable"] == 1  # the STOP-less trajectory cannot resolve the window
    assert row["n_positive"] == 1  # A occurred before STOP on the resolvable one
    assert row["predicted_boolean_probability"] == 1.0


def test_short_horizon_biases_temporal_labels_not_determinability(trajectories, tmp_path):
    """ACES resolves temporal windows on empty futures, so truncation biases labels toward negative.

    This pins the documented behavior: for TEMPORAL label windows, a trajectory shorter than the
    horizon does NOT abstain — it counts zero occurrences. Generation must cover the advisory
    horizon.
    """
    empty = pl.DataFrame(
        {
            "subject_id": [1],
            "prediction_time": [T0],
            "time": [T0 + timedelta(hours=1)],
            "code": ["IRRELEVANT"],
            "numeric_value": [None],
        },
        schema_overrides={"numeric_value": pl.Float64},
    )
    fps = write_frames(tmp_path, [empty])
    scores = label_trajectory_samples(fps, relaxed(make_cfg(None)))
    row = scores.row(0, named=True)
    assert row["n_determinable"] == 1 and row["n_positive"] == 0


def test_marginal_oov_label_is_uniform_code_mixture(trajectories):
    """An OOV label predicate marginalizes as IID-with-vocabulary: p = mean over codes of P(code in window).

    With vocabulary {A, B}, the marginalized 14d-window probability is
    (1 - exp(-14 a) + 1 - exp(-14 b)) / 2; each trajectory sample is labeled under one fresh draw.
    """
    cfg = TaskExtractorConfig(
        predicates={"A": PlainPredicateConfig("A"), "oov": PlainPredicateConfig("ZZZ_NOT_IN_VOCAB")},
        trigger=EventConfig("A"),
        windows={
            "input": WindowConfig("trigger", "start + 1h", True, True, index_timestamp="end"),
            "target": WindowConfig("input.end", "start + 14d", False, True, label="oov"),
        },
    )
    vocab = ["A", "B"]
    model = ModelSpec(Path("."), metadata={"vocabulary": vocab})
    _, relaxed_cfg = to_model_query(cfg, model, EncodeOptions(unmatched="marginal"))
    from aces_to_meds_eic_ar.decode import label_trajectory_samples, marginal_predicate_names

    assert marginal_predicate_names(relaxed_cfg) == ["oov"]
    scores = label_trajectory_samples(trajectories, relaxed_cfg, vocabulary=vocab, seed=7)
    a = agg(scores)
    p = a["pos"] / a["det"]
    expected = np.mean([1 - np.exp(-14 * RATE_A), 1 - np.exp(-14 * RATE_B)])
    sigma = np.sqrt(expected * (1 - expected) / a["det"])
    assert abs(p - expected) < 5 * sigma + 2e-3

    # without a vocabulary the marginal sentinel must refuse, not silently never-match
    with pytest.raises(ValueError, match="marginal sentinel"):
        label_trajectory_samples(trajectories, relaxed_cfg)
