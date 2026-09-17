"""Property test: a task's reported reach is exactly how far past the prediction time its labels look.

The tasks wait a few days for an event a criterion guarantees, label a fixed-duration window after that, and
look back from the end of one of those windows to a prior event the wait guarantees (``end <- P``, with every
inclusivity), sometimes with a fixed-duration window on from the event found, and with criteria. Every forward
hop is temporal, so the reach (``needed_days``) is the longest path of fixed durations, which the strategy
tracks: it must be reported as such (not as an unbounded event hop), and a runner generating exactly that far
needs no horizon assumption.

And the reach must be sound: labeling random futures cut at the reach gives every replicate the verdict
(determinable, scored, label) the whole future gives it.
"""

import os
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl
from aces.config import (
    DerivedPredicateConfig,
    EventConfig,
    PlainPredicateConfig,
    TaskExtractorConfig,
    WindowConfig,
)
from hypothesis import HealthCheck, assume, event, given, settings
from hypothesis import strategies as st

from aces_to_meds_eic_ar import ModelSpec, analyze, required_assumptions
from aces_to_meds_eic_ar.labeler import label_replicates

CODES = ["A", "B", "C"]
NAMES = [*CODES, "A_or_B"]
# the predicates a guaranteed occurrence of each predicate is an occurrence of
IMPLIED = {"A": ["A", "A_or_B"], "B": ["B", "A_or_B"], "A_or_B": ["A_or_B"]}
CONSTRAINTS = ["(None, 0)", "(1, None)", "(2, None)", "(None, 1)"]
PT = datetime(2020, 1, 1)
DAY_S = 86400.0
N_REPLICATES = 200

SETTINGS = settings(
    max_examples=int(os.environ.get("HORIZON_TEST_EXAMPLES", "40")),
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow, HealthCheck.filter_too_much],
)
MODEL = ModelSpec(Path("model"), {"vocabulary": CODES})


@st.composite
def criteria(draw: st.DrawFn) -> dict[str, str]:
    """At most one count criterion."""
    if draw(st.booleans()):
        return {}
    return {draw(st.sampled_from(NAMES)): draw(st.sampled_from(CONSTRAINTS))}


@st.composite
def look_back_tasks(draw: st.DrawFn) -> tuple[TaskExtractorConfig, float]:
    """A task with look-backs to guaranteed prior events, and its reach in days."""
    wait_days = draw(st.integers(1, 10))
    target_days = draw(st.integers(1, 20))
    guaranteed = draw(st.sampled_from(sorted(IMPLIED)))
    windows = {
        "input": WindowConfig("trigger", "start + 1h", True, True, index_timestamp="end"),
        "wait": WindowConfig("input.end", f"start + {wait_days}d", False, True, {guaranteed: "(1, None)"}),
        "target": WindowConfig(
            "wait.end",
            f"start + {target_days}d",
            False,
            True,
            draw(criteria()),
            label=draw(st.sampled_from(NAMES)),
        ),
    }
    reach = {"wait.end": float(wait_days), "target.end": float(wait_days + target_days)}
    for i in range(draw(st.integers(1, 2))):
        anchor = draw(st.sampled_from(["wait.end", "target.end"]))
        prior = draw(st.sampled_from(IMPLIED[guaranteed]))
        name = f"since{i}"
        windows[name] = WindowConfig(
            f"end <- {prior}", anchor, draw(st.booleans()), draw(st.booleans()), draw(criteria())
        )
        if draw(st.booleans()):
            days = draw(st.integers(1, 10))
            # a criterion on C, which nothing guarantees, so that normalization keeps the window
            has = {"C": draw(st.sampled_from(CONSTRAINTS)), **draw(criteria())}
            windows[f"after{i}"] = WindowConfig(
                f"{name}.start", f"start + {days}d", draw(st.booleans()), True, has
            )
            reach[f"after{i}.end"] = reach[anchor] + days
    predicates = {c: PlainPredicateConfig(c) for c in CODES}
    predicates["A_or_B"] = DerivedPredicateConfig("or(A, B)")
    predicates["trigger_event"] = PlainPredicateConfig("TRIGGER")
    cfg = TaskExtractorConfig(predicates=predicates, trigger=EventConfig("trigger_event"), windows=windows)
    return cfg, max(reach.values())


def futures(rng: np.random.Generator, days: float) -> pl.DataFrame:
    """``N_REPLICATES`` futures of independent Poisson processes, one per code, over ``days``."""
    rows: list[tuple[int, datetime, str]] = []
    for replicate in range(N_REPLICATES):
        for code in CODES:
            rate = rng.uniform(0.05, 0.6)
            times = rng.uniform(0, days, size=rng.poisson(rate * days))
            rows.extend((replicate, PT + timedelta(seconds=float(t * DAY_S)), code) for t in times)
    return pl.DataFrame(
        {"subject_id": [r[0] for r in rows], "time": [r[1] for r in rows], "code": [r[2] for r in rows]},
        schema={"subject_id": pl.Int64, "time": pl.Datetime("us"), "code": pl.String},
    ).with_columns(pl.lit(None, dtype=pl.Float64).alias("numeric_value"))


@SETTINGS
@given(look_back_tasks(), st.integers(0, 2**31 - 1))
def test_the_reach_of_look_backs_to_guaranteed_events_is_their_anchors(task, seed):
    """The reach is the longest fixed-duration path, and cutting futures there changes no verdict."""
    cfg, reach = task
    try:
        analysis = analyze(cfg, MODEL)
    except ValueError as e:  # a look-back normalization cannot guarantee after the prediction time
        assume("not guaranteed" not in str(e))
        raise
    checks = any("bounding_event" in name for name in analysis.normalized.window_nodes)
    event("searches from a found event: some" if checks else "searches from a found event: none")
    assert analysis.needed_days == reach, analysis.task_tree
    assert required_assumptions(cfg, MODEL, generated_horizon_days=reach) == frozenset(), analysis.task_tree

    events = futures(np.random.default_rng(seed), 2 * reach + 10)
    anchors = pl.DataFrame({"subject_id": list(range(N_REPLICATES)), "prediction_time": [PT] * N_REPLICATES})
    whole = label_replicates(analysis.normalized, analysis.label_windows, events, anchors)
    cut = events.filter(pl.col("time") <= PT + timedelta(days=reach))
    at_reach = label_replicates(analysis.normalized, analysis.label_windows, cut, anchors)
    event(f"scored replicates: {'some' if whole['scored'].any() else 'none'}")
    assert at_reach.equals(whole), analysis.task_tree
