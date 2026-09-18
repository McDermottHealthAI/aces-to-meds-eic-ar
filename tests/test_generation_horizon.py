"""Property test: a task's reported reach is exactly how far past the prediction time its labels look.

The tasks wait a few days for an event a criterion guarantees, label a fixed-duration window after that, and
look back from the end of one of those windows to a prior event the wait guarantees (``end <- P``, with every
inclusivity), sometimes with a fixed-duration window on from the event found, and with criteria. Every forward
hop is temporal, so the reach (``needed_days``) is the longest path of fixed durations -- over the windows the
*normalized* task keeps: normalization drops a window whose criterion another window's criterion implies, and
a window the labeler does not hold cannot make a label look anywhere. The strategy tracks each window's path
and the normalized form says which of them survived, so the expectation is the longest surviving path; it must
be reported as such (not as an unbounded event hop), and a runner generating exactly that far needs no horizon
assumption while one generating any less does.

And the reach must be sound: labeling random futures cut at the reach gives every replicate the verdict
(determinable, scored, label) the whole future gives it, while cutting short of it can change one.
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
from hypothesis import HealthCheck, assume, event, example, given, settings
from hypothesis import strategies as st

from aces_to_meds_eic_ar import Analysis, Assumption, ModelSpec, analyze, required_assumptions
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


def predicates() -> dict[str, PlainPredicateConfig | DerivedPredicateConfig]:
    """The tasks' predicates: the three codes, their disjunction, and the trigger."""
    return {
        **{code: PlainPredicateConfig(code) for code in CODES},
        "A_or_B": DerivedPredicateConfig("or(A, B)"),
        "trigger_event": PlainPredicateConfig("TRIGGER"),
    }


@st.composite
def criteria(draw: st.DrawFn) -> dict[str, str]:
    """At most one count criterion."""
    if draw(st.booleans()):
        return {}
    return {draw(st.sampled_from(NAMES)): draw(st.sampled_from(CONSTRAINTS))}


@st.composite
def look_back_tasks(draw: st.DrawFn) -> tuple[TaskExtractorConfig, dict[str, float]]:
    """A task with look-backs to guaranteed prior events, and how far each window reaches, in days."""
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
    reach = {"wait": float(wait_days), "target": float(wait_days + target_days)}
    for i in range(draw(st.integers(1, 2))):
        anchor = draw(st.sampled_from(["wait", "target"]))
        prior = draw(st.sampled_from(IMPLIED[guaranteed]))
        name = f"since{i}"
        windows[name] = WindowConfig(
            f"end <- {prior}", f"{anchor}.end", draw(st.booleans()), draw(st.booleans()), draw(criteria())
        )
        if draw(st.booleans()):
            days = draw(st.integers(1, 10))
            # a criterion on C, which nothing guarantees, so that normalization keeps the window
            has = {"C": draw(st.sampled_from(CONSTRAINTS)), **draw(criteria())}
            windows[f"after{i}"] = WindowConfig(
                f"{name}.start", f"start + {days}d", draw(st.booleans()), True, has
            )
            reach[f"after{i}"] = reach[anchor] + days
    cfg = TaskExtractorConfig(predicates=predicates(), trigger=EventConfig("trigger_event"), windows=windows)
    return cfg, reach


def redundant_look_backs() -> tuple[TaskExtractorConfig, dict[str, float]]:
    """Two identical look-backs, the child of the second made redundant by the child of the first.

    ``after0`` asks for at least one ``C`` within a day of the event the look-back found and ``after1`` for at
    least one within two days of that same event: the first criterion implies the second, so normalization
    drops ``after1`` and nothing reads the third day. The raw window tree spells a three-day reach where the
    task reaches two -- the shape that flaked this property while its expectation came from the raw tree.
    """
    windows = {
        "input": WindowConfig("trigger", "start + 1h", True, True, index_timestamp="end"),
        "wait": WindowConfig("input.end", "start + 1d", False, True, {"A_or_B": "(1, None)"}),
        "target": WindowConfig("wait.end", "start + 1d", False, True, label="A"),
        "since0": WindowConfig("end <- A_or_B", "wait.end", True, False),
        "after0": WindowConfig("since0.start", "start + 1d", False, True, {"C": "(1, None)"}),
        "since1": WindowConfig("end <- A_or_B", "wait.end", True, False),
        "after1": WindowConfig("since1.start", "start + 2d", False, True, {"C": "(1, None)"}),
    }
    cfg = TaskExtractorConfig(predicates=predicates(), trigger=EventConfig("trigger_event"), windows=windows)
    return cfg, {"wait": 1.0, "target": 2.0, "after0": 2.0, "after1": 3.0}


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


def verdicts(analysis: Analysis, events: pl.DataFrame, days: float | None = None) -> pl.DataFrame:
    """Each replicate's (determinable, scored, label) from its future, cut at ``days`` when given."""
    if days is not None:
        events = events.filter(pl.col("time") <= PT + timedelta(days=days))
    anchors = pl.DataFrame({"subject_id": list(range(N_REPLICATES)), "prediction_time": [PT] * N_REPLICATES})
    return label_replicates(analysis.normalized, analysis.label_windows, events, anchors)


def kept_windows(analysis: Analysis) -> set[str]:
    """The raw windows the normalized task still holds.

    Every normalized window is named for the raw windows it came from, joined by ``__``: the branch it hangs
    under, and the twins merged into it. A raw window no normalized name mentions was dropped.
    """
    return {part for name in analysis.normalized.windows for part in name.split("__")}


@SETTINGS
@example(task=redundant_look_backs(), seed=0)
@given(look_back_tasks(), st.integers(0, 2**31 - 1))
def test_the_reach_of_look_backs_to_guaranteed_events_is_their_anchors(task, seed):
    """The reach is the longest fixed-duration path normalization keeps, and futures cut there are exact."""
    cfg, reach = task
    try:
        analysis = analyze(cfg, MODEL)
    except ValueError as e:  # a look-back normalization cannot guarantee after the prediction time
        assume("not guaranteed" not in str(e))
        raise
    kept = kept_windows(analysis)
    dropped = sorted(set(reach) - kept)
    needed = max(days for window, days in reach.items() if window in kept)

    look_backs = sorted(name for name in cfg.windows if name.startswith("since"))
    inclusivity = {(cfg.windows[n].start_inclusive, cfg.windows[n].end_inclusive) for n in look_backs}
    event(f"look-backs: {len(look_backs)}")
    event(f"look-back inclusivity (start, end): {sorted(inclusivity)}")
    event(f"windows on from the event found: {sum(n.startswith('after') for n in cfg.windows)}")
    event(f"windows dropped as redundant: {'some' if dropped else 'none'}")
    checks = any("bounding_event" in name for name in analysis.normalized.window_nodes)
    event("searches from a found event: some" if checks else "searches from a found event: none")

    assert analysis.needed_days == needed, analysis.task_tree
    assert required_assumptions(cfg, MODEL, generated_horizon_days=needed) == frozenset(), analysis.task_tree
    short = required_assumptions(cfg, MODEL, generated_horizon_days=needed - 0.5)
    assert short == {Assumption.HORIZON}, analysis.task_tree

    events = futures(np.random.default_rng(seed), 2 * needed + 10)
    whole = verdicts(analysis, events)
    event(f"scored replicates: {'some' if whole['scored'].any() else 'none'}")
    assert verdicts(analysis, events, needed).equals(whole), analysis.task_tree
    agrees = verdicts(analysis, events, needed - 1).equals(whole)
    event(f"a day short of the reach: {'agrees' if agrees else 'changes a verdict'}")


def test_a_window_dropped_as_redundant_does_not_reach():
    """The reach covers the windows the labeler keeps, and stops short of the ones normalization drops.

    ``after1`` asks for what ``after0`` already guarantees, over a longer span, so normalization drops it and
    the labeler never reads the third day: futures cut at the reported two days give exactly the verdicts
    whole futures give, and the third day the raw window tree spells is slack. The two days are not: cutting
    a day short of the reach leaves part of the label window unread, and verdicts change.
    """
    cfg, reach = redundant_look_backs()
    analysis = analyze(cfg, MODEL)
    assert max(reach.values()) == 3.0
    assert "after1" not in kept_windows(analysis)
    assert analysis.needed_days == 2.0, analysis.task_tree
    assert required_assumptions(cfg, MODEL, generated_horizon_days=2.0) == frozenset()
    assert required_assumptions(cfg, MODEL, generated_horizon_days=1.9) == {Assumption.HORIZON}

    events = futures(np.random.default_rng(0), 12.0)
    whole = verdicts(analysis, events)
    assert whole["scored"].any()
    assert verdicts(analysis, events, 2.0).equals(whole)
    assert not verdicts(analysis, events, 1.0).equals(whole)
