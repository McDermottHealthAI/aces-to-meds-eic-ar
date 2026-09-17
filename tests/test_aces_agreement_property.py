"""Property test: labeling a subject's own future as its one "sample" reproduces what ACES extracts.

A world of independent piecewise-exponential clocks (one per code, recurring as Poisson processes), with or
without a terminal ``MEDS_DEATH`` after which the record ends, is simulated into a MEDS dataset with one or
two prediction times per subject. A random future-only ACES configuration is extracted from it with ACES
itself. The same configuration is encoded for a model whose vocabulary is the world's, the index is every
trigger row with a non-empty true future, and the "sampled trajectories" are each row's own true future (one
sample per row). The decode must then agree with ACES exactly: a row is scored (``n_valid == 1``) exactly when
ACES extracts it, and its probability is that row's ACES label. An example in which ACES extracts no row is
checked like any other: the decode must then score none.

A trajectory frame cannot represent an empty future (a row with no events is absent from the frame, and a row
absent from every sample cannot be decoded), and a real index never holds a row whose record ends before its
prediction time, so the index leaves such rows out. Nothing is added to a future: an extra event would count
toward ``_ANY_EVENT`` criteria and move the end of the record.

Nothing is assumed of the data here (a sample says everything, and the vocabulary is complete); what is tested
is the labeler itself: the normalized form applied through ``extract_at`` to re-keyed replicates, with several
prediction times per subject, on every window shape the configurations draw (temporal, event-bounded, record-
end, look-back, criteria with counts, conjunctions).
"""

import os
import tempfile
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
from aces_relaxations import extract
from hypothesis import HealthCheck, assume, event, given, settings
from hypothesis import strategies as st

from aces_to_meds_eic_ar import ModelSpec, decode_bundle, encode, infer

DAY_S = 86400.0
TERMINAL = "MEDS_DEATH"
CODES = ["A", "B", "C"]
DERIVED = {"A_or_B": "or(A, B)", "A_and_C": "and(A, C)"}
EPOCH = datetime(2020, 1, 1)
SECOND_TRIGGER_DAYS = 10  # some subjects trigger again here: two prediction times, two futures
HORIZON_DAYS = 400  # simulated records run this long past the epoch

N_SUBJECTS = int(os.environ.get("AGREEMENT_TEST_SUBJECTS", "300"))
SETTINGS = settings(
    max_examples=int(os.environ.get("AGREEMENT_TEST_EXAMPLES", "30")),
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow, HealthCheck.filter_too_much],
)


# ---------------------------------------------------------------------------------------------------------
# The world


@st.composite
def worlds(draw: st.DrawFn) -> tuple[list[str], np.ndarray, np.ndarray, bool]:
    """Per-code rates over 1-3 bins, with or without a terminal code."""
    terminal = draw(st.booleans())
    codes = [*CODES, TERMINAL] if terminal else list(CODES)
    n_bins = draw(st.integers(1, 3))
    inner = sorted(draw(st.lists(st.integers(1, 60), min_size=n_bins - 1, max_size=n_bins - 1, unique=True)))
    edges = np.array([0.0, *(d * DAY_S for d in inner), np.inf])
    size = len(codes) * n_bins
    log_rates = draw(st.lists(st.floats(-2.0, -0.3), min_size=size, max_size=size))
    rates = 10.0 ** np.array(log_rates).reshape(len(codes), n_bins) / DAY_S
    return codes, rates, edges, terminal


def sample_poisson_events(rates: np.ndarray, edges: np.ndarray, n: int, rng) -> list[np.ndarray]:
    """Event times (seconds) of ``n`` independent piecewise-constant Poisson processes over the horizon."""
    horizon = HORIZON_DAYS * DAY_S
    out = []
    for _ in range(n):
        times = []
        for b in range(rates.shape[-1]):
            lo, hi = edges[b], min(edges[b + 1], horizon)
            if hi <= lo:
                continue
            times.append(rng.uniform(lo, hi, size=rng.poisson(rates[b] * (hi - lo))))
        out.append(np.sort(np.concatenate(times)) if times else np.array([]))
    return out


def simulate(codes, rates, edges, terminal, rng) -> pl.DataFrame:
    """A MEDS dataset: every subject triggers at the epoch, half of them again ten days later.

    After the epoch each code recurs as a Poisson process; with a terminal code, the record ends at its first
    occurrence (a second trigger after death never happens).
    """
    n_codes = len(codes)
    per_code = [sample_poisson_events(rates[j], edges, N_SUBJECTS, rng) for j in range(n_codes)]
    rows: list[tuple[int, datetime, str]] = []
    for s in range(N_SUBJECTS):
        t_death = np.inf
        if terminal:
            deaths = per_code[n_codes - 1][s]
            t_death = deaths[0] if deaths.size else np.inf
        rows.append((s, EPOCH, "TRIGGER"))
        if s % 2 == 0 and t_death > SECOND_TRIGGER_DAYS * DAY_S:
            rows.append((s, EPOCH + timedelta(days=SECOND_TRIGGER_DAYS), "TRIGGER"))
        for j, code in enumerate(codes):
            times = per_code[j][s]
            times = times[:1] if code == TERMINAL else times[times <= t_death]
            rows.extend((s, EPOCH + timedelta(seconds=float(t)), code) for t in times)
    return (
        pl.DataFrame(
            {"subject_id": [r[0] for r in rows], "time": [r[1] for r in rows], "code": [r[2] for r in rows]},
            schema={"subject_id": pl.Int64, "time": pl.Datetime("us"), "code": pl.String},
        )
        .with_columns(pl.lit(None, dtype=pl.Float64).alias("numeric_value"))
        .sort("subject_id", "time")
    )


# ---------------------------------------------------------------------------------------------------------
# The configurations


PREDICATES = [*CODES, *DERIVED]
CONSTRAINTS = ["(None, 0)", "(1, None)", "(2, None)", "(None, 1)", "(0, None)"]


def predicates(terminal: bool) -> dict:
    """The task's predicates: the codes (death only in a terminal world), the derived ones, the trigger."""
    out = {c: PlainPredicateConfig(c) for c in CODES}
    if terminal:
        out[TERMINAL] = PlainPredicateConfig(TERMINAL)
    out.update({name: DerivedPredicateConfig(expr) for name, expr in DERIVED.items()})
    out["trigger_event"] = PlainPredicateConfig("TRIGGER")
    return out


@st.composite
def task_configs(draw: st.DrawFn, terminal: bool) -> tuple[TaskExtractorConfig, int]:
    """A random future-only task after an input window of a few hours, and that window's length."""
    names = [*PREDICATES, *([TERMINAL] if terminal else [])]
    input_hours = draw(st.integers(1, 12))
    windows: dict[str, WindowConfig] = {
        "input": WindowConfig("trigger", f"start + {input_hours}h", True, True, index_timestamp="end")
    }
    slack: dict[str, int] = {"input.end": 0}
    for i in range(draw(st.integers(1, 4))):
        name = f"w{i}"
        parent = draw(st.sampled_from(sorted(slack)))
        has = {p: draw(st.sampled_from(CONSTRAINTS)) for p in names if draw(st.integers(0, 3)) == 0}
        if slack[parent] > 0 and draw(st.integers(0, 3)) == 0:
            back = draw(st.integers(1, slack[parent]))
            windows[name] = WindowConfig(f"end - {back}d", parent, False, True, has=has)
            slack[f"{name}.start"] = max(slack[parent] - back, 0)
            continue
        if draw(st.booleans()):
            size = draw(st.integers(1, 30))
            end = f"start + {size}d"
            slack[f"{name}.end"] = slack[parent] + size
        elif draw(st.integers(0, 9)) == 0:
            end = None
        else:
            end = f"start -> {draw(st.sampled_from(names))}"
            slack[f"{name}.end"] = 0
        windows[name] = WindowConfig(parent, end, False, True, has=has)
    label_window = draw(st.sampled_from([n for n in windows if n != "input"]))
    windows[label_window].label = draw(st.sampled_from(names))
    try:
        cfg = TaskExtractorConfig(
            predicates=predicates(terminal), trigger=EventConfig("trigger_event"), windows=windows
        )
    except (ValueError, KeyError, TypeError):
        assume(False)
    return cfg, input_hours


@st.composite
def cases(draw: st.DrawFn):
    """A world and a task in it."""
    codes, rates, edges, terminal = draw(worlds())
    cfg, input_hours = draw(task_configs(terminal))
    return codes, rates, edges, terminal, cfg, input_hours


# ---------------------------------------------------------------------------------------------------------
# The property


def own_futures(data: pl.DataFrame, index: pl.DataFrame) -> pl.DataFrame:
    """Each index row's own future as a trajectory frame: the subject's events after the prediction time."""
    return (
        index.join(data, on="subject_id", how="inner")
        .filter(pl.col("time") > pl.col("prediction_time"))
        .select("subject_id", "prediction_time", "time", "code", "numeric_value")
    )


@SETTINGS
@given(cases(), st.integers(0, 2**31 - 1))
def test_own_future_decodes_to_the_aces_label(case, seed):
    """Every trigger row: scored exactly when ACES extracts it, and then labeled as ACES labels it."""
    codes, rates, edges, terminal, cfg, input_hours = case
    model = ModelSpec(Path("model"), metadata={"vocabulary": codes})
    encoded = encode(cfg, model)
    event(f"assumptions: {sorted(map(str, encoded.assumptions)) or 'none'}")

    data = simulate(codes, rates, edges, terminal, np.random.default_rng(seed))
    labels = extract(cfg, data)
    keys = ["subject_id", "prediction_time"]
    triggers = (
        data.filter(pl.col("code") == "TRIGGER")
        .select("subject_id", (pl.col("time") + timedelta(hours=input_hours)).alias("prediction_time"))
        .unique()
        .sort(keys)
    )
    assert labels.join(triggers, on=keys, how="anti").height == 0
    futures = own_futures(data, triggers)
    # a row whose record ends before its prediction time has no future to sample: no real index holds it
    index = triggers.join(futures.select(keys).unique(), on=keys, how="semi").sort(keys)
    assume(index.height > 0)
    labels = labels.join(index, on=keys, how="semi")

    with tempfile.TemporaryDirectory() as tmp:
        out = infer(encoded, index).write(tmp)
        (out / "trajectories").mkdir()
        futures.write_parquet(out / "trajectories" / "0.parquet")
        predictions = decode_bundle(out, index)

    scored = predictions.filter(pl.col("n_valid") > 0).select(
        "subject_id",
        "prediction_time",
        (pl.col("predicted_boolean_probability") > 0.5).alias("boolean_value"),
    )
    labels = labels.select(*keys, pl.col("boolean_value").cast(pl.Boolean))
    # when ACES extracts nothing (criteria no row meets, or no label window resolving), nothing may be scored
    event("ACES extracts no row" if labels.is_empty() else "ACES extracts some rows")
    disagreements = (
        scored.join(labels, on=keys, how="full", coalesce=True)
        .filter(pl.col("boolean_value").ne_missing(pl.col("boolean_value_right")))
        .head(5)
    )
    assert scored.sort(keys).equals(labels.sort(keys)), (
        f"ACES extracts {labels.height} row(s), the decode scores {scored.height}; first disagreements "
        f"(decode vs ACES):\n{disagreements}\ntask:\n{encoded.task_tree}"
    )
    assert predictions.select(keys).equals(index.select(keys))
    assert (predictions["n_trajectories"] == 1).all()
    assert (predictions["n_determinable"] >= predictions["n_valid"]).all()
    assert (predictions["predicted_boolean_probability"].is_not_null() == (predictions["n_valid"] > 0)).all()
    if labels.height:
        event(f"extracted: {'all' if labels.height == index.height else 'some'} rows")
