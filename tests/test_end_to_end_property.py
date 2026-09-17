"""End-to-end property tests: every future-only task runs through the pipeline; every other task is rejected.

For any ACES configuration that is guaranteeably future-only, any synthetic MEDS-EIC-AR model (a random
vocabulary, or none, with or without a terminal code), and any index, ``encode -> infer -> (synthetic
generation) -> decode`` must run and produce exactly one row per index row, in the index's order, with the
trajectory counts and a probability in ``[0, 1]`` (or an abstention when nothing could be scored), without
inventing or dropping rows. The query must survive its ``query.json`` round trip. A configuration built so
that its label reads before the prediction time must be rejected by ``encode`` with a ``ValueError`` (whatever
upstream's own check says), its future-only twin must encode, and no configuration ACES accepts may crash the
encoder with anything else.

The configurations are drawn without regard to what is natively expressible: criteria with counts,
conjunctions, look-backs, record-end windows, out-of-vocabulary and regex predicates, value constraints, and
any-event criteria all appear. So that most examples score rows (and the checks on scored rows bite), a window
carries at most one criterion, half the labels and event bounds are predicates that occur often, and the
synthetic futures are dense and hold co-timed events; ``event`` reports how many examples score a row, see a
positive, or abstain.
"""

import os
import tempfile
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from aces.config import (
    DerivedPredicateConfig,
    EventConfig,
    PlainPredicateConfig,
    TaskExtractorConfig,
    WindowConfig,
)
from aces_relaxations import is_future_only
from aces_relaxations.tree import endpoint_node, prediction_time_node
from hypothesis import HealthCheck, assume, event, given, settings
from hypothesis import strategies as st

from aces_to_meds_eic_ar import (
    COUNT_COLUMNS,
    BundleOracle,
    DecodeOptions,
    EncodeOptions,
    ModelSpec,
    Query,
    decode_bundle,
    encode,
    infer,
    score,
)

CODES = ["A", "B", "C", "D", "MEDS_DEATH"]
VALUE_BINS = ["HR//value_[-inf,60.0)", "HR//value_[60.0,100.0)", "HR//value_[100.0,inf)"]
DERIVED = {"A_or_B": "or(A, B)", "A_and_C": "and(A, C)", "AB_and_C": "and(A_or_B, C)"}
PREDICATES = [*CODES, *DERIVED, "any_ab", "oov", "high_hr"]
CRITERIA_PREDICATES = [*PREDICATES, "_ANY_EVENT"]
FREQUENT = ["A", "B", "A_or_B", "any_ab"]
CONSTRAINTS = ["(None, 0)", "(1, None)", "(2, None)", "(None, 1)", "(1, 2)", "(0, None)"]
EPOCH = datetime(2020, 1, 1)
GENERATED_DAYS = 20.0  # how far the synthetic runner generates
EVENTS_PER_FUTURE = 20  # Poisson mean of a future's events (one more is always there)
CO_TIMED = 0.3  # chance an event comes with a second code at the same time
ROW_DROPOUT = 0.05  # chance a sample holds nothing for a row

SETTINGS = settings(
    max_examples=int(os.environ.get("E2E_TEST_EXAMPLES", "60")),
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow, HealthCheck.filter_too_much],
)


def predicates() -> dict[str, PlainPredicateConfig | DerivedPredicateConfig]:
    """The predicates every configuration uses: codes, a regex, an out-of-vocabulary code, a valued code."""
    out: dict[str, PlainPredicateConfig | DerivedPredicateConfig] = {
        c: PlainPredicateConfig(c) for c in CODES
    }
    out.update({name: DerivedPredicateConfig(expr) for name, expr in DERIVED.items()})
    out["any_ab"] = PlainPredicateConfig({"regex": "^[AB]$"})
    out["oov"] = PlainPredicateConfig("NOT_IN_ANY_VOCABULARY")
    out["high_hr"] = PlainPredicateConfig("HR", value_min=90)
    return out


def config(windows: dict[str, WindowConfig]) -> TaskExtractorConfig:
    """A configuration over the shared predicates, triggered by ``A``; ones ACES rejects are discarded."""
    try:
        return TaskExtractorConfig(predicates=predicates(), trigger=EventConfig("A"), windows=windows)
    except (ValueError, KeyError, TypeError):
        assume(False)


@st.composite
def task_configs(draw: st.DrawFn) -> TaskExtractorConfig:
    """A random future-only task: a temporal input window, then a random tree of future windows.

    Adapted from aces-relaxations' own property-test strategy: forward temporal and event-bounded windows,
    record-end windows, and fixed look-backs kept within the guaranteed elapsed time.
    """
    windows: dict[str, WindowConfig] = {}
    input_has = {}
    if draw(st.booleans()):
        input_has[draw(st.sampled_from(PREDICATES))] = "(None, 0)"
    windows["input"] = WindowConfig(
        "trigger", f"start + {draw(st.integers(1, 3))}d", False, True, index_timestamp="end", has=input_has
    )
    slack: dict[str, int] = {"input.end": 0}
    for i in range(draw(st.integers(1, 4))):
        name = f"w{i}"
        parent = draw(st.sampled_from(sorted(slack)))
        # at most one criterion per window: stacked criteria reject nearly every trajectory
        has = {}
        if draw(st.integers(0, 3)) == 0:
            has[draw(st.sampled_from(CRITERIA_PREDICATES))] = draw(st.sampled_from(CONSTRAINTS))
        start_inclusive, end_inclusive = draw(st.booleans()), draw(st.booleans())
        if slack[parent] > 0 and draw(st.integers(0, 3)) == 0:
            back = draw(st.integers(1, slack[parent]))
            windows[name] = WindowConfig(f"end - {back}d", parent, start_inclusive, end_inclusive, has=has)
            slack[f"{name}.start"] = max(slack[parent] - back, 0)
            continue
        offset = draw(st.integers(1, 2)) if draw(st.integers(0, 4)) == 0 else 0
        start = f"{parent} + {offset}d" if offset else parent
        if draw(st.booleans()):
            size = draw(st.integers(1, 7))
            end = f"start + {size}d"
            slack[f"{name}.end"] = slack[parent] + offset + size
        elif draw(st.integers(0, 9)) == 0:
            end = None
        else:
            # half the bounds are frequent predicates too, so that event-bounded windows resolve often enough
            end = f"start -> {draw(st.sampled_from(FREQUENT if draw(st.booleans()) else PREDICATES))}"
            slack[f"{name}.end"] = 0
        windows[name] = WindowConfig(start, end, start_inclusive, end_inclusive, has=has)
    label_window = draw(st.sampled_from([n for n in windows if n != "input"]))
    # half the labels are frequent predicates, so that labels are positive often enough to matter
    windows[label_window].label = draw(st.sampled_from(FREQUENT if draw(st.booleans()) else PREDICATES))
    return config(windows)


@st.composite
def arbitrary_task_configs(draw: st.DrawFn) -> TaskExtractorConfig:
    """A random ACES configuration with no structural restrictions beyond what ACES itself accepts."""
    refs = ["trigger"]
    windows: dict[str, WindowConfig] = {}
    for i in range(draw(st.integers(1, 5))):
        name = f"w{i}"
        k, p = draw(st.integers(1, 7)), draw(st.sampled_from(PREDICATES))
        ref = draw(st.sampled_from(refs))
        external = draw(
            st.sampled_from([ref, f"{ref} + {k}d", f"{ref} - {k}d", f"{ref} -> {p}", f"{ref} <- {p}"])
        )
        k2, p2 = draw(st.integers(1, 7)), draw(st.sampled_from(PREDICATES))
        if draw(st.booleans()):
            start = external
            end = draw(st.sampled_from([None, f"start + {k2}d", f"start -> {p2}"]))
        else:
            start = draw(st.sampled_from([None, f"end - {k2}d", f"end <- {p2}"]))
            end = external
        has = {
            q: draw(st.sampled_from(CONSTRAINTS)) for q in CRITERIA_PREDICATES if draw(st.integers(0, 4)) == 0
        }
        try:
            windows[name] = WindowConfig(start, end, draw(st.booleans()), draw(st.booleans()), has=has)
        except ValueError:
            assume(False)
        refs.extend([f"{name}.start", f"{name}.end"])
    names = list(windows)
    windows[draw(st.sampled_from(names))].index_timestamp = draw(st.sampled_from(["start", "end"]))
    unlabeled = config(windows)
    pt = prediction_time_node(unlabeled)
    reachable = [n for n in names if pt in endpoint_node(unlabeled, n, "end").node_path[:-1]]
    candidates = reachable if reachable and draw(st.booleans()) else names
    windows[draw(st.sampled_from(candidates))].label = draw(st.sampled_from(PREDICATES))
    return config(windows)


@st.composite
def models(draw: st.DrawFn) -> ModelSpec:
    """A synthetic model: a vocabulary (none, or codes, maybe HR bins, maybe a bare HR) and terminal codes."""
    metadata = {}
    if draw(st.integers(0, 5)):
        vocabulary = draw(st.lists(st.sampled_from(CODES), min_size=1, max_size=len(CODES), unique=True))
        if draw(st.booleans()):
            vocabulary.extend(VALUE_BINS)
        if draw(st.integers(0, 3)) == 0:
            vocabulary.append("HR")  # a valued code without bins reads as its bare code
        metadata["vocabulary"] = sorted(vocabulary)
        terminal = draw(st.sampled_from([None, [], ["MEDS_DEATH"]]))
        if terminal is not None:
            metadata["terminal_codes"] = terminal
    if draw(st.booleans()):
        metadata["inference_command_template"] = "run {model_dir} {bundle_dir}"
    return ModelSpec(Path("model"), metadata=metadata)


@st.composite
def options(draw: st.DrawFn) -> EncodeOptions:
    """Encode options: the out-of-vocabulary policy, value quantization, a few samples and draws."""
    return EncodeOptions(
        n_samples=draw(st.integers(1, 3)),
        marginal_draws=draw(st.integers(1, 2)),
        unmatched=draw(st.sampled_from(["marginal", "keep"])),
        quantized_values=draw(st.booleans()),
        generated_horizon_days=draw(st.sampled_from([None, 5.0, 60.0])),
    )


@st.composite
def indexes(draw: st.DrawFn) -> pl.DataFrame:
    """One to four index rows, optionally labeled, in an arbitrary order; a subject may recur."""
    n = draw(st.integers(1, 4))
    subjects = draw(st.lists(st.integers(1, 3), min_size=n, max_size=n))
    hours = draw(st.lists(st.integers(0, 24 * 365), min_size=n, max_size=n, unique=True))
    frame = pl.DataFrame(
        {"subject_id": subjects, "prediction_time": [EPOCH + timedelta(hours=h) for h in hours]}
    )
    if draw(st.booleans()):
        frame = frame.with_columns(
            pl.Series("boolean_value", draw(st.lists(st.booleans(), min_size=n, max_size=n)))
        )
    return frame


def synthetic_generation(
    bundle_dir: Path, index: pl.DataFrame, model: ModelSpec, n_samples: int, rng
) -> dict[tuple[int, datetime], int]:
    """Plays the runner: writes ``n_samples`` random futures per index row as trajectory parquets.

    Events are Poisson over the model's vocabulary (or every code when it has none), each with a chance of a
    second code at the very same time (so that conjunctions can hold); a row is left out of a sample now and
    then, as a runner that emitted nothing for it would; a death ends the future.

    Returns:
        How many samples hold each index row.
    """
    codes = sorted(model.vocabulary) if model.vocabulary else [*CODES, *VALUE_BINS, "HR"]
    (bundle_dir / "trajectories").mkdir()
    coverage = dict.fromkeys(index.select("subject_id", "prediction_time").iter_rows(), 0)
    for i in range(n_samples):
        rows = []
        for subject, pt in coverage:
            if rng.random() < ROW_DROPOUT:
                continue
            coverage[(subject, pt)] += 1
            times = np.sort(rng.uniform(0, GENERATED_DAYS, size=1 + rng.poisson(EVENTS_PER_FUTURE)))
            death = np.inf
            for t in times:
                if t > death:
                    break
                drawn = [codes[rng.integers(len(codes))]]
                if rng.random() < CO_TIMED:
                    drawn.append(codes[rng.integers(len(codes))])
                for code in drawn:
                    value = float(rng.uniform(40, 140)) if code.startswith("HR") else None
                    rows.append((subject, pt, pt + timedelta(days=float(t)), code, value))
                    if code in model.terminal_codes:
                        death = t
        pl.DataFrame(
            {
                "subject_id": [r[0] for r in rows],
                "prediction_time": [r[1] for r in rows],
                "time": [r[2] for r in rows],
                "code": [r[3] for r in rows],
                "numeric_value": [r[4] for r in rows],
            },
            schema={
                "subject_id": pl.Int64,
                "prediction_time": pl.Datetime("us"),
                "time": pl.Datetime("us"),
                "code": pl.String,
                "numeric_value": pl.Float64,
            },
        ).write_parquet(bundle_dir / "trajectories" / f"{i}.parquet")
    return coverage


@SETTINGS
@given(task_configs(), models(), options(), indexes(), st.integers(0, 2**31 - 1))
def test_future_only_tasks_run_end_to_end(cfg, model, opts, index, seed):
    """Encode, infer, synthetic generation, decode: one row per index row, none dropped or invented.

    The counts must add up (every sample holding a row is one trajectory, times the code draws with a
    marginal), a probability must be the scored trajectories' positive fraction, and the query read back from
    ``query.json`` must decode exactly as the in-memory one.
    """
    assume(is_future_only(cfg))
    encoded = encode(cfg, model, opts)
    event(f"assumptions: {sorted(map(str, encoded.assumptions)) or 'none'}")
    rng = np.random.default_rng(seed)
    options = DecodeOptions(seed=seed)
    with tempfile.TemporaryDirectory() as tmp:
        out = infer(encoded, index).write(tmp)
        assert Query.read(out).query == encoded.query
        coverage = synthetic_generation(out, index, model, opts.n_samples, rng)
        if not all(coverage.values()):
            # a row every sample left out has no trajectories at all: the only rejection
            with pytest.raises(ValueError, match="no trajectories"):
                decode_bundle(out, options=options)
            event("rejected: a row without trajectories")
            return
        predictions = decode_bundle(out, options=options)
        in_memory = score(encoded.query, BundleOracle.of_bundle(out), options)
    keys = ["subject_id", "prediction_time"]
    assert predictions.select(keys).equals(index.select(keys))
    assert {*COUNT_COLUMNS, "predicted_boolean_probability", "predicted_boolean_value"} <= set(
        predictions.columns
    )
    if "boolean_value" in index.columns:
        assert predictions["boolean_value"].to_list() == index["boolean_value"].to_list()

    draws = opts.marginal_draws if encoded.query.marginals else 1
    assert predictions["n_trajectories"].to_list() == [
        coverage[row] * draws for row in index.select(keys).rows()
    ]
    p = predictions["predicted_boolean_probability"]
    n_determinable, n_valid, n_positive = (
        predictions[c] for c in ("n_determinable", "n_valid", "n_positive")
    )
    assert ((n_valid > 0) == p.is_not_null()).all()
    assert (predictions["n_trajectories"] >= n_determinable).all()
    assert (n_determinable >= n_valid).all() and (n_valid >= n_positive).all()
    scored = predictions.filter(pl.col("n_valid") > 0)
    assert (
        scored["predicted_boolean_probability"].to_list()
        == (scored["n_positive"] / scored["n_valid"]).to_list()
    )
    assert (scored["predicted_boolean_value"] == (scored["predicted_boolean_probability"] >= 0.5)).all()
    columns = [*keys, *COUNT_COLUMNS, "predicted_boolean_probability"]
    assert in_memory.select(columns).sort(keys).equals(predictions.select(columns).sort(keys))

    if scored.height:
        event("scored: some row")
    elif n_determinable.sum():
        event("scored: no row (criteria rejected every determinable trajectory)")
    else:
        event("scored: no row (no label window resolved)")
    event("positive: some trajectory" if n_positive.sum() else "positive: none")
    if p.null_count():
        event("abstained: a row with nothing scored")


PAST_READING = ["label on the input window", "fixed look-back", "prior event", "from the trigger"]


@st.composite
def past_reading_task_configs(draw: st.DrawFn) -> tuple[str, TaskExtractorConfig, TaskExtractorConfig]:
    """A task whose label window reaches before the prediction time by construction, and its future twin.

    The prediction time ends an input window of 1-3 days after the trigger. The label window is the input
    window itself; starts a fixed offset before the prediction time that exceeds any forward hop before it;
    starts at the prior occurrence of a predicate before the prediction time; or starts at the trigger. Either
    way it can count events before the prediction time, whatever upstream's check says. Criteria on a future
    window may be added. The twin is the same task with the label window moved to start at the prediction time
    and run forward, which reads only the future.
    """
    kind = draw(st.sampled_from(PAST_READING))
    days = draw(st.integers(1, 3))
    label = draw(st.sampled_from(PREDICATES))
    start_inclusive, end_inclusive = draw(st.booleans()), draw(st.booleans())
    size = draw(st.integers(1, 7))
    windows: dict[str, WindowConfig] = {
        "input": WindowConfig("trigger", f"start + {days}d", False, True, index_timestamp="end")
    }
    if draw(st.booleans()):
        criteria = {
            p: draw(st.sampled_from(CONSTRAINTS))
            for p in draw(st.sets(st.sampled_from(PREDICATES), max_size=2))
        }
        windows["future"] = WindowConfig("input.end", f"start + {size}d", False, True, has=criteria)
    twin = dict(windows)
    twin["target"] = WindowConfig("input.end", f"start + {size}d", False, end_inclusive, label=label)
    match kind:
        case "label on the input window":
            windows["input"] = WindowConfig(
                "trigger", f"start + {days}d", False, True, index_timestamp="end", label=label
            )
        case "fixed look-back":
            forward = draw(st.integers(0, 3))
            anchor = "input.end"
            if forward:
                windows["gap"] = WindowConfig("input.end", f"start + {forward}d", False, True)
                anchor = "gap.end"
            back = forward + draw(st.integers(1, 5))
            windows["target"] = WindowConfig(
                f"end - {back}d", anchor, start_inclusive, end_inclusive, label=label
            )
        case "prior event":
            bound = draw(st.sampled_from(PREDICATES))
            windows["target"] = WindowConfig(
                f"end <- {bound}", "input.end", start_inclusive, end_inclusive, label=label
            )
        case "from the trigger":
            windows["target"] = WindowConfig(
                "trigger", f"start + {size}d", start_inclusive, end_inclusive, label=label
            )
    return kind, config(windows), config(twin)


@SETTINGS
@given(past_reading_task_configs(), models())
def test_tasks_reading_before_the_prediction_time_are_rejected(case, model: ModelSpec):
    """A task whose label window reaches before the prediction time is rejected; its future twin encodes."""
    kind, cfg, twin = case
    event(kind)
    with pytest.raises(ValueError, match="future-only"):
        encode(cfg, model)
    encoded = encode(twin, model)
    assert encoded.query.label_windows


@SETTINGS
@given(arbitrary_task_configs(), models())
def test_arbitrary_tasks_encode_or_raise_value_error(cfg: TaskExtractorConfig, model: ModelSpec):
    """Whatever ACES accepts, the encoder either encodes or rejects with a ValueError, never crashes."""
    try:
        encoded = encode(cfg, model)
    except ValueError:
        event("rejected")
        return
    event("encoded")
    assert encoded.describe()
    assert encoded.report
    assert str(encoded.query)
