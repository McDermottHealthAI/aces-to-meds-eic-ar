"""Property test: labeling sampled trajectories must agree with the task's literal semantics.

MEDS-EIC-AR answers a task by sampling futures and labeling each one, so the converter gives up almost
nothing: conditions are kept, window structure is evaluated literally. The property to check is therefore
plain alignment. A synthetic world generates future event streams per index row — marked point processes
with piecewise-constant rates per code, coupled by a shared frailty so that codes are *dependent* — and the
model's "samples" are exactly those streams. The task is rendered as a deliberately over-complicated but
equivalent ACES configuration, encoded, decoded over the streams, and compared with an independent literal
evaluation of the task on the same streams:

- **In-vocabulary tasks** (``test_in_vocabulary_*``): every trajectory's validity (criteria), determinability
  (the label window resolves), and label must match exactly, since the converter and the evaluator see the
  very same events.
- **Out-of-vocabulary predicates** (``test_out_of_vocabulary_*``): the converter cannot see such events (the
  model never emits them) and reads the predicate as IID with the vocabulary, substituting drawn codes at
  labeling time. The world generates those codes as independent processes distributed as a uniformly drawn
  vocabulary code, so the decoded probability must match the truth over the world's own streams, up to
  Monte Carlo error.

Tasks are "the first occurrence of any code in ``S`` falls in the window that starts after a gap (fixed, or
ending at the first occurrence of a code set) and ends either ``d`` later or at the first occurrence of any
code in ``R``", with cohort criteria in the gap and, since this model honors counts, count criteria too.
"""

import tempfile
from dataclasses import dataclass
from datetime import datetime, timedelta
from itertools import pairwise
from pathlib import Path
from typing import Literal

import numpy as np
import polars as pl
from aces.config import (
    DerivedPredicateConfig,
    EventConfig,
    PlainPredicateConfig,
    TaskExtractorConfig,
    WindowConfig,
)
from hypothesis import HealthCheck, assume, given, settings
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays
from omegaconf import DictConfig, OmegaConf

from aces_to_meds_eic_ar import EncodeOptions, ModelSpec, decode, encode

HOUR_S = 3600.0
DAY_S = 86400.0
T0 = datetime(2020, 1, 1)
EVENT_HORIZON_DAYS = 180.0  # how far event-bounded windows are given to resolve
N_FILES = 8  # trajectory samples per index row (one parquet each), as a runner writes them
N_PSEUDO_ROWS = 50  # replicates of each world row posing as distinct index rows
MARGINAL_DRAWS = 8
# A label window written backward from a later endpoint (``start: end - 1d``) needs the upstream labeler fix
# for end-rooted label windows (mmcdermott/MEDS_trajectory_evaluation#46); this pins the fix branch.
LOOKBACK_LABELS = True

PROPERTY_SETTINGS = settings(
    deadline=None,
    max_examples=25,
    suppress_health_check=[
        HealthCheck.too_slow,
        HealthCheck.function_scoped_fixture,
        HealthCheck.filter_too_much,
    ],
)

# ---------------------------------------------------------------------------------------------------------
# The task language


@dataclass(frozen=True)
class NativeTask:
    """A first-occurrence task: label set, a gap the label's (and bound's) codes stay out of, a window end.

    Attributes:
        label: The label code set ``S`` (non-empty).
        gap_hours: The fixed gap after the prediction time (0 for none, or for an event-bounded gap).
        gap_bound: The code set whose first occurrence ends the gap (event-bounded gap); disjoint from the
            target's codes.
        duration_hours: The label window's length (fixed-duration window).
        bound: The code set ``R`` whose next occurrence after the gap ends the label window.

    Examples:
        >>> task = NativeTask(frozenset({"C1"}), gap_hours=24, duration_hours=48)
        >>> task.is_temporal, sorted(task.gap_codes)
        (True, ['C1'])
    """

    label: frozenset[str]
    gap_hours: int
    duration_hours: int | None = None
    bound: frozenset[str] | None = None
    gap_bound: frozenset[str] | None = None

    def __post_init__(self):
        """Validates the shape."""
        if (self.duration_hours is None) == (self.bound is None):
            raise ValueError("Exactly one of duration_hours or bound must be given.")
        if not self.label:
            raise ValueError("The label code set must be non-empty.")
        if self.gap_bound is not None and (self.gap_hours or self.gap_bound & self.gap_codes):
            raise ValueError("An event-bounded gap has no fixed length and a bound disjoint from the target.")

    @property
    def is_temporal(self) -> bool:
        """Whether the label window has a fixed duration."""
        return self.duration_hours is not None

    @property
    def gap_codes(self) -> frozenset[str]:
        """The codes the cohort forbids in the gap."""
        return self.label | (self.bound or frozenset())

    @property
    def horizon_days(self) -> float:
        """How much future the task can look at."""
        if self.is_temporal and self.gap_bound is None:
            return (self.gap_hours + self.duration_hours) / 24 + 2.0
        return EVENT_HORIZON_DAYS


COUNT_CRITERIA = ("(None, 0)", "(1, None)", "(2, None)", "(None, 1)")


def count_holds(n: int, bounds: str) -> bool:
    """Whether an occurrence count meets an ACES ``(min, max)`` criterion.

    Examples:
        >>> [count_holds(n, "(2, None)") for n in (1, 2, 3)], [count_holds(n, "(None, 1)") for n in (0, 1, 2)]
        ([False, True, True], [True, True, False])
    """
    lo, hi = (None if p.strip() == "None" else int(p) for p in bounds.strip("()").split(","))
    return (lo is None or n >= lo) and (hi is None or n <= hi)


@dataclass(frozen=True)
class Decoration:
    """Choices that complicate the ACES rendering of a task without changing what it asks.

    Attributes:
        trigger_code: The cohort trigger's code.
        input_hours: The input window's length; the prediction time is its end.
        gap_cuts: Interior cut points splitting a fixed gap into sub-windows, each carrying the criterion.
        per_code_gap_constraints: Forbid the gap codes one predicate per code instead of via set predicates.
        sets_as_any: Multi-code sets as ``any`` lists instead of ``or(...)`` derived predicates.
        input_constraints: Cohort criteria on the (pre-prediction-time) input window.
        shadow_gap: A second copy of the gap criterion as its own branch.
        criteria_on_sibling: The gap criterion lives *only* on a sibling branch of the label's path (the gap
            windows on the path carry none), so a converter that keeps only the label's path loses it.
        vacuous_target_constraint: An "at least zero" criterion on the label window.
        lookback_label: A fixed-duration label window after a fixed gap written backward from a span's end.
        trailing_window: An unconstrained window after the label window.
        gap_constraints: ``(code, bounds)`` count criteria on codes outside the task, over the first gap
            sub-window (fixed gap) or the whole event-bounded gap window.
        target_constraints: ``(code, bounds)`` count criteria on codes outside the task, over the label
            window itself.
        oov: The world's out-of-vocabulary codes.
    """

    trigger_code: str
    input_hours: int
    gap_cuts: tuple[int, ...]
    per_code_gap_constraints: bool
    sets_as_any: bool
    input_constraints: bool
    shadow_gap: bool
    vacuous_target_constraint: bool
    lookback_label: bool
    trailing_window: bool
    criteria_on_sibling: bool = False
    gap_constraints: tuple[tuple[str, str], ...] = ()
    target_constraints: tuple[tuple[str, str], ...] = ()
    oov: frozenset[str] = frozenset()

    def gap_split(self, task: NativeTask) -> list[int]:
        """The fixed gap's sub-window lengths in hours."""
        bounds = [0, *sorted(self.gap_cuts), task.gap_hours] if task.gap_hours else []
        return [b - a for a, b in pairwise(bounds)]


PLAIN = Decoration("ADMISSION", 6, (), False, False, False, False, False, False, False)


def to_aces(task: NativeTask, deco: Decoration) -> TaskExtractorConfig:
    """Renders a task as an ACES configuration, decorated per ``deco``.

    Examples:
        >>> from aces_relaxations import print_ACES
        >>> task = NativeTask(frozenset({"C0", "C1"}), gap_hours=48, duration_hours=72)
        >>> print_ACES(to_aces(task, PLAIN))
        trigger
        └── (+6:00:00) input.end; **Prediction Time**
            └── (+2 days, 0:00:00) gap_0.end (no label_set)
                └── (+3 days, 0:00:00) target.end; **Label: Presence of label_set**
    """
    predicates: dict[str, PlainPredicateConfig | DerivedPredicateConfig] = {
        "trigger_event": PlainPredicateConfig(deco.trigger_code)
    }
    extra = {code for code, _ in deco.gap_constraints + deco.target_constraints}
    for code in sorted(task.gap_codes | extra | (task.gap_bound or frozenset())):
        predicates[f"code_{code}"] = PlainPredicateConfig(code)

    def set_predicate(name: str, codes: frozenset[str]) -> str:
        members = sorted(codes)
        if len(members) == 1:
            return f"code_{members[0]}"
        if deco.sets_as_any and not (codes & deco.oov):
            predicates[name] = PlainPredicateConfig({"any": members})
        else:
            predicates[name] = DerivedPredicateConfig(f"or({', '.join(f'code_{c}' for c in members)})")
        return name

    label_pred = set_predicate("label_set", task.label)
    bound_pred = set_predicate("bound_set", task.bound) if task.bound else None
    if deco.per_code_gap_constraints:
        forbid = {f"code_{c}": "(None, 0)" for c in sorted(task.gap_codes)}
    else:
        forbid = {label_pred: "(None, 0)"}
        if bound_pred:
            forbid[bound_pred] = "(None, 0)"
    gap_has = {f"code_{code}": bounds for code, bounds in deco.gap_constraints}

    windows: dict[str, WindowConfig] = {
        "input": WindowConfig(
            "trigger",
            f"start + {deco.input_hours}h",
            True,
            True,
            index_timestamp="end",
            has={label_pred: "(None, 0)"} if deco.input_constraints else {},
        )
    }
    on_path = {} if deco.criteria_on_sibling else forbid
    sibling = deco.shadow_gap or deco.criteria_on_sibling
    previous = "input.end"
    if task.gap_bound is not None:
        gap_end = f"start -> {set_predicate('gap_set', task.gap_bound)}"
        windows["gap_0"] = WindowConfig(previous, gap_end, False, True, has={**on_path, **gap_has})
        previous = "gap_0.end"
        if sibling:
            windows["shadow_gap"] = WindowConfig("input.end", gap_end, False, True, has=dict(forbid))
    for i, hours in enumerate(deco.gap_split(task)):
        has = {**on_path, **(gap_has if i == 0 else {})}
        windows[f"gap_{i}"] = WindowConfig(previous, f"start + {hours}h", False, True, has=has)
        previous = f"gap_{i}.end"
    if sibling and task.gap_hours:
        windows["shadow_gap"] = WindowConfig(
            "input.end", f"start + {task.gap_hours}h", False, True, has=dict(forbid)
        )

    target_has = {label_pred: "(0, None)"} if deco.vacuous_target_constraint else {}
    target_has.update({f"code_{code}": bounds for code, bounds in deco.target_constraints})
    if task.is_temporal and deco.lookback_label and task.gap_bound is None:
        span_hours = task.gap_hours + task.duration_hours
        windows["span"] = WindowConfig("input.end", f"start + {span_hours}h", False, True)
        windows["target"] = WindowConfig(
            f"end - {task.duration_hours}h", "span.end", False, True, label=label_pred, has=target_has
        )
    else:
        end = f"start + {task.duration_hours}h" if task.is_temporal else f"start -> {bound_pred}"
        windows["target"] = WindowConfig(previous, end, False, True, label=label_pred, has=target_has)
    if deco.trailing_window:
        windows["after"] = WindowConfig("target.end", "start + 1d", False, True)
    return TaskExtractorConfig(predicates=predicates, trigger=EventConfig("trigger_event"), windows=windows)


def to_yaml(cfg: TaskExtractorConfig) -> dict:
    """The configuration as the YAML mapping ``TaskExtractorConfig.load`` reads.

    Examples:
        >>> y = to_yaml(to_aces(NativeTask(frozenset({"C0"}), 0, duration_hours=24), PLAIN))
        >>> y["trigger"], y["windows"]["target"]["end"], y["predicates"]["code_C0"]
        ('trigger_event', 'start + 24h', {'code': 'C0'})
    """
    predicates = {}
    for name, p in cfg.predicates.items():
        predicates[name] = {"expr": p.expr} if isinstance(p, DerivedPredicateConfig) else {"code": p.code}
    windows = {}
    for name, w in cfg.windows.items():
        entry = {
            "start": w.start,
            "end": w.end,
            "start_inclusive": w.start_inclusive,
            "end_inclusive": w.end_inclusive,
            "has": {p: f"({lo}, {hi})" for p, (lo, hi) in w.has.items()},
        }
        if w.label:
            entry["label"] = w.label
        if w.index_timestamp:
            entry["index_timestamp"] = w.index_timestamp
        windows[name] = entry
    return {"predicates": predicates, "trigger": cfg.trigger.predicate, "windows": windows}


# ---------------------------------------------------------------------------------------------------------
# The world: dependent marked point processes, and their literal labels


@dataclass
class World:
    """Per-row event-stream laws over a vocabulary (plus out-of-vocabulary codes), and sampled streams.

    Attributes:
        codes: The vocabulary.
        oov: Codes the model cannot emit; each is an independent process distributed as a uniformly drawn
            vocabulary code — an independent future of the same row, so with its own frailty draw.
        rates_per_day: ``(rows, codes, bins)`` piecewise-constant rates.
        bin_edges_days: ``(bins + 1,)`` edges; the last is infinite.
        frailty: Per row, the variance of the Gamma(mean 1) multiplier every code's rate is scaled by per
            trajectory (0 = independent codes).
    """

    codes: list[str]
    oov: list[str]
    rates_per_day: np.ndarray
    bin_edges_days: np.ndarray
    frailty: np.ndarray

    @property
    def n_rows(self) -> int:
        """Index rows."""
        return self.rates_per_day.shape[0]

    def sample(self, n: int, horizon_days: float, rng: np.random.Generator) -> list[list[tuple[float, str]]]:
        """``n`` streams per row over ``(0, horizon]``, as ``(day, code)`` lists indexed ``row * n + i``."""
        streams: list[list[tuple[float, str]]] = []
        lo = self.bin_edges_days[:-1]
        hi = np.minimum(self.bin_edges_days[1:], horizon_days)
        for row in range(self.n_rows):
            theta = self.frailty[row]
            for _ in range(n):
                z = rng.gamma(1 / theta, theta) if theta > 1e-3 else 1.0
                events: list[tuple[float, str]] = []
                drawn = {x: int(rng.integers(len(self.codes))) for x in self.oov}
                for code_idx, code in enumerate([*self.codes, *self.oov]):
                    if (
                        code in self.oov
                    ):  # an independent future of this row: its own frailty, a drawn code's law
                        z_code = rng.gamma(1 / theta, theta) if theta > 1e-3 else 1.0
                        rates = self.rates_per_day[row, drawn[code]]
                    else:
                        z_code, rates = z, self.rates_per_day[row, code_idx]
                    for b in range(len(lo)):
                        if hi[b] <= lo[b]:
                            continue
                        k = rng.poisson(z_code * rates[b] * (hi[b] - lo[b]))
                        events.extend((float(t), code) for t in rng.uniform(lo[b], hi[b], k))
                streams.append(sorted(events))
        return streams


@dataclass(frozen=True)
class Verdict:
    """A trajectory's literal reading of the task."""

    valid: bool
    determinable: bool
    label: bool


def literal_verdict(task: NativeTask, deco: Decoration, events: list[tuple[float, str]]) -> Verdict:
    """The task's literal semantics on one stream of ``(day, code)`` events after the prediction time."""

    def first(codes: frozenset[str], after: float) -> float | None:
        times = [t for t, c in events if c in codes and t > after]
        return min(times) if times else None

    def count(code: str, start: float, end: float) -> int:
        return sum(1 for t, c in events if c == code and start < t <= end)

    gap_end = task.gap_hours / 24
    if task.gap_bound is not None:
        found = first(task.gap_bound, 0.0)
        if found is None:
            return Verdict(False, False, False)
        gap_end = found
    valid = all(count(c, 0.0, gap_end) == 0 for c in task.gap_codes)
    if deco.gap_constraints:
        fixed_gap_cut = task.gap_bound is None and deco.gap_cuts
        first_gap_end = min(deco.gap_cuts) / 24 if fixed_gap_cut else gap_end
        valid &= all(count_holds(count(c, 0.0, first_gap_end), b) for c, b in deco.gap_constraints)
    if task.is_temporal:
        end = gap_end + task.duration_hours / 24
    else:
        found = first(task.bound, gap_end)
        if found is None:
            return Verdict(valid, False, False)
        end = found
    valid &= all(count_holds(count(c, gap_end, end), b) for c, b in deco.target_constraints)
    label = any(gap_end < t <= end and c in task.label for t, c in events)
    return Verdict(valid, valid, valid and label)


def stream_frame(
    streams: list[list[tuple[float, str]]],
    pseudo_ids: list[int],
    prediction_time: datetime,
    hide: frozenset[str],
) -> pl.DataFrame:
    """A trajectory frame over pseudo-subjects, with a sentinel event so every subject appears."""
    rows = []
    for pseudo, events in zip(pseudo_ids, streams, strict=True):
        rows.append((pseudo, prediction_time, prediction_time + timedelta(minutes=1), "NOOP"))
        rows.extend(
            (pseudo, prediction_time, prediction_time + timedelta(days=t), c)
            for t, c in events
            if c not in hide
        )
    return pl.DataFrame(
        {
            "subject_id": [r[0] for r in rows],
            "prediction_time": [r[1] for r in rows],
            "time": [r[2] for r in rows],
            "code": [r[3] for r in rows],
            "numeric_value": [None] * len(rows),
        },
        schema_overrides={"subject_id": pl.Int64, "numeric_value": pl.Float64},
    )


# ---------------------------------------------------------------------------------------------------------
# Strategies


@st.composite
def worlds(draw, *, with_oov: bool) -> World:
    """2-4 codes, 1-2 rows, 1-3 bins, log-uniform rates, per-row frailty; 1 OOV code when requested."""
    n_codes = draw(st.integers(2, 4))
    n_rows = draw(st.integers(1, 2))
    n_bins = draw(st.integers(1, 3))
    inner = draw(st.lists(st.integers(1, 120), min_size=n_bins - 1, max_size=n_bins - 1, unique=True))
    edges = np.array([0.0, *sorted(float(d) for d in inner), np.inf])
    log_rates = draw(arrays(np.float64, (n_rows, n_codes, n_bins), elements=st.floats(-2.3, -0.5)))
    frailty = draw(arrays(np.float64, (n_rows,), elements=st.floats(0.0, 1.5)))
    return World(
        [f"C{i}" for i in range(n_codes)], ["X0"] if with_oov else [], 10.0**log_rates, edges, frailty
    )


def code_sets(codes: list[str], max_size: int) -> st.SearchStrategy[frozenset[str]]:
    """Non-empty subsets of up to ``max_size`` codes."""
    return st.lists(st.sampled_from(codes), min_size=1, max_size=max_size, unique=True).map(frozenset)


GapKind = Literal["none", "temporal", "event"]


@st.composite
def native_tasks(draw, world: World, *, gap: GapKind, temporal: bool) -> NativeTask:
    """A task over the world's codes; with OOV codes present, it refers to one."""
    codes = [*world.codes, *world.oov]
    label = draw(code_sets(codes, 2))
    bound = None if temporal else draw(code_sets(codes, 2))
    target_codes = label | (bound or frozenset())
    duration = draw(st.integers(1, 24 * 30)) if temporal else None
    gap_hours, gap_bound = 0, None
    if gap == "temporal":
        gap_hours = draw(st.integers(1, 24 * 20))
    elif gap == "event":
        free = sorted(set(codes) - target_codes)
        assume(free)
        gap_bound = draw(code_sets(free, 1))
    task = NativeTask(label, gap_hours, duration_hours=duration, bound=bound, gap_bound=gap_bound)
    assume(not world.oov or (task.gap_codes | (gap_bound or frozenset())) & set(world.oov))
    return task


@st.composite
def decorations(draw, task: NativeTask, world: World) -> Decoration:
    """A random decoration valid for the task."""
    gap_cuts = ()
    if task.gap_hours > 1:
        gap_cuts = tuple(draw(st.lists(st.integers(1, task.gap_hours - 1), max_size=2, unique=True)))
    candidates = sorted(set(world.codes) - task.gap_codes - (task.gap_bound or frozenset()))
    criteria = st.lists(
        st.tuples(st.sampled_from(candidates or ["C0"]), st.sampled_from(COUNT_CRITERIA)),
        max_size=2,
        unique_by=lambda pair: pair[0],
    )
    gap_constraints = tuple(draw(criteria)) if candidates and (task.gap_hours or task.gap_bound) else ()
    target_constraints = tuple(draw(criteria)) if candidates else ()
    return Decoration(
        trigger_code=draw(st.sampled_from([*world.codes, "ADMISSION"])),
        input_hours=draw(st.integers(1, 48)),
        gap_cuts=gap_cuts,
        per_code_gap_constraints=draw(st.booleans()),
        sets_as_any=draw(st.booleans()),
        input_constraints=draw(st.booleans()),
        shadow_gap=draw(st.booleans()),
        vacuous_target_constraint=draw(st.booleans()),
        lookback_label=LOOKBACK_LABELS and draw(st.booleans()),
        trailing_window=draw(st.booleans()),
        criteria_on_sibling=bool(task.gap_hours or task.gap_bound) and draw(st.booleans()),
        gap_constraints=gap_constraints,
        target_constraints=target_constraints,
        oov=frozenset(world.oov),
    )


@st.composite
def cases(draw, *, with_oov: bool, temporal: bool) -> tuple[World, NativeTask, Decoration]:
    """A world, a task of the requested shape, and a decoration."""
    world = draw(worlds(with_oov=with_oov))
    gap: GapKind = draw(st.sampled_from(["none", "temporal", "event"]))
    task = draw(native_tasks(world, gap=gap, temporal=temporal))
    return world, task, draw(decorations(task, world))


# ---------------------------------------------------------------------------------------------------------
# The property


def run_round_trip(world: World, task: NativeTask, deco: Decoration):
    """Samples streams, decodes them through the library, and evaluates them literally.

    Every world row is replicated as ``N_PSEUDO_ROWS`` index rows, each with ``N_FILES`` sampled futures laid
    out as a runner would (one parquet per sample holding every index row). Returns the library's per-index-
    row scores and, aligned with the pseudo-rows, the literal verdicts of each pseudo-row's streams.
    """
    rng = np.random.default_rng(0)
    n_pseudo = world.n_rows * N_PSEUDO_ROWS
    pseudo_ids = list(range(1, n_pseudo + 1))
    # streams[file][pseudo]: file f of pseudo-row p is an independent future of that pseudo-row's world row
    streams = [world.sample(N_PSEUDO_ROWS, task.horizon_days, rng) for _ in range(N_FILES)]
    index = pl.DataFrame({"subject_id": pseudo_ids, "prediction_time": [T0] * n_pseudo})
    cfg = to_aces(task, deco)
    model = ModelSpec(Path("model"), metadata={"vocabulary": world.codes})
    options = EncodeOptions(n_samples=N_FILES, marginal_draws=MARGINAL_DRAWS)
    with tempfile.TemporaryDirectory() as tmp:
        criteria_fp = Path(tmp) / "task.yaml"
        OmegaConf.save(DictConfig(to_yaml(cfg)), criteria_fp)
        bundle = Path(tmp) / "bundle"
        encode(cfg, model, index, options=options, criteria_fp=criteria_fp).write(bundle)
        (bundle / "trajectories").mkdir()
        for f, file_streams in enumerate(streams):
            stream_frame(file_streams, pseudo_ids, T0, frozenset(world.oov)).write_parquet(
                bundle / "trajectories" / f"{f}.parquet"
            )
        scores = decode(bundle, index).sort("subject_id")
    verdicts = [
        [literal_verdict(task, deco, file_streams[p]) for file_streams in streams] for p in range(n_pseudo)
    ]
    return scores, verdicts


def check_exact(world: World, task: NativeTask, deco: Decoration) -> None:
    """Per index row, the counts of valid, determinable, and positive trajectories must match exactly.

    An unresolved label window leaves a trajectory out of the decode's denominator either way, so validity is
    only compared among trajectories whose label window resolves (the library reports the others as invalid
    when a later window hangs off the label window, and as undeterminable otherwise).
    """
    scores, verdicts = run_round_trip(world, task, deco)
    got = []
    for n, n_valid, n_det, n_pos in scores.select(
        "n_trajectories", "n_valid", "n_determinable", "n_positive"
    ).iter_rows():
        # the library may label each trajectory several times (replicates); compare per-trajectory fractions
        k = n // N_FILES
        assert n == k * N_FILES, f"{n} labelings of {N_FILES} trajectories"
        got.append((n_valid / k, n_det / k, n_pos / k))
    expected = [
        (
            sum(v.valid and v.determinable for v in vs) + (g[0] - sum(v.determinable for v in vs)),
            sum(v.determinable for v in vs),
            sum(v.label for v in vs),
        )
        for vs, g in zip(verdicts, got, strict=True)
    ]
    mismatches = [(i, g, e) for i, (g, e) in enumerate(zip(got, expected, strict=True)) if g != e]
    assert not mismatches, (
        f"{len(mismatches)} of {len(expected)} index rows disagree (valid, determinable, positive); "
        f"first: pseudo-row {mismatches[0][0] + 1} library={mismatches[0][1]} literal={mismatches[0][2]}"
        f"\ntask: {task}\nrendering: {deco}"
    )


def check_marginal(world: World, task: NativeTask, deco: Decoration) -> None:
    """Per world row, the decoded probability must match the truth over the world's own streams."""
    scores, verdicts = run_round_trip(world, task, deco)
    n = N_PSEUDO_ROWS
    for row in range(world.n_rows):
        chunk = [v for vs in verdicts[row * n : (row + 1) * n] for v in vs]
        truth_det = sum(v.determinable for v in chunk)
        assume(truth_det >= 50)
        truth = sum(v.label for v in chunk) / truth_det
        rows = scores.slice(row * n, n)
        lib_det = int(rows["n_determinable"].sum())
        assume(lib_det >= 50)
        lib = float(rows["n_positive"].sum()) / lib_det
        sigma = np.sqrt(0.25 / truth_det + 0.25 / lib_det)
        assert abs(lib - truth) <= 5 * sigma, (
            f"row {row}: library {lib:.3f} vs truth {truth:.3f} (5 sigma = {5 * sigma:.3f})"
            f"\ntask: {task}\nrendering: {deco}"
        )


@PROPERTY_SETTINGS
@given(cases(with_oov=False, temporal=True))
def test_in_vocabulary_fixed_duration_target(case):
    """Fixed-duration label windows after no gap, a fixed gap, or an event-bounded gap."""
    check_exact(*case)


@PROPERTY_SETTINGS
@given(cases(with_oov=False, temporal=False))
def test_in_vocabulary_event_bounded_target(case):
    """Event-bounded label windows after no gap, a fixed gap, or an event-bounded gap."""
    check_exact(*case)


@PROPERTY_SETTINGS
@given(cases(with_oov=False, temporal=True))
def test_in_vocabulary_tasks_are_labeled_once_per_trajectory(case):
    """Without an out-of-vocabulary predicate in the task, each trajectory is labeled exactly once.

    A predicate that is out of vocabulary but plays no part after the prediction time (the cohort's trigger)
    must not turn on the marginal code draws, which multiply the labeling work and the reported counts.
    """
    world, task, deco = case
    scores, _ = run_round_trip(world, task, deco)
    assert scores["n_trajectories"].to_list() == [N_FILES] * len(scores), (
        f"{scores['n_trajectories'].max()} labelings per index row for {N_FILES} trajectories"
        f"\ntask: {task}\nrendering: {deco}"
    )


@PROPERTY_SETTINGS
@given(cases(with_oov=True, temporal=True))
def test_out_of_vocabulary_fixed_duration_target(case):
    """An out-of-vocabulary predicate somewhere in the task, fixed-duration label window."""
    check_marginal(*case)


@PROPERTY_SETTINGS
@given(cases(with_oov=True, temporal=False))
def test_out_of_vocabulary_event_bounded_target(case):
    """An out-of-vocabulary predicate somewhere in the task, event-bounded label window."""
    check_marginal(*case)
