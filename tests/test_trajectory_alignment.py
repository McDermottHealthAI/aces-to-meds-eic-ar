"""Property test: what a *perfect* MEDS-EIC-AR model's samples determine, and under which assumptions.

MEDS-EIC-AR answers a task by sampling futures and labeling each one. A perfect model samples from the true
conditional law of the future record, so a sample is a draw of everything the task could ask about — how
codes depend on each other, when death comes and what precedes it, how often a code recurs — and labeling
it literally is exact *as far as the sample says what happened*. The converter's assumptions are all about
what a sample cannot say (``docs/native_expressibility.md``; ``aces_to_meds_eic_ar.required_assumptions``
names them): the generated span may end before the task resolves (``HORIZON``), a value constraint may fall
inside a value bin (``VALUE_BINS``), and a predicate outside the vocabulary is read as an independent uniform
copy of a vocabulary code's process (``MARGINAL_MIXTURE``).

The world here carries more than the model's output can be: marked point processes with piecewise-constant
rates per code (codes re-occur), coupled by a shared frailty (dependent codes), a valued code whose events
carry a numeric value, out-of-vocabulary codes whose events are those of a uniformly drawn vocabulary code in
an *independent future of the same row* (with its own frailty and its own death), and, in *terminal* worlds,
a ``DEATH`` code whose hazard rises after precursor codes and after which the stream ends. The model's output
is *projected* from those streams as a perfect model would emit them: out-of-vocabulary codes hidden, the
valued code's events as the value-bin code they fall in, the stream cut at the generated span, ending at
death. The truth is the task's literal reading of the full stream.

- the classifier must name the assumptions the task's construction implies;
- **in-vocabulary tasks** (``test_in_vocabulary_*``): every trajectory's validity, determinability, and
  label must match exactly — death, precursors, the three death questions, and aligned value constraints
  included, since the converter and the evaluator see the very same events;
- **out-of-vocabulary predicates** (``test_out_of_vocabulary_*``): the decoded probability must match the
  truth over the world's own streams up to Monte Carlo error, in worlds where the out-of-vocabulary process
  really is an independent uniform copy;
- deterministic counterexamples show each assumption is needed, and that precursors are not one.

Tasks are "the first occurrence of any code in ``S`` falls in the window that starts after a gap (fixed, or
ending at the first occurrence of a code set) and ends either ``d`` later or at the first occurrence of any
code in ``R``", optionally conditioned on surviving the window or dying inside it, with cohort criteria in
the gap and, since this model honors counts, count criteria too.
"""

import os
import tempfile
from dataclasses import dataclass, replace
from datetime import datetime, timedelta
from itertools import pairwise
from pathlib import Path
from typing import Literal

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
from hypothesis import HealthCheck, assume, given, settings
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays

from aces_to_meds_eic_ar import (
    Assumption,
    EncodeOptions,
    ModelSpec,
    decode_bundle,
    encode,
    infer,
    required_assumptions,
)

HOUR_S = 3600.0
DAY_S = 86400.0
T0 = datetime(2020, 1, 1)
TERMINAL = "DEATH"  # the world's terminal code: the stream ends there
VALUED = "HR"  # the world's valued code: its events carry a numeric value, emitted as value-bin codes
VALUE_EDGES = (60.0, 100.0)  # interior bin edges of the valued code's vocabulary
VALUE_RANGE = (20.0, 140.0)  # the valued code's values, uniform
EVENT_HORIZON_DAYS = 180.0  # how far event-bounded windows are given to resolve
N_FILES = 8  # trajectory samples per index row (one parquet each), as a runner writes them
N_PSEUDO_ROWS = int(os.environ.get("MEICAR_TEST_ROWS", 50))  # replicates of each world row as index rows
MAX_EXAMPLES = int(os.environ.get("MEICAR_TEST_EXAMPLES", 25))
MARGINAL_DRAWS = 8
DETERMINISTIC_ROWS = 50  # index rows in the deterministic checks, whatever the scale knobs say

PROPERTY_SETTINGS = settings(
    deadline=None,
    max_examples=MAX_EXAMPLES,
    suppress_health_check=[
        HealthCheck.too_slow,
        HealthCheck.function_scoped_fixture,
        HealthCheck.filter_too_much,
    ],
)

# ---------------------------------------------------------------------------------------------------------
# The task language


DeathConditioning = Literal["survives", "dies"]


@dataclass(frozen=True)
class NativeTask:
    """A first-occurrence task: label set, a gap the label's (and bound's) codes stay out of, a window end.

    Attributes:
        label: The label code set ``S`` (non-empty; may contain the terminal code, or be the valued code).
        gap_hours: The fixed gap after the prediction time (0 for none, or for an event-bounded gap).
        gap_bound: The code set whose first occurrence ends the gap (event-bounded gap); disjoint from the
            target's codes.
        duration_hours: The label window's length (fixed-duration window).
        bound: The code set ``R`` whose next occurrence after the gap ends the label window.
        label_min: For a label that is the valued code alone, the value at or above which its events count.
        death_conditioning: ``"survives"`` conditions on no death through the window's end (so death is
            forbidden in the gap too); ``"dies"`` on surviving the gap and dying inside a fixed-duration
            window. Only for tasks that do not refer to death themselves.

    Examples:
        >>> task = NativeTask(frozenset({"C1"}), gap_hours=24, duration_hours=48)
        >>> task.is_temporal, sorted(task.gap_codes)
        (True, ['C1'])
        >>> valued = NativeTask(frozenset({"HR"}), gap_hours=0, duration_hours=48, label_min=100.0)
        >>> valued.matches_label("HR", 99.0), valued.matches_label("HR", 100.0)
        (False, True)
    """

    label: frozenset[str]
    gap_hours: int
    duration_hours: int | None = None
    bound: frozenset[str] | None = None
    gap_bound: frozenset[str] | None = None
    label_min: float | None = None
    death_conditioning: DeathConditioning | None = None

    def __post_init__(self):
        """Validates the shape."""
        if (self.duration_hours is None) == (self.bound is None):
            raise ValueError("Exactly one of duration_hours or bound must be given.")
        if not self.label:
            raise ValueError("The label code set must be non-empty.")
        if self.gap_bound is not None and (self.gap_hours or self.gap_bound & self.gap_codes):
            raise ValueError("An event-bounded gap has no fixed length and a bound disjoint from the target.")
        if self.label_min is not None and self.label != {VALUED}:
            raise ValueError("A value constraint applies to a label that is the valued code alone.")
        if self.death_conditioning is not None:
            if TERMINAL in self.codes:
                raise ValueError("Conditioning on death is contradictory for a task that refers to death.")
            if self.death_conditioning == "dies" and not self.is_temporal:
                raise ValueError("A death inside an event-bounded window ends the stream before its bound.")

    @property
    def is_temporal(self) -> bool:
        """Whether the label window has a fixed duration."""
        return self.duration_hours is not None

    @property
    def gap_codes(self) -> frozenset[str]:
        """The task's own codes the cohort forbids in the gap."""
        return self.label | (self.bound or frozenset())

    @property
    def gap_forbids(self) -> frozenset[str]:
        """Every code the gap criterion forbids: the task's own, plus death when the task conditions on it."""
        return self.gap_codes | ({TERMINAL} if self.death_conditioning else frozenset())

    @property
    def codes(self) -> frozenset[str]:
        """Every code the task refers to."""
        return self.gap_codes | (self.gap_bound or frozenset())

    @property
    def horizon_days(self) -> float:
        """How much future the task can look at."""
        if self.is_temporal and self.gap_bound is None:
            return (self.gap_hours + self.duration_hours) / 24 + 2.0
        return EVENT_HORIZON_DAYS

    def matches_label(self, code: str, value: float | None) -> bool:
        """Whether an event counts as the label."""
        if code not in self.label:
            return False
        return self.label_min is None or (value is not None and value >= self.label_min)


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

    @property
    def extra_codes(self) -> frozenset[str]:
        """The codes the decoration's criteria add to the task."""
        return frozenset(code for code, _ in self.gap_constraints + self.target_constraints)

    def needed_days(self, task: NativeTask) -> float:
        """How far the rendered configuration's windows reach for a purely temporal task."""
        return (task.gap_hours + task.duration_hours) / 24 + (1.0 if self.trailing_window else 0.0)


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

        A valued label is a value-constrained predicate; conditioning on death adds its criteria:

        >>> valued = NativeTask(frozenset({"HR"}), gap_hours=48, duration_hours=72, label_min=100.0)
        >>> cfg = to_aces(replace(valued, death_conditioning="dies"), PLAIN)
        >>> cfg.predicates["code_HR"].value_min
        100.0
        >>> print_ACES(cfg)
        trigger
        └── (+6:00:00) input.end; **Prediction Time**
            └── (+2 days, 0:00:00) gap_0.end (no code_HR, code_DEATH)
                └── (+3 days, 0:00:00) target.end (at least 1 code_DEATH); **Label: Presence of code_HR**
    """
    predicates: dict[str, PlainPredicateConfig | DerivedPredicateConfig] = {
        "trigger_event": PlainPredicateConfig(deco.trigger_code)
    }
    for code in sorted(task.gap_forbids | deco.extra_codes | (task.gap_bound or frozenset())):
        if code == VALUED and task.label_min is not None:
            # the literal reading counts values at or above the bound: an inclusive ACES bound
            predicates[f"code_{code}"] = PlainPredicateConfig(
                code, value_min=task.label_min, value_min_inclusive=True
            )
        else:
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
        forbid = {f"code_{c}": "(None, 0)" for c in sorted(task.gap_forbids)}
    else:
        forbid = {label_pred: "(None, 0)"}
        if bound_pred:
            forbid[bound_pred] = "(None, 0)"
        if task.death_conditioning:
            forbid[f"code_{TERMINAL}"] = "(None, 0)"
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
    if task.death_conditioning == "survives":
        target_has[f"code_{TERMINAL}"] = "(None, 0)"
    elif task.death_conditioning == "dies":
        target_has[f"code_{TERMINAL}"] = "(1, None)"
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
        if isinstance(p, DerivedPredicateConfig):
            predicates[name] = {"expr": p.expr}
        else:
            predicates[name] = {"code": p.code}
            if p.value_min is not None:
                predicates[name]["value_min"] = p.value_min
            if p.value_max is not None:
                predicates[name]["value_max"] = p.value_max
            for flag in ("value_min_inclusive", "value_max_inclusive"):
                if getattr(p, flag) is not None:
                    predicates[name][flag] = getattr(p, flag)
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


Event = tuple[float, str, float | None]  # (day, code, value)


def cumulative_hazard(rates: np.ndarray, edges: np.ndarray, t: float) -> float:
    """The cumulative hazard at ``t`` (days) of one piecewise-constant rate over ``edges``."""
    lo, hi = edges[:-1], edges[1:]
    return float(rates @ np.clip(np.minimum(t, hi) - lo, 0.0, None))


def time_at_hazard(rates: np.ndarray, edges: np.ndarray, t0: float, target: float) -> float:
    """The time (days) at which a piecewise-constant rate accrues ``target`` hazard from ``t0`` on."""
    base = cumulative_hazard(rates, edges, t0)
    lo, hi = edges[:-1], edges[1:]
    for b in range(rates.size):
        a, z = max(lo[b], t0), hi[b]
        if z <= a or rates[b] <= 0:
            continue
        accrued = cumulative_hazard(rates, edges, a) - base
        if accrued + rates[b] * (z - a) >= target:
            return a + (target - accrued) / rates[b]
    return float("inf")


def value_bin(value: float) -> tuple[str, float]:
    """The value-bin code an event of the valued code is emitted as, and the bin's midpoint value.

    Examples:
        >>> value_bin(75.0), value_bin(30.0)[0], value_bin(130.0)[0]
        (('HR//value_[60.0,100.0)', 80.0), 'HR//value_[-inf,60.0)', 'HR//value_[100.0,inf)')
    """
    edges = [float("-inf"), *VALUE_EDGES, float("inf")]
    for lo, hi in pairwise(edges):
        if lo <= value < hi:
            finite_lo = lo if np.isfinite(lo) else VALUE_RANGE[0]
            finite_hi = hi if np.isfinite(hi) else VALUE_RANGE[1]
            return f"{VALUED}//value_[{lo},{hi})", (finite_lo + finite_hi) / 2
    raise ValueError(value)


VALUE_VOCABULARY = [value_bin(v)[0] for v in (VALUE_RANGE[0], *VALUE_EDGES)]


@dataclass
class World:
    """Per-row event-stream laws over a vocabulary (plus out-of-vocabulary codes), richer than the model.

    Attributes:
        codes: The world's codes; the valued code (whose events carry a value, and which the model emits as
            value-bin codes) is among them, and the terminal code, when present, is last.
        oov: Codes the model cannot emit; each carries the events of a uniformly drawn vocabulary code
            (death included: the decode draws over the whole vocabulary) in an independent future of the
            same row, with its own frailty and its own death (the copy ends where that future ends), unless
            ``oov_copies`` says otherwise.
        rates_per_day: ``(rows, codes, bins)`` piecewise-constant rates; the terminal code's row is death's
            *base* hazard.
        bin_edges_days: ``(bins + 1,)`` edges; the last is infinite.
        frailty: Per row, the variance of the Gamma(mean 1) multiplier every non-terminal code's rate is
            scaled by per trajectory (0 = independent codes).
        death_multipliers: ``(codes,)`` factors on the death hazard from each code's first occurrence on
            (``1`` everywhere is a death blind to the codes; above one makes the code a *precursor*).
        terminal: Whether the last code is terminal: the stream ends at its occurrence.
        oov_copies: Out-of-vocabulary codes that are *not* independent copies: each occurs exactly when the
            named vocabulary code does (the world that breaks the marginal-mixture assumption).
    """

    codes: list[str]
    oov: list[str]
    rates_per_day: np.ndarray
    bin_edges_days: np.ndarray
    frailty: np.ndarray
    death_multipliers: np.ndarray
    terminal: bool
    oov_copies: dict[str, str] | None = None

    def __post_init__(self):
        """Validates the terminal code's placement."""
        if self.terminal != (self.codes[-1] == TERMINAL):
            raise ValueError(f"{TERMINAL!r} must be the last code exactly when the world is terminal.")

    @property
    def n_rows(self) -> int:
        """Index rows."""
        return self.rates_per_day.shape[0]

    @property
    def non_terminal(self) -> list[str]:
        """The codes other than the terminal one."""
        return self.codes[:-1] if self.terminal else self.codes

    @property
    def vocabulary(self) -> list[str]:
        """What the model can emit: the codes, with the valued code as its value bins."""
        return [c for c in self.codes if c != VALUED] + (VALUE_VOCABULARY if VALUED in self.codes else [])

    @property
    def terminals(self) -> list[str]:
        """The terminal codes the model is told about (what a trajectory ends at)."""
        return [TERMINAL] if self.terminal else []

    @property
    def independent_oov(self) -> bool:
        """Whether every out-of-vocabulary code is an independent uniform copy (the mixture assumption)."""
        return not self.oov_copies

    def _future(self, row: int, horizon_days: float, rng: np.random.Generator) -> list[Event]:
        """One future of a row over ``(0, horizon]`` in the vocabulary's codes, ending at its death.

        In a terminal world, death is drawn given the stream's code events (its hazard multiplied from each
        code's first occurrence on) and the stream is cut there, the death event last.
        """
        lo = self.bin_edges_days[:-1]
        hi = np.minimum(self.bin_edges_days[1:], horizon_days)
        theta = self.frailty[row]
        z = rng.gamma(1 / theta, theta) if theta > 1e-3 else 1.0
        events: list[Event] = []
        for code in self.non_terminal:
            rates = self.rates_per_day[row, self.codes.index(code)]
            for b in range(len(lo)):
                if hi[b] <= lo[b]:
                    continue
                k = rng.poisson(z * rates[b] * (hi[b] - lo[b]))
                values = rng.uniform(*VALUE_RANGE, k) if code == VALUED else [None] * k
                events.extend(
                    (float(t), code, v) for t, v in zip(rng.uniform(lo[b], hi[b], k), values, strict=True)
                )
        events.sort(key=lambda e: e[0])
        if self.terminal:
            t_death = self.death_time(row, events, rng)
            if t_death <= horizon_days:
                events = [e for e in events if e[0] < t_death] + [(t_death, TERMINAL, None)]
        return events

    def sample(self, n: int, horizon_days: float, rng: np.random.Generator) -> list[list[Event]]:
        """``n`` streams per row over ``(0, horizon]``: sorted ``(day, code, value)`` lists, ``row * n + i``.

        An out-of-vocabulary code's events are a uniformly drawn vocabulary code's events in an independent
        future of the same row (so they end where that future ends), cut again at this stream's own death; an
        ``oov_copies`` code's events are its source's own events.
        """
        streams: list[list[Event]] = []
        for row in range(self.n_rows):
            for _ in range(n):
                events = self._future(row, horizon_days, rng)
                t_death = next((t for t, c, _ in events if c == TERMINAL), float("inf"))
                extra: list[Event] = []
                for code in self.oov:
                    if code in (self.oov_copies or {}):
                        source = self.oov_copies[code]
                        extra.extend((t, code, None) for t, c, _ in events if c == source)
                        continue
                    drawn = self.codes[int(rng.integers(len(self.codes)))]
                    other = self._future(row, horizon_days, rng)
                    extra.extend((t, code, None) for t, c, _ in other if c == drawn and t < t_death)
                streams.append(sorted([*events, *extra], key=lambda e: e[0]))
        return streams

    def death_time(self, row: int, events: list[Event], rng: np.random.Generator) -> float:
        """A death time (days) whose hazard is the base rate times every occurred code's multiplier."""
        rates, edges = self.rates_per_day[row, -1], self.bin_edges_days
        firsts: dict[str, float] = {}
        for t, c, _ in events:
            if c in self.codes:
                firsts.setdefault(c, t)
        epochs = sorted((t, self.codes.index(c)) for c, t in firsts.items())
        e = rng.exponential()
        accrued, mult, t_prev = 0.0, 1.0, 0.0
        for t_k, code_idx in [*epochs, (float("inf"), None)]:
            segment = cumulative_hazard(rates, edges, t_k) - cumulative_hazard(rates, edges, t_prev)
            if accrued + mult * segment >= e:
                return time_at_hazard(rates, edges, t_prev, (e - accrued) / mult)
            accrued += mult * segment
            t_prev = t_k
            if code_idx is not None:
                mult *= self.death_multipliers[code_idx]
        return float("inf")


@dataclass(frozen=True)
class Verdict:
    """A trajectory's literal reading of the task.

    Attributes:
        determinable: The label window resolves (its gap and its bound occur on the stream).
        valid: Every criterion holds (read regardless of determinability).
        label: The label: positive only when determinable and valid.
    """

    determinable: bool
    valid: bool
    label: bool

    @property
    def scored(self) -> bool:
        """Whether the trajectory counts toward the decoded probability."""
        return self.determinable and self.valid


def literal_verdict(task: NativeTask, deco: Decoration, events: list[Event]) -> Verdict:
    """The task's literal semantics on one stream of ``(day, code, value)`` events after the prediction."""

    def first(codes: frozenset[str], after: float) -> float | None:
        times = [t for t, c, _ in events if c in codes and t > after]
        return min(times) if times else None

    def count(code: str, start: float, end: float) -> int:
        if code == VALUED and task.label_min is not None:
            return sum(1 for t, c, v in events if task.matches_label(c, v) and start < t <= end)
        return sum(1 for t, c, _ in events if c == code and start < t <= end)

    gap_end = task.gap_hours / 24
    if task.gap_bound is not None:
        found = first(task.gap_bound, 0.0)
        if found is None:
            return Verdict(False, False, False)
        gap_end = found
    valid = all(count(c, 0.0, gap_end) == 0 for c in task.gap_forbids)
    if deco.gap_constraints:
        fixed_gap_cut = task.gap_bound is None and deco.gap_cuts
        first_gap_end = min(deco.gap_cuts) / 24 if fixed_gap_cut else gap_end
        valid &= all(count_holds(count(c, 0.0, first_gap_end), b) for c, b in deco.gap_constraints)
    if task.is_temporal:
        end = gap_end + task.duration_hours / 24
    else:
        found = first(task.bound, gap_end)
        if found is None:
            return Verdict(False, valid, False)
        end = found
    valid &= all(count_holds(count(c, gap_end, end), b) for c, b in deco.target_constraints)
    if task.death_conditioning == "survives":
        valid &= count(TERMINAL, gap_end, end) == 0
    elif task.death_conditioning == "dies":
        valid &= count(TERMINAL, gap_end, end) >= 1
    label = any(gap_end < t <= end and task.matches_label(c, v) for t, c, v in events)
    return Verdict(True, valid, valid and label)


def stream_frame(
    streams: list[list[Event]],
    pseudo_ids: list[int],
    prediction_time: datetime,
    hide: frozenset[str],
    generated_horizon_days: float,
) -> pl.DataFrame:
    """The trajectories a perfect model would emit: the projection of the world's streams.

    Out-of-vocabulary codes are hidden, the valued code's events become the value-bin code they fall in (with
    the bin's midpoint as the value), and the stream is cut at the generated span. A sentinel event makes
    every subject appear.
    """
    rows = []
    for pseudo, events in zip(pseudo_ids, streams, strict=True):
        rows.append((pseudo, prediction_time, prediction_time + timedelta(minutes=1), "NOOP", None))
        for t, c, v in events:
            if c in hide or t > generated_horizon_days:
                continue
            code, value = value_bin(v) if c == VALUED else (c, None)
            rows.append((pseudo, prediction_time, prediction_time + timedelta(days=t), code, value))
    return pl.DataFrame(
        {
            "subject_id": [r[0] for r in rows],
            "prediction_time": [r[1] for r in rows],
            "time": [r[2] for r in rows],
            "code": [r[3] for r in rows],
            "numeric_value": [r[4] for r in rows],
        },
        schema_overrides={"subject_id": pl.Int64, "numeric_value": pl.Float64},
    )


# ---------------------------------------------------------------------------------------------------------
# Strategies


@st.composite
def worlds(draw, *, with_oov: bool, terminal: bool | None = None, valued: bool | None = None) -> World:
    """2-4 codes (plus the valued and terminal codes), 1-2 rows, 1-3 bins, and 1 OOV code when requested.

    Rates are log-uniform; every row carries a frailty, and terminal worlds carry precursors.
    """
    n_codes = draw(st.integers(2, 4))
    terminal = draw(st.booleans()) if terminal is None else terminal
    if valued is None:
        # the decode's mixture is uniform over the vocabulary, where the valued code is three bins: keep the
        # mixture worlds to plain codes so the world's uniform draw over codes is the decode's
        valued = not with_oov and draw(st.booleans())
    codes = [f"C{i}" for i in range(n_codes)] + ([VALUED] if valued else [])
    codes += [TERMINAL] if terminal else []
    n_rows = draw(st.integers(1, 2))
    n_bins = draw(st.integers(1, 3))
    inner = draw(st.lists(st.integers(1, 120), min_size=n_bins - 1, max_size=n_bins - 1, unique=True))
    edges = np.array([0.0, *sorted(float(d) for d in inner), np.inf])
    n_non_terminal = n_codes + int(valued)
    log_rates = draw(arrays(np.float64, (n_rows, n_non_terminal, n_bins), elements=st.floats(-2.3, -0.5)))
    rates = 10.0**log_rates
    if terminal:
        log_death = draw(arrays(np.float64, (n_rows, 1, n_bins), elements=st.floats(-3.0, -1.3)))
        rates = np.concatenate([rates, 10.0**log_death], axis=1)
    frailty = draw(arrays(np.float64, (n_rows,), elements=st.floats(0.0, 1.5)))
    multipliers = np.ones(len(codes))
    if terminal:
        multipliers[:n_non_terminal] = 10.0 ** draw(
            arrays(np.float64, (n_non_terminal,), elements=st.floats(-0.5, 0.7))
        )
    return World(codes, ["X0"] if with_oov else [], rates, edges, frailty, multipliers, terminal)


def code_sets(codes: list[str], max_size: int) -> st.SearchStrategy[frozenset[str]]:
    """Non-empty subsets of up to ``max_size`` codes."""
    return st.lists(st.sampled_from(codes), min_size=1, max_size=max_size, unique=True).map(frozenset)


GapKind = Literal["none", "temporal", "event"]


@st.composite
def native_tasks(draw, world: World, *, gap: GapKind, temporal: bool) -> NativeTask:
    """A task over the world's codes; with OOV codes present, it refers to one.

    The valued code appears only as a label on its own, with a value bound on a bin edge (a bound inside a bin
    is a weakening, checked deterministically instead).
    """
    plain = [c for c in [*world.codes, *world.oov] if c != VALUED]
    label_min = None
    if VALUED in world.codes and not world.oov and draw(st.booleans()):
        label, label_min = frozenset({VALUED}), draw(st.sampled_from(VALUE_EDGES))
    else:
        label = draw(code_sets(plain, 2))
    bound = None if temporal else draw(code_sets(plain, 2))
    target_codes = label | (bound or frozenset())
    duration = draw(st.integers(1, 24 * 30)) if temporal else None
    gap_hours, gap_bound = 0, None
    if gap == "temporal":
        gap_hours = draw(st.integers(1, 24 * 20))
    elif gap == "event":
        free = sorted(set(plain) - target_codes - {TERMINAL})
        assume(free)
        gap_bound = draw(code_sets(free, 1))
    conditioning = None
    if world.terminal and temporal and TERMINAL not in target_codes | (gap_bound or frozenset()):
        conditioning = draw(st.sampled_from([None, "survives", "dies"]))
    task = NativeTask(
        label,
        gap_hours,
        duration_hours=duration,
        bound=bound,
        gap_bound=gap_bound,
        label_min=label_min,
        death_conditioning=conditioning,
    )
    assume(not world.oov or task.codes & set(world.oov))
    return task


@st.composite
def decorations(draw, task: NativeTask, world: World) -> Decoration:
    """A random decoration valid for the task."""
    gap_cuts = ()
    if task.gap_hours > 1:
        gap_cuts = tuple(draw(st.lists(st.integers(1, task.gap_hours - 1), max_size=2, unique=True)))
    candidates = sorted(set(world.non_terminal) - task.codes - {VALUED})
    criteria = st.lists(
        st.tuples(st.sampled_from(candidates or ["C0"]), st.sampled_from(COUNT_CRITERIA)),
        max_size=2,
        unique_by=lambda pair: pair[0],
    )
    gap_constraints = tuple(draw(criteria)) if candidates and (task.gap_hours or task.gap_bound) else ()
    target_constraints = tuple(draw(criteria)) if candidates else ()
    triggers = [c for c in world.non_terminal if c != VALUED] + ["ADMISSION"]
    return Decoration(
        trigger_code=draw(st.sampled_from(triggers)),
        input_hours=draw(st.integers(1, 48)),
        gap_cuts=gap_cuts,
        per_code_gap_constraints=draw(st.booleans()),
        sets_as_any=draw(st.booleans()),
        input_constraints=draw(st.booleans()),
        shadow_gap=draw(st.booleans()),
        vacuous_target_constraint=draw(st.booleans()),
        lookback_label=draw(st.booleans()),
        trailing_window=draw(st.booleans()),
        criteria_on_sibling=bool(task.gap_hours or task.gap_bound) and draw(st.booleans()),
        gap_constraints=gap_constraints,
        target_constraints=target_constraints,
        oov=frozenset(world.oov),
    )


@st.composite
def cases(draw, *, with_oov: bool, temporal: bool) -> tuple[World, NativeTask, Decoration]:
    """A world (terminal or not), a task of the requested shape, and a decoration."""
    world = draw(worlds(with_oov=with_oov))
    gap: GapKind = draw(st.sampled_from(["none", "temporal", "event"]))
    task = draw(native_tasks(world, gap=gap, temporal=temporal))
    return world, task, draw(decorations(task, world))


# ---------------------------------------------------------------------------------------------------------
# The property


def expected_assumptions(
    task: NativeTask, deco: Decoration, world: World, generated_horizon_days: float
) -> frozenset[Assumption]:
    """The assumptions a task's construction implies, which :func:`required_assumptions` must recover."""
    out = set()
    if (task.codes | deco.extra_codes) & set(world.oov):
        out.add(Assumption.MARGINAL_MIXTURE)
    if task.label_min is not None and task.label_min not in VALUE_EDGES:
        out.add(Assumption.VALUE_BINS)
    if not task.is_temporal or task.gap_bound is not None or deco.needed_days(task) > generated_horizon_days:
        out.add(Assumption.HORIZON)
    return frozenset(out)


def run_round_trip(
    world: World,
    task: NativeTask,
    deco: Decoration,
    generated_horizon_days: float | None = None,
    n_rows: int = N_PSEUDO_ROWS,
):
    """Samples streams, projects and decodes them through the library, and evaluates them literally.

    Every world row is replicated as ``n_rows`` index rows, each with ``N_FILES`` sampled futures laid out as
    a runner would (one parquet per sample holding every index row), cut at ``generated_horizon_days`` (the
    task's own horizon by default: the record is the generated span). Returns the library's per-index- row
    scores and, aligned with the pseudo-rows, the literal verdicts of each pseudo-row's full streams.
    """
    rng = np.random.default_rng(0)
    generated = task.horizon_days if generated_horizon_days is None else generated_horizon_days
    n_pseudo = world.n_rows * n_rows
    pseudo_ids = list(range(1, n_pseudo + 1))
    # streams[file][pseudo]: file f of pseudo-row p is an independent future of that pseudo-row's world row
    streams = [world.sample(n_rows, task.horizon_days, rng) for _ in range(N_FILES)]
    index = pl.DataFrame({"subject_id": pseudo_ids, "prediction_time": [T0] * n_pseudo})
    cfg = to_aces(task, deco)
    model = ModelSpec(
        Path("model"), metadata={"vocabulary": world.vocabulary, "terminal_codes": world.terminals}
    )
    options = EncodeOptions(n_samples=N_FILES, marginal_draws=MARGINAL_DRAWS)
    with tempfile.TemporaryDirectory() as tmp:
        bundle = infer(encode(cfg, model, options), index).write(Path(tmp) / "bundle")
        (bundle / "trajectories").mkdir()
        for f, file_streams in enumerate(streams):
            stream_frame(file_streams, pseudo_ids, T0, frozenset(world.oov), generated).write_parquet(
                bundle / "trajectories" / f"{f}.parquet"
            )
        scores = decode_bundle(bundle, index).sort("subject_id")
    verdicts = [
        [literal_verdict(task, deco, file_streams[p]) for file_streams in streams] for p in range(n_pseudo)
    ]
    return scores, verdicts


def check_classifier(world: World, task: NativeTask, deco: Decoration, generated: float | None = None):
    """The library's classifier must name the assumptions the construction implies."""
    generated = task.horizon_days if generated is None else generated
    model = ModelSpec(
        Path("model"), metadata={"vocabulary": world.vocabulary, "terminal_codes": world.terminals}
    )
    got = required_assumptions(to_aces(task, deco), model, generated_horizon_days=generated)
    expected = expected_assumptions(task, deco, world, generated)
    assert got == expected, f"classifier says {got}, construction implies {expected}\ntask: {task}\n{deco}"


def check_exact(world: World, task: NativeTask, deco: Decoration, n_rows: int = N_PSEUDO_ROWS) -> None:
    """Per index row, the counts of determinable, scored, and positive trajectories must match exactly.

    The library's ``n_determinable`` counts the trajectories whose label window resolves, ``n_valid`` those
    that are determinable and satisfy every criterion (the scored ones), and ``n_positive`` the scored ones
    labeled positive; the literal reading of the same streams must agree on all three.
    """
    check_classifier(world, task, deco)
    scores, verdicts = run_round_trip(world, task, deco, n_rows=n_rows)
    got = []
    for n, n_det, n_valid, n_pos in scores.select(
        "n_trajectories", "n_determinable", "n_valid", "n_positive"
    ).iter_rows():
        assert n == N_FILES, f"{n} labelings of {N_FILES} trajectories"
        got.append((n_det, n_valid, n_pos))
    expected = [
        (sum(v.determinable for v in vs), sum(v.scored for v in vs), sum(v.label for v in vs))
        for vs in verdicts
    ]
    mismatches = [(i, g, e) for i, (g, e) in enumerate(zip(got, expected, strict=True)) if g != e]
    assert not mismatches, (
        f"{len(mismatches)} of {len(expected)} index rows disagree (determinable, scored, positive); "
        f"first: pseudo-row {mismatches[0][0] + 1} library={mismatches[0][1]} literal={mismatches[0][2]}"
        f"\ntask: {task}\nrendering: {deco}"
    )


def pooled(
    world: World, scores: pl.DataFrame, verdicts: list[list[Verdict]], n: int = N_PSEUDO_ROWS
) -> list[tuple[float, float, float]]:
    """Per world row: the decoded probability, the literal one, and five joint standard errors."""
    out = []
    for row in range(world.n_rows):
        chunk = [v for vs in verdicts[row * n : (row + 1) * n] for v in vs]
        truth_det = sum(v.scored for v in chunk)
        rows = scores.slice(row * n, n)
        lib_det = int(rows["n_valid"].sum())
        if truth_det < 50 or lib_det < 50:
            out.append((float("nan"), float("nan"), float("nan")))
            continue
        truth = sum(v.label for v in chunk) / truth_det
        lib = float(rows["n_positive"].sum()) / lib_det
        out.append((lib, truth, 5 * float(np.sqrt(0.25 / truth_det + 0.25 / lib_det))))
    return out


def check_marginal(world: World, task: NativeTask, deco: Decoration, n_rows: int = N_PSEUDO_ROWS) -> None:
    """Per world row, the decoded probability must match the truth over the world's own streams."""
    check_classifier(world, task, deco)
    scores, verdicts = run_round_trip(world, task, deco, n_rows=n_rows)
    for row, (lib, truth, tolerance) in enumerate(pooled(world, scores, verdicts, n_rows)):
        assume(not np.isnan(tolerance))
        assert abs(lib - truth) <= tolerance, (
            f"row {row}: library {lib:.3f} vs truth {truth:.3f} (5 sigma = {tolerance:.3f})"
            f"\ntask: {task}\nrendering: {deco}"
        )


@PROPERTY_SETTINGS
@given(cases(with_oov=False, temporal=True))
def test_in_vocabulary_fixed_duration_target(case):
    """Fixed-duration label windows after no gap, a fixed gap, or an event-bounded gap.

    The three death questions and aligned value labels are among them; the worlds have dependent codes and
    precursors.
    """
    check_exact(*case)


@PROPERTY_SETTINGS
@given(cases(with_oov=False, temporal=False))
def test_in_vocabulary_event_bounded_target(case):
    """Event-bounded label windows (death among the bounds) after no gap, a fixed gap, or an event gap."""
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


# ---------------------------------------------------------------------------------------------------------
# Known tasks: what each assumption buys, and that each is needed


def fixed_world(
    rates_per_day: dict[str, float],
    *,
    oov: list[str] | None = None,
    frailty: float = 0.0,
    multipliers: dict[str, float] | None = None,
    oov_copies: dict[str, str] | None = None,
) -> World:
    """A one-row, constant-rate, terminal world for the deterministic checks."""
    codes = [c for c in rates_per_day if c != TERMINAL] + [TERMINAL]
    rates = np.array([[[rates_per_day[c]] for c in codes]])
    return World(
        codes,
        oov or [],
        rates,
        np.array([0.0, np.inf]),
        np.array([frailty]),
        np.array([(multipliers or {}).get(c, 1.0) for c in codes]),
        terminal=True,
        oov_copies=oov_copies,
    )


Q1 = NativeTask(frozenset({"C0"}), gap_hours=48, duration_hours=24 * 30)
Q2 = NativeTask(frozenset({"C0"}), gap_hours=48, duration_hours=24 * 30, death_conditioning="survives")
Q3 = NativeTask(frozenset({"C0"}), gap_hours=48, duration_hours=24 * 30, death_conditioning="dies")
C0_BEFORE_DEATH = NativeTask(frozenset({"C0"}), gap_hours=0, bound=frozenset({TERMINAL}))


def test_death_precursors_do_not_matter():
    """The precursor world on which MOTOR's output determines none of Q1, Q2, Q3 is exact per trajectory.

    C0 quadruples the death hazard; a sampled future that ends at death is what the task would see on the real
    record, so nothing about death has to be assumed.
    """
    world = fixed_world({"C0": 0.1, "C1": 0.2, TERMINAL: 0.03}, multipliers={"C0": 4.0})
    for task in (Q1, Q2, Q3, C0_BEFORE_DEATH):
        check_exact(world, task, PLAIN, n_rows=DETERMINISTIC_ROWS)


def test_horizon_is_needed():
    """A generated span shorter than the label window counts nothing past it: the label is biased negative."""
    world = fixed_world({"C0": 0.05, "C1": 0.05, TERMINAL: 0.001})
    task = NativeTask(frozenset({"C0"}), gap_hours=0, duration_hours=24 * 30)
    check_classifier(world, task, PLAIN, generated=10.0)
    assert Assumption.HORIZON in expected_assumptions(task, PLAIN, world, 10.0)
    scores, verdicts = run_round_trip(
        world, task, PLAIN, generated_horizon_days=10.0, n_rows=DETERMINISTIC_ROWS
    )
    ((lib, truth, tolerance),) = pooled(world, scores, verdicts, DETERMINISTIC_ROWS)
    assert lib < truth - max(0.1, tolerance), f"short span: decoded {lib:.3f} vs truth {truth:.3f}"


def test_value_bins_need_alignment():
    """A value bound on a bin edge is exact; one inside a bin counts the whole bin: biased above."""
    world = fixed_world({"C0": 0.05, VALUED: 0.1, TERMINAL: 0.001})
    aligned = NativeTask(frozenset({VALUED}), gap_hours=0, duration_hours=24 * 30, label_min=100.0)
    check_exact(world, aligned, PLAIN, n_rows=DETERMINISTIC_ROWS)
    inside = replace(aligned, label_min=120.0)
    check_classifier(world, inside, PLAIN)
    scores, verdicts = run_round_trip(world, inside, PLAIN, n_rows=DETERMINISTIC_ROWS)
    ((lib, truth, tolerance),) = pooled(world, scores, verdicts, DETERMINISTIC_ROWS)
    assert lib > truth + max(0.05, tolerance), f"bound inside a bin: decoded {lib:.3f} vs truth {truth:.3f}"


def test_marginal_mixture_is_needed():
    """An out-of-vocabulary code that copies a vocabulary code's own events is not a uniform mixture."""
    task = NativeTask(frozenset({"X0"}), gap_hours=0, duration_hours=24 * 30)
    copied = fixed_world({"C0": 0.1, "C1": 0.005, TERMINAL: 0.001}, oov=["X0"], oov_copies={"X0": "C0"})
    check_classifier(copied, task, PLAIN)
    scores, verdicts = run_round_trip(copied, task, PLAIN, n_rows=DETERMINISTIC_ROWS)
    ((lib, truth, tolerance),) = pooled(copied, scores, verdicts, DETERMINISTIC_ROWS)
    assert abs(lib - truth) > max(0.1, tolerance), f"a copy of C0: decoded {lib:.3f} vs truth {truth:.3f}"
    independent = fixed_world({"C0": 0.1, "C1": 0.005, TERMINAL: 0.001}, oov=["X0"])
    check_marginal(independent, task, PLAIN, n_rows=DETERMINISTIC_ROWS)


def test_marginal_splice_is_cut_at_death():
    """An out-of-vocabulary bound in a terminal world: the stand-in's events must end with the record.

    The stand-in's events are taken from a donor sample; those past the recipient's death would resolve "C0 or
    death before the first X0" on events the record never shows, so they are cut there.
    """
    world = fixed_world({"C0": 0.01, "C1": 0.01, TERMINAL: 0.01}, oov=["X0"])
    task = NativeTask(frozenset({"C0", TERMINAL}), gap_hours=0, bound=frozenset({"X0"}))
    check_marginal(world, task, PLAIN, n_rows=DETERMINISTIC_ROWS)


@pytest.mark.parametrize(
    ("task", "expected"),
    [
        (Q1, frozenset()),
        (Q2, frozenset()),
        (Q3, frozenset()),
        (C0_BEFORE_DEATH, frozenset({Assumption.HORIZON})),
        (
            NativeTask(frozenset({VALUED}), gap_hours=0, duration_hours=24, label_min=60.0),
            frozenset(),
        ),
        (
            NativeTask(frozenset({VALUED}), gap_hours=0, duration_hours=24, label_min=75.0),
            frozenset({Assumption.VALUE_BINS}),
        ),
        (
            NativeTask(frozenset({"X0"}), gap_hours=0, duration_hours=24),
            frozenset({Assumption.MARGINAL_MIXTURE}),
        ),
    ],
)
def test_required_assumptions_of_known_tasks(task: NativeTask, expected):
    """The classifier names what each canonical task needs."""
    world = fixed_world({"C0": 0.1, "C1": 0.1, VALUED: 0.1, TERMINAL: 0.01}, oov=["X0"])
    model = ModelSpec(
        Path("model"), metadata={"vocabulary": world.vocabulary, "terminal_codes": world.terminals}
    )
    got = required_assumptions(to_aces(task, PLAIN), model, generated_horizon_days=task.horizon_days)
    assert got == expected
