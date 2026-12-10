"""The labeler: a normalized ACES configuration, its serialized form, and how it reads sampled trajectories.

The label a task assigns to a sampled future is ACES's own reading of the task on that future. The
configuration trajectories are labeled with is the task's *normalized form* (``aces_relaxations.normalize``):
re-rooted at the prediction time, with every window before it discarded (the index already applied that cohort
selection), every criterion on its own branch, and a synthetic ``index_event`` predicate as the trigger.
``aces_relaxations.extract_at`` switches that predicate on at each trajectory's prediction time and runs ACES,
so nothing in this package re-implements ACES semantics.

Two facts about a trajectory are read separately. A trajectory is *determinable* when the label window
resolves on it (its event bounds occur within the generated span); it is *scored* when it is determinable and
satisfies every criterion. The full configuration yields the scored trajectories and their labels; the
configuration restricted to the label branch yields the determinable ones.

A trajectory frame keys events by ``(subject_id, prediction_time)`` and several replicates of one row
(samples, marginal draws) are labeled at once, so every replicate is re-keyed to a distinct pseudo subject
before extraction and ACES runs once per chunk of replicates rather than once per trajectory.
"""

from __future__ import annotations

import copy
import json
from typing import TYPE_CHECKING, Any

import polars as pl
from aces.config import (
    DerivedPredicateConfig,
    EventConfig,
    PlainPredicateConfig,
    TaskExtractorConfig,
    WindowConfig,
)
from aces.types import ToEventWindowBounds
from aces_relaxations import extract_at
from aces_relaxations.predicates import predicate_expr

from .schema import BOOLEAN_VALUE, PREDICTION_TIME, SUBJECT_ID

if TYPE_CHECKING:
    from collections.abc import Collection

    from aces_relaxations.predicates import PredicateExpr

TIME = "time"
CODE = "code"
NUMERIC_VALUE = "numeric_value"
EVENT_COLUMNS = [SUBJECT_ID, TIME, CODE, NUMERIC_VALUE]

DETERMINABLE = "determinable"
SCORED = "scored"
LABEL = "label"


def config_to_dict(task_cfg: TaskExtractorConfig) -> dict[str, Any]:
    """Serializes a task configuration into the mapping ``TaskExtractorConfig`` reads (JSON / YAML safe).

    Examples:
        >>> d = config_to_dict(sample_ACES_cfg)
        >>> d["trigger"], d["predicates"]["death"], d["windows"]["gap"]["has"]
        ('icu_admission', {'code': {'regex': 'MEDS_DEATH.*'}}, {'icu_admission': '(None, 0)',
         'discharge_or_death': '(None, 0)'})
        >>> config_from_dict(json.loads(json.dumps(d))).windows["target"].label
        'death'
    """
    predicates: dict[str, dict[str, Any]] = {}
    for name, predicate in task_cfg.predicates.items():
        if isinstance(predicate, DerivedPredicateConfig):
            d: dict[str, Any] = {"expr": predicate.expr}
        else:
            d = {"code": predicate.code}
            for attr in ("value_min", "value_max", "value_min_inclusive", "value_max_inclusive"):
                if getattr(predicate, attr) is not None:
                    d[attr] = getattr(predicate, attr)
            if predicate.other_cols:
                d["other_cols"] = dict(predicate.other_cols)
        if predicate.static:
            d["static"] = True
        predicates[name] = d
    windows: dict[str, dict[str, Any]] = {}
    for name, window in task_cfg.windows.items():
        w: dict[str, Any] = {
            "start": window.start,
            "end": window.end,
            "start_inclusive": window.start_inclusive,
            "end_inclusive": window.end_inclusive,
            "has": {p: f"({lo}, {hi})" for p, (lo, hi) in window.has.items()},
        }
        if window.label:
            w["label"] = window.label
        if window.index_timestamp:
            w["index_timestamp"] = window.index_timestamp
        windows[name] = w
    return {"predicates": predicates, "trigger": task_cfg.trigger.predicate, "windows": windows}


def config_from_dict(d: dict[str, Any]) -> TaskExtractorConfig:
    """The inverse of :func:`config_to_dict` (the mapping is not modified: ACES parses criteria in place)."""
    d = copy.deepcopy(d)
    predicates = {
        name: DerivedPredicateConfig(**p) if "expr" in p else PlainPredicateConfig(**p)
        for name, p in d["predicates"].items()
    }
    windows = {name: WindowConfig(**w) for name, w in d["windows"].items()}
    return TaskExtractorConfig(predicates=predicates, trigger=EventConfig(d["trigger"]), windows=windows)


def used_predicates(task_cfg: TaskExtractorConfig) -> set[str]:
    """The predicates a configuration uses: trigger, criteria, labels, bounding events, and derived inputs.

    The inputs of every derived predicate among them are included, recursively.

    Examples:
        >>> sorted(used_predicates(sample_ACES_cfg))
        ['death', 'discharge_or_death', 'icu_admission', 'icu_discharge']
        >>> from aces_relaxations import normalize
        >>> sorted(used_predicates(normalize(sample_ACES_cfg)))
        ['death', 'discharge_or_death', 'icu_admission', 'icu_discharge', 'index_event']
    """
    names = {task_cfg.trigger.predicate}
    for window in task_cfg.windows.values():
        names.update(window.has)
        if window.label:
            names.add(window.label)
    for node in task_cfg.window_nodes.values():
        bound = getattr(node, "endpoint_expr", None)
        if isinstance(bound, ToEventWindowBounds):
            names.add(bound.end_event.lstrip("-"))
    used: set[str] = set()
    stack = sorted(names)
    while stack:
        name = stack.pop()
        if name in used or name not in task_cfg.predicates:  # e.g. the any-event or record-end columns
            continue
        used.add(name)
        predicate = task_cfg.predicates[name]
        if isinstance(predicate, DerivedPredicateConfig):
            stack.extend(predicate.input_predicates)
    return used


def restrict_windows(
    task_cfg: TaskExtractorConfig, names: list[str] | tuple[str, ...]
) -> TaskExtractorConfig:
    """The configuration with only the named windows (a chain from the trigger, e.g. the label branch)."""
    return TaskExtractorConfig(
        predicates=task_cfg.predicates,
        trigger=task_cfg.trigger,
        windows={name: task_cfg.windows[name] for name in names},
    )


def counted_events(
    predicate: PlainPredicateConfig | DerivedPredicateConfig | None,
) -> tuple[Any, ...] | None:
    """What a plain predicate counts, as a comparable key: equal keys count the very same events.

    The key is the code specification together with the value constraint ACES reads with it. Anything else
    (a derived predicate, or a column ACES holds itself, such as ``_ANY_EVENT``) has no key.

    Examples:
        >>> lab = PlainPredicateConfig("LAB")
        >>> counted_events(lab) == counted_events(PlainPredicateConfig("LAB"))
        True
        >>> counted_events(lab) == counted_events(PlainPredicateConfig("LAB", value_min=5))
        False
        >>> counted_events(DerivedPredicateConfig("or(a, b)")) is None
        True
    """
    if not isinstance(predicate, PlainPredicateConfig):
        return None
    code = predicate.code if isinstance(predicate.code, str) else json.dumps(predicate.code, sort_keys=True)
    return (
        code,
        predicate.value_min,
        predicate.value_max,
        bool(predicate.value_min_inclusive),
        bool(predicate.value_max_inclusive),
        predicate.static,
        json.dumps(predicate.other_cols or {}, sort_keys=True),
    )


def _never_occurring(task_cfg: TaskExtractorConfig, plain: Collection[str]) -> set[str]:
    """Every predicate of a configuration that can never occur, given the plain predicates that cannot.

    A conjunction never occurs when one of its conjuncts cannot, and a disjunction when none of its disjuncts
    can -- the reading :func:`~aces_relaxations.predicates.predicate_expr` expands a derived predicate into.

    Examples:
        >>> cfg = TaskExtractorConfig(
        ...     predicates={
        ...         "a": PlainPredicateConfig("A"),
        ...         "b": PlainPredicateConfig("B"),
        ...         "ab": DerivedPredicateConfig("and(a, b)"),
        ...         "a_or_b": DerivedPredicateConfig("or(a, b)"),
        ...     },
        ...     trigger=EventConfig("a"),
        ...     windows={"w": WindowConfig("trigger", "start + 1d", True, True, {"a_or_b": "(1, None)"})},
        ... )
        >>> sorted(_never_occurring(cfg, ["b"])), sorted(_never_occurring(cfg, ["a", "b"]))
        (['ab', 'b'], ['a', 'a_or_b', 'ab', 'b'])
        >>> _never_occurring(cfg, [])
        set()
    """
    if not plain:
        return set()
    names = set(plain)

    def never(expr: PredicateExpr) -> bool:
        if expr.op == "leaf":
            return expr.name in names
        checks = [never(child) for child in expr.children]
        return any(checks) if expr.op == "and" else all(checks)

    return {name for name in task_cfg.predicates if never(predicate_expr(task_cfg, name))}


def unsatisfiable_criteria(
    task_cfg: TaskExtractorConfig, never_occurring: Collection[str] = ()
) -> tuple[str, ...]:
    """The criteria of a configuration no trajectory can meet, one at a time and two at a time.

    A criterion is unsatisfiable on its own when its lower bound is above its upper bound, or when it
    requires at least one occurrence of a predicate that can never occur (``never_occurring``, which the
    caller names: whether a predicate can occur at all is the model's vocabulary speaking, not the
    configuration's). Two criteria of one window are unsatisfiable together when their predicates count the
    very same events (:func:`counted_events`: one code specification under one value constraint) and one's
    lower bound is above the other's upper bound, since both count the same number.

    ACES refuses to run a configuration holding the first rather than extracting nothing, and normalization
    produces one by merging two contradictory criteria on *one* predicate over the same window; it cannot
    merge criteria on two different predicates, so the third arises where the model's vocabulary makes two
    predicates one: two predicates on one out-of-vocabulary code read one stand-in process, and predicates on
    one code's value bins resolve onto the same bin codes, their own constraints gone. The second is that
    vocabulary speaking about one predicate rather than two: a value constraint meeting no bin of the code it
    names, and an out-of-vocabulary predicate under ``unmatched="keep"``, match no event the model can emit.

    Args:
        task_cfg: The configuration to read (the normalized one, at the point the vocabulary has been
            applied to it).
        never_occurring: The plain predicates no emitted event can match. A derived predicate never occurs
            when some conjunct of it does not, or when no disjunct of it does.

    Returns:
        One description per unsatisfiable criterion, in window order.

    Examples:
        >>> from aces_relaxations import normalize
        >>> def cfg(has, **predicates):
        ...     return TaskExtractorConfig(
        ...         predicates={"a": PlainPredicateConfig("A"), **predicates},
        ...         trigger=EventConfig("a"),
        ...         windows={
        ...             "input": WindowConfig("trigger", "start + 1d", True, True, index_timestamp="end"),
        ...             "w0": WindowConfig("input.end", "start + 1d", False, True, has, label="a"),
        ...         },
        ...     )

        Two criteria on one predicate are merged by normalization into an inverted one:

        >>> b = {"b": PlainPredicateConfig("B")}
        >>> split = TaskExtractorConfig(
        ...     predicates={"a": PlainPredicateConfig("A"), **b},
        ...     trigger=EventConfig("a"),
        ...     windows={
        ...         "input": WindowConfig("trigger", "start + 1d", True, True, index_timestamp="end"),
        ...         "w0": WindowConfig("input.end", "start + 1d", False, True, {"b": "(1, None)"}, label="a"),
        ...         "w1": WindowConfig("input.end", "start + 1d", False, True, {"b": "(None, 0)"}),
        ...     },
        ... )
        >>> unsatisfiable_criteria(split), unsatisfiable_criteria(normalize(split))
        ((), ('w0__w1: b (1, 0)',))

        Two predicates that count the same events contradict each other under their own names, which no
        merging reaches. Distinct codes, or the same code under different value constraints, do not:

        >>> both = {"b": PlainPredicateConfig("B"), "b2": PlainPredicateConfig("B")}
        >>> unsatisfiable_criteria(cfg({"b": "(1, None)", "b2": "(None, 0)"}, **both))
        ('w0: b, b2 on B (1, 0)',)
        >>> unsatisfiable_criteria(cfg({"b": "(1, None)", "c": "(None, 0)"}, b=b["b"],
        ...                            c=PlainPredicateConfig("C")))
        ()
        >>> high_low = {"b": PlainPredicateConfig("B", value_min=5), "b2": PlainPredicateConfig("B")}
        >>> unsatisfiable_criteria(cfg({"b": "(1, None)", "b2": "(None, 0)"}, **high_low))
        ()

        A criterion requiring a predicate that never occurs is unsatisfiable however few occurrences it asks
        for; one the count zero meets is satisfied by every trajectory. A derived predicate never occurs when
        a conjunct of it does not, and a disjunction occurs as long as one disjunct can:

        >>> and_ = {"b": PlainPredicateConfig("B"), "ab": DerivedPredicateConfig("and(a, b)")}
        >>> or_ = {"b": PlainPredicateConfig("B"), "ab": DerivedPredicateConfig("or(a, b)")}
        >>> for bound in ("(1, None)", "(2, None)", "(None, 0)", "(0, None)"):
        ...     print(bound, unsatisfiable_criteria(cfg({"b": bound}, **and_), never_occurring=["b"]))
        (1, None) ('w0: b (1, None), which never occurs',)
        (2, None) ('w0: b (2, None), which never occurs',)
        (None, 0) ()
        (0, None) ()
        >>> unsatisfiable_criteria(cfg({"ab": "(1, None)"}, **and_), never_occurring=["b"])
        ('w0: ab (1, None), which never occurs',)
        >>> unsatisfiable_criteria(cfg({"ab": "(1, None)"}, **or_), never_occurring=["b"])
        ()
    """
    never = _never_occurring(task_cfg, never_occurring)
    out: list[str] = []
    for window, config in task_cfg.windows.items():
        inverted = {
            predicate
            for predicate, (lo, hi) in config.has.items()
            if lo is not None and hi is not None and hi < lo
        }
        out.extend(f"{window}: {p} ({lo}, {hi})" for p, (lo, hi) in config.has.items() if p in inverted)
        out.extend(
            f"{window}: {p} ({lo}, {hi}), which never occurs"
            for p, (lo, hi) in config.has.items()
            if p in never and p not in inverted and lo is not None and lo > 0
        )
        same: dict[tuple[Any, ...], list[str]] = {}
        for predicate in config.has:
            key = counted_events(task_cfg.predicates.get(predicate))
            if key is not None and predicate not in inverted:
                same.setdefault(key, []).append(predicate)
        for key, names in same.items():
            if len(names) < 2:
                continue
            bounds = [config.has[p] for p in names]
            lo = max((b[0] for b in bounds if b[0] is not None), default=None)
            hi = min((b[1] for b in bounds if b[1] is not None), default=None)
            if lo is not None and hi is not None and hi < lo:
                out.append(f"{window}: {', '.join(sorted(names))} on {key[0]} ({lo}, {hi})")
    return tuple(out)


def normalize_events(events: pl.DataFrame) -> pl.DataFrame:
    """Casts a trajectory frame's columns to what ACES reads: naive microsecond times, float values.

    Only the columns present are cast; a frame with events but no ``numeric_value`` column gets a null one. A
    time-zone-aware time becomes its naive UTC time, as the index's ``prediction_time`` does
    (:func:`~aces_to_meds_eic_ar.schema.validate_index`), so that the two join.

    Examples:
        >>> frame = pl.DataFrame({
        ...     "subject_id": [1], "prediction_time": [datetime(2020, 1, 1)],
        ...     "time": [datetime(2020, 1, 2)], "code": ["A"],
        ... })
        >>> normalize_events(frame).schema
        Schema({'subject_id': Int64, 'prediction_time': Datetime(time_unit='us', time_zone=None),
                'time': Datetime(time_unit='us', time_zone=None), 'code': String, 'numeric_value': Float64})
        >>> in_new_york = frame.with_columns(pl.col("time").dt.replace_time_zone("America/New_York"))
        >>> normalize_events(in_new_york)["time"].to_list()
        [datetime.datetime(2020, 1, 2, 5, 0)]
    """
    out = events
    if CODE in out.columns and NUMERIC_VALUE not in out.columns:
        out = out.with_columns(pl.lit(None, dtype=pl.Float64).alias(NUMERIC_VALUE))
    casts = [pl.col(SUBJECT_ID).cast(pl.Int64)]
    if CODE in out.columns:
        casts.append(pl.col(CODE).cast(pl.String))
    if NUMERIC_VALUE in out.columns:
        casts.append(pl.col(NUMERIC_VALUE).cast(pl.Float64))
    for col in (TIME, PREDICTION_TIME):
        if col not in out.columns:
            continue
        expr = pl.col(col)
        if isinstance(out.schema[col], pl.Datetime) and out.schema[col].time_zone is not None:
            expr = expr.dt.convert_time_zone("UTC").dt.replace_time_zone(None)
        casts.append(expr.cast(pl.Datetime("us")))
    return out.with_columns(casts)


def label_replicates(
    task_cfg: TaskExtractorConfig,
    label_windows: tuple[str, ...] | list[str],
    events: pl.DataFrame,
    anchors: pl.DataFrame,
) -> pl.DataFrame:
    """Labels re-keyed replicates with the normalized configuration: one ACES run per call.

    Args:
        task_cfg: The normalized configuration (triggered by the index-event predicate).
        label_windows: The names of the label branch's windows, in order from the prediction time.
        events: The replicates' events (``subject_id`` is the replicate's pseudo id, plus ``time``, ``code``,
            ``numeric_value``).
        anchors: One ``(subject_id, prediction_time)`` row per replicate, pseudo-keyed alike.

    Returns:
        One row per anchor with ``determinable`` (the label window resolved), ``scored`` (determinable and
        every criterion held) and ``label`` (the label; null unless scored), in the anchors' order. A
        configuration with an unsatisfiable criterion (:func:`unsatisfiable_criteria`) scores nothing, and
        ACES is not run on it.

    Examples:
        >>> from aces_relaxations import normalize
        >>> normalized = normalize(sample_ACES_cfg)
        >>> label_windows = [e.name for e in normalized.label_branch.edges]
        >>> pt = datetime(2020, 1, 1)
        >>> def replicate(pseudo, *events):
        ...     return pl.DataFrame({
        ...         "subject_id": [pseudo] * len(events),
        ...         "time": [pt + timedelta(days=d) for d, _ in events],
        ...         "code": [c for _, c in events],
        ...         "numeric_value": [None] * len(events),
        ...     }, schema_overrides={"numeric_value": pl.Float64})
        >>> events = pl.concat([
        ...     replicate(0, (1.5, "LAB"), (3.0, "MEDS_DEATH")),  # scored, positive
        ...     replicate(1, (2.0, "ICU_DISCHARGE")),  # scored, negative
        ...     replicate(2, (0.5, "ICU_DISCHARGE"), (5.0, "MEDS_DEATH")),  # discharge in the gap: rejected
        ...     replicate(3, (1.5, "LAB")),  # no bounding event: undeterminable
        ... ])
        >>> anchors = pl.DataFrame({"subject_id": [0, 1, 2, 3], "prediction_time": [pt] * 4})
        >>> label_replicates(normalized, label_windows, events, anchors)
        shape: (4, 5)
        ┌────────────┬─────────────────────┬──────────────┬────────┬───────┐
        │ subject_id ┆ prediction_time     ┆ determinable ┆ scored ┆ label │
        │ ---        ┆ ---                 ┆ ---          ┆ ---    ┆ ---   │
        │ i64        ┆ datetime[μs]        ┆ bool         ┆ bool   ┆ bool  │
        ╞════════════╪═════════════════════╪══════════════╪════════╪═══════╡
        │ 0          ┆ 2020-01-01 00:00:00 ┆ true         ┆ true   ┆ true  │
        │ 1          ┆ 2020-01-01 00:00:00 ┆ true         ┆ true   ┆ false │
        │ 2          ┆ 2020-01-01 00:00:00 ┆ true         ┆ false  ┆ null  │
        │ 3          ┆ 2020-01-01 00:00:00 ┆ false        ┆ false  ┆ null  │
        └────────────┴─────────────────────┴──────────────┴────────┴───────┘

    With an unsatisfiable criterion outside the label branch, nothing is scored but determinability is still
    read:

        >>> normalized.windows["gap_criteria"].has["icu_admission"] = (1, 0)
        >>> label_replicates(normalized, label_windows, events, anchors).select("determinable", "scored")
        shape: (4, 2)
        ┌──────────────┬────────┐
        │ determinable ┆ scored │
        │ ---          ┆ ---    │
        │ bool         ┆ bool   │
        ╞══════════════╪════════╡
        │ true         ┆ false  │
        │ true         ┆ false  │
        │ true         ┆ false  │
        │ false        ┆ false  │
        └──────────────┴────────┘
    """
    index_predicate = task_cfg.trigger.predicate
    anchors = anchors.select(
        pl.col(SUBJECT_ID).cast(pl.Int64), pl.col(PREDICTION_TIME).cast(pl.Datetime("us"))
    )
    events = normalize_events(events).select(EVENT_COLUMNS).sort(SUBJECT_ID, TIME)
    keys = [SUBJECT_ID, PREDICTION_TIME]

    nothing = anchors.head(0).with_columns(pl.lit(None, dtype=pl.Boolean).alias(LABEL))
    if unsatisfiable_criteria(task_cfg):
        scored = nothing
    else:
        scored = extract_at(task_cfg, events, anchors, index_predicate).rename({BOOLEAN_VALUE: LABEL})
    label_only = restrict_windows(task_cfg, label_windows)
    if unsatisfiable_criteria(label_only):
        determinable = nothing.select(keys)
    elif set(label_windows) == set(task_cfg.windows):
        determinable = scored.select(keys)
    else:
        determinable = extract_at(label_only, events, anchors, index_predicate).select(keys)
    return (
        anchors.join(determinable.with_columns(pl.lit(True).alias(DETERMINABLE)), on=keys, how="left")
        .join(scored.with_columns(pl.lit(True).alias(SCORED)), on=keys, how="left", maintain_order="left")
        .select(
            *keys,
            pl.col(DETERMINABLE).fill_null(False),
            pl.col(SCORED).fill_null(False),
            pl.col(LABEL),
        )
    )
