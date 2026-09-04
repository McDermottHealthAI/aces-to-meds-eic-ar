"""Serialize an ACES task configuration back to the YAML ACES loads.

Normalized configurations are built in memory; writing them out lets the trajectory-labeling step (and a
human) see exactly which task was applied.
"""

from pathlib import Path
from typing import Any

import yaml
from aces.config import DerivedPredicateConfig, TaskExtractorConfig


def task_config_to_dict(task_cfg: TaskExtractorConfig) -> dict[str, Any]:
    """Renders a task configuration as the dictionary ``TaskExtractorConfig.load`` accepts.

    Examples:
        >>> from aces_relaxations import normalize
        >>> d = task_config_to_dict(normalize(sample_ACES_cfg))
        >>> d["trigger"], sorted(d["windows"])
        ('index_event', ['gap', 'gap_criteria', 'target', 'target_bounding_event'])
        >>> d["windows"]["gap_criteria"]
        {'start': 'trigger', 'end': 'start + 1 day', 'start_inclusive': False, 'end_inclusive': True,
         'has': {'discharge_or_death': '(None, 0)', 'icu_admission': '(None, 0)'}}
        >>> d["predicates"]["death"], d["predicates"]["discharge_or_death"]
        ({'code': {'regex': 'MEDS_DEATH.*'}}, {'expr': 'or(icu_discharge, death)'})
    """
    predicates: dict[str, Any] = {}
    for name, pred in task_cfg.predicates.items():
        if isinstance(pred, DerivedPredicateConfig):
            predicates[name] = {"expr": pred.expr}
            continue
        entry: dict[str, Any] = {"code": pred.code}
        for field in ("value_min", "value_max", "value_min_inclusive", "value_max_inclusive"):
            if getattr(pred, field) is not None:
                entry[field] = getattr(pred, field)
        if pred.other_cols:
            entry["other_cols"] = dict(pred.other_cols)
        predicates[name] = entry

    windows: dict[str, Any] = {}
    for name, window in task_cfg.windows.items():
        entry = {
            "start": window.start,
            "end": window.end,
            "start_inclusive": window.start_inclusive,
            "end_inclusive": window.end_inclusive,
        }
        if window.has:
            entry["has"] = {p: f"({lo}, {hi})" for p, (lo, hi) in window.has.items()}
        if window.label:
            entry["label"] = window.label
        if window.index_timestamp:
            entry["index_timestamp"] = window.index_timestamp
        windows[name] = entry

    return {"predicates": predicates, "trigger": task_cfg.trigger.predicate, "windows": windows}


def write_task_config(task_cfg: TaskExtractorConfig, fp: str | Path) -> Path:
    """Writes a task configuration as YAML that ``TaskExtractorConfig.load`` reads back.

    Examples:
        >>> from aces_relaxations import normalize, print_ACES
        >>> with tempfile.TemporaryDirectory() as tmp:
        ...     fp = write_task_config(normalize(sample_ACES_cfg), Path(tmp) / "task.yaml")
        ...     print_ACES(TaskExtractorConfig.load(fp))
        trigger; **Prediction Time**
        ├── (+1 day, 0:00:00) gap.end
        │   └── (next discharge_or_death) target.end; **Label: Presence of death**
        │       └── (next discharge_or_death) target_bounding_event.end (at least 1 discharge_or_death)
        └── (+1 day, 0:00:00) gap_criteria.end (no discharge_or_death, icu_admission)
    """
    fp = Path(fp)
    fp.write_text(yaml.safe_dump(task_config_to_dict(task_cfg), sort_keys=False))
    return fp


def read_task_config(fp: str | Path) -> TaskExtractorConfig:
    """Loads a task configuration written by ``write_task_config``."""
    return TaskExtractorConfig.load(fp)
