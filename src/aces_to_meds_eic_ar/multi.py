"""Cost accounting for shared generation bundles.

Trajectory generation is by far the expensive step, and it depends only on ``(subject_id, prediction_time)``
and the generation parameters, not on the task; :func:`~aces_to_meds_eic_ar.infer.infer_tasks` therefore
shares one generation pass across tasks. The runner records the generation cost in ``inference_stats.json``
(``gpu_seconds``: wall time of the generation process times the GPUs it occupied; ``n_rows_scored``). Cost is
attributed fairly: a task's *standalone* cost is ``gpu_seconds_per_row x its own row count`` (what running it
alone would have cost), while the shared run's actual total is reported once for the bundle.
"""

import json
from pathlib import Path
from typing import Any

import polars as pl

from .infer import INDEX_FILENAME, TASKS_DIRNAME

INFERENCE_STATS_FILENAME = "inference_stats.json"


def read_inference_stats(bundle_dir: str | Path) -> dict | None:
    """Reads the runner-written ``inference_stats.json``, if present."""
    fp = Path(bundle_dir) / INFERENCE_STATS_FILENAME
    return json.loads(fp.read_text()) if fp.is_file() else None


def task_costs(bundle_dir: str | Path) -> dict[str, Any] | None:
    """Fair per-task cost attribution for a completed bundle (see the module docstring).

    Examples:
        >>> index = pl.DataFrame({"subject_id": [1, 2], "prediction_time": [datetime(2020, 1, 1)] * 2})
        >>> with tempfile.TemporaryDirectory() as tmp:
        ...     print(task_costs(tmp))
        ...     stats = {"gpu_seconds": 36.0, "n_rows_scored": 2}
        ...     _ = (Path(tmp) / "inference_stats.json").write_text(json.dumps(stats))
        ...     (Path(tmp) / "tasks" / "a").mkdir(parents=True)
        ...     index.write_parquet(Path(tmp) / "tasks" / "a" / "index.parquet")
        ...     index.head(1).write_parquet(Path(tmp) / "index.parquet")
        ...     costs = task_costs(tmp)
        None
        >>> costs["gpu_seconds_per_row"], costs["tasks"]["a"]["standalone_gpu_seconds"]
        (18.0, 36.0)
    """
    bundle_dir = Path(bundle_dir)
    stats = read_inference_stats(bundle_dir)
    if stats is None:
        return None
    per_row = stats["gpu_seconds"] / max(stats["n_rows_scored"], 1)
    out: dict[str, Any] = {
        "shared_run": {**stats, "gpu_hours": stats["gpu_seconds"] / 3600.0},
        "gpu_seconds_per_row": per_row,
        "tasks": {},
    }
    tasks_dir = bundle_dir / TASKS_DIRNAME
    task_dirs = sorted(d for d in tasks_dir.iterdir() if d.is_dir()) if tasks_dir.is_dir() else [bundle_dir]
    for d in task_dirs:
        n = pl.read_parquet(d / INDEX_FILENAME).height
        out["tasks"][d.name if d != bundle_dir else "task"] = {
            "n_rows": n,
            "standalone_gpu_seconds": per_row * n,
            "standalone_gpu_hours": per_row * n / 3600.0,
        }
    return out
