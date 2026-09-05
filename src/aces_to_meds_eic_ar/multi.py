"""Multi-task bundles: one trajectory-generation pass shared by many ACES tasks.

Trajectory generation is by far the expensive step, and it depends only on ``(subject_id, prediction_time)``
and the generation parameters — not on the task. A multi-task bundle therefore carries the **union** of every
task's unique index rows plus a shared generation request (the max advisory horizon and n_samples across
tasks); each task keeps its own sub-bundle (task copy, query, labeled index) and is decoded by labeling the
SAME shared trajectories with its own relaxed configuration.

The runner records the generation cost (``inference_stats.json``: GPU-seconds — wall time of the generation
process times the GPUs it occupied). Cost is attributed fairly: a task's *standalone* cost is
``gpu_seconds_per_row x its own row count`` (what running it alone would have cost), while the shared run's
actual total is reported once for the bundle.
"""

import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import polars as pl
from aces.config import TaskExtractorConfig

from .decode import (
    TRAJECTORIES_DIRNAME,
    attach_predictions,
    label_trajectory_samples,
    trajectory_files,
)
from .encode import (
    INDEX_FILENAME,
    METADATA_FILENAME,
    EncodedQuery,
    EncodeOptions,
    encode,
    write_payload,
)
from .model import MODEL_NAME, ModelSpec
from .query import ARQuery
from .schema import INDEX_COLUMNS

REQUEST_FILENAME = "request.json"
TASKS_DIRNAME = "tasks"
INFERENCE_STATS_FILENAME = "inference_stats.json"


@dataclass
class MultiTaskBundle:
    """Everything needed to drive ONE generation pass for many tasks over one dataset.

    Attributes:
        tasks: The per-task encoded queries, by task name.
        model: The model the queries were encoded for.
        index: The union index: every unique ``(subject_id, prediction_time)`` any task needs.
    """

    tasks: dict[str, EncodedQuery]
    model: ModelSpec
    index: pl.DataFrame = field(init=False)

    def __post_init__(self):
        """Builds the union index across tasks."""
        if not self.tasks:
            raise ValueError("A multi-task bundle needs at least one task.")
        self.index = (
            pl.concat([e.index.select(INDEX_COLUMNS) for e in self.tasks.values()])
            .unique(maintain_order=True)
            .sort(INDEX_COLUMNS)
        )

    @property
    def request(self) -> ARQuery:
        """The shared generation request: max horizon and n_samples across the tasks."""
        horizons = [e.payload.horizon_days for e in self.tasks.values()]
        return ARQuery(
            n_samples=max(e.payload.n_samples for e in self.tasks.values()),
            horizon_days=None if any(h is None for h in horizons) else max(horizons),
            notes=[f"shared generation request for tasks: {sorted(self.tasks)}"],
        )

    def write(self, output_dir: str | Path) -> Path:
        """Writes the shared index/request plus each task's sub-bundle; returns the directory."""
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        self.index.write_parquet(output_dir / INDEX_FILENAME)
        request = self.request
        (output_dir / REQUEST_FILENAME).write_text(
            json.dumps(
                {**request.to_dict(), "tasks": sorted(self.tasks), "n_index_rows": len(self.index)}, indent=2
            )
        )
        (output_dir / METADATA_FILENAME).write_text(
            json.dumps(
                {
                    "model": MODEL_NAME,
                    "model_dir": str(self.model.model_dir),
                    "tasks": sorted(self.tasks),
                    "n_index_rows": len(self.index),
                    "n_samples": request.n_samples,
                    "horizon_days": request.horizon_days,
                },
                indent=2,
            )
        )
        for name, encoded in self.tasks.items():
            encoded.write(output_dir / TASKS_DIRNAME / name)
        write_payload(request, output_dir, self.model)
        return output_dir


def encode_tasks(
    task_cfgs: Mapping[str, TaskExtractorConfig],
    model: ModelSpec,
    index_dfs: Mapping[str, pl.DataFrame],
    options: EncodeOptions | Mapping[str, Any] | None = None,
    criteria_fps: Mapping[str, str | Path] | None = None,
) -> MultiTaskBundle:
    """Encodes many future-only ACES tasks over one dataset into a shared-generation bundle.

    Args:
        task_cfgs: The (raw) ACES task configurations, by task name.
        model: The model to encode for.
        index_dfs: Each task's index rows, by task name.
        options: Encode options, shared by every task.
        criteria_fps: Each task's criteria file, copied into its sub-bundle.

    Returns:
        The multi-task bundle.
    """
    if sorted(task_cfgs) != sorted(index_dfs):
        raise ValueError(
            f"Task names differ between configs and indexes: {sorted(task_cfgs)} vs {sorted(index_dfs)}."
        )
    criteria_fps = criteria_fps or {}
    missing = sorted(set(task_cfgs) - set(criteria_fps))
    if missing:
        raise ValueError(
            f"criteria_fps must cover every task (decode re-derives configs from the bundled copies); "
            f"missing: {missing}."
        )
    tasks = {
        name: encode(task_cfgs[name], model, index_dfs[name], options, criteria_fp=criteria_fps[name])
        for name in sorted(task_cfgs)
    }
    return MultiTaskBundle(tasks=tasks, model=model)


def read_inference_stats(bundle_dir: str | Path) -> dict | None:
    """Reads the runner-written ``inference_stats.json``, if present."""
    fp = Path(bundle_dir) / INFERENCE_STATS_FILENAME
    return json.loads(fp.read_text()) if fp.is_file() else None


def task_costs(bundle_dir: str | Path) -> dict[str, Any] | None:
    """Fair per-task cost attribution for a completed bundle (see the module docstring)."""
    bundle_dir = Path(bundle_dir)
    stats = read_inference_stats(bundle_dir)
    if stats is None:
        return None
    per_row = stats["gpu_seconds"] / max(stats["n_rows_scored"], 1)
    out = {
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


def decode_task(
    bundle_dir: str | Path,
    task: str,
    threshold: float = 0.5,
    options: EncodeOptions | None = None,
) -> pl.DataFrame:
    """Decodes one task of a multi-task bundle against the shared trajectories.

    The shared trajectories cover the union index; the task's rows are selected after labeling.
    """
    from .decode import parse_inference_output  # noqa: F401  (documented sibling; not used directly)
    from .encode import to_model_query
    from .query import load_bundled_task

    bundle_dir = Path(bundle_dir)
    task_dir = bundle_dir / TASKS_DIRNAME / task
    query = ARQuery.read(task_dir)
    task_cfg = load_bundled_task(task_dir)
    vocab_fp = task_dir / "vocabulary.json"
    vocabulary = json.loads(vocab_fp.read_text()) if vocab_fp.is_file() else None
    model = ModelSpec(bundle_dir, metadata={"vocabulary": vocabulary})
    opts = options or EncodeOptions(
        n_samples=query.n_samples,
        marginal_draws=getattr(query, "marginal_draws", 8),
        unmatched=query.unmatched,
        quantized_values=query.quantized_values,
        remove_post_label_windows=query.remove_post_label_windows,
    )
    _, relaxed = to_model_query(task_cfg, model, opts)

    fps = trajectory_files(bundle_dir / TRAJECTORIES_DIRNAME)
    if not fps:
        raise FileNotFoundError(f"No trajectory parquets under {bundle_dir / TRAJECTORIES_DIRNAME}.")
    task_index = pl.read_parquet(task_dir / INDEX_FILENAME)
    scores = label_trajectory_samples(
        fps,
        relaxed,
        index_filter=task_index,
        vocabulary=sorted(vocabulary) if vocabulary else None,
        marginal_draws=opts.marginal_draws,
    )
    return attach_predictions(task_index, scores, threshold)
