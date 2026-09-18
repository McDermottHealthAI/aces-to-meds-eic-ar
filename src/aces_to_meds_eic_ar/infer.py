"""Infer: an encoded task plus an index become the inputs of the model's generation run (a bundle directory).

Trajectory generation is owned by the model's environment, not this package. The *inference request* is
everything a runner needs: who and when (``index.parquet``), how many futures to sample and how far
(``request.json``), and the query, report, and tree for the record. Several tasks over one dataset can share a
request: generation depends only on ``(subject_id, prediction_time)`` and the generation parameters, so the
runner samples the union of every task's rows once (``tasks/<name>/`` holds each task's own files) and each
task is decoded by labeling the SAME shared trajectories with its own query.

The bundle also records the codes the model can emit (``vocabulary.json``, when the model declares them),
which the query's predicates were restricted to.

The runner fills the bundle's ``trajectories/`` directory with one parquet per sampled trajectory index
(``0.parquet``, ``1.parquet``, ...; split subdirectories are allowed), each holding every index row's sampled
future as MEDS-like events (``subject_id``, ``prediction_time``, ``time``, ``code``, ``numeric_value``), and
may record the generation cost in ``inference_stats.json`` (see :mod:`~aces_to_meds_eic_ar.multi`).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import polars as pl

from .model import MODEL_NAME
from .schema import INDEX_COLUMNS, has_labels, validate_index

if TYPE_CHECKING:
    from collections.abc import Mapping

    from .encode import EncodedTask
    from .model import ModelSpec

INDEX_FILENAME = "index.parquet"
TASK_TREE_FILENAME = "task_tree.txt"
METADATA_FILENAME = "metadata.json"
REPORT_FILENAME = "relaxation_report.md"
INFERENCE_COMMAND_FILENAME = "inference_command.sh"
REQUEST_FILENAME = "request.json"
VOCABULARY_FILENAME = "vocabulary.json"
TASKS_DIRNAME = "tasks"


@dataclass
class InferenceRequest:
    """The generation inputs for one or more encoded tasks over one dataset.

    Attributes:
        tasks: The encoded tasks and their validated indexes, by task name.
        model: The model the tasks were encoded for.
        single: Whether to write the single-task layout (the task's files at the bundle root) rather than
            ``tasks/<name>/`` sub-bundles.
        index: The union of every task's unique ``(subject_id, prediction_time)`` rows (derived).

    Examples:
        >>> encoded = encode(sample_ACES_cfg, sample_model)
        >>> index = pl.DataFrame({"subject_id": [1, 2], "prediction_time": [datetime(2020, 1, 1)] * 2})
        >>> request = infer(encoded, index)
        >>> request.n_samples, request.horizon_days, len(request.index)
        (16, 31.0, 2)
        >>> with tempfile.TemporaryDirectory() as tmp:
        ...     out = request.write(tmp)
        ...     print_directory(out)
        ...     print(json.loads((out / "request.json").read_text())["terminal_codes"])
        ...     print(json.loads((out / "vocabulary.json").read_text()) == sorted(sample_model.vocabulary))
        ├── index.parquet
        ├── metadata.json
        ├── query.json
        ├── relaxation_report.md
        ├── request.json
        ├── task_tree.txt
        └── vocabulary.json
        ['MEDS_DEATH']
        True

    Several tasks share one request; the runner samples the union of their rows once, as far as the
    farthest-reaching task needs:

        >>> other = pl.DataFrame({"subject_id": [2, 3], "prediction_time": [datetime(2020, 1, 1)] * 2})
        >>> request = infer_tasks({"a": encoded, "b": encoded}, {"a": index, "b": other})
        >>> len(request.index)
        3
        >>> with tempfile.TemporaryDirectory() as tmp:
        ...     out = request.write(tmp)
        ...     print_directory(out)
        ├── index.parquet
        ├── metadata.json
        ├── request.json
        ├── tasks
        │   ├── a
        │   │   ├── index.parquet
        │   │   ├── metadata.json
        │   │   ├── query.json
        │   │   ├── relaxation_report.md
        │   │   └── task_tree.txt
        │   └── b
        │       ├── index.parquet
        │       ├── metadata.json
        │       ├── query.json
        │       ├── relaxation_report.md
        │       └── task_tree.txt
        └── vocabulary.json

    A model that declares no vocabulary writes no ``vocabulary.json``:

        >>> unrestricted = encode(sample_ACES_cfg, ModelSpec(Path("model")))
        >>> with tempfile.TemporaryDirectory() as tmp:
        ...     print(sorted(p.name for p in infer(unrestricted, index).write(tmp).iterdir()))
        ['index.parquet', 'metadata.json', 'query.json', 'relaxation_report.md', 'request.json',
         'task_tree.txt']
    """

    tasks: dict[str, tuple[EncodedTask, pl.DataFrame]]
    model: ModelSpec
    single: bool = False
    index: pl.DataFrame = field(init=False)

    def __post_init__(self):
        """Validates the indexes and builds their union."""
        if not self.tasks:
            raise ValueError("An inference request needs at least one task.")
        if self.single and len(self.tasks) != 1:
            raise ValueError("The single-task layout holds exactly one task.")
        self.tasks = {name: (encoded, validate_index(index)) for name, (encoded, index) in self.tasks.items()}
        self.index = (
            pl.concat([index.select(INDEX_COLUMNS) for _, index in self.tasks.values()])
            .unique(maintain_order=True)
            .sort(INDEX_COLUMNS)
        )

    @property
    def n_samples(self) -> int:
        """Trajectories to sample per index row: the most any task asks for."""
        return max(encoded.n_samples for encoded, _ in self.tasks.values())

    @property
    def horizon_days(self) -> float | None:
        """The advisory generation horizon: the farthest any task reaches (``None`` when one is unbounded)."""
        horizons = [encoded.horizon_days for encoded, _ in self.tasks.values()]
        return None if any(h is None for h in horizons) else max(horizons)

    @property
    def terminal_codes(self) -> list[str]:
        """The union of every task's terminal codes."""
        return sorted(set().union(*(set(encoded.query.terminal_codes) for encoded, _ in self.tasks.values())))

    def request(self) -> dict[str, Any]:
        """The ``request.json`` contents."""
        return {
            "model": MODEL_NAME,
            "n_samples": self.n_samples,
            "horizon_days": self.horizon_days,
            "terminal_codes": self.terminal_codes,
            "tasks": sorted(self.tasks),
            "n_index_rows": len(self.index),
        }

    def _write_task(self, name: str, output_dir: Path) -> None:
        encoded, index = self.tasks[name]
        output_dir.mkdir(parents=True, exist_ok=True)
        index.write_parquet(output_dir / INDEX_FILENAME)
        (output_dir / TASK_TREE_FILENAME).write_text(encoded.task_tree)
        (output_dir / REPORT_FILENAME).write_text(encoded.report)
        encoded.write_query(output_dir)
        metadata = {
            "model": MODEL_NAME,
            "model_dir": str(self.model.model_dir),
            "task": name,
            "n_index_rows": len(index),
            "has_labels": has_labels(index),
            "n_samples": encoded.n_samples,
            "horizon_days": encoded.horizon_days,
            "assumptions": sorted(map(str, encoded.assumptions)),
        }
        (output_dir / METADATA_FILENAME).write_text(json.dumps(metadata, indent=2))

    def write(self, output_dir: str | Path) -> Path:
        """Writes the bundle directory the generation runner consumes; returns it."""
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / REQUEST_FILENAME).write_text(json.dumps(self.request(), indent=2))
        if self.single:
            (name,) = self.tasks
            self._write_task(name, output_dir)
        else:
            self.index.write_parquet(output_dir / INDEX_FILENAME)
            metadata = {"model": MODEL_NAME, "model_dir": str(self.model.model_dir), **self.request()}
            (output_dir / METADATA_FILENAME).write_text(json.dumps(metadata, indent=2))
            for name in self.tasks:
                self._write_task(name, output_dir / TASKS_DIRNAME / name)
        if self.model.vocabulary is not None:
            (output_dir / VOCABULARY_FILENAME).write_text(json.dumps(sorted(self.model.vocabulary), indent=2))
        write_inference_command(self.model, output_dir)
        return output_dir


def write_inference_command(model: ModelSpec, output_dir: Path) -> Path | None:
    """Renders the model's ``inference_command_template`` (``{bundle_dir}`` / ``{model_dir}``), if any."""
    template = model.metadata.get("inference_command_template")
    if not template:
        return None
    # plain token replacement, not str.format: shell templates legitimately contain braces
    cmd = template.replace("{bundle_dir}", str(output_dir)).replace("{model_dir}", str(model.model_dir))
    fp = Path(output_dir) / INFERENCE_COMMAND_FILENAME
    fp.write_text("#!/usr/bin/env bash\n# Sample trajectories for this bundle:\n" + cmd + "\n")
    return fp


DEFAULT_TASK = "task"


def infer(encoded: EncodedTask, index_df: pl.DataFrame) -> InferenceRequest:
    """The inference request for one encoded task over an index (single-task bundle layout).

    Args:
        encoded: The encoded task.
        index_df: The ``(subject_id, prediction_time[, boolean_value])`` rows to sample futures for.

    Returns:
        The request; ``write`` it to get the bundle directory.

    Raises:
        ValueError: If the index is malformed.

    Examples:
        >>> encoded = encode(sample_ACES_cfg, sample_model)
        >>> infer(encoded, pl.DataFrame({"subject_id": [1]}))
        Traceback (most recent call last):
            ...
        ValueError: Index is missing required columns: ['prediction_time'].
    """
    return InferenceRequest({DEFAULT_TASK: (encoded, index_df)}, encoded.model, single=True)


def infer_tasks(
    encoded: Mapping[str, EncodedTask], index_dfs: Mapping[str, pl.DataFrame]
) -> InferenceRequest:
    """The shared inference request for several encoded tasks over one dataset.

    Args:
        encoded: The encoded tasks, by task name.
        index_dfs: Each task's index rows, by task name.

    Returns:
        The request, whose ``index`` is the union of every task's rows.

    Raises:
        ValueError: If the task names differ, there are no tasks, or the tasks were encoded for different
            models.

    Examples:
        >>> encoded = encode(sample_ACES_cfg, sample_model)
        >>> infer_tasks({"t": encoded}, {})
        Traceback (most recent call last):
            ...
        ValueError: Task names differ between tasks and indexes: ['t'] vs [].
        >>> infer_tasks({}, {})
        Traceback (most recent call last):
            ...
        ValueError: An inference request needs at least one task.
    """
    if sorted(encoded) != sorted(index_dfs):
        raise ValueError(
            f"Task names differ between tasks and indexes: {sorted(encoded)} vs {sorted(index_dfs)}."
        )
    if not encoded:
        raise ValueError("An inference request needs at least one task.")
    models = {id(e.model): e.model for e in encoded.values()}
    if len({m.model_dir for m in models.values()}) > 1:
        raise ValueError("Every task of a shared request must be encoded for the same model.")
    model = next(iter(models.values()))
    return InferenceRequest({name: (encoded[name], index_dfs[name]) for name in sorted(encoded)}, model)
