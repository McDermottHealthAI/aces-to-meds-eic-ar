"""Encode a future-only ACES task over an index into a MEDS-EIC-AR generation request.

The bundle written by ``encode`` holds what ``MEICAR_generate_trajectories`` needs (the index, as a task
labels directory) and what ``decode`` needs to label the generated trajectories (the relaxed normalized task
as YAML, the predicates that must be sampled, the vocabulary to sample from, and the sampling settings).
"""

import json
from contextlib import redirect_stdout
from dataclasses import dataclass, field
from io import StringIO
from pathlib import Path
from typing import Any

import polars as pl
from aces.config import TaskExtractorConfig
from aces_relaxations import print_ACES

from .config_io import read_task_config, write_task_config
from .model import MODEL_NAME, ModelSpec
from .relaxation import ArTask, relax
from .schema import has_labels, validate_index

INDEX_FILENAME = "index.parquet"
TASK_LABELS_DIR = "task_labels"
TASK_FILENAME = "task.yaml"
VOCABULARY_FILENAME = "vocabulary.parquet"
TASK_TREE_FILENAME = "task_tree.txt"
METADATA_FILENAME = "metadata.json"
QUERY_FILENAME = "query.json"

DEFAULT_DROP_CODE_PREFIXES = ("TIMELINE//",)


@dataclass(frozen=True)
class ArQuery:
    """The model-specific payload: the relaxed task and how trajectories are to be labeled with it.

    Attributes:
        relaxed: The relaxed task.
        n_trajectories: How many trajectories per index row the generation step should produce.
        n_code_samples: How many times to sample codes for the unmatched predicates per trajectory.
        seed: The seed for that sampling.
        drop_code_prefixes: Generated codes with these prefixes are not clinical events (e.g. the model's
            time-delta tokens) and are dropped before labeling.

    Examples:
        >>> relaxed = relax(sample_ACES_cfg, ["ICU_ADMISSION", "MEDS_DEATH", "LAB//A"])
        >>> query = ArQuery(relaxed, n_trajectories=4)
        >>> query.relaxed.unmatched
        ('icu_discharge',)
        >>> with tempfile.TemporaryDirectory() as tmp:
        ...     _ = query.write(tmp)
        ...     print_directory(tmp)
        ...     loaded = ArQuery.load(tmp)
        ...     print(loaded.relaxed.unmatched, loaded.n_trajectories, sorted(loaded.relaxed.vocabulary))
        ├── query.json
        ├── task.yaml
        └── vocabulary.parquet
        ('icu_discharge',) 4 ['ICU_ADMISSION', 'LAB//A', 'MEDS_DEATH']
    """

    relaxed: ArTask
    n_trajectories: int = 20
    n_code_samples: int = 16
    seed: int = 0
    drop_code_prefixes: tuple[str, ...] = DEFAULT_DROP_CODE_PREFIXES

    def to_dict(self) -> dict[str, Any]:
        """A JSON-serializable representation (the task and vocabulary live in their own files)."""
        return {
            "model": MODEL_NAME,
            "unmatched": list(self.relaxed.unmatched),
            "notes": list(self.relaxed.notes),
            "n_trajectories": self.n_trajectories,
            "n_code_samples": self.n_code_samples,
            "seed": self.seed,
            "drop_code_prefixes": list(self.drop_code_prefixes),
        }

    def write(self, output_dir: str | Path) -> Path:
        """Writes ``query.json``, ``task.yaml``, and (if known) ``vocabulary.parquet`` into ``output_dir``."""
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / QUERY_FILENAME).write_text(json.dumps(self.to_dict(), indent=2))
        write_task_config(self.relaxed.task, output_dir / TASK_FILENAME)
        if self.relaxed.vocabulary is not None:
            pl.DataFrame({"code": list(self.relaxed.vocabulary)}).write_parquet(
                output_dir / VOCABULARY_FILENAME
            )
        return output_dir

    @classmethod
    def load(cls, query_dir: str | Path) -> "ArQuery":
        """Loads the query from a bundle directory."""
        query_dir = Path(query_dir)
        d = json.loads((query_dir / QUERY_FILENAME).read_text())
        task = read_task_config(query_dir / TASK_FILENAME)
        vocab_fp = query_dir / VOCABULARY_FILENAME
        vocabulary = tuple(pl.read_parquet(vocab_fp)["code"].to_list()) if vocab_fp.is_file() else None
        relaxed = ArTask(task, tuple(d["unmatched"]), vocabulary, tuple(d["notes"]))
        return cls(
            relaxed, d["n_trajectories"], d["n_code_samples"], d["seed"], tuple(d["drop_code_prefixes"])
        )


def to_model_query(
    task_cfg: TaskExtractorConfig,
    model: ModelSpec,
    n_trajectories: int = 20,
    n_code_samples: int = 16,
    seed: int = 0,
) -> ArQuery:
    """Relaxes a future-only ACES task for the given model."""
    relaxed = relax(task_cfg, model.vocabulary, quantized_values=model.quantized_values)
    return ArQuery(relaxed, n_trajectories=n_trajectories, n_code_samples=n_code_samples, seed=seed)


@dataclass
class EncodedQuery:
    """Everything needed to drive generation and then label the trajectories.

    Attributes:
        task: The original task configuration.
        index: The validated index dataframe (with labels, if provided).
        model: The model the query was encoded for.
        payload: The query.
    """

    task: TaskExtractorConfig
    index: pl.DataFrame
    model: ModelSpec
    payload: ArQuery
    extra_metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def task_tree(self) -> str:
        """The relaxed task rendered as a tree."""
        strio = StringIO()
        with redirect_stdout(strio):
            print_ACES(self.payload.relaxed.task)
        return strio.getvalue()

    def write(self, output_dir: str | Path) -> Path:
        """Writes the bundle.

        ``task_labels/index.parquet`` is the index in the shape ``MEICAR_generate_trajectories`` takes as its
        ``datamodule.task_labels_dir``.
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        self.index.write_parquet(output_dir / INDEX_FILENAME)
        (output_dir / TASK_LABELS_DIR).mkdir(exist_ok=True)
        self.index.write_parquet(output_dir / TASK_LABELS_DIR / INDEX_FILENAME)
        (output_dir / TASK_TREE_FILENAME).write_text(self.task_tree)
        metadata = {
            "model": MODEL_NAME,
            "model_dir": str(self.model.model_dir),
            "n_index_rows": len(self.index),
            "has_labels": has_labels(self.index),
            "approximations": list(self.payload.relaxed.notes),
            **self.extra_metadata,
        }
        (output_dir / METADATA_FILENAME).write_text(json.dumps(metadata, indent=2))
        self.payload.write(output_dir)
        return output_dir


def encode(
    task_cfg: TaskExtractorConfig,
    model: ModelSpec,
    index_df: pl.DataFrame,
    n_trajectories: int = 20,
    n_code_samples: int = 16,
    seed: int = 0,
) -> EncodedQuery:
    """Encodes a future-only ACES task over an index into a MEDS-EIC-AR generation request.

    Examples:
        >>> index = pl.DataFrame({"subject_id": [1], "prediction_time": [datetime(2020, 1, 1)]})
        >>> with yaml_disk({"metadata.json": {"vocabulary": ["ICU_ADMISSION", "MEDS_DEATH", "LAB//A"]}}) as d:
        ...     model = ModelSpec.from_dir(d)
        >>> encoded = encode(sample_ACES_cfg, model, index, n_trajectories=8)
        >>> with tempfile.TemporaryDirectory() as tmp:
        ...     out = encoded.write(tmp)
        ...     print_directory(out)
        ...     print(json.loads((out / "metadata.json").read_text())["approximations"][0])
        ├── index.parquet
        ├── metadata.json
        ├── query.json
        ├── task.yaml
        ├── task_labels
        │   └── index.parquet
        ├── task_tree.txt
        └── vocabulary.parquet
        predicate 'icu_discharge' matches no vocabulary code: stood in for by codes sampled uniformly from the
        vocabulary at decode time
    """
    index_df = validate_index(index_df)
    payload = to_model_query(task_cfg, model, n_trajectories, n_code_samples, seed)
    return EncodedQuery(task_cfg, index_df, model, payload)
