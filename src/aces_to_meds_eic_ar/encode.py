"""Encode a future-only ACES task over an index into the model's query format.

The generic pipeline is: validate the index, relax the ACES configuration with
[`aces_relaxations.relax`](https://github.com/McDermottHealthAI/aces-relaxations), and translate the relaxed
configuration into the model-specific query payload. Only the last step is model-specific.
"""

import json
from collections.abc import Mapping
from contextlib import redirect_stdout
from dataclasses import dataclass, field
from io import StringIO
from pathlib import Path
from typing import Any

import polars as pl
from aces.config import TaskExtractorConfig
from aces_relaxations import RelaxedTaskConfig, print_ACES, relax

from .model import MODEL_NAME, ModelSpec
from .schema import has_labels, validate_index

INDEX_FILENAME = "index.parquet"
TASK_TREE_FILENAME = "task_tree.txt"
METADATA_FILENAME = "metadata.json"


def to_model_query(task_cfg: RelaxedTaskConfig, model: ModelSpec) -> Any:
    """Translates a relaxed, future-only ACES configuration into a MEDS-EIC-AR query.

    A MEDS-EIC-AR query is the relaxed ACES configuration itself, paired with a generation budget (a maximum
    number of tokens or a time horizon, derived from the label window) and a sampling budget. Generated
    trajectories are labeled against the relaxed configuration downstream, so the translation's job is to
    derive the generation budget and stopping criteria from the label window and to ensure every predicate
    can be evaluated on generated events: value-based predicates must map onto the model's quantized
    value-with-code tokens and out-of-vocabulary codes onto approximate in-vocabulary forms.

    Args:
        task_cfg: The relaxed task configuration.
        model: The model the query is being encoded for.

    Returns:
        The model-specific query payload.

    Raises:
        NotImplementedError: The translation is not yet implemented.

    Examples:
        >>> to_model_query(relax(sample_ACES_cfg), ModelSpec(Path(".")))
        Traceback (most recent call last):
            ...
        NotImplementedError: Translation of relaxed ACES configurations into MEDS-EIC-AR queries is not yet
        implemented.
    """
    raise NotImplementedError(
        f"Translation of relaxed ACES configurations into {MODEL_NAME} queries is not yet implemented."
    )


def write_payload(payload: Any, output_dir: Path) -> None:
    """Writes the model-specific query payload into the output directory.

    Args:
        payload: The payload produced by ``to_model_query``.
        output_dir: The directory to write into.

    Raises:
        NotImplementedError: The serialization is not yet implemented.

    Examples:
        >>> write_payload(None, Path("."))
        Traceback (most recent call last):
            ...
        NotImplementedError: Serialization of MEDS-EIC-AR query payloads is not yet implemented.
    """
    raise NotImplementedError(f"Serialization of {MODEL_NAME} query payloads is not yet implemented.")


@dataclass
class EncodedQuery:
    """Everything needed to drive model inference for one task over one index.

    Attributes:
        task: The relaxed, future-only task configuration.
        index: The validated index dataframe (with labels, if provided).
        model: The model the query was encoded for.
        payload: The model-specific query payload.
        relaxations: The relaxations that were applied to produce ``task``.
    """

    task: RelaxedTaskConfig
    index: pl.DataFrame
    model: ModelSpec
    payload: Any
    relaxations: dict[str, Any] = field(default_factory=dict)

    @property
    def task_tree(self) -> str:
        """The relaxed task configuration rendered as a tree."""
        strio = StringIO()
        with redirect_stdout(strio):
            print_ACES(self.task)
        return strio.getvalue()

    def write(self, output_dir: str | Path) -> Path:
        """Writes the index, task tree, metadata, and model-specific payload into ``output_dir``.

        Args:
            output_dir: The directory to write into. It is created if it does not exist.

        Returns:
            The output directory.

        Examples:
            >>> index = pl.DataFrame({"subject_id": [1], "prediction_time": [datetime(2020, 1, 1)]})
            >>> encoded = EncodedQuery(
            ...     task=relax(sample_ACES_cfg),
            ...     index=index,
            ...     model=ModelSpec(Path("model")),
            ...     payload=None,
            ...     relaxations={"remove_all_criteria": True},
            ... )
            >>> print(encoded.task_tree)
            input.end; **Prediction Time**
            └── (+1 day, 0:00:00) gap.end (no icu_admission, discharge_or_death)
                └── (next discharge_or_death) target.end; **Label: Presence of death**
            <BLANKLINE>

        Writing the generic files succeeds, but the payload serialization is model-specific and not yet
        implemented:

            >>> with tempfile.TemporaryDirectory() as tmp:
            ...     encoded.write(tmp)
            Traceback (most recent call last):
                ...
            NotImplementedError: Serialization of MEDS-EIC-AR query payloads is not yet implemented.
            >>> with tempfile.TemporaryDirectory() as tmp, patch(f"{__name__}.write_payload"):
            ...     out = encoded.write(tmp)
            ...     print_directory(out)
            ...     print(json.loads((out / "metadata.json").read_text()))
            ├── index.parquet
            ├── metadata.json
            └── task_tree.txt
            {'model': 'MEDS-EIC-AR', 'model_dir': 'model', 'relaxations': {'remove_all_criteria': True},
             'n_index_rows': 1, 'has_labels': False}
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        self.index.write_parquet(output_dir / INDEX_FILENAME)
        (output_dir / TASK_TREE_FILENAME).write_text(self.task_tree)
        metadata = {
            "model": MODEL_NAME,
            "model_dir": str(self.model.model_dir),
            "relaxations": self.relaxations,
            "n_index_rows": len(self.index),
            "has_labels": has_labels(self.index),
        }
        (output_dir / METADATA_FILENAME).write_text(json.dumps(metadata, indent=2))

        write_payload(self.payload, output_dir)

        return output_dir


def encode(
    task_cfg: TaskExtractorConfig,
    model: ModelSpec,
    index_df: pl.DataFrame,
    relaxations: Mapping[str, Any] | None = None,
) -> EncodedQuery:
    """Encodes a future-only ACES task over an index into the model's query format.

    Args:
        task_cfg: The (raw) ACES task configuration. It must be guaranteeably future-only.
        model: The model to encode for.
        index_df: The ``(subject_id, prediction_time[, boolean_value])`` rows to run inference over.
        relaxations: Relaxations to apply, by name, before translation (see ``aces_relaxations.relax``).

    Returns:
        The encoded query.

    Raises:
        ValueError: If the index is malformed or the task is not future-only.
        NotImplementedError: The model-specific translation is not yet implemented.

    Examples:
        >>> index = pl.DataFrame({"subject_id": [1], "prediction_time": [datetime(2020, 1, 1)]})
        >>> encode(sample_ACES_cfg, ModelSpec(Path(".")), index, {"remove_all_criteria": True})
        Traceback (most recent call last):
            ...
        NotImplementedError: Translation of relaxed ACES configurations into MEDS-EIC-AR queries is not yet
        implemented.

    Validation runs before translation:

        >>> encode(sample_ACES_cfg, ModelSpec(Path(".")), pl.DataFrame({"subject_id": [1]}))
        Traceback (most recent call last):
            ...
        ValueError: Index is missing required columns: ['prediction_time'].
    """
    index_df = validate_index(index_df)
    relaxed = relax(task_cfg, relaxations)
    payload = to_model_query(relaxed, model)
    return EncodedQuery(relaxed, index_df, model, payload, dict(relaxations or {}))
