"""Describes the trained MEDS-EIC-AR model that queries are encoded for.

MEDS-EIC-AR is an "everything-is-code" autoregressive model over MEDS data: numeric values are quantized and
joined with their codes into a single token vocabulary, and the model generates future MEDS events from a
subject's history. Zero-shot inference samples future trajectories and labels each against a relaxed ACES
configuration, so its reduced query language is a ``(relaxed ACES config, generation budget, n_samples)``
triple.
"""

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

MODEL_NAME = "MEDS-EIC-AR"

METADATA_FILENAME = "metadata.json"


@dataclass(frozen=True)
class ModelSpec:
    """The trained model a query is being encoded for.

    Attributes:
        model_dir: The root directory of the trained model's artifacts.
        metadata: Free-form model metadata (e.g. the code vocabulary or the maximum supported horizon),
            loaded from ``metadata.json`` in the model directory when present.

    Examples:
        >>> with yaml_disk({"metadata.json": {"vocabulary": ["A", "B"]}}) as model_dir:
        ...     spec = ModelSpec.from_dir(model_dir)
        ...     print(sorted(spec.vocabulary))
        ['A', 'B']
        >>> with yaml_disk({"weights.bin": ""}) as model_dir:
        ...     spec = ModelSpec.from_dir(model_dir)
        ...     print(spec.metadata, spec.vocabulary)
        {} None
        >>> ModelSpec.from_dir("/does/not/exist")
        Traceback (most recent call last):
            ...
        FileNotFoundError: Model directory /does/not/exist does not exist.
    """

    model_dir: Path
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dir(cls, model_dir: str | Path) -> "ModelSpec":
        """Loads the model specification from a model directory."""
        model_dir = Path(model_dir)
        if not model_dir.is_dir():
            raise FileNotFoundError(f"Model directory {model_dir} does not exist.")

        metadata_fp = model_dir / METADATA_FILENAME
        metadata = json.loads(metadata_fp.read_text()) if metadata_fp.is_file() else {}

        return cls(model_dir=model_dir, metadata=metadata)

    @property
    def vocabulary(self) -> set[str] | None:
        """The set of codes the model can reason about, if known."""
        vocab = self.metadata.get("vocabulary")
        return None if vocab is None else set(vocab)
