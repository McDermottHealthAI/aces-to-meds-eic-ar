"""Describes the MEDS-EIC-AR model that queries are encoded for.

MEDS-EIC-AR is an "everything-is-code" autoregressive model: numeric values are quantized and joined with
their codes into single tokens (``HR//value_[105.1,107.5)``), and the model generates future MEDS events from
a subject's history up to the prediction time (``MEICAR_generate_trajectories``). Its generated trajectories
keep those quantized codes, with ``numeric_value`` set to each bin's mean.

The model directory is expected to hold either a ``metadata.json`` with a ``vocabulary`` list, or the
tensorized dataset's code metadata parquet (``codes.parquet`` or ``metadata/codes.parquet``, ``code`` column)
that ``MEDS_EIC_AR`` itself reads.
"""

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import polars as pl

MODEL_NAME = "MEDS-EIC-AR"

METADATA_FILENAME = "metadata.json"
CODE_METADATA_CANDIDATES = ("codes.parquet", "metadata/codes.parquet")


@dataclass(frozen=True)
class ModelSpec:
    """The trained model a query is being encoded for.

    Attributes:
        model_dir: The root directory of the trained model's artifacts.
        metadata: Free-form model metadata.

    Examples:
        >>> with yaml_disk({"metadata.json": {"vocabulary": ["A", "HR//value_[0,1)"]}}) as d:
        ...     spec = ModelSpec.from_dir(d)
        ...     print(sorted(spec.vocabulary), spec.quantized_values)
        ['A', 'HR//value_[0,1)'] True
        >>> codes = pl.DataFrame({"code": ["A", "B"], "code/vocab_index": [1, 2]})
        >>> with tempfile.TemporaryDirectory() as d:
        ...     codes.write_parquet(Path(d) / "codes.parquet")
        ...     print(sorted(ModelSpec.from_dir(d).vocabulary))
        ['A', 'B']
        >>> with yaml_disk({"weights.bin": ""}) as d:
        ...     print(ModelSpec.from_dir(d).vocabulary)
        None
    """

    model_dir: Path
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dir(cls, model_dir: str | Path) -> "ModelSpec":
        """Loads the model specification from a model directory."""
        model_dir = Path(model_dir)
        if not model_dir.is_dir():
            raise FileNotFoundError(f"Model directory {model_dir} does not exist.")
        metadata: dict[str, Any] = {}
        metadata_fp = model_dir / METADATA_FILENAME
        if metadata_fp.is_file():
            metadata = json.loads(metadata_fp.read_text())
        if "vocabulary" not in metadata:
            for candidate in CODE_METADATA_CANDIDATES:
                fp = model_dir / candidate
                if fp.is_file():
                    metadata["vocabulary"] = (
                        pl.read_parquet(fp, columns=["code"])["code"].drop_nulls().to_list()
                    )
                    break
        return cls(model_dir=model_dir, metadata=metadata)

    @property
    def vocabulary(self) -> set[str] | None:
        """The codes the model can generate, if known."""
        vocab = self.metadata.get("vocabulary")
        return None if vocab is None else set(vocab)

    @property
    def quantized_values(self) -> bool:
        """Whether trajectories carry quantized value-bin codes rather than back-resolved values."""
        return bool(self.metadata.get("quantized_values", True))
