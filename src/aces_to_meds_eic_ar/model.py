"""Describes the trained MEDS-EIC-AR model that queries are encoded for.

MEDS-EIC-AR is an "everything-is-code" autoregressive model over MEDS data: numeric values are quantized and
joined with their codes into a single token vocabulary, and the model generates future MEDS events from a
subject's history. Zero-shot inference samples future trajectories, and every sampled trajectory is labeled
with the task itself, so the model's native query is "sample the future and read the task off it".
"""

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

MODEL_NAME = "MEDS-EIC-AR"

METADATA_FILENAME = "metadata.json"

# The MEDS death code: a generated trajectory ends at death, so a vocabulary that contains it is read as
# treating it as terminal by default.
DEFAULT_TERMINAL_CODE = "MEDS_DEATH"


@dataclass(frozen=True)
class ModelSpec:
    """The trained model a query is being encoded for.

    Attributes:
        model_dir: The root directory of the trained model's artifacts.
        metadata: Free-form model metadata, loaded from ``metadata.json`` in the model directory when present.
            Recognized keys: ``vocabulary`` (the codes the model can emit), ``terminal_codes`` (codes after
            which a trajectory ends; see :attr:`terminal_codes`), and ``inference_command_template`` (a shell
            command with ``{model_dir}`` / ``{bundle_dir}`` placeholders, rendered into every bundle).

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
        """The set of codes the model can emit, if known."""
        vocab = self.metadata.get("vocabulary")
        return None if vocab is None else set(vocab)

    @property
    def terminal_codes(self) -> tuple[str, ...]:
        """Codes at which a trajectory ends (death): the model's declaration, else ``MEDS_DEATH``.

        A sampled future that reaches death ends there, so the events of a stand-in process spliced into a
        trajectory (an out-of-vocabulary predicate decoded as a marginal) must end there too. A model whose
        vocabulary contains ``MEDS_DEATH`` is read as treating it as terminal unless its metadata says
        otherwise (``"terminal_codes": []`` disables the reading).

        Examples:
            >>> ModelSpec(Path("."), {"terminal_codes": ["DEATH"]}).terminal_codes
            ('DEATH',)
            >>> ModelSpec(Path("."), {"vocabulary": ["A", "MEDS_DEATH"]}).terminal_codes
            ('MEDS_DEATH',)
            >>> ModelSpec(Path("."), {"vocabulary": ["A"]}).terminal_codes
            ()
            >>> ModelSpec(Path(".")).terminal_codes
            ('MEDS_DEATH',)
            >>> ModelSpec(Path("."), {"vocabulary": ["MEDS_DEATH"], "terminal_codes": []}).terminal_codes
            ()
        """
        declared = self.metadata.get("terminal_codes")
        if declared is not None:
            return tuple(sorted(set(declared)))
        vocab = self.vocabulary
        return (DEFAULT_TERMINAL_CODE,) if vocab is None or DEFAULT_TERMINAL_CODE in vocab else ()
