"""Command-line entry points: ``ACES_to_MEDS_EIC_AR_encode`` and ``ACES_to_MEDS_EIC_AR_decode``.

Both are Hydra applications; see ``configs/encode.yaml`` and ``configs/decode.yaml`` for their parameters.
"""

from pathlib import Path

import hydra
import polars as pl
from aces.config import TaskExtractorConfig
from omegaconf import DictConfig, OmegaConf

from .decode import decode
from .encode import encode
from .model import ModelSpec

CONFIG_PATH = str(Path(__file__).parent / "configs")


def run_encode(cfg: DictConfig) -> Path:
    """Runs the encode pipeline from a resolved configuration.

    Args:
        cfg: A configuration matching ``configs/encode.yaml``.

    Returns:
        The output directory.

    Examples:
        >>> index = pl.DataFrame({"subject_id": [1], "prediction_time": [datetime(2020, 1, 1)]})
        >>> with tempfile.TemporaryDirectory() as tmp:
        ...     root = Path(tmp)
        ...     index.write_parquet(root / "index.parquet")
        ...     (root / "model").mkdir()
        ...     cfg = DictConfig({
        ...         "task": {"criteria_fp": str(sample_task_criteria_fp), "predicates_fp": None},
        ...         "model_dir": str(root / "model"),
        ...         "index_fp": str(root / "index.parquet"),
        ...         "output_dir": str(root / "out"),
        ...         "relaxations": {"remove_all_criteria": True, "simplify_constraints": None},
        ...     })
        ...     run_encode(cfg)
        Traceback (most recent call last):
            ...
        NotImplementedError: Translation of relaxed ACES configurations into MEDS-EIC-AR queries is not yet
        implemented.
    """
    task_cfg = TaskExtractorConfig.load(cfg.task.criteria_fp, cfg.task.get("predicates_fp"))
    model = ModelSpec.from_dir(cfg.model_dir)
    index_df = pl.read_parquet(cfg.index_fp)

    relaxations = OmegaConf.to_container(cfg.relaxations, resolve=True) if cfg.get("relaxations") else {}
    relaxations = {k: v for k, v in relaxations.items() if v is not None}

    encoded = encode(task_cfg, model, index_df, relaxations)
    return encoded.write(cfg.output_dir)


def run_decode(cfg: DictConfig) -> Path:
    """Runs the decode pipeline from a resolved configuration.

    Args:
        cfg: A configuration matching ``configs/decode.yaml``.

    Returns:
        The output predictions file.

    Examples:
        >>> index = pl.DataFrame({"subject_id": [1], "prediction_time": [datetime(2020, 1, 1)]})
        >>> scores = index.with_columns(pl.lit(0.75).alias("predicted_boolean_probability"))
        >>> with tempfile.TemporaryDirectory() as tmp:
        ...     root = Path(tmp)
        ...     index.write_parquet(root / "index.parquet")
        ...     scores.write_parquet(root / "raw.parquet")
        ...     cfg = DictConfig({
        ...         "inference_output_fp": str(root / "raw.parquet"),
        ...         "index_fp": str(root / "index.parquet"),
        ...         "output_fp": str(root / "predictions.parquet"),
        ...         "threshold": 0.5,
        ...     })
        ...     with patch(f"{__name__}.decode", side_effect=lambda fp, idx, threshold: scores):
        ...         out = run_decode(cfg)
        ...     print(pl.read_parquet(out))
        shape: (1, 3)
        ┌────────────┬─────────────────────┬──────────────────────────────┐
        │ subject_id ┆ prediction_time     ┆ predicted_boolean_probability │
        │ ---        ┆ ---                 ┆ ---                          │
        │ i64        ┆ datetime[μs]        ┆ f64                          │
        ╞════════════╪═════════════════════╪══════════════════════════════╡
        │ 1          ┆ 2020-01-01 00:00:00 ┆ 0.75                         │
        └────────────┴─────────────────────┴──────────────────────────────┘
    """
    index_df = pl.read_parquet(cfg.index_fp)
    predictions = decode(cfg.inference_output_fp, index_df, threshold=cfg.threshold)

    output_fp = Path(cfg.output_fp)
    output_fp.parent.mkdir(parents=True, exist_ok=True)
    predictions.write_parquet(output_fp)
    return output_fp


@hydra.main(version_base=None, config_path=CONFIG_PATH, config_name="encode")
def encode_cli(cfg: DictConfig) -> None:
    """Encodes an ACES task over an index into the model's query format."""
    run_encode(cfg)


@hydra.main(version_base=None, config_path=CONFIG_PATH, config_name="decode")
def decode_cli(cfg: DictConfig) -> None:
    """Decodes model inference outputs into MEDS-style predictions over the index."""
    run_decode(cfg)
