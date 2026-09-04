"""Command-line entry points: ``ACES_to_MEDS_EIC_AR_encode`` and ``ACES_to_MEDS_EIC_AR_decode``.

Both are Hydra applications; see ``configs/encode.yaml`` and ``configs/decode.yaml`` for their parameters.
"""

from pathlib import Path

import hydra
import polars as pl
from aces.config import TaskExtractorConfig
from omegaconf import DictConfig

from .decode import decode
from .encode import encode
from .model import ModelSpec

CONFIG_PATH = str(Path(__file__).parent / "configs")


def run_encode(cfg: DictConfig) -> Path:
    """Runs the encode pipeline from a resolved configuration.

    Examples:
        >>> index = pl.DataFrame({"subject_id": [1], "prediction_time": [datetime(2020, 1, 1)]})
        >>> with tempfile.TemporaryDirectory() as tmp:
        ...     root = Path(tmp)
        ...     index.write_parquet(root / "index.parquet")
        ...     (root / "model").mkdir()
        ...     _ = (root / "model" / "metadata.json").write_text(json.dumps({"vocabulary": ["MEDS_DEATH"]}))
        ...     cfg = DictConfig({
        ...         "task": {"criteria_fp": str(sample_task_criteria_fp), "predicates_fp": None},
        ...         "model_dir": str(root / "model"),
        ...         "index_fp": str(root / "index.parquet"),
        ...         "output_dir": str(root / "out"),
        ...         "n_trajectories": 4, "n_code_samples": 2, "seed": 0,
        ...     })
        ...     out = run_encode(cfg)
        ...     print_directory(out)
        ├── index.parquet
        ├── metadata.json
        ├── query.json
        ├── task.yaml
        ├── task_labels
        │   └── index.parquet
        ├── task_tree.txt
        └── vocabulary.parquet
    """
    task_cfg = TaskExtractorConfig.load(cfg.task.criteria_fp, cfg.task.get("predicates_fp"))
    model = ModelSpec.from_dir(cfg.model_dir)
    index_df = pl.read_parquet(cfg.index_fp)
    encoded = encode(
        task_cfg,
        model,
        index_df,
        n_trajectories=cfg.get("n_trajectories", 20),
        n_code_samples=cfg.get("n_code_samples", 16),
        seed=cfg.get("seed", 0),
    )
    return encoded.write(cfg.output_dir)


def run_decode(cfg: DictConfig) -> Path:
    """Runs the decode pipeline from a resolved configuration.

    Examples:
        >>> index = pl.DataFrame({"subject_id": [1], "prediction_time": [datetime(2020, 1, 2)]})
        >>> trajectory = pl.DataFrame({
        ...     "subject_id": [1], "prediction_time": [datetime(2020, 1, 2)], "time": [datetime(2020, 1, 4)],
        ...     "code": ["MEDS_DEATH"], "numeric_value": [None],
        ... })
        >>> with tempfile.TemporaryDirectory() as tmp:
        ...     root = Path(tmp)
        ...     index.write_parquet(root / "index.parquet")
        ...     _ = ArQuery(relax(sample_ACES_cfg)).write(root / "bundle")
        ...     (root / "trajectories").mkdir()
        ...     trajectory.write_parquet(root / "trajectories" / "0.parquet")
        ...     cfg = DictConfig({
        ...         "trajectories_dir": str(root / "trajectories"),
        ...         "query_dir": str(root / "bundle"),
        ...         "index_fp": str(root / "index.parquet"),
        ...         "output_fp": str(root / "predictions.parquet"),
        ...         "threshold": 0.5,
        ...     })
        ...     print(pl.read_parquet(run_decode(cfg))["predicted_boolean_probability"].to_list())
        [1.0]
    """
    index_df = pl.read_parquet(cfg.index_fp)
    predictions = decode(cfg.trajectories_dir, index_df, cfg.query_dir, threshold=cfg.threshold)
    output_fp = Path(cfg.output_fp)
    output_fp.parent.mkdir(parents=True, exist_ok=True)
    predictions.write_parquet(output_fp)
    return output_fp


@hydra.main(version_base=None, config_path=CONFIG_PATH, config_name="encode")
def encode_cli(cfg: DictConfig) -> None:
    """Encodes an ACES task over an index into a MEDS-EIC-AR generation request."""
    run_encode(cfg)


@hydra.main(version_base=None, config_path=CONFIG_PATH, config_name="decode")
def decode_cli(cfg: DictConfig) -> None:
    """Labels generated trajectories into MEDS-style predictions over the index."""
    run_decode(cfg)
