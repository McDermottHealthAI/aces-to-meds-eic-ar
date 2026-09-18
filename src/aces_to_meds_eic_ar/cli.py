"""Command-line entry points: ``ACES_to_MEDS_EIC_AR_encode`` and ``ACES_to_MEDS_EIC_AR_decode``.

Implementations live here (rather than ``__main__.py``) so their doctests are collected.

Both are Hydra applications; see ``configs/encode.yaml`` and ``configs/decode.yaml`` for their parameters.
Single-task mode takes ``task.criteria_fp`` + ``index_fp``; multi-task mode takes ``tasks_fp`` (a YAML mapping
task name -> {criteria_fp, predicates_fp?, index_fp}) and produces one shared-generation bundle.
"""

import json
from pathlib import Path

import hydra
import polars as pl
from aces.config import TaskExtractorConfig
from omegaconf import DictConfig, OmegaConf

from .decode import decode_bundle
from .encode import encode
from .expression import DecodeOptions
from .infer import infer, infer_tasks
from .model import ModelSpec
from .multi import task_costs

CONFIG_PATH = str(Path(__file__).parent / "configs")


def _options(cfg: DictConfig) -> dict:
    opts = OmegaConf.to_container(cfg.options, resolve=True) if cfg.get("options") else {}
    return {k: v for k, v in opts.items() if v is not None}


def run_encode(cfg: DictConfig) -> Path:
    """Runs the encode and infer steps from a resolved configuration: writes the generation bundle.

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
        ...     _ = (root / "model" / "metadata.json").write_text(json.dumps(
        ...         {"vocabulary": ["ICU_ADMISSION", "ICU_DISCHARGE", "MEDS_DEATH"]}
        ...     ))
        ...     cfg = DictConfig({
        ...         "task": {"criteria_fp": str(sample_task_criteria_fp), "predicates_fp": None},
        ...         "model_dir": str(root / "model"),
        ...         "index_fp": str(root / "index.parquet"),
        ...         "output_dir": str(root / "out"),
        ...         "options": {"n_samples": 4},
        ...     })
        ...     out = run_encode(cfg)
        ...     print(sorted(p.name for p in out.iterdir()))
        ...     print(json.loads((out / "request.json").read_text())["n_samples"])
        ['index.parquet', 'metadata.json', 'query.json', 'relaxation_report.md', 'request.json',
         'task_tree.txt', 'vocabulary.json']
        4
    """
    model = ModelSpec.from_dir(cfg.model_dir)
    options = _options(cfg)

    if cfg.get("tasks_fp"):
        import yaml

        specs = yaml.safe_load(Path(cfg.tasks_fp).read_text())
        encoded = {
            name: encode(
                TaskExtractorConfig.load(spec["criteria_fp"], spec.get("predicates_fp")), model, options
            )
            for name, spec in specs.items()
        }
        index_dfs = {name: pl.read_parquet(spec["index_fp"]) for name, spec in specs.items()}
        return infer_tasks(encoded, index_dfs).write(cfg.output_dir)

    if not cfg.task.get("criteria_fp") or not cfg.get("index_fp"):
        raise ValueError(
            "Provide either tasks_fp= (multi-task) or both task.criteria_fp= and index_fp= (single-task)."
        )
    task_cfg = TaskExtractorConfig.load(cfg.task.criteria_fp, cfg.task.get("predicates_fp"))
    index_df = pl.read_parquet(cfg.index_fp)
    return infer(encode(task_cfg, model, options), index_df).write(cfg.output_dir)


def run_decode(cfg: DictConfig) -> Path:
    """Runs the decode step from a resolved configuration.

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
        ...     cfg = DictConfig({
        ...         "inference_output_fp": str(root),
        ...         "index_fp": str(root / "index.parquet"),
        ...         "output_fp": str(root / "predictions.parquet"),
        ...         "threshold": 0.5,
        ...     })
        ...     with patch(f"{__name__}.decode_bundle", side_effect=lambda *a, **k: scores):
        ...         out = run_decode(cfg)
        ...     print(pl.read_parquet(out)["predicted_boolean_probability"].to_list())
        [0.75]
    """
    options = DecodeOptions(**_options(cfg))
    task = cfg.get("task")
    index_df = pl.read_parquet(cfg.index_fp) if cfg.get("index_fp") else None
    predictions = decode_bundle(
        cfg.inference_output_fp, index_df, threshold=cfg.threshold, options=options, task=task
    )
    if task:
        costs = task_costs(cfg.inference_output_fp)
        if costs is not None:
            Path(cfg.output_fp).with_suffix(".costs.json").write_text(json.dumps(costs, indent=2))

    output_fp = Path(cfg.output_fp)
    output_fp.parent.mkdir(parents=True, exist_ok=True)
    predictions.write_parquet(output_fp)
    return output_fp


@hydra.main(version_base=None, config_path=CONFIG_PATH, config_name="encode")
def encode_cli(cfg: DictConfig) -> None:
    """Encodes ACES task(s) over an index into a generation bundle."""
    run_encode(cfg)


@hydra.main(version_base=None, config_path=CONFIG_PATH, config_name="decode")
def decode_cli(cfg: DictConfig) -> None:
    """Decodes sampled trajectories into MEDS-style predictions."""
    run_decode(cfg)
