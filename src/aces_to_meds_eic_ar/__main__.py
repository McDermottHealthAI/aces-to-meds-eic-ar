"""Command-line entry points: ``ACES_to_MEDS_EIC_AR_encode`` and ``ACES_to_MEDS_EIC_AR_decode``.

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

from .decode import decode
from .encode import encode
from .model import ModelSpec
from .multi import decode_task, encode_tasks, task_costs

CONFIG_PATH = str(Path(__file__).parent / "configs")


def _options(cfg: DictConfig) -> dict:
    opts = OmegaConf.to_container(cfg.options, resolve=True) if cfg.get("options") else {}
    return {k: v for k, v in opts.items() if v is not None}


def run_encode(cfg: DictConfig) -> Path:
    """Runs the encode pipeline from a resolved configuration."""
    model = ModelSpec.from_dir(cfg.model_dir)
    options = _options(cfg)

    if cfg.get("tasks_fp"):
        import yaml

        specs = yaml.safe_load(Path(cfg.tasks_fp).read_text())
        task_cfgs = {
            name: TaskExtractorConfig.load(spec["criteria_fp"], spec.get("predicates_fp"))
            for name, spec in specs.items()
        }
        index_dfs = {name: pl.read_parquet(spec["index_fp"]) for name, spec in specs.items()}
        criteria_fps = {name: spec["criteria_fp"] for name, spec in specs.items()}
        bundle = encode_tasks(task_cfgs, model, index_dfs, options, criteria_fps)
        return bundle.write(cfg.output_dir)

    if not cfg.task.get("criteria_fp") or not cfg.get("index_fp"):
        raise ValueError(
            "Provide either tasks_fp= (multi-task) or both task.criteria_fp= and index_fp= (single-task)."
        )
    task_cfg = TaskExtractorConfig.load(cfg.task.criteria_fp, cfg.task.get("predicates_fp"))
    index_df = pl.read_parquet(cfg.index_fp)
    encoded = encode(task_cfg, model, index_df, options, criteria_fp=cfg.task.criteria_fp)
    return encoded.write(cfg.output_dir)


def run_decode(cfg: DictConfig) -> Path:
    """Runs the decode pipeline from a resolved configuration."""
    if cfg.get("task"):
        predictions = decode_task(cfg.inference_output_fp, cfg.task, threshold=cfg.threshold)
        costs = task_costs(cfg.inference_output_fp)
        if costs is not None:
            Path(cfg.output_fp).with_suffix(".costs.json").write_text(json.dumps(costs, indent=2))
    else:
        if not cfg.get("index_fp"):
            raise ValueError("Provide either task= (multi-task bundle) or index_fp= (single-task).")
        index_df = pl.read_parquet(cfg.index_fp)
        predictions = decode(cfg.inference_output_fp, index_df, threshold=cfg.threshold)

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
