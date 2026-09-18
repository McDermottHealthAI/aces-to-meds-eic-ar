"""Test set-up and fixtures code."""

import json
import tempfile
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any
from unittest.mock import patch

import polars as pl
import pytest
from aces.config import TaskExtractorConfig
from aces_relaxations import normalize, print_ACES
from omegaconf import DictConfig, OmegaConf

from aces_to_meds_eic_ar import (
    DecodeOptions,
    EncodeOptions,
    FrameOracle,
    ModelSpec,
    TrajectoryQuery,
    decode,
    encode,
    infer,
)

SAMPLE_VOCABULARY = [
    "ICU_ADMISSION",
    "ICU_DISCHARGE",
    "MEDS_DEATH",
    "HR//value_[-inf,60.0)",
    "HR//value_[60.0,100.0)",
    "HR//value_[100.0,inf)",
]

SAMPLE_TASK_CRITERIA = {
    "predicates": {
        "icu_admission": {"code": "ICU_ADMISSION"},
        "icu_discharge": {"code": "ICU_DISCHARGE"},
        "death": {"code": {"regex": "MEDS_DEATH.*"}},
        "discharge_or_death": {"expr": "or(icu_discharge, death)"},
    },
    "trigger": "icu_admission",
    "windows": {
        "input": {
            "start": "trigger",
            "end": "start + 24h",
            "start_inclusive": True,
            "end_inclusive": True,
            "index_timestamp": "end",
            "has": {"icu_admission": "(None, 0)", "discharge_or_death": "(None, 0)"},
        },
        "gap": {
            "start": "input.end",
            "end": "start + 24h",
            "start_inclusive": False,
            "end_inclusive": True,
            "has": {"icu_admission": "(None, 0)", "discharge_or_death": "(None, 0)"},
        },
        "target": {
            "start": "gap.end",
            "end": "start -> discharge_or_death",
            "start_inclusive": False,
            "end_inclusive": True,
            "label": "death",
        },
    },
}


@pytest.fixture
def sample_task_criteria_fp(tmp_path: Path) -> Path:
    """A sample ACES task criteria file (with inline predicates)."""
    criteria_fp = tmp_path / "task_criteria.yaml"
    OmegaConf.save(DictConfig(SAMPLE_TASK_CRITERIA), criteria_fp)
    return criteria_fp


@pytest.fixture
def sample_ACES_cfg(sample_task_criteria_fp: Path) -> TaskExtractorConfig:
    """A sample ACES configuration: 24h input, 24h gap, label at next ICU discharge or death."""
    return TaskExtractorConfig.load(sample_task_criteria_fp)


@pytest.fixture(autouse=True)
def _setup_doctest_namespace(
    doctest_namespace: dict[str, Any],
    sample_task_criteria_fp: Path,
    sample_ACES_cfg: TaskExtractorConfig,
):
    sample_model = ModelSpec(Path("model"), metadata={"vocabulary": SAMPLE_VOCABULARY})
    doctest_namespace.update(
        {
            "datetime": datetime,
            "timedelta": timedelta,
            "tempfile": tempfile,
            "Path": Path,
            "json": json,
            "patch": patch,
            "pl": pl,
            "DictConfig": DictConfig,
            "normalize": normalize,
            "encode": encode,
            "infer": infer,
            "decode": decode,
            "EncodeOptions": EncodeOptions,
            "DecodeOptions": DecodeOptions,
            "FrameOracle": FrameOracle,
            "TrajectoryQuery": TrajectoryQuery,
            "sample_task_criteria_fp": sample_task_criteria_fp,
            "sample_ACES_cfg": sample_ACES_cfg,
            "sample_model": sample_model,
            "ModelSpec": ModelSpec,
            "TaskExtractorConfig": TaskExtractorConfig,
            "print_ACES": print_ACES,
        }
    )
