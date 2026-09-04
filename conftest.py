"""Test set-up and fixtures code."""

import json
import tempfile
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
import polars as pl
import pytest
from aces.config import (
    DerivedPredicateConfig,
    EventConfig,
    PlainPredicateConfig,
    TaskExtractorConfig,
    WindowConfig,
)
from aces_relaxations import normalize, print_ACES
from omegaconf import DictConfig, OmegaConf

from aces_to_meds_eic_ar.encode import ArQuery
from aces_to_meds_eic_ar.relaxation import relax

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
            "start_inclusive": False,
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


def _hospital_predicates() -> dict[str, PlainPredicateConfig | DerivedPredicateConfig]:
    return {
        "admission": PlainPredicateConfig("ADMISSION"),
        "discharge": PlainPredicateConfig("DISCHARGE"),
        "death": PlainPredicateConfig("MEDS_DEATH"),
        "discharge_or_death": DerivedPredicateConfig("or(discharge, death)"),
    }


@pytest.fixture
def sample_ACES_cfg() -> TaskExtractorConfig:
    """A simple in-ICU mortality configuration: 24h input, 24h gap, label at next discharge or death."""
    return TaskExtractorConfig(
        predicates={
            "icu_admission": PlainPredicateConfig("ICU_ADMISSION"),
            "icu_discharge": PlainPredicateConfig("ICU_DISCHARGE"),
            "death": PlainPredicateConfig(code={"regex": "MEDS_DEATH.*"}),
            "discharge_or_death": DerivedPredicateConfig("or(icu_discharge, death)"),
        },
        trigger=EventConfig("icu_admission"),
        windows={
            "input": WindowConfig(
                "trigger",
                "start + 24h",
                False,
                True,
                index_timestamp="end",
                has={"icu_admission": "(None, 0)", "discharge_or_death": "(None, 0)"},
            ),
            "gap": WindowConfig(
                "input.end",
                "start + 24h",
                False,
                True,
                has={"icu_admission": "(None, 0)", "discharge_or_death": "(None, 0)"},
            ),
            "target": WindowConfig("gap.end", "start -> discharge_or_death", False, True, label="death"),
        },
    )


@pytest.fixture
def in_hosp_mortality_cfg() -> TaskExtractorConfig:
    """In-hospital mortality prediction with a sufficient-history requirement and a 24h gap window."""
    return TaskExtractorConfig(
        predicates=_hospital_predicates(),
        trigger=EventConfig("admission"),
        windows={
            "sufficient_history": WindowConfig(None, "trigger", True, False, has={"_ANY_EVENT": "(5, None)"}),
            "input": WindowConfig(
                "trigger",
                "start + 24h",
                False,
                True,
                index_timestamp="end",
                has={"admission": "(None, 0)", "discharge_or_death": "(None, 0)"},
            ),
            "gap": WindowConfig(
                "input.end",
                "start + 24h",
                False,
                True,
                has={"admission": "(None, 0)", "discharge_or_death": "(None, 0)"},
            ),
            "target": WindowConfig("gap.end", "start -> discharge_or_death", False, True, label="death"),
        },
    )


@pytest.fixture
def post_discharge_mortality_cfg() -> TaskExtractorConfig:
    """30-day post-discharge mortality prediction from the first 24h of an admission."""
    return TaskExtractorConfig(
        predicates=_hospital_predicates(),
        trigger=EventConfig("admission"),
        windows={
            "sufficient_history": WindowConfig(None, "trigger", True, False, has={"_ANY_EVENT": "(5, None)"}),
            "input": WindowConfig(
                "trigger",
                "start + 24h",
                False,
                True,
                index_timestamp="end",
                has={"admission": "(None, 0)", "discharge_or_death": "(None, 0)"},
            ),
            "post_input": WindowConfig(
                "input.end",
                "start + 1d",
                False,
                True,
                has={"admission": "(None, 0)", "discharge_or_death": "(None, 0)"},
            ),
            "hospitalization": WindowConfig(
                "input.end", "start -> discharge", False, True, has={"death": "(None, 0)"}
            ),
            "gap": WindowConfig(
                "hospitalization.end",
                "start + 1d",
                False,
                True,
                has={"admission": "(None, 0)", "death": "(None, 0)"},
            ),
            "target": WindowConfig("gap.end", "start + 29d", False, True, label="death"),
        },
    )


@pytest.fixture
def readmission_cfg() -> TaskExtractorConfig:
    """30-day readmission prediction at discharge, with a post-target censoring protection window."""
    return TaskExtractorConfig(
        predicates=_hospital_predicates(),
        trigger=EventConfig("discharge"),
        windows={
            "sufficient_history": WindowConfig(
                None, "hospitalization.start", True, False, has={"_ANY_EVENT": "(5, None)"}
            ),
            "hospitalization": WindowConfig(
                "end <- admission",
                "trigger",
                True,
                True,
                has={"_ANY_EVENT": "(10, None)"},
                index_timestamp="end",
            ),
            "gap": WindowConfig(
                "hospitalization.end",
                "start + 1d",
                False,
                True,
                has={"admission": "(None, 0)", "death": "(None, 0)"},
            ),
            "target": WindowConfig("gap.end", "start + 29d", False, True, label="admission"),
            "censoring_protection": WindowConfig(
                "target.end", None, True, True, has={"_ANY_EVENT": "(1, None)"}
            ),
        },
    )


@pytest.fixture
def two_stage_cfg() -> TaskExtractorConfig:
    """A two-stage infusion task: predict an adverse event during the second infusion stage."""
    return TaskExtractorConfig(
        predicates={
            "infusion_start": PlainPredicateConfig("INFUSION//START"),
            "infusion_end": PlainPredicateConfig("INFUSION//END"),
            "drug_given": PlainPredicateConfig("special_drug"),
            "adverse_event": PlainPredicateConfig("special_adverse_event"),
        },
        trigger=EventConfig("drug_given"),
        windows={
            "1st_infusion": WindowConfig(
                "trigger",
                "start -> infusion_end",
                True,
                True,
                has={"adverse_event": "(None, 0)"},
                index_timestamp="start",
            ),
            "2nd_infusion": WindowConfig(
                "1st_infusion.end -> infusion_start",
                "start -> infusion_end",
                True,
                True,
                label="adverse_event",
            ),
        },
    )


@pytest.fixture(autouse=True)
def _setup_doctest_namespace(
    doctest_namespace: dict[str, Any],
    sample_task_criteria_fp: Path,
    sample_ACES_cfg: TaskExtractorConfig,
    in_hosp_mortality_cfg: TaskExtractorConfig,
    post_discharge_mortality_cfg: TaskExtractorConfig,
    readmission_cfg: TaskExtractorConfig,
    two_stage_cfg: TaskExtractorConfig,
):
    doctest_namespace.update(
        {
            "datetime": datetime,
            "timedelta": timedelta,
            "tempfile": tempfile,
            "Path": Path,
            "json": json,
            "patch": patch,
            "np": np,
            "pl": pl,
            "DictConfig": DictConfig,
            "normalize": normalize,
            "relax": relax,
            "ArQuery": ArQuery,
            "print_ACES": print_ACES,
            "sample_task_criteria_fp": sample_task_criteria_fp,
            "sample_ACES_cfg": sample_ACES_cfg,
            "in_hosp_mortality_cfg": in_hosp_mortality_cfg,
            "post_discharge_mortality_cfg": post_discharge_mortality_cfg,
            "readmission_cfg": readmission_cfg,
            "two_stage_cfg": two_stage_cfg,
        }
    )
