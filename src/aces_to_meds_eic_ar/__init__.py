"""Convert future-only ACES tasks into MEDS-EIC-AR generation requests, and label the trajectories back.

Every ACES-to-model converter in this family exposes the same API:

  - ``encode(task_cfg, model, index_df)`` takes an ACES task, a model, and an index dataframe (with or
    without labels), and produces a model-specific query bundle that can drive inference.
  - ``decode(inference_output, index_df, query)`` takes the model's inference output and produces
    MEDS-style predictions over the same index.

For MEDS-EIC-AR the bundle is a generation request (the index as a task labels directory) plus the relaxed,
vocabulary-restricted normalized task; ``decode`` labels each generated trajectory with ACES and aggregates.
"""

from .config_io import read_task_config, task_config_to_dict, write_task_config
from .decode import decode, label_trajectory, parse_inference_output, trajectory_files
from .encode import ArQuery, EncodedQuery, encode, to_model_query
from .model import MODEL_NAME, ModelSpec
from .relaxation import ArTask, relax
from .schema import (
    BOOLEAN_VALUE,
    INDEX_COLUMNS,
    PREDICTED_BOOLEAN_PROBABILITY,
    PREDICTED_BOOLEAN_VALUE,
    PREDICTION_TIME,
    SUBJECT_ID,
    has_labels,
    validate_index,
)

__all__ = [
    "BOOLEAN_VALUE",
    "INDEX_COLUMNS",
    "MODEL_NAME",
    "PREDICTED_BOOLEAN_PROBABILITY",
    "PREDICTED_BOOLEAN_VALUE",
    "PREDICTION_TIME",
    "SUBJECT_ID",
    "ArQuery",
    "ArTask",
    "EncodedQuery",
    "ModelSpec",
    "decode",
    "encode",
    "has_labels",
    "label_trajectory",
    "parse_inference_output",
    "read_task_config",
    "relax",
    "task_config_to_dict",
    "to_model_query",
    "trajectory_files",
    "validate_index",
    "write_task_config",
]
