"""Convert future-only ACES task configurations into MEDS-EIC-AR queries, and decode inference outputs back.

Every ACES-to-model converter in this family exposes the same API:

  - ``encode(task_cfg, model, index_df, relaxations)`` takes an ACES task, a model, and an index dataframe
    (with or without labels), and produces a model-specific query bundle that can drive inference.
  - ``decode(inference_output, index_df)`` takes the model's inference output and produces MEDS-style
    predictions over the same index.

Both use [`aces-relaxations`](https://github.com/McDermottHealthAI/aces-relaxations) to bring the task into
the model's reduced query language.
"""

from .decode import attach_predictions, decode, parse_inference_output
from .encode import EncodedQuery, encode, to_model_query, write_payload
from .model import MODEL_NAME, ModelSpec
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
    "EncodedQuery",
    "ModelSpec",
    "attach_predictions",
    "decode",
    "encode",
    "has_labels",
    "parse_inference_output",
    "to_model_query",
    "validate_index",
    "write_payload",
]
