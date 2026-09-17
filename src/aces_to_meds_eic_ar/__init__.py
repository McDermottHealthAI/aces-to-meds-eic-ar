"""Convert future-only ACES task configurations into MEDS-EIC-AR queries, and decode inference outputs back.

Every ACES-to-model converter in this family exposes the same three steps:

- ``encode(task_cfg, model)`` reads an ACES task into an *evaluable query*: for a trajectory model, the
  expectation of the task's label over sampled futures, with the model's vocabulary applied to the task's
  predicates (:mod:`aces_to_meds_eic_ar.expression`), together with the assumptions under which that
  expectation is the task's answer and every note about the reading (:mod:`aces_to_meds_eic_ar.native`).
- ``infer(encoded, index_df)`` turns the query and an index into the model's generation inputs (a bundle
  directory); sampling the trajectories is the model environment's job.
- ``decode(query, outputs)`` evaluates the query against the sampled trajectories, and ``decode_bundle`` does
  so for a bundle directory, returning ``meds-evaluation``-style predictions.
"""

from .decode import attach_predictions, decode, decode_bundle, score, score_bundle
from .encode import EncodedTask, Query, encode
from .expression import (
    COUNT_COLUMNS,
    N_DETERMINABLE,
    N_POSITIVE,
    N_TRAJECTORIES,
    N_VALID,
    QUERY_FILENAME,
    TRAJECTORIES_DIRNAME,
    BundleOracle,
    DecodeOptions,
    FrameOracle,
    MarginalDraw,
    Oracle,
    TrajectoryQuery,
    evaluate,
)
from .infer import (
    INDEX_FILENAME,
    REQUEST_FILENAME,
    TASKS_DIRNAME,
    VOCABULARY_FILENAME,
    InferenceRequest,
    infer,
    infer_tasks,
    write_inference_command,
)
from .labeler import config_from_dict, config_to_dict, label_replicates
from .model import MODEL_NAME, ModelSpec
from .multi import read_inference_stats, task_costs
from .native import (
    Analysis,
    Assumption,
    EncodeOptions,
    analyze,
    generation_horizon_days,
    is_natively_expressible,
    referenced_predicates,
    required_assumptions,
)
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
from .vocabulary import (
    MARGINAL_CODE,
    matching_codes,
    quantized_codes,
    quantized_value_codes,
    restrict_to_vocabulary,
    vocabulary_matches,
)

__all__ = [
    "BOOLEAN_VALUE",
    "COUNT_COLUMNS",
    "INDEX_COLUMNS",
    "INDEX_FILENAME",
    "MARGINAL_CODE",
    "MODEL_NAME",
    "N_DETERMINABLE",
    "N_POSITIVE",
    "N_TRAJECTORIES",
    "N_VALID",
    "PREDICTED_BOOLEAN_PROBABILITY",
    "PREDICTED_BOOLEAN_VALUE",
    "PREDICTION_TIME",
    "QUERY_FILENAME",
    "REQUEST_FILENAME",
    "SUBJECT_ID",
    "TASKS_DIRNAME",
    "TRAJECTORIES_DIRNAME",
    "VOCABULARY_FILENAME",
    "Analysis",
    "Assumption",
    "BundleOracle",
    "DecodeOptions",
    "EncodeOptions",
    "EncodedTask",
    "FrameOracle",
    "InferenceRequest",
    "MarginalDraw",
    "ModelSpec",
    "Oracle",
    "Query",
    "TrajectoryQuery",
    "analyze",
    "attach_predictions",
    "config_from_dict",
    "config_to_dict",
    "decode",
    "decode_bundle",
    "encode",
    "evaluate",
    "generation_horizon_days",
    "has_labels",
    "infer",
    "infer_tasks",
    "is_natively_expressible",
    "label_replicates",
    "matching_codes",
    "quantized_codes",
    "quantized_value_codes",
    "read_inference_stats",
    "referenced_predicates",
    "required_assumptions",
    "restrict_to_vocabulary",
    "score",
    "score_bundle",
    "task_costs",
    "validate_index",
    "vocabulary_matches",
    "write_inference_command",
]
