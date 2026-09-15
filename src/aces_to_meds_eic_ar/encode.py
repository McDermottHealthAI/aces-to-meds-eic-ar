"""Encode a future-only ACES task over an index into a MEDS-EIC-AR generation bundle.

Autoregressive generative models answer ACES tasks by *sampling futures and labeling them*, so almost
none of the original task has to be given up: conditions are kept (trajectories failing them are
rejected at decode time) and window structure is kept (the labeler evaluates it literally on each
sampled trajectory). The only reductions are the ones tokenization forces:

1. ``restrict_to_vocabulary`` (when the model declares a vocabulary): predicates are rewritten into
   the codes the model can emit; value-constrained predicates map onto the quantized value-bin codes
   of everything-is-code tokenizations (``HR//value_[100.0,120.0)``); a predicate matching nothing is
   *kept* by default — the model can never emit it, so on generated futures it behaves as a
   never-occurring predicate (a real, stated semantics rather than a dropped one).
2. ``strip_to_future_windows``: the task is re-rooted at the prediction time and pruned to the
   windows after it — *every* window after it, including criteria on branches off the label's path
   (pre-prediction-time cohort selection already happened when the index was extracted).

The bundle carries a verbatim copy of the original task configuration; the decode step re-derives the
(deterministic) relaxed form rather than round-tripping a serialized config.
"""

import copy
import json
import shutil
from collections.abc import Mapping
from contextlib import redirect_stdout
from dataclasses import dataclass, field
from io import StringIO
from pathlib import Path
from typing import Any

import polars as pl
from aces.config import TaskExtractorConfig
from aces_relaxations import (
    RelaxedTaskConfig,
    WindowNode,
    prediction_time_node,
    print_ACES,
    remove_post_label_windows,
    restrict_to_vocabulary,
    validate_future_only,
    vocabulary_matches,
)

from .model import MODEL_NAME, ModelSpec
from .query import CRITERIA_FILENAME, ARQuery
from .schema import has_labels, validate_index

INDEX_FILENAME = "index.parquet"
TASK_TREE_FILENAME = "task_tree.txt"
METADATA_FILENAME = "metadata.json"
REPORT_FILENAME = "relaxation_report.md"
INFERENCE_COMMAND_FILENAME = "inference_command.sh"


@dataclass
class EncodeOptions:
    """Options for the encode step.

    Attributes:
        n_samples: Trajectories to sample per index row (advisory to the runner).
        marginal_draws: Code substitutions per trajectory sample for marginal (OOV) predicates —
            labeling-time only, so far cheaper than extra trajectories for the same variance.
        event_bound_budget_days: Days budgeted per event-bounded hop when deriving the advisory
            generation horizon.
        unmatched: Out-of-vocabulary predicate policy: ``"marginal"`` (default; the predicate is
            assumed IID with the vocabulary — an independent process distributed as a uniformly drawn
            in-vocabulary code — and at decode time each trajectory sample is labeled with a drawn
            code's events taken from an independent sample of the same row, marginalizing by Monte
            Carlo), ``"keep"`` (the predicate can never match generated events), or ``"error"``.
        quantized_values: Whether to map value-constrained predicates onto quantized value-bin codes.
        remove_post_label_windows: Whether to drop windows after the label (shortens the needed
            generation at the cost of censoring-protection semantics).
    """

    n_samples: int = 16
    marginal_draws: int = 8
    event_bound_budget_days: float = 30.0
    unmatched: str = "marginal"
    quantized_values: bool = True
    remove_post_label_windows: bool = False


def strip_to_future_windows(task_cfg: TaskExtractorConfig) -> RelaxedTaskConfig:
    """Re-roots the configuration at the prediction time and keeps every window after it.

    Unlike ``aces_relaxations.strip_to_relevant_windows``, which also drops windows off the path from the
    prediction time to the label, this keeps criteria on sibling branches: they are cohort criteria a
    sampled future can fail, and trajectories are rejected on them. Only what precedes the prediction time
    (cohort selection the index already applied) is dropped.

    Examples:
        >>> from aces.config import EventConfig, PlainPredicateConfig, WindowConfig
        >>> cfg = TaskExtractorConfig(
        ...     predicates={"adm": PlainPredicateConfig("A"), "icu": PlainPredicateConfig("I"),
        ...                 "death": PlainPredicateConfig("D")},
        ...     trigger=EventConfig("adm"),
        ...     windows={
        ...         "input": WindowConfig("trigger", "start + 1h", True, True, index_timestamp="end",
        ...                               has={"icu": "(None, 0)"}),
        ...         "no_icu": WindowConfig("input.end", "start + 3d", False, True, has={"icu": "(None, 0)"}),
        ...         "target": WindowConfig("input.end", "start + 30d", False, True, label="death"),
        ...     },
        ... )
        >>> print_ACES(strip_to_future_windows(cfg))
        input.end; **Prediction Time**
        ├── (+3 days, 0:00:00) no_icu.end (no icu)
        └── (+30 days, 0:00:00) target.end; **Label: Presence of death**
    """
    pt_window_name = task_cfg.index_timestamp_window
    pt_window = WindowNode(pt_window_name, task_cfg.windows[pt_window_name].index_timestamp)
    new_root = prediction_time_node(task_cfg)

    relaxed = RelaxedTaskConfig(
        predicates=copy.deepcopy(task_cfg.predicates),
        windows=copy.deepcopy(task_cfg.windows),
        trigger=copy.deepcopy(task_cfg.trigger),
        label_window=copy.deepcopy(task_cfg.label_window),
        index_timestamp_window=copy.deepcopy(task_cfg.index_timestamp_window),
    )
    root = relaxed.window_nodes[new_root.node_name]
    root.name = pt_window.node_name
    root.endpoint_expr = None
    root.constraints = {}
    if pt_window.root == "end":
        relaxed.windows[pt_window_name].has = {}
    relaxed.window_tree = root

    allowed = set(root.descendants) | {root}
    relaxed.window_nodes = {v.node_name: v for v in relaxed.window_nodes.values() if v in allowed}
    for node in relaxed.window_nodes.values():
        node.parent = node.parent if node.parent in allowed else None
        node.children = [n for n in node.children if n in allowed]
    return relaxed


def to_model_query(
    task_cfg: TaskExtractorConfig, model: ModelSpec, options: EncodeOptions | None = None
) -> tuple[ARQuery, RelaxedTaskConfig]:
    """Translates a future-only ACES configuration into a generation query + relaxed labeler config.

    Args:
        task_cfg: The (raw) ACES task configuration. It is not modified.
        model: The model the query is being encoded for; its ``vocabulary`` (when declared) restricts
            the predicates to emittable codes.
        options: Encode options.

    Returns:
        The generation query payload and the relaxed configuration trajectories are labeled with.

    Examples:
        >>> query, relaxed = to_model_query(sample_ACES_cfg, sample_model)
        >>> query.horizon_days
        31.0
        >>> print_ACES(relaxed)
        input.end; **Prediction Time**
        └── (+1 day, 0:00:00) gap.end (no icu_admission, discharge_or_death)
            └── (next discharge_or_death) target.end; **Label: Presence of death**
        >>> for note in query.notes:
        ...     print(f"- {note}")
        - conditions are KEPT: trajectories failing a criterion are rejected at decode time rather
          than the criterion being dropped
        - event-bounded hop(s) budgeted at 30.0 days each in the advisory generation horizon

    An out-of-vocabulary predicate is kept and noted:

        >>> restricted = ModelSpec(Path("."), metadata={"vocabulary": ["ICU_ADMISSION", "ICU_DISCHARGE"]})
        >>> query, relaxed = to_model_query(sample_ACES_cfg, restricted)
        >>> [n for n in query.notes if "death" in n]
        ["vocabulary: predicate 'death' matches no emittable code; assumed IID with the vocabulary —
          each trajectory sample is labeled with the events of an independently drawn in-vocabulary
          code, taken from an independent sample of the same row, standing in for it (marginalized by
          Monte Carlo)"]
    """
    options = options or EncodeOptions()
    validate_future_only(task_cfg)
    task_cfg = copy.deepcopy(task_cfg)
    notes: list[str] = [
        "conditions are KEPT: trajectories failing a criterion are rejected at decode time rather "
        "than the criterion being dropped"
    ]

    if model.vocabulary is not None:
        matches = vocabulary_matches(task_cfg, model.vocabulary)
        task_cfg = restrict_to_vocabulary(
            task_cfg,
            model.vocabulary,
            unmatched=options.unmatched,
            quantized_values=options.quantized_values,
        )
        for name, codes in sorted(matches.items()):
            if not codes and options.unmatched == "marginal":
                notes.append(
                    f"vocabulary: predicate '{name}' matches no emittable code; assumed IID with the "
                    "vocabulary — each trajectory sample is labeled with the events of an independently "
                    "drawn in-vocabulary code, taken from an independent sample of the same row, standing "
                    "in for it (marginalized by Monte Carlo)"
                )
            elif not codes and options.unmatched == "keep":
                notes.append(
                    f"vocabulary: predicate '{name}' matches no emittable code; on generated "
                    "trajectories it can never occur (labels behave as if the event never happens)"
                )
        if options.quantized_values:
            for name, pred in task_cfg.plain_predicates.items():
                if isinstance(pred.code, dict) and "any" in pred.code and "value_[" in str(pred.code):
                    notes.append(
                        f"value quantization: predicate '{name}' resolved onto quantized value-bin "
                        "codes (bins partially overlapping the constraint are included — a weakening)"
                    )

    relaxed = strip_to_future_windows(task_cfg)
    if options.remove_post_label_windows:
        relaxed = remove_post_label_windows(relaxed)
        notes.append("post-label windows removed (shortens generation; censoring protection is lost)")

    from .query import generation_horizon_days

    horizon = generation_horizon_days(relaxed, options.event_bound_budget_days)
    if horizon is None:
        notes.append(
            "a window reaches the end of the record: the generation horizon is unbounded (the runner's "
            "own budget applies); trajectories ending early yield undeterminable labels"
        )
    else:
        has_event_bound = any(
            getattr(n, "endpoint_expr", None) is not None
            and not hasattr(getattr(n, "endpoint_expr", None), "window_size")
            for n in relaxed.window_nodes.values()
        )
        if has_event_bound:
            notes.append(
                f"event-bounded hop(s) budgeted at {options.event_bound_budget_days} days each in the "
                "advisory generation horizon"
            )

    query = ARQuery(
        n_samples=options.n_samples,
        horizon_days=horizon,
        marginal_draws=options.marginal_draws,
        unmatched=options.unmatched,
        quantized_values=options.quantized_values,
        remove_post_label_windows=options.remove_post_label_windows,
        notes=notes,
    )
    return query, relaxed


def write_payload(
    payload: ARQuery,
    output_dir: str | Path,
    model: ModelSpec | None = None,
    criteria_fp: str | Path | None = None,
) -> None:
    """Writes the query payload, the bundled task copy, and the rendered inference command."""
    output_dir = Path(output_dir)
    payload.write(output_dir)
    if criteria_fp is not None:
        shutil.copyfile(criteria_fp, output_dir / CRITERIA_FILENAME)
    template = (model.metadata if model else {}).get("inference_command_template")
    if template:
        cmd = template.replace("{bundle_dir}", str(output_dir)).replace("{model_dir}", str(model.model_dir))
        fp = output_dir / INFERENCE_COMMAND_FILENAME
        fp.write_text("#!/usr/bin/env bash\n# Sample trajectories for this bundle:\n" + cmd + "\n")


@dataclass
class EncodedQuery:
    """Everything needed to drive trajectory generation for one task over one index.

    Attributes:
        task: The relaxed configuration trajectories will be labeled with.
        index: The validated index dataframe (with labels, if provided).
        model: The model the query was encoded for.
        payload: The generation query payload.
        criteria_fp: The original task criteria file, copied verbatim into the bundle.
    """

    task: RelaxedTaskConfig
    index: pl.DataFrame
    model: ModelSpec
    payload: ARQuery
    criteria_fp: Path | None = None
    options: EncodeOptions = field(default_factory=EncodeOptions)

    @property
    def task_tree(self) -> str:
        """The relaxed task configuration rendered as a tree."""
        strio = StringIO()
        with redirect_stdout(strio):
            print_ACES(self.task)
        return strio.getvalue()

    @property
    def report(self) -> str:
        """A human-readable record of the reduction and its consequences."""
        lines = [
            f"# {MODEL_NAME} relaxation report",
            "",
            "Decoded quantity: **fraction of valid, determinable sampled trajectories labeled "
            "positive by the relaxed configuration below** (conditions kept; failing trajectories "
            "rejected).",
            "",
            "Relaxed task (trajectories are labeled with exactly this):",
            "",
            "```",
            self.task_tree.rstrip(),
            "```",
            "",
            f"Generation: {self.payload.n_samples} trajectories/row, advisory horizon "
            f"{self.payload.horizon_days} days.",
            "",
            "Reductions and consequences:",
            "",
        ]
        lines.extend(f"- {note}" for note in self.payload.notes)
        return "\n".join(lines) + "\n"

    def write(self, output_dir: str | Path) -> Path:
        """Writes the index, task copy, tree, metadata, report, and query payload into ``output_dir``."""
        if self.criteria_fp is None:
            raise ValueError(
                "Writing a bundle requires criteria_fp (the original task criteria file): decode "
                "re-derives the relaxed configuration from the bundled copy."
            )
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        self.index.write_parquet(output_dir / INDEX_FILENAME)
        (output_dir / TASK_TREE_FILENAME).write_text(self.task_tree)
        (output_dir / REPORT_FILENAME).write_text(self.report)
        metadata = {
            "model": MODEL_NAME,
            "model_dir": str(self.model.model_dir),
            "n_index_rows": len(self.index),
            "has_labels": has_labels(self.index),
            "n_samples": self.payload.n_samples,
            "horizon_days": self.payload.horizon_days,
        }
        (output_dir / METADATA_FILENAME).write_text(json.dumps(metadata, indent=2))

        if self.model.vocabulary is not None:
            (output_dir / "vocabulary.json").write_text(json.dumps(sorted(self.model.vocabulary)))
        write_payload(self.payload, output_dir, self.model, self.criteria_fp)
        return output_dir


def encode(
    task_cfg: TaskExtractorConfig,
    model: ModelSpec,
    index_df: pl.DataFrame,
    options: EncodeOptions | Mapping[str, Any] | None = None,
    criteria_fp: str | Path | None = None,
) -> EncodedQuery:
    """Encodes a future-only ACES task over an index into a generation bundle.

    Args:
        task_cfg: The (raw) ACES task configuration. It must be guaranteeably future-only.
        model: The model to encode for.
        index_df: The ``(subject_id, prediction_time[, boolean_value])`` rows to generate from.
        options: Encode options (an :class:`EncodeOptions` or a mapping of its fields).
        criteria_fp: The task criteria file, copied into the bundle so decode can re-derive the
            relaxed configuration. Required for a bundle that will actually be decoded.

    Returns:
        The encoded query.

    Examples:
        >>> index = pl.DataFrame({"subject_id": [1], "prediction_time": [datetime(2020, 1, 1)]})
        >>> encoded = encode(sample_ACES_cfg, sample_model, index, criteria_fp=sample_task_criteria_fp)
        >>> encoded.payload.horizon_days
        31.0
        >>> with tempfile.TemporaryDirectory() as tmp:
        ...     out = encoded.write(tmp)
        ...     print_directory(out)
        ├── index.parquet
        ├── metadata.json
        ├── query.json
        ├── relaxation_report.md
        ├── task_criteria.yaml
        ├── task_tree.txt
        └── vocabulary.json
    """
    if options is None:
        options = EncodeOptions()
    elif not isinstance(options, EncodeOptions):
        options = EncodeOptions(**dict(options))

    index_df = validate_index(index_df)
    payload, relaxed = to_model_query(task_cfg, model, options)
    return EncodedQuery(
        relaxed,
        index_df,
        model,
        payload,
        criteria_fp=Path(criteria_fp) if criteria_fp else None,
        options=options,
    )
