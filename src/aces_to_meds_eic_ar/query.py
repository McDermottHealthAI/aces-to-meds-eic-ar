"""The MEDS-EIC-AR query payload: what `encode` writes and `decode` re-derives.

For an autoregressive generative model the *relaxed ACES configuration itself is the query*: sampled future
trajectories are labeled against it, conditions included (trajectories failing a criterion are rejected rather
than the criterion being dropped). The only reductions the encode step applies are the ones tokenization
forces — rewriting predicates into the model's emittable vocabulary, including quantized value-bin codes for
value-constrained predicates — plus pruning to the future of the prediction time. The payload therefore
records the *options* of that deterministic reduction and its provenance notes; the decode step re-derives the
relaxed configuration from the bundled copy of the original task rather than round-tripping a serialized
config.
"""

import json
from dataclasses import dataclass, field
from datetime import timedelta
from pathlib import Path
from typing import Any

from aces.config import TaskExtractorConfig
from aces.types import TemporalWindowBounds
from aces_relaxations import RelaxedTaskConfig

QUERY_FILENAME = "query.json"
CRITERIA_FILENAME = "task_criteria.yaml"
PREDICATES_FILENAME = "task_predicates.yaml"


def generation_horizon_days(task_cfg: RelaxedTaskConfig, event_bound_budget_days: float) -> float | None:
    """An advisory generation horizon: how much future time can matter to any window of the task.

    Walks every root-to-leaf path of the (re-rooted) window tree, summing temporal offsets; an
    event-bounded hop contributes ``event_bound_budget_days`` (the event may take that long to occur —
    a budget, not a bound), and a record-end hop makes the horizon unbounded (``None``).

    Args:
        task_cfg: A relaxed (future-only, re-rooted) configuration.
        event_bound_budget_days: Days budgeted per event-bounded hop.

    Returns:
        The maximum path-summed days, or ``None`` when any path reaches the end of the record.

    Examples:
        >>> from aces_relaxations import strip_to_relevant_windows
        >>> generation_horizon_days(strip_to_relevant_windows(sample_ACES_cfg), 30.0)
        31.0
    """
    root = task_cfg.window_tree

    def walk(node) -> float | None:
        best: float | None = 0.0
        for child in node.children:
            bound = getattr(child, "endpoint_expr", None)
            if isinstance(bound, TemporalWindowBounds):
                # a look-back hop reaches no further into the future than its anchor
                step = max(bound.window_size / timedelta(days=1), 0.0)
            elif bound is None:
                step = 0.0
            elif getattr(bound, "end_event", "").lstrip("-").startswith("_RECORD"):
                return None
            else:
                step = event_bound_budget_days
            sub = walk(child)
            if sub is None:
                return None
            best = max(best if best is not None else 0.0, step + sub)
        return best

    return walk(root)


@dataclass
class ARQuery:
    """Everything the runner and decode step need beyond the bundled task configuration.

    Attributes:
        n_samples: How many future trajectories to sample per index row (advisory to the runner; the
            decode step uses however many are present).
        horizon_days: Advisory generation budget in days (``None`` = unbounded / to record end).
        unmatched: The out-of-vocabulary predicate policy used at encode time (``"keep"`` means such
            predicates can never match generated events and behave as never-occurring).
        quantized_values: Whether value-constrained predicates were mapped onto quantized value-bin
            codes.
        remove_post_label_windows: Whether post-label windows were dropped at encode time.
        marginal_draws: Code substitutions per trajectory sample for marginal predicates (trajectory
            sampling dominates cost, so extra draws cheaply shrink the code-draw variance component).
        notes: Human-readable records of every reduction and its consequences.

    Examples:
        >>> q = ARQuery(n_samples=8, horizon_days=31.0, notes=["example"])
        >>> with tempfile.TemporaryDirectory() as tmp:
        ...     _ = q.write(tmp)
        ...     q2 = ARQuery.read(tmp)
        >>> (q2.n_samples, q2.horizon_days, q2.notes)
        (8, 31.0, ['example'])
    """

    n_samples: int = 16
    horizon_days: float | None = None
    marginal_draws: int = 8
    unmatched: str = "keep"
    quantized_values: bool = True
    remove_post_label_windows: bool = False
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """A JSON-serializable representation."""
        return {
            "n_samples": self.n_samples,
            "horizon_days": self.horizon_days,
            "marginal_draws": self.marginal_draws,
            "unmatched": self.unmatched,
            "quantized_values": self.quantized_values,
            "remove_post_label_windows": self.remove_post_label_windows,
            "notes": self.notes,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "ARQuery":
        """The inverse of ``to_dict``."""
        return cls(**d)

    def write(self, output_dir: str | Path) -> Path:
        """Writes ``query.json`` into ``output_dir`` and returns the file path."""
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        fp = output_dir / QUERY_FILENAME
        fp.write_text(json.dumps(self.to_dict(), indent=2))
        return fp

    @classmethod
    def read(cls, path: str | Path) -> "ARQuery":
        """Reads a query from ``query.json`` (or a directory containing it)."""
        path = Path(path)
        if path.is_dir():
            path = path / QUERY_FILENAME
        return cls.from_dict(json.loads(path.read_text()))


def load_bundled_task(bundle_or_task_dir: str | Path) -> TaskExtractorConfig:
    """Loads the original task configuration copied into a bundle at encode time."""
    d = Path(bundle_or_task_dir)
    predicates_fp = d / PREDICATES_FILENAME
    return TaskExtractorConfig.load(d / CRITERIA_FILENAME, predicates_fp if predicates_fp.is_file() else None)
