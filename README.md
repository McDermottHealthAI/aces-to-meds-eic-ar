# aces-to-meds-eic-ar

[![Python 3.12+](https://img.shields.io/badge/-Python_3.12+-blue?logo=python&logoColor=white)](https://www.python.org/downloads/)
[![PyPI - Version](https://img.shields.io/pypi/v/aces-to-meds-eic-ar)](https://pypi.org/project/aces-to-meds-eic-ar/)
[![Tests](https://github.com/McDermottHealthAI/aces-to-meds-eic-ar/actions/workflows/tests.yaml/badge.svg)](https://github.com/McDermottHealthAI/aces-to-meds-eic-ar/actions/workflows/tests.yaml)
[![Code Quality](https://github.com/McDermottHealthAI/aces-to-meds-eic-ar/actions/workflows/code-quality-main.yaml/badge.svg)](https://github.com/McDermottHealthAI/aces-to-meds-eic-ar/actions/workflows/code-quality-main.yaml)
[![Contributors](https://img.shields.io/github/contributors/McDermottHealthAI/aces-to-meds-eic-ar.svg)](https://github.com/McDermottHealthAI/aces-to-meds-eic-ar/graphs/contributors)
[![Pull Requests](https://img.shields.io/badge/PRs-welcome-brightgreen.svg)](https://github.com/McDermottHealthAI/aces-to-meds-eic-ar/pulls)
[![License](https://img.shields.io/badge/License-MIT-green.svg?labelColor=gray)](LICENSE)

Convert future-only [ACES](https://eventstreamaces.readthedocs.io/) task configurations into
[MEDS-EIC-AR](https://github.com/mmcdermott/MEDS_EIC_AR) zero-shot generation queries, and decode
MEDS-EIC-AR inference outputs into MEDS-style predictions.

This is one of a family of ACES-to-model converters (`aces-to-meds-eic-ar`, `aces-to-motor`, `aces-to-ethos`,
`aces-to-meds-eic-ar`) that share the same input API and rely on
[`aces-relaxations`](https://github.com/McDermottHealthAI/aces-relaxations) to bring an arbitrary
future-only ACES task into each model's reduced query language.

> [!WARNING]
> This package is a scaffold. The model-independent plumbing (index validation, relaxation, output bundle,
> prediction assembly, CLIs) is implemented and tested; the model-specific translation and parsing steps
> raise `NotImplementedError` and are the next thing to build.

## Quick start

This project uses [`uv`](https://docs.astral.sh/uv/) for dependency management. To get set up:

```bash
git clone https://github.com/McDermottHealthAI/aces-to-meds-eic-ar.git
cd aces-to-meds-eic-ar
uv sync
uv run pre-commit install
```

Run the tests:

```bash
uv run pytest -v
```

See [`CONTRIBUTORS.md`](CONTRIBUTORS.md) for the full development guide (build system, testing
conventions, code style, PR workflow).

## The converter API

Every converter in the family exposes the same two operations, as Python functions and as CLIs.

### `encode`: task + model + index → model-specific query bundle

```python
from aces.config import TaskExtractorConfig
import polars as pl
from aces_to_meds_eic_ar import ModelSpec, encode

task_cfg = TaskExtractorConfig.load("task.yaml", "predicates.yaml")
model = ModelSpec.from_dir("/path/to/trained/model")
# The index has subject_id and prediction_time columns, and optionally boolean_value.
index_df = pl.read_parquet("index.parquet")

encoded = encode(
    task_cfg,
    model,
    index_df,
    relaxations={"remove_all_criteria": True, "collapse_temporal_gap_windows": True},
)
encoded.write("/path/to/query_bundle")
```

`encode` validates the index (which may or may not carry `boolean_value` labels), checks the task is
guaranteeably future-only, applies the requested relaxations, and translates the relaxed task into the
model's query language. `EncodedQuery.write` produces a directory containing:

| File               | Contents                                                               |
| ------------------ | ---------------------------------------------------------------------- |
| `index.parquet`    | The validated index rows, in order.                                    |
| `task_tree.txt`    | The relaxed task rendered as a window tree (for humans and for diffs). |
| `metadata.json`    | Model name / directory, relaxations applied, row count, label flag.    |
| model-specific ... | The query payload the model's inference entry point consumes.          |

### `decode`: inference output + index → MEDS predictions

```python
from aces_to_meds_eic_ar import decode

predictions = decode("/path/to/inference/output", index_df, threshold=0.5)
```

`decode` parses the model's raw output into a score per index row and returns the index with
`predicted_boolean_probability` and `predicted_boolean_value` columns appended (the columns expected by
[`meds-evaluation`](https://github.com/kamilest/meds-evaluation)). Every index row must be scored exactly
once.

### CLIs

```bash
ACES_to_MEDS_EIC_AR_encode task.criteria_fp=task.yaml task.predicates_fp=predicates.yaml \
	model_dir=/path/to/model index_fp=index.parquet output_dir=/path/to/query_bundle \
	relaxations.remove_all_criteria=true relaxations.collapse_temporal_gap_windows=true

ACES_to_MEDS_EIC_AR_decode inference_output_fp=/path/to/inference/output \
	index_fp=/path/to/query_bundle/index.parquet output_fp=predictions.parquet
```

Both are [Hydra](https://hydra.cc/) applications; see
[`configs/encode.yaml`](src/aces_to_meds_eic_ar/configs/encode.yaml) and
[`configs/decode.yaml`](src/aces_to_meds_eic_ar/configs/decode.yaml) for every parameter. Parameterized relaxations
take mappings, e.g. `relaxations.simplify_constraints.ever_cutoff=2`.

## Target query language: MEDS-EIC-AR

MEDS-EIC-AR is an "everything-is-code" autoregressive model over MEDS data: numeric values are quantized and
joined with their codes into a single token vocabulary, and the model generates future MEDS events from a
subject's history up to the prediction time (`pt`). Zero-shot inference samples `N` future trajectories and
labels each one against a (relaxed) ACES configuration using
[`MEDS_trajectory_evaluation`](https://github.com/mmcdermott/MEDS_trajectory_evaluation); the prediction is
the fraction of valid, determinable trajectories that are labeled positive. Its reduced query language is
therefore:

```
(relaxed ACES config, generation budget: max tokens / time horizon, n_samples)
```

Translating an ACES task therefore requires:

- The relaxed configuration itself is the query. Relaxations trade labeling fidelity for generation cost:
    `remove_all_criteria` avoids discarding trajectories on post-input criteria, `collapse_temporal_gap_windows`
    shortens the generation needed to resolve the label, and `remove_post_label_windows` drops censoring
    protection windows that would otherwise extend generation.
- The generation budget is derived from the label window: a fixed horizon for temporal ends, or a stopping
    predicate for event-bounded ends.
- Predicates are evaluated on generated MEDS events, so value-based predicates must map onto the quantized
    value-with-code tokens the model can emit, and out-of-vocabulary codes onto approximate in-vocabulary
    forms (planned `aces-relaxations` relaxations).

The model-specific pieces live in three functions, currently stubs:

| Function                                 | Responsibility                                                                 |
| ---------------------------------------- | ------------------------------------------------------------------------------ |
| `encode.to_model_query(task, model)`     | Relaxed ACES config → MEDS-EIC-AR generation config + labeling config payload  |
| `encode.write_payload(payload, out_dir)` | Serialize the payload into the query bundle                                    |
| `decode.parse_inference_output(output)`  | Labeled generated trajectories → one score per `(subject_id, prediction_time)` |

## Repository management

This repository lives within the
[McDermottHealthAI](https://github.com/McDermottHealthAI) GitHub organization, which sets default
issue labels that propagate to new repos. All changes to `main` go through pull requests; see the
"Pull Request Workflow" section of [`CONTRIBUTORS.md`](CONTRIBUTORS.md) for the expected flow.
Versioning follows semantic versioning, managed through `git` tags (e.g., `git tag 0.0.1`) —
`setuptools-scm` reads the tag and stamps the package version automatically.
