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
> This package is a work in progress. The relaxation and trajectory labeling below are implemented and
> tested against hand-built trajectories, but have not yet been run end to end against a real
> `MEICAR_generate_trajectories` output.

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

### `encode`: task + model + index → generation request

```python
from aces.config import TaskExtractorConfig
import polars as pl
from aces_to_meds_eic_ar import ModelSpec, encode

task_cfg = TaskExtractorConfig.load("task.yaml", "predicates.yaml")
# The model directory holds metadata.json (vocabulary) or the tensorized dataset's codes.parquet.
model = ModelSpec.from_dir("/path/to/model")
# The index has subject_id and prediction_time columns, and optionally boolean_value.
index_df = pl.read_parquet("index.parquet")

encoded = encode(task_cfg, model, index_df, n_trajectories=20)
encoded.write("/path/to/bundle")
```

The bundle contains:

| File                        | Contents                                                                                                   |
| --------------------------- | ---------------------------------------------------------------------------------------------------------- |
| `index.parquet`             | The validated index rows, in order.                                                                        |
| `task_labels/index.parquet` | The same rows, as the directory to pass as `datamodule.task_labels_dir` to `MEICAR_generate_trajectories`. |
| `task.yaml`                 | The relaxed, vocabulary-restricted normalized task, as ACES YAML.                                          |
| `vocabulary.parquet`        | The model vocabulary, to sample codes from for predicates that matched nothing.                            |
| `query.json`                | The unmatched predicates, the sampling settings, and the trajectory count.                                 |
| `task_tree.txt`             | The relaxed task rendered as a tree.                                                                       |
| `metadata.json`             | Model directory, row count, label flag, and the list of approximations made.                               |

### `decode`: generated trajectories + index → MEDS predictions

```python
from aces_to_meds_eic_ar import decode

predictions = decode("/path/to/generated_trajectories", index_df, "/path/to/bundle")
```

`decode` finds the trajectory parquets under the generation output directory (one file per trajectory
sample, in `MEDS_trajectory_evaluation`'s `GeneratedTrajectorySchema`), labels each with ACES, and returns
the index with `predicted_boolean_probability`, `predicted_boolean_value`, `n_matching_trajectories`, and
`n_trajectories` appended.

### CLIs

```bash
ACES_to_MEDS_EIC_AR_encode task.criteria_fp=task.yaml task.predicates_fp=predicates.yaml \
	model_dir=/path/to/model index_fp=index.parquet output_dir=/path/to/bundle n_trajectories=20

MEICAR_generate_trajectories datamodule.task_labels_dir=/path/to/bundle/task_labels \
	output_dir=/path/to/generated_trajectories ...

ACES_to_MEDS_EIC_AR_decode trajectories_dir=/path/to/generated_trajectories \
	query_dir=/path/to/bundle output_fp=predictions.parquet
```

## The relaxation

An autoregressive model needs almost no relaxation: generated trajectories are MEDS data, so the task can
be applied to them with ACES itself. Only the vocabulary has to be reconciled.

1. **Generate `k` trajectories** per index row with the model (the bundle records `k`).
2. **Universal normalized form** of the task (assumption-free), anchored at the prediction time, which is
    where a generated trajectory begins.
3. **Restrict predicates to the vocabulary.** Value constraints are resolved onto the quantized value-bin
    codes the model generates (`HR//value_[105.1,107.5)`; bins partly overlapping the constraint are
    included). If a model's trajectories have been back-resolved to raw values, set `quantized_values` to
    false in its metadata and the constraints apply to `numeric_value` instead.
4. **Sample codes for predicates that matched nothing.** Each such predicate is replaced by a code drawn
    uniformly from the vocabulary, `n_code_samples` times per trajectory.
5. **Label with ACES, then aggregate.** On each sample a trajectory either matches the task (every criterion
    holds and every window is realizable) and yields a label, or does not. A trajectory's probability is
    its mean label over the samples on which it matched; the index row's probability is the mean over the
    trajectories that matched on at least one sample. Rows no trajectory ever matched get a null.

Time-delta tokens (`TIMELINE//...`) are dropped before labeling; the prefixes are configurable.

```pycon
>>> from aces_to_meds_eic_ar import relax
>>> relaxed = relax(in_hosp_mortality_cfg, vocabulary=["ADMISSION", "DISCHARGE", "MEDS_DEATH"])
>>> print_ACES(relaxed.task)
trigger; **Prediction Time**
├── (+1 day, 0:00:00) gap.end
│   └── (next discharge_or_death) target.end; **Label: Presence of death**
│       └── (next discharge_or_death) target_bounding_event.end (at least 1 discharge_or_death)
└── (+1 day, 0:00:00) gap_criteria.end (no admission, discharge_or_death)
>>> relaxed.unmatched
()

```

## Repository management

This repository lives within the
[McDermottHealthAI](https://github.com/McDermottHealthAI) GitHub organization, which sets default
issue labels that propagate to new repos. All changes to `main` go through pull requests; see the
"Pull Request Workflow" section of [`CONTRIBUTORS.md`](CONTRIBUTORS.md) for the expected flow.
Versioning follows semantic versioning, managed through `git` tags (e.g., `git tag 0.0.1`) —
`setuptools-scm` reads the tag and stamps the package version automatically.
