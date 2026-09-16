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

## The three-step workflow

```text
encode (this package)  ->  trajectory generation (the model's environment)  ->  decode (this package)
```

### 1. `encode`: task(s) + model + index → generation bundle

```python
from aces.config import TaskExtractorConfig
import polars as pl
from aces_to_meds_eic_ar import ModelSpec, encode

task_cfg = TaskExtractorConfig.load("task.yaml")
model = ModelSpec.from_dir("/path/to/trained/model")
index_df = pl.read_parquet("index.parquet")
# columns: subject_id, prediction_time[, boolean_value]

encoded = encode(task_cfg, model, index_df, criteria_fp="task.yaml")
encoded.write("/path/to/bundle")
```

Because an autoregressive model answers by *sampling futures and labeling them*, almost nothing of
the task is given up: **conditions are kept** — trajectories violating an inclusion/exclusion
criterion are rejected at decode time — and the window structure is evaluated literally on each
sampled trajectory. The only reductions are the ones tokenization forces:

- predicates are rewritten into the codes the model can emit (`restrict_to_vocabulary`), with
    value-constrained predicates mapped onto quantized value-bin codes
    (`HR//value_[100.0,120.0)`-style, via `aces-relaxations`' `quantized_value_codes`);
- a predicate matching no emittable code is, by default, assumed **IID with the vocabulary** (the
    same marginal assumption the MOTOR converter uses): an *independent* process distributed as a
    uniformly drawn vocabulary code. At decode time each trajectory sample is labeled under
    `marginal_draws` independent code draws; for each draw, the drawn code's events are taken from an
    **independent sample of the same row** (another trajectory file), relabeled with a sentinel code and
    spliced into the sample being labeled, and the predicate is pointed at that sentinel. Taking the
    events from another sample is what makes the predicate independent of the sample's own events;
    substituting the sample's own events of the drawn code would tie the predicate to that code's
    occurrences ("`C` before the first `X`" would be certain whenever `X` drew `C`), which the property
    test in `tests/test_trajectory_alignment.py` catches. Only predicates the windows use (criteria,
    labels, bounding events) count as marginal; an out-of-vocabulary trigger plays no part after the
    prediction time and turns on no draws. Because trajectory sampling dominates cost, extra code
    draws are near-free variance reduction: `Var = between/N + within/(N*K)`, and for marginal
    predicates over heterogeneous vocabularies the within (code-draw) term dominates — measured at
    99.9% for a 1,000-code log-spread vocabulary, where K=32 draws cut variance x32.8 (the equivalent
    of x33 more trajectories, paid in CPU labeling only; returns diminish once K approaches
    within/between). `unmatched: keep` retains the older never-occurs reading, and `error` refuses;
- the task is pruned to the future of the prediction time (`strip_to_future_windows`: *every*
    window after it is kept, including criteria on branches off the label's path, since a sampled
    future can fail them), and an *advisory generation horizon* is derived from the window structure
    (temporal extents summed; event-bounded hops budgeted; record-end windows unbounded).

**Multi-task bundles** (`encode_tasks`, or the CLI's `tasks_fp=`) share ONE generation pass across
many tasks over the same dataset: the bundle's `index.parquet` is the union of every task's unique
`(subject_id, prediction_time)` rows and `request.json` the shared generation request (max horizon
and n_samples); each task keeps its own sub-bundle under `tasks/<name>/` and labels the same shared
trajectories with its own configuration.

### 2. Trajectory generation: bundle → `trajectories/`

Generation is owned by the model's environment. Any runner satisfying the contract works: read
`index.parquet` (+ `request.json`), sample `n_samples` futures per row, and fill the bundle's
`trajectories/` directory with one parquet per trajectory index (`0.parquet`, `1.parquet`, ...),
each holding every row's sampled future as MEDS-like events:

| column            | meaning                                        |
| ----------------- | ---------------------------------------------- |
| `subject_id`      | Row identity (paired with `prediction_time`).  |
| `prediction_time` | The row's prediction time.                     |
| `time`            | Event timestamp (after the prediction time).   |
| `code`            | Emitted code (value-quantized codes included). |
| `numeric_value`   | Optional numeric value.                        |

The runner also records `inference_stats.json` — `gpu_seconds` (wall time of the generation process
times the GPUs it occupied: a parallelism-invariant cost), `n_rows_scored`, and derived per-row
figures. [`scripts/meicar_run_bundle.py`](scripts/meicar_run_bundle.py) is a reference runner
driving [`MEDS_EIC_AR`](https://github.com/mmcdermott/MEDS_EIC_AR)'s `MEICAR_generate_trajectories`.

### 3. `decode`: bundle (with trajectories) → predictions

```python
from aces_to_meds_eic_ar import decode

predictions = decode("/path/to/bundle", index_df, threshold=0.5)
```

Each trajectory is labeled with the re-derived relaxed configuration via
[`MEDS_trajectory_evaluation`](https://github.com/mmcdermott/MEDS_trajectory_evaluation)'s
`label_trajectories` (each call on a fresh deep copy — ACES accumulates window offsets across
queries, see MEDS_trajectory_evaluation#45). Per row:

```text
P = positives / (valid AND determinable trajectories)
```

- *valid*: the trajectory satisfies every kept criterion (and realizes every window);
- *determinable*: the label window resolves within the generated span (an event-bounded window whose
    bounding event never appears is undeterminable);
- a row whose every trajectory is rejected **abstains** — null probability and predicted value,
    flagged by the per-row counts (`n_trajectories`, `n_valid`, `n_determinable`, `n_positive`)
    carried in the output.

> [!IMPORTANT]
> For TEMPORAL label windows, ACES resolves the window on however much future exists — a trajectory
> shorter than the horizon counts zero occurrences rather than abstaining, biasing labels negative.
> Generation must cover the bundle's advisory `horizon_days` (pinned by a regression test).

**Cost attribution** (`task_costs`): the shared run's actual GPU-hours are reported once; each task
additionally gets a *standalone* cost — `gpu_seconds_per_row x its own row count` — the fair "if you
had run only this task" figure.

### CLIs

```bash
ACES_to_MEDS_EIC_AR_encode tasks_fp=tasks.yaml model_dir=/path/to/model output_dir=/path/to/bundle
# ...run the model's trajectory generator on the bundle...
ACES_to_MEDS_EIC_AR_decode inference_output_fp=/path/to/bundle task=my_task \
	output_fp=predictions.parquet
```

Single-task mode uses `task.criteria_fp=` + `index_fp=` instead of `tasks_fp=`.

## Correctness

`tests/test_decode_correctness.py` samples trajectories from known Poisson processes, so every
decoded quantity has an analytic value: the label probability, the condition-rejection rate, and —
via memorylessness — conditional label probabilities. The suite pins, among others, that a
label-coupled condition (a gap forbidding the label code — the case conditional-independence
relaxations get provably wrong) is honored natively with the exact analytic acceptance rate.

`tests/test_trajectory_alignment.py` is a hypothesis property test: random tasks (gaps, event-bounded
windows, count criteria, out-of-vocabulary predicates) rendered as over-complicated ACES
configurations, decoded over sampled streams from a world of *dependent* marked point processes, and
compared with an independent literal evaluation of the task on the same streams — exactly, per
trajectory, for in-vocabulary tasks.

## What a perfect model determines: native expressibility

An autoregressive model answers by sampling futures and labeling them. A perfect model samples from the
true conditional law of the future record, so labeling its samples literally is exact for any task *as far
as a sample says what happened*: dependence between codes, death and what precedes it, and re-occurrences
are all in the sample. The converter's assumptions are about what a sample cannot say, and
`required_assumptions(cfg, model, options, generated_horizon_days)` names them as a set:

| `Assumption`       | When                                                                                    | What is assumed                                                               |
| ------------------ | --------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------- |
| *(empty)*          | in-vocabulary predicates, value bounds on bin edges, resolves within the generated span | nothing: each trajectory's label is the literal one                           |
| `HORIZON`          | an event-bounded window or gap, a record-end window, or a temporal reach past the span  | what was not generated would not have changed the label                       |
| `VALUE_BINS`       | a value constraint not on a bin edge                                                    | partly overlapping bins count as satisfying it (a one-sided weakening)        |
| `MARGINAL_MIXTURE` | a predicate outside the vocabulary (`unmatched="marginal"`)                             | it is an independent process distributed as a uniformly drawn vocabulary code |
| `NEVER_OCCURS`     | a predicate outside the vocabulary (`unmatched="keep"`)                                 | it never happens                                                              |

Death needs nothing: a trajectory that ends at death is what the task would see on the real record, so the
three death questions that MOTOR's output cannot determine (a code within a window, given survival through
it, given death inside it) are exact here. [`docs/native_expressibility.md`](docs/native_expressibility.md)
lays out the design; `tests/test_trajectory_alignment.py` checks it on worlds richer than the model's
output (dependent codes, precursors, a valued code, out-of-vocabulary copies), with the model's samples
*projected* from the world's streams, and pins one gap the world found: the marginal splice is not cut at
the recipient trajectory's death.

## Repository management

This repository lives within the
[McDermottHealthAI](https://github.com/McDermottHealthAI) GitHub organization, which sets default
issue labels that propagate to new repos. All changes to `main` go through pull requests; see the
"Pull Request Workflow" section of [`CONTRIBUTORS.md`](CONTRIBUTORS.md) for the expected flow.
Versioning follows semantic versioning, managed through `git` tags (e.g., `git tag 0.0.1`) —
`setuptools-scm` reads the tag and stamps the package version automatically.
