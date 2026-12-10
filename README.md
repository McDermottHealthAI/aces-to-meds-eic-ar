# aces-to-meds-eic-ar

[![Python 3.12+](https://img.shields.io/badge/-Python_3.12+-blue?logo=python&logoColor=white)](https://www.python.org/downloads/)
[![PyPI - Version](https://img.shields.io/pypi/v/aces-to-meds-eic-ar)](https://pypi.org/project/aces-to-meds-eic-ar/)
[![Tests](https://github.com/McDermottHealthAI/aces-to-meds-eic-ar/actions/workflows/tests.yaml/badge.svg)](https://github.com/McDermottHealthAI/aces-to-meds-eic-ar/actions/workflows/tests.yaml)
[![Code Quality](https://github.com/McDermottHealthAI/aces-to-meds-eic-ar/actions/workflows/code-quality-main.yaml/badge.svg)](https://github.com/McDermottHealthAI/aces-to-meds-eic-ar/actions/workflows/code-quality-main.yaml)
[![Contributors](https://img.shields.io/github/contributors/McDermottHealthAI/aces-to-meds-eic-ar.svg)](https://github.com/McDermottHealthAI/aces-to-meds-eic-ar/graphs/contributors)
[![Pull Requests](https://img.shields.io/badge/PRs-welcome-brightgreen.svg)](https://github.com/McDermottHealthAI/aces-to-meds-eic-ar/pulls)
[![License](https://img.shields.io/badge/License-MIT-green.svg?labelColor=gray)](LICENSE)

Convert future-only [ACES](https://eventstreamaces.readthedocs.io/) task configurations into
[MEDS-EIC-AR](https://github.com/mmcdermott/MEDS_EIC_AR) zero-shot generation queries, and decode the
sampled trajectories into MEDS-style predictions.

This is one of a family of ACES-to-model converters (`aces-to-motor`, `aces-to-eq`, `aces-to-meds-eic-ar`)
that share the same three-step interface and rely on
[`aces-relaxations`](https://github.com/McDermottHealthAI/aces-relaxations) to bring an arbitrary
future-only ACES task into each model's reduced query language. [`docs/design.md`](docs/design.md) states
the shape they share and where this one differs.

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

## The three steps

```text
encode: ACES task -> evaluable query                 (this package)
infer:  query + index -> generation bundle           (this package writes it; the model's environment samples)
decode: query + sampled trajectories -> P(label)     (this package)
```

```python
from aces.config import TaskExtractorConfig
import polars as pl
from aces_to_meds_eic_ar import BundleOracle, ModelSpec, decode, decode_bundle, encode, infer

task_cfg = TaskExtractorConfig.load("task.yaml", "predicates.yaml")
model = ModelSpec.from_dir("/path/to/trained/model")  # metadata.json: vocabulary, terminal codes, command
index_df = pl.read_parquet("index.parquet")  # subject_id, prediction_time[, boolean_value]

encoded = encode(task_cfg, model)  # the evaluable query, the assumptions it needs, and every note
print(encoded.describe())  # what is being computed, in words
print(encoded.query)  # the formula
print(encoded.assumptions)  # the set of assumptions under which the formula is the task's answer

infer(encoded, index_df).write("bundle/")  # index.parquet, request.json, query.json, report, command
# ... sample trajectories for bundle/ (bundle/inference_command.sh); they land in bundle/trajectories/ ...
predictions = decode_bundle(
    "bundle/", threshold=0.5
)  # the index + counts + predicted_boolean_{probability,value}

# or, in memory:
probabilities = decode(encoded, BundleOracle.of_bundle("bundle/"))
```

### 1. `encode`: what a trajectory model answers, and under which assumptions

MEDS-EIC-AR samples future MEDS events from a subject's history. Because it answers by *sampling futures
and labeling them*, almost nothing of the task is given up: the evaluable query is the task's own normalized
form (via `aces-relaxations`), every criterion kept (a sampled future that fails one is rejected, not the
criterion), with the model's vocabulary applied to the predicates. Its value is an expectation the decoder
computes over sampled futures `tau`:

```text
P = E[ 1{label(tau)} | scored(tau) ]
```

where `label` is ACES's reading of the task on the trajectory and `scored` means the label window resolves
and every criterion holds. `encode` names the **assumptions** under which that expectation is the task's
answer, as a set (empty when the task is natively expressible):

| `Assumption`       | When                                                                                                                                                                                                   | What is assumed                                                                                                                                                                                                                                                                                                       |
| ------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| *(empty)*          | in-vocabulary predicates, value constraints every overlapping value bin satisfies, resolves within the generated span                                                                                  | nothing: each trajectory's label is the literal one                                                                                                                                                                                                                                                                   |
| `HORIZON`          | an event-bounded window or gap, a record-end window, or a temporal reach past the span                                                                                                                 | what was not generated would not have changed the label                                                                                                                                                                                                                                                               |
| `VALUE_BINS`       | a value constraint a value bin only partly satisfies, one on a code without value bins, one dropped (on a bare code, or on an out-of-vocabulary predicate's stand-in), or one no bin of its code meets | partly satisfying bins (or every event of the bare code, or of the stand-in) count as satisfying it: a one-sided weakening of the predicate, whose effect on the task depends on where the predicate is used — except a constraint no bin meets, which is read as never occurring (a strengthening, to the empty set) |
| `MARGINAL_MIXTURE` | a predicate outside the vocabulary (`unmatched="marginal"`, the default)                                                                                                                               | it is a uniformly drawn vocabulary code's process on an independent future of the same row, observed until the trajectory's death                                                                                                                                                                                     |
| `NEVER_OCCURS`     | a predicate outside the vocabulary (`unmatched="keep"`)                                                                                                                                                | it never happens (the predicate keeps its code and value constraint, so it matches no emitted event)                                                                                                                                                                                                                  |

Death needs nothing: a trajectory that ends at death is what the task would see on the real record, so the
three death questions that MOTOR's output cannot determine (a code within a window, given survival through
it, given death inside it) are exact here. There is no approximation path: the labeler is ACES itself, so
every future-only task is expressible under some subset of the assumptions. `required_assumptions(cfg, model)` and `is_natively_expressible(cfg, model, level)` expose the classification without encoding;
[`docs/native_expressibility.md`](docs/native_expressibility.md) lays out the design.

The reductions tokenization forces, each recorded in `encoded.notes` and the bundle's
`relaxation_report.md`:

- predicates are rewritten into the codes the model can emit (`restrict_to_vocabulary`), with
    value-constrained predicates mapped onto the quantized value-bin codes (`HR//value_[100.0,120.0)`-style,
    `quantized_value_codes`) that overlap the constraint. The constraint is read as ACES reads it (a bound is
    inclusive only when its `value_min_inclusive` / `value_max_inclusive` flag is set, so `value_min=100`
    means `> 100`) and each bin with its own brackets: the reading is exact when every overlapping bin lies
    inside the constraint. A matched code the vocabulary holds without value bins is read as its bare code,
    the constraint dropped (`VALUE_BINS`), never as out of vocabulary. A predicate with *no* value constraint
    resolves onto every value bin of every code it matches (`quantized_codes`), which is exact and needs no
    assumption: a code's bins partition that code's events, so "an `HR` event" is "an `HR` event in one of
    `HR`'s bins". A vocabulary that bins a code without keeping a bare token for it — what a real tokenizer
    produces — therefore does not put that code out of vocabulary, and the classifier (`vocabulary_matches`,
    `required_assumptions`) reads the vocabulary exactly as the rewriter does. A predicate's code
    specification is matched against the vocabulary's tokens themselves too, bin tokens included, so a task
    written against the tokenizer's own vocabulary — naming `HR//value_[100.0,inf)`, matching bin tokens with
    a regex, or listing one — resolves onto the tokens it names, each read under a value constraint by its
    own interval. A token that only *looks* like a bin, because its bounds are not numbers
    (`NOTE//value_[low,high)`), is an ordinary code: it is never parsed, and a value constraint on it is
    dropped as on any other code the vocabulary bins nowhere. A constraint meeting **no** bin of a code the
    vocabulary does hold goes the other way: the values it admits fall in no bin, so no event the model emits
    can satisfy it and the predicate is read as never occurring (`VALUE_BINS` again, a strengthening to the
    empty set, with a note naming the predicate, its constraint and the bins it missed) — never as an
    out-of-vocabulary predicate, under any `unmatched` policy, since the vocabulary holds the code it names;
- a predicate matching no emittable code is, by default, decoded as a **marginal**: at decode time each
    trajectory sample is labeled under `marginal_draws` independent code draws, drawn per row; for each draw,
    the drawn code's events are taken from an **independent sample of the same row** (another trajectory file
    that covers the row, distinct marginal predicates of one replicate taking distinct such files whenever the
    row has enough), kept up to and including the time of the sample's own first terminal event (death),
    relabeled with a sentinel code and spliced into the sample being labeled, and the predicate is pointed at
    that sentinel. A row that no other file covers takes the sample's own events instead (which ties the
    predicate to the drawn code), and the decode warns once with the count. Taking the events from another
    sample is what makes the predicate independent of the sample's own events; cutting them at death is what
    keeps them observable. Only predicates the windows use (criteria, labels, bounding events) count as
    marginal; an out-of-vocabulary trigger plays no part after the prediction time. Because trajectory
    sampling dominates cost, extra code draws are near-free variance reduction
    (`Var = between/N + within/(N K)`). A partly matched `any` list is its in-vocabulary members together with
    one such process per member outside the vocabulary, and an out-of-vocabulary code is one process wherever
    it appears, whatever value constraints the predicates standing for it carry: a stand-in's events are
    another (drawn) code's, whose values say nothing about this code's, so the constraint of a predicate read
    as a stand-in is dropped (`VALUE_BINS`, with a note naming the predicate and the constraint).
    `unmatched: keep` retains the never-occurs reading, with the predicate's code and constraint untouched,
    and `error` refuses (only a predicate the windows use);
- an *advisory generation horizon* is derived from the normalized task (temporal extents summed;
    event-bounded hops budgeted, except look-backs to prior events and searches that find the event they
    start from, which reach no further than their anchor; record-end windows unbounded).

**Death is terminal by default.** A generated trajectory ends at death, so a model whose vocabulary contains
`MEDS_DEATH` is read as treating it as terminal (the marginal splice is cut there). A model may declare other
terminal codes, or none, in its `metadata.json` (`"terminal_codes": [...]`) or per encode
(`EncodeOptions(terminal_codes=...)`).

### 2. `infer`: the bundle the runner consumes

`infer(encoded, index_df).write(dir)` (or `infer_tasks({...}, {...})` for several tasks sharing one
generation pass) writes:

| File                   | Contents                                                                                                                                                                      |
| ---------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `index.parquet`        | The validated index rows (the union of every task's, for a shared request).                                                                                                   |
| `request.json`         | `n_samples` per row, the advisory `horizon_days`, the terminal codes, the task names, the row count.                                                                          |
| `query.json`           | The evaluable query: the labeler configuration, the marginals, the formula, assumptions, and notes.                                                                           |
| `relaxation_report.md` | The human-readable record of the encoding.                                                                                                                                    |
| `task_tree.txt`        | The labeler configuration rendered as a tree.                                                                                                                                 |
| `metadata.json`        | The model and its directory, the task name, row count, whether the index carries labels, samples, horizon, and assumptions (for a shared request: the model and the request). |
| `vocabulary.json`      | The codes the model can emit, which the query's predicates were restricted to (when the model declares a vocabulary).                                                         |
| `inference_command.sh` | The model's `inference_command_template`, rendered (when its metadata has one).                                                                                               |
| `tasks/<name>/...`     | For a shared request: each task's own index, query, report, tree, and metadata.                                                                                               |

Generation is owned by the model's environment. Any runner satisfying the contract works: read
`index.parquet` (+ `request.json`), sample `n_samples` futures per row, and fill the bundle's
`trajectories/` directory with one parquet per trajectory index (`0.parquet`, `1.parquet`, ...; split
subdirectories are allowed), each holding every row's sampled future as MEDS-like events:

| column            | meaning                                        |
| ----------------- | ---------------------------------------------- |
| `subject_id`      | Row identity (paired with `prediction_time`).  |
| `prediction_time` | The row's prediction time.                     |
| `time`            | Event timestamp (after the prediction time).   |
| `code`            | Emitted code (value-quantized codes included). |
| `numeric_value`   | Optional numeric value.                        |

A row absent from a trajectory file simply has one sample fewer; a row absent from every file cannot be
decoded. A trajectory file therefore cannot represent an *empty* future: a row with no event after its
prediction time is absent from the file, and so is no sample of that row. A window to the end of the record
reads a trajectory's last event as the end of the record. The runner may also record `inference_stats.json`
(`gpu_seconds`: wall time of the generation process times the GPUs it occupied, a parallelism-invariant cost;
`n_rows_scored`), from which `task_costs` attributes a fair *standalone* cost to each task of a shared bundle.
[`scripts/meicar_run_bundle.py`](scripts/meicar_run_bundle.py) is a reference runner driving
[`MEDS_EIC_AR`](https://github.com/mmcdermott/MEDS_EIC_AR)'s `MEICAR_generate_trajectories`.

> [!IMPORTANT]
> For TEMPORAL label windows, ACES resolves the window on however much future exists — a trajectory
> shorter than the horizon counts zero occurrences rather than abstaining, biasing labels negative.
> Generation should cover the bundle's advisory `horizon_days` (pinned by a regression test).

### 3. `decode`: the query, evaluated

The decode step is the evaluation of the query against an `Oracle` of sampled futures
(`aces_to_meds_eic_ar.expression.evaluate`): `BundleOracle` over a bundle's `trajectories/`, or `FrameOracle`
over frames in memory. Trajectories are labeled with the task's normalized form through
`aces_relaxations.extract_at` (the synthetic index event switched on at each trajectory's prediction time),
every replicate of a row (samples, marginal draws) re-keyed to a distinct pseudo subject so that ACES runs
once per chunk rather than once per trajectory. Per row:

```text
P = n_positive / n_valid
```

- `n_trajectories`: the replicates labeled;
- `n_determinable`: those whose label window resolved (an event-bounded window whose bounding event never
    appears is undeterminable);
- `n_valid`: those that were determinable and satisfied every criterion (the scored ones);
- `n_positive`: the scored ones labeled positive;
- a row none of whose replicates could be scored **abstains** — null probability and predicted value, the
    counts saying why. Every row abstains for a task holding a criterion no trajectory can meet (the query
    lists them under `unsatisfiable`): one that is inverted, two of a window that count the same events
    under different names — which is what the vocabulary makes of two predicates on one out-of-vocabulary
    code — or one requiring a predicate the vocabulary leaves unable to occur (a value constraint meeting no
    bin of its code, an out-of-vocabulary predicate under `unmatched="keep"`).

`decode_bundle` returns the index with the four counts and `predicted_boolean_probability` /
`predicted_boolean_value` appended; `decode` returns the probabilities as an array aligned with the oracle's
rows.

### CLIs

```bash
ACES_to_MEDS_EIC_AR_encode task.criteria_fp=task.yaml model_dir=/path/to/model index_fp=index.parquet \
	output_dir=/path/to/bundle
# ...run the model's trajectory generator on the bundle (bundle/inference_command.sh)...
ACES_to_MEDS_EIC_AR_decode inference_output_fp=/path/to/bundle output_fp=predictions.parquet
```

Multi-task mode uses `tasks_fp=tasks.yaml` (a mapping task name -> `{criteria_fp, predicates_fp?, index_fp}`)
for the encode and `task=my_task` for the decode; see `configs/encode.yaml` and `configs/decode.yaml` for
every option.

## How this is tested

- `tests/test_trajectory_alignment.py` is a hypothesis property test on worlds richer than the model's
    output (dependent codes, death precursors, a valued code, out-of-vocabulary codes drawn from independent
    futures): native tasks are rendered as over-complicated ACES configurations, the model's samples are
    *projected* from the world's streams, and the decode must match the literal reading exactly per
    trajectory for in-vocabulary tasks and in expectation for out-of-vocabulary ones, while
    `required_assumptions` must name what the construction implies; deterministic counterexamples show each
    assumption is needed.
- `tests/test_aces_agreement_property.py` extracts random future-only configurations with ACES from
    simulated MEDS data and decodes each row's own future as its one sample (every row with a non-empty true
    future): the decode must score exactly the rows ACES extracts and label them as ACES does.
- `tests/test_decode_correctness.py` samples trajectories from known Poisson processes, so every decoded
    quantity has an analytic value: the label probability, the condition-rejection rate, and (via
    memorylessness) conditional label probabilities; it pins that a label-coupled condition (a gap forbidding
    the label code, the case conditional-independence relaxations get provably wrong) is honored natively.
- `tests/test_end_to_end_property.py` runs arbitrary configurations, synthetic models, and indexes end to
    end through synthetic trajectories, and checks that configurations built to read before the prediction
    time are rejected while their future-only twins encode.
- `tests/test_marginals.py` pins, on hand-built samples, how out-of-vocabulary predicates are realized: the
    stand-in's donor is another sample covering the row (distinct for distinct marginals when there are
    enough), codes are drawn per row, events at the recipient's death are kept, a partly matched `any` list
    keeps its missing members, and an out-of-vocabulary code is one process wherever it appears, whatever the
    value constraints on it (which its stand-in drops, `keep` aside) — including two criteria on it that
    contradict each other once they are one process, which the encoding names instead of abstaining silently.
- `tests/test_value_bins.py` pins, on hand-built samples, the same question for a code the vocabulary holds
    only as value bins: the predicates on it stay one process (a `LAB` below 3 is a `LAB`), a predicate on it
    is natively expressible, it is no member missing from an `any` list, and a criterion requiring a value
    constraint no bin of it meets is named unsatisfiable rather than left to abstain unexplained.
- `tests/test_vocabulary_property.py` checks value-bin resolution against ACES's own value-constraint
    expression on random bin tilings and constraints (inclusive and exclusive bounds, bracket conventions),
    and that an unconstrained predicate resolves onto every bin of every code it matches.
- `tests/test_generation_horizon.py` checks, for tasks that look back to guaranteed prior events with every
    inclusivity, that the reported reach is the longest fixed-duration path and that futures cut there are
    labeled as whole futures are.
- `tests/test_bundle_contract.py` checks what `infer` writes against what `decode_bundle` reads: index time
    units and time zones, a shared multi-task bundle decoded task by task, and this README's bundle table.
- Doctests in the package's modules, this README, and `docs/` run with the suite (`uv run pytest`);
    `tests/test_docs.py` checks that the docs pages are collected and that every encode-time rejection is
    named in the `Raises` sections of the functions that raise it.

## Repository management

This repository lives within the
[McDermottHealthAI](https://github.com/McDermottHealthAI) GitHub organization, which sets default
issue labels that propagate to new repos. All changes to `main` go through pull requests; see the
"Pull Request Workflow" section of [`CONTRIBUTORS.md`](CONTRIBUTORS.md) for the expected flow.
Versioning follows semantic versioning, managed through `git` tags (e.g., `git tag 0.0.1`) —
`setuptools-scm` reads the tag and stamps the package version automatically.
