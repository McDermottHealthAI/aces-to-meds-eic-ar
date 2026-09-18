# Design: ACES to MEDS-EIC-AR, and the shape every ACES-to-model converter shares

This page records the design behind the package: what a trajectory model answers natively, which
assumptions extend that set, how the three-step interface and the tests are organized, and where this
converter differs from its siblings (`aces-to-motor`, `aces-to-eq`) because the model's *output* differs.

## The questions every converter answers

Each ACES-to-*X* library has the same parts.

**Conceptual.**

- What is natively expressible for the model?
- What *assumptions* extend the natively expressible set? An assumption is a mathematical statement about the
    data (one the model itself may be making) that motivates, conceptually and losslessly, an operation on the
    model's output.
- What *approximations* make the set total? An approximation changes the question; it is recorded, never
    hidden.

**Interface.**

- A subset of ACES configurations is natively expressible: `is_natively_expressible(cfg, model, level)` and
    `required_assumptions(cfg, model)` decide it and name what is needed.
- An **evaluable query** is a formal object the decode step executes over the model's raw outputs
    (`aces_to_meds_eic_ar.expression`). The encode step produces one from a configuration; the infer step
    turns it and an index into the model's inference inputs; the decode step evaluates it.
- Equivalence under assumptions: two ACES configurations that encode to the same evaluable query are equal
    under the assumptions the query carries.

**Testing.** Property tests of three kinds:

1. Given a synthetic model of the target's form, sample something natively expressible, render it as an
    ACES configuration (messily, redundantly), and require the library's answer to equal the native one.
2. Given data that obeys the stated assumptions exactly and a model that is perfect for that data, require
    every configuration the library calls expressible (at a level the data satisfies) to decode to the label
    ACES extracts.
3. Given anything ACES accepts, require the pipeline to run end to end (or reject with a clear error).

## MEDS-EIC-AR

### Notation

`PT` is the prediction time, known in advance and supplied with the index. Everything is conditional on the
history up to `PT`. MEDS-EIC-AR is an "everything-is-code" autoregressive model: numeric values are
quantized and joined with their codes into one token vocabulary (`HR//value_[100.0,120.0)`), and the model
samples future MEDS events from the history. A *trajectory* `tau` is one sampled future of an index row: a
MEDS-like event stream after `PT`, ending where generation stopped or at death.

### What is natively expressible, assumption free

Every future-only task whose predicates the model can emit, whose value constraints fall on the
vocabulary's bin edges, and which resolves inside the generated span. A perfect model samples from the true
conditional law of the future record, so a sampled trajectory is a draw of *everything* the task could ask
about: how codes depend on each other, when death comes and what precedes it, how often a code recurs.
Labeling the sample with the task literally is exact, and every criterion is kept: a trajectory that fails
one is rejected, not the criterion. The native query is therefore an expectation the decoder computes:

```text
P = E[ 1{label(tau)} | scored(tau) ]
```

where `label` is ACES's reading of the task on the trajectory and `scored` means the label window resolves
and every criterion holds. This is where the three converters differ most: MOTOR's per-code laws never
determine the three death questions (a code in a window, given survival, given death inside it) and need
independence for anything over several codes; a conditional EveryQuery model's answers are functionals of
the joint law but bounded by its query language; a trajectory model's samples *are* the joint law, as far
as they go.

### The labeler is ACES itself

Trajectories are labeled with the task's **normalized form** (`aces_relaxations.normalize`, the universal
form): re-rooted at the prediction time, with every window before it discarded (the index already applied
the cohort selection), every criterion pulled onto its own branch, event-bounded windows given an explicit
"the bounding event occurs" criterion, and a synthetic `index_event` predicate as the trigger.
`aces_relaxations.extract_at` switches that predicate on at each trajectory's prediction time and runs ACES.
Nothing in this package re-implements ACES semantics, and the normalization is label-preserving by
aces-relaxations' own property tests.

Two facts are read separately, because the counts are reported: a trajectory is *determinable* when the
label window resolves on it (the configuration restricted to the label branch extracts it), and *scored*
when it is determinable and every criterion holds (the full configuration extracts it). Several replicates
of one index row (samples, marginal draws) are re-keyed to distinct pseudo subjects and labeled in one ACES
run per chunk.

### Assumption 1: the generated span suffices (`HORIZON`)

A sample says nothing past where generation stopped. A temporal window past the span counts nothing (the label
is biased negative); an event-bounded window whose bound never appears makes the trajectory undeterminable; a
window to the end of the record reads the generated span as the record (its last generated event ends the
record). The task needs this assumption whenever it has an event-bounded window or gap, a record-end window,
or a temporal reach longer than the span the runner generates (`EncodeOptions.generated_horizon_days`, when
known). An event-bounded hop that cannot move forward does not count: a look-back to a prior event (which
normalization keeps only when that event is guaranteed after the prediction time) reaches no further than its
anchor, and neither does a search that includes its anchor for what the event found there already is (the
check normalization adds that a looked-back-to event exists). The encode step derives an *advisory horizon*
(temporal extents summed; event-bounded hops budgeted) that the runner should cover.

### Assumption 2: value bins (`VALUE_BINS`)

A value-constrained predicate resolves onto the vocabulary's quantized value-bin codes that overlap its
constraint. Both are intervals of the real line: the constraint as ACES reads it (a bound is inclusive only
when its `value_min_inclusive` / `value_max_inclusive` flag is set, so `value_min=100` means `> 100`), and
each bin with its own brackets (infinite ends open). The reading is exact when every overlapping bin lies
inside the constraint (`>= 100` against `[100.0,120.0)`). A bin that only partly satisfies it is included
(a bound inside a bin, or `> 100` against `[100.0,120.0)`, which holds 100); a matched code the vocabulary
holds without value bins is read as its bare code with the constraint dropped (as every code is without
quantized values); and a predicate read as an out-of-vocabulary stand-in drops its constraint too (the next
section). Each is a one-sided weakening *of the predicate*: more events satisfy it. What that does to the
task depends on where the predicate is used — a label that is its presence in a fixed window can only gain
positives, a criterion forbidding it rejects more trajectories, one requiring it rejects fewer, and a window
bounded by it ends no later — so the decoded probability can move either way.

One gap in a bin tiling *is* detected, the total one: a constraint meeting **none** of a matched code's bins.
Some of a code's bins falling outside a constraint is exact (the bins partition the code's events, and the
events of a bin outside the constraint really do carry a value outside it), but a constraint no bin of the
code meets admits only values no bin covers, so no event the model emits can satisfy it. That predicate is
read as **never occurring** — it keeps its code and its constraint, so it matches no emitted event — and the
reading is the opposite one-sided move, a strengthening of the predicate to the empty set, which
`VALUE_BINS` names too (with a note giving the predicate, its constraint and the bins it missed). It is *not*
an out-of-vocabulary predicate: the vocabulary holds the code it names, so no `unmatched` policy applies to
it (`"marginal"` draws no stand-in for it, and `"error"` does not refuse it), and two predicates on one
binned code never become two processes — "no `LAB`" still implies "no `LAB` above 5" when the vocabulary
bins `LAB` at `[0.0,3.0)` alone. A criterion requiring such a predicate leaves no trajectory scored, and the
row abstains: the honest answer when the conditioning event is one the model cannot emit. Partial gaps
(values the constraint admits that no bin covers, while some bin still meets it) are not detected.

A predicate with *no* value constraint is resolved onto value bins too, and that one is exact: a code's bins
partition that code's events, so "an `HR` event" is "an `HR` event in one of `HR`'s bins", together with a
bare `HR` token where the vocabulary keeps one (ACES's unconstrained predicate is the code test alone, true
on an event whose `numeric_value` is null, which is why the bare token joins the bins here and is excluded
under a value constraint). It needs no assumption, and it is what keeps a real tokenizer's vocabulary — which
bins a code without keeping a bare token for it — from putting that code out of vocabulary and making two
predicates on one code two independent processes. The rewriter (`restrict_to_vocabulary`) and the classifier
that decides whether a predicate is in the vocabulary (`vocabulary_matches`, and through it
`required_assumptions`) resolve with the same function, `quantized_codes`, so they cannot disagree.

A predicate's code specification is read twice: *directly*, against the whole vocabulary with bin tokens
included, and as a *base code*, against the codes whose bins the vocabulary holds. A task written against the
tokenizer's own vocabulary therefore reaches the tokens it names (`HR//value_[100.0,inf)`), matches with a
regex, or lists, and a value constraint on such a token is read against that token's own interval, exactly as
one reached through its base code is. A token that only *looks* like a bin, because its bounds are not
numbers (`NOTE//value_[low,high)`), is an ordinary code: it is matched directly, never parsed (so it disturbs
no other predicate's resolution), and under a value constraint it behaves like any other code the vocabulary
bins nowhere — the constraint is dropped.

### Assumption 3: out-of-vocabulary predicates (`MARGINAL_MIXTURE`, `NEVER_OCCURS`)

A predicate whose *code* the model cannot emit (no code, value bin, or bare code of the vocabulary matches
its code specification) never appears on a trajectory. Its value constraint plays no part in that judgement:
a predicate whose code is in the vocabulary is in it whatever its constraint meets there (the previous
section). Under `unmatched="keep"` an out-of-vocabulary predicate is read as never occurring: it keeps its
code and its value constraint, so it matches no emitted event. Under `unmatched="marginal"` (the default) it is read as
**an independent process distributed as a uniformly drawn vocabulary code**, realized at decode time: for each
row, each of its samples, and each of `marginal_draws` draws, a code is drawn uniformly from the vocabulary
(independently per row), that code's events are taken from an *independent sample of the same row* (another
trajectory file that covers the row; distinct marginal predicates of one replicate take distinct such samples
whenever the row has enough), kept up to and including the time of the recipient trajectory's first terminal
event (death), relabeled with a sentinel code, spliced into the sample, and the predicate is pointed at the
sentinel:

```text
P = E_{c ~ Uniform(V)} E[ 1{label(tau (+) x:=tau'[c])} | scored(tau (+) x:=tau'[c]) ]
```

A partly matched `any` list is the disjunction of its matched set and one such process per unmatched member
(each member its own sentinel code in the list), so that no member is silently dropped; under
`unmatched="keep"` the unmatched members are dropped and never occur, and `unmatched="error"` refuses the
list. An out-of-vocabulary code is one process wherever it appears: every predicate standing for that code
reads the same stand-in events, whatever value constraint it carries. A stand-in's events are those of
another (drawn) vocabulary code, so their numeric values say nothing about this code's values and no
constraint on them can be honoured: the constraint of a predicate read as a stand-in is dropped, which is the
one-sided weakening `VALUE_BINS` names (the encoding declares it alongside `MARGINAL_MIXTURE`, with a note
naming the predicate and the dropped constraint). `LAB`, `LAB > 5` and `LAB < 3` are therefore one process
here, so that a `LAB > 5` in a window is a `LAB` in it and a window without a `LAB` holds no `LAB > 5`, as on
a record. Under `unmatched="keep"` nothing of this applies: the predicate keeps its code and its constraint,
and never matches.

Taking the events from another sample is what makes the predicate independent of the sample's own events
(substituting the sample's own events of the drawn code would tie "`C` before the first `X`" to `X` having
drawn `C`). Cutting at the recipient's death is what keeps the stand-in observable: nothing on a record is
seen after its death. The stand-in is therefore a uniformly drawn code's process *as it appears on an
independent record of the same row* (it also ends where that record ends), and that is the statement the
assumption makes. Code draws cost labeling time only, so they are near-free variance reduction next to
trajectories.

### No approximations

Every future-only task is expressible under some subset of the three assumptions, so the encoder never returns
`None`: the labeler is ACES, and a sample can be labeled with anything ACES accepts. A task whose criteria
contradict each other is encoded too: normalization can merge them into one criterion no count satisfies
(which ACES refuses to run; aces-relaxations#24), the query records it (`TrajectoryQuery.unsatisfiable`), and
every row abstains without ACES being run on it. Two criteria of one window on *different* predicates that
count the same events — what the vocabulary makes of two predicates on one out-of-vocabulary code, or on one
code's value bins — contradict each other the same way, and nothing merges them, so they are detected per
(window, counted events) as well as per predicate name. A criterion can also be beyond reach on its own,
without contradicting anything: one requiring at least one occurrence of a predicate the vocabulary leaves
unable to occur (a value constraint meeting no bin of its code, or an out-of-vocabulary predicate under
`unmatched="keep"`) is met by no trajectory, and is recorded alongside the contradictions rather than leaving
every row to abstain unexplained. The only encode-time rejections are tasks that are not guaranteeably
future-only; a predicate the labeler uses that a sampled future cannot carry (a static
predicate, or one matching on columns other than the code and the numeric value; unused, such a predicate is
left out of the labeler, the index having applied any cohort selection it makes); a marginal predicate for a
model that declares an empty vocabulary (there is no code to draw its stand-in from); and, under
`unmatched="error"`, a predicate the labeler uses (not, say, the trigger) outside the vocabulary, or an `any`
list it uses with members outside it. `encode`'s and `analyze`'s docstrings list the same cases.

### Death

Death needs nothing. A trajectory that ends at death is what the task would see on the real record, so
precursors and the three death questions are exact. The model's terminal codes (`MEDS_DEATH` when it is in
the vocabulary, or the model's `terminal_codes` declaration) matter only to the marginal splice.

### The evaluable query

`TrajectoryQuery` carries the serialized labeler configuration (its predicates already restricted to the
vocabulary, marginal predicates pointed at their sentinels), the label branch's window names, the marginal
draws, the terminal codes, and the generation request (samples, advisory horizon). It renders as the
expectation above, round-trips through `query.json`, and is evaluated against an `Oracle` of sampled
futures: `BundleOracle` over a bundle's `trajectories/` or `FrameOracle` over frames in memory. The model
contributes only its samples.

### Tests

- `tests/test_trajectory_alignment.py`: worlds richer than the model's output (dependent codes through a
    frailty, death precursors, a valued code, out-of-vocabulary codes drawn from independent futures), the
    samples a perfect model would emit *projected* from them, and native tasks rendered as over-complicated
    ACES configurations; the classifier must name the assumptions the construction implies, in-vocabulary
    tasks must match the literal reading exactly per trajectory (determinable, scored, positive counts),
    out-of-vocabulary tasks must match in expectation, and deterministic counterexamples show each
    assumption is needed and that precursors are not one.
- `tests/test_aces_agreement_property.py`: random future-only configurations extracted by ACES from
    simulated MEDS data (with or without a terminal code, one or two prediction times per subject); with
    each row's own future as its single sample (every row with a non-empty true future), the decode must
    score exactly the rows ACES extracts and label them as ACES does.
- `tests/test_decode_correctness.py`: analytic checks on Poisson worlds (label rates, rejection rates, a
    label-coupled criterion honored natively, abstention, truncation bias, the uniform mixture).
- `tests/test_end_to_end_property.py`: arbitrary configurations, synthetic models, and indexes run end to
    end through synthetic trajectories; configurations built to read before the prediction time are rejected
    at encode, and their future-only twins encode.
- `tests/test_marginals.py`: the marginal splice on hand-built samples (donors covering the row and
    distinct per marginal, codes drawn per row, events at death kept, partly matched `any` lists, one process
    per out-of-vocabulary code whatever the value constraints on it, which the stand-in drops, and two
    criteria on that one process contradicting each other).
- `tests/test_value_bins.py`: one process per code the vocabulary holds only as value bins (a `LAB` below 3
    is a `LAB`), natively expressible, no `any` member missing, and a criterion requiring the never-occurring
    reading of such a code reported as unsatisfiable.
- `tests/test_vocabulary_property.py`: value-bin resolution against ACES's value-constraint expression,
    constrained and unconstrained.
- `tests/test_generation_horizon.py`: the reach of tasks that look back to guaranteed prior events (every
    inclusivity) is their longest fixed-duration path over the windows normalization keeps, and futures cut
    there label as whole ones do while shorter futures need a horizon assumption.
- `tests/test_bundle_contract.py`: the bundle `infer` writes and `decode_bundle` reads (index dtypes, shared
    multi-task bundles, the README's bundle table).
- `tests/test_docs.py`: the docs pages are collected, and every encode-time rejection raises and is named
    in the docstrings of what raises it.
