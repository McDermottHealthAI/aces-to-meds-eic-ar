# Native expressibility: what a perfect MEDS-EIC-AR model determines

This page is the design behind `aces_to_meds_eic_ar.required_assumptions` and
`tests/test_trajectory_alignment.py`. It is the MEDS-EIC-AR member of a family of three (see the same page
in `aces-to-motor` and `aces-to-eq`), and the three differ exactly where the models' *outputs* differ.

## The model's output is the future itself, as far as it can say it

An autoregressive trajectory model samples futures given the history up to the prediction time. A
perfect model samples from the true conditional law of the future record, so a sampled trajectory *is* a
draw of everything the task could ask about: how codes depend on each other, when death comes and what
precedes it, how many times a code recurs. Labeling the samples with the task literally, and rejecting
those that fail its criteria, is exact for any task — **as far as the sample says what happened**. The
converter's assumptions are all about what a sample cannot say:

| `Assumption`       | When                                                                                                                                                                                                                                                                 | What is assumed                                                                                                                                                                                                                                                                                                        |
| ------------------ | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| *(empty set)*      | every predicate the task uses is in the vocabulary, every value bin its value constraints overlap lies inside them, and it resolves within the generated span                                                                                                        | nothing: each trajectory's label is the literal one                                                                                                                                                                                                                                                                    |
| `HORIZON`          | the task can look past the generated span: an event-bounded window or gap, a record-end window, or a temporal reach longer than the span                                                                                                                             | what the model did not generate would not have changed the label (a temporal window past the span counts nothing; an event bound past it makes the trajectory undeterminable)                                                                                                                                          |
| `VALUE_BINS`       | a value constraint a value bin only partly satisfies (read with ACES's inclusivity: an unset flag is exclusive), a code without value bins, a dropped constraint — including on an out-of-vocabulary predicate's stand-in — or a constraint no bin of its code meets | the bins partly satisfying the constraint (or every event of the bare code, or of the stand-in) count as satisfying it: a one-sided weakening of the predicate, whose effect on the task depends on where the predicate is used; a constraint no bin meets is the opposite move, the predicate read as never occurring |
| `MARGINAL_MIXTURE` | a predicate outside the vocabulary, decoded as marginal                                                                                                                                                                                                              | the predicate's events are a uniformly drawn vocabulary code's events on an independent future of the same row, observed until this trajectory's death (one process per out-of-vocabulary code, its value constraints dropped)                                                                                         |
| `NEVER_OCCURS`     | a predicate outside the vocabulary, decoded as never occurring (`unmatched="keep"`)                                                                                                                                                                                  | the event never happens (the predicate keeps its code and value constraint, so it matches no emitted event)                                                                                                                                                                                                            |

For example, over a vocabulary with two heart-rate bins split at 100: a death label needs nothing; a label
`HR >= 100` is exact on the bin `[100.0,inf)`, while `HR > 100` (ACES's reading when `value_min_inclusive` is
unset) is a weakening, as that bin holds 100; a label on `HR` itself is exact on the two bins together, which
partition `HR`'s events, although the vocabulary keeps no bare `HR` token; a code outside the vocabulary is a
marginal mixture; and a 30-day window over a 20-day generated span needs the horizon:

```pycon
>>> from aces.config import EventConfig, PlainPredicateConfig, TaskExtractorConfig, WindowConfig
>>> from aces_to_meds_eic_ar import ModelSpec, required_assumptions
>>> vocabulary = ["ICU_ADMISSION", "MEDS_DEATH", "HR//value_[-inf,100.0)", "HR//value_[100.0,inf)"]
>>> model = ModelSpec(Path("model"), {"vocabulary": vocabulary})
>>> def task(label):
...     return TaskExtractorConfig(
...         predicates={"admission": PlainPredicateConfig("ICU_ADMISSION"), "label": label},
...         trigger=EventConfig("admission"),
...         windows={
...             "input": WindowConfig("trigger", "start + 1d", True, True, index_timestamp="end"),
...             "target": WindowConfig("input.end", "start + 30d", False, True, label="label"),
...         },
...     )
>>> for label in (
...     PlainPredicateConfig("MEDS_DEATH"),
...     PlainPredicateConfig("HR", value_min=100, value_min_inclusive=True),
...     PlainPredicateConfig("HR", value_min=100),
...     PlainPredicateConfig("HR"),
...     PlainPredicateConfig("HOSPICE"),
... ):
...     print(sorted(map(str, required_assumptions(task(label), model, generated_horizon_days=30.0))))
[]
[]
['value_bins']
[]
['marginal_mixture']
>>> death = task(PlainPredicateConfig("MEDS_DEATH"))
>>> sorted(map(str, required_assumptions(death, model, generated_horizon_days=20.0)))
['horizon']

```

These are a **set**, not a ladder: a task may need any combination. Death needs nothing. A generated
trajectory that ends at death is exactly what the task would see on the real record, so precursors, and the
three death questions (a code within a window, given survival through it, given death inside it), are
exact. That is the contrast with MOTOR, whose per-code laws never determine them, and the agreement with
a conditional EveryQuery model, whose answers also account for the joint law.

## The world, and the projection

The property test's world is richer than the model's output can be: marked point processes with
piecewise-constant rates per code (codes re-occur), coupled by a per-trajectory Gamma frailty, a valued
code whose events carry a numeric value, out-of-vocabulary codes whose events are those of a uniformly drawn
vocabulary code in an independent future of the same row (its own frailty, its own death), and, in
*terminal* worlds, a `DEATH` code whose hazard rises after precursor codes and after which the stream ends.

The model's output is *projected* from the world's streams the way a perfect MEDS-EIC-AR would emit them:
out-of-vocabulary codes are hidden, the valued code's events are emitted as the value-bin code they fall in
(with the bin's midpoint as the numeric value, as the model's tokenization does), the stream is cut at the
generated span, and a stream that died ends at its death event. The truth is the task's literal reading of
the world's full stream, values and all.

## What the tests check

- **Classifier agrees with construction.** The task language knows what it built (out-of-vocabulary codes
    used, value bounds on or off the bin edges, event-bounded windows), and `required_assumptions` on the
    rendered ACES configuration must say the same.
- **In-vocabulary tasks are exact per trajectory**, in worlds with dependent codes, precursors, death as a
    label or bound, the three death questions, and aligned value constraints: the counts of determinable,
    scored, and positive trajectories match the literal reading exactly. The ACES rendering is deliberately
    messy: split gaps, per-code or set predicates, shadow branches, criteria only on a sibling branch,
    vacuous criteria, look-back label windows, trailing windows.
- **Out-of-vocabulary tasks match in expectation** in worlds where the out-of-vocabulary process really is
    a uniformly drawn code on an independent future, within sampling error, in terminal worlds too.
- **Each assumption is needed**, deterministically: a generated span shorter than a temporal window biases
    the label negative (`HORIZON`); a value bound inside a bin biases it positive, while an inclusive bound on
    a lower-closed bin edge is exact (`VALUE_BINS`); an out-of-vocabulary code that is a copy of an
    in-vocabulary code's *own* events, not an independent one, is decoded wrongly (`MARGINAL_MIXTURE`).
- **Precursors do not matter.** The MOTOR counterexample world (a code that quadruples the death hazard)
    is exact here.

## A gap the world found, and its fix

An earlier decoder took the stand-in code's events from a donor sample without cutting them at the
recipient's own death. On a real record nothing is observable after death, so a stand-in bound that fell
past it ("`C0` or death before the first `X0`") resolved on events the record would never show, and the
decoded probability was wrong even in a world where the out-of-vocabulary process was an honest independent
copy. The splice is now cut at the recipient trajectory's first terminal event (the model's `terminal_codes`,
`MEDS_DEATH` by default when it is in the vocabulary), `test_marginal_splice_is_cut_at_death` pins it, and
the mixture families run on terminal worlds.

What the fix does not change is that the stand-in's events also end where the *donor's* record ends: a
trajectory has nothing past its own death either. The assumption is stated accordingly (an independent
future of the same row, not an uncensored process), and the world draws its out-of-vocabulary events the
same way.

## Not covered

The model's own end-of-record token, and events the model may timestamp before the prediction time, are
runner-contract questions outside these tests; the projection assumes a trajectory that stops at death and
starts after the prediction time, as the README's trajectory contract states.
