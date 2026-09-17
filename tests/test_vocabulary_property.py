"""Property test: quantized value-bin resolution agrees with ACES's own value-constraint semantics.

A random tiling of the real line into value bins (random finite edges on a half-unit grid, optional infinite
end bins, random bracket conventions including the tokenizer's lower-closed ``[lo,hi)`` form, and occasional
point bins ``[e,e]``) is written as ``HR//value_...`` codes. A random value constraint (``value_min`` /
``value_max`` on the same grid, each with an inclusivity flag of ``True``, ``False`` or ``None``) is resolved
onto those codes with :func:`~aces_to_meds_eic_ar.quantized_value_codes`.

Each bin is sampled at values that decide both questions exactly on the grid: its finite endpoints when
closed, the nearest float inside each open finite end, a far value for an infinite end, its midpoint, and the
constraint's bounds and their float neighbours when they lie in the bin. ACES's
``PlainPredicateConfig.MEDS_eval_expr`` is evaluated on a polars frame of those samples, and

- under ``partial="exclude"`` a bin is returned iff every sampled value satisfies the predicate;
- under ``partial="include"`` a bin is returned iff some value in it satisfies the predicate, decided
  analytically with interval arithmetic and cross-checked against the samples.

Two further properties cover :func:`~aces_to_meds_eic_ar.quantized_codes` on the same vocabularies, grown to
hold tokens that only look like bins because their bounds are not numbers (``NOTE//value_[low,high)``, an
ordinary code) and asked of predicates that sometimes name one of the vocabulary's tokens outright, as a task
written against the tokenizer's vocabulary does. Which codes and which tokens a predicate's code specification
matches is ACES's own question, asked of ACES by evaluating ``MEDS_eval_expr`` with the value constraint
dropped; the value question is asked of ACES too, by evaluating the constraint alone on values sampled across
a bin.

- A predicate with **no value constraint** must match every bin of every code it matches, plus those codes'
  bare tokens, because a code's bins partition that code's events, and plus every token it names outright. A
  token resolved through its code is cross-checked event-wise: it is returned iff ACES's predicate holds on
  every event that token stands for — for a bare token, an event whose ``numeric_value`` is null, which an
  unconstrained predicate accepts (ACES yields ``True``) and a value-constrained one does not (ACES yields
  null).
- A predicate **with** a value constraint must take the bins meeting it — of the codes it matches and of the
  bin tokens it names — and, of the remaining tokens it names, only those whose code has no bins at all, with
  the constraint dropped.
"""

import math
from dataclasses import dataclass
from itertools import pairwise

import polars as pl
from aces.config import PlainPredicateConfig
from hypothesis import event, given, settings
from hypothesis import strategies as st

from aces_to_meds_eic_ar import quantized_codes, quantized_value_codes

GRID = st.integers(-20, 20).map(lambda i: i / 2)
FAR = 1e6  # a finite value beyond every grid value, standing in for a point near an infinite end
INF = float("inf")


@dataclass(frozen=True)
class Interval:
    """An interval of the real line; an infinite end is always open."""

    lo: float
    lo_closed: bool
    hi: float
    hi_closed: bool

    def __post_init__(self):
        """Opens infinite ends."""
        object.__setattr__(self, "lo_closed", self.lo_closed and math.isfinite(self.lo))
        object.__setattr__(self, "hi_closed", self.hi_closed and math.isfinite(self.hi))

    @property
    def empty(self) -> bool:
        """Whether the interval contains no value."""
        return self.lo > self.hi or (self.lo == self.hi and not (self.lo_closed and self.hi_closed))

    def __contains__(self, x: float) -> bool:
        """Whether ``x`` lies in the interval."""
        above = self.lo < x or (self.lo == x and self.lo_closed)
        below = x < self.hi or (x == self.hi and self.hi_closed)
        return above and below

    def __and__(self, other: "Interval") -> "Interval":
        """The intersection of two intervals (possibly empty)."""
        if self.lo != other.lo:
            lo, lo_closed = max((self.lo, self.lo_closed), (other.lo, other.lo_closed))
        else:
            lo, lo_closed = self.lo, self.lo_closed and other.lo_closed
        if self.hi != other.hi:
            hi, hi_closed = min((self.hi, self.hi_closed), (other.hi, other.hi_closed))
        else:
            hi, hi_closed = self.hi, self.hi_closed and other.hi_closed
        return Interval(lo, lo_closed, hi, hi_closed)

    def issubset(self, other: "Interval") -> bool:
        """Whether every value of this (non-empty) interval lies in ``other``."""
        lo_ok = other.lo < self.lo or (other.lo == self.lo and (other.lo_closed or not self.lo_closed))
        hi_ok = self.hi < other.hi or (self.hi == other.hi and (other.hi_closed or not self.hi_closed))
        return lo_ok and hi_ok


def bin_code(interval: Interval, lo_br: str, hi_br: str) -> str:
    """The value-bin code for an ``HR`` interval, written with the given brackets."""
    return f"HR//value_{lo_br}{interval.lo!r},{interval.hi!r}{hi_br}"  # bounds like '-inf', '12.5', 'inf'


@st.composite
def tilings(draw) -> dict[str, Interval]:
    """Draws value-bin codes and the intervals they denote."""
    edges = sorted(draw(st.sets(GRID, min_size=1, max_size=6)))
    bounds = [
        *([-INF] if draw(st.booleans()) else []),
        *edges,
        *([INF] if draw(st.booleans()) else []),
    ]
    if len(bounds) < 2:
        bounds.append(INF)
    convention = draw(st.sampled_from(["[)", "(]", "[]", "()", "random"]))

    bins = {}
    for lo, hi in pairwise(bounds):
        if convention == "random":
            lo_br, hi_br = draw(st.sampled_from("[(")), draw(st.sampled_from("])"))
        else:
            lo_br, hi_br = convention
        interval = Interval(lo, lo_br == "[", hi, hi_br == "]")
        bins[bin_code(interval, lo_br, hi_br)] = interval
    for e in draw(st.lists(st.sampled_from(edges), max_size=2, unique=True)):
        bins[bin_code(Interval(e, True, e, True), "[", "]")] = Interval(e, True, e, True)
    return bins


@st.composite
def constraints(draw) -> PlainPredicateConfig:
    """Draws a value-constrained ``HR`` predicate in one of the three code forms."""
    code = draw(st.sampled_from(["HR", {"regex": "^HR$"}, {"any": ["HR", "XX"]}]))
    flag = st.sampled_from([None, True, False])
    value_min, value_max = draw(st.one_of(st.none(), GRID)), draw(st.one_of(st.none(), GRID))
    if value_min is None and value_max is None:
        value_min = draw(GRID)
    return PlainPredicateConfig(code, value_min, value_max, draw(flag), draw(flag))


def aces_interval(predicate: PlainPredicateConfig) -> Interval:
    """The values ACES's predicate admits: a bound is inclusive iff its flag is truthy."""
    lo = -INF if predicate.value_min is None else float(predicate.value_min)
    hi = INF if predicate.value_max is None else float(predicate.value_max)
    return Interval(lo, bool(predicate.value_min_inclusive), hi, bool(predicate.value_max_inclusive))


def samples(interval: Interval, predicate: PlainPredicateConfig) -> list[float]:
    """Values in the bin that witness both "every value satisfies" and "some value satisfies" on the grid."""
    points = set()
    if math.isfinite(interval.lo):
        points.add(interval.lo if interval.lo_closed else math.nextafter(interval.lo, INF))
    else:
        points.add(-FAR)
    if math.isfinite(interval.hi):
        points.add(interval.hi if interval.hi_closed else math.nextafter(interval.hi, -INF))
    else:
        points.add(FAR)
    if math.isfinite(interval.lo) and math.isfinite(interval.hi):
        points.add((interval.lo + interval.hi) / 2)
    for bound in (predicate.value_min, predicate.value_max):
        if bound is not None:
            points.update({bound, math.nextafter(bound, -INF), math.nextafter(bound, INF)})
    return sorted(p for p in points if p in interval)


def aces_satisfies(
    predicate: PlainPredicateConfig, values: list[float | None], code: str = "HR"
) -> list[bool | None]:
    """Evaluates ACES's own predicate expression on events of ``code`` with the given values.

    A null value is allowed: ACES's expression is then null (unknown) for a value-constrained predicate and
    ``True`` for an unconstrained one whose code matches.
    """
    frame = pl.DataFrame(
        {"code": [code] * len(values), "numeric_value": values},
        schema_overrides={"numeric_value": pl.Float64},
    )
    return frame.select(predicate.MEDS_eval_expr().alias("satisfied"))["satisfied"].to_list()


@settings(max_examples=400, deadline=None)
@given(bins=tilings(), predicate=constraints(), data=st.data())
def test_value_bins_agree_with_aces(bins: dict[str, Interval], predicate: PlainPredicateConfig, data):
    """A bin is returned iff ACES's predicate holds on all (exclude) or some (include) of its values."""
    others = [
        "HR",
        "SBP//value_[-inf,inf)",
        "HRV//value_[0.0,1.0)",
        # only look like bins: their bounds are not numbers, so they are ordinary codes, never parsed
        "NOTE//value_[low,high)",
        "HR//value_[low,high)",
    ]
    vocabulary = data.draw(st.permutations([*bins, *others]))
    include = quantized_value_codes(predicate, vocabulary, partial="include")
    exclude = quantized_value_codes(predicate, vocabulary, partial="exclude")

    assert include == sorted(include)
    assert exclude == sorted(exclude)
    assert set(exclude) <= set(include) <= set(bins)

    event("exact (include == exclude)" if include == exclude else "partly overlapping bins")
    event("some bin inside" if exclude else "no bin inside")

    constraint = aces_interval(predicate)
    for code, interval in bins.items():
        values = samples(interval, predicate)
        assert values, f"no sample in non-empty bin {code}"
        satisfied = aces_satisfies(predicate, values)

        overlaps = not (interval & constraint).empty
        inside = interval.issubset(constraint)
        assert overlaps == any(satisfied), (code, predicate, values, satisfied)
        assert inside == all(satisfied), (code, predicate, values, satisfied)

        assert (code in exclude) == all(satisfied), (code, predicate, exclude)
        assert (code in include) == overlaps, (code, predicate, include)


@given(bins=tilings(), code=st.sampled_from(["HR", {"regex": "^HR$"}]))
def test_unconstrained_predicate_matches_no_bin(bins: dict[str, Interval], code):
    """A predicate without a value constraint resolves onto no bin under either policy."""
    for partial in ("include", "exclude"):
        assert quantized_value_codes(PlainPredicateConfig(code), bins, partial=partial) == []


# A vocabulary: each token mapped to the MEDS code its events carry and the value bin it denotes
Tokens = dict[str, tuple[str, Interval | None]]

# The extra tokens beyond the ``HR`` tiling, in the same shape. ``*//value_[low,high)`` only looks like a bin
# — its bounds are not numbers — so it is an ordinary code, standing for events that carry it verbatim.
EXTRA_TOKENS: dict[str, tuple[str, Interval | None]] = {
    "HR": ("HR", None),
    "HR//value_[low,high)": ("HR//value_[low,high)", None),
    "SBP": ("SBP", None),
    "SBP//value_[0.0,140.0)": ("SBP", Interval(0.0, True, 140.0, False)),
    "HRV": ("HRV", None),
    "HRV//value_[0.0,1.0)": ("HRV", Interval(0.0, True, 1.0, False)),
    "MEDS_DEATH": ("MEDS_DEATH", None),
    "NOTE//value_[low,high)": ("NOTE//value_[low,high)", None),
}
LOOKALIKE_BINS = ["HR//value_[low,high)", "NOTE//value_[low,high)"]
CODE_FORMS = [
    "HR",
    "MEDS_DEATH",
    {"regex": "^HR$"},
    {"regex": "^HR"},
    {"regex": "^(HR|MEDS_DEATH)$"},
    {"regex": "value_"},
    {"regex": "^HR//value_"},
    {"any": ["HR", "HRV"]},
    {"any": ["SBP", "XX"]},
]


@st.composite
def vocabularies(draw) -> Tokens:
    """Draws a vocabulary: an ``HR`` tiling plus a subset of the extra tokens, with what each stands for."""
    tokens = {code: ("HR", interval) for code, interval in draw(tilings()).items()}
    for code in draw(st.lists(st.sampled_from(sorted(EXTRA_TOKENS)), unique=True)):
        tokens[code] = EXTRA_TOKENS[code]
    return tokens


@st.composite
def resolutions(draw, constrained: bool) -> tuple[Tokens, PlainPredicateConfig]:
    """Draws a vocabulary and a predicate for it, whose code sometimes names one of its tokens outright."""
    tokens = draw(vocabularies())
    token = draw(st.sampled_from(sorted(tokens)))
    code = draw(st.one_of(st.sampled_from(CODE_FORMS), st.just(token), st.just({"any": [token, "HR"]})))
    if not constrained:
        return tokens, PlainPredicateConfig(code)
    flag = st.sampled_from([None, True, False])
    value_min, value_max = draw(st.one_of(st.none(), GRID)), draw(st.one_of(st.none(), GRID))
    if value_min is None and value_max is None:
        value_min = draw(GRID)
    return tokens, PlainPredicateConfig(code, value_min, value_max, draw(flag), draw(flag))


def aces_matched_code(predicate: PlainPredicateConfig, code: str) -> bool:
    """Whether ACES's own code test matches a code: its expression with the value constraint dropped."""
    return aces_satisfies(PlainPredicateConfig(predicate.code), [None], code=code) == [True]


def aces_value_verdicts(predicate: PlainPredicateConfig, interval: Interval) -> list[bool]:
    """ACES's value test alone, on values sampled across a bin, asked of a code the predicate names."""
    probe = PlainPredicateConfig(
        "PROBE",
        predicate.value_min,
        predicate.value_max,
        predicate.value_min_inclusive,
        predicate.value_max_inclusive,
    )
    values = samples(interval, predicate)
    assert values, f"no sample in non-empty bin {interval}"
    return aces_satisfies(probe, values, code="PROBE")


def matched_and_named(tokens: Tokens, predicate: PlainPredicateConfig) -> tuple[set[str], set[str]]:
    """The MEDS codes the predicate's code specification matches, and the tokens it names outright."""
    matched = {c for c in {base for base, _ in tokens.values()} if aces_matched_code(predicate, c)}
    return matched, {t for t in tokens if aces_matched_code(predicate, t)}


@settings(max_examples=200, deadline=None)
@given(drawn=resolutions(constrained=False), data=st.data())
def test_unconstrained_predicate_matches_every_bin_of_its_codes(drawn, data):
    """An unconstrained predicate matches every bin of every code it matches, plus the tokens it names."""
    tokens, predicate = drawn
    vocabulary = data.draw(st.permutations(sorted(tokens)))
    resolved = quantized_codes(predicate, vocabulary)

    assert resolved == sorted(set(resolved))
    assert set(resolved) <= set(tokens)

    matched, named = matched_and_named(tokens, predicate)
    through_code = {t for t, (base, _) in tokens.items() if base in matched}
    event(f"{len(matched)} of {len({base for base, _ in tokens.values()})} codes matched")
    event("names tokens beyond its codes" if named - through_code else "codes only")
    assert resolved == sorted(through_code | named)

    for token, (base, interval) in tokens.items():
        # the events a token stands for: its bin's values, or any value at all for a token denoting no bin
        values = [None, -FAR, 0.0, FAR] if interval is None else samples(interval, predicate)
        assert values, f"no sample in non-empty bin {token}"
        satisfied = aces_satisfies(predicate, values, code=base)
        if base in matched:  # taken through its code: ACES holds on every event the token stands for
            assert all(satisfied) and token in resolved, (token, predicate.code, values, satisfied)
        elif token in named:  # named outright: the token is the model's, not a MEDS code its events carry
            assert token in resolved and not any(satisfied), (token, predicate.code, values, satisfied)
        else:
            assert token not in resolved and not any(satisfied), (token, predicate.code, values, satisfied)

    # a bare token's events carry no binned value; ACES accepts a null value under an unconstrained
    # predicate (True) but not under a value constraint (null), which is why bare tokens join the bins
    # here and not in the value-constrained resolution
    for base in matched:
        assert aces_satisfies(PlainPredicateConfig(predicate.code), [None], code=base) == [True]
        assert aces_satisfies(PlainPredicateConfig(predicate.code, value_min=0), [None], code=base) == [None]


@settings(max_examples=300, deadline=None)
@given(drawn=resolutions(constrained=True), data=st.data())
def test_value_constrained_predicate_takes_the_bins_meeting_it(drawn, data):
    """A value constraint keeps the bins meeting it, and the named tokens of codes that have no bins."""
    tokens, predicate = drawn
    vocabulary = data.draw(st.permutations(sorted(tokens)))
    matched, named = matched_and_named(tokens, predicate)
    binned = {base for base, interval in tokens.values() if interval is not None}

    by_policy = {}
    for partial in ("include", "exclude"):
        expected = set()
        for token, (base, interval) in tokens.items():
            if interval is None:
                # a token denoting no bin carries no value the constraint can hold on, unless its code has
                # no bins at all, in which case it is taken with the constraint dropped
                if token in named and base not in binned:
                    expected.add(token)
                continue
            verdicts = aces_value_verdicts(predicate, interval)
            meets = all(verdicts) if partial == "exclude" else any(verdicts)
            if meets and (base in matched or token in named):
                expected.add(token)
        by_policy[partial] = quantized_codes(predicate, vocabulary, partial=partial)
        assert by_policy[partial] == sorted(expected), (partial, predicate.code, tokens)
        assert by_policy[partial] == sorted(set(by_policy[partial]))

    assert set(by_policy["exclude"]) <= set(by_policy["include"])
    exact = by_policy["include"] == by_policy["exclude"]
    event("exact (include == exclude)" if exact else "partly overlapping bins")
    beyond = named - {t for t, (base, _) in tokens.items() if base in matched}
    event("names tokens beyond its codes" if beyond else "codes only")
    kept = [t for t in by_policy["include"] if tokens[t][1] is None]
    event(f"{'keeps' if kept else 'keeps no'} token of a code without bins (the constraint dropped)")
    event(f"{'has' if any(t in LOOKALIKE_BINS for t in tokens) else 'has no'} bin-lookalike token")
