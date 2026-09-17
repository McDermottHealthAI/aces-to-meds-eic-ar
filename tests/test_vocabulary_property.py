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

A second property covers the *unconstrained* predicates that :func:`~aces_to_meds_eic_ar.quantized_codes`
resolves for the same vocabularies: a predicate with no value constraint must match every bin of every code
it matches, plus those codes' bare tokens, because a code's bins partition that code's events. It is
cross-checked the same way: a token is returned iff ACES's predicate holds on every event that token stands
for — for a bare token, an event whose ``numeric_value`` is null, which an unconstrained predicate accepts
(ACES yields ``True``) and a value-constrained one does not (ACES yields null).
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
    others = ["HR", "SBP//value_[-inf,inf)", "HRV//value_[0.0,1.0)"]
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


# the MEDS codes the drawn vocabularies' tokens stand for, and the extra tokens beyond the ``HR`` tiling:
# each token maps to the code its events carry and the value bin it denotes (``None`` for a bare token)
BASE_CODES = ["HR", "SBP", "HRV", "MEDS_DEATH"]
EXTRA_TOKENS: dict[str, tuple[str, Interval | None]] = {
    "HR": ("HR", None),
    "SBP": ("SBP", None),
    "SBP//value_[0.0,140.0)": ("SBP", Interval(0.0, True, 140.0, False)),
    "HRV": ("HRV", None),
    "HRV//value_[0.0,1.0)": ("HRV", Interval(0.0, True, 1.0, False)),
    "MEDS_DEATH": ("MEDS_DEATH", None),
}
UNCONSTRAINED_CODES = [
    "HR",
    "MEDS_DEATH",
    {"regex": "^HR$"},
    {"regex": "^HR"},
    {"regex": "^(HR|MEDS_DEATH)$"},
    {"any": ["HR", "HRV"]},
    {"any": ["SBP", "XX"]},
]


@st.composite
def vocabularies(draw) -> dict[str, tuple[str, Interval | None]]:
    """Draws a vocabulary: an ``HR`` tiling plus a subset of the extra tokens, with what each stands for."""
    tokens = {code: ("HR", interval) for code, interval in draw(tilings()).items()}
    for code in draw(st.lists(st.sampled_from(sorted(EXTRA_TOKENS)), unique=True)):
        tokens[code] = EXTRA_TOKENS[code]
    return tokens


@settings(max_examples=200, deadline=None)
@given(tokens=vocabularies(), code=st.sampled_from(UNCONSTRAINED_CODES), data=st.data())
def test_unconstrained_predicate_matches_every_bin_of_its_codes(tokens, code, data):
    """An unconstrained predicate matches every bin of every code it matches, plus those bare codes."""
    predicate = PlainPredicateConfig(code)
    vocabulary = data.draw(st.permutations(sorted(tokens)))
    resolved = quantized_codes(predicate, vocabulary)

    assert resolved == sorted(resolved)
    assert set(resolved) <= set(tokens)

    # which MEDS codes the predicate matches is ACES's own question, asked of ACES
    matched = {c for c in BASE_CODES if aces_satisfies(predicate, [None], code=c) == [True]}
    event(f"{len(matched)} of {len(BASE_CODES)} codes matched")
    event("bins only" if not (set(tokens) & set(BASE_CODES)) else "bins and bare codes")
    assert resolved == sorted(t for t, (base, _) in tokens.items() if base in matched)

    for token, (base, interval) in tokens.items():
        # the events a token stands for: its bin's values, or any value at all for a bare token
        values = [None, -FAR, 0.0, FAR] if interval is None else samples(interval, predicate)
        assert values, f"no sample in non-empty bin {token}"
        satisfied = aces_satisfies(predicate, values, code=base)
        assert all(satisfied) == (token in resolved), (token, code, values, satisfied)
        assert any(satisfied) == (token in resolved), (token, code, values, satisfied)

    # a bare token's events carry no binned value; ACES accepts a null value under an unconstrained
    # predicate (True) but not under a value constraint (null), which is why bare tokens join the bins
    # here and not in the value-constrained resolution
    for base in matched:
        assert aces_satisfies(PlainPredicateConfig(code), [None], code=base) == [True]
        assert aces_satisfies(PlainPredicateConfig(code, value_min=0), [None], code=base) == [None]
