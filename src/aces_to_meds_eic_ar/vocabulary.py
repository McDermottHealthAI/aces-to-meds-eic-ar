"""Restrict the plain predicates of a task configuration to a model's code vocabulary.

An everything-is-code model can only emit the codes of its token vocabulary. This module rewrites each plain
predicate into the subset of vocabulary codes it matches (an exact code, a regex, or an ``any`` list),
resolves value constraints onto quantized value-bin codes (or drops them), and replaces predicates that match
nothing with a designated *marginal* sentinel code that the decoder reads as "behaves like a uniformly drawn
in-vocabulary code".

A *quantized* vocabulary, where a tokenizer folds a code's numeric value into the code itself
(``HR//value_[60.0,100.0)``), is read instead with ``quantized_codes``: a predicate resolves onto the bins of
the codes it matches rather than onto bare codes the vocabulary may not contain at all, and onto the tokens it
names outright, as a task written against the tokenizer's own vocabulary does.

This used to live in ``aces_relaxations`` and moved here when that package was trimmed to model-agnostic
structure for its public release: which codes a model can express is a property of the model, not of ACES.
"""

import math
import re
from collections.abc import Iterable
from typing import Literal, NamedTuple

from aces.config import PlainPredicateConfig, TaskExtractorConfig

MARGINAL_CODE = "_MARGINAL_"

UnmatchedPolicy = Literal["marginal", "keep", "error"]


def matching_codes(predicate: PlainPredicateConfig, vocabulary: Iterable[str]) -> list[str]:
    r"""Returns the vocabulary codes a plain predicate's code specification matches, sorted.

    Args:
        predicate: The plain predicate.
        vocabulary: The codes the model can express.

    Returns:
        The matching codes. An exact code matches itself; a ``regex`` is searched (not anchored) within each
        code, as ACES does; an ``any`` list matches its members.

    Examples:
        >>> vocab = ["ICD9//250.1", "ICD9//250.2", "ICD9//400", "MEDS_DEATH"]
        >>> matching_codes(PlainPredicateConfig("MEDS_DEATH"), vocab)
        ['MEDS_DEATH']
        >>> matching_codes(PlainPredicateConfig("MEDS_BIRTH"), vocab)
        []
        >>> matching_codes(PlainPredicateConfig(code={"regex": r"ICD9//250\..*"}), vocab)
        ['ICD9//250.1', 'ICD9//250.2']
        >>> matching_codes(PlainPredicateConfig(code={"any": ["ICD9//400", "ICD9//401"]}), vocab)
        ['ICD9//400']
        >>> matching_codes(PlainPredicateConfig(code={"all": ["ICD9//400"]}), vocab)
        Traceback (most recent call last):
            ...
        ValueError: Unsupported code specification: {'all': ['ICD9//400']}.

    This is literal code matching: a vocabulary that bins a code's values into codes of their own is not
    read as such, so an exact code matches its bare token alone and nothing if the vocabulary has no bare
    token for it (``quantized_codes`` is the reading that resolves a predicate onto the bins):

        >>> matching_codes(PlainPredicateConfig("HR"), ["HR", "HR//value_[60.0,inf)"])
        ['HR']
        >>> matching_codes(PlainPredicateConfig("HR"), ["HR//value_[60.0,inf)"])
        []
    """
    vocabulary = set(vocabulary)
    match predicate.code:
        case str() as code:
            matches = [code] if code in vocabulary else []
        case {"regex": pattern}:
            regex = re.compile(pattern)
            matches = [c for c in vocabulary if regex.search(c)]
        case {"any": codes}:
            matches = [c for c in codes if c in vocabulary]
        case other:
            raise ValueError(f"Unsupported code specification: {other}.")
    return sorted(matches)


VALUE_BIN = re.compile(r"^(?P<base>.*)//value_(?P<lo_br>[\[(])(?P<lo>[^,]+),(?P<hi>[^\])]+)(?P<hi_br>[\])])$")


def _parse_bound(text: str) -> float:
    text = text.strip().lower()
    if text in ("inf", "+inf"):
        return float("inf")
    if text == "-inf":
        return float("-inf")
    return float(text)


class _Interval(NamedTuple):
    """An interval of the real line.

    Build it with ``_interval`` so that an infinite end is always open.
    """

    lo: float
    lo_closed: bool
    hi: float
    hi_closed: bool


def _interval(lo: float, lo_closed: bool, hi: float, hi_closed: bool) -> _Interval:
    """Returns the interval, with infinite ends open (numeric values are finite).

    Examples:
        >>> _interval(float("-inf"), True, 60.0, False)
        _Interval(lo=-inf, lo_closed=False, hi=60.0, hi_closed=False)
    """
    return _Interval(lo, lo_closed and math.isfinite(lo), hi, hi_closed and math.isfinite(hi))


def _is_empty(interval: _Interval) -> bool:
    """Returns whether the interval contains no value.

    Examples:
        >>> _is_empty(_interval(5.0, True, 5.0, True)), _is_empty(_interval(5.0, True, 5.0, False))
        (False, True)
        >>> _is_empty(_interval(6.0, True, 5.0, True))
        True
    """
    return interval.lo > interval.hi or (
        interval.lo == interval.hi and not (interval.lo_closed and interval.hi_closed)
    )


def _intersection(a: _Interval, b: _Interval) -> _Interval:
    """Returns the intersection of two intervals (possibly empty).

    Examples:
        >>> _intersection(_interval(60.0, True, 100.0, False), _interval(100.0, True, 120.0, False))
        _Interval(lo=100.0, lo_closed=True, hi=100.0, hi_closed=False)
        >>> _intersection(_interval(60.0, True, 100.0, True), _interval(100.0, True, float("inf"), False))
        _Interval(lo=100.0, lo_closed=True, hi=100.0, hi_closed=True)
    """
    if a.lo == b.lo:
        lo, lo_closed = a.lo, a.lo_closed and b.lo_closed
    else:
        lo, lo_closed = max((a.lo, a.lo_closed), (b.lo, b.lo_closed))
    if a.hi == b.hi:
        hi, hi_closed = a.hi, a.hi_closed and b.hi_closed
    else:
        hi, hi_closed = min((a.hi, a.hi_closed), (b.hi, b.hi_closed))
    return _Interval(lo, lo_closed, hi, hi_closed)


def _constraint_interval(predicate: PlainPredicateConfig) -> _Interval:
    """Returns the values a predicate's value constraint admits, with ACES's inclusivity semantics.

    ACES's ``MEDS_eval_expr`` makes a bound inclusive only when its flag is truthy: unset (``None``) is
    exclusive.

    Examples:
        >>> _constraint_interval(PlainPredicateConfig("HR", value_min=100))
        _Interval(lo=100.0, lo_closed=False, hi=inf, hi_closed=False)
        >>> _constraint_interval(PlainPredicateConfig("HR", 60, 100, True, None))
        _Interval(lo=60.0, lo_closed=True, hi=100.0, hi_closed=False)
    """
    lo = float("-inf") if predicate.value_min is None else float(predicate.value_min)
    hi = float("inf") if predicate.value_max is None else float(predicate.value_max)
    return _interval(lo, bool(predicate.value_min_inclusive), hi, bool(predicate.value_max_inclusive))


def _value_bins(vocabulary: Iterable[str]) -> dict[str, list[tuple[str, _Interval]]]:
    """Returns the vocabulary's value-bin codes and their intervals, keyed by base code.

    A code that only looks like a value bin, because its bounds are not numbers, is an ordinary code: it is
    left out of the table rather than read as a malformed bin.

    Examples:
        >>> _value_bins(["HR", "HR//value_(-inf,60.0]", "HR//value_[60.0,100.0)"])
        {'HR': [('HR//value_(-inf,60.0]', _Interval(lo=-inf, lo_closed=False, hi=60.0, hi_closed=True)),
                ('HR//value_[60.0,100.0)', _Interval(lo=60.0, lo_closed=True, hi=100.0, hi_closed=False))]}
        >>> _value_bins(["NOTE//value_[low,high)", "HR//value_[60.0,100.0)"])
        {'HR': [('HR//value_[60.0,100.0)', _Interval(lo=60.0, lo_closed=True, hi=100.0, hi_closed=False))]}
    """
    bins: dict[str, list[tuple[str, _Interval]]] = {}
    for code in vocabulary:
        m = VALUE_BIN.match(code)
        if not m:
            continue
        try:
            lo, hi = _parse_bound(m["lo"]), _parse_bound(m["hi"])
        except ValueError:
            continue  # bounds that are not numbers: an ordinary code that happens to look like a bin
        bins.setdefault(m["base"], []).append((code, _interval(lo, m["lo_br"] == "[", hi, m["hi_br"] == "]")))
    return bins


def _check_partial(partial: str) -> None:
    """Validates a partial-overlap policy.

    Examples:
        >>> _check_partial("include") is None
        True
        >>> _check_partial("sometimes")
        Traceback (most recent call last):
            ...
        ValueError: Unknown partial policy 'sometimes'; expected one of ['include', 'exclude'].
    """
    if partial not in ("include", "exclude"):
        raise ValueError(f"Unknown partial policy '{partial}'; expected one of ['include', 'exclude'].")


def _meets(interval: _Interval, constraint: _Interval, partial: Literal["include", "exclude"]) -> bool:
    """Returns whether a bin meets a constraint: it lies inside it, or, under ``"include"``, overlaps it.

    A bin holding no value meets nothing.

    Examples:
        >>> cut, above_5 = _interval(0.0, True, 10.0, False), _interval(5.0, False, float("inf"), False)
        >>> _meets(cut, above_5, "include"), _meets(cut, above_5, "exclude")
        (True, False)
        >>> _meets(_interval(0.0, True, 5.0, False), _interval(-1.0, True, 5.0, True), "exclude")
        True
        >>> _meets(_interval(5.0, True, 5.0, False), _interval(0.0, True, 10.0, False), "include")
        False
    """
    if _is_empty(interval):
        return False
    meet = _intersection(interval, constraint)
    inside = meet == interval  # a non-empty interval equals its intersection iff it is a subset
    return inside or (partial == "include" and not _is_empty(meet))


def quantized_value_codes(
    predicate: PlainPredicateConfig,
    vocabulary: Iterable[str],
    partial: Literal["include", "exclude"] = "include",
) -> list[str]:
    r"""Returns the quantized value-bin codes a value-constrained plain predicate matches.

    Everything-is-code tokenizations join a code with a bin of its numeric value into one code, named like
    ``HR//value_[102.6,105.1)``. A predicate such as "``HR`` with value above 100" then corresponds to the set
    of ``HR`` bin codes whose interval lies in ``(100, inf)``.

    Both sides are read as intervals of the real line. The constraint uses ACES's semantics
    (``PlainPredicateConfig.MEDS_eval_expr``): a bound is inclusive only when its ``value_*_inclusive`` flag
    is truthy, so the default (``None``) is *exclusive* and ``value_min=100`` means ``> 100``. A bin uses its
    own brackets: ``[`` / ``]`` closed, ``(`` / ``)`` open. Infinite bounds (``-inf`` / ``inf``) are open
    whatever their bracket, as numeric values are finite. A bin is *inside* the constraint when every value in
    it satisfies the constraint, and *overlaps* it when some value in it does. A bin containing no value (like
    ``[5.0,5.0)``) matches nothing.

    Args:
        predicate: A plain predicate with ``value_min`` and / or ``value_max``.
        vocabulary: The codes the model can express.
        partial: What to do with a bin that only partly overlaps the constraint: include it (``"include"``, a
            weakening: every overlapping bin is returned) or exclude it (``"exclude"``, a strengthening: only
            bins inside the constraint are returned).

    Returns:
        The matching bin codes, sorted. A predicate without value constraints matches nothing here (use
        ``matching_codes``). The reading is exact when both ``partial`` policies return the same codes
        (every overlapping bin lies inside the constraint). Gaps in a bin tiling (values the constraint admits
        that no bin covers, which the model cannot emit) are not detected.

    Raises:
        ValueError: If ``partial`` is not ``"include"`` or ``"exclude"``.

    Examples:
        >>> vocab = [
        ...     "HR//value_[-inf,60.0)", "HR//value_[60.0,100.0)", "HR//value_[100.0,120.0)",
        ...     "HR//value_[120.0,inf)", "HR", "SBP//value_[90.0,140.0)",
        ... ]

    An unset inclusivity flag is exclusive: ``value_min=100`` means ``> 100``, which ``[100.0,120.0)`` only
    partly satisfies (100 is in the bin but fails the constraint):

        >>> quantized_value_codes(PlainPredicateConfig("HR", value_min=100), vocab)
        ['HR//value_[100.0,120.0)', 'HR//value_[120.0,inf)']
        >>> quantized_value_codes(PlainPredicateConfig("HR", value_min=100), vocab, partial="exclude")
        ['HR//value_[120.0,inf)']

    With ``value_min_inclusive=True`` it means ``>= 100``, which the bin satisfies entirely, so the reading is
    exact:

        >>> ge_100 = PlainPredicateConfig("HR", value_min=100, value_min_inclusive=True)
        >>> quantized_value_codes(ge_100, vocab)
        ['HR//value_[100.0,120.0)', 'HR//value_[120.0,inf)']
        >>> quantized_value_codes(ge_100, vocab, partial="exclude")
        ['HR//value_[100.0,120.0)', 'HR//value_[120.0,inf)']

    ``<= 60`` overlaps ``[60.0,100.0)`` at the single value 60; ``< 60`` does not overlap it at all:

        >>> le_60 = PlainPredicateConfig("HR", value_max=60, value_max_inclusive=True)
        >>> quantized_value_codes(le_60, vocab)
        ['HR//value_[-inf,60.0)', 'HR//value_[60.0,100.0)']
        >>> quantized_value_codes(le_60, vocab, partial="exclude")
        ['HR//value_[-inf,60.0)']
        >>> quantized_value_codes(PlainPredicateConfig("HR", value_max=60), vocab)
        ['HR//value_[-inf,60.0)']
        >>> quantized_value_codes(PlainPredicateConfig("HR", value_max=60), vocab, partial="exclude")
        ['HR//value_[-inf,60.0)']

    Two-sided constraints, a partly overlapping bin inside a range, and the ``regex`` / ``any`` code forms:

        >>> in_range = PlainPredicateConfig("HR", 60, 100, value_min_inclusive=True)
        >>> quantized_value_codes(in_range, vocab), quantized_value_codes(in_range, vocab, partial="exclude")
        (['HR//value_[60.0,100.0)'], ['HR//value_[60.0,100.0)'])
        >>> quantized_value_codes(PlainPredicateConfig("HR", value_min=110), vocab)
        ['HR//value_[100.0,120.0)', 'HR//value_[120.0,inf)']
        >>> quantized_value_codes(PlainPredicateConfig("HR", value_min=110), vocab, partial="exclude")
        ['HR//value_[120.0,inf)']
        >>> quantized_value_codes(PlainPredicateConfig(code={"regex": "^HR$"}, value_min=100), vocab)
        ['HR//value_[100.0,120.0)', 'HR//value_[120.0,inf)']
        >>> quantized_value_codes(PlainPredicateConfig(code={"any": ["HR", "SBP"]}, value_max=90), vocab)
        ['HR//value_[-inf,60.0)', 'HR//value_[60.0,100.0)']

    Bins use their own brackets. Under the upper-closed convention ``(lo,hi]``, ``> 100`` is exact and
    ``>= 100`` overlaps ``(60.0,100.0]`` at 100; a closed bin ``[60.0,100.0]`` likewise overlaps ``>= 100``:

        >>> upper_closed = ["HR//value_(-inf,60.0]", "HR//value_(60.0,100.0]", "HR//value_(100.0,inf)"]
        >>> quantized_value_codes(PlainPredicateConfig("HR", value_min=100), upper_closed, partial="exclude")
        ['HR//value_(100.0,inf)']
        >>> quantized_value_codes(PlainPredicateConfig("HR", value_min=100), upper_closed)
        ['HR//value_(100.0,inf)']
        >>> quantized_value_codes(ge_100, upper_closed)
        ['HR//value_(100.0,inf)', 'HR//value_(60.0,100.0]']
        >>> quantized_value_codes(ge_100, upper_closed, partial="exclude")
        ['HR//value_(100.0,inf)']
        >>> quantized_value_codes(ge_100, ["HR//value_[60.0,100.0]", "HR//value_(60.0,100.0)"])
        ['HR//value_[60.0,100.0]']
        >>> quantized_value_codes(le_60, upper_closed, partial="exclude")
        ['HR//value_(-inf,60.0]']

    Infinite bounds are open whatever their bracket, so ``[-inf,60.0)`` and ``[120.0,inf]`` lie inside
    ``> -inf`` and ``< inf``; a point bin ``[5.0,5.0]`` holds one value and an empty bin ``[5.0,5.0)`` none:

        >>> above_minus_inf = PlainPredicateConfig("HR", value_min=float("-inf"))
        >>> quantized_value_codes(above_minus_inf, vocab, partial="exclude")
        ['HR//value_[-inf,60.0)', 'HR//value_[100.0,120.0)',
         'HR//value_[120.0,inf)', 'HR//value_[60.0,100.0)']
        >>> below_inf = PlainPredicateConfig("HR", value_max=float("inf"))
        >>> quantized_value_codes(below_inf, ["HR//value_[120.0,inf]"], partial="exclude")
        ['HR//value_[120.0,inf]']
        >>> points = ["HR//value_[5.0,5.0]", "HR//value_[5.0,5.0)"]
        >>> quantized_value_codes(PlainPredicateConfig("HR", 5, 5, True, True), points, partial="exclude")
        ['HR//value_[5.0,5.0]']
        >>> quantized_value_codes(PlainPredicateConfig("HR", value_min=0), points, partial="include")
        ['HR//value_[5.0,5.0]']

    A token that only looks like a bin, because its bounds are not numbers, is an ordinary code rather than a
    malformed bin, so it is no bin of ``NOTE`` and no parse error either (``quantized_codes`` is the reading
    that matches it, as the code it is):

        >>> quantized_value_codes(PlainPredicateConfig("NOTE", value_min=1), ["NOTE//value_[low,high)"])
        []

    A predicate without value constraints matches nothing, and ``partial`` is validated:

        >>> quantized_value_codes(PlainPredicateConfig("HR"), vocab)
        []
        >>> quantized_value_codes(PlainPredicateConfig("HR", value_min=1), vocab, partial="sometimes")
        Traceback (most recent call last):
            ...
        ValueError: Unknown partial policy 'sometimes'; expected one of ['include', 'exclude'].
    """
    _check_partial(partial)
    if predicate.value_min is None and predicate.value_max is None:
        return []

    constraint = _constraint_interval(predicate)
    bins = _value_bins(vocabulary)

    out = []
    for base in matching_codes(PlainPredicateConfig(predicate.code), bins):
        for code, interval in bins[base]:
            if _meets(interval, constraint, partial):
                out.append(code)
    return sorted(out)


def quantized_codes(
    predicate: PlainPredicateConfig,
    vocabulary: Iterable[str],
    partial: Literal["include", "exclude"] = "include",
) -> list[str]:
    r"""Returns the codes a plain predicate resolves onto in a quantized (value-binned) vocabulary.

    An everything-is-code tokenizer joins a code with a bin of its numeric value into one code, named like
    ``HR//value_[102.6,105.1)``, and need not keep a bare token for the code itself. A predicate's code
    specification is therefore read twice: *directly*, against the whole vocabulary, bin tokens included, so
    that a predicate written against the tokenizer's own vocabulary reaches the tokens it names, matches with
    a regex, or lists; and as a *base code*, against the codes whose bins the vocabulary holds, so that ``HR``
    reaches ``HR``'s bins. A token that only looks like a bin, because its bounds are not numbers
    (``NOTE//value_[low,high)``), is an ordinary code: it is matched directly and never parsed.

    - A predicate with **no value constraint** takes every bin of every base code it matches, plus every
      token it matches directly. A code's bins partition that code's events, so "any ``HR`` event" is exactly
      "an ``HR`` event in one of ``HR``'s bins", together with an ``HR`` event carrying no binned value —
      what the bare token stands for, and which ACES's unconstrained predicate accepts (its expression is the
      code test alone, true even when ``numeric_value`` is null). This reading is exact: no assumption is
      made.
    - A predicate **with** a value constraint takes, of the bins of a base code it matches, those whose
      interval meets the constraint (``quantized_value_codes``, ``partial`` deciding a bin the constraint
      only cuts through). A directly matched bin token is read the same way, by its own interval. A directly
      matched token that is *not* a bin is taken only when its base code has no bins in the vocabulary, with
      the constraint dropped (a weakening): the bare token of a code that also has bins carries a null
      numeric value, which ACES's value expression does not satisfy — its expression is null, not true.

    Args:
        predicate: The plain predicate.
        vocabulary: The codes the model can express.
        partial: What to do with a bin that only partly overlaps a value constraint, as in
            ``quantized_value_codes``: include it (``"include"``, a weakening) or exclude it (``"exclude"``,
            a strengthening). The reading is exact when both policies return the same codes.

    Returns:
        The matching codes, sorted and without repetition. Empty if the predicate matches no code at all, or
        if a value constraint excludes every bin of every code it matches.

    Raises:
        ValueError: If ``partial`` is not ``"include"`` or ``"exclude"``.

    Examples:
        >>> vocab = ["HR", "HR//value_[-inf,100.0)", "HR//value_[100.0,inf)", "HRV", "SBP"]

    An unconstrained predicate takes ``HR``'s bins and its bare token, and matches ``HR``'s events even when
    the vocabulary keeps no bare token (what a real tokenizer's vocabulary looks like):

        >>> quantized_codes(PlainPredicateConfig("HR"), vocab)
        ['HR', 'HR//value_[-inf,100.0)', 'HR//value_[100.0,inf)']
        >>> quantized_codes(PlainPredicateConfig("HR"), [c for c in vocab if c != "HR"])
        ['HR//value_[-inf,100.0)', 'HR//value_[100.0,inf)']

    A ``regex`` or ``any`` predicate spanning a binned and an unbinned code takes the bins of the one and
    the bare code of the other:

        >>> quantized_codes(PlainPredicateConfig(code={"regex": "^HR"}), vocab)
        ['HR', 'HR//value_[-inf,100.0)', 'HR//value_[100.0,inf)', 'HRV']
        >>> quantized_codes(PlainPredicateConfig(code={"any": ["HR", "SBP"]}), vocab)
        ['HR', 'HR//value_[-inf,100.0)', 'HR//value_[100.0,inf)', 'SBP']

    A predicate written against the tokenized vocabulary names a bin token outright, matches one with a
    regex, or lists one beside a base code; each token is matched as the token it is:

        >>> quantized_codes(PlainPredicateConfig("HR//value_[100.0,inf)"), vocab)
        ['HR//value_[100.0,inf)']
        >>> quantized_codes(PlainPredicateConfig(code={"regex": "^HR//value_"}), vocab)
        ['HR//value_[-inf,100.0)', 'HR//value_[100.0,inf)']
        >>> quantized_codes(PlainPredicateConfig(code={"any": ["HR//value_[100.0,inf)", "SBP"]}), vocab)
        ['HR//value_[100.0,inf)', 'SBP']

    A value constraint restricts a binned code to the bins meeting it and drops its bare token, while an
    unbinned code keeps its bare token with the constraint dropped:

        >>> quantized_codes(PlainPredicateConfig(code={"regex": "^HR"}, value_min=100), vocab)
        ['HR//value_[100.0,inf)', 'HRV']
        >>> quantized_codes(PlainPredicateConfig("DBP", value_min=100), vocab)
        []
        >>> quantized_codes(PlainPredicateConfig("HR", value_min=200), ["HR//value_[0.0,100.0)"])
        []

    The bare token of a code that also has bins is taken without a value constraint and dropped under one:
    its events carry no binned value, and ACES's value expression is null, not true, for a null value:

        >>> quantized_codes(PlainPredicateConfig("HR"), vocab)
        ['HR', 'HR//value_[-inf,100.0)', 'HR//value_[100.0,inf)']
        >>> quantized_codes(PlainPredicateConfig("HR", value_min=100), vocab)
        ['HR//value_[100.0,inf)']

    A directly matched bin token is read by its own interval, so ``partial`` decides one the constraint only
    cuts through, just as it does for a bin reached through its base code:

        >>> cut = PlainPredicateConfig("HR//value_[-inf,100.0)", value_min=50)
        >>> quantized_codes(cut, vocab), quantized_codes(cut, vocab, partial="exclude")
        (['HR//value_[-inf,100.0)'], [])

    A token whose bounds are not numbers is an ordinary code. It is never parsed, so it does not disturb the
    resolution of other predicates, and under a value constraint it behaves like any other code without bins:

        >>> noted = [*vocab, "NOTE//value_[low,high)"]
        >>> quantized_codes(PlainPredicateConfig("HR"), noted)
        ['HR', 'HR//value_[-inf,100.0)', 'HR//value_[100.0,inf)']
        >>> quantized_codes(PlainPredicateConfig(code={"regex": "^NOTE"}), noted)
        ['NOTE//value_[low,high)']
        >>> quantized_codes(PlainPredicateConfig(code={"regex": "^NOTE"}, value_min=1), noted)
        ['NOTE//value_[low,high)']

    ``partial`` is validated whether or not the predicate constrains a value:

        >>> quantized_codes(PlainPredicateConfig("HR"), vocab, partial="sometimes")
        Traceback (most recent call last):
            ...
        ValueError: Unknown partial policy 'sometimes'; expected one of ['include', 'exclude'].
    """
    _check_partial(partial)
    vocabulary = list(vocabulary)
    bins = _value_bins(vocabulary)
    spec = PlainPredicateConfig(predicate.code)
    direct = matching_codes(spec, vocabulary)  # the whole vocabulary, bin tokens included
    base = matching_codes(spec, bins)  # the base codes whose bins the specification reaches

    if predicate.value_min is None and predicate.value_max is None:
        return sorted({*(code for b in base for code, _ in bins[b]), *direct})

    constraint = _constraint_interval(predicate)
    intervals = {code: interval for per_base in bins.values() for code, interval in per_base}
    out = {code for b in base for code, interval in bins[b] if _meets(interval, constraint, partial)}
    for code in direct:
        if code in intervals:
            if _meets(intervals[code], constraint, partial):
                out.add(code)
        elif code not in bins:  # a code of its own, and one the vocabulary bins nowhere: drop the constraint
            out.add(code)
    return sorted(out)


def vocabulary_matches(
    task_cfg: TaskExtractorConfig, vocabulary: Iterable[str], quantized_values: bool = False
) -> dict[str, list[str]]:
    """Returns, for each plain predicate, the vocabulary codes it matches.

    Args:
        task_cfg: The task configuration.
        vocabulary: The codes the model can express.
        quantized_values: Whether to read the vocabulary as quantized, resolving each predicate onto value-bin
            codes with ``quantized_codes`` — the same resolution ``restrict_to_vocabulary`` rewrites with, so
            that a caller deciding "does this predicate match anything the model can emit" answers the
            question the rewriter answers.

    Returns:
        The matching codes per predicate name, sorted. A predicate whose list is empty matches nothing the
        model can emit.

    Examples:
        >>> vocabulary_matches(sample_ACES_cfg, ["ICU_ADMISSION", "MEDS_DEATH", "LAB//A"])
        {'icu_admission': ['ICU_ADMISSION'], 'icu_discharge': [], 'death': ['MEDS_DEATH']}

    A vocabulary that bins a code's values without keeping a bare token for it matches that code only under
    the quantized reading:

        >>> binned = ["ICU_ADMISSION//value_[0.0,inf)", "MEDS_DEATH"]
        >>> vocabulary_matches(sample_ACES_cfg, binned)["icu_admission"]
        []
        >>> vocabulary_matches(sample_ACES_cfg, binned, quantized_values=True)["icu_admission"]
        ['ICU_ADMISSION//value_[0.0,inf)']
    """
    vocabulary = list(vocabulary)
    resolve = quantized_codes if quantized_values else matching_codes
    return {name: resolve(pred, vocabulary) for name, pred in task_cfg.plain_predicates.items()}


def restrict_to_vocabulary(
    task_cfg: TaskExtractorConfig,
    vocabulary: Iterable[str],
    unmatched: UnmatchedPolicy = "marginal",
    marginal_code: str = MARGINAL_CODE,
    drop_value_constraints: bool = True,
    quantized_values: bool = False,
) -> TaskExtractorConfig:
    r"""Rewrites every plain predicate into the vocabulary codes it matches.

    The configuration is modified in place and returned. Predicates matching one code become that code;
    predicates matching several become an ``any`` list; predicates matching none are handled per
    ``unmatched``.

    Args:
        task_cfg: The task configuration to modify.
        vocabulary: The codes the model can express.
        unmatched: What to do with predicates matching no vocabulary code: replace their code with
            ``marginal_code`` (``"marginal"``), leave them untouched (``"keep"``), or raise (``"error"``). A
            kept predicate keeps its value constraint too, so it still matches no event the model emits.
        marginal_code: The sentinel code standing in for unmatched predicates.
        drop_value_constraints: Whether to drop ``value_min`` / ``value_max`` bounds of the predicates this
            rewrites (a weakening). If ``False``, predicates with value bounds raise.
        quantized_values: Whether to read the vocabulary as quantized, resolving *every* predicate onto its
            value-bin codes with ``quantized_codes`` instead of dropping value constraints. Resolution is per
            matched code: a value-constrained predicate takes the bins overlapping its constraint (bins partly
            overlapping it included, a weakening) and not that code's bare token, while an unconstrained
            predicate takes all of the code's bins and its bare token, which is exact — a code's bins
            partition that code's events. A matched code with no bins contributes its bare code, a value
            constraint on it dropped (a weakening). A predicate's code specification is matched against the
            vocabulary's tokens themselves too, so one naming a bin token — as a task written against the
            tokenizer's own vocabulary does — resolves onto that token. A predicate resolved this way carries
            no value constraint; one that resolves to nothing (no matching code, or bins none of which
            overlap its constraint) is handled per ``unmatched``.

    Returns:
        The modified configuration.

    Raises:
        ValueError: Per ``unmatched`` and ``drop_value_constraints``.

    Examples:
        >>> from aces.config import DerivedPredicateConfig, EventConfig, WindowConfig
        >>> from aces_relaxations import print_ACES
        >>> def make_cfg():
        ...     return TaskExtractorConfig(
        ...         predicates={
        ...             "admission": PlainPredicateConfig("ADMISSION"),
        ...             "dm": PlainPredicateConfig(code={"regex": r"ICD9//250\..*"}),
        ...             "high_glucose": PlainPredicateConfig("LAB//GLUCOSE", value_min=200),
        ...             "death": PlainPredicateConfig("MEDS_DEATH"),
        ...             "dm_or_death": DerivedPredicateConfig("or(dm, death)"),
        ...         },
        ...         trigger=EventConfig("admission"),
        ...         windows={
        ...             "input": WindowConfig("trigger", "start + 1d", True, True, index_timestamp="end"),
        ...             "target": WindowConfig(
        ...                 "input.end", "start + 30d", False, True, label="dm_or_death",
        ...                 has={"high_glucose": "(None, 0)"},
        ...             ),
        ...         },
        ...     )
        >>> vocab = ["ADMISSION", "ICD9//250.1", "ICD9//250.2", "LAB//GLUCOSE"]
        >>> cfg = restrict_to_vocabulary(make_cfg(), vocab)
        >>> for name, pred in cfg.plain_predicates.items(): print(f"{name}: {pred.code} {pred.value_min}")
        admission: ADMISSION None
        dm: {'any': ['ICD9//250.1', 'ICD9//250.2']} None
        high_glucose: LAB//GLUCOSE None
        death: _MARGINAL_ None

    The derived predicates and windows are untouched, so the configuration remains valid:

        >>> print_ACES(cfg)
        trigger
        └── (+1 day, 0:00:00) input.end; **Prediction Time**
            └── (+30 days, 0:00:00) target.end (no high_glucose); **Label: Presence of dm_or_death**

    Other policies:

        >>> cfg = restrict_to_vocabulary(make_cfg(), vocab, unmatched="keep")
        >>> cfg.plain_predicates["death"].code
        'MEDS_DEATH'
        >>> restrict_to_vocabulary(make_cfg(), vocab, unmatched="error")
        Traceback (most recent call last):
            ...
        ValueError: Predicates match no vocabulary code: ['death'].
        >>> restrict_to_vocabulary(make_cfg(), vocab, drop_value_constraints=False)
        Traceback (most recent call last):
            ...
        ValueError: Predicates have value constraints, which cannot be expressed: ['high_glucose'].

    With ``quantized_values``, a value-constrained predicate becomes the value-bin codes it matches:

        >>> def glucose(cfg): return cfg.plain_predicates["high_glucose"]
        >>> binned = ["ADMISSION", "LAB//GLUCOSE//value_[0.0,200.0)", "LAB//GLUCOSE//value_[200.0,inf)"]
        >>> cfg = restrict_to_vocabulary(make_cfg(), binned, quantized_values=True)
        >>> glucose(cfg).code, glucose(cfg).value_min
        ('LAB//GLUCOSE//value_[200.0,inf)', None)

    A value-constrained predicate whose code has no value-bin codes but is itself in the vocabulary resolves
    onto that bare code with the constraint dropped, rather than matching nothing:

        >>> cfg = restrict_to_vocabulary(make_cfg(), vocab, quantized_values=True)
        >>> glucose(cfg).code, glucose(cfg).value_min
        ('LAB//GLUCOSE', None)

    Resolution is per matched code: for a value-constrained predicate, bins for a code that has them (never
    its bare code), the bare code for one that has none:

        >>> cfg = make_cfg()
        >>> glucose(cfg).code = {"regex": "^LAB//"}
        >>> cfg = restrict_to_vocabulary(cfg, [*binned, "LAB//GLUCOSE", "LAB//K"], quantized_values=True)
        >>> glucose(cfg).code, glucose(cfg).value_min
        ({'any': ['LAB//GLUCOSE//value_[200.0,inf)', 'LAB//K']}, None)

    An *unconstrained* predicate is resolved too, onto every bin of every code it matches plus any bare code:
    a code's bins partition that code's events, so "any glucose measurement" is exactly "a glucose
    measurement in one of glucose's bins". This is exact, not a weakening. Left to plain code matching it
    would find nothing in a vocabulary that bins a code without keeping a bare token for it — what a real
    tokenizer produces — and be read as out of vocabulary:

        >>> def unconstrained_cfg():
        ...     cfg = make_cfg()
        ...     glucose(cfg).value_min = None
        ...     return cfg
        >>> glucose(restrict_to_vocabulary(unconstrained_cfg(), binned, quantized_values=True)).code
        {'any': ['LAB//GLUCOSE//value_[0.0,200.0)', 'LAB//GLUCOSE//value_[200.0,inf)']}
        >>> glucose(restrict_to_vocabulary(unconstrained_cfg(), binned)).code
        '_MARGINAL_'

    A bare token in the vocabulary joins the bins, since its events are events of the code too:

        >>> with_bare = [*binned, "LAB//GLUCOSE"]
        >>> glucose(restrict_to_vocabulary(unconstrained_cfg(), with_bare, quantized_values=True)).code
        {'any': ['LAB//GLUCOSE', 'LAB//GLUCOSE//value_[0.0,200.0)', 'LAB//GLUCOSE//value_[200.0,inf)']}

    A task written against the tokenized vocabulary names a bin token itself; it resolves onto that token,
    not onto the sentinel:

        >>> cfg = make_cfg()
        >>> glucose(cfg).code, glucose(cfg).value_min = "LAB//GLUCOSE//value_[200.0,inf)", None
        >>> glucose(restrict_to_vocabulary(cfg, binned, quantized_values=True)).code
        'LAB//GLUCOSE//value_[200.0,inf)'

    A predicate matching nothing keeps its code *and* its value constraint under ``unmatched="keep"``, so it
    still matches no event the model emits; under ``"marginal"`` it becomes the sentinel. That includes a code
    whose bins all lie outside the constraint:

        >>> no_glucose = ["ADMISSION", "ICD9//250.1"]
        >>> low_bins = ["ADMISSION", "LAB//GLUCOSE//value_[0.0,150.0)"]
        >>> for vocabulary, quantized in [(no_glucose, False), (no_glucose, True), (low_bins, True)]:
        ...     for policy in ("keep", "marginal"):
        ...         cfg = restrict_to_vocabulary(
        ...             make_cfg(), vocabulary, unmatched=policy, quantized_values=quantized
        ...         )
        ...         print(policy, glucose(cfg).code, glucose(cfg).value_min)
        keep LAB//GLUCOSE 200
        marginal _MARGINAL_ None
        keep LAB//GLUCOSE 200
        marginal _MARGINAL_ None
        keep LAB//GLUCOSE 200
        marginal _MARGINAL_ None

        >>> restrict_to_vocabulary(make_cfg(), vocab, unmatched="sometimes")
        Traceback (most recent call last):
            ...
        ValueError: Unknown unmatched policy 'sometimes'; expected one of ['marginal', 'keep', 'error'].
    """
    if unmatched not in ("marginal", "keep", "error"):
        raise ValueError(
            f"Unknown unmatched policy '{unmatched}'; expected one of ['marginal', 'keep', 'error']."
        )

    vocabulary = list(vocabulary)
    matches = vocabulary_matches(task_cfg, vocabulary, quantized_values=quantized_values)

    with_values = [
        n for n, p in task_cfg.plain_predicates.items() if p.value_min is not None or p.value_max is not None
    ]
    if quantized_values:
        drop_value_constraints = True
    if with_values and not drop_value_constraints:
        raise ValueError(f"Predicates have value constraints, which cannot be expressed: {with_values}.")

    unmatched_names = [n for n, m in matches.items() if not m]
    if unmatched_names and unmatched == "error":
        raise ValueError(f"Predicates match no vocabulary code: {unmatched_names}.")

    for name, pred in task_cfg.plain_predicates.items():
        codes = matches[name]
        if codes:
            pred.code = codes[0] if len(codes) == 1 else {"any": codes}
        elif unmatched == "marginal":
            pred.code = marginal_code
        else:
            # kept as is, value constraint included: it matches no event the model emits
            continue

        if drop_value_constraints:
            pred.value_min = None
            pred.value_max = None
            pred.value_min_inclusive = None
            pred.value_max_inclusive = None

    return task_cfg
