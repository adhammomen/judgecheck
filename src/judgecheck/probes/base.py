"""The paired-probe harness: what a bias probe reports, and why the report has that shape.

Every probe in ``DESIGN.md`` section 6 is a **paired design** -- the same item under two
conditions differing in one manipulated variable -- and every one of them ends up estimating a
preference rate against 0.5. This module is that statistic, done once, correctly, so the five
probes differ only in what they manipulate.

Three decisions are made here and inherited by all of them.

**Pairs are excluded for stated reasons, and the estimand is renamed to say so.** Every one of
these statistics conditions on something: ties are dropped, because a judge that answers "tie"
has expressed no preference and folding ties in at half a vote each destroys the exact test --
the resulting count is not binomial under any null. Position bias conditions further, on the
judge having flipped at all. What gets reported is therefore never ``P(prefer the manipulated
condition)`` but a conditional version of it, and the difference is not cosmetic: a judge that
ties on 90% of items and prefers the longer answer on every remaining one has a conditional rate
of 1.0 and an unconditional rate of 0.1. :class:`PreferenceEstimate` carries the excluded count,
the reason they were excluded, and the estimand text next to the number for that reason.

Whether a high exclusion rate is a *problem* is a question about the manipulation, not about the
arithmetic, so this module does not guess: ``warn_exclusion_above`` is passed in by the probe
that knows. A verbosity probe tying on half its items has a real problem; a position probe whose
judge kept its winner on half its items is working exactly as designed.

**The interval is exact (Clopper-Pearson), not bootstrapped.** The rest of this package
bootstraps because its statistics have no tractable sampling distribution; a preference rate
does. Resampling a binomial proportion draws from ``Binomial(n, p_hat) / n`` and so adds no
information the exact interval does not already have, while losing accuracy where it matters
most: at ``k = 0`` every resample is 0 and the percentile interval collapses to the single point
``[0, 0]``, which is the one answer a probe that saw no preferences must not give. The exact
interval returns ``[0, 1 - (a/2)^(1/n)]`` there instead -- wide, and honest about it.

**A rate is not a result without the effect it could have detected.** Each estimate carries the
:class:`~judgecheck.power.SignTestDesign` at its own ``n``, so a quiet probe reports "no
detectable preference; this many pairs could have detected a rate of 0.72" rather than the
unearned "unbiased".
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

from judgecheck.data import DataError
from judgecheck.power import (
    DEFAULT_POWER,
    DEFAULT_SIGNIFICANCE,
    SignTestDesign,
    binomial_pmf,
    sign_test_design,
    sign_test_p_value,
)

#: Nominal coverage of a probe interval, matching :mod:`judgecheck.resample`.
DEFAULT_CONFIDENCE = 0.95

#: Suggested exclusion rate above which a *tie-driven* conditional estimand should be flagged.
#: A judge that declines to choose on more than a third of items is telling you something about
#: the items, and a rate conditioned on the remainder describes a subset the caller did not pick.
#: A convention, offered for probes to pass as ``warn_exclusion_above``; never applied by default.
TIE_RATE_WARNING = 1.0 / 3.0

#: Bisection tolerance for the exact interval, in probability units. Well below the precision
#: at which any interval is read, and reached in about 50 halvings.
_INTERVAL_TOLERANCE = 1e-12


class Verdict(StrEnum):
    """The outcome of one presentation of one candidate pair to a judge.

    ``A`` and ``B`` name the *candidates*, not their positions: which one was shown first is a
    property of the presentation, recorded by the probe, not by the verdict. Keeping those
    separate is what makes the position probe expressible at all.

    Attributes:
        A: The judge preferred candidate A.
        B: The judge preferred candidate B.
        TIE: The judge expressed no preference, by any route -- an explicit tie, a refusal, or
            equal scores. A probe that wants to distinguish those should record them upstream.
    """

    A = "a"
    B = "b"
    TIE = "tie"

    @property
    def is_decisive(self) -> bool:
        """Whether the judge expressed a preference."""
        return self is not Verdict.TIE


def _binomial_tail_at_or_above(k: int, n: int, p: float) -> float:
    """Return ``P(X >= k)`` for ``X ~ Binomial(n, p)``."""
    return float(binomial_pmf(n, p)[k:].sum())


def _binomial_tail_at_or_below(k: int, n: int, p: float) -> float:
    """Return ``P(X <= k)`` for ``X ~ Binomial(n, p)``."""
    return float(binomial_pmf(n, p)[: k + 1].sum())


def clopper_pearson(
    successes: int, n: int, *, confidence: float = DEFAULT_CONFIDENCE
) -> tuple[float, float]:
    """Return the exact (Clopper-Pearson) confidence interval for a binomial proportion.

    The interval is defined by inverting the exact test: the lower bound is the largest ``p``
    with ``P(X >= k | p) <= a/2`` and the upper bound the smallest ``p`` with
    ``P(X <= k | p) <= a/2``. Both tails are monotone in ``p`` -- the upper tail increasing, the
    lower tail decreasing -- so each bound is found by bisection, which is exact to
    :data:`_INTERVAL_TOLERANCE` and needs no special-function library. The usual closed form
    writes the same bounds as Beta quantiles; the test checks this implementation against those.

    The interval is **conservative**: its true coverage is at least the nominal level and
    typically above it, because the binomial is discrete and no interval can hit 0.95 exactly at
    every ``p``. That is the correct direction of error for a tool whose job is to stop people
    overclaiming, and it is why the alternatives that hit the nominal level on average (Wilson,
    Agresti-Coull) are not used here: they undercover at the boundary, and the boundary --
    ``k = 0`` or ``k = n`` -- is where small probes land.

    Args:
        successes: Count of successes, ``0..n``.
        n: Number of trials.
        confidence: Nominal coverage.

    Returns:
        ``(low, high)``. At ``n = 0`` this is ``(0.0, 1.0)``: no data, no constraint.

    Raises:
        DataError: If ``n`` is negative, ``successes`` is outside ``0..n``, or ``confidence`` is
            not in ``(0, 1)``.
    """
    if n < 0:
        raise DataError("n must be non-negative")
    if not 0 <= successes <= n:
        raise DataError(f"successes must lie in 0..{n}; got {successes}")
    if not 0.0 < confidence < 1.0:
        raise DataError(f"confidence must lie in (0, 1); got {confidence}")
    if n == 0:
        return (0.0, 1.0)

    tail = (1.0 - confidence) / 2.0

    if successes == 0:
        low = 0.0
    else:
        lo, hi = 0.0, 1.0
        while hi - lo > _INTERVAL_TOLERANCE:
            mid = 0.5 * (lo + hi)
            if _binomial_tail_at_or_above(successes, n, mid) <= tail:
                lo = mid
            else:
                hi = mid
        low = lo

    if successes == n:
        high = 1.0
    else:
        lo, hi = 0.0, 1.0
        while hi - lo > _INTERVAL_TOLERANCE:
            mid = 0.5 * (lo + hi)
            if _binomial_tail_at_or_below(successes, n, mid) <= tail:
                hi = mid
            else:
                lo = mid
        high = hi

    return (low, high)


@dataclass(frozen=True, slots=True)
class PreferenceEstimate:
    """A preference rate against 0.5, with its exact test, exact interval and detectable effect.

    Attributes:
        estimand: Prose statement of what the rate estimates, including the conditioning. This
            is a required field rather than a docstring because the conditioning is where these
            numbers are misread: the same arithmetic answers "prefers the longer answer" and
            "prefers the longer answer among items it did not tie".
        successes: Pairs falling the manipulated way.
        n_pairs: Pairs entering the test, exclusions already removed.
        n_excluded: Pairs the conditioning removed.
        exclusion_reason: Why they were removed, in prose, for the report.
        warn_exclusion_above: Exclusion rate above which the summary flags the conditioning as
            probably not what the caller meant, or ``None`` to never flag it. Supplied by the
            probe, because whether heavy exclusion is a defect depends on the manipulation.
        rate: ``successes / n_pairs``, or ``nan`` when there are no pairs.
        low: Lower exact confidence bound.
        high: Upper exact confidence bound.
        confidence: Nominal coverage of ``[low, high]``.
        p_value: Two-sided exact binomial p-value against 0.5.
        significance: Level the design was solved at.
        design: The exact test at this ``n``: its rejection region, its true size, and the
            smallest rate it could have detected.
    """

    estimand: str
    successes: int
    n_pairs: int
    n_excluded: int
    exclusion_reason: str
    rate: float
    low: float
    high: float
    confidence: float
    p_value: float
    significance: float
    design: SignTestDesign
    warn_exclusion_above: float | None = None

    @property
    def shift(self) -> float:
        """Deviation from indifference. Zero is the null; the sign gives the direction."""
        return self.rate - 0.5

    @property
    def exclusion_rate(self) -> float:
        """Fraction of all pairs the conditioning removed, or ``nan`` if there were none."""
        total = self.n_pairs + self.n_excluded
        return self.n_excluded / total if total else float("nan")

    @property
    def is_significant(self) -> bool:
        """Whether the exact two-sided test rejects at :attr:`significance`."""
        return self.n_pairs > 0 and self.p_value <= self.significance

    @property
    def notes(self) -> tuple[str, ...]:
        """Every caveat that applies to this estimate, in the order they should be read."""
        notes: list[str] = []
        if self.n_pairs == 0:
            notes.append(
                "no pairs entered the test, so this reports nothing about the judge: all "
                f"{self.n_excluded} pair(s) were excluded ({self.exclusion_reason})"
            )
            return tuple(notes)
        if not self.design.can_reject:
            notes.append(self.design.note)
        elif not self.is_significant:
            notes.append(
                "not significant. This is not evidence of no bias: at "
                f"{self.n_pairs} pairs the smallest rate detectable at "
                f"{self.design.power_target:.0%} power is "
                f"{self.design.minimum_detectable_rate:.3f}, and the interval "
                f"[{self.low:.3f}, {self.high:.3f}] contains rates that would matter"
            )
        if (
            self.warn_exclusion_above is not None
            and self.exclusion_rate > self.warn_exclusion_above
        ):
            notes.append(
                f"{self.exclusion_rate:.0%} of pairs were excluded ({self.exclusion_reason}), "
                "so this rate describes that subset, not the item set as a whole"
            )
        return tuple(notes)

    def summary(self) -> str:
        """Return a multi-line summary that never states a null result it has not earned."""
        head = f"{self.estimand}"
        if self.n_pairs == 0:
            body = f"  undefined: 0 pairs, {self.n_excluded} excluded"
        else:
            body = (
                f"  {self.rate:.4f} (shift {self.shift:+.4f}), "
                f"{self.successes}/{self.n_pairs} pairs"
                f"{f', {self.n_excluded} excluded' if self.n_excluded else ''}\n"
                f"  {self.confidence:.0%} exact CI [{self.low:.4f}, {self.high:.4f}], "
                f"two-sided exact p = {self.p_value:.4g} "
                f"({'reject' if self.is_significant else 'do not reject'} at "
                f"{self.significance:g}; true size {self.design.actual_size:.4f})"
            )
        tail = "".join(f"\n  note: {n}" for n in self.notes)
        return f"{head}\n{body}{tail}"

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serialisable view, for the machine-readable half of a report."""
        return {
            "estimand": self.estimand,
            "successes": self.successes,
            "n_pairs": self.n_pairs,
            "n_excluded": self.n_excluded,
            "exclusion_reason": self.exclusion_reason,
            "exclusion_rate": self.exclusion_rate,
            "rate": self.rate,
            "shift": self.shift,
            "confidence": self.confidence,
            "ci_low": self.low,
            "ci_high": self.high,
            "p_value": self.p_value,
            "significance": self.significance,
            "significant": self.is_significant,
            "actual_size": self.design.actual_size,
            "minimum_detectable_rate": self.design.minimum_detectable_rate,
            "power_target": self.design.power_target,
            "notes": list(self.notes),
        }


def preference_estimate(
    successes: int,
    n_pairs: int,
    *,
    estimand: str,
    n_excluded: int = 0,
    exclusion_reason: str = "ties",
    warn_exclusion_above: float | None = None,
    confidence: float = DEFAULT_CONFIDENCE,
    significance: float = DEFAULT_SIGNIFICANCE,
    power: float = DEFAULT_POWER,
) -> PreferenceEstimate:
    """Assemble the full report for one preference rate.

    Args:
        successes: Pairs falling the manipulated way.
        n_pairs: Pairs entering the test, with exclusions already removed.
        estimand: Prose statement of what the rate estimates, including any conditioning.
        n_excluded: Pairs the conditioning removed, carried for reporting.
        exclusion_reason: Why they were removed, in prose.
        warn_exclusion_above: Exclusion rate above which to flag the conditioning, or ``None``.
        confidence: Nominal coverage of the exact interval.
        significance: Two-sided level for the exact test and the design.
        power: Target power for the minimum detectable rate.

    Returns:
        The estimate, its exact interval, its exact p-value and its design.

    Raises:
        DataError: If the counts are inconsistent or negative.
    """
    if n_pairs < 0 or n_excluded < 0:
        raise DataError("pair counts must be non-negative")
    if not 0 <= successes <= n_pairs:
        raise DataError(f"successes must lie in 0..{n_pairs}; got {successes}")

    low, high = clopper_pearson(successes, n_pairs, confidence=confidence)
    return PreferenceEstimate(
        estimand=estimand,
        successes=successes,
        n_pairs=n_pairs,
        n_excluded=n_excluded,
        exclusion_reason=exclusion_reason,
        warn_exclusion_above=warn_exclusion_above,
        rate=successes / n_pairs if n_pairs else float("nan"),
        low=low,
        high=high,
        confidence=confidence,
        p_value=sign_test_p_value(successes, n_pairs),
        significance=significance,
        design=sign_test_design(n_pairs, significance=significance, power=power),
    )
