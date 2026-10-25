"""What a probe could have detected: exact power and minimum detectable effects.

A bias probe that does not fire has said nothing until you know what it could have found. Two
hundred swapped-order pairs and eight swapped-order pairs both return "no significant position
bias"; only one of them is evidence. Every probe in ``DESIGN.md`` section 6 therefore reports a
**minimum detectable effect** alongside its estimate, and this module computes it.

The probes are paired by construction -- the same item under two conditions -- so their primary
statistics are of one of three kinds, and each gets an exact treatment where one exists:

* **A preference rate against 0.5.** P(prefer the first-presented answer), P(prefer the longer
  answer), P(prefer the formatted answer). This is the sign test, and its null distribution is
  ``Binomial(n, 0.5)``: exact, discrete, and small enough at realistic ``n`` that the normal
  approximation is not good enough.
* **A discordant-pair split**, for probes whose outcome is a binary flip rather than a
  preference: McNemar's test, which conditions on the discordant pairs and is then the same
  binomial. Its unconditional power has to average over how many discordant pairs you will
  actually get, which this module does exactly rather than pretending the count is fixed.
* **A mean paired difference**, for score-valued probes. No exact test exists without a
  distributional assumption, so this one is explicitly a normal-approximation planning figure
  and says so.

**The discreteness is the point.** With fewer than :func:`smallest_testable_n` pairs, a
two-sided exact test at the conventional level *cannot reject no matter what the data say* --
there is no outcome rare enough. A probe run at that size cannot produce a negative result,
only the absence of a positive one. Nothing in this module rounds that away.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from statistics import NormalDist

import numpy as np

from judgecheck.data import DataError, FloatArray

#: Conventional two-sided level. A convention, not a law; every entry point takes it as an
#: argument and every result records the value it used.
DEFAULT_SIGNIFICANCE = 0.05

#: Conventional target power. Also a convention: it means one probe in five with a real effect
#: of exactly the minimum detectable size will still come back quiet.
DEFAULT_POWER = 0.80

#: Bisection tolerance for the detectable rate, in probability units.
_RATE_TOLERANCE = 1e-6


def binomial_pmf(n: int, p: float) -> FloatArray:
    """Return ``Binomial(n, p)`` probabilities for ``k = 0..n``.

    Computed in log space from cumulative log-factorials, so that the coefficients survive the
    ``n`` in the thousands a large probe run reaches, where ``comb`` overflows a float and the
    direct product underflows.

    **Accuracy.** ``log C(n, k)`` is a difference of three log-factorials that are individually
    far larger than their combination -- around 33,000 against 2,700 at ``n = 4000`` -- so the
    cancellation costs a few digits: the result agrees with an independent implementation to
    about 1e-11 relative at that size, and to machine precision for the ``n`` under a few
    hundred that probes actually run at. That is many orders of magnitude below anything a
    power calculation is sensitive to, but it is why the oracle test is written to 1e-9 rather
    than 1e-15.

    Args:
        n: Number of trials, non-negative.
        p: Success probability in ``[0, 1]``.

    Returns:
        An array of length ``n + 1`` summing to 1.

    Raises:
        DataError: If ``n`` is negative or ``p`` is outside ``[0, 1]``.
    """
    if n < 0:
        raise DataError("n must be non-negative")
    if not 0.0 <= p <= 1.0:
        raise DataError(f"p must lie in [0, 1]; got {p}")

    k = np.arange(n + 1, dtype=np.float64)
    if p == 0.0 or p == 1.0:
        pmf = np.zeros(n + 1, dtype=np.float64)
        pmf[n if p == 1.0 else 0] = 1.0
        return pmf

    log_factorial = np.concatenate(
        ([0.0], np.cumsum(np.log(np.arange(1, n + 1, dtype=np.float64))))
    )
    log_pmf = (
        log_factorial[n]
        - log_factorial[: n + 1]
        - log_factorial[::-1]
        + k * np.log(p)
        + (n - k) * np.log1p(-p)
    )
    return np.asarray(np.exp(log_pmf), dtype=np.float64)


@dataclass(frozen=True, slots=True)
class SignTestDesign:
    """The exact two-sided sign test at a given number of pairs, and what it can detect.

    Attributes:
        n_pairs: Pairs available to the test.
        significance: Nominal two-sided level requested.
        reject_at_or_above: Smallest count of "prefers A" outcomes that rejects; ``None`` when
            no outcome rejects at this ``n``.
        reject_at_or_below: Mirror bound, ``n - reject_at_or_above``.
        actual_size: True type-I error rate of that region under the null. Always at or below
            the requested level and usually well below it, because the binomial is discrete --
            a test asking for 0.05 may in fact be running at 0.021.
        power_target: Power the minimum detectable effect was solved for.
        minimum_detectable_rate: Smallest true preference rate above 0.5 reaching that power,
            or ``nan`` when unreachable.
        note: Why the design is degenerate, when it is.
    """

    n_pairs: int
    significance: float
    reject_at_or_above: int | None
    reject_at_or_below: int | None
    actual_size: float
    power_target: float
    minimum_detectable_rate: float
    note: str = ""

    @property
    def minimum_detectable_shift(self) -> float:
        """The detectable rate expressed as a deviation from indifference."""
        return self.minimum_detectable_rate - 0.5

    @property
    def can_reject(self) -> bool:
        """Whether any outcome at this ``n`` rejects at this level."""
        return self.reject_at_or_above is not None

    def summary(self) -> str:
        """Return a one-line summary that refuses to imply a null result it cannot support."""
        if not self.can_reject:
            return (
                f"{self.n_pairs} pairs: no outcome rejects at the {self.significance:g} level. "
                f"{self.note}"
            )
        if not np.isfinite(self.minimum_detectable_rate):
            return (
                f"{self.n_pairs} pairs, reject if <= {self.reject_at_or_below} or "
                f">= {self.reject_at_or_above} (true size {self.actual_size:.4f}); "
                f"{self.power_target:.0%} power is unreachable at this n"
            )
        return (
            f"{self.n_pairs} pairs, reject if <= {self.reject_at_or_below} or "
            f">= {self.reject_at_or_above} (true size {self.actual_size:.4f}); "
            f"detects a preference rate of {self.minimum_detectable_rate:.4f} "
            f"(shift {self.minimum_detectable_shift:+.4f}) at {self.power_target:.0%} power"
        )


def rejection_region(n: int, *, significance: float = DEFAULT_SIGNIFICANCE) -> int | None:
    """Return the smallest count that rejects a two-sided exact test of ``p = 0.5``.

    The null is symmetric, so the two-sided p-value at an outcome ``k`` is
    ``2 * P(K >= max(k, n - k))`` and the rejection region is the symmetric pair of tails
    ``{k <= n - h} u {k >= h}``. This returns ``h``.

    Args:
        n: Number of pairs.
        significance: Two-sided level.

    Returns:
        The threshold ``h``, or ``None`` when even the most extreme outcome fails to reach the
        level -- which is not a failure of the search but a property of the discrete null.

    Raises:
        DataError: If ``significance`` is not in ``(0, 1)``.
    """
    if not 0.0 < significance < 1.0:
        raise DataError(f"significance must lie in (0, 1); got {significance}")
    if n < 1:
        return None
    pmf = binomial_pmf(n, 0.5)
    upper_tail = np.cumsum(pmf[::-1])[::-1]  # upper_tail[h] = P(K >= h)
    candidates = np.flatnonzero((2.0 * upper_tail <= significance) & (np.arange(n + 1) * 2 > n))
    return int(candidates[0]) if candidates.size else None


def sign_test_p_value(successes: int, n: int) -> float:
    """Return the two-sided exact binomial p-value against ``p = 0.5``.

    The null is symmetric, so the two-sided p-value is the probability of an outcome at least
    as far from ``n / 2`` as the one observed: ``2 * P(K >= max(k, n - k))``, capped at 1. This
    is the test the probes actually run; :func:`rejection_region` is the same statement made in
    advance, and the two agree by construction (there is a test that says so).

    With no observations the p-value is 1 -- no evidence, rather than an error, because a probe
    can legitimately produce zero discordant pairs.

    Args:
        successes: Count of outcomes falling the manipulated way.
        n: Number of pairs.

    Returns:
        The exact two-sided p-value.

    Raises:
        DataError: If ``successes`` is outside ``0..n``.
    """
    if n == 0:
        return 1.0
    if not 0 <= successes <= n:
        raise DataError(f"successes must lie in 0..{n}; got {successes}")
    pmf = binomial_pmf(n, 0.5)
    extreme = max(successes, n - successes)
    return float(min(1.0, 2.0 * pmf[extreme:].sum()))


def smallest_testable_n(significance: float = DEFAULT_SIGNIFICANCE) -> int:
    """Return the fewest pairs at which a two-sided exact test can reject at all.

    At the conventional 0.05 this is 6: five pairs all pointing the same way give a two-sided
    p-value of ``2 / 32 = 0.0625``, and six give ``2 / 64 = 0.03125``. A probe reporting "no
    significant bias" from five pairs is reporting the arithmetic, not the judge.

    Args:
        significance: Two-sided level.

    Returns:
        The smallest ``n`` with a non-empty rejection region.
    """
    n = 1
    while rejection_region(n, significance=significance) is None:
        n += 1
    return n


def sign_test_power(
    n: int, preference_rate: float, *, significance: float = DEFAULT_SIGNIFICANCE
) -> float:
    """Return the exact power of the two-sided sign test against a given true rate.

    Args:
        n: Number of pairs.
        preference_rate: True probability that a pair prefers the manipulated condition.
        significance: Two-sided level.

    Returns:
        Probability of rejecting, exactly. Zero when no rejection region exists.

    Raises:
        DataError: If ``preference_rate`` is outside ``[0, 1]``.
    """
    threshold = rejection_region(n, significance=significance)
    if threshold is None:
        return 0.0
    pmf = binomial_pmf(n, preference_rate)
    return float(pmf[threshold:].sum() + pmf[: n - threshold + 1].sum())


def sign_test_design(
    n: int,
    *,
    significance: float = DEFAULT_SIGNIFICANCE,
    power: float = DEFAULT_POWER,
) -> SignTestDesign:
    """Describe the exact sign test at ``n`` pairs and solve for its detectable effect.

    The solve is a bisection, which is licensed by monotonicity rather than assumed: with the
    region ``{k >= h} u {k <= n - h}``, ``d/dp`` of the power is proportional to
    ``p^(h-1) q^(n-h) - p^(n-h) q^(h-1)``, non-negative for ``p >= q`` whenever ``h - 1 >=
    n - h``. Any admissible region has ``2h > n``, so that inequality holds and power is
    non-decreasing in ``p`` on ``[0.5, 1]``.

    Args:
        n: Number of pairs.
        significance: Two-sided level.
        power: Target power to solve the minimum detectable rate for.

    Returns:
        The design, including the rejection region and its true size.

    Raises:
        DataError: If ``power`` is not in ``(0, 1)``.
    """
    if not 0.0 < power < 1.0:
        raise DataError(f"power must lie in (0, 1); got {power}")

    threshold = rejection_region(n, significance=significance)
    if threshold is None:
        return SignTestDesign(
            n_pairs=n,
            significance=significance,
            reject_at_or_above=None,
            reject_at_or_below=None,
            actual_size=0.0,
            power_target=power,
            minimum_detectable_rate=float("nan"),
            note=(
                f"The smallest two-sided p-value available at n={n} exceeds {significance:g}; "
                f"at least {smallest_testable_n(significance)} pairs are needed before any "
                "outcome is significant"
            ),
        )

    pmf_null = binomial_pmf(n, 0.5)
    actual_size = float(pmf_null[threshold:].sum() + pmf_null[: n - threshold + 1].sum())

    if sign_test_power(n, 1.0, significance=significance) < power:
        rate = float("nan")
    else:
        low, high = 0.5, 1.0
        while high - low > _RATE_TOLERANCE:
            mid = 0.5 * (low + high)
            if sign_test_power(n, mid, significance=significance) >= power:
                high = mid
            else:
                low = mid
        rate = high

    return SignTestDesign(
        n_pairs=n,
        significance=significance,
        reject_at_or_above=threshold,
        reject_at_or_below=n - threshold,
        actual_size=actual_size,
        power_target=power,
        minimum_detectable_rate=rate,
    )


@dataclass(frozen=True, slots=True)
class PairsRequired:
    """How many pairs a probe needs, and whether the answer is stable.

    Attributes:
        preference_rate: The effect the search was run against.
        n_pairs: Smallest number of pairs reaching the target power, or ``None`` if the search
            bound was hit.
        power_at_n: Exact power there.
        significance: Two-sided level.
        power_target: Power asked for.
        dips_after: Numbers of pairs **above** ``n_pairs``, within the next
            :data:`_SAWTOOTH_LOOKAHEAD`, whose power falls back below the target. Power in
            ``n`` is not monotone -- adding one pair can shift the discrete rejection region
            outward and cost more than the extra observation gains -- so the first ``n`` that
            works is not always a floor, and pretending otherwise would be a quiet lie.
    """

    preference_rate: float
    n_pairs: int | None
    power_at_n: float
    significance: float
    power_target: float
    dips_after: tuple[int, ...] = ()

    def summary(self) -> str:
        """Return a one-line summary including the sawtooth warning when it applies."""
        if self.n_pairs is None:
            return (
                f"a rate of {self.preference_rate:.3f} needs more than the searched number of "
                f"pairs to reach {self.power_target:.0%} power"
            )
        dips = (
            ""
            if not self.dips_after
            else f"; note power dips below target again at n={list(self.dips_after)}"
        )
        return (
            f"{self.n_pairs} pairs to detect a rate of {self.preference_rate:.3f} at "
            f"{self.power_target:.0%} power (exact power {self.power_at_n:.4f}){dips}"
        )


#: How far past the first adequate ``n`` to look for a discreteness-induced dip.
_SAWTOOTH_LOOKAHEAD = 12


def pairs_required(
    preference_rate: float,
    *,
    significance: float = DEFAULT_SIGNIFICANCE,
    power: float = DEFAULT_POWER,
    max_pairs: int = 5000,
) -> PairsRequired:
    """Find the fewest pairs that detect a given preference rate.

    Args:
        preference_rate: True rate to design against; must differ from 0.5.
        significance: Two-sided level.
        power: Target power.
        max_pairs: Upper bound of the search.

    Returns:
        The requirement, with any nearby power dips recorded.

    Raises:
        DataError: If ``preference_rate`` is 0.5, where no ``n`` gives power above the level.
    """
    if preference_rate == 0.5:
        raise DataError(
            "no number of pairs can detect a preference rate of exactly 0.5: under that rate "
            "the probability of rejecting is the size of the test, never the power"
        )
    rate = max(preference_rate, 1.0 - preference_rate)

    for n in range(1, max_pairs + 1):
        achieved = sign_test_power(n, rate, significance=significance)
        if achieved >= power:
            dips = tuple(
                m
                for m in range(n + 1, min(n + _SAWTOOTH_LOOKAHEAD, max_pairs) + 1)
                if sign_test_power(m, rate, significance=significance) < power
            )
            return PairsRequired(
                preference_rate=preference_rate,
                n_pairs=n,
                power_at_n=achieved,
                significance=significance,
                power_target=power,
                dips_after=dips,
            )
    return PairsRequired(
        preference_rate=preference_rate,
        n_pairs=None,
        power_at_n=float("nan"),
        significance=significance,
        power_target=power,
    )


def mcnemar_power(
    n_pairs: int,
    discordance_rate: float,
    preference_given_discordant: float,
    *,
    significance: float = DEFAULT_SIGNIFICANCE,
) -> float:
    """Return the unconditional exact power of McNemar's test.

    McNemar's exact test conditions on the discordant pairs and is then a sign test on that
    subset. Power calculations that stop there overstate the design, because **the discordant
    count is itself random**: a probe with 40 pairs and a 20% discordance rate is usually
    running an exact test on eight observations, and sometimes on four. This averages the
    conditional power over ``Binomial(n_pairs, discordance_rate)``, which is exact under the
    trinomial model for a pair (concordant, discordant one way, discordant the other).

    The discordance rate is a nuisance parameter that has to come from somewhere -- pilot data,
    or a deliberately pessimistic guess. It is an argument rather than a default for that
    reason.

    Args:
        n_pairs: Total pairs, discordant or not.
        discordance_rate: Probability that a pair is discordant.
        preference_given_discordant: Probability that a discordant pair falls the manipulated
            way. 0.5 is the null.
        significance: Two-sided level.

    Returns:
        Probability of rejecting, exactly.

    Raises:
        DataError: If either probability is outside ``[0, 1]``.
    """
    if not 0.0 <= discordance_rate <= 1.0:
        raise DataError(f"discordance_rate must lie in [0, 1]; got {discordance_rate}")
    counts = binomial_pmf(n_pairs, discordance_rate)
    smallest = smallest_testable_n(significance)
    return float(
        sum(
            counts[d] * sign_test_power(d, preference_given_discordant, significance=significance)
            for d in range(smallest, n_pairs + 1)
        )
    )


def mcnemar_minimum_detectable_rate(
    n_pairs: int,
    discordance_rate: float,
    *,
    significance: float = DEFAULT_SIGNIFICANCE,
    power: float = DEFAULT_POWER,
) -> float:
    """Return the smallest discordant-split rate McNemar's test detects at this design.

    Bisection again, licensed by the same monotonicity argument as
    :func:`sign_test_design`: the mixing weights over discordant counts do not depend on the
    preference rate, so a mixture of non-decreasing functions is non-decreasing.

    Args:
        n_pairs: Total pairs.
        discordance_rate: Probability a pair is discordant.
        significance: Two-sided level.
        power: Target power.

    Returns:
        The detectable rate above 0.5, or ``nan`` if the target power is unreachable even when
        every discordant pair falls the same way.
    """
    if mcnemar_power(n_pairs, discordance_rate, 1.0, significance=significance) < power:
        return float("nan")
    low, high = 0.5, 1.0
    while high - low > _RATE_TOLERANCE:
        mid = 0.5 * (low + high)
        if mcnemar_power(n_pairs, discordance_rate, mid, significance=significance) >= power:
            high = mid
        else:
            low = mid
    return high


def paired_mean_mde(
    difference_sd: float,
    n_pairs: int,
    *,
    significance: float = DEFAULT_SIGNIFICANCE,
    power: float = DEFAULT_POWER,
) -> float:
    """Return the smallest detectable mean paired difference, by normal approximation.

    ``(z_{1 - a/2} + z_{power}) * sd / sqrt(n)``. Unlike everything else in this module this is
    **an approximation, and it is optimistic in two ways**: it ignores that the standard
    deviation is estimated from the same data (a t-based figure is a few percent larger at the
    ``n`` a probe actually runs at), and it assumes the paired differences are near-normal,
    which score differences on a five-point rubric are not -- they are lumpy integers with a
    spike at zero. ``judgecheck`` tests these probes with a paired bootstrap rather than a
    t-test for exactly that reason, so treat this as a planning figure and read the bootstrap
    interval as the result.

    Args:
        difference_sd: Standard deviation of the per-pair differences, in score units.
        n_pairs: Number of pairs.
        significance: Two-sided level.
        power: Target power.

    Returns:
        The minimum detectable mean difference, in score units.

    Raises:
        DataError: If ``difference_sd`` is not positive, ``n_pairs`` is not positive, or the
            level or power are outside ``(0, 1)``.
    """
    if difference_sd <= 0.0:
        raise DataError("difference_sd must be positive")
    if n_pairs < 1:
        raise DataError("n_pairs must be at least 1")
    if not 0.0 < significance < 1.0 or not 0.0 < power < 1.0:
        raise DataError("significance and power must lie in (0, 1)")
    normal = NormalDist()
    z = normal.inv_cdf(1.0 - significance / 2.0) + normal.inv_cdf(power)
    return z * difference_sd / math.sqrt(n_pairs)
