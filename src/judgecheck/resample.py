"""The cluster bootstrap: uncertainty for any coefficient, resampling units rather than ratings.

**The bootstrap unit is the item, not the rating** (``DESIGN.md`` section 5). Ratings of the
same unit are ratings *of the same thing* and are therefore dependent; resampling them
independently breaks that dependence and produces intervals that are too narrow. A tool that
overstates a judge's reliability is worse than no tool.

Resampling whole units also answers the question users actually have -- *would I see this
coefficient again on a fresh sample of items?* -- rather than *would these raters agree again
on these same items?*

Intervals are **percentile**, not normal-approximation: alpha's bootstrap distribution is
left-skewed near the top of its range and a symmetric interval misstates it. Alongside the
interval we report left-tail mass below the conventional thresholds, which is the
decision-relevant quantity: you want the probability your data are unreliable, not a range.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import numpy as np
import numpy.typing as npt

from judgecheck.agreement.alpha import alpha
from judgecheck.data import DataError, FloatArray, Level, Ratings

#: Arbitrary but fixed, so that every artifact in this repo reproduces byte-identically.
#: It is written into every result rather than left implicit.
DEFAULT_SEED = 20260810

#: Krippendorff (2004): 0.800 to draw conclusions, 0.667 the lowest value at which tentative
#: conclusions are defensible. Conventions proposed for content analysis, not laws.
DEFAULT_THRESHOLDS = (0.667, 0.800)


@dataclass(frozen=True, slots=True)
class BootstrapResult:
    """A point estimate with a cluster-bootstrap percentile interval.

    Attributes:
        point: The statistic on the observed data.
        low: Lower percentile bound.
        high: Upper percentile bound.
        confidence: Nominal coverage, e.g. ``0.95``.
        n_resamples: Resamples requested.
        n_degenerate: Resamples on which the statistic was undefined. These are excluded from
            the percentiles and reported, never silently dropped -- a large count means the
            interval describes a conditional distribution, not the one you asked for.
        n_units: Units in the resampling frame. This is every unit in the dataset, including
            any that carry a single rating and so contribute nothing to agreement: a fresh
            sample of items would contain such units too, and pre-filtering them would answer
            a question about a population of always-multiply-rated items that does not exist.
        seed: The seed used, recorded so the interval is reproducible.
        tail_probabilities: ``(threshold, P(statistic < threshold))`` over the finite
            resamples.
        replicates: Every resample's statistic, in draw order.
    """

    point: float
    low: float
    high: float
    confidence: float
    n_resamples: int
    n_degenerate: int
    n_units: int
    seed: int
    tail_probabilities: tuple[tuple[float, float], ...] = ()
    replicates: FloatArray = field(default_factory=lambda: np.empty(0, dtype=np.float64))

    def summary(self) -> str:
        """Return a one-line human summary that leads with the decision-relevant numbers."""
        if not np.isfinite(self.point):
            return f"undefined on the observed data; {self.n_degenerate} degenerate resample(s)"
        tails = "; ".join(f"P(<{t:g}) = {p:.3f}" for t, p in self.tail_probabilities)
        degenerate = (
            f"; {self.n_degenerate}/{self.n_resamples} resamples undefined"
            if self.n_degenerate
            else ""
        )
        return (
            f"{self.point:.4f}, {self.confidence:.0%} CI [{self.low:.4f}, {self.high:.4f}] "
            f"resampled from {self.n_units} unit(s), B={self.n_resamples}, seed={self.seed}"
            f"{'; ' + tails if tails else ''}{degenerate}"
        )


def resample_units(
    ratings: Ratings, unit_positions: Sequence[int] | npt.NDArray[np.intp]
) -> Ratings:
    """Rebuild a dataset from the given unit positions, keeping duplicates distinct.

    A unit drawn twice must become **two units**, not one unit with its ratings doubled --
    collapsing them would fabricate raters and inflate agreement. Each draw therefore gets a
    fresh identifier ``"<draw index>#<original unit>"``, zero-padded so that lexicographic
    order still equals draw order and the container's sortedness invariant survives.

    Args:
        ratings: The dataset to resample from.
        unit_positions: Positions into :attr:`Ratings.units`, with duplicates.

    Returns:
        A dataset with one unit per draw.

    Raises:
        DataError: If no positions are given or a position is out of range.
    """
    draws = np.asarray(unit_positions, dtype=np.intp)
    if draws.size == 0:
        raise DataError("a resample must draw at least one unit")
    if draws.min() < 0 or draws.max() >= ratings.n_units:
        raise DataError(f"unit position out of range for {ratings.n_units} units")

    order = np.argsort(ratings.unit_index, kind="stable")
    sorted_units = ratings.unit_index[order]
    all_units = np.arange(ratings.n_units, dtype=np.intp)
    starts = np.searchsorted(sorted_units, all_units, side="left")
    ends = np.searchsorted(sorted_units, all_units, side="right")

    sizes = (ends - starts)[draws]
    take = np.concatenate([order[starts[p] : ends[p]] for p in draws])
    width = len(str(draws.size - 1))
    return Ratings(
        units=tuple(f"{j:0{width}d}#{ratings.units[p]}" for j, p in enumerate(draws)),
        raters=ratings.raters,
        level=ratings.level,
        categories=ratings.categories,
        unit_index=np.repeat(np.arange(draws.size, dtype=np.intp), sizes),
        rater_index=ratings.rater_index[take],
        values=ratings.values[take],
    )


def cluster_bootstrap(
    ratings: Ratings,
    statistic: Callable[[Ratings], float],
    *,
    n_resamples: int = 10_000,
    confidence: float = 0.95,
    seed: int = DEFAULT_SEED,
    thresholds: Sequence[float] = DEFAULT_THRESHOLDS,
) -> BootstrapResult:
    """Bootstrap any unit-level statistic by resampling whole units with replacement.

    Args:
        ratings: The observed dataset.
        statistic: A function of a dataset returning a float. Returning ``nan`` marks the
            resample degenerate; it is counted and excluded rather than treated as a value.
        n_resamples: Number of resamples, ``B``.
        confidence: Nominal coverage of the percentile interval.
        seed: Seed for the resampling generator, recorded in the result.
        thresholds: Values at which to report left-tail mass ``P(statistic < threshold)``.

    Returns:
        The point estimate, percentile interval, tail probabilities and every replicate.

    Raises:
        DataError: If ``n_resamples`` is not positive or ``confidence`` is not in ``(0, 1)``.
    """
    if n_resamples < 1:
        raise DataError("n_resamples must be at least 1")
    if not 0.0 < confidence < 1.0:
        raise DataError(f"confidence must lie in (0, 1); got {confidence}")

    rng = np.random.default_rng(seed)
    draws = rng.integers(0, ratings.n_units, size=(n_resamples, ratings.n_units))
    replicates = np.empty(n_resamples, dtype=np.float64)
    for i in range(n_resamples):
        replicates[i] = statistic(resample_units(ratings, draws[i]))

    return result_from_replicates(
        statistic(ratings),
        replicates,
        confidence=confidence,
        n_units=ratings.n_units,
        seed=seed,
        thresholds=thresholds,
    )


def result_from_replicates(
    point: float,
    replicates: FloatArray,
    *,
    confidence: float,
    n_units: int,
    seed: int,
    thresholds: Sequence[float] = (),
) -> BootstrapResult:
    """Assemble a :class:`BootstrapResult` from replicates that have already been computed.

    Every bootstrap in this package ends the same way -- drop the degenerate replicates, take
    two percentiles of what is left, count the left tails -- and this is that ending, once. It
    is also the only route by which a result can be built from replicates that were *combined*
    rather than resampled directly (:func:`judgecheck.probes.adjust.repair_independent`), which
    is why it is public.

    Non-finite replicates are excluded from the percentiles and counted in
    :attr:`BootstrapResult.n_degenerate` rather than dropped silently: a statistic undefined on
    a third of its resamples has an interval describing a conditional distribution, and the
    count is how the reader finds that out.

    Args:
        point: The statistic on the observed data, computed by the caller. Not derived from the
            replicates: the mean of a bootstrap distribution is a different quantity from the
            estimate, and using one for the other would quietly re-centre every interval.
        replicates: One value per resample, in draw order.
        confidence: Nominal coverage of the percentile interval.
        n_units: Units in the resampling frame, carried for reporting.
        seed: The seed used, carried for reporting.
        thresholds: Values at which to report left-tail mass ``P(statistic < threshold)``.

    Returns:
        The assembled result.

    Raises:
        DataError: If ``confidence`` is outside ``(0, 1)`` or there are no replicates.
    """
    if not 0.0 < confidence < 1.0:
        raise DataError(f"confidence must lie in (0, 1); got {confidence}")
    values = np.asarray(replicates, dtype=np.float64)
    if values.size == 0:
        raise DataError("a bootstrap result needs at least one replicate")

    finite = values[np.isfinite(values)]
    tail = 100.0 * (1.0 - confidence) / 2.0
    if finite.size == 0:
        low = high = float("nan")
        tails: tuple[tuple[float, float], ...] = ()
    else:
        low = float(np.percentile(finite, tail))
        high = float(np.percentile(finite, 100.0 - tail))
        tails = tuple((float(t), float(np.mean(finite < t))) for t in thresholds)

    return BootstrapResult(
        point=float(point),
        low=low,
        high=high,
        confidence=confidence,
        n_resamples=int(values.size),
        n_degenerate=int(values.size - finite.size),
        n_units=n_units,
        seed=seed,
        tail_probabilities=tails,
        replicates=values,
    )


def alpha_with_interval(
    ratings: Ratings,
    *,
    level: Level | str | None = None,
    n_resamples: int = 10_000,
    confidence: float = 0.95,
    seed: int = DEFAULT_SEED,
    thresholds: Sequence[float] = DEFAULT_THRESHOLDS,
) -> BootstrapResult:
    """Compute Krippendorff's alpha with its cluster-bootstrap interval.

    This is the intended entry point. Alpha is small-sample sensitive and its sampling
    distribution is skewed, so a bare point estimate is not a result (``DESIGN.md`` section 5).

    Args:
        ratings: The dataset.
        level: Override the dataset's measurement level.
        n_resamples: Number of resamples.
        confidence: Nominal coverage of the percentile interval.
        seed: Seed for the resampling generator.
        thresholds: Values at which to report left-tail mass.

    Returns:
        Alpha with its interval and tail probabilities.
    """
    return cluster_bootstrap(
        ratings,
        lambda sample: alpha(sample, level=level).value,
        n_resamples=n_resamples,
        confidence=confidence,
        seed=seed,
        thresholds=thresholds,
    )
