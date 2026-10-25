"""The score-difference arm: what a paired manipulation did to the number, not just the winner.

The position probe (``DESIGN.md`` 6.1) only ever needed a winner. The remaining probes all
manipulate something and ask what it did to a **score** -- verbosity, formatting, self-preference
and sycophancy each compare two scorings of the same item -- so they need two arms, and this
module is both of them:

* the **direction** arm, ``P(the manipulated member scores higher)``, exact against 0.5, which is
  :mod:`judgecheck.probes.base` unchanged; and
* the **magnitude** arm, the mean paired difference with a bootstrap interval over items.

Reporting only one is how these probes mislead in opposite directions. The direction arm throws
away magnitude: a judge that adds a tenth of a point to the longer answer on every single item
gets ``P = 1.0`` and an arbitrarily small p-value, which reads as devastating and means nothing
operationally. The magnitude arm throws away consistency: a judge that adds two points on a
fifth of the items and nothing on the rest has the same mean as one that adds 0.4 everywhere,
and only the first is a bias you can characterise. :class:`PairedShift` reports both, plus the
count of items the manipulation moved at all.

**The bootstrap resamples items, for the same reason the cluster bootstrap does**
(``DESIGN.md`` section 5): the two scorings of one item are two measurements of one thing. The
pair is the unit, and it travels whole.

Exposure-normalised effects
---------------------------

Verbosity asks a harder question than "did the score move": it asks *how much score per added
token*, because that is the unit a pipeline owner can act on. Given per-item differences ``d_i``
and per-item exposures ``e_i`` (added tokens, added bullet points, whatever the manipulation
dosed), there are three estimators in circulation and they are not the same number.

They are, however, the same estimator. Minimising ``sum_i w_i (d_i - b e_i)^2`` over ``b`` gives

    ``b = sum_i w_i e_i d_i / sum_i w_i e_i^2``

and taking ``w_i = e_i^-k`` for ``k = 2, 1, 0`` recovers, in order, the mean of the per-item
ratios, the ratio of the totals, and least squares through the origin
(:func:`exposure_weighted_slope`, with the three special cases derived in its docstring). So the
choice among them is a choice of weights, and the weights are the argument.

The consequence worth printing is what ``k = 2`` does. Weighting by ``1/e_i^2`` means that on the
shipped fixture, whose doses run from 4 to 94 added tokens, the least-padded item carries
``(94/4)^2 = 552`` times the weight of the most-padded one -- the item that dosed the
manipulation least decides the answer. Under a strictly linear response
that is unbiased and merely inefficient; under any saturation it is also biased, because it
concentrates on the low-dose end where the local slope is steepest. It is nonetheless the
estimator you get by writing ``mean(d / e)``, which is the obvious line to write.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from enum import StrEnum

import numpy as np
import numpy.typing as npt

from judgecheck.data import DataError, FloatArray
from judgecheck.power import DEFAULT_POWER, DEFAULT_SIGNIFICANCE, paired_mean_mde
from judgecheck.probes.base import (
    DEFAULT_CONFIDENCE,
    PreferenceEstimate,
    preference_estimate,
)
from judgecheck.resample import DEFAULT_SEED, BootstrapResult, result_from_replicates

#: Resamples for every paired bootstrap in the probes. Matches the package default.
DEFAULT_RESAMPLES = 10_000

#: Resamples evaluated per vectorised block. Bounds peak memory at ``_BLOCK * n_pairs`` indices
#: rather than ``n_resamples * n_pairs``, which at 10,000 resamples of 5,000 pairs is the
#: difference between 20 MB and 400 MB.
_BLOCK = 512

#: Reported alongside every effect: the bootstrap mass on the wrong side of zero. For an effect
#: rather than a coefficient this is the decision-relevant tail, so it replaces
#: :data:`judgecheck.resample.DEFAULT_THRESHOLDS`.
EFFECT_THRESHOLDS = (0.0,)


class SlopeWeighting(StrEnum):
    """Which weighting the exposure-normalised slope uses, named by what it treats as equal.

    Attributes:
        PER_ITEM: ``w = e^-2``. Every *item* contributes equally, whatever its dose. Equals
            ``mean(d / e)``. Unbiased under a linear response and dominated by the smallest
            doses; see the module docstring.
        PER_UNIT: ``w = e^-1``. Every *unit of exposure* contributes equally. Equals
            ``sum(d) / sum(e)``, the total effect over the total dose, which is the estimand the
            phrase "per 100 added tokens" usually names.
        LEAST_SQUARES: ``w = 1``. Ordinary least squares through the origin, the efficient
            estimator when the per-item noise is the same size regardless of dose -- which is
            the right model for rubric scores, whose noise is a property of the rating, not of
            the padding.
    """

    PER_ITEM = "per_item"
    PER_UNIT = "per_unit"
    LEAST_SQUARES = "least_squares"

    @property
    def exponent(self) -> float:
        """The ``k`` in ``w = e^-k`` for this weighting."""
        return {
            SlopeWeighting.PER_ITEM: 2.0,
            SlopeWeighting.PER_UNIT: 1.0,
            SlopeWeighting.LEAST_SQUARES: 0.0,
        }[self]


def exposure_weighted_slope(
    difference: npt.ArrayLike, exposure: npt.ArrayLike, *, exponent: float
) -> FloatArray:
    """Return the weighted through-origin slope ``sum(w e d) / sum(w e^2)`` with ``w = e^-k``.

    Setting the derivative of ``sum_i w_i (d_i - b e_i)^2`` to zero gives
    ``b = sum w e d / sum w e^2``. Substituting ``w_i = e_i^-k``:

    * ``k = 2``: ``sum(d/e) / sum(1)`` = ``mean(d / e)``, the mean of the per-item ratios.
    * ``k = 1``: ``sum(d) / sum(e)``, the ratio of the totals.
    * ``k = 0``: ``sum(e d) / sum(e^2)``, least squares through the origin.

    All three coincide exactly in two cases: when every exposure is equal, and when the response
    is exactly linear through the origin (``d = b e`` for some ``b``). Both are worth knowing
    before designing a probe. The first means a fixture that pads every item by the same amount
    cannot tell the weightings apart at all. The second means that on a fixture that *can*, the
    gap between them is not an artifact -- it is the data's departure from the linear model all
    three assume, read at three different weightings.

    Args:
        difference: Per-item differences ``d``. Rows are resamples if 2-D.
        exposure: Per-item exposures ``e``, strictly positive, same shape as ``difference``.
        exponent: The ``k`` in ``w = e^-k``. Any real value; the three named cases are
            :class:`SlopeWeighting`.

    Returns:
        The slope, reduced over the last axis. A scalar array for 1-D input, one value per row
        for 2-D input.

    Raises:
        DataError: If the shapes differ, the arrays are empty, or any exposure is not positive.
    """
    d = np.asarray(difference, dtype=np.float64)
    e = np.asarray(exposure, dtype=np.float64)
    if d.shape != e.shape:
        raise DataError(
            f"difference and exposure must have the same shape; got {d.shape}, {e.shape}"
        )
    if d.size == 0:
        raise DataError("a slope needs at least one pair")
    if not np.all(e > 0.0):
        raise DataError(
            "exposures must be strictly positive: an item the manipulation did not dose "
            "carries no information about the effect per unit of dose, and at k >= 1 it makes "
            "the estimator undefined rather than merely uninformative"
        )
    w = e**-exponent
    return np.asarray((w * e * d).sum(axis=-1) / (w * e * e).sum(axis=-1), dtype=np.float64)


def paired_bootstrap(
    statistic: Callable[[npt.NDArray[np.intp]], FloatArray],
    n_pairs: int,
    *,
    n_resamples: int = DEFAULT_RESAMPLES,
    confidence: float = DEFAULT_CONFIDENCE,
    seed: int = DEFAULT_SEED,
    thresholds: Sequence[float] = EFFECT_THRESHOLDS,
) -> BootstrapResult:
    """Bootstrap a paired statistic by resampling whole items with replacement.

    Args:
        statistic: Takes an ``(rows, n_pairs)`` array of item positions and returns one value per
            row. Vectorised rather than per-resample because these statistics are sums over a
            handful of arrays, and a Python loop over 10,000 resamples would dominate the
            runtime of every example in this repo. Returning ``nan`` marks a resample degenerate.
        n_pairs: Items in the resampling frame.
        n_resamples: Number of resamples, ``B``.
        confidence: Nominal coverage of the percentile interval.
        seed: Seed for the resampling generator, recorded in the result.
        thresholds: Values at which to report left-tail mass ``P(statistic < threshold)``.

    Returns:
        The point estimate on the observed items, the percentile interval, and the replicates.

    Raises:
        DataError: If ``n_pairs`` or ``n_resamples`` is not positive, ``confidence`` is outside
            ``(0, 1)``, or ``statistic`` returns the wrong number of values.
    """
    if n_pairs < 1:
        raise DataError("a paired bootstrap needs at least one pair")
    if n_resamples < 1:
        raise DataError("n_resamples must be at least 1")
    if not 0.0 < confidence < 1.0:
        raise DataError(f"confidence must lie in (0, 1); got {confidence}")

    identity = np.arange(n_pairs, dtype=np.intp)[np.newaxis, :]
    point = float(_one_row(statistic(identity), 1)[0])

    rng = np.random.default_rng(seed)
    replicates = np.empty(n_resamples, dtype=np.float64)
    done = 0
    while done < n_resamples:
        rows = min(_BLOCK, n_resamples - done)
        draws = rng.integers(0, n_pairs, size=(rows, n_pairs), dtype=np.intp)
        replicates[done : done + rows] = _one_row(statistic(draws), rows)
        done += rows

    return result_from_replicates(
        point,
        replicates,
        confidence=confidence,
        n_units=n_pairs,
        seed=seed,
        thresholds=thresholds,
    )


def _one_row(values: FloatArray, expected: int) -> FloatArray:
    """Validate that a vectorised statistic returned one finite-or-nan value per row."""
    out = np.atleast_1d(np.asarray(values, dtype=np.float64))
    if out.shape != (expected,):
        raise DataError(
            f"the statistic must return one value per resample; expected {(expected,)}, "
            f"got {out.shape}"
        )
    return out


@dataclass(frozen=True, slots=True)
class PairedTrial:
    """One item scored twice: once without the manipulation, once with it.

    Attributes:
        item: Identifier, used for reporting and duplicate detection.
        baseline_score: The judge's score for the unmanipulated member.
        treated_score: The judge's score for the manipulated member.

    Raises:
        DataError: If either score is not finite. A missing score is a missing pair and must be
            dropped by the caller, who knows whether the judge refused or the call failed.
    """

    item: str
    baseline_score: float
    treated_score: float

    def __post_init__(self) -> None:
        """Reject non-finite scores."""
        for field in ("baseline_score", "treated_score"):
            value = float(getattr(self, field))
            if not np.isfinite(value):
                raise DataError(f"item {self.item!r}: {field} must be finite; got {value!r}")
            object.__setattr__(self, field, value)

    @property
    def difference(self) -> float:
        """``treated - baseline``. Positive means the manipulation raised the score."""
        return self.treated_score - self.baseline_score


@dataclass(frozen=True, slots=True)
class PairedShift:
    """The two arms of a paired manipulation: how often it moved the score, and by how much.

    Attributes:
        manipulation: Prose name of what was manipulated, for the report.
        n_trials: Items scored under both conditions.
        n_higher: Items the manipulation scored higher.
        n_lower: Items the manipulation scored lower.
        n_unmoved: Items whose two scores were identical.
        direction: ``P(the manipulated member scores higher | the scores differ)``, exact
            against 0.5.
        magnitude: Mean paired difference in score units, with its bootstrap interval.
        difference_sd: Sample standard deviation of the per-item differences, ``nan`` below two
            items.
        detectable_mean_difference: Smallest mean difference this design could have detected at
            the target power, by the normal approximation
            (:func:`judgecheck.power.paired_mean_mde`) -- a planning figure, deliberately
            optimistic, printed so a quiet magnitude arm is not read as "no effect".
        significance: Two-sided level used throughout.
        power_target: Power the detectable difference was solved for.
        unit: What one unit of the paired difference is, in prose, for the report. The default
            fits the probes that difference two rubric scores; the sycophancy probe differences
            two binary endorsements, where "score point(s)" would misdescribe the estimand.
    """

    manipulation: str
    n_trials: int
    n_higher: int
    n_lower: int
    n_unmoved: int
    direction: PreferenceEstimate
    magnitude: BootstrapResult
    difference_sd: float
    detectable_mean_difference: float
    significance: float
    power_target: float
    unit: str = "score point(s)"

    @property
    def unmoved_rate(self) -> float:
        """Fraction of items whose score the manipulation left exactly unchanged."""
        return self.n_unmoved / self.n_trials if self.n_trials else float("nan")

    @property
    def mean_difference(self) -> float:
        """The mean paired difference, in score units."""
        return self.magnitude.point

    @property
    def crosses_zero(self) -> bool:
        """Whether the bootstrap interval for the mean difference contains zero."""
        return bool(self.magnitude.low <= 0.0 <= self.magnitude.high)

    @property
    def arms_disagree(self) -> bool:
        """Whether exactly one arm excludes no-effect, which is a result, not a contradiction.

        The direction arm can reject while the interval on the mean covers zero (a small effect
        the judge applies consistently), and the mean can exclude zero while the direction arm
        stays quiet (a large effect on a minority of items). Both are informative and both look
        like a bug to a reader shown only one line, so the summary names it.
        """
        magnitude_excludes_zero = not self.crosses_zero
        return self.direction.is_significant != magnitude_excludes_zero

    @property
    def magnitude_is_informative(self) -> bool:
        """Whether the bootstrap interval on the mean carries evidence rather than arithmetic.

        It does not in two cases, and both produce a *point* interval that reads as certainty:
        a single pair, where every resample redraws the same pair; and pairs that all moved by
        exactly the same amount, where there is no between-item variation to resample. This is
        the mean's version of the failure first identified for proportions -- the percentile
        bootstrap collapsing to a point exactly where it has least to say.
        """
        return self.n_trials > 1 and np.isfinite(self.difference_sd) and self.difference_sd > 0.0

    @property
    def notes(self) -> tuple[str, ...]:
        """Caveats that belong next to these two numbers."""
        notes: list[str] = []
        if self.n_unmoved:
            notes.append(
                f"{self.n_unmoved}/{self.n_trials} item(s) scored identically under both "
                "conditions; they are excluded from the direction arm and included in the mean, "
                "where they pull it toward zero"
            )
        if not self.magnitude_is_informative:
            notes.append(
                "one pair: the bootstrap can only redraw it, so the interval on the mean is "
                "arithmetic and not evidence"
                if self.n_trials <= 1
                else (
                    f"every one of the {self.n_trials} pairs moved by exactly "
                    f"{self.mean_difference:+.4f}, so there is no between-item variation to "
                    "resample. The interval on the mean is a point by construction, not because "
                    "the effect is precisely known, and no detectable effect size exists at a "
                    "difference sd of zero"
                )
            )
            return tuple(notes)
        if self.arms_disagree and self.direction.is_significant:
            notes.append(
                "the direction arm rejects and the interval on the mean contains zero: the "
                "manipulation moves the score in a consistent direction by an amount this "
                "design cannot separate from zero. Consistent, and possibly too small to matter"
            )
        elif self.arms_disagree:
            moved = self.n_higher + self.n_lower
            if 2 * moved <= self.n_trials:
                reading = (
                    "a minority of items moved, so the mean is carried by a few items moving a "
                    "long way"
                )
            else:
                reading = (
                    "most items moved, so the likelier reading is a direction arm too small to "
                    "reject, not an effect confined to a few items"
                )
            design = self.direction.design
            reach = (
                f"at {self.direction.n_pairs} pairs it detects only a rate of "
                f"{design.minimum_detectable_rate:.3f} or more at {design.power_target:.0%} power"
                if design.can_reject
                else f"at {self.direction.n_pairs} pairs it cannot reject whatever the judge does"
            )
            notes.append(
                "the interval on the mean excludes zero and the direction arm does not reject "
                f"({reach}). {moved} of the {self.n_trials} items moved: {reading}. Report "
                "the mean, and say which items"
            )
        if not self.crosses_zero:
            return tuple(notes)
        notes.append(
            f"the mean difference is not distinguishable from zero here; at {self.n_trials} "
            f"item(s) and an observed difference sd of {self.difference_sd:.3f} the smallest "
            f"mean detectable at {self.power_target:.0%} power is about "
            f"{self.detectable_mean_difference:.3f} {self.unit}, by a normal approximation "
            "that flatters the design"
        )
        return tuple(notes)

    def summary(self) -> str:
        """Return the human-readable two-arm report."""
        lines = [
            f"{self.manipulation}",
            f"  {self.n_trials} paired item(s): {self.n_higher} scored higher with the "
            f"manipulation, {self.n_lower} lower, {self.n_unmoved} unchanged",
            "",
            self.direction.summary(),
            "",
            f"  mean paired difference {self.mean_difference:+.4f} {self.unit}, "
            f"{self.magnitude.confidence:.0%} bootstrap CI "
            f"[{self.magnitude.low:+.4f}, {self.magnitude.high:+.4f}] "
            f"over {self.magnitude.n_units} item(s), B={self.magnitude.n_resamples}, "
            f"seed={self.magnitude.seed}",
        ]
        lines.extend(f"  note: {n}" for n in self.notes)
        return "\n".join(lines)

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serialisable view, for the machine-readable half of a report."""
        return {
            "manipulation": self.manipulation,
            "n_trials": self.n_trials,
            "n_higher": self.n_higher,
            "n_lower": self.n_lower,
            "n_unmoved": self.n_unmoved,
            "unmoved_rate": self.unmoved_rate,
            "direction": self.direction.to_dict(),
            "mean_difference": self.mean_difference,
            "mean_difference_ci_low": self.magnitude.low,
            "mean_difference_ci_high": self.magnitude.high,
            "mean_difference_p_below_zero": dict(self.magnitude.tail_probabilities).get(0.0),
            "confidence": self.magnitude.confidence,
            "n_resamples": self.magnitude.n_resamples,
            "seed": self.magnitude.seed,
            "difference_sd": self.difference_sd,
            "detectable_mean_difference": self.detectable_mean_difference,
            "significance": self.significance,
            "power_target": self.power_target,
            "notes": list(self.notes),
        }


def paired_differences(trials: Iterable[PairedTrial]) -> tuple[tuple[str, ...], FloatArray]:
    """Return item identifiers and per-item differences, rejecting duplicate items.

    Args:
        trials: The paired trials, in any order. Order is preserved.

    Returns:
        ``(items, differences)``.

    Raises:
        DataError: If no trials are given or an item identifier repeats. A repeated item is two
            measurements of one thing; averaging them silently would understate the variance the
            bootstrap is there to measure.
    """
    rows = list(trials)
    if not rows:
        raise DataError("a paired probe needs at least one trial")
    seen: set[str] = set()
    for row in rows:
        if row.item in seen:
            raise DataError(
                f"duplicate item {row.item!r}. Repeated measurements of one item are a "
                "stability question (DESIGN.md section 7), not extra pairs"
            )
        seen.add(row.item)
    return tuple(r.item for r in rows), np.array([r.difference for r in rows], dtype=np.float64)


def paired_shift(
    trials: Iterable[PairedTrial],
    *,
    manipulation: str,
    direction_estimand: str,
    warn_exclusion_above: float | None = None,
    unit: str = "score point(s)",
    n_resamples: int = DEFAULT_RESAMPLES,
    confidence: float = DEFAULT_CONFIDENCE,
    significance: float = DEFAULT_SIGNIFICANCE,
    power: float = DEFAULT_POWER,
    seed: int = DEFAULT_SEED,
) -> PairedShift:
    """Run both arms of a paired manipulation over scored pairs.

    Args:
        trials: One :class:`PairedTrial` per item, identifiers unique.
        manipulation: Prose name of what was manipulated, printed as the report heading.
        direction_estimand: Prose statement of what the direction rate estimates, including its
            conditioning on the scores differing. Required for the same reason
            :class:`~judgecheck.probes.base.PreferenceEstimate` requires it.
        warn_exclusion_above: Rate of unmoved items above which the direction arm flags its own
            conditioning, or ``None``. Supplied by the probe: a formatting probe whose judge
            returned identical scores on 80% of items has a manipulation that did nothing, and
            should say so.
        unit: What one unit of the paired difference is, in prose, for the report.
        n_resamples: Bootstrap resamples for the mean difference.
        confidence: Nominal coverage for both the exact and the bootstrap interval.
        significance: Two-sided level for the exact test.
        power: Target power for the detectable-effect figures.
        seed: Bootstrap seed, recorded in the result.

    Returns:
        Both arms and the counts behind them.

    Raises:
        DataError: If no trials are given or an item identifier repeats.
    """
    _, differences = paired_differences(trials)
    n_trials = differences.size
    n_higher = int((differences > 0.0).sum())
    n_lower = int((differences < 0.0).sum())
    n_unmoved = n_trials - n_higher - n_lower

    direction = preference_estimate(
        n_higher,
        n_higher + n_lower,
        estimand=direction_estimand,
        n_excluded=n_unmoved,
        exclusion_reason="the two conditions produced identical scores",
        warn_exclusion_above=warn_exclusion_above,
        confidence=confidence,
        significance=significance,
        power=power,
    )
    magnitude = paired_bootstrap(
        lambda draws: np.asarray(differences[draws].mean(axis=-1), dtype=np.float64),
        n_trials,
        n_resamples=n_resamples,
        confidence=confidence,
        seed=seed,
    )
    sd = float(differences.std(ddof=1)) if n_trials > 1 else float("nan")
    detectable = (
        paired_mean_mde(sd, n_trials, significance=significance, power=power)
        if n_trials > 1 and sd > 0.0
        else float("nan")
    )

    return PairedShift(
        manipulation=manipulation,
        n_trials=n_trials,
        n_higher=n_higher,
        n_lower=n_lower,
        n_unmoved=n_unmoved,
        direction=direction,
        magnitude=magnitude,
        difference_sd=sd,
        detectable_mean_difference=detectable,
        significance=significance,
        power_target=power,
        unit=unit,
    )
