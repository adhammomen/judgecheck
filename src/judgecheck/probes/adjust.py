"""Adjusting a paired effect for a confounder, and what the adjustment does not remove.

The four probes built so far manipulate one variable and hold everything else fixed, so the
paired difference *is* the effect. Self-preference (``DESIGN.md`` 6.3) cannot be built that way.
A judge scoring its own family's answer against another family's answer is comparing two
different answers, and those answers may genuinely differ in quality, so the naive difference

    ``mean(own_score - other_score) = self-preference + the real quality gap``

confounds the thing being measured with the reason it might be deserved. DESIGN 6.3 says to
adjust for "the human-label quality difference on the same items". That clause names an
operation with three implementations, and they fail in different directions.

The model
---------

Write ``d_i`` for the judge's difference on item ``i``, ``q_i`` for the item's **true** quality
gap (own minus other), and ``h_i`` for the human-labelled quality gap. Then

    ``d_i = a + b q_i + e_i``      the judge's difference: a constant self-preference ``a``,
                                   plus ``b`` judge-points per point of true quality gap
    ``h_i = q_i + u_i``            the human labels: the true gap plus rating noise, ``E[u] = 0``

``a`` is the estimand -- what the judge adds for its own family at *equal* quality. ``b`` is the
exchange rate between the human scale and the judge scale, which is 1 only if the two rubrics
happen to be commensurate. Let ``rho = Var(q) / Var(h)`` be the **reliability of the human
difference**: the share of the observed spread in ``h`` that is real quality rather than rating
noise. Then, writing ``Q = E[q]`` for the average true quality gap -- the whole confound:

============================  ======================================  ========================
estimator                     probability limit                       bias in ``a``
============================  ======================================  ========================
``mean(d)``                   ``a + b Q``                             ``b Q``
``mean(d - h)``               ``a + (b - 1) Q``                       ``(b - 1) Q``
regression intercept          ``a + (1 - rho) b Q``                   ``(1 - rho) b Q``
disattenuated intercept       ``a``                                   ``0``
============================  ======================================  ========================

Three of those rows are worth stating in words.

**The fixed-slope adjustment is immune to rating noise and assumes the scales match.** Subtracting
``h`` from ``d`` item by item -- the difference-in-differences everyone writes first -- carries
the error ``u`` into the estimate but not into its expectation, because ``E[u] = 0``. What it
cannot survive is ``b != 1``: a judge that moves 1.25 points per human point keeps a quarter of
the confound whatever the human labels do.

**The regression adjustment estimates the exchange rate and is attenuated by rating noise.**
Regressing ``d`` on ``h`` estimates ``b rho``, not ``b`` -- classical errors-in-variables --
so the intercept keeps the fraction ``1 - rho`` of the confound. Put plainly: **adjusting for a
covariate of reliability rho removes exactly the fraction rho of the confound.** An adjustment on
human labels that agree at ``alpha = 0.6`` is 60% of an adjustment, and it is reported as though
it were all of one.

**Which of the two is less wrong is a crossover, not a preference.** The regression adjustment
beats the fixed-slope one exactly when ``(1 - rho) b < |b - 1|``, i.e. for ``b > 1`` when
``rho > 1 / b``. At ``b = 1.25`` the crossover is at ``rho = 0.8``: below it, the cruder
estimator is the more accurate one. Both are reported, with the crossover printed.

The fourth row needs ``rho``, and ``rho`` is estimable from the same ratings
(:func:`difference_reliability_observed`), which is why this package computes agreement
coefficients before it runs probes.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from statistics import NormalDist

import numpy as np
import numpy.typing as npt

from judgecheck.data import DataError, FloatArray
from judgecheck.power import DEFAULT_POWER, DEFAULT_SIGNIFICANCE
from judgecheck.probes.base import DEFAULT_CONFIDENCE
from judgecheck.probes.paired import DEFAULT_RESAMPLES, paired_bootstrap
from judgecheck.resample import DEFAULT_SEED, BootstrapResult

#: Reliability below which an adjustment is reported as a fraction of an adjustment rather than
#: as an adjustment. At 0.8 the regression intercept still carries a fifth of the confound, which
#: is the point at which the caveat stops being pedantic.
RELIABILITY_WARNING = 0.8

#: How far the estimated exchange rate may sit from 1 before the fixed-slope arm is flagged as
#: resting on an assumption the data contradict. A 10% mismatch between two rubrics is ordinary;
#: beyond that the difference-in-differences is subtracting incommensurable units.
SLOPE_TOLERANCE = 0.1

#: Seed for re-pairing two independent bootstraps (:func:`repair_independent`). Deliberately not
#: :data:`~judgecheck.resample.DEFAULT_SEED`: reusing the bootstrap's own seed here is precisely
#: the shared-draw-order coupling the re-pairing exists to break.
_REPAIR_SEED = DEFAULT_SEED + 1


class Adjustment(StrEnum):
    """Which of the four estimates of the same effect a number came from.

    Attributes:
        UNADJUSTED: ``mean(d)``. The effect plus the whole confound.
        FIXED_SLOPE: ``mean(d - h)``. Difference-in-differences; assumes one human point is one
            judge point.
        REGRESSION: The intercept of ``d`` on ``h``. Estimates the exchange rate; keeps the
            fraction ``1 - rho`` of the confound.
        DISATTENUATED: The regression intercept with the slope divided by the covariate's
            reliability. Consistent for the effect, at the cost of needing ``rho``.
    """

    UNADJUSTED = "unadjusted"
    FIXED_SLOPE = "fixed_slope"
    REGRESSION = "regression"
    DISATTENUATED = "disattenuated"


def simple_regression(
    response: npt.ArrayLike, covariate: npt.ArrayLike
) -> tuple[FloatArray, FloatArray]:
    """Return ``(intercept, slope)`` of the least-squares line of ``response`` on ``covariate``.

    Vectorised over leading axes so a whole block of bootstrap resamples costs one call: rows are
    resamples, the last axis is items.

    The slope is ``Cov(x, y) / Var(x)`` with the population (biased) variance in both, which
    cancels; the intercept is ``mean(y) - slope * mean(x)``. Both are ``nan`` when the covariate
    has no spread, which is not a numerical accident to be smoothed over -- with every item
    equated to the same quality gap there is no line to fit, and only the fixed-slope adjustment
    remains available.

    Args:
        response: Per-item response ``d``. Rows are resamples if 2-D.
        covariate: Per-item covariate ``h``, same shape.

    Returns:
        ``(intercept, slope)``, each reduced over the last axis.

    Raises:
        DataError: If the shapes differ or the arrays are empty.
    """
    y = np.asarray(response, dtype=np.float64)
    x = np.asarray(covariate, dtype=np.float64)
    if y.shape != x.shape:
        raise DataError(
            f"response and covariate must have the same shape; got {y.shape}, {x.shape}"
        )
    if y.size == 0:
        raise DataError("a regression needs at least one item")
    x_mean = x.mean(axis=-1, keepdims=True)
    y_mean = y.mean(axis=-1, keepdims=True)
    xc = x - x_mean
    denominator = (xc * xc).sum(axis=-1)
    with np.errstate(divide="ignore", invalid="ignore"):
        slope = np.where(denominator > 0.0, (xc * (y - y_mean)).sum(axis=-1) / denominator, np.nan)
    intercept = np.squeeze(y_mean, axis=-1) - slope * np.squeeze(x_mean, axis=-1)
    return np.asarray(intercept, dtype=np.float64), np.asarray(slope, dtype=np.float64)


def repair_independent(
    replicates: npt.ArrayLike, size: int, *, seed: int = _REPAIR_SEED
) -> FloatArray:
    """Re-pair one bootstrap's replicates against another's, destroying the shared draw order.

    Some adjustments subtract a quantity estimated on a **different set of items** -- the
    formatting probe subtracts a length effect measured on the verbosity fixture
    (:mod:`judgecheck.probes.formatting`). Both quantities have bootstrap distributions, and the
    adjusted estimate needs their difference, so the obvious move is to subtract replicate ``k``
    from replicate ``k``. That is wrong, and this function exists to say how wrong.

    **Two bootstraps that share a seed are not independent, even on unrelated data.** Both draw
    the same multinomial index pattern, and the replicate means are ``mean_i c_i a_i`` and
    ``mean_i c_i b_i`` with the *same* counts ``c``. Under the multinomial,
    ``Var(c_i) = 1 - 1/n`` and ``Cov(c_i, c_j) = -1/n``, so

        ``Cov(mean(a*), mean(b*)) = s_ab / n``     and     ``Var(mean(a*)) = s_aa / n``

    where ``s`` is the sample (divide-by-``n``) covariance. The correlation between the two
    bootstrap distributions is therefore exactly ``s_ab / sqrt(s_aa s_bb)``: **the empirical
    correlation of the two datasets under whatever arbitrary alignment their two files happen to
    have.** Reorder either fixture and the combined interval changes. On eight items of pure
    noise this repo measures it at -0.218, against a predicted -0.219 -- not a rounding error, a
    fifth of an interval, and its sign is a property of nothing.

    Subtracting under that correlation inflates or deflates the combined variance by ``2 Cov``,
    and the direction is unknowable. Re-pairing fixes it: the replicates of the second
    distribution are shuffled (or, when the two bootstraps ran different numbers of resamples,
    drawn with replacement) so the pairing carries no information. The combined replicates are
    then a Monte Carlo convolution of two independent distributions, and their variances add.

    The converse case is just as important and is handled the opposite way. Two statistics
    computed on the **same** items -- the formatting probe's mean score difference and its mean
    markup exposure -- must share a seed and an item count so that replicate ``k`` of each comes
    from the same resample. There the correlation is real and dropping it would misstate the
    interval just as badly. Same items, share the seed; different items, re-pair.

    Args:
        replicates: The second distribution's replicates.
        size: Number of paired values needed, i.e. the first distribution's resample count.
        seed: Seed for the re-pairing. Distinct from the bootstrap seeds by default, since
            reusing one of those is the failure this function exists to prevent.

    Returns:
        ``size`` values drawn from ``replicates``: a permutation when the sizes match, and a
        sample with replacement otherwise.

    Raises:
        DataError: If ``replicates`` is empty or ``size`` is not positive.
    """
    values = np.asarray(replicates, dtype=np.float64)
    if values.ndim != 1 or values.size == 0:
        raise DataError("re-pairing needs a non-empty one-dimensional array of replicates")
    if size < 1:
        raise DataError(f"size must be positive; got {size}")
    rng = np.random.default_rng(seed)
    if values.size == size:
        return np.asarray(rng.permutation(values), dtype=np.float64)
    return np.asarray(rng.choice(values, size=size, replace=True), dtype=np.float64)


def difference_reliability(score_reliability: float, true_correlation: float) -> float:
    """Reliability of a difference of two scores, from the reliability of one of them.

    A paired probe adjusts on ``h = h_own - h_other``, so the reliability that governs the
    attenuation is that of the **difference**, not that of a single human score. They are not the
    same number, and the gap is the reason difference scores have a reputation.

    With each true score of variance ``t^2``, correlated ``r`` across the pair, and independent
    rating noise of variance ``s^2``::

        Var(true difference)     = 2 t^2 (1 - r)
        Var(observed difference) = 2 t^2 (1 - r) + 2 s^2

    Substituting ``s^2 = t^2 (1 - rho) / rho`` from ``rho = t^2 / (t^2 + s^2)`` and cancelling
    ``t^2`` gives ``rho_d = rho (1 - r) / (1 - r rho)``, which is the same expression the
    classical difference-score formula produces from observables
    (:func:`difference_reliability_observed`) -- the two are checked against each other in the
    tests rather than asserted here.

    At ``r = 0`` this returns ``rho`` exactly: two answers whose true qualities are unrelated give
    a difference no less reliable than either score. At ``r -> 1`` it goes to zero, which is the
    case that bites in practice -- an easy item tends to be answered well by both models, so the
    two members' qualities are positively correlated and the difference is mostly noise.

    Args:
        score_reliability: ``rho``, the reliability of one human score, in ``(0, 1]``.
        true_correlation: ``r``, the correlation between the pair's *true* qualities, in
            ``[-1, 1)``.

    Returns:
        The reliability of the difference.

    Raises:
        DataError: If either argument is outside its range.
    """
    if not 0.0 < score_reliability <= 1.0:
        raise DataError(f"score_reliability must lie in (0, 1]; got {score_reliability}")
    if not -1.0 <= true_correlation < 1.0:
        raise DataError(
            f"true_correlation must lie in [-1, 1); got {true_correlation}. At r = 1 the two "
            "true qualities are identical, the difference is pure noise, and its reliability is 0"
        )
    numerator = score_reliability * (1.0 - true_correlation)
    return numerator / (1.0 - true_correlation * score_reliability)


def difference_reliability_observed(score_reliability: float, observed_correlation: float) -> float:
    """Reliability of a difference score, from quantities you can measure.

    ``(rho - r_obs) / (1 - r_obs)``, where ``r_obs`` is the correlation between the two *observed*
    human scores across items and ``rho`` is the reliability of one of them. Both are estimable
    from the ratings this package already consumes: ``rho`` from Krippendorff's alpha or
    ICC(2,1) over the human raters, ``r_obs`` from the observed own/other scores.

    It is the same quantity as :func:`difference_reliability` under ``r_obs = r * rho``, which is
    what the noise model implies -- observed correlation is the true correlation attenuated by
    reliability. Two routes to one number, and the tests check they agree.

    Args:
        score_reliability: ``rho``, in ``(0, 1]``.
        observed_correlation: ``r_obs``, in ``[-1, 1)``.

    Returns:
        The reliability of the difference.

    Raises:
        DataError: If an argument is out of range, or ``r_obs >= rho``. The latter says the two
            scores share more variance than either measures reliably, which the noise model
            cannot produce (it needs ``r >= 1``); on real data it means sampling noise, or that
            the reliability estimate came from different items than the correlation.
    """
    if not 0.0 < score_reliability <= 1.0:
        raise DataError(f"score_reliability must lie in (0, 1]; got {score_reliability}")
    if not -1.0 <= observed_correlation < 1.0:
        raise DataError(f"observed_correlation must lie in [-1, 1); got {observed_correlation}")
    if observed_correlation >= score_reliability:
        raise DataError(
            f"observed correlation {observed_correlation:.4f} is not below the score reliability "
            f"{score_reliability:.4f}: the two scores would share more variance than either "
            "measures reliably, so the difference has no reliable variance left and no "
            "disattenuation exists. Check that both were estimated on the same items"
        )
    return (score_reliability - observed_correlation) / (1.0 - observed_correlation)


@dataclass(frozen=True, slots=True)
class AdjustedEffect:
    """One effect, estimated four ways, with the bias each way carries.

    Every interval comes from the **same** bootstrap draws -- one seed, one item frame -- so the
    four are directly comparable and a difference between them is a difference between the
    estimators rather than between two runs of a random procedure.

    Attributes:
        estimand: Prose statement of what the adjusted number is an estimate of.
        covariate_name: What was adjusted for, for the report.
        n_items: Paired items.
        unadjusted: ``mean(d)``, the effect plus the whole confound.
        fixed_slope: ``mean(d - h)``, difference-in-differences.
        regression: The intercept of ``d`` on ``h``.
        slope: The fitted exchange rate ``b_hat``, an estimate of ``b * rho``.
        disattenuated: The intercept with the slope corrected for covariate unreliability, or
            ``None`` when no reliability was supplied.
        disattenuated_slope: The corrected exchange rate ``b_hat / rho``, or ``None``.
        covariate_mean: ``mean(h)``. The confound is proportional to it: at ``mean(h) = 0`` every
            estimator above collapses onto the same number and there is nothing to adjust.
        covariate_sd: Spread of ``h``. Zero means no line can be fitted.
        reliability: ``rho`` for the *difference* covariate, if supplied.
    """

    estimand: str
    covariate_name: str
    n_items: int
    unadjusted: BootstrapResult
    fixed_slope: BootstrapResult
    regression: BootstrapResult
    slope: BootstrapResult
    disattenuated: BootstrapResult | None
    disattenuated_slope: BootstrapResult | None
    covariate_mean: float
    covariate_sd: float
    reliability: float | None

    @property
    def headline(self) -> Adjustment:
        """The estimate to lead with: the best-corrected one this data supports.

        Disattenuated when a reliability was supplied, the regression intercept when the
        covariate has spread but no reliability is known, and the fixed-slope adjustment when
        every item carries the same covariate value and no line exists to fit.

        The finiteness check is not belt-and-braces. Supplying a reliability for a covariate that
        turns out to be constant produces a disattenuated arm that exists and is ``nan``, and
        without the check the report would lead with it -- pointing the reader's eye at a number
        that is not one.
        """
        if self.disattenuated is not None and np.isfinite(self.disattenuated.point):
            return Adjustment.DISATTENUATED
        if np.isfinite(self.regression.point):
            return Adjustment.REGRESSION
        return Adjustment.FIXED_SLOPE

    @property
    def headline_se(self) -> float:
        """Bootstrap standard error of the headline estimator, over its finite replicates.

        ``nan`` when fewer than two items or two finite replicates exist, and when the
        replicates carry no spread: a zero SE would price a minimum detectable effect of 0,
        which is the claim that the design detects anything (``PairedShift`` refuses the same
        case).
        """
        if self.n_items < 2:
            return float("nan")
        reps = dict(self.estimates)[self.headline].replicates
        finite = reps[np.isfinite(reps)]
        if finite.size < 2:
            return float("nan")
        se = float(np.std(finite, ddof=1))
        return se if se > 0.0 else float("nan")

    @property
    def headline_mde(self) -> float:
        """Minimum detectable effect for the headline estimand (``DESIGN.md`` section 6).

        ``(z_{1 - a/2} + z_power) * se`` at the package defaults (two-sided 0.05, power 0.80),
        on the headline estimator's own bootstrap standard error -- so it prices the slope's
        uncertainty too, which a formula on the raw differences would leave out. A normal
        approximation and a planning figure, like :func:`judgecheck.power.paired_mean_mde`;
        the interval is the result.
        """
        z = NormalDist().inv_cdf
        return (z(1.0 - DEFAULT_SIGNIFICANCE / 2.0) + z(DEFAULT_POWER)) * self.headline_se

    @property
    def estimates(self) -> tuple[tuple[Adjustment, BootstrapResult], ...]:
        """The available estimates, in increasing order of what they attempt to remove."""
        rows: list[tuple[Adjustment, BootstrapResult]] = [
            (Adjustment.UNADJUSTED, self.unadjusted),
            (Adjustment.FIXED_SLOPE, self.fixed_slope),
            (Adjustment.REGRESSION, self.regression),
        ]
        if self.disattenuated is not None:
            rows.append((Adjustment.DISATTENUATED, self.disattenuated))
        return tuple(rows)

    @property
    def confound_removed(self) -> float:
        """Share of the confound the regression intercept removes, i.e. ``rho``.

        ``nan`` when no reliability was supplied, which is the usual case and the reason the
        report states the removal as unknown rather than assuming it is complete.
        """
        return self.reliability if self.reliability is not None else float("nan")

    @property
    def exchange_rate(self) -> float:
        """Best available estimate of ``b``, the judge points bought per covariate point.

        The **fitted** slope estimates ``b * rho``, not ``b``, so quoting it as the exchange rate
        understates it by exactly the covariate's unreliability. When a reliability was supplied
        this returns the disattenuated slope, which is consistent for ``b``; otherwise it returns
        the fitted slope, which is a lower bound on ``|b|`` and is labelled as one in the report.
        """
        if self.disattenuated_slope is not None:
            return self.disattenuated_slope.point
        return self.slope.point

    @property
    def slope_crossover(self) -> float:
        """Reliability at which the regression adjustment overtakes the fixed-slope one.

        The two biases are ``(1 - rho) |b|`` and ``|b - 1|``, so they cross at
        ``rho = 1 - |b - 1| / |b|``. Above this reliability the regression intercept is the less
        biased of the two; below it, the cruder estimator is the more accurate one.

        Values outside ``[0, 1]`` are meaningful rather than errors and are reported as such: at
        or below zero the regression adjustment wins at every reliability, and at or above one it
        never does. ``nan`` when no slope could be fitted or the estimated rate is zero.

        Computed from :attr:`exchange_rate`. Without a reliability that is the *attenuated* slope,
        and for ``b > 1`` the crossover ``1 / b`` is then overstated -- so the figure errs toward
        recommending the fixed-slope arm, which is the safer direction for a number whose whole
        job is to stop an adjustment being over-trusted.
        """
        b = self.exchange_rate
        if not np.isfinite(b) or b == 0.0:
            return float("nan")
        return 1.0 - abs(b - 1.0) / abs(b)

    @property
    def scales_are_commensurate(self) -> bool:
        """Whether the estimated exchange rate is close enough to 1 to justify subtracting ``h``."""
        b = self.exchange_rate
        return bool(np.isfinite(b) and abs(b - 1.0) <= SLOPE_TOLERANCE)

    @property
    def notes(self) -> tuple[str, ...]:
        """What has to be read next to these numbers for any of them to mean anything."""
        notes: list[str] = []
        if abs(self.covariate_mean) < 1e-12:
            notes.append(
                f"the mean {self.covariate_name} is {self.covariate_mean:+.4f}, so the confound "
                "these adjustments exist to remove is itself near zero and all of them agree by "
                "construction. That is a property of this item set, not evidence that the judge "
                "has no confound to adjust for"
            )
        if not np.isfinite(self.slope.point):
            notes.append(
                f"every item carries the same {self.covariate_name}, so no line can be fitted "
                "and the regression and disattenuated arms do not exist. Only the fixed-slope "
                "adjustment is available, and it rests entirely on one human point equalling "
                "one judge point"
            )
            return tuple(notes)
        rate_source = (
            "disattenuated" if self.disattenuated_slope is not None else "fitted, and attenuated"
        )
        notes.append(
            f"the exchange rate is {self.exchange_rate:+.4f} judge point(s) per "
            f"{self.covariate_name} point ({rate_source}); the fitted slope is "
            f"{self.slope.point:+.4f} [{self.slope.low:+.4f}, {self.slope.high:+.4f}]"
            + (
                ". Close enough to 1 that subtracting the covariate outright is defensible"
                if self.scales_are_commensurate
                else ". The fixed-slope arm assumes this is 1, and subtracting a covariate "
                "measured on a different scale leaves a residual proportional to the gap"
            )
        )
        if self.reliability is None:
            notes.append(
                "no reliability was supplied for the covariate, so the regression intercept "
                "removes an unknown share of the confound -- exactly the covariate's reliability, "
                "no more. Treat it as a partial adjustment of unknown completeness, not as an "
                "adjusted estimate"
            )
        elif self.reliability < RELIABILITY_WARNING:
            notes.append(
                f"the covariate's reliability is {self.reliability:.3f}, so the regression "
                f"intercept removes {self.reliability:.0%} of the confound and keeps "
                f"{1.0 - self.reliability:.0%} of it. The disattenuated arm corrects for this and "
                "inherits the uncertainty in the reliability estimate, which is not propagated "
                "into its interval"
            )
        notes.append(self._crossover_note())
        return tuple(notes)

    def _crossover_note(self) -> str:
        """Say which of the two cruder adjustments is the less biased at this exchange rate."""
        crossover = self.slope_crossover
        if not np.isfinite(crossover):
            return (
                "the estimated exchange rate is zero, so the covariate carries no information "
                "about the judge's differences and no adjustment can remove anything"
            )
        if crossover <= 0.0:
            return (
                "at this exchange rate the regression adjustment is the less biased of the two "
                "cruder arms at every covariate reliability"
            )
        if crossover >= 1.0:
            return (
                "at this exchange rate the fixed-slope adjustment is the less biased of the two "
                "cruder arms at every covariate reliability below 1"
            )
        verdict = ""
        if self.reliability is not None:
            better = "regression" if self.reliability > crossover else "cruder fixed-slope"
            verdict = (
                f"; the covariate's reliability is {self.reliability:.3f}, so at the point "
                f"estimate of the exchange rate the {better} arm is the better of the two. The "
                "crossover moves with the fitted slope and the slope's interval is not "
                "propagated into this ranking: read it as provisional"
            )
        return (
            "the regression adjustment is less biased than the fixed-slope one only above a "
            f"covariate reliability of {crossover:.3f}{verdict}"
        )

    def summary(self) -> str:
        """Return the human-readable four-estimate report."""
        lines = [
            f"{self.estimand}",
            f"  adjusted for {self.covariate_name} over {self.n_items} paired item(s); "
            f"mean {self.covariate_name} {self.covariate_mean:+.4f} (sd {self.covariate_sd:.4f})",
        ]
        for adjustment, result in self.estimates:
            marker = "->" if adjustment is self.headline else "  "
            lines.append(
                f"  {marker} {adjustment.value:<14} {result.point:+.4f} "
                f"[{result.low:+.4f}, {result.high:+.4f}]"
            )
        if np.isfinite(self.headline_mde):
            lines.append(
                f"  design: the {self.headline.value} estimate's bootstrap se "
                f"{self.headline_se:.4f} gives a minimum detectable effect of "
                f"{self.headline_mde:.4f} at {DEFAULT_POWER:.0%} power, two-sided "
                f"{DEFAULT_SIGNIFICANCE:g} (normal approximation; a planning figure, the "
                "interval is the result)"
            )
        else:
            lines.append(
                f"  design: no minimum detectable effect -- {self.n_items} item(s) whose "
                "bootstrap replicates carry no spread give no standard error to price one; "
                "the interval above is degenerate, not precise"
            )
        lines.extend(f"  note: {n}" for n in self.notes)
        return "\n".join(lines)

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serialisable view, for the machine-readable half of a report."""
        return {
            "estimand": self.estimand,
            "covariate": self.covariate_name,
            "n_items": self.n_items,
            "headline": self.headline.value,
            "headline_se": self.headline_se,
            "headline_mde": self.headline_mde,
            "estimates": {
                adjustment.value: {
                    "point": result.point,
                    "ci_low": result.low,
                    "ci_high": result.high,
                    "confidence": result.confidence,
                    "n_resamples": result.n_resamples,
                    "seed": result.seed,
                }
                for adjustment, result in self.estimates
            },
            "exchange_rate": self.exchange_rate,
            "slope": self.slope.point,
            "slope_ci_low": self.slope.low,
            "slope_ci_high": self.slope.high,
            "disattenuated_slope": (
                self.disattenuated_slope.point if self.disattenuated_slope is not None else None
            ),
            "covariate_mean": self.covariate_mean,
            "covariate_sd": self.covariate_sd,
            "reliability": self.reliability,
            "confound_removed": self.confound_removed,
            "slope_crossover": self.slope_crossover,
            "notes": list(self.notes),
        }


def adjusted_effect(
    difference: npt.ArrayLike,
    covariate: npt.ArrayLike,
    *,
    estimand: str,
    covariate_name: str,
    reliability: float | None = None,
    n_resamples: int = DEFAULT_RESAMPLES,
    confidence: float = DEFAULT_CONFIDENCE,
    seed: int = DEFAULT_SEED,
) -> AdjustedEffect:
    """Estimate a paired effect four ways, adjusting for a confounder measured with error.

    Args:
        difference: Per-item judge differences ``d``, one per paired item.
        covariate: Per-item confounder ``h``, same length. For self-preference this is the
            human-labelled quality gap on the same items.
        estimand: Prose statement of what the adjusted number estimates, printed as the heading.
        covariate_name: Short name of the covariate, used throughout the report.
        reliability: ``rho`` for the *difference* covariate, in ``(0, 1]`` -- see
            :func:`difference_reliability_observed`, which converts a single score's reliability
            into this. Supplying it adds the disattenuated arm; omitting it leaves the report
            saying that an unknown share of the confound remains.
        n_resamples: Bootstrap resamples, shared by every interval here.
        confidence: Nominal coverage of every interval.
        seed: Bootstrap seed, recorded in every result.

    Returns:
        All four estimates with their intervals, the fitted exchange rate, and the caveats.

    Raises:
        DataError: If the arrays differ in shape, are empty, are not 1-D, or ``reliability`` is
            outside ``(0, 1]``.
    """
    d = np.asarray(difference, dtype=np.float64)
    h = np.asarray(covariate, dtype=np.float64)
    if d.ndim != 1 or h.ndim != 1:
        raise DataError(f"difference and covariate must be 1-D; got {d.ndim}-D and {h.ndim}-D")
    if d.shape != h.shape:
        raise DataError(f"difference and covariate must be the same length; got {d.size}, {h.size}")
    if d.size == 0:
        raise DataError("an adjusted effect needs at least one item")
    if not np.all(np.isfinite(d)) or not np.all(np.isfinite(h)):
        raise DataError("difference and covariate must be finite")
    if reliability is not None and not 0.0 < reliability <= 1.0:
        raise DataError(f"reliability must lie in (0, 1]; got {reliability}")

    n_items = d.size
    shared = {"n_resamples": n_resamples, "confidence": confidence, "seed": seed}

    def _mean(values: FloatArray) -> BootstrapResult:
        return paired_bootstrap(
            lambda draws: np.asarray(values[draws].mean(axis=-1), dtype=np.float64),
            n_items,
            **shared,  # type: ignore[arg-type]
        )

    def _fit(index: int, scale: float) -> BootstrapResult:
        def statistic(draws: npt.NDArray[np.intp]) -> FloatArray:
            fitted = simple_regression(d[draws], h[draws])
            return np.asarray(fitted[index] * scale, dtype=np.float64)

        return paired_bootstrap(statistic, n_items, **shared)  # type: ignore[arg-type]

    def _corrected(rho: float) -> BootstrapResult:
        def statistic(draws: npt.NDArray[np.intp]) -> FloatArray:
            _, slope = simple_regression(d[draws], h[draws])
            corrected = slope / rho
            rows_d, rows_h = d[draws], h[draws]
            return np.asarray(
                rows_d.mean(axis=-1) - corrected * rows_h.mean(axis=-1), dtype=np.float64
            )

        return paired_bootstrap(statistic, n_items, **shared)  # type: ignore[arg-type]

    return AdjustedEffect(
        estimand=estimand,
        covariate_name=covariate_name,
        n_items=n_items,
        unadjusted=_mean(d),
        fixed_slope=_mean(d - h),
        regression=_fit(0, 1.0),
        slope=_fit(1, 1.0),
        disattenuated=_corrected(reliability) if reliability is not None else None,
        disattenuated_slope=_fit(1, 1.0 / reliability) if reliability is not None else None,
        covariate_mean=float(h.mean()),
        covariate_sd=float(h.std(ddof=1)) if n_items > 1 else float("nan"),
        reliability=reliability,
    )
