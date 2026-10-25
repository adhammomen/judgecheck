"""The intraclass correlation, two-way random effects, absolute agreement.

``ICC(2,1)`` and ``ICC(2,k)`` in Shrout & Fleiss' (1979) numbering; ``ICC(A,1)`` and ``ICC(A,k)``
in McGraw & Wong's (1996). Form 2 is the one judge evaluation wants: raters are a *random* sample
from a population of possible raters (you care whether the next judge run, or the next human
annotator, would agree), and agreement is **absolute**, not consistency -- a judge that scores
every item exactly two points high is not interchangeable with a human, however perfectly it
tracks them.

What this adds over Krippendorff's alpha, and the reason it is worth a second implementation: the
ANOVA **separates systematic rater offset from residual noise**. Alpha returns one number for
"they disagree"; the variance components say whether the judge sits at a different level from the
humans (large ``var_raters``) or is noisy around the right level (large ``var_error``). Those two
failures have different fixes -- recalibrate the prompt's scale anchors, versus average more
samples -- so collapsing them loses the actionable part.

Cost of the choice: form 2 needs a **balanced, fully crossed** design (every rater rates every
unit) and treats scores as **interval**. Both are real restrictions, and this module refuses
rather than approximating around them. Unbalanced or ordinal data is alpha's job.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from judgecheck.data import DataError, Level, Ratings


@dataclass(frozen=True, slots=True)
class ICCResult:
    """Both form-2 ICCs together with the ANOVA they come from.

    The mean squares and variance components travel with the coefficient because they are what
    makes a low ICC diagnosable. ``var_raters`` large relative to ``var_error`` means the raters
    disagree about *level* -- a fixable calibration problem; the reverse means they are noisy.

    Variance components are method-of-moments estimates and are reported **untruncated**: a
    negative one is not a bug, it is the estimator saying the corresponding true variance is
    indistinguishable from zero given this much data. Truncating to zero would silently bias
    the components upward, so the number is shown as computed.

    Attributes:
        single: ``ICC(2,1)`` -- reliability of one rater's single score.
        average: ``ICC(2,k)`` -- reliability of the mean of all ``k`` raters. Always at least as
            large as :attr:`single` when both are positive; averaging cancels noise.
        n_units: Units in the design.
        n_raters: Raters in the design, ``k``.
        ms_units: ``MS_R``, between-units mean square, ``df = n - 1``.
        ms_raters: ``MS_C``, between-raters mean square, ``df = k - 1``.
        ms_error: ``MS_E``, residual mean square, ``df = (n - 1)(k - 1)``.
        var_units: ``(MS_R - MS_E) / k`` -- variance of true unit quality.
        var_raters: ``(MS_C - MS_E) / n`` -- variance of systematic rater offset.
        var_error: ``MS_E`` -- residual, rater-by-unit interaction plus measurement noise.
        undefined_reason: Why the coefficients are ``nan``, or ``None`` when defined.
    """

    single: float
    average: float
    n_units: int
    n_raters: int
    ms_units: float
    ms_raters: float
    ms_error: float
    var_units: float
    var_raters: float
    var_error: float
    undefined_reason: str | None = None

    @property
    def is_defined(self) -> bool:
        """Whether the coefficients have values."""
        return self.undefined_reason is None

    def summary(self) -> str:
        """Return a two-line human summary: the coefficients, then where the variance sits.

        Variance is reported as shares only when every component is non-negative. A negative
        method-of-moments estimate makes a percentage-of-total meaningless -- shares would not
        even lie in ``[0, 1]`` -- so the raw components are printed instead, with the reason.
        """
        if not self.is_defined:
            return f"ICC undefined: {self.undefined_reason}"
        components = (self.var_units, self.var_raters, self.var_error)
        total = sum(components)
        if min(components) >= 0.0 and total > 0.0:
            variance = (
                f"variance: units {self.var_units / total:.1%}, "
                f"rater offset {self.var_raters / total:.1%}, "
                f"residual {self.var_error / total:.1%}"
            )
        else:
            variance = (
                f"variance: units {self.var_units:.4g}, rater offset {self.var_raters:.4g}, "
                f"residual {self.var_error:.4g} -- not shown as shares because a component is "
                "negative, i.e. the corresponding true variance is indistinguishable from zero "
                "at this sample size"
            )
        return (
            f"ICC(2,1) = {self.single:.4f}, ICC(2,{self.n_raters}) = {self.average:.4f} "
            f"over {self.n_units} unit(s) x {self.n_raters} rater(s)\n  {variance}"
        )


def icc(ratings: Ratings) -> ICCResult:
    """Compute ``ICC(2,1)`` and ``ICC(2,k)`` by two-way random-effects ANOVA.

    The design must be balanced and fully crossed and the data numeric, because form 2 is
    defined over exactly that. Coefficients are built from the variance components::

        var_units  = (MS_R - MS_E) / k
        var_raters = (MS_C - MS_E) / n
        var_error  =  MS_E

        ICC(2,1) = var_units / (var_units + var_raters + var_error)
        ICC(2,k) = var_units / (var_units + (var_raters + var_error) / k)

    which is algebraically the same as the mean-square form usually quoted,
    ``(MS_R - MS_E) / (MS_R + (k-1) MS_E + k (MS_C - MS_E) / n)``. The test suite implements that
    form independently and checks the two agree, so neither is taken on trust.

    ``ICC(2,1)`` may come out negative. That is not an error: it means the between-unit mean
    square fell below the residual, so these data carry no detectable unit-level signal.

    Args:
        ratings: A numeric (interval or ratio) dataset, fully crossed, at least two raters and
            at least two units.

    Returns:
        Both coefficients with the ANOVA behind them. ``nan`` with a reason when total variance
        is zero -- every rating identical -- because "no variation to apportion" is an answer,
        not a programming error.

    Raises:
        DataError: If the data are categorical, unbalanced, or too small for the ANOVA.
    """
    if ratings.categories is not None:
        raise DataError(
            f"the ICC treats scores as interval measurements; this dataset is "
            f"{ratings.level.value}, whose values are category positions. Use "
            "alpha(level='ordinal'), or rebuild the dataset at interval level if you are "
            "willing to assert that the gap from 3 to 4 equals the gap from 8 to 9 "
            "(DESIGN.md section 3)."
        )
    if not ratings.is_fully_crossed:
        raise DataError(
            "ICC form 2 requires a balanced, fully crossed design (every rater rates every "
            f"unit); this dataset has {ratings.n_observations} of "
            f"{ratings.n_units * ratings.n_raters} possible ratings. Use Krippendorff's alpha, "
            "which is defined for unbalanced designs (DESIGN.md section 4)."
        )
    if ratings.n_raters < 2:
        raise DataError("the ICC needs at least two raters")
    if ratings.n_units < 2:
        raise DataError("the ICC needs at least two units; MS_R has n - 1 degrees of freedom")

    # (n_units, n_raters), dense by the fully-crossed check above.
    scores = ratings.matrix().T
    n, k = scores.shape
    grand = float(scores.mean())

    unit_means = scores.mean(axis=1)
    rater_means = scores.mean(axis=0)
    ss_units = float(k * ((unit_means - grand) ** 2).sum())
    ss_raters = float(n * ((rater_means - grand) ** 2).sum())
    ss_total = float(((scores - grand) ** 2).sum())
    # The residual is computed from its own definition rather than as SS_total - SS_units -
    # SS_raters. The identity holds exactly in real arithmetic, but the subtraction can land a
    # hair below zero on perfectly additive data -- which is a *floating-point* artifact, not the
    # meaningful negative that a variance component can legitimately take -- and a negative MS_E
    # would push the ICC above 1. Squaring the residuals cannot go negative. The test suite pins
    # the identity as a cross-check.
    residual = scores - unit_means[:, None] - rater_means[None, :] + grand
    ss_error = float((residual**2).sum())

    ms_units = ss_units / (n - 1.0)
    ms_raters = ss_raters / (k - 1.0)
    ms_error = ss_error / ((n - 1.0) * (k - 1.0))

    var_units = (ms_units - ms_error) / k
    var_raters = (ms_raters - ms_error) / n
    var_error = ms_error

    denominator_single = var_units + var_raters + var_error
    denominator_average = var_units + (var_raters + var_error) / k

    def build(single: float, average: float, reason: str | None = None) -> ICCResult:
        return ICCResult(
            single=single,
            average=average,
            n_units=n,
            n_raters=k,
            ms_units=ms_units,
            ms_raters=ms_raters,
            ms_error=ms_error,
            var_units=var_units,
            var_raters=var_raters,
            var_error=var_error,
            undefined_reason=reason,
        )

    if ss_total == 0.0:
        return build(
            float("nan"),
            float("nan"),
            "every rating takes the same value, so there is no variance to apportion between "
            "units, raters and residual",
        )
    if denominator_single == 0.0 or denominator_average == 0.0:
        return build(
            float("nan"),
            float("nan"),
            "the estimated variance components sum to zero, so the ICC is 0/0",
        )
    return build(var_units / denominator_single, var_units / denominator_average)


def icc_single(ratings: Ratings) -> float:
    """Return ``ICC(2,1)`` alone, for use as a bootstrap statistic.

    Args:
        ratings: A numeric, fully crossed dataset.

    Returns:
        ``ICC(2,1)``, or ``nan`` where undefined.
    """
    return icc(ratings).single


def icc_average(ratings: Ratings) -> float:
    """Return ``ICC(2,k)`` alone, for use as a bootstrap statistic.

    Args:
        ratings: A numeric, fully crossed dataset.

    Returns:
        ``ICC(2,k)``, or ``nan`` where undefined.
    """
    return icc(ratings).average


def as_interval(ratings: Ratings) -> Ratings:
    """Re-declare a categorical dataset at interval level, using category positions as scores.

    This is the explicit statistical claim the ICC requires of ordinal rubric data: that the
    declared categories are equally spaced. It exists as a named function rather than a keyword
    argument so that the assertion appears in the caller's code and can be reported as an
    assumption (``DESIGN.md`` section 3), instead of happening silently inside a coefficient.

    Args:
        ratings: An ordinal dataset. Nominal data is refused -- position 0 versus position 2 of
            an unordered set is not a distance.

    Returns:
        The same observations at interval level, valued by declared category position.

    Raises:
        DataError: If the dataset is not ordinal.
    """
    if ratings.level is not Level.ORDINAL:
        raise DataError(
            f"only ordinal data can be re-declared as interval; this dataset is "
            f"{ratings.level.value}"
        )
    return Ratings(
        units=ratings.units,
        raters=ratings.raters,
        level=Level.INTERVAL,
        categories=None,
        unit_index=ratings.unit_index.copy(),
        rater_index=ratings.rater_index.copy(),
        values=ratings.values.astype(np.float64, copy=True),
    )
