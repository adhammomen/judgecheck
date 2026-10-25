"""How many items before alpha means anything: simulated precision, planning, and coverage.

``DESIGN.md`` section 5 promises a simulation tool rather than a formula, because there is no
closed form for the sampling distribution of Krippendorff's alpha on an unbalanced design.
This module is that tool. Given a :class:`~judgecheck.simulate.LatentScaleModel` -- a stated
assumption about the truth -- it answers:

* **What spread would I see?** :func:`alpha_precision` draws many datasets of a given size and
  reports the actual sampling interval of the estimate.
* **How many items do I need?** :func:`plan_units` walks a grid of item counts and returns the
  smallest that meets a precision target, with the whole curve attached so a reader can see
  how flat the return gets.
* **Does our own interval work?** :func:`bootstrap_coverage` runs the cluster bootstrap of
  ``resample.py`` inside the simulation and measures how often its 95% interval actually
  contains the truth. A tool that reports intervals owes the reader that number.

**The interval here is not a bootstrap interval, and that is deliberate.** The percentile band
across simulated datasets *is* the sampling distribution: it is the quantity the bootstrap is
trying to estimate. Planning against the truth rather than against an estimate of the truth is
both cheaper and more accurate, and it leaves the bootstrap free to be checked rather than
assumed -- which is what :func:`bootstrap_coverage` does.

**Cost note.** Alpha on continuous interval data builds a coincidence matrix over every
distinct value, so it is quadratic in the number of ratings and capped at
``MAX_DISTINCT_VALUES``. Rounded scales -- what a real rubric emits -- have a handful of
distinct values and cost nothing. Continuous models are for checking the algebra; ordinal
models are for planning.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from judgecheck.agreement.alpha import MAX_DISTINCT_VALUES, alpha
from judgecheck.data import DataError, FloatArray, Level, Ratings
from judgecheck.resample import DEFAULT_SEED, cluster_bootstrap
from judgecheck.simulate import LatentScaleModel

#: Simulation runs default to this many datasets: enough that the reported half-width is
#: stable to roughly its third decimal, cheap enough to run in a test.
DEFAULT_SIMULATIONS = 400


@dataclass(frozen=True, slots=True)
class PrecisionEstimate:
    """The sampling distribution of alpha at one design size.

    Attributes:
        n_units: Units requested per simulated dataset.
        n_simulations: Datasets drawn.
        confidence: Coverage of the reported band.
        mean: Mean of the estimates that were defined.
        sd: Standard deviation of those estimates -- the standard error of alpha at this size.
        low: Lower percentile of the sampling distribution.
        high: Upper percentile.
        n_undefined: Datasets on which alpha was undefined. Common at small ``n`` on skewed
            scales, where a draw can land every rating in one category.
        seed: Seed used, so the figure reproduces.
        split_gap: Absolute difference between the half-widths computed from the first and
            second halves of the simulations. This is the reported precision's *own* Monte
            Carlo error, measured rather than assumed; a planning decision resting on a
            difference smaller than this is resting on the seed.
        estimates: Every simulated alpha, in draw order.
    """

    n_units: int
    n_simulations: int
    confidence: float
    mean: float
    sd: float
    low: float
    high: float
    n_undefined: int
    seed: int
    split_gap: float
    estimates: FloatArray = field(default_factory=lambda: np.empty(0, dtype=np.float64))

    @property
    def half_width(self) -> float:
        """Half the width of the sampling band -- the plus-or-minus a report would quote."""
        return 0.5 * (self.high - self.low)

    def summary(self) -> str:
        """Return a one-line summary of what this design size buys."""
        undefined = f", {self.n_undefined} undefined" if self.n_undefined else ""
        return (
            f"n={self.n_units:>5}: alpha {self.mean:.4f} +/- {self.half_width:.4f} "
            f"({self.confidence:.0%} band [{self.low:.4f}, {self.high:.4f}], "
            f"se {self.sd:.4f}, split gap {self.split_gap:.4f}, "
            f"{self.n_simulations} sims{undefined})"
        )


def _simulated_alphas(
    model: LatentScaleModel,
    n_units: int,
    *,
    n_simulations: int,
    seed: int,
    level: Level | str | None,
) -> FloatArray:
    if n_simulations < 2:
        raise DataError("n_simulations must be at least 2 to describe a distribution")
    if model.scale is None and n_units * model.n_raters > MAX_DISTINCT_VALUES:
        raise DataError(
            f"a continuous model at {n_units} units would produce more than "
            f"{MAX_DISTINCT_VALUES} distinct values, which alpha's coincidence matrix refuses. "
            "Give the model a `scale=(low, high)` so it emits rubric integers -- which is what "
            "a real judge does anyway -- or plan at a smaller unit count."
        )
    rng = np.random.default_rng(seed)
    out = np.empty(n_simulations, dtype=np.float64)
    for i in range(n_simulations):
        out[i] = alpha(model.sample(n_units, rng), level=level).value
    return out


def alpha_precision(
    model: LatentScaleModel,
    n_units: int,
    *,
    n_simulations: int = DEFAULT_SIMULATIONS,
    confidence: float = 0.95,
    seed: int = DEFAULT_SEED,
    level: Level | str | None = None,
) -> PrecisionEstimate:
    """Simulate the sampling distribution of alpha at one design size.

    Args:
        model: The assumed data-generating process.
        n_units: Units per simulated dataset.
        n_simulations: Datasets to draw.
        confidence: Coverage of the reported band.
        seed: Seed for the draw stream.
        level: Measurement level to compute alpha at, defaulting to the dataset's own.

    Returns:
        The simulated distribution and the quantities a planner needs from it.

    Raises:
        DataError: If the simulation is too small to describe a distribution, if a continuous
            model would exceed the coincidence matrix's value cap, or if every draw was
            undefined.
    """
    if not 0.0 < confidence < 1.0:
        raise DataError(f"confidence must lie in (0, 1); got {confidence}")

    estimates = _simulated_alphas(
        model, n_units, n_simulations=n_simulations, seed=seed, level=level
    )
    finite = estimates[np.isfinite(estimates)]
    if finite.size == 0:
        raise DataError(
            f"alpha was undefined on all {n_simulations} simulated datasets at n={n_units}"
        )

    tail = 100.0 * (1.0 - confidence) / 2.0

    def band(values: FloatArray) -> tuple[float, float]:
        return float(np.percentile(values, tail)), float(np.percentile(values, 100.0 - tail))

    low, high = band(finite)
    midpoint = estimates.size // 2
    halves = [estimates[:midpoint], estimates[midpoint:]]
    widths = [band(h[np.isfinite(h)]) for h in halves if np.isfinite(h).sum() >= 2]
    split_gap = (
        abs((widths[0][1] - widths[0][0]) - (widths[1][1] - widths[1][0])) / 2.0
        if len(widths) == 2
        else float("nan")
    )

    return PrecisionEstimate(
        n_units=n_units,
        n_simulations=n_simulations,
        confidence=confidence,
        mean=float(finite.mean()),
        sd=float(finite.std(ddof=1)) if finite.size > 1 else float("nan"),
        low=low,
        high=high,
        n_undefined=int(estimates.size - finite.size),
        seed=seed,
        split_gap=split_gap,
        estimates=estimates,
    )


def estimate_population_alpha(
    model: LatentScaleModel,
    *,
    n_units: int = 20_000,
    seed: int = DEFAULT_SEED,
    level: Level | str | None = None,
) -> float:
    """Estimate the alpha a model converges to, by drawing one very large dataset.

    Needed because rounding to a rubric scale has no closed form: clipping compresses the tails
    and rounding adds within-rater variance, so the realized alpha is not
    :attr:`~judgecheck.simulate.LatentScaleModel.latent_alpha`. For a continuous model the
    analytic value is available directly as ``model.latent_population_alpha`` and this function
    is a check on it rather than a substitute.

    Args:
        model: The model.
        n_units: Size of the single large draw. This is an estimate with its own error, of
            order the per-dataset standard error at this size.
        seed: Seed for the draw.
        level: Measurement level to compute alpha at.

    Returns:
        The alpha of one large sample.

    Raises:
        DataError: If a continuous model would exceed the coincidence matrix's value cap.
    """
    if model.scale is None and n_units * model.n_raters > MAX_DISTINCT_VALUES:
        raise DataError(
            "a continuous model cannot be sampled this large: alpha's coincidence matrix caps "
            f"at {MAX_DISTINCT_VALUES} distinct values. Use model.latent_population_alpha, "
            "which is exact for continuous ratings."
        )
    rng = np.random.default_rng(seed)
    return float(alpha(model.sample(n_units, rng), level=level).value)


@dataclass(frozen=True, slots=True)
class UnitPlan:
    """The answer to "how many items", with the curve it was read off.

    Attributes:
        max_half_width: The precision target that was asked for.
        n_units: Smallest grid point meeting it, or ``None`` if none did.
        curve: Every grid point evaluated, in ascending order of size.
        note: What the caller should know before quoting the number.
    """

    max_half_width: float
    n_units: int | None
    curve: tuple[PrecisionEstimate, ...]
    note: str = ""

    def summary(self) -> str:
        """Return the plan as a short block: the answer, the caveat, then the curve."""
        if self.n_units is None:
            head = (
                f"no grid point reaches +/- {self.max_half_width:.3f}; the largest tried "
                f"({self.curve[-1].n_units} units) gives +/- {self.curve[-1].half_width:.4f}"
            )
        else:
            head = f"{self.n_units} units for +/- {self.max_half_width:.3f}"
        lines = [head, *([self.note] if self.note else []), *(e.summary() for e in self.curve)]
        return "\n".join(lines)


def precision_curve(
    model: LatentScaleModel,
    unit_counts: tuple[int, ...],
    *,
    n_simulations: int = DEFAULT_SIMULATIONS,
    confidence: float = 0.95,
    seed: int = DEFAULT_SEED,
    level: Level | str | None = None,
) -> tuple[PrecisionEstimate, ...]:
    """Simulate alpha's precision at each of several design sizes.

    Each size gets its own seed, derived from ``seed`` and the size, so that adding a point to
    the grid does not change the points already computed.

    Args:
        model: The assumed data-generating process.
        unit_counts: Design sizes to evaluate.
        n_simulations: Datasets per size.
        confidence: Coverage of the reported bands.
        seed: Base seed.
        level: Measurement level to compute alpha at.

    Returns:
        One estimate per size, in ascending order of size.

    Raises:
        DataError: If no sizes are given.
    """
    if not unit_counts:
        raise DataError("unit_counts must contain at least one design size")
    return tuple(
        alpha_precision(
            model,
            n,
            n_simulations=n_simulations,
            confidence=confidence,
            seed=seed + n,
            level=level,
        )
        for n in sorted(unit_counts)
    )


def plan_units(
    model: LatentScaleModel,
    *,
    max_half_width: float,
    unit_counts: tuple[int, ...] = (25, 50, 100, 200, 400, 800),
    n_simulations: int = DEFAULT_SIMULATIONS,
    confidence: float = 0.95,
    seed: int = DEFAULT_SEED,
    level: Level | str | None = None,
) -> UnitPlan:
    """Find the smallest grid size whose simulated band is no wider than the target.

    The answer is only as good as the model, and the note on the returned plan says so. It also
    warns when the winning size clears the target by less than the simulation's own Monte Carlo
    error, in which case the honest reading is "somewhere around here", not a specific integer.

    Args:
        model: The assumed data-generating process.
        max_half_width: Target half-width of the interval, in alpha units.
        unit_counts: Grid of design sizes to try.
        n_simulations: Datasets per size.
        confidence: Coverage of the bands.
        seed: Base seed.
        level: Measurement level to compute alpha at.

    Returns:
        The plan.

    Raises:
        DataError: If ``max_half_width`` is not positive.
    """
    if max_half_width <= 0.0:
        raise DataError("max_half_width must be positive")

    curve = precision_curve(
        model,
        unit_counts,
        n_simulations=n_simulations,
        confidence=confidence,
        seed=seed,
        level=level,
    )
    winner = next((e for e in curve if e.half_width <= max_half_width), None)
    notes = [f"assumes: {model.describe()}"]
    if winner is not None:
        margin = max_half_width - winner.half_width
        if np.isfinite(winner.split_gap) and margin < winner.split_gap:
            notes.append(
                f"it clears the target by {margin:.4f}, which is less than the simulation's own "
                f"Monte Carlo error ({winner.split_gap:.4f}); treat the neighbouring grid point "
                "as equally consistent with these runs"
            )
    return UnitPlan(
        max_half_width=max_half_width,
        n_units=None if winner is None else winner.n_units,
        curve=curve,
        note=" | ".join(notes),
    )


@dataclass(frozen=True, slots=True)
class CoverageResult:
    """How often the cluster-bootstrap interval actually contained the truth.

    Attributes:
        true_alpha: The value the intervals were scored against.
        nominal: Coverage the intervals claim.
        coverage: Coverage they achieved.
        n_simulations: Datasets drawn.
        n_resamples: Bootstrap resamples per dataset.
        n_units: Units per dataset.
        missed_low: Intervals lying entirely below the truth.
        missed_high: Intervals lying entirely above it.
        mean_width: Mean interval width.
        seed: Seed used.
    """

    true_alpha: float
    nominal: float
    coverage: float
    n_simulations: int
    n_resamples: int
    n_units: int
    missed_low: int
    missed_high: int
    mean_width: float
    seed: int

    @property
    def standard_error(self) -> float:
        """Binomial standard error of the coverage estimate itself."""
        p = self.coverage
        return float(np.sqrt(p * (1.0 - p) / self.n_simulations))

    def summary(self) -> str:
        """Return a one-line verdict, with the direction of any miss."""
        return (
            f"{self.coverage:.3f} coverage (nominal {self.nominal:.2f}, +/- "
            f"{1.96 * self.standard_error:.3f}) from {self.n_simulations} datasets of "
            f"{self.n_units} units, B={self.n_resamples}; missed low {self.missed_low}, "
            f"missed high {self.missed_high}, mean width {self.mean_width:.4f}"
        )


def bootstrap_coverage(
    model: LatentScaleModel,
    n_units: int,
    *,
    true_alpha: float | None = None,
    n_simulations: int = 100,
    n_resamples: int = 200,
    confidence: float = 0.95,
    seed: int = DEFAULT_SEED,
    level: Level | str | None = None,
) -> CoverageResult:
    """Measure the real coverage of the cluster-bootstrap interval under a known truth.

    This is the check that keeps ``resample.py`` honest. It is the only way to find out whether
    a 95% interval is a 95% interval, and the answer at small ``n`` is generally no: alpha is
    biased low in small samples and the percentile interval inherits the bias, so the miss is
    usually one-sided. Both directions are reported separately for that reason.

    Args:
        model: The assumed data-generating process.
        n_units: Units per simulated dataset.
        true_alpha: The truth to score against. Defaults to the analytic continuous value for
            an unrounded model; **required** for a rounded one, where no closed form exists --
            use :func:`estimate_population_alpha`, and remember that it is an estimate whose
            own error enters the coverage figure.
        n_simulations: Datasets drawn.
        n_resamples: Bootstrap resamples within each dataset.
        confidence: Nominal coverage of the intervals being tested.
        seed: Base seed.
        level: Measurement level to compute alpha at.

    Returns:
        The measured coverage.

    Raises:
        DataError: If a rounded model is used without an explicit ``true_alpha``, or if every
            dataset produced an undefined interval.
    """
    if true_alpha is None:
        if model.scale is not None:
            raise DataError(
                "true_alpha is required for a rounded model: rounding and clipping move the "
                "population alpha away from latent_alpha and there is no closed form for where "
                "it lands. Call estimate_population_alpha(model) and pass the result."
            )
        true_alpha = model.latent_population_alpha

    rng = np.random.default_rng(seed)
    covered = missed_low = missed_high = usable = 0
    widths: list[float] = []
    for i in range(n_simulations):
        sample = model.sample(n_units, rng)
        result = cluster_bootstrap(
            sample,
            lambda data: alpha(data, level=level).value,
            n_resamples=n_resamples,
            confidence=confidence,
            seed=seed + i,
        )
        if not (np.isfinite(result.low) and np.isfinite(result.high)):
            continue
        usable += 1
        widths.append(result.high - result.low)
        if result.high < true_alpha:
            missed_low += 1
        elif result.low > true_alpha:
            missed_high += 1
        else:
            covered += 1

    if usable == 0:
        raise DataError("every simulated dataset produced an undefined bootstrap interval")

    return CoverageResult(
        true_alpha=true_alpha,
        nominal=confidence,
        coverage=covered / usable,
        n_simulations=usable,
        n_resamples=n_resamples,
        n_units=n_units,
        missed_low=missed_low,
        missed_high=missed_high,
        mean_width=float(np.mean(widths)),
        seed=seed,
    )


def inclusion_probability(observed_density: float, n_raters: int) -> float:
    """Recover the per-rating inclusion probability from an observed density.

    A dataset's observed density -- ratings divided by units times raters -- is **not** the
    probability that a rating exists, and plugging it in as one builds a design denser than the
    real thing and reports a precision better than the real thing. The reason is survivorship:
    a unit that loses all ``m`` of its ratings does not appear as an empty row, it does not
    appear at all, so the units you can see are conditioned on having at least one rating.
    Under missingness completely at random with probability ``q``,

        observed density = q / (1 - (1 - q)^m)

    which is ``1/m`` at ``q -> 0`` and 1 at ``q = 1``, and increasing in between. Inverted here
    by bisection. Note the floor: an observed density below ``1/m`` is unreachable, because
    every unit that exists carries at least one of its ``m`` possible ratings.

    Args:
        observed_density: Ratings divided by units times raters, in ``[1/m, 1]``.
        n_raters: Raters in the design.

    Returns:
        The inclusion probability ``q``.

    Raises:
        DataError: If the density is outside the reachable range.
    """
    floor = 1.0 / n_raters
    if not floor - 1e-12 <= observed_density <= 1.0 + 1e-12:
        raise DataError(
            f"an observed density of {observed_density:.4f} is unreachable with {n_raters} "
            f"raters: every unit present carries at least one rating, so the density cannot "
            f"fall below {floor:.4f}"
        )
    if observed_density >= 1.0:
        return 1.0
    low, high = 0.0, 1.0
    for _ in range(200):
        mid = 0.5 * (low + high)
        density = mid / (1.0 - (1.0 - mid) ** n_raters) if mid > 0.0 else floor
        if density < observed_density:
            low = mid
        else:
            high = mid
    return 0.5 * (low + high)


def observed_design_sensitivity(
    ratings: Ratings,
    *,
    latent_alpha: float,
    n_simulations: int = DEFAULT_SIMULATIONS,
    confidence: float = 0.95,
    seed: int = DEFAULT_SEED,
) -> PrecisionEstimate:
    """Report what an *observed* dataset's shape could have resolved.

    Builds a model matching the dataset's rater count, scale and missingness -- the last of
    these through :func:`inclusion_probability`, because the observed density overstates it --
    then simulates at the dataset's own unit count. The result is the sentence a null finding
    needs: not "the judge agrees with the humans", but "at this many items, this design's alpha
    lands within this band, so a difference smaller than that was never going to show".

    The ``latent_alpha`` argument is deliberately not inferred from the data. Plugging the
    observed alpha back in as the truth and then reporting the spread around it is circular,
    and it understates the spread whenever the observed value is on the high side of its own
    sampling distribution. Supply the value you want the claim to hold at -- usually the
    threshold being argued about.

    Args:
        ratings: The observed dataset, used for its shape only; its values are not read.
        latent_alpha: The alpha to assume, in the continuous latent sense.
        n_simulations: Datasets to draw.
        confidence: Coverage of the reported band.
        seed: Seed for the draw stream.

    Returns:
        The simulated precision at the observed design size.

    Raises:
        DataError: If the dataset's level is not one this model can imitate.
    """
    if ratings.categories is None:
        raise DataError(
            "observed_design_sensitivity imitates a rubric scale and needs declared categories; "
            "build a LatentScaleModel directly for continuous ratings"
        )
    if ratings.level is Level.NOMINAL:
        raise DataError(
            "the latent-scale model imitates a graded scale, so it cannot stand in for nominal "
            "categories: adding noise to a latent quality produces near misses, and a nominal "
            "judge's errors are not near misses. Simulate nominal data with a confusion model."
        )
    n_categories = len(ratings.categories)
    density = ratings.n_observations / (ratings.n_units * ratings.n_raters)
    model = LatentScaleModel(
        latent_alpha=latent_alpha,
        n_raters=ratings.n_raters,
        truth_sd=max((n_categories - 1) / 4.0, 0.25),
        truth_mean=(1 + n_categories) / 2.0,
        scale=(1, n_categories),
        rating_probability=inclusion_probability(min(density, 1.0), ratings.n_raters),
    )
    return alpha_precision(
        model,
        ratings.n_units,
        n_simulations=n_simulations,
        confidence=confidence,
        seed=seed,
        level=ratings.level,
    )
