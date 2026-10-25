"""A generative rating model, so that a precision claim is computed against a stated assumption.

Every sample-size question has the same shape: *how many items do I need before this number
means anything?* There is no closed form for the answer -- Krippendorff's alpha is a ratio of
two dependent sums over an arbitrary missingness pattern -- so ``judgecheck`` simulates it
(``DESIGN.md`` section 5). Simulation needs a data-generating process, and the process is an
assumption. This module makes that assumption explicit, small enough to read, and calibrated so
that its one free parameter is the quantity being planned for.

**The model.** Each unit has a latent true quality ``theta_i ~ Normal(mu, tau)``. Each rater
adds a systematic offset ``c_j`` (a rater who scores half a point high on everything) and
independent noise ``eps_ij ~ Normal(0, sigma)``:

    x_ij = theta_i + c_j + eps_ij

**Why sigma is derived rather than supplied.** At interval level, alpha converges to a function
of the variance components, which is what lets the caller specify an alpha instead of guessing
at a noise scale. Working the limits out (both derived here, not taken on faith):

* ``D_o`` averages squared differences between pairs of ratings *of the same unit*, so
  ``theta_i`` cancels and ``E[D_o] = 2 sigma^2 + mean over ordered rater pairs of (c_j - c_k)^2``.
  For ``m`` raters that second term is ``2 m V_c / (m - 1)`` where ``V_c`` is the population
  variance of the offsets.
* ``D_e`` averages squared differences over *all* pairs of ratings, and the sum of squared
  differences over all ordered pairs of ``N`` values is exactly ``2 N^2 Var_pop``, so
  ``D_e -> 2 Var(x) = 2 (tau^2 + sigma^2 + V_c)``.

Hence :attr:`LatentScaleModel.latent_population_alpha`. With no rater offsets it collapses to
``tau^2 / (tau^2 + sigma^2)`` -- the intraclass correlation -- and inverting it gives
``sigma = tau sqrt((1 - alpha) / alpha)``, which is what :attr:`rater_noise_sd` returns. Both
limits survive missingness that is completely at random: dropping observations changes which
pairs are averaged, not the distribution of a pair.

**What rounding does.** A rubric emits integers, so :meth:`LatentScaleModel.sample` rounds and
clips to a declared scale by default, and the result is ordinal rather than interval data.
Rounding adds within-rater variance and clipping compresses the tails, so the realized alpha is
*not* the requested one. It is not approximated here either: it is measured, by
:func:`judgecheck.precision.estimate_population_alpha`. The requested value is named
``latent_alpha`` throughout for that reason -- it describes the continuous ratings underneath,
and the tool reports what actually came out.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from judgecheck.data import DataError, FloatArray, Level, Ratings


@dataclass(frozen=True, slots=True)
class LatentScaleModel:
    """A latent-truth rating model with a calibrated noise level.

    Attributes:
        latent_alpha: Interval-level alpha of the **continuous** ratings, before any rounding.
            Must lie in ``(0, 1]``. This is the planning knob: state the reliability you are
            designing for and the noise scale follows.
        n_raters: Number of raters. At least two, or no pair of ratings of the same unit exists.
        truth_sd: ``tau``, the between-unit spread of true quality. Only its ratio to the noise
            matters for alpha; it is exposed because it sets the scale the rounding grid is
            applied to.
        truth_mean: Centre of the latent quality distribution, on the rating scale.
        scale: ``(low, high)`` integer bounds to round and clip to, producing **ordinal** data;
            ``None`` leaves the ratings continuous and declares them **interval**.
        rating_probability: Probability that any given (unit, rater) rating exists. Below 1 the
            design is unbalanced, which is the normal case for a judge that rates everything and
            humans who rate a subset.
        rater_offsets: Per-rater systematic offsets ``c_j``, in scale units. Empty means all
            zero. A non-zero spread lowers alpha, and the amount is in
            :attr:`latent_population_alpha`.
    """

    latent_alpha: float
    n_raters: int = 3
    truth_sd: float = 1.0
    truth_mean: float = 3.0
    scale: tuple[int, int] | None = (1, 5)
    rating_probability: float = 1.0
    rater_offsets: tuple[float, ...] = ()

    def __post_init__(self) -> None:
        """Validate the configuration.

        Raises:
            DataError: If any parameter is outside its admissible range.
        """
        if not 0.0 < self.latent_alpha <= 1.0:
            raise DataError(
                f"latent_alpha must lie in (0, 1]; got {self.latent_alpha}. Alpha of zero would "
                "require infinite rater noise, and a negative alpha is not reachable by adding "
                "independent noise to a shared truth."
            )
        if self.n_raters < 2:
            raise DataError("a rating model needs at least two raters to produce any pair")
        if self.truth_sd <= 0.0:
            raise DataError(
                "truth_sd must be positive; with no between-unit variance in true "
                "quality there is nothing for raters to agree about"
            )
        if not 0.0 < self.rating_probability <= 1.0:
            raise DataError(f"rating_probability must lie in (0, 1]; got {self.rating_probability}")
        if self.rater_offsets and len(self.rater_offsets) != self.n_raters:
            raise DataError(
                f"rater_offsets has {len(self.rater_offsets)} entries for {self.n_raters} raters"
            )
        if self.scale is not None and self.scale[0] >= self.scale[1]:
            raise DataError(f"scale must be an increasing (low, high) pair; got {self.scale}")

    # ---------------------------------------------------------------- derived quantities

    @property
    def rater_noise_sd(self) -> float:
        """``sigma``, the within-rater noise implied by :attr:`latent_alpha`.

        Inverting ``alpha = tau^2 / (tau^2 + sigma^2)``. At ``latent_alpha == 1`` this is zero
        and every rater returns the truth.
        """
        return self.truth_sd * math.sqrt((1.0 - self.latent_alpha) / self.latent_alpha)

    @property
    def offsets(self) -> FloatArray:
        """Per-rater offsets as an array of length :attr:`n_raters`, zeros when unset."""
        if not self.rater_offsets:
            return np.zeros(self.n_raters, dtype=np.float64)
        return np.asarray(self.rater_offsets, dtype=np.float64)

    @property
    def latent_population_alpha(self) -> float:
        """Interval-level alpha of the continuous ratings, in the large-sample limit.

        Equal to :attr:`latent_alpha` when the rater offsets are all equal, and strictly below
        it otherwise: a systematic offset is disagreement that averaging more items cannot
        remove. Derived in the module docstring. This describes the ratings **before** rounding;
        when :attr:`scale` is set, the realized alpha must be measured rather than read off.
        """
        offsets = self.offsets
        offset_variance = float(np.var(offsets))
        sigma2 = self.rater_noise_sd**2
        m = float(self.n_raters)
        observed = sigma2 + m * offset_variance / (m - 1.0)
        expected = self.truth_sd**2 + sigma2 + offset_variance
        return 1.0 - observed / expected

    # ---------------------------------------------------------------- sampling

    def sample(self, n_units: int, rng: np.random.Generator) -> Ratings:
        """Draw one dataset from the model.

        Args:
            n_units: Number of units to generate. Units that lose every rating to missingness
                are dropped, so the realized unit count can be lower when
                :attr:`rating_probability` is below 1.
            rng: The generator to draw from. Passed in rather than seeded here so that a
                simulation loop draws one continuous stream and its runs stay independent.

        Returns:
            A dataset at ordinal level with declared categories when :attr:`scale` is set, and
            at interval level otherwise.

        Raises:
            DataError: If ``n_units`` is not positive, or if missingness happened to remove
                every observation.
        """
        if n_units < 1:
            raise DataError("n_units must be at least 1")

        truth = rng.normal(self.truth_mean, self.truth_sd, size=n_units)
        noise = rng.normal(0.0, self.rater_noise_sd, size=(n_units, self.n_raters))
        values = truth[:, None] + self.offsets[None, :] + noise

        categories: tuple[str, ...] | None = None
        if self.scale is not None:
            low, high = self.scale
            values = np.clip(np.rint(values), low, high)
            categories = tuple(str(v) for v in range(low, high + 1))

        keep = (
            np.ones_like(values, dtype=bool)
            if self.rating_probability >= 1.0
            else rng.random(values.shape) < self.rating_probability
        )
        rows, cols = np.nonzero(keep)
        if rows.size == 0:
            raise DataError("missingness removed every observation; raise rating_probability")

        width = max(len(str(n_units - 1)), 1)
        records = [
            (
                f"u{u:0{width}d}",
                f"r{r}",
                str(int(values[u, r])) if categories else float(values[u, r]),
            )
            for u, r in zip(rows, cols, strict=True)
        ]
        return Ratings.from_records(
            records,
            level=Level.ORDINAL if categories else Level.INTERVAL,
            categories=categories,
        )

    def describe(self) -> str:
        """Return a one-line statement of the assumption a precision claim rests on."""
        shape = (
            f"an integer {self.scale[0]}-{self.scale[1]} scale (ordinal)"
            if self.scale is not None
            else "a continuous (interval) scale"
        )
        missing = (
            ""
            if self.rating_probability >= 1.0
            else f", {self.rating_probability:.0%} of ratings present"
        )
        offsets = "" if not self.rater_offsets else f", rater offsets {list(self.rater_offsets)}"
        return (
            f"{self.n_raters} raters on {shape}; latent alpha {self.latent_alpha:.3f} "
            f"(tau={self.truth_sd:g}, sigma={self.rater_noise_sd:.4g}){offsets}{missing}"
        )
