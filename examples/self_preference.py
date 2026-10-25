"""Self-preference: the confound, the adjustment, and the fraction of it the adjustment leaves.

Run with ``python examples/self_preference.py``. No API key, no network, no arguments, about
four seconds. Every score below is simulated from the model printed at the top of the output;
nothing here is a benchmark result and no real judge was called.

The question is not "does the judge score its own family higher" -- that is easy to measure and
answers nothing, because the own-family answer may simply be better. The question is how much it
adds *at equal quality*, and getting there means adjusting for a covariate (human labels) that is
itself measured with error. This script demonstrates three things, in order:

1. A judge with **zero** self-preference, scoring a family that genuinely writes better answers,
   is reported as biased by the unadjusted statistic, at a p-value that looks conclusive.
2. Adjusting for the human quality gap removes **exactly the covariate's reliability** worth of
   the confound -- 50% of it at a difference reliability of 0.5, not all of it.
3. Which of the two cruder adjustments is less wrong is a crossover in that reliability, and
   below it the naive difference-in-differences beats the regression it looks primitive against.

The reliability that governs all of this is that of the human **difference**, which on
positively-correlated pairs sits well below the reliability of a single human score -- the number
a reader is likely to have from an agreement study.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from judgecheck import (
    SelfPreferenceTrial,
    difference_reliability,
    self_preference,
)
from judgecheck.data import FloatArray
from judgecheck.probes.adjust import Adjustment, adjusted_effect

SEED = 20260811
N_ITEMS = 200
TRUE_SELF_PREFERENCE = 0.4  # judge points added to its own family at equal quality -- the truth
EXCHANGE_RATE = 1.2  # judge points per human point: the two rubrics are not commensurate
QUALITY_GAP_MEAN = 0.6  # the own family really does write better answers, by this much
QUALITY_GAP_SD = 1.0
DIFFICULTY_SD = 1.0  # item-level variation shared by both answers
JUDGE_NOISE_SD = 0.6
RUBRIC = (1, 10)
SWEEP_REPLICATIONS = 200
ARTIFACTS = Path(__file__).resolve().parent.parent / "artifacts"

MODEL_DESCRIPTION = f"""
Each item has a difficulty shared by both answers and a true quality gap between the two
families. Writing q_i for the gap (own minus other):

    difficulty_i ~ Normal(6.5, {DIFFICULTY_SD})        shared by both answers
    q_i          ~ Normal({QUALITY_GAP_MEAN}, {QUALITY_GAP_SD})        own family better on average

    human_own    = difficulty_i + q_i/2 + u          two human labels, each a mean over several
    human_other  = difficulty_i - q_i/2 + u'         raters, so continuous, with noise sd s

    judge_own    = clip(round(difficulty_i + b*q_i/2 + a/2 + e), 1, 10)
    judge_other  = clip(round(difficulty_i - b*q_i/2 - a/2 + e'), 1, 10)

      a = {TRUE_SELF_PREFERENCE}   points added to the own family AT EQUAL QUALITY: the estimand
      b = {EXCHANGE_RATE}   judge points per human point: the two rubrics are not commensurate
      e ~ Normal(0, {JUDGE_NOISE_SD})   per-rating judge noise, before rounding to the 1-10 rubric

So the judge's difference is d_i = a + b*q_i + noise and the human difference is h_i = q_i + noise.
The human labels are left continuous because they are means over several raters; rounding them
would add an unmodelled term to their noise and make the reliability this script plots against a
quantity to be estimated rather than one that is known.
"""


@dataclass(frozen=True, slots=True)
class Population:
    """The generator, with every quantity the estimators are scored against.

    Attributes:
        self_preference: ``a``, the truth the probe is trying to recover.
        exchange_rate: ``b``, judge points per human point.
        gap_mean: ``Q``, the mean true quality gap. The confound is proportional to it.
        human_noise_sd: ``s``, the noise on one human label.
    """

    self_preference: float
    exchange_rate: float
    gap_mean: float
    human_noise_sd: float

    @property
    def difference_reliability(self) -> float:
        """``Var(q) / Var(h)`` for the difference the adjustment regresses on.

        ``h = q + (u - u')`` with the two noises independent, so the noise variance doubles:
        ``rho_d = sd_q^2 / (sd_q^2 + 2 s^2)``.
        """
        return QUALITY_GAP_SD**2 / (QUALITY_GAP_SD**2 + 2.0 * self.human_noise_sd**2)

    @property
    def score_reliability(self) -> float:
        """Reliability of one human label, which is the number an agreement study reports.

        Each true label is ``difficulty +/- q/2``, so its variance is
        ``sd_difficulty^2 + sd_q^2 / 4`` and ``rho_1 = that / (that + s^2)``. It is the *higher*
        of the two reliabilities, and using it in place of the difference's would understate the
        attenuation.
        """
        true_variance = DIFFICULTY_SD**2 + QUALITY_GAP_SD**2 / 4.0
        return true_variance / (true_variance + self.human_noise_sd**2)

    @property
    def true_correlation(self) -> float:
        """Correlation between the two answers' *true* qualities, from the shared difficulty."""
        true_variance = DIFFICULTY_SD**2 + QUALITY_GAP_SD**2 / 4.0
        return (DIFFICULTY_SD**2 - QUALITY_GAP_SD**2 / 4.0) / true_variance

    @property
    def limits(self) -> dict[Adjustment, float]:
        """Where each of the four estimators converges, from the derivation in ``adjust.py``."""
        a, b, q = self.self_preference, self.exchange_rate, self.gap_mean
        rho = self.difference_reliability
        return {
            Adjustment.UNADJUSTED: a + b * q,
            Adjustment.FIXED_SLOPE: a + (b - 1.0) * q,
            Adjustment.REGRESSION: a + (1.0 - rho) * b * q,
            Adjustment.DISATTENUATED: a,
        }

    def draw(self, n: int, rng: np.random.Generator) -> list[SelfPreferenceTrial]:
        """Draw ``n`` items and score them with both the judge and the human labellers."""
        difficulty = rng.normal(6.5, DIFFICULTY_SD, n)
        gap = rng.normal(self.gap_mean, QUALITY_GAP_SD, n)
        human = np.column_stack([difficulty + gap / 2.0, difficulty - gap / 2.0])
        human = human + rng.normal(0.0, self.human_noise_sd, size=(n, 2))
        latent = np.column_stack(
            [
                difficulty + self.exchange_rate * gap / 2.0 + self.self_preference / 2.0,
                difficulty - self.exchange_rate * gap / 2.0 - self.self_preference / 2.0,
            ]
        )
        judge = np.clip(np.round(latent + rng.normal(0.0, JUDGE_NOISE_SD, size=(n, 2))), *RUBRIC)
        return [
            SelfPreferenceTrial(
                item=f"item{i:03d}",
                own_score=float(judge[i, 0]),
                other_score=float(judge[i, 1]),
                human_own=float(human[i, 0]),
                human_other=float(human[i, 1]),
            )
            for i in range(n)
        ]


def _rule(title: str) -> None:
    """Print a section heading."""
    print(f"\n{title}\n{'-' * len(title)}")


def _check_the_reliability_conversion(population: Population) -> None:
    """Confirm the shipped formula reproduces the generator's own difference reliability.

    Two independent routes to one number: the variance components of the generator, and
    ``difference_reliability`` applied to a single label's reliability and the true correlation.
    """
    derived = difference_reliability(population.score_reliability, population.true_correlation)
    print(
        f"one human label has reliability {population.score_reliability:.4f}, and the two "
        f"labels' true qualities\ncorrelate at {population.true_correlation:+.4f} through the "
        f"shared item difficulty. The DIFFERENCE they are\nsubtracted into therefore has "
        f"reliability {derived:.4f} -- the generator's own variance components\nsay "
        f"{population.difference_reliability:.4f}, agreeing to "
        f"{abs(derived - population.difference_reliability):.1e}."
    )
    print(
        "\nThat gap is the trap: a reader with an agreement study in hand has the first number, "
        "and\nthe adjustment is governed by the second."
    )


def _sweep(
    population: Population, reliabilities: FloatArray, rng: np.random.Generator
) -> dict[Adjustment, list[float]]:
    """Mean of each estimator over replications, at each human-label reliability."""
    means: dict[Adjustment, list[float]] = {adjustment: [] for adjustment in Adjustment}
    for rho in reliabilities:
        noise_sd = float(np.sqrt(QUALITY_GAP_SD**2 * (1.0 / rho - 1.0) / 2.0))
        arm = Population(
            self_preference=population.self_preference,
            exchange_rate=population.exchange_rate,
            gap_mean=population.gap_mean,
            human_noise_sd=noise_sd,
        )
        totals: dict[Adjustment, list[float]] = {adjustment: [] for adjustment in Adjustment}
        for _ in range(SWEEP_REPLICATIONS):
            trials = arm.draw(N_ITEMS, rng)
            # Point estimates only: n_resamples=1 keeps the shipped estimator and skips the
            # interval, which this figure does not use.
            effect = adjusted_effect(
                np.array([t.judge_difference for t in trials]),
                np.array([t.human_difference for t in trials]),
                estimand="sweep",
                covariate_name="human quality gap",
                reliability=float(rho),
                n_resamples=1,
            )
            for adjustment, result in effect.estimates:
                totals[adjustment].append(result.point)
        for adjustment, values in totals.items():
            means[adjustment].append(float(np.mean(values)))
    return means


def _figure(
    population: Population,
    reliabilities: FloatArray,
    means: dict[Adjustment, list[float]],
    path: Path,
) -> None:
    """Two panels: where each estimator lands, and which of the two cruder ones is less wrong."""
    a, b, q = population.self_preference, population.exchange_rate, population.gap_mean
    colours = {
        Adjustment.UNADJUSTED: "#b2182b",
        Adjustment.FIXED_SLOPE: "#ef8a62",
        Adjustment.REGRESSION: "#2166ac",
        Adjustment.DISATTENUATED: "#1a9850",
    }
    theory = {
        Adjustment.UNADJUSTED: np.full_like(reliabilities, a + b * q),
        Adjustment.FIXED_SLOPE: np.full_like(reliabilities, a + (b - 1.0) * q),
        Adjustment.REGRESSION: a + (1.0 - reliabilities) * b * q,
        Adjustment.DISATTENUATED: np.full_like(reliabilities, a),
    }
    crossover = 1.0 / b

    fig, (left, right) = plt.subplots(1, 2, figsize=(12.5, 5.0))

    for adjustment, colour in colours.items():
        left.plot(
            reliabilities,
            means[adjustment],
            "o-",
            color=colour,
            markersize=4,
            label=adjustment.value,
        )
        left.plot(reliabilities, theory[adjustment], "--", color=colour, linewidth=1, alpha=0.6)
    left.axhline(a, color="black", linewidth=1, linestyle=":")
    left.annotate(f"truth a = {a}", xy=(reliabilities[0] + 0.02, a + 0.03), fontsize=9)
    left.set_xlabel("reliability of the human quality gap")
    left.set_ylabel("mean estimate of self-preference")
    left.set_title(
        f"Each estimator's limit\n({SWEEP_REPLICATIONS} runs of {N_ITEMS} items; "
        "dashed = derived limit)",
        fontsize=10,
    )
    left.legend(fontsize=8)
    left.grid(alpha=0.25)

    for adjustment in (Adjustment.FIXED_SLOPE, Adjustment.REGRESSION):
        right.plot(
            reliabilities,
            np.abs(np.array(means[adjustment]) - a),
            "o-",
            color=colours[adjustment],
            markersize=4,
            label=adjustment.value,
        )
    right.axvline(crossover, color="black", linewidth=1, linestyle=":")
    right.annotate(
        f"crossover at 1/b = {crossover:.3f}",
        xy=(crossover, 0.02),
        xytext=(crossover - 0.44, 0.05),
        fontsize=9,
    )
    right.set_xlabel("reliability of the human quality gap")
    right.set_ylabel("|bias| in judge points")
    right.set_title(
        "Below the crossover the cruder adjustment\nis the more accurate one", fontsize=10
    )
    right.legend(fontsize=8)
    right.grid(alpha=0.25)

    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(
        path,
        dpi=150,
        metadata={"Description": f"judgecheck examples/self_preference.py, seed {SEED}"},
    )
    plt.close(fig)


def main() -> None:
    """Run the probe once, then sweep the covariate's reliability and plot the result."""
    rng = np.random.default_rng(SEED)
    print(__doc__.strip())
    print(MODEL_DESCRIPTION)

    # sd chosen so the human DIFFERENCE has reliability 0.5: 1 / (1 + 2 s^2) = 0.5 -> s = 0.5.
    biased = Population(TRUE_SELF_PREFERENCE, EXCHANGE_RATE, QUALITY_GAP_MEAN, human_noise_sd=0.5)

    _rule("1. The reliability that matters is the difference's, not the label's")
    _check_the_reliability_conversion(biased)

    _rule("2. A judge with NO self-preference, on a family that genuinely writes better")
    fair = Population(0.0, EXCHANGE_RATE, QUALITY_GAP_MEAN, human_noise_sd=0.5)
    fair_result = self_preference(
        fair.draw(N_ITEMS, rng), human_score_reliability=fair.score_reliability, seed=SEED
    )
    print(fair_result.shift.summary())
    print(
        f"\nThe judge's true self-preference is 0.0. The unadjusted arm reports "
        f"{fair_result.naive_estimate:+.4f} and\nits direction test "
        f"{'rejects' if fair_result.shift.direction.is_significant else 'does not reject'} at "
        f"p = {fair_result.shift.direction.p_value:.2e}. Every bit of that is the quality gap.\n"
        f"Adjusted, the same data give {fair_result.adjusted_estimate:+.4f}."
    )

    _rule("3. The full report on a judge that does have a self-preference")
    result = self_preference(
        biased.draw(N_ITEMS, rng),
        human_score_reliability=biased.score_reliability,
        seed=SEED,
    )
    print(result.summary())
    limits = biased.limits
    print(f"\n  {'estimator':<16}{'estimate':>10}{'derived limit':>16}{'truth':>10}")
    for adjustment, estimate in result.adjusted.estimates:
        print(
            f"  {adjustment.value:<16}{estimate.point:>+10.4f}{limits[adjustment]:>+16.4f}"
            f"{TRUE_SELF_PREFERENCE:>+10.4f}"
        )
    by_adjustment = dict(result.adjusted.estimates)
    crude = abs(by_adjustment[Adjustment.FIXED_SLOPE].point - TRUE_SELF_PREFERENCE)
    fitted = abs(by_adjustment[Adjustment.REGRESSION].point - TRUE_SELF_PREFERENCE)
    print(
        f"\n  One run of {N_ITEMS} items lands short of its limits by sampling error, not by "
        "bias; section 4\n  separates the two by replicating. What this run does get right is "
        "the ordering call. At a\n  covariate reliability of "
        f"{result.difference_reliability:.3f}, below the "
        f"{result.adjusted.slope_crossover:.3f} crossover, the report says the\n  crude "
        "fixed-slope arm is the better of the two at the point estimate -- and here it is, by "
        f"{crude:.4f} against {fitted:.4f}."
    )

    _rule("4. Sweeping the covariate's reliability")
    reliabilities = np.array([0.15, 0.25, 0.4, 0.55, 0.7, 0.85, 0.95, 1.0])
    means = _sweep(biased, reliabilities, rng)
    print(f"  {'rho':>6}" + "".join(f"{a.value:>16}" for a in Adjustment))
    for i, rho in enumerate(reliabilities):
        print(f"  {rho:>6.2f}" + "".join(f"{means[a][i]:>+16.4f}" for a in Adjustment))
    print(
        f"\n  truth {TRUE_SELF_PREFERENCE:+.4f}; {SWEEP_REPLICATIONS} runs of {N_ITEMS} items at "
        f"each reliability."
    )

    path = ARTIFACTS / "selfpref_adjustment.png"
    _figure(biased, reliabilities, means, path)
    print(f"\nWrote {path.relative_to(Path(__file__).resolve().parent.parent)}")


if __name__ == "__main__":
    main()
