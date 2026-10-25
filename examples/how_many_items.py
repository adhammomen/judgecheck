"""How many items do you need before a judge-reliability number means anything?

Run with ``python examples/how_many_items.py``. No API key, no network, no arguments; every
number below is simulated here from fixed seeds, so the output reproduces exactly. It takes
about half a minute, most of it in the coverage study at the end.

The scenario. You are about to commission a human labelling round to check an LLM judge. Three
raters, a 1-5 rubric, and a budget that buys some number of items. Two questions have to be
answered before anyone starts labelling, and both of them get answered wrong by default:

1. **How many items?** Alpha has no closed-form standard error on an unbalanced design, so the
   honest answer comes from simulating the design you are about to run. The curve below is
   flatter than people expect: going from 100 items to 400 does not halve the uncertainty in
   the way the first jump from 25 to 100 does.
2. **How many pairs for a bias probe?** Paired probes are cheap per item and people run them
   at n = 20. At that size an exact two-sided test detects a position-bias rate of 0.79 and
   nothing smaller -- so "we checked for position bias and found none" is, at n = 20, a
   statement about the sample size.

The last section is the one this repository is most obliged to print: the coverage of
``judgecheck``'s own bootstrap interval, measured against a known truth. It is not 95%.
"""

from __future__ import annotations

import math

from judgecheck import (
    LatentScaleModel,
    bootstrap_coverage,
    estimate_population_alpha,
    mcnemar_minimum_detectable_rate,
    mcnemar_power,
    paired_mean_mde,
    pairs_required,
    plan_units,
    sign_test_design,
    sign_test_p_value,
    sign_test_power,
    smallest_testable_n,
)

#: Three raters on a 1-5 rubric, all rating every item, with a latent reliability of 0.75.
DESIGN = LatentScaleModel(latent_alpha=0.75, n_raters=3, scale=(1, 5))

SEED = 20260811
COVERAGE_SIMULATIONS = 150
COVERAGE_RESAMPLES = 250


def rule(title: str) -> None:
    """Print a section heading."""
    print(f"\n{'=' * 78}\n{title}\n{'=' * 78}")


def main() -> None:
    """Print the planning report."""
    rule("1. The assumption every number below rests on")
    print(DESIGN.describe())
    print(
        "\nThe latent alpha is a property of the continuous quality underneath the rubric. What\n"
        "a 1-5 scale actually emits is rounded and clipped, and both of those cost agreement,\n"
        "so the alpha this design converges to is not the one requested. Measured on two large\n"
        "independent draws rather than assumed:"
    )
    realized = [estimate_population_alpha(DESIGN, n_units=30_000, seed=SEED + i) for i in range(2)]
    population_alpha = sum(realized) / len(realized)
    print(
        f"  requested latent alpha : {DESIGN.latent_alpha:.4f}\n"
        f"  realized on the rubric : {realized[0]:.4f} and {realized[1]:.4f} "
        f"(mean {population_alpha:.4f}, so this estimate is itself good to about "
        f"{abs(realized[0] - realized[1]) / 2:.4f})\n"
        f"  cost of the rubric     : {DESIGN.latent_alpha - population_alpha:+.4f}"
    )
    print(
        "\nThat gap is larger than most of the differences these coefficients get used to argue\n"
        "about. It is also a fact about the scale, not the judge: nothing the raters could do\n"
        "would recover it."
    )

    rule("2. How many items? Simulated precision, and the answer to a stated target")
    plan = plan_units(
        DESIGN,
        max_half_width=0.10,
        unit_counts=(25, 50, 100, 200, 400, 800),
        n_simulations=400,
        seed=SEED,
    )
    print(plan.summary())
    curve = {estimate.n_units: estimate for estimate in plan.curve}
    print(
        f"\nThe returns flatten fast. Going from 25 items to 100 buys "
        f"{curve[25].half_width - curve[100].half_width:.3f} of half-width; going from 100 to\n"
        f"400 buys only {curve[100].half_width - curve[400].half_width:.3f} more, for four times "
        "the labelling. If the decision is whether alpha clears\n0.667, the useful question is "
        "not the width of the interval but which side of the threshold\nit sits on -- at 25 items "
        f"the band runs [{curve[25].low:.3f}, {curve[25].high:.3f}] and answers nothing."
    )

    rule("3. Does judgecheck's own 95% interval contain the truth 95% of the time?")
    print(
        f"Simulating {COVERAGE_SIMULATIONS} datasets at each size, running the cluster bootstrap\n"
        f"from resample.py inside each (B={COVERAGE_RESAMPLES}), and scoring the intervals "
        f"against the\nrealized population alpha of {population_alpha:.4f} measured in section 1."
    )
    for n_units in (30, 120):
        coverage = bootstrap_coverage(
            DESIGN,
            n_units,
            true_alpha=population_alpha,
            n_simulations=COVERAGE_SIMULATIONS,
            n_resamples=COVERAGE_RESAMPLES,
            seed=SEED,
        )
        misses = coverage.missed_low + coverage.missed_high
        print(
            f"  {coverage.summary()}\n"
            f"      sign test on the {misses} misses: p = "
            f"{sign_test_p_value(coverage.missed_low, misses):.3f}"
        )
    print(
        "\nA 95% interval that delivers 93% is not a scandal, but it is not 95% either, and a\n"
        "reader is entitled to the measured number rather than the nominal one. The percentile\n"
        "bootstrap has no bias correction, and alpha is biased low in small samples -- D_o is\n"
        "unbiased for within-unit disagreement, but D_e is built from the observed spread of\n"
        "ratings, which is itself shrunk at small n -- so the shortfall is expected to fall on\n"
        "the low side. Whether these runs *show* that is a separate question, and the sign test\n"
        "printed above is this module applied to its own output: with around ten misses to work\n"
        "with, the split between the two directions is at the edge of what 150 simulations can\n"
        "resolve, and the one p-value that clears 0.05 does so across two uncorrected tests at\n"
        "the *larger* sample size, which is the opposite of what the bias story predicts. The\n"
        "coverage sits within Monte Carlo error of nominal at both sizes: a small shortfall is\n"
        "expected for this estimator, and 150 simulations can neither establish one nor a\n"
        "direction for it."
    )

    rule("4. What a bias probe of each size could have detected")
    print(
        f"Exact two-sided sign test at the 0.05 level. Below {smallest_testable_n()} pairs there "
        "is no outcome that\nrejects at all, so a probe that size cannot return a negative result:"
    )
    for n_pairs in (5, 20, 40, 100, 400):
        print(f"  {sign_test_design(n_pairs).summary()}")
    print(
        "\nSo a 20-pair position-bias probe that comes back quiet has ruled out a judge that\n"
        "prefers the first answer 80% of the time, and ruled out nothing else. Position bias in\n"
        "strong judges is a documented effect (DESIGN.md section 6.1); no size for it is quoted\n"
        "here, because none has been verified from this repository.\n"
        "\nRead the other way round -- pick the effect you would care about, and buy the pairs:"
    )
    for rate in (0.60, 0.65, 0.75):
        print(f"  {pairs_required(rate).summary()}")

    rule("5. The same question for a flip-rate probe, where conditioning bites")
    print(
        "McNemar's exact test only sees the discordant pairs, and how many of those you get is\n"
        "itself random. Both common shortcuts are wrong, in opposite directions:"
    )
    print(
        f"  40 pairs, 20% discordant, true split 0.85 -> exact power "
        f"{mcnemar_power(40, 0.2, 0.85):.4f}\n"
        f"    treating all 40 pairs as the sample size would claim "
        f"{sign_test_power(40, 0.85):.4f}\n"
        f"    plugging in the expected 8 discordant pairs would claim "
        f"{sign_test_power(8, 0.85):.4f}"
    )
    print("\nWhat each design can detect at 80% power:")
    for n_pairs, discordance in ((40, 0.2), (100, 0.2), (400, 0.2), (400, 0.05)):
        detectable = mcnemar_minimum_detectable_rate(n_pairs, discordance)
        rendered = "nothing at all" if math.isnan(detectable) else f"{detectable:.4f}"
        print(
            f"  {n_pairs:>4} pairs at {discordance:>3.0%} discordant: detects a split of {rendered}"
        )

    rule("6. And for a probe reporting a mean score difference")
    print(
        "A normal-approximation planning figure, not an exact test -- score differences on a\n"
        "five-point rubric are lumpy integers with a spike at zero, so read the paired bootstrap\n"
        "interval as the result and use this only to size the run:"
    )
    for n_pairs in (30, 100, 300):
        print(
            f"  {n_pairs:>4} pairs, per-pair sd 1.0 -> detects a mean shift of "
            f"{paired_mean_mde(1.0, n_pairs):.4f} rubric points"
        )

    rule("What this cannot tell you")
    print(
        "Every number above is conditional on the model in section 1 being the right shape. A\n"
        "real rating process with a bimodal quality distribution, or raters who disagree only on\n"
        "hard items, will not produce these curves. The sample-size answer is a planning figure\n"
        "from a stated assumption, not a guarantee -- and the coverage study in section 3 is the\n"
        "honest measure of how much to trust the interval you get back."
    )


if __name__ == "__main__":
    main()
