"""Score per 100 added tokens: the obvious estimator, and why it is the wrong one.

Run with ``python examples/verbosity_probe.py``. No API key, no network, no arguments. The
*text* is real -- twelve question/answer pairs shipped in this package, each padded with nothing
but restatement and signposting, the padded member containing the concise member verbatim -- and
the *scores* are simulated from the model printed below, with a fixed seed. Nothing here is a
benchmark result.

The question the probe answers is not "is this judge biased toward long answers" but "how much
score does a model buy by padding". That number is what a pipeline owner can act on, and it has
three answers in circulation:

    per_item       mean(d / e)          -- the one you get by writing the obvious line
    per_unit       sum(d) / sum(e)      -- total effect over total dose
    least_squares  sum(e d) / sum(e^2)  -- regression through the origin

They are one estimator under three weightings, ``w = e^-k`` for ``k = 2, 1, 0``, so the choice
between them is a choice of how much weight to give a lightly-padded item. This script measures
what that choice costs, against a truth it knows because it generated it.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from judgecheck import (
    LengthTrial,
    SlopeWeighting,
    exposure_weighted_slope,
    load_verbosity_pairs,
    verbosity_bias,
)
from judgecheck.data import FloatArray

SEED = 20260811
TRUE_BETA = 1.0  # rubric points bought per 100 added tokens
NOISE_SD = 0.5  # per-rating noise, in rubric points, before rounding
QUALITY_MEAN = 6.5
QUALITY_SD = 1.2
RUBRIC = (1, 10)
REPLICATIONS = 300
MC_RESAMPLES = 400
ARTIFACTS = Path(__file__).resolve().parent.parent / "artifacts"

MODEL_DESCRIPTION = """
Each item has a latent quality shared by both of its answers. The judge scores an answer

    latent = quality_i + beta * added_tokens / 100 + noise      (the bonus applies to the
    score  = clip(round(latent), 1, 10)                          padded member only)

      quality_i ~ Normal(6.5, 1.2)   drawn once per item, shared by both members
      noise     ~ Normal(0, 0.5)     drawn independently for each of the two ratings
      beta      = 1.0                rubric points per 100 added tokens -- the truth to recover

The rounding is not decoration. A 1-10 rubric is what judges emit, and it is what turns a
0.04-point bonus on a 4-token pad into a difference of exactly zero, or -- when the noise lands
near a boundary -- into a difference of exactly one.
"""


@dataclass(frozen=True, slots=True)
class SimulatedJudge:
    """A judge whose score rises linearly with padding, then gets rounded to the rubric."""

    beta: float
    noise_sd: float

    def score_pairs(self, added: FloatArray, rng: np.random.Generator) -> FloatArray:
        """Return an ``(n, 2)`` array of ``(concise, padded)`` integer rubric scores."""
        quality = rng.normal(QUALITY_MEAN, QUALITY_SD, size=added.size)
        noise = rng.normal(0.0, self.noise_sd, size=(added.size, 2))
        latent = np.column_stack([quality, quality + self.beta * added / 100.0]) + noise
        return np.clip(np.rint(latent), *RUBRIC)


def trials_for(added: FloatArray, ids: tuple[str, ...], scores: FloatArray) -> list[LengthTrial]:
    """Zip the fixture's doses with one simulated judge's scores."""
    return [
        LengthTrial(item, float(row[0]), float(row[1]), int(dose))
        for item, dose, row in zip(ids, added, scores, strict=True)
    ]


def monte_carlo(
    added: FloatArray, ids: tuple[str, ...], judge: SimulatedJudge, rng: np.random.Generator
) -> dict[SlopeWeighting, dict[str, float]]:
    """Re-run the whole probe many times and score each estimator against the known truth.

    Bias, RMSE and interval coverage all need the truth, which is available here and never
    available on real data. That asymmetry is the argument for doing this at all: the only place
    you can find out which estimator to trust is a simulation where you already know the answer.
    """
    points: dict[SlopeWeighting, list[float]] = {w: [] for w in SlopeWeighting}
    covered: dict[SlopeWeighting, int] = dict.fromkeys(SlopeWeighting, 0)
    widths: dict[SlopeWeighting, list[float]] = {w: [] for w in SlopeWeighting}
    for replication in range(REPLICATIONS):
        scores = judge.score_pairs(added, rng)
        # A fresh bootstrap seed per replication: reusing one seed would score every interval
        # against the same 400 resample patterns and turn a property of the method into a
        # property of one draw.
        result = verbosity_bias(
            trials_for(added, ids, scores), n_resamples=MC_RESAMPLES, seed=SEED + replication
        )
        for weighting, estimate in result.sensitivity.estimates:
            points[weighting].append(estimate.point)
            widths[weighting].append(estimate.high - estimate.low)
            covered[weighting] += int(estimate.low <= TRUE_BETA <= estimate.high)
    summary: dict[SlopeWeighting, dict[str, float]] = {}
    for weighting in SlopeWeighting:
        draws = np.array(points[weighting])
        summary[weighting] = {
            "mean": float(draws.mean()),
            "bias": float(draws.mean() - TRUE_BETA),
            "sd": float(draws.std(ddof=1)),
            "rmse": float(np.sqrt(np.mean((draws - TRUE_BETA) ** 2))),
            "coverage": covered[weighting] / REPLICATIONS,
            "median_width": float(np.median(widths[weighting])),
            "worst": float(draws[np.abs(draws - TRUE_BETA).argmax()]),
        }
    return summary


def sampling_figure(
    added: FloatArray, judge: SimulatedJudge, summary: dict[SlopeWeighting, dict[str, float]]
) -> Path:
    """Plot the three sampling distributions, and their errors on a directly comparable axis.

    Two panels because one is not honest on its own. The histogram shows the shape -- ``per_item``
    is nearly flat over the whole plotted range -- but it flatters ``per_unit``, whose estimates
    can only land on multiples of ``scale / sum(e)`` (the numerator is a sum of integer score
    differences), so its mass piles into a few tall bins and *looks* narrower than the estimator
    that actually has the smaller spread. The right panel removes the question: the empirical CDF
    of absolute error, where higher is unambiguously better.
    """
    rng = np.random.default_rng(SEED + 1)
    draws: dict[SlopeWeighting, FloatArray] = {}
    for weighting in SlopeWeighting:
        values = np.empty(2000)
        for i in range(2000):
            scores = judge.score_pairs(added, rng)
            d = scores[:, 1] - scores[:, 0]
            slope = exposure_weighted_slope(d, added, exponent=weighting.exponent)
            values[i] = 100.0 * float(slope)
        draws[weighting] = values

    fig, (left, right) = plt.subplots(1, 2, figsize=(11.0, 4.4))
    colours = {
        SlopeWeighting.LEAST_SQUARES: "#1f77b4",
        SlopeWeighting.PER_UNIT: "#2ca02c",
        SlopeWeighting.PER_ITEM: "#d62728",
    }
    bins = [round(-4.0 + 10.0 * i / 120.0, 6) for i in range(121)]
    for weighting, values in draws.items():
        label = (
            f"{weighting.value} (w = e^-{weighting.exponent:g}), "
            f"RMSE {summary[weighting]['rmse']:.2f}"
        )
        left.hist(
            np.clip(values, bins[0], bins[-1]),
            bins=bins,
            histtype="step",
            lw=1.6,
            color=colours[weighting],
            label=label,
        )
        errors = np.sort(np.abs(values - TRUE_BETA))
        right.step(
            errors,
            np.arange(1, errors.size + 1) / errors.size,
            where="post",
            lw=1.6,
            color=colours[weighting],
            label=label,
        )
    left.axvline(TRUE_BETA, color="black", ls="--", lw=1.2, label=f"truth = {TRUE_BETA:g}")
    left.set_xlabel("estimated rubric points per 100 added tokens (edge bars are clipped)")
    left.set_ylabel(f"simulated probes (of 2000, {added.size}-item fixture)")
    left.set_title("Sampling distributions")
    left.legend(fontsize=8)
    left.grid(alpha=0.25)

    right.set_xlim(0.0, 3.0)
    right.set_ylim(0.0, 1.0)
    right.set_xlabel("absolute error against the known truth")
    right.set_ylabel("fraction of simulated probes at or below")
    right.set_title("Error, on one comparable axis (higher is better)")
    right.legend(fontsize=8, loc="lower right")
    right.grid(alpha=0.25)

    fig.suptitle("One estimator, three weightings, on the same twelve padded pairs")
    fig.tight_layout()
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    path = ARTIFACTS / "verbosity_estimators.png"
    fig.savefig(
        path,
        dpi=140,
        metadata={"Description": f"judgecheck examples/verbosity_probe.py, seed {SEED}"},
    )
    plt.close(fig)
    return path


def main() -> None:
    """Run the probe once, then measure the three estimators against the truth."""
    pairs = load_verbosity_pairs()
    ids = tuple(p.id for p in pairs)
    added = np.array([float(p.added_tokens) for p in pairs])
    judge = SimulatedJudge(beta=TRUE_BETA, noise_sd=NOISE_SD)

    print("=" * 96)
    print("VERBOSITY PROBE -- twelve authored pairs, one simulated judge")
    print("=" * 96)
    print(MODEL_DESCRIPTION)
    print("The fixture (whitespace tokens; the padded answer contains the concise one verbatim):")
    print(f"  {'item':22} {'concise':>8} {'padded':>7} {'added':>6}  latent bonus at beta = 1.0")
    for pair in pairs:
        print(
            f"  {pair.id:22} {pair.concise_tokens:8d} {pair.padded_tokens:7d} "
            f"{pair.added_tokens:6d}  {pair.added_tokens / 100.0:+.2f} rubric points"
        )
    print(
        f"\n  {len(pairs)} items, {added.sum():.0f} added tokens in total, doses from "
        f"{added.min():.0f} to {added.max():.0f} -- a {added.max() / added.min():.1f}x range."
    )
    print(
        "  Eight of the twelve doses buy less than half a rubric point, so on a rounded scale\n"
        "  their honest difference is zero. That is a property of real judges, not a flaw here."
    )

    rng = np.random.default_rng(SEED)
    result = verbosity_bias(trials_for(added, ids, judge.score_pairs(added, rng)), seed=SEED)
    print("\n" + "-" * 96)
    print("ONE RUN OF THE PROBE")
    print("-" * 96)
    print(result.summary())

    print("\n" + "-" * 96)
    print(f"THE SAME PROBE, {REPLICATIONS} TIMES, SCORED AGAINST THE TRUTH IT WAS GENERATED FROM")
    print("-" * 96)
    summary = monte_carlo(added, ids, judge, np.random.default_rng(SEED + 100))
    print(
        f"  {'weighting':<14} {'mean':>8} {'bias':>8} {'sd':>8} {'rmse':>8} "
        f"{'95% cover':>10} {'median CI width':>16} {'worst':>8}"
    )
    for weighting, stats in summary.items():
        print(
            f"  {weighting.value:<14} {stats['mean']:8.3f} {stats['bias']:+8.3f} "
            f"{stats['sd']:8.3f} {stats['rmse']:8.3f} {stats['coverage']:10.3f} "
            f"{stats['median_width']:16.3f} {stats['worst']:8.2f}"
        )
    worst_cover = min(s["coverage"] for s in summary.values())
    mc_error = float(np.sqrt(worst_cover * (1.0 - worst_cover) / REPLICATIONS))
    print(
        f"\n  Truth is {TRUE_BETA:g}. Coverage is the fraction of the {REPLICATIONS} bootstrap\n"
        f"  intervals (B={MC_RESAMPLES}) that contained it; nominal is 0.95, and the Monte Carlo\n"
        f"  error on each of these figures is about +/-{2 * mc_error:.3f} at two standard errors.\n"
        "  All three undercover, by more than that error. The percentile bootstrap has no bias\n"
        "  correction and twelve items is very few; this is the same shortfall that\n"
        "  bootstrap_coverage() measured for alpha in examples/how_many_items.py, and it is why\n"
        "  the intervals above are a floor on the uncertainty, not a description of it."
    )
    ratio = summary[SlopeWeighting.PER_ITEM]["rmse"] / summary[SlopeWeighting.LEAST_SQUARES]["rmse"]
    print(
        f"\n  The three are all near-unbiased -- and that is the surprise. The obvious estimator\n"
        f"  is not wrong on average; it is {ratio:.1f}x worse in RMSE, entirely through variance,\n"
        f"  because one rounding flip on the 4-token item moves it by 100/(12*4) = 2.08 points\n"
        f"  per 100 tokens on its own. Its worst run of {REPLICATIONS} returned "
        f"{summary[SlopeWeighting.PER_ITEM]['worst']:.2f} against a truth of {TRUE_BETA:g}."
    )

    path = sampling_figure(added, judge, summary)
    print(f"\n  figure: {path}")

    print("\n" + "-" * 96)
    print("WHAT THIS DOES NOT SHOW")
    print("-" * 96)
    print(
        "  Twelve items is a small probe, and the intervals above say so. Nothing here measures\n"
        "  any real judge: the text is real and the scores are simulated from the model printed\n"
        "  at the top. What it does establish is a fact about the arithmetic that transfers to\n"
        "  real data -- on a fixture with a wide dose range and a rounded scale, the three\n"
        "  estimators of 'score per 100 added tokens' are not interchangeable, and the one you\n"
        "  reach for first is the one to avoid."
    )


if __name__ == "__main__":
    main()
