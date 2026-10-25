"""Calibration: what ECE does not tell you, and the two numbers that fix it.

Run with ``python examples/calibration.py``. No API key, no network, no arguments, about twenty
seconds. Every judge below is simulated from a model printed above its output; nothing here is a
benchmark result and no real judge was called.

Four things, in order:

1. **ECE is a property of the judge *and the binning*.** Five hand-checkable items on which
   equal-width binning reports 3.6 and equal-mass binning reports 0.4. The signed bias is 0.4 for
   both, because no partition can change it.
2. **A perfectly calibrated judge does not score 0.** The estimator converts noise in a bin mean
   into calibration error and cannot convert it back. The null floor predicts how much, in closed
   form, and the excess is what is left over.
3. **ECE is not comparable across sample sizes.** The same perfectly calibrated judge scores
   5.7 times worse on 50 items than on 1600, tracking 1/sqrt(n) with its calibration unchanged.
4. **The bin-count sensitivity strip, and why it saturates on an integer judge.** A judge whose
   error alternates with the score reads as ECE 0.0145 at two bins and 1.0035 at six -- coarse
   bins average a real defect away. Then it stops, because tie groups are never split and an
   integer judge runs out of distinct scores.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from judgecheck import (
    BinScheme,
    ScaleMap,
    bin_sensitivity,
    ece_interval,
    reliability_curve,
)

SEED = 20260816
JUDGE_SCALE = ScaleMap.identity(1.0, 10.0)

#: Section 1's fixture, five items, arithmetic in ``tests/test_calibration.py``.
WORKED_JUDGE = [2.0, 3.0, 9.0, 10.0, 10.0]
WORKED_HUMAN = [6.0, 7.0, 1.0, 8.0, 10.0]

#: Sections 2-4. The judge is generous by ``offset`` judge points and nothing else.
N_ITEMS = 2000
BINS = 10
OFFSET = 0.75
REPLICATIONS = 400
SAMPLE_SIZES = (50, 100, 200, 400, 800, 1600)
N_RESAMPLES = 2000

ARTIFACTS = Path(__file__).resolve().parent.parent / "artifacts"

MODEL_DESCRIPTION = """
Each item has a latent quality drawn uniformly from the integers 2..8. One human rates it,
adding a symmetric shock:

    human label = latent + shock,   shock in {-1, 0, +1} with probability (0.25, 0.50, 0.25)

The judge reports  latent + offset,  so E[human | judge] = judge - offset exactly: the judge is
perfectly calibrated at offset 0 and uniformly generous by `offset` judge points otherwise. Both
series stay inside the declared 1-10 scale with no clipping, which matters -- truncating the
shock at the ends of the scale would make the judge genuinely miscalibrated there, and every
number below would then be measuring the truncation instead of the offset.
"""


def simulate(
    n: int, rng: np.random.Generator, offset: float = 0.0
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(judge scores, human labels)`` for the model in :data:`MODEL_DESCRIPTION`."""
    latent = rng.integers(2, 9, size=n).astype(float)
    shock = rng.choice([-1.0, 0.0, 1.0], size=n, p=[0.25, 0.50, 0.25])
    return latent + offset, latent + shock


def simulate_alternating(n: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """A judge whose error *alternates* with the score: generous on evens, harsh on odds.

    Section 4 needs a judge whose miscalibration coarse bins can average away, and a uniform
    offset is not one -- every bin has the same gap under every partition, so its ECE is exactly
    its signed bias at any bin count and the sensitivity strip is a flat line. An alternating
    error is the opposite extreme: any bin holding both parities cancels almost entirely, and
    only bins fine enough to isolate a single score see it at all.

    Synthetic and deliberately extreme. The realistic version of it is milder and has the same
    shape: a judge that anchors on particular numbers is miscalibrated differently at 7 than at
    8, and a five-bin diagram that merges them reports the average of two errors it cannot see.

    The latent range is 3-8 rather than 2-8 so that both the shock and the swing fit inside the
    declared 1-10 scale without clipping, for the reason in :data:`MODEL_DESCRIPTION`.
    """
    latent = rng.integers(3, 9, size=n).astype(float)
    shock = rng.choice([-1.0, 0.0, 1.0], size=n, p=[0.25, 0.50, 0.25])
    swing = np.where(latent % 2 == 0, 1.0, -1.0)
    return latent, latent + shock - swing


def section_one() -> None:
    """The same five items, two binnings, a ninefold difference."""
    print("=" * 98)
    print("1. ECE is not a property of the judge. It is a property of the judge AND the binning.")
    print("=" * 98)
    print()
    print("  five items, judge scale 1-10, labels on the same scale:")
    print(f"    judge  {'  '.join(f'{v:5.1f}' for v in WORKED_JUDGE)}")
    print(f"    human  {'  '.join(f'{v:5.1f}' for v in WORKED_HUMAN)}")
    print()
    for scheme in BinScheme:
        curve = reliability_curve(
            WORKED_JUDGE, WORKED_HUMAN, scale=JUDGE_SCALE, bins=2, scheme=scheme
        )
        print(f"  {curve.summary()}")
        print()
    print(
        "  A factor of nine on identical data. Equal-mass binning put the item where the judge\n"
        "  was eight points generous in the same bin as two where it was four points harsh,\n"
        "  and the absolute value is taken after that cancellation. Neither number is wrong.\n"
        "  Quoting one is.\n"
        "\n"
        "  The signed bias is +0.4000 under both, and under every other binning too: the bin\n"
        "  weight is n_b/n and the bin gap is the mean residual inside the bin, so the weighted\n"
        "  sum telescopes to mean(judge) - mean(human) = 34/5 - 32/5 and the partition cancels.\n"
        "  It is the binning-free number, and it is the one a recentring would fix."
    )


def section_two(rng: np.random.Generator) -> None:
    """The floor: what a perfectly calibrated judge scores, and what is left after it."""
    print()
    print("=" * 98)
    print("2. A perfectly calibrated judge does not score ECE 0")
    print("=" * 98)
    print(MODEL_DESCRIPTION.rstrip())
    print()

    clean_ece, clean_floor, clean_excess, clean_debiased = [], [], [], []
    for _ in range(REPLICATIONS):
        judge, human = simulate(400, rng)
        c = reliability_curve(judge, human, scale=JUDGE_SCALE, bins=BINS)
        clean_ece.append(c.ece)
        clean_floor.append(c.null_floor)
        clean_excess.append(c.excess)
        clean_debiased.append(c.debiased_ece)
    print(
        f"  offset = 0 (perfectly calibrated), 400 items, {BINS} equal-width bins, "
        f"{REPLICATIONS} replications:"
    )
    print(f"    mean ECE       {np.mean(clean_ece):+.4f}   <- reported as miscalibration")
    print(f"    mean floor     {np.mean(clean_floor):+.4f}   <- predicted, in closed form")
    print(f"    mean excess    {np.mean(clean_excess):+.4f}   <- at zero, which is the answer")
    print(
        f"    mean debiased  {np.mean(clean_debiased):+.4f}   <- cuts the artefact, not all of it"
    )
    print()
    print(
        "  The floor calls the artefact to within a couple of percent. It is sqrt(2/pi) times\n"
        "  the bin's residual SD over sqrt(n_b), count-weighted: the estimator averages |gap|,\n"
        "  and E|X| >= |E X|, so noise entering a bin mean leaves as calibration error."
    )

    judge, human = simulate(N_ITEMS, rng, offset=OFFSET)
    curve = reliability_curve(judge, human, scale=JUDGE_SCALE, bins=BINS)
    print()
    print(f"  offset = {OFFSET} (uniformly generous), {N_ITEMS} items, one draw:")
    print(f"  {curve.summary()}")
    print()
    print(
        f"  Here the excess is the number that is wrong. The true miscalibration is {OFFSET}; the\n"
        f"  excess reports {curve.excess:.4f} because it subtracts the estimator's *maximum*\n"
        "  bias, which is the bias it has only when there is nothing to detect. The debiased\n"
        "  estimate inverts the folded-normal mean at each bin's own gap-to-noise ratio and\n"
        f"  returns {curve.debiased_ece:.4f}. Report the sandwich; read the excess as the answer\n"
        "  to 'is there anything here at all' rather than as the size of it."
    )

    result = ece_interval(
        judge, human, scale=JUDGE_SCALE, bins=BINS, n_resamples=N_RESAMPLES, seed=SEED
    )
    print()
    print(f"  bootstrap over items, B={N_RESAMPLES}:")
    print(f"    {result.summary()}")


def section_three(rng: np.random.Generator) -> None:
    """ECE across sample sizes: the same judge, four times worse on 50 items than on 800."""
    print()
    print("=" * 98)
    print("3. ECE is not comparable across sample sizes")
    print("=" * 98)
    print()
    print(f"  {REPLICATIONS} replications at each n, {BINS} equal-width bins.")
    print()
    print(
        f"  {'n':>6}  {'perfect: ECE':>13} {'floor':>9} {'excess':>9}   "
        f"{'generous (+' + format(OFFSET, '.2f') + '): ECE':>24} {'excess':>9} {'debiased':>9}"
    )
    clean: list[tuple[float, float, float]] = []
    biased: list[tuple[float, float, float]] = []
    for n in SAMPLE_SIZES:
        rows_clean, rows_biased = [], []
        for _ in range(REPLICATIONS):
            j0, h0 = simulate(n, rng)
            c0 = reliability_curve(j0, h0, scale=JUDGE_SCALE, bins=BINS)
            rows_clean.append((c0.ece, c0.null_floor, c0.excess))
            j1, h1 = simulate(n, rng, offset=OFFSET)
            c1 = reliability_curve(j1, h1, scale=JUDGE_SCALE, bins=BINS)
            rows_biased.append((c1.ece, c1.excess, c1.debiased_ece))
        a = tuple(float(v) for v in np.mean(rows_clean, axis=0))
        b = tuple(float(v) for v in np.mean(rows_biased, axis=0))
        clean.append(a)  # type: ignore[arg-type]
        biased.append(b)  # type: ignore[arg-type]
        print(
            f"  {n:>6}  {a[0]:>13.4f} {a[1]:>9.4f} {a[2]:>+9.4f}   "
            f"{b[0]:>24.4f} {b[1]:>+9.4f} {b[2]:>9.4f}"
        )
    print()
    ratio = clean[0][0] / clean[-1][0]
    predicted = (SAMPLE_SIZES[-1] / SAMPLE_SIZES[0]) ** 0.5
    print(
        f"  The perfectly calibrated judge's ECE falls by a factor of {ratio:.2f} between "
        f"n={SAMPLE_SIZES[0]} and n={SAMPLE_SIZES[-1]}\n"
        f"  without its calibration changing at all -- against {predicted:.2f} predicted by "
        "1/sqrt(n). Two judges\n"
        "  scored on different sample sizes cannot be compared on ECE, and the smaller sample\n"
        "  loses. The excess is flat at zero down the whole column, which is the point of it.\n"
        "\n"
        f"  Note the generous judge's excess climbing from {biased[0][1]:+.4f} to "
        f"{biased[-1][1]:+.4f} toward the true {OFFSET:g}\n"
        "  as n grows: the excess subtracts the estimator's maximum bias, and that maximum\n"
        "  shrinks with n, so the conservative statistic converges from below. The debiased\n"
        "  column is already there at every n."
    )
    _floor_figure(clean, biased, ARTIFACTS / "calibration_floor.png")
    print()
    print(f"  figure: {ARTIFACTS / 'calibration_floor.png'}")


def section_four(rng: np.random.Generator) -> None:
    """Bin-count sensitivity, and the reason it saturates on a judge that emits integers."""
    print()
    print("=" * 98)
    print("4. Bin-count sensitivity, and where it stops")
    print("=" * 98)
    print()
    judge, human = simulate_alternating(2000, rng)
    strip = bin_sensitivity(judge, human, scale=JUDGE_SCALE, scheme=BinScheme.EQUAL_MASS)
    print(
        "  integer judge, 6 distinct scores, 2000 items, error alternating +-1 with the score:\n"
        f"  {strip.summary()}"
    )
    print()
    lo, hi = strip.ece_range
    print(
        f"  Two things at once. The ECE climbs from {lo:.4f} to {hi:.4f} as bins are added:\n"
        "  a bin holding two scores of opposite error reports their average and a bin holding\n"
        "  one reports the error. That is not the estimator's bias -- the excess climbs with it\n"
        "  -- it is coarse binning hiding a real defect, and it is the argument for the strip.\n"
        "\n"
        "  Then it stops. Equal-mass binning never splits a tie group -- every item scoring 8\n"
        "  must share a bin with every other item scoring 8, since one judge output cannot have\n"
        "  two calibration targets -- so the bin count is capped by the distinct scores and a\n"
        "  50-bin request quietly returns a 6-bin answer. The strip prints 'used' beside 'bins'\n"
        "  for exactly that reason. The literature's warning that ECE grows without bound in the\n"
        "  bin count is a continuous-score statement; for an integer judge the binning question\n"
        "  is not how many bins but which scores get merged, and past the distinct-score count\n"
        "  there is no question left."
    )

    conf = rng.uniform(0.0, 1.0, size=800)
    conf_human = conf + rng.normal(0.0, 0.08, size=800)
    conf_strip = bin_sensitivity(conf, conf_human, scale=ScaleMap.identity(-1.0, 2.0))
    print()
    print("  continuous judge (a 0-1 confidence), 800 items, calibrated by construction:")
    print(f"  {conf_strip.summary()}")
    print()
    lo, hi = conf_strip.ece_range
    print(
        f"  Here nothing caps it. Same judge, same data, ECE from {lo:.4f} to {hi:.4f} depending\n"
        "  only on a number the analyst chose -- and this judge has no miscalibration at all, so\n"
        "  every one of those values is the estimator. The excess stays in a band around zero\n"
        "  across the whole strip, which is the correct answer."
    )


def _reliability_figure(rng: np.random.Generator, path: Path) -> None:
    """Two panels: one judge, one dataset, two bin counts, two completely different verdicts.

    The judge is section 4's alternating one. Drawn at two equal-mass bins it lies on the
    diagonal and reads as calibrated; drawn at ten (which resolve to its six distinct scores) it
    zigzags by a full point either side. Plotting the uniformly generous judge instead produced
    two identical panels, because a constant offset gives every bin the same gap under every
    partition -- true, and therefore not worth a figure.
    """
    judge, human = simulate_alternating(N_ITEMS, rng)
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 5.0), sharey=True)
    for ax, n_bins in zip(axes, (2, 10), strict=True):
        curve = reliability_curve(
            judge, human, scale=JUDGE_SCALE, bins=n_bins, scheme=BinScheme.EQUAL_MASS
        )
        occupied = [b for b in curve.bins if b.n]
        xs = [b.judge_mean for b in occupied]
        ys = [b.target_mean for b in occupied]
        counts = np.array([b.n for b in occupied], dtype=float)

        ax.plot([1, 10], [1, 10], color="0.35", linewidth=1.2, linestyle="--", zorder=1)
        ax.text(9.6, 9.8, "perfect", fontsize=8, color="0.35", ha="right")
        ax.scatter(
            xs,
            ys,
            s=30 + 220 * counts / counts.max(),
            color="#b2182b",
            alpha=0.75,
            zorder=3,
            label="bin (area = items)",
        )
        ax.plot(xs, ys, color="#b2182b", linewidth=1.0, alpha=0.6, zorder=2)
        for b in occupied:
            ax.annotate(
                f"n={b.n}",
                xy=(b.judge_mean, b.target_mean),
                xytext=(4, -10),
                textcoords="offset points",
                fontsize=7,
                color="0.3",
            )
        ax.set_xlim(1, 10)
        ax.set_ylim(1, 10)
        ax.set_xlabel("mean judge score in bin")
        ax.grid(alpha=0.25)
        ax.set_title(
            f"{n_bins} equal-mass bins requested, {curve.n_bins_used} used\n"
            f"ECE {curve.ece:.4f}, floor {curve.null_floor:.4f}, "
            f"excess {curve.excess:+.4f}",
            fontsize=9,
        )
    axes[0].set_ylabel("mean human label in bin (judge units)")
    axes[0].legend(fontsize=8, loc="upper left")
    fig.suptitle(
        f"One judge, {N_ITEMS} items, two bin counts: coarse bins average a real defect away "
        "(judgecheck, simulated judge)",
        fontsize=11,
    )
    fig.tight_layout()
    ARTIFACTS.mkdir(exist_ok=True)
    fig.savefig(
        path, dpi=140, metadata={"Description": f"judgecheck examples/calibration.py, seed {SEED}"}
    )
    plt.close(fig)


def _floor_figure(
    clean: list[tuple[float, float, float]],
    biased: list[tuple[float, float, float]],
    path: Path,
) -> None:
    """One panel: the perfect judge's ECE decaying as 1/sqrt(n) beside a real, flat bias."""
    n = np.array(SAMPLE_SIZES, dtype=float)
    fig, ax = plt.subplots(figsize=(8.0, 5.0))
    ax.plot(
        n,
        [c[0] for c in clean],
        "o-",
        color="#b2182b",
        linewidth=1.8,
        label="perfectly calibrated judge: reported ECE",
    )
    ax.plot(
        n,
        [c[1] for c in clean],
        "--",
        color="#b2182b",
        linewidth=1.4,
        alpha=0.7,
        label="its predicted null floor",
    )
    ax.plot(
        n,
        [c[2] for c in clean],
        "s-",
        color="#2166ac",
        linewidth=1.8,
        label="its excess (ECE - floor)",
    )
    ax.plot(
        n,
        [b[0] for b in biased],
        "o-",
        color="#1a9850",
        linewidth=1.8,
        label=f"judge {OFFSET:g} points generous: reported ECE",
    )
    ax.plot(
        n,
        [b[1] for b in biased],
        "s--",
        color="#1a9850",
        linewidth=1.4,
        alpha=0.8,
        label="its excess: converges to the truth from below",
    )
    ax.axhline(OFFSET, color="0.35", linestyle=":", linewidth=1.2)
    ax.annotate(
        f"true miscalibration = {OFFSET:g}",
        xy=(n[0], OFFSET),
        xytext=(8, -14),
        textcoords="offset points",
        fontsize=8,
        color="0.35",
        ha="left",
    )
    ax.set_xscale("log")
    ax.set_xticks(n)
    ax.set_xticklabels([str(int(v)) for v in n])
    ax.set_xlabel(f"items scored ({REPLICATIONS} replications per point, {BINS} equal-width bins)")
    ax.set_ylabel("judge points")
    ax.set_title(
        "The perfect judge's 'miscalibration' is a sample-size artefact;\n"
        "the excess removes it and the real bias is unmoved",
        fontsize=10,
    )
    ax.legend(fontsize=8, loc="center left")
    ax.grid(alpha=0.25)
    fig.suptitle("ECE against sample size (judgecheck, simulated judges)", fontsize=11)
    fig.tight_layout()
    ARTIFACTS.mkdir(exist_ok=True)
    fig.savefig(
        path, dpi=140, metadata={"Description": f"judgecheck examples/calibration.py, seed {SEED}"}
    )
    plt.close(fig)


def main() -> None:
    """Run every section against one seeded generator."""
    section_one()
    section_two(np.random.default_rng(SEED))
    section_three(np.random.default_rng(SEED))
    section_four(np.random.default_rng(SEED))
    _reliability_figure(np.random.default_rng(SEED), ARTIFACTS / "calibration_reliability.png")
    print()
    print(f"  figure: {ARTIFACTS / 'calibration_reliability.png'}")
    print()
    print(f"  every number above is reproducible from seed {SEED}; no judge was called.")


if __name__ == "__main__":
    main()
