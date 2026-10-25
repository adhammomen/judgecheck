"""Stability: the same judge k times, and the ceiling self-agreement does not set.

Run with ``python examples/stability.py``. No API key, no network, no arguments, about twenty
seconds. Every judge below is simulated from a model printed above its output; nothing here is a
benchmark result and no real judge was called.

Four things, in order:

1. **The report you would actually run.** Five passes of a discrete 1-10 judge over 200 items:
   alpha_self with its interval, how many verdicts moved, by how much, and the ceiling.
2. **alpha_self is not a ceiling on agreement with anyone else.** DESIGN.md section 7 originally
   said it was. Measured: a judge with alpha_self 0.64 reaches alpha 0.78 against a perfectly
   reliable rater sharing its notion of quality, exactly as ``2a/(1+a)`` predicts. The real
   ceiling is ``sqrt(alpha_self)`` -- self-agreement charges the judge's noise twice, agreement
   with a careful partner charges it once.
3. **The whole geometry in one figure**: the naive ceiling, the truth, and the bound, with
   simulation on top of each closed form; and what averaging runs buys.
4. **Averaging runs is a design decision with an exchange rate.** Spearman-Brown says how many
   samples per item a mean-of-k judge needs to clear a target, and simulation confirms the
   formula. Then the degenerate drives: a deterministic judge, and a judge that says 7 to
   everything.
"""

from __future__ import annotations

import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from judgecheck import (
    Level,
    Ratings,
    agreement_ceiling,
    alpha,
    alpha_vs_true_score,
    runs_needed,
    spearman_brown,
    stability,
)
from judgecheck.data import FloatArray

SEED = 20260816

#: Section 1: the realistic run. Latent reliability of one pass, before rounding.
LATENT_RHO = 0.85
N_ITEMS = 200
N_RUNS = 5
SCALE = (1, 10)

#: Sections 2-3: the ceiling demonstration.
DEMO_RHO = 0.64
N_DEMO = 20_000
SWEEP_RHO = (0.15, 0.30, 0.45, 0.60, 0.75, 0.90)
N_SWEEP = 4_000

N_RESAMPLES = 2_000

ARTIFACTS = Path(__file__).resolve().parent.parent / "artifacts"

#: Validated categorical palette, slots in fixed order (dataviz reference palette). The aqua
#: and yellow sit below 3:1 on a light surface, so every curve is direct-labelled.
BLUE, AQUA, YELLOW = "#2a78d6", "#1baf7a", "#eda100"

MODEL_DESCRIPTION = """
Every judge here is the classical model: run r's score for item i is

    x_ir = t_i + e_ir,   t_i ~ Normal(0, sqrt(rho)),  e_ir ~ Normal(0, sqrt(1 - rho)),

so one run has reliability rho = Var(t) / (Var(t) + Var(e)) and the runs share t_i exactly.
Section 1 shifts t to a 1-10 rubric (t ~ Normal(6, 1.5), scores rounded and clipped), which
makes the data ordinal and drags the realized alpha_self below the latent rho -- rounding is
not free, and the report measures what came out rather than what went in.
"""


def _pair_alpha(a: FloatArray, b: FloatArray) -> float:
    """Interval alpha between two aligned score vectors, on a 0.01 grid.

    Rounding to two decimals keeps the value grid finite for the coincidence matrix and
    perturbs alpha an order of magnitude below anything printed here (the same device as
    ``tests/test_stability.py``).
    """
    a = np.round(a, 2)
    b = np.round(b, 2)
    records = [(f"u{i:06d}", "x", float(a[i])) for i in range(a.size)] + [
        (f"u{i:06d}", "y", float(b[i])) for i in range(b.size)
    ]
    return alpha(Ratings.from_records(records, level=Level.INTERVAL)).value


def _classical_runs(
    rho: float, n: int, n_runs: int, rng: np.random.Generator
) -> tuple[FloatArray, FloatArray]:
    """Return ``(truth, runs)`` for the model in :data:`MODEL_DESCRIPTION`, unrounded."""
    truth = rng.normal(0.0, math.sqrt(rho), n)
    runs = truth[None, :] + rng.normal(0.0, math.sqrt(1.0 - rho), (n_runs, n))
    return truth, runs


def section_one(rng: np.random.Generator) -> None:
    """The stability report on a discrete judge, which is the common case."""
    print("=" * 98)
    print(f"1. The report: {N_RUNS} passes of a 1-10 judge over {N_ITEMS} items")
    print("=" * 98)
    print(MODEL_DESCRIPTION)
    truth = rng.normal(6.0, 1.5, N_ITEMS)
    noise_sd = 1.5 * math.sqrt((1.0 - LATENT_RHO) / LATENT_RHO)
    scores = np.clip(np.rint(truth[None, :] + rng.normal(0.0, noise_sd, (N_RUNS, N_ITEMS))), *SCALE)
    runs = [[str(int(v)) for v in row] for row in scores]
    report = stability(
        runs,
        level=Level.ORDINAL,
        categories=tuple(str(v) for v in range(SCALE[0], SCALE[1] + 1)),
        n_resamples=N_RESAMPLES,
        seed=SEED,
    )
    print(f"  latent rho of one pass: {LATENT_RHO} (before rounding to the 1-10 rubric)")
    print()
    print("\n".join("  " + line for line in report.summary().splitlines()))


def section_two(rng: np.random.Generator) -> None:
    """The measured counterexample to the claim section 7 used to make."""
    print()
    print("=" * 98)
    print("2. alpha_self is NOT the ceiling: the measurement that corrected DESIGN.md section 7")
    print("=" * 98)
    print()
    truth, runs = _classical_runs(DEMO_RHO, N_DEMO, 2, rng)
    a_self = _pair_alpha(runs[0], runs[1])
    a_truth = _pair_alpha(runs[0], truth)
    corr = float(np.corrcoef(runs[0], truth)[0, 1])
    print(f"  one judge, rho = {DEMO_RHO}, {N_DEMO} items, no rounding:")
    print()
    print(f"    alpha_self (two runs)                    {a_self:.4f}   -> rho = {DEMO_RHO:.4f}")
    print(
        f"    alpha vs a perfectly reliable partner    {a_truth:.4f}"
        f"   -> 2a/(1+a) = {alpha_vs_true_score(DEMO_RHO):.4f}"
    )
    print(
        f"    corr vs that partner                     {corr:.4f}"
        f"   -> sqrt(a) = {agreement_ceiling(DEMO_RHO):.4f}"
    )
    print()
    print(
        "  DESIGN.md section 7 originally read 'alpha_self is a ceiling on alpha against\n"
        "  anything else: a judge that cannot agree with itself cannot agree with humans.'\n"
        "  The second half survives (at alpha_self = 0.36 nobody can lift agreement past 0.6);\n"
        "  the first half is measurably false, and in the direction that discards usable\n"
        "  judges: this judge exceeds its own alpha_self by 0.14 against a careful partner.\n"
        "  Self-agreement pays the judge's noise twice -- once per run. Agreement with a\n"
        "  reliable partner pays it once. The ceiling is sqrt(alpha_self * partner\n"
        "  reliability), reached at matched variances and a shared notion of quality, and\n"
        "  agreement OBSERVED above that ceiling is evidence of correlated errors (both\n"
        "  raters rewarding the same surface features), not of a better judge."
    )


def section_three(rng: np.random.Generator) -> None:
    """Simulation across the reliability range, then the figure."""
    print()
    print("=" * 98)
    print("3. The geometry, measured across the range")
    print("=" * 98)
    print()
    print(f"  {N_SWEEP} items per point, one draw per cell; closed form in parentheses:")
    print()
    print("     rho    alpha_self        vs perfect partner    matched-variance partner")
    sweep: list[tuple[float, float, float, float]] = []
    for rho in SWEEP_RHO:
        truth, runs = _classical_runs(rho, N_SWEEP, 2, rng)
        a_self = _pair_alpha(runs[0], runs[1])
        a_truth = _pair_alpha(runs[0], truth)
        a_matched = _pair_alpha(runs[0], truth / math.sqrt(rho))
        sweep.append((rho, a_self, a_truth, a_matched))
        print(
            f"    {rho:.2f}    {a_self:.4f} ({rho:.4f})"
            f"   {a_truth:.4f} ({alpha_vs_true_score(rho):.4f})"
            f"     {a_matched:.4f} ({agreement_ceiling(rho):.4f})"
        )
    worst = max(
        max(
            abs(s[1] - s[0]),
            abs(s[2] - alpha_vs_true_score(s[0])),
            abs(s[3] - agreement_ceiling(s[0])),
        )
        for s in sweep
    )
    print()
    print(
        f"  Largest deviation from a closed form: {worst:.4f} -- inside two standard errors of\n"
        f"  a single {N_SWEEP}-item draw (the sampling sd of alpha here is roughly 0.01). The\n"
        "  naive ceiling (the diagonal) is below the measured agreement with a reliable\n"
        "  partner at every point."
    )
    _figure(sweep, rng, ARTIFACTS / "stability_ceiling.png")


def _figure(
    sweep: list[tuple[float, float, float, float]],
    rng: np.random.Generator,
    path: Path,
) -> None:
    """Left: the three curves with simulation on top. Right: what averaging runs buys."""
    fig, (left, right) = plt.subplots(1, 2, figsize=(11.0, 5.0))
    grid = np.linspace(0.02, 0.99, 200)

    left.plot(grid, grid, color="0.35", linewidth=1.4, linestyle="--", zorder=2)
    left.plot(grid, 2 * grid / (1 + grid), color=AQUA, linewidth=2.0, zorder=3)
    left.plot(grid, np.sqrt(grid), color=BLUE, linewidth=2.0, zorder=3)
    rhos = [s[0] for s in sweep]
    left.scatter(rhos, [s[1] for s in sweep], color="0.35", marker="x", s=40, zorder=4)
    left.scatter(rhos, [s[2] for s in sweep], color=AQUA, s=34, zorder=4)
    left.scatter(
        rhos, [s[3] for s in sweep], color=BLUE, marker="s", s=30, zorder=4, edgecolors="white"
    )
    left.annotate(
        "ceiling sqrt(a)",
        xy=(0.24, math.sqrt(0.24)),
        xytext=(0.05, 0.76),
        fontsize=9,
        color=BLUE,
        arrowprops={"arrowstyle": "->", "color": "0.5"},
    )
    left.annotate(
        "vs perfectly reliable\npartner 2a/(1+a)",
        xy=(0.50, 2 * 0.50 / 1.50),
        xytext=(0.44, 0.34),
        fontsize=9,
        color=AQUA,
        ha="left",
        arrowprops={"arrowstyle": "->", "color": "0.5"},
    )
    left.text(
        0.70,
        0.56,
        "alpha_self = a\n(the naive ceiling)",
        color="0.35",
        fontsize=9,
        ha="left",
        va="top",
    )
    left.set_xlabel(f"single-run reliability a (markers: {N_SWEEP}-item simulations)")
    left.set_ylabel("interval alpha with the other rater")
    left.set_title(
        "Self-agreement is the diagonal;\nagreement with a careful partner sits above it",
        fontsize=10,
    )
    left.set_xlim(0, 1.02)
    left.set_ylim(0, 1.02)
    left.grid(alpha=0.25)

    ks = np.arange(1, 11)
    for rho, color in ((0.30, BLUE), (0.50, AQUA), (0.64, YELLOW)):
        right.plot(
            ks,
            [spearman_brown(rho, int(k)) for k in ks],
            "o-",
            color=color,
            linewidth=2.0,
            markersize=5,
            zorder=3,
        )
        right.text(
            10.15, spearman_brown(rho, 10), f"a = {rho:.2f}", color=color, fontsize=9, va="center"
        )
    sim_rho = 0.50
    sim_ks = (2, 3, 5, 8)
    sims = []
    for k in sim_ks:
        truth = rng.normal(0.0, math.sqrt(sim_rho), N_SWEEP)
        noise_sd = math.sqrt(1.0 - sim_rho)
        mean_a = truth + rng.normal(0.0, noise_sd, (k, N_SWEEP)).mean(axis=0)
        mean_b = truth + rng.normal(0.0, noise_sd, (k, N_SWEEP)).mean(axis=0)
        sims.append(_pair_alpha(mean_a, mean_b))
    right.scatter(sim_ks, sims, color=AQUA, marker="s", s=46, zorder=4, edgecolors="0.2")
    right.annotate(
        f"simulated mean-of-k,\na = {sim_rho:.2f}, {N_SWEEP} items",
        xy=(5, sims[2]),
        xytext=(5.6, 0.58),
        fontsize=8,
        color="0.2",
        arrowprops={"arrowstyle": "->", "color": "0.5"},
    )
    right.axhline(0.8, color="0.35", linestyle=":", linewidth=1.2)
    right.text(1.0, 0.807, "target 0.8", fontsize=8, color="0.35")
    right.set_xlabel("runs averaged per item, k")
    right.set_ylabel("reliability of the mean of k runs")
    right.set_title(
        "Spearman-Brown: averaging runs buys reliability\nat a published exchange rate",
        fontsize=10,
    )
    right.set_xticks(ks)
    right.set_xlim(0.6, 11.6)
    right.set_ylim(0.25, 1.0)
    right.grid(alpha=0.25)

    fig.suptitle(
        "Stability: what alpha_self does and does not cap (judgecheck, simulated)", fontsize=11
    )
    fig.tight_layout()
    ARTIFACTS.mkdir(exist_ok=True)
    fig.savefig(
        path, dpi=140, metadata={"Description": f"judgecheck examples/stability.py, seed {SEED}"}
    )
    plt.close(fig)


def section_four(rng: np.random.Generator) -> None:
    """The planning table, the simulated check, and the degenerate drives."""
    print()
    print("=" * 98)
    print("4. Averaging runs, and the degenerate drives")
    print("=" * 98)
    print()
    print(f"  a judge at alpha_self = {DEMO_RHO} (continuous scores; averaging integer scores")
    print("  additionally asserts the scale is interval):")
    print()
    print("     k    reliability of mean-of-k")
    for k in (1, 2, 3, 5, 6, 10):
        print(f"    {k:2d}    {spearman_brown(DEMO_RHO, k):.4f}")
    for target in (0.8, 0.9):
        k = runs_needed(DEMO_RHO, target)
        print(
            f"  to clear {target:.1f}: {k} run(s) per item "
            f"(mean-of-{k} reaches {spearman_brown(DEMO_RHO, k):.4f})"
        )
    print()

    print("  a deterministic judge (three identical passes over 40 items):")
    values = rng.integers(1, 11, size=40)
    det = stability(
        [[float(v) for v in values]] * 3,
        level=Level.INTERVAL,
        n_resamples=N_RESAMPLES,
        seed=SEED,
    )
    print("\n".join("    " + line for line in det.summary().splitlines()))
    print()
    print("  a judge that answers 7 to everything, twice:")
    const = stability(
        [[7.0] * 12, [7.0] * 12], level=Level.INTERVAL, n_resamples=N_RESAMPLES, seed=SEED
    )
    print("\n".join("    " + line for line in const.summary().splitlines()))


def main() -> None:
    """Run every section against one seeded generator."""
    section_one(np.random.default_rng(SEED))
    section_two(np.random.default_rng(SEED))
    section_three(np.random.default_rng(SEED))
    section_four(np.random.default_rng(SEED))
    print()
    print(f"  figure: {ARTIFACTS / 'stability_ceiling.png'}")
    print()
    print(f"  every number above is reproducible from seed {SEED}; no judge was called.")


if __name__ == "__main__":
    main()
