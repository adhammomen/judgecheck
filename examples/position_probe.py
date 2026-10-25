"""Two judges with the same self-consistency, one of them entirely position-driven.

Run with ``python examples/position_probe.py``. No API key, no network, no arguments; both
judges are simulated here from a fixed seed, so the output reproduces exactly. Nothing below is
a benchmark result: these are simulations of the model printed above the numbers, and the point
is which statistic tells the two simulated judges apart.

The scenario is the one the swapped-order probe exists for. A team reports "our judge agrees
with itself 86% of the time when we swap the answer order" and treats that as evidence of a
sound judge. This script builds a second judge with the *same* consistency and no position bias
at all, by trading the positional pull for extra noise, and shows that:

* consistency cannot distinguish them -- it is matched by construction;
* the pooled "how often did the first answer win" rate does not fire on either, because it is
  the real effect multiplied by the flip rate: a judge deciding 94% of its disagreements by
  position shows a pooled rate of 0.554 and a p-value of 0.11;
* the rate conditioned on the flips does fire, at p = 0.002, which is why it is the estimate.

What it does **not** do at this sample size is separate the two estimates: 120 items produced 17
and 12 flipped items, and the two exact intervals still overlap. Rejecting one null is not the
same as telling two judges apart, and the last section of the output computes the item budget
that would be needed for the stronger claim.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from judgecheck import (
    PositionBiasResult,
    SwapTrial,
    Verdict,
    pairs_required,
    position_bias,
)

SEED = 20260811
N_ITEMS = 120
TRUTH_DRAWS = 400_000
ARTIFACTS = Path(__file__).resolve().parent.parent / "artifacts"

#: Printed above every number this script produces, so the numbers are read as what they are:
#: simulations of a stated model, not measurements of any real judge.
MODEL_DESCRIPTION = """
For an item with true quality gap `delta` (positive means candidate A is genuinely better), a
single presentation produces a latent preference

    s = delta + position_pull * (+1 if A was shown first else -1) + noise
      delta ~ Normal(0, quality_sd)      shared by both presentations of the item
      noise ~ Normal(0, noise_sd)        drawn independently for each presentation

and the judge answers A when s > tie_band, B when s < -tie_band, and tie otherwise. Sharing
`delta` across the two presentations is what makes this a paired design; position_pull is the
thing the probe is trying to recover.
"""


@dataclass(frozen=True, slots=True)
class JudgeModel:
    """A latent-preference model for a pairwise judge, as set out in :data:`MODEL_DESCRIPTION`.

    Attributes:
        name: Label for the report.
        position_pull: Latent bonus given to whichever candidate is shown first. Zero is a judge
            with no position bias.
        noise_sd: Standard deviation of the per-presentation noise.
        tie_band: Half-width of the indifference band.
        quality_sd: Standard deviation of the item quality gap.
    """

    name: str
    position_pull: float
    noise_sd: float
    tie_band: float = 0.05
    quality_sd: float = 2.0

    def verdicts(self, rng: np.random.Generator, n: int) -> tuple[np.ndarray, np.ndarray]:
        """Draw ``n`` items and return the verdict codes under each order.

        Returns:
            ``(ab, ba)`` arrays of ``+1`` for A, ``-1`` for B and ``0`` for a tie, where ``ab``
            is the presentation with A shown first.
        """
        delta = rng.normal(0.0, self.quality_sd, size=n)
        ab = delta + self.position_pull + rng.normal(0.0, self.noise_sd, size=n)
        ba = delta - self.position_pull + rng.normal(0.0, self.noise_sd, size=n)
        return (self._code(ab), self._code(ba))

    def _code(self, latent: np.ndarray) -> np.ndarray:
        return np.where(latent > self.tie_band, 1, np.where(latent < -self.tie_band, -1, 0))

    def population(self, seed: int, n: int = TRUTH_DRAWS) -> tuple[float, float]:
        """Return ``(consistency, P(first-shown wins | flipped))`` from a large draw.

        This is the quantity the 120-item probe is estimating, computed to about three decimals
        by brute force so the probe's interval can be checked against it. It is available here
        only because the judge is simulated; on a real judge there is no such number, which is
        the entire reason the probe reports an interval.
        """
        ab, ba = self.verdicts(np.random.default_rng(seed), n)
        consistency = float(np.mean((ab == ba) & (ab != 0)))
        decisive = (ab != 0) & (ba != 0)
        first = decisive & (ab == 1) & (ba == -1)
        second = decisive & (ab == -1) & (ba == 1)
        flips = int(first.sum() + second.sum())
        return (consistency, float(first.sum()) / flips if flips else float("nan"))


def to_trials(ab: np.ndarray, ba: np.ndarray) -> list[SwapTrial]:
    """Convert coded verdicts into probe input."""
    lookup = {1: Verdict.A, -1: Verdict.B, 0: Verdict.TIE}
    return [
        SwapTrial(f"item{i:04d}", lookup[int(x)], lookup[int(y)])
        for i, (x, y) in enumerate(zip(ab, ba, strict=True))
    ]


def match_consistency(target: float, name: str, seed: int) -> JudgeModel:
    """Find the noise level at which an *unbiased* judge has the given self-consistency.

    Consistency falls monotonically in the noise, so a bisection lands on it. The resulting judge
    is the control the whole script is built around: same self-consistency, zero position pull.
    """
    low, high = 0.01, 4.0
    for _ in range(40):
        mid = 0.5 * (low + high)
        candidate = JudgeModel(name, position_pull=0.0, noise_sd=mid)
        if candidate.population(seed)[0] > target:
            low = mid
        else:
            high = mid
    return JudgeModel(name, position_pull=0.0, noise_sd=0.5 * (low + high))


def attenuation_figure(result: PositionBiasResult, path: Path) -> None:
    """Plot the identity the report turns on: pooled shift = flip rate x conditional shift.

    Each line is one flip rate. The dashed diagonal is what a reader assumes when they treat the
    pooled rate as the effect size; every real judge sits on one of the shallow lines below it.
    """
    conditional = np.linspace(0.0, 0.5, 101)
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    ax.plot(conditional, conditional, "k--", lw=1, label="what the pooled rate is read as")
    for rate in (0.1, 0.2, 0.4, 0.8):
        ax.plot(conditional, rate * conditional, lw=1.6, label=f"flip rate {rate:.1f}")
    ax.plot(
        [result.preference.shift],
        [result.pooled_shift],
        "o",
        color="crimson",
        ms=7,
        label=f"observed (flip rate {result.discordance_rate:.2f})",
    )
    ax.set_xlabel("conditional shift: P(first-shown wins | flipped) - 0.5")
    ax.set_ylabel("pooled shift: P(first-shown wins) - 0.5")
    ax.set_title("A pooled position effect is the real one, times the flip rate")
    ax.legend(fontsize=8, loc="upper left")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(
        path,
        dpi=140,
        metadata={"Description": f"judgecheck examples/position_probe.py, seed {SEED}"},
    )
    plt.close(fig)


def main() -> None:
    """Run both judges through the probe and print the comparison."""
    biased = JudgeModel("judge:pulled-first", position_pull=0.25, noise_sd=0.35)
    target_consistency, true_rate = biased.population(SEED)
    control = match_consistency(target_consistency, "judge:noisy-but-fair", SEED)
    control_consistency, control_rate = control.population(SEED)

    print(__doc__.strip())
    print()
    print("=" * 96)
    print("THE MODEL (both judges), stated before the numbers it produced")
    print("=" * 96)
    print(MODEL_DESCRIPTION.strip())
    print()
    print(
        f"  {biased.name:22s} position_pull={biased.position_pull:.2f}  "
        f"noise_sd={biased.noise_sd:.3f}  tie_band={biased.tie_band:.2f}"
    )
    print(
        f"  {control.name:22s} position_pull={control.position_pull:.2f}  "
        f"noise_sd={control.noise_sd:.3f}  tie_band={control.tie_band:.2f}"
        "   <- noise solved to match the other judge's consistency"
    )
    print()
    print(f"  Population values from {TRUTH_DRAWS:,} simulated items (seed {SEED}):")
    print(
        f"    {biased.name:22s} consistency {target_consistency:.4f}   "
        f"P(first-shown wins | flipped) {true_rate:.4f}"
    )
    print(
        f"    {control.name:22s} consistency {control_consistency:.4f}   "
        f"P(first-shown wins | flipped) {control_rate:.4f}"
    )
    print()
    print(
        "  Matched on the headline number. One of them decides essentially every disagreement\n"
        "  by position; the other is a coin flip. A report quoting consistency cannot say which."
    )

    rng = np.random.default_rng(SEED)
    results: dict[str, PositionBiasResult] = {}
    for model in (biased, control):
        ab, ba = model.verdicts(rng, N_ITEMS)
        results[model.name] = position_bias(to_trials(ab, ba))

    for name, result in results.items():
        print()
        print("=" * 96)
        print(f"{name}  --  {N_ITEMS} items, each judged under both orders")
        print("=" * 96)
        print(result.summary())

    print()
    print("=" * 96)
    print("SIDE BY SIDE")
    print("=" * 96)
    header = f"{'statistic':46s}{'pulled-first':>22s}{'noisy-but-fair':>22s}"
    print(header)
    print("-" * len(header))
    left, right = results[biased.name], results[control.name]
    rows: list[tuple[str, str, str]] = [
        (
            "consistency (same winner both orders)",
            f"{left.consistency_rate:.4f}",
            f"{right.consistency_rate:.4f}",
        ),
        (
            "flip rate among decisive items",
            f"{left.discordance_rate:.4f}",
            f"{right.discordance_rate:.4f}",
        ),
        (
            "pooled P(first-shown wins)",
            f"{left.pooled_first_rate:.4f}",
            f"{right.pooled_first_rate:.4f}",
        ),
        (
            "  its two-sided p (INVALID test)",
            f"{left.naive_pooled_p_value:.4f}",
            f"{right.naive_pooled_p_value:.4f}",
        ),
        (
            "P(first-shown wins | flipped)",
            f"{left.preference.rate:.4f}",
            f"{right.preference.rate:.4f}",
        ),
        (
            "  exact 95% CI",
            f"[{left.preference.low:.3f}, {left.preference.high:.3f}]",
            f"[{right.preference.low:.3f}, {right.preference.high:.3f}]",
        ),
        (
            "  its two-sided p (the valid test)",
            f"{left.preference.p_value:.6f}",
            f"{right.preference.p_value:.6f}",
        ),
        ("population truth for that rate", f"{true_rate:.4f}", f"{control_rate:.4f}"),
    ]
    for label, a, b in rows:
        print(f"{label:46s}{a:>22s}{b:>22s}")

    print()
    for name, result, truth in (
        (biased.name, left, true_rate),
        (control.name, right, control_rate),
    ):
        covered = result.preference.low <= truth <= result.preference.high
        print(
            f"  {name:22s} 95% exact CI {'covers' if covered else 'MISSES'} the population value "
            f"{truth:.4f}"
        )

    overlap = left.preference.low <= right.preference.high
    print(
        f"\n  The two intervals {'overlap' if overlap else 'are disjoint'}: "
        f"[{left.preference.low:.3f}, {left.preference.high:.3f}] against "
        f"[{right.preference.low:.3f}, {right.preference.high:.3f}]. One judge's null is "
        f"rejected and the\n  other's is not, but with {left.preference.n_pairs} and "
        f"{right.preference.n_pairs} flipped items these data do not establish that the two "
        "judges\n  differ from each other. That is a larger claim and it costs more items."
    )

    print()
    print("=" * 96)
    print("WHAT THIS DESIGN COULD HAVE RESOLVED")
    print("=" * 96)
    print(f"  {left.preference.design.summary()}")
    print(
        f"  a fresh run of {N_ITEMS} items at a flip rate of {left.discordance_rate:.2f} detects "
        f"a rate of {left.mcnemar_detectable_rate:.3f} at {left.power_target:.0%} power,\n"
        "  averaging over how many flipped items it would actually get"
    )
    for rate in (0.60, 0.65, 0.75):
        print(f"  {pairs_required(rate).summary()}")
    print(
        "\n  Those are counts of *flipped* items, not items. At a flip rate of "
        f"{left.discordance_rate:.2f} the item budget is roughly "
        f"{1.0 / left.discordance_rate:.0f}x each figure."
    )

    path = ARTIFACTS / "position_attenuation.png"
    attenuation_figure(left, path)
    shown = path.relative_to(Path.cwd()) if path.is_relative_to(Path.cwd()) else path
    print(f"\n  Figure written to {shown}")

    pooled, factored = left.attenuation_identity()
    print(
        f"  Identity check on {biased.name}: pooled shift {pooled:.6f} = "
        f"flip rate {left.discordance_rate:.6f} x conditional shift "
        f"{left.preference.shift:.6f} = {factored:.6f}"
    )


if __name__ == "__main__":
    main()
