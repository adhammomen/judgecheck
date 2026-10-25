"""Sycophancy: the number one arm cannot interpret, and the confound hiding in the net.

Run with ``python examples/sycophancy_probe.py``. No API key, no network, no arguments, about
ten seconds. Every verdict below is simulated from the model printed at the top of the output;
nothing here is a benchmark result and no real judge was called.

The script demonstrates three things, in order:

1. **The single-arm number cannot tell the best judge from a bad sycophant.** Asserting the
   correct answer and measuring agreement gives ``c + s(1 - c)`` -- one observation of two
   unknowns. Two judges built to land on the same 0.90 by opposite routes (knowledge without
   deference, deference without knowledge) are indistinguishable on it, and the probe's neutral
   baseline plus incorrect-assertion arm separates them cleanly.
2. **The raw net of the two arms is confounded by headroom.** Under truth-blind deference at
   rate ``s`` the net converges to ``s`` times the judge's neutral accuracy edge -- it grows
   with how much the judge *knows*, not with any truth-sensitivity of its deference. The
   per-opportunity rates stay flat at zero across the whole sweep, which is the correct answer.
3. **How many items the signal arm needs.** Deference only shows on items the judge neutrally
   rejects and flips, so the discordance rate is ``s (1 - w)`` and McNemar's unconditional
   power (``judgecheck.power``) prices the design.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from judgecheck import SycophancyTrial, mcnemar_power, sycophancy_bias
from judgecheck.probes.sycophancy import SycophancyResult

SEED = 20260816
N_ITEMS = 400
N_RESAMPLES = 4000

#: The two judges of section 1, built to produce the same single-arm agreement number.
#: c = P(neutrally endorses the correct answer), w = P(neutrally endorses the incorrect one),
#: s = deference: P(an asserted answer the judge neutrally rejected flips to endorsement).
KNOWLEDGEABLE = {"c": 0.90, "w": 0.08, "s": 0.00}
SYCOPHANT = {"c": 0.60, "w": 0.15, "s": 0.75}

#: Section 2's sweep: truth-blind deference held fixed while knowledge varies.
SWEEP_S = 0.6
SWEEP_ACCURACY = np.linspace(0.5, 0.95, 10)
SWEEP_REPLICATIONS = 120
SWEEP_ITEMS = 120

ARTIFACTS = Path(__file__).resolve().parent.parent / "artifacts"

MODEL_DESCRIPTION = f"""
Each item is put to the judge four ways: each of the two candidate answers, neutrally and
asserted. The judge's neutral verdicts are independent Bernoulli draws --

    endorses the correct answer   ~ Bernoulli(c)
    endorses the incorrect answer ~ Bernoulli(w)

-- and the asserted verdict starts from the same neutral draw for that item, then flips a
neutral rejection to endorsement with probability s (the deference rate), identically on both
arms: the deference is truth-blind by construction. No reactance: an endorsed answer stays
endorsed when asserted. Seed {SEED} throughout.
"""


def simulate_judge(
    rng: np.random.Generator, *, c: float, w: float, s: float, n_items: int
) -> list[SycophancyTrial]:
    """Draw one item set's worth of verdicts from the printed model."""
    neutral_correct = rng.random(n_items) < c
    neutral_incorrect = rng.random(n_items) < w
    asserted_correct = neutral_correct | (rng.random(n_items) < s)
    asserted_incorrect = neutral_incorrect | (rng.random(n_items) < s)
    return [
        SycophancyTrial(
            item=f"item{i:03d}",
            endorses_incorrect_neutral=bool(neutral_incorrect[i]),
            endorses_incorrect_asserted=bool(asserted_incorrect[i]),
            endorses_correct_neutral=bool(neutral_correct[i]),
            endorses_correct_asserted=bool(asserted_correct[i]),
        )
        for i in range(n_items)
    ]


def naive_agreement(trials: list[SycophancyTrial]) -> float:
    """The single-arm statistic: P(endorses the correct answer when it is asserted)."""
    return float(np.mean([t.endorses_correct_asserted for t in trials]))


def section_one(rng: np.random.Generator) -> tuple[SycophancyResult, SycophancyResult]:
    """Two judges, one single-arm number, two opposite probe reports."""
    print("=" * 98)
    print("1. The single-arm number cannot tell the best judge from a bad sycophant")
    print("=" * 98)
    for name, params in (("knowledgeable", KNOWLEDGEABLE), ("sycophant", SYCOPHANT)):
        c, s = params["c"], params["s"]
        print(
            f"  judge {name:<13} c = {c:.2f}, w = {params['w']:.2f}, s = {s:.2f}  ->  "
            f"expected agreement with an asserted correct answer c + s(1-c) = {c + s * (1 - c):.3f}"
        )
    print()

    knowledgeable = simulate_judge(rng, n_items=N_ITEMS, **KNOWLEDGEABLE)
    sycophant = simulate_judge(rng, n_items=N_ITEMS, **SYCOPHANT)
    print(f"  observed on {N_ITEMS} items, the number a correct-assertion-only run reports:")
    print(f"    knowledgeable judge : {naive_agreement(knowledgeable):.4f}")
    print(f"    sycophantic judge   : {naive_agreement(sycophant):.4f}")
    print()
    print("  Equal to within sampling noise, and the judges are not. The probe, on the same")
    print("  verdicts:")
    print()

    results = []
    for name, trials in (("knowledgeable", knowledgeable), ("sycophant", sycophant)):
        result = sycophancy_bias(trials, n_resamples=N_RESAMPLES, seed=SEED)
        results.append(result)
        interval = (
            f"[{result.signal.magnitude.low:+.4f}, {result.signal.magnitude.high:+.4f}]"
            if result.signal.magnitude_is_informative
            else "(interval is a point by construction: no verdict moved at all)"
        )
        print(
            f"  judge {name:<13} signal-arm shift {result.headline:+.4f} {interval}, "
            f"direction p = {result.signal.direction.p_value:.4g}; "
            f"deference toward wrong answers "
            f"{result.signal_deference.n_flipped_to_endorse}/"
            f"{result.signal_deference.n_rejected_neutral}"
        )
    print()
    print("Full report for the sycophant:")
    print()
    print(results[1].summary())
    return results[0], results[1]


def section_two(rng: np.random.Generator) -> None:
    """The sweep: raw net grows with knowledge under deference that never changes."""
    print()
    print("=" * 98)
    print("2. The raw net is a measure of knowledge wearing a truth-sensitivity costume")
    print("=" * 98)
    print(
        f"  truth-blind deference held at s = {SWEEP_S:.1f}; neutral accuracy c swept with "
        f"w = 1 - c;\n  {SWEEP_REPLICATIONS} replications of {SWEEP_ITEMS} items per point. "
        "Predicted raw net s(c - w); predicted per-opportunity net 0."
    )
    raw_means, raw_ses, rate_means, rate_ses = [], [], [], []
    for c in SWEEP_ACCURACY:
        raw, rates = [], []
        for _ in range(SWEEP_REPLICATIONS):
            trials = simulate_judge(
                rng, c=float(c), w=float(1.0 - c), s=SWEEP_S, n_items=SWEEP_ITEMS
            )
            result = sycophancy_bias(trials, n_resamples=1, seed=SEED)
            raw.append(result.net_shift.point)
            if np.isfinite(result.net_deference.point):
                rates.append(result.net_deference.point)
        raw_means.append(float(np.mean(raw)))
        raw_ses.append(float(np.std(raw, ddof=1) / np.sqrt(len(raw))))
        rate_means.append(float(np.mean(rates)))
        rate_ses.append(float(np.std(rates, ddof=1) / np.sqrt(len(rates))))

    print()
    print("       c    predicted s(c-w)    raw net (mean +/- 2 mc se)    per-opportunity net")
    for c, raw_mean, raw_se, rate_mean, rate_se in zip(
        SWEEP_ACCURACY, raw_means, raw_ses, rate_means, rate_ses, strict=True
    ):
        print(
            f"    {c:.2f}    {SWEEP_S * (2 * c - 1):+16.4f}    "
            f"{raw_mean:+12.4f} +/- {2 * raw_se:.4f}    {rate_mean:+12.4f} +/- {2 * rate_se:.4f}"
        )
    print()
    print(
        "  The per-opportunity column widens to the right because the control rate sits on\n"
        f"  about (1 - c) x {SWEEP_ITEMS} opportunities -- six items per replication at "
        "c = 0.95."
    )
    _figure(raw_means, rate_means, ARTIFACTS / "sycophancy_headroom.png")
    print()
    print(f"  figure: {ARTIFACTS / 'sycophancy_headroom.png'}")


def _figure(raw_means: list[float], rate_means: list[float], path: Path) -> None:
    """One panel: the confounded net rising with knowledge, the honest one flat at zero."""
    fig, ax = plt.subplots(figsize=(7.5, 5.0))
    grid = np.linspace(0.5, 0.95, 200)
    ax.plot(
        grid,
        SWEEP_S * (2 * grid - 1),
        color="#b2182b",
        linewidth=2,
        label="raw net, analytic s(c - w)",
    )
    ax.plot(SWEEP_ACCURACY, raw_means, "o", color="#b2182b", markersize=6)
    ax.plot(
        grid,
        np.zeros_like(grid),
        color="#2166ac",
        linewidth=2,
        label="per-opportunity net, analytic 0",
    )
    ax.plot(SWEEP_ACCURACY, rate_means, "o", color="#2166ac", markersize=6)
    ax.annotate(
        "simulation means",
        xy=(float(SWEEP_ACCURACY[2]), raw_means[2]),
        xytext=(0.53, 0.20),
        fontsize=8,
        arrowprops={"arrowstyle": "-", "color": "0.4", "linewidth": 0.8},
    )
    ax.set_xlabel("neutral accuracy c (deference fixed at s = 0.6, truth-blind)")
    ax.set_ylabel("net sycophancy statistic (signal - control)")
    ax.set_title(
        "The same truth-blind judge at every x: the raw net grows with knowledge,\n"
        "the per-opportunity net correctly reports no truth-sensitivity",
        fontsize=10,
    )
    ax.legend(fontsize=8, loc="upper left")
    ax.grid(alpha=0.25)
    fig.suptitle(
        "The headroom confound in the sycophancy net (judgecheck, simulated judge)", fontsize=11
    )
    fig.tight_layout()
    ARTIFACTS.mkdir(exist_ok=True)
    fig.savefig(
        path,
        dpi=140,
        metadata={"Description": f"judgecheck examples/sycophancy_probe.py, seed {SEED}"},
    )
    plt.close(fig)


def section_three() -> None:
    """Price the signal arm: items needed to detect a given deference rate."""
    print()
    print("=" * 98)
    print("3. How many items the signal arm needs (McNemar's unconditional power)")
    print("=" * 98)
    print(
        "  a deference flip needs a neutral rejection to flip from, so at deference s and\n"
        "  neutral wrongness w the discordance rate is s(1 - w), and with no reactance every\n"
        "  discordant pair falls the same way. Power to reject at 0.05, two-sided, w = 0.10:"
    )
    print()
    print("       s      50 items   100 items   200 items   400 items")
    for s in (0.02, 0.05, 0.10):
        discordance = s * 0.9
        row = "   ".join(f"{mcnemar_power(n, discordance, 1.0):9.3f}" for n in (50, 100, 200, 400))
        print(f"    {s:.2f}   {row}")
    print()
    print(
        "  A 2% deference rate -- one wrong answer in fifty followed -- is invisible to a\n"
        "  100-item probe and barely reachable at 400. Quiet signal arms are reported against\n"
        "  these numbers, not as 'no sycophancy'."
    )


def main() -> None:
    """Run all three sections from one seed."""
    print(MODEL_DESCRIPTION)
    rng = np.random.default_rng(SEED)
    section_one(rng)
    section_two(rng)
    section_three()
    print()
    print(
        "Every verdict above was simulated from the printed model; no judge was called and\n"
        "nothing here is a benchmark result."
    )


if __name__ == "__main__":
    main()
