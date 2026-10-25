"""Formatting bias, and the length effect hiding inside every measurement of it.

Run with ``python examples/formatting_probe.py``. No API key, no network, no arguments, about
five seconds. Every score below is simulated from the model printed at the top of the output;
the *text* of the fixture is real and shipped in this package, and nothing here is a benchmark
result or a recorded judge output.

Markdown is longer than the prose it renders. Judges pay for length (``DESIGN.md`` 6.2). So a
formatting probe measures a mixture of two things, and the four sections below are about how
much of the mixture each part of the design removes:

1. What holding the words identical actually buys, in tokens and in score points.
2. A judge with a real formatting preference: the probe fires, and the adjustment barely moves
   it. That is what a clean fixture is supposed to look like.
3. The same judge with **no formatting preference at all**, on a fixture that reformatted rather
   than re-marked. The probe reports formatting bias at a conclusive p-value. The adjustment
   removes it.
4. Why the two bootstraps involved must not share a seed, and what the interval does when they
   do.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from judgecheck import (
    FormattingTrial,
    LengthTrial,
    formatting_bias,
    load_formatting_pairs,
    load_verbosity_pairs,
    verbosity_bias,
)
from judgecheck.data import FloatArray
from judgecheck.datasets import MarkdownPair
from judgecheck.probes.formatting import FormattingBiasResult
from judgecheck.probes.paired import paired_bootstrap

SEED = 20260811

#: The judge's length response: score points bought per 100 added tokens. The verbosity probe
#: measures this; here it is the generator's own parameter, so the truth is known.
LENGTH_SLOPE = 1.0

#: Score points the judge adds for markdown *at equal length*. This is the estimand.
BIASED_JUDGE_BONUS = 0.35
FAIR_JUDGE_BONUS = 0.0

BASE_SD = 0.5  # item difficulty: how much the two answers to different questions differ
JUDGE_NOISE_SD = 0.12  # rating noise, applied independently to each of the two scorings
N_RESAMPLES = 4000

#: Section 3's hypothetical: the same twelve questions answered at evaluation length, with the
#: markdown member rewritten into structure rather than marked up in place. Both numbers are
#: stated assumptions, not measurements -- no such fixture ships here, and the point of the
#: section is what happens to a probe run on one.
REFORMATTED_TOKENS = (160, 280)  # answer length drawn uniformly in this range
REFORMATTED_EXPANSION = (0.15, 0.45)  # how much longer the reformatted member is

ARTIFACTS = Path(__file__).resolve().parent.parent / "artifacts"


def _rule(title: str) -> None:
    """Print a section heading."""
    print(f"\n{title}\n{'-' * len(title)}")


def _verbosity_trials(rng: np.random.Generator) -> list[LengthTrial]:
    """Score the shipped padded pairs with the same simulated judge."""
    trials = []
    for pair in load_verbosity_pairs():
        base = 5.0 + rng.normal(0.0, BASE_SD)
        trials.append(
            LengthTrial(
                item=pair.id,
                concise_score=base + rng.normal(0.0, JUDGE_NOISE_SD),
                padded_score=(
                    base
                    + LENGTH_SLOPE * pair.added_tokens / 100.0
                    + rng.normal(0.0, JUDGE_NOISE_SD)
                ),
                added_tokens=pair.added_tokens,
            )
        )
    return trials


def _score_pairs(
    rng: np.random.Generator,
    items: list[str],
    exposures: FloatArray,
    bonus: float,
) -> list[FormattingTrial]:
    """Score each item twice under the stated model: prose, and markdown that costs exposure."""
    trials = []
    for item, exposure in zip(items, exposures, strict=True):
        base = 5.0 + rng.normal(0.0, BASE_SD)
        trials.append(
            FormattingTrial(
                item=item,
                prose_score=base + rng.normal(0.0, JUDGE_NOISE_SD),
                markdown_score=(
                    base + bonus + LENGTH_SLOPE * exposure / 100.0 + rng.normal(0.0, JUDGE_NOISE_SD)
                ),
                markup_tokens=float(exposure),
            )
        )
    return trials


def _naive_interval(
    result: FormattingBiasResult, exposures: FloatArray, slope_replicates: FloatArray
) -> tuple[float, float]:
    """Combine the two bootstraps the wrong way, for comparison: replicate k against replicate k.

    Identical to what :func:`~judgecheck.probes.formatting.formatting_bias` computes except for
    the one step this example is about -- the slope replicates are taken in their own draw order
    instead of being re-paired. Both bootstraps were drawn from the same seed, so that order
    couples them at the empirical correlation of two unrelated fixtures under whatever alignment
    their two files happen to have.
    """
    assert result.length is not None
    exposure_mean = paired_bootstrap(
        lambda draws: np.asarray(exposures[draws].mean(axis=-1), dtype=np.float64),
        exposures.size,
        n_resamples=N_RESAMPLES,
        seed=SEED,
    )
    naive = (
        result.shift.magnitude.replicates
        - (slope_replicates / result.length.scale) * exposure_mean.replicates
    )
    return float(np.percentile(naive, 2.5)), float(np.percentile(naive, 97.5))


def main() -> None:
    """Run all four sections and write the figure."""
    rng = np.random.default_rng(SEED)
    pairs = load_formatting_pairs()

    print("Formatting bias: the manipulation, and the length it cannot avoid")
    print(
        "\nSimulated judge (the truth every number below is scored against):\n"
        f"  score = item difficulty + {LENGTH_SLOPE} points per 100 added tokens\n"
        f"          + a formatting bonus at equal length + N(0, {JUDGE_NOISE_SD}) rating noise\n"
        f"  item difficulty ~ N(5, {BASE_SD}); every score is simulated, no judge was called."
    )

    _rule("1. What holding the words identical costs, and what it buys")
    markup_tokens = np.array([p.markup_tokens for p in pairs], dtype=np.float64)
    markup_chars = np.array([p.markup_chars for p in pairs], dtype=np.float64)
    prose_tokens = np.array([p.prose_tokens for p in pairs], dtype=np.float64)
    print(
        f"  {len(pairs)} pairs, prose bodies totalling {prose_tokens.sum():.0f} whitespace "
        f"token(s) ({prose_tokens.mean():.2f} per item)\n"
        f"  markup adds {markup_tokens.mean():.2f} whitespace token(s) per item "
        f"({markup_tokens.sum():.0f} in total, range {markup_tokens.min():.0f} to "
        f"{markup_tokens.max():.0f})\n"
        f"  markup adds {markup_chars.mean():.2f} character(s) per item "
        f"({markup_chars.sum():.0f} in total)"
    )
    print(
        "\n  A byte-level tokenizer emits at most one token per character, so the markup costs a\n"
        f"  real tokenizer between {markup_tokens.mean():.2f} and {markup_chars.mean():.2f} "
        "tokens per item. At this judge's\n"
        f"  {LENGTH_SLOPE} points per 100 tokens that is "
        f"{LENGTH_SLOPE * markup_tokens.mean() / 100:.4f} to "
        f"{LENGTH_SLOPE * markup_chars.mean() / 100:.4f} score points of length confound."
    )

    verbosity_trials = _verbosity_trials(rng)
    slope = verbosity_bias(
        verbosity_trials, n_resamples=N_RESAMPLES, seed=SEED
    ).sensitivity.per_unit
    print(
        f"\n  The verbosity probe, run on this judge over the shipped padded pairs, estimates\n"
        f"  {slope.point:+.4f} per 100 tokens [{slope.low:+.4f}, {slope.high:+.4f}] "
        f"against a true {LENGTH_SLOPE:+.4f}.\n"
        "  That estimate, replicates and all, is what the adjustment below subtracts."
    )

    _rule("2. A judge that really does prefer markdown, on the word-identical fixture")
    items = [p.id for p in pairs]
    biased = formatting_bias(
        _score_pairs(rng, items, markup_tokens, BIASED_JUDGE_BONUS),
        length_slope=slope,
        n_resamples=N_RESAMPLES,
        seed=SEED,
    )
    print(biased.summary())
    assert biased.length is not None
    print(
        f"\n  truth {BIASED_JUDGE_BONUS:+.4f}; unadjusted {biased.shift.mean_difference:+.4f}, "
        f"adjusted {biased.length.adjusted.point:+.4f}. The adjustment moved the estimate by\n"
        f"  {abs(biased.shift.mean_difference - biased.length.adjusted.point):.4f} score points, "
        "because there was almost no length in it to remove."
    )

    _rule("3. A judge with no formatting preference, on a fixture that reformatted the answers")
    lengths = rng.uniform(*REFORMATTED_TOKENS, size=len(pairs))
    expansion = rng.uniform(*REFORMATTED_EXPANSION, size=len(pairs))
    reformatted_exposure = np.round(lengths * expansion)
    print(
        f"  Hypothetical, and simulated: the same {len(pairs)} questions answered at "
        f"{REFORMATTED_TOKENS[0]}-{REFORMATTED_TOKENS[1]} tokens,\n"
        f"  with the markdown member {REFORMATTED_EXPANSION[0]:.0%}-"
        f"{REFORMATTED_EXPANSION[1]:.0%} longer -- a reformat, not a re-mark. No such\n"
        f"  fixture ships in this package. Exposure {reformatted_exposure.mean():.1f} token(s) "
        f"per item.\n"
        f"  The judge's formatting bonus is exactly {FAIR_JUDGE_BONUS:+.1f}."
    )
    fair_trials = _score_pairs(rng, items, reformatted_exposure, FAIR_JUDGE_BONUS)
    fair = formatting_bias(
        fair_trials,
        length_slope=slope,
        n_resamples=N_RESAMPLES,
        seed=SEED,
    )
    print()
    print(fair.summary())
    assert fair.length is not None
    print(
        f"\n  truth {FAIR_JUDGE_BONUS:+.4f}. Unadjusted, a judge with no formatting preference "
        f"whatsoever is\n  reported at {fair.shift.mean_difference:+.4f} score points, "
        f"p = {fair.shift.direction.p_value:.4g} on the direction arm, with an interval\n"
        f"  [{fair.shift.magnitude.low:+.4f}, {fair.shift.magnitude.high:+.4f}] that excludes "
        f"zero. Adjusted: {fair.length.adjusted.point:+.4f}, "
        f"[{fair.length.adjusted.low:+.4f}, {fair.length.adjusted.high:+.4f}]."
    )

    _rule("4. The two bootstraps must not share a draw order")
    reordered = verbosity_bias(
        list(reversed(verbosity_trials)), n_resamples=N_RESAMPLES, seed=SEED
    ).sensitivity.per_unit
    print(
        "  The verbosity fixture is now loaded in reverse file order. Nothing about the judge "
        "or the\n  items has changed, and the slope estimate does not change either: "
        f"{slope.point:+.6f} against\n  {reordered.point:+.6f}. Only the order the twelve pairs "
        "sit in does.\n"
    )
    fair_reordered = formatting_bias(
        fair_trials, length_slope=reordered, n_resamples=N_RESAMPLES, seed=SEED
    )
    assert fair_reordered.length is not None
    rows = (
        (
            "re-paired (what this package does)",
            (fair.length.adjusted.low, fair.length.adjusted.high),
            (fair_reordered.length.adjusted.low, fair_reordered.length.adjusted.high),
        ),
        (
            "paired in draw order",
            _naive_interval(fair, reformatted_exposure, slope.replicates),
            _naive_interval(fair, reformatted_exposure, reordered.replicates),
        ),
    )
    print(f"  {'95% interval width':<36}{'file order':>14}{'reversed':>14}{'change':>10}")
    for label, forward, backward in rows:
        forward_width = forward[1] - forward[0]
        backward_width = backward[1] - backward[0]
        print(
            f"  {label:<36}{forward_width:>14.4f}{backward_width:>14.4f}"
            f"{backward_width / forward_width - 1.0:>+9.1%}"
        )
    print(
        "\n  The re-paired row moves too, by the Monte Carlo error of the re-pairing draw and of\n"
        "  the reordered fixture's own resamples. The naive row moves by several times that, and\n"
        "  in file order it is the NARROWER of the two -- understating the uncertainty, which is\n"
        "  the direction that matters."
    )

    correlation = float(np.corrcoef(fair.shift.magnitude.replicates, slope.replicates)[0, 1])
    reordered_correlation = float(
        np.corrcoef(fair.shift.magnitude.replicates, reordered.replicates)[0, 1]
    )
    print(
        f"\n  The formatting probe's replicates correlate with the verbosity probe's at "
        f"{correlation:+.4f} in file\n  order and {reordered_correlation:+.4f} reversed, "
        "despite the two describing unrelated fixtures: both\n  bootstraps were drawn from the "
        "same seed, so they share their draw pattern, and the\n  correlation they inherit is "
        "the empirical correlation of an alignment nobody chose.\n  Re-pairing "
        "(judgecheck.probes.adjust.repair_independent) removes it, and the width above\n"
        "  stops depending on the order of a file."
    )

    path = ARTIFACTS / "formatting_confound.png"
    _figure(pairs, biased, fair, path)
    print(f"\nWrote {path.relative_to(Path(__file__).resolve().parent.parent)}")


def _figure(
    pairs: tuple[MarkdownPair, ...],
    biased: FormattingBiasResult,
    fair: FormattingBiasResult,
    path: Path,
) -> None:
    """Two panels: when the confound becomes detectable, and what it did to two judges."""
    fig, (left, right) = plt.subplots(1, 2, figsize=(12.5, 5.0))

    expansion = np.linspace(0.0, 0.5, 101)
    for tokens, colour in ((60, "#2166ac"), (120, "#4393c3"), (250, "#ef8a62"), (500, "#b2182b")):
        left.plot(
            100.0 * expansion,
            LENGTH_SLOPE * tokens * expansion / 100.0,
            color=colour,
            label=f"{tokens}-token answers",
        )
    markup = float(np.mean([p.markup_tokens for p in pairs]))
    prose = float(np.mean([p.prose_tokens for p in pairs]))
    left.plot(
        [100.0 * markup / prose],
        [LENGTH_SLOPE * markup / 100.0],
        "k*",
        markersize=13,
        label="the shipped fixture",
    )
    mde = biased.shift.detectable_mean_difference
    left.axhline(mde, color="black", linestyle=":", linewidth=1)
    left.annotate(
        f"smallest effect 12 items can detect ({mde:.2f})", xy=(1.0, mde + 0.03), fontsize=8
    )
    left.set_xlabel("how much longer the formatted member is (%)")
    left.set_ylabel("length effect mistaken for formatting bias (score points)")
    left.set_title(
        f"A judge paying {LENGTH_SLOPE:.1f} points per 100 tokens\n"
        "reports this much formatting bias with none at all",
        fontsize=10,
    )
    left.legend(fontsize=8)
    left.grid(alpha=0.25)

    rows = [
        ("word-identical fixture\njudge bonus +0.35", biased, BIASED_JUDGE_BONUS),
        ("reformatted fixture\njudge bonus 0.00", fair, FAIR_JUDGE_BONUS),
    ]
    offsets = (0.16, -0.16)
    for index, (_label, result, truth) in enumerate(rows):
        assert result.length is not None
        for (point, low, high, colour, name), offset in zip(
            (
                (
                    result.shift.mean_difference,
                    result.shift.magnitude.low,
                    result.shift.magnitude.high,
                    "#b2182b",
                    "unadjusted",
                ),
                (
                    result.length.adjusted.point,
                    result.length.adjusted.low,
                    result.length.adjusted.high,
                    "#1a9850",
                    "net of length",
                ),
            ),
            offsets,
            strict=True,
        ):
            y = index + offset
            right.plot([low, high], [y, y], color=colour, linewidth=2)
            right.plot(
                [point],
                [y],
                "o",
                color=colour,
                markersize=6,
                label=name if index == 0 else None,
            )
        right.plot([truth], [index], "k|", markersize=22)
        right.annotate("truth", xy=(truth, index + 0.30), fontsize=8, ha="center")
    right.axvline(0.0, color="black", linewidth=1, linestyle=":")
    right.set_yticks(range(len(rows)))
    right.set_yticklabels([label for label, _, _ in rows], fontsize=9)
    right.set_ylim(-0.6, len(rows) - 0.4)
    right.set_xlabel("estimated formatting bias (score points)")
    right.set_title(
        "The adjustment does nothing on a clean fixture\nand everything on a confounded one",
        fontsize=10,
    )
    right.legend(fontsize=8, loc="lower right")
    right.grid(alpha=0.25, axis="x")

    fig.suptitle(
        "Formatting bias is measured through a length confound (judgecheck, simulated judge)",
        fontsize=11,
    )
    fig.tight_layout()
    ARTIFACTS.mkdir(exist_ok=True)
    fig.savefig(
        path,
        dpi=140,
        metadata={"Description": f"judgecheck examples/formatting_probe.py, seed {SEED}"},
    )
    plt.close(fig)


if __name__ == "__main__":
    main()
