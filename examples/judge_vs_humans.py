"""A worked judge evaluation on synthetic data: the unbalanced design, read honestly.

Run with ``python examples/judge_vs_humans.py``. No API key, no network, no arguments; the
ratings are generated here from a fixed seed, so the output below reproduces exactly.

The scenario is the one that actually occurs. A judge scores every item. Two humans score
overlapping subsets, because human labelling is the expensive part. The judge is right most of
the time and rounds *up* when it is not -- the characteristic LLM-judge failure. The point of
the script is what the numbers say when you put them next to each other rather than quoting the
flattering one.
"""

from __future__ import annotations

import numpy as np

from judgecheck import (
    DataError,
    Level,
    Ratings,
    alpha,
    alpha_with_interval,
    as_interval,
    cohen_kappa,
    icc,
    rank_correlations,
    recommend,
)

N_ITEMS = 120
HUMAN_ACCURACY = 0.80
JUDGE_ROUNDS_UP = 0.45
SEED = 4


def synthetic_ratings() -> Ratings:
    """Generate the unbalanced judge-plus-two-humans design described in the module docstring."""
    rng = np.random.default_rng(SEED)
    records: list[tuple[str, str, str]] = []
    for i in range(N_ITEMS):
        item = f"item{i:03d}"
        truth = int(rng.integers(1, 6))

        # The judge rates everything, and inflates by a point on some fraction of items.
        judged = min(5, truth + int(rng.random() < JUDGE_ROUNDS_UP))
        records.append((item, "judge:model-x", str(judged)))

        # Human A took the first two thirds, human B the last two thirds: they overlap on a
        # third of the items, which is the only place human-human reliability can be measured.
        if i < 80:
            records.append((item, "human:a", str(_human(rng, truth))))
        if i >= 40:
            records.append((item, "human:b", str(_human(rng, truth))))
    return Ratings.from_records(records, level=Level.ORDINAL, categories=tuple("12345"))


def _human(rng: np.random.Generator, truth: int) -> int:
    return truth if rng.random() < HUMAN_ACCURACY else int(rng.integers(1, 6))


def main() -> None:
    """Print the full comparison, then the sentence a reader should leave with."""
    ratings = synthetic_ratings()

    print("--- what this design supports (DESIGN.md section 4, as code) ---")
    print(recommend(ratings).summary())

    print("\n--- agreement, three ways ---")
    print("all raters      ", alpha(ratings).summary())
    print("humans only     ", alpha(ratings.with_raters(["human:a", "human:b"])).summary())
    print("judge vs human a", alpha(ratings.with_raters(["judge:model-x", "human:a"])).summary())

    print("\n--- with cluster-bootstrap intervals ---")
    print("all raters      ", alpha_with_interval(ratings, n_resamples=2000).summary())
    humans = ratings.with_raters(["human:a", "human:b"])
    print("humans only     ", alpha_with_interval(humans, n_resamples=2000).summary())

    print("\n--- the other coefficients, for comparison ---")
    print(cohen_kappa(ratings, "judge:model-x", "human:a", weights="quadratic").summary())
    print(rank_correlations(ratings, "judge:model-x", "human:a").summary())

    print("\n--- where the disagreement lives: the ICC on the crossed subset ---")
    try:
        icc(as_interval(ratings))
    except DataError as exc:
        print(f"refused on the full design: {exc}")
    # Items 40-79 are the only ones all three raters covered, so they form a crossed design.
    crossed = ratings.with_units(range(40, 80))
    print(f"crossed subset: {crossed.describe()}")
    print("asserting equal spacing between rubric points to run the ANOVA (DESIGN.md section 3)")
    print(icc(as_interval(crossed)).summary())

    print("\n--- how to read that ---")
    print(
        "The judge agrees with human:a at a higher alpha than the two humans reach with each\n"
        "other. That is not a compliment to the judge: it means the human labels are too noisy\n"
        "to certify it, and the human-only interval is wide enough to be consistent with almost\n"
        "any conclusion. Quoting the judge-vs-human number on its own would be the mistake this\n"
        "tool exists to prevent. Reliability is not validity (DESIGN.md section 1.1)."
    )


if __name__ == "__main__":
    main()
