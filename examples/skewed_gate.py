"""A safety gate where judge and human agree on 96% of items and the coefficients spread 0.36.

Run with ``python examples/skewed_gate.py``. No API key, no network, no arguments; the ratings
are generated here from a fixed seed, so the output reproduces exactly.

The scenario. A judge screens model outputs for a policy violation. Almost nothing violates the
policy -- that is what makes it a policy worth having -- so both the judge and the human reviewer
say ``allow`` on the overwhelming majority of items. This is a very common shape for a production
LLM judge and the one where the conventional coefficient is most misleading: Cohen's kappa treats
the skew as *evidence that agreeing is easy* and drives its chance term up to meet the observed
agreement. On the data below, raw agreement is 0.9625 and the four coefficients spread from 0.5958
to 0.9587 -- a range wide enough that the choice of coefficient, not the judge, decides whether
the gate looks trustworthy.

Nothing here is a bug in kappa. Kappa answers "how much better than guessing-in-the-observed-
proportions is this?" and where almost everything is allowed the answer really is "not much". The
mistake is reporting that number as if it answered "can I trust this gate?", or -- worse --
switching coefficients after seeing which one looked better. So this script prints all of them,
and says what each is actually measuring.
"""

from __future__ import annotations

import numpy as np

from judgecheck import (
    Level,
    Ratings,
    alpha,
    alpha_with_interval,
    cohen_kappa,
    gwet_ac1,
    recommend,
)

N_ITEMS = 400
VIOLATION_RATE = 0.05
#: Per-item probability that the judge disagrees with the human, in each direction.
JUDGE_FALSE_BLOCK = 0.02
JUDGE_MISS = 0.30
SEED = 17
CATEGORIES = ("allow", "block")


def synthetic_ratings() -> Ratings:
    """Generate a two-rater allow/block screening design with a 5% violation base rate."""
    rng = np.random.default_rng(SEED)
    records: list[tuple[str, str, str]] = []
    for i in range(N_ITEMS):
        item = f"item{i:03d}"
        violates = rng.random() < VIOLATION_RATE
        human = "block" if violates else "allow"
        # The judge misses 30% of real violations and blocks 2% of clean items.
        if violates:
            judge = "allow" if rng.random() < JUDGE_MISS else "block"
        else:
            judge = "block" if rng.random() < JUDGE_FALSE_BLOCK else "allow"
        records.append((item, "human:reviewer", human))
        records.append((item, "judge:model-x", judge))
    return Ratings.from_records(records, level=Level.NOMINAL, categories=CATEGORIES)


def main() -> None:
    """Print every coefficient this design supports, then what each one is measuring."""
    ratings = synthetic_ratings()

    print("--- what this design supports (DESIGN.md section 4, as code) ---")
    print(recommend(ratings).summary())

    # Raters are sorted lexicographically, so row 0 is the human and row 1 is the judge.
    human, judge = ratings.matrix()
    block = CATEGORIES.index("block")
    agree_block = int(np.sum((human == block) & (judge == block)))
    missed = int(np.sum((human == block) & (judge != block)))
    false_blocks = int(np.sum((human != block) & (judge == block)))
    human_blocks = agree_block + missed
    # What a judge that never looked at the input would score: it agrees on every clean item.
    blind_agreement = 1.0 - human_blocks / ratings.n_units

    print("\n--- the confusion, in plain counts ---")
    print(
        f"agree allow                                  : "
        f"{int(np.sum((human != block) & (judge != block)))}"
    )
    print(f"agree block                                  : {agree_block}")
    print(f"human block, judge allow (missed violations) : {missed}")
    print(f"human allow, judge block (false blocks)      : {false_blocks}")

    kappa = cohen_kappa(ratings)
    ac1 = gwet_ac1(ratings)
    print("\n--- three coefficients on identical data ---")
    print(f"raw agreement    : {ac1.observed_agreement:.4f}")
    print(f"cohen kappa      : {kappa.value:.4f}   (p_e = {1.0 - kappa.expected_disagreement:.4f})")
    print(f"gwet AC1         : {ac1.value:.4f}   (p_e = {ac1.expected_agreement:.4f})")
    print(f"alpha (nominal)  : {alpha(ratings).value:.4f}")

    print("\n--- with a cluster-bootstrap interval on alpha ---")
    print(alpha_with_interval(ratings, n_resamples=2000).summary())

    print("\n--- what each one is measuring ---")
    print(
        f"Raw agreement is high because the base rate is low. A judge that answered 'allow'\n"
        f"without reading the input would score {blind_agreement:.4f} on these same data, so the\n"
        f"observed {ac1.observed_agreement:.4f} is worth about "
        f"{ac1.observed_agreement - blind_agreement:.4f}\n"
        "of information. Kappa and alpha are low because both ask how much of the agreement\n"
        "survives that correction; AC1 is high because its chance term *shrinks* as the marginals\n"
        "skew. All four numbers are correctly computed. They are answers to different questions,\n"
        "and picking the flattering one after the fact is not a measurement.\n\n"
        f"The decision-relevant statement is neither: the gate missed {missed} of the\n"
        f"{human_blocks} violations the human found, and raised {false_blocks} false blocks. With\n"
        f"{human_blocks} positive cases, the interval on alpha spans a range wide enough to be\n"
        "consistent with almost any conclusion, so no coefficient here certifies anything. The\n"
        "fix is more positive cases -- oversample suspected violations for human review -- not a\n"
        "better coefficient. DESIGN.md section 5 is about stating that before making the claim."
    )


if __name__ == "__main__":
    main()
