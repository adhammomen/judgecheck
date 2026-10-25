"""Cohen's, weighted and Fleiss' kappa, against worked examples computed by hand in full.

Definitions: Cohen (1960) for the unweighted two-rater case, Cohen (1968) for the weighted
case, Fleiss (1971) for many raters. As with alpha, every expected value below is derived
inline in the test docstring, so the arithmetic rather than the citation is the ground truth
(``DESIGN.md`` section 9.2).

The last test in this file is the one that matters most: alpha at nominal level and Fleiss'
kappa must stand in the exact algebraic relation
``alpha = 1 - (N-1)/N * (1 - kappa_F)`` on balanced fully-crossed data. Two independently
written estimators satisfying an exact identity is a much stronger check than either matching
its own worked example.
"""

from __future__ import annotations

import numpy as np
import pytest

from judgecheck.agreement import alpha, cohen_kappa, fleiss_kappa
from judgecheck.data import DataError, Level, Ratings

# Two raters over ten units, nominal {a, b}.
#   r1  a a a a b b b b b b
#   r2  a a a b b b b b a a
COHEN_R1 = "aaaabbbbbb"
COHEN_R2 = "aaabbbbbaa"

# Two raters over six units, ordinal 1 < 2 < 3.
#   r1  1 1 2 2 3 3
#   r2  1 2 2 3 3 3
WEIGHTED_R1 = "112233"
WEIGHTED_R2 = "122333"

# Three raters, four units, nominal {a, b} -- the same EXAMPLE A used in test_alpha.py.
FLEISS_ROWS: dict[str, str] = {"r1": "aabb", "r2": "abba", "r3": "abbb"}


def pair(row_a: str, row_b: str, *, level: Level, categories: tuple[str, ...]) -> Ratings:
    """Build a two-rater dataset from two equal-length rows of single-character values."""
    records = [
        (f"u{index:02d}", rater, value)
        for rater, row in (("r1", row_a), ("r2", row_b))
        for index, value in enumerate(row)
        if value != "."
    ]
    return Ratings.from_records(records, level=level, categories=categories)


def fleiss_fixture() -> Ratings:
    records = [
        (f"u{index + 1}", rater, value)
        for rater, row in FLEISS_ROWS.items()
        for index, value in enumerate(row)
    ]
    return Ratings.from_records(records, level=Level.NOMINAL, categories=("a", "b"))


# ------------------------------------------------------------------ Cohen's kappa


def test_cohen_kappa_worked_example() -> None:
    """Cohen's kappa on the two-rater fixture = 0.40.

    Confusion matrix over the ten units (rows r1, columns r2):

                r2=a  r2=b
        r1=a       3     1
        r1=b       2     4

        p_o = (3 + 4) / 10 = 0.70

    Marginals: r1 gives a on 4/10 = 0.4 of units, b on 0.6.
               r2 gives a on 5/10 = 0.5 of units, b on 0.5.

        p_e = 0.4*0.5 + 0.6*0.5 = 0.20 + 0.30 = 0.50

        kappa = (0.70 - 0.50) / (1 - 0.50) = 0.20 / 0.50 = 0.40

    In the ``1 - D_o/D_e`` form this repo uses throughout: D_o = 1 - p_o = 0.30,
    D_e = 1 - p_e = 0.50, and 1 - 0.30/0.50 = 0.40.
    """
    result = cohen_kappa(pair(COHEN_R1, COHEN_R2, level=Level.NOMINAL, categories=("a", "b")))
    assert result.observed_disagreement == pytest.approx(0.30)
    assert result.expected_disagreement == pytest.approx(0.50)
    assert result.value == pytest.approx(0.40)
    assert result.n_units_used == 10
    assert result.raters == ("r1", "r2")


def test_cohen_kappa_uses_only_units_both_raters_saw() -> None:
    """Cohen's kappa has no definition for a unit only one rater judged; it is excluded.

    Dropping to the intersection is not a convenience -- it is the only thing the coefficient
    is defined over. What matters is that the count is reported, so a reader can see that a
    kappa quoted over 200 units was actually computed over 40.
    """
    ratings = pair("aaaabbbbbb..", "aaabbbbbaacc", level=Level.NOMINAL, categories=("a", "b", "c"))
    result = cohen_kappa(ratings)
    assert result.n_units_used == 10
    assert result.n_units_dropped == 2
    assert result.value == pytest.approx(0.40)


def test_cohen_kappa_collapses_under_skewed_marginals() -> None:
    """90% raw agreement, kappa exactly 0 -- Feinstein & Cicchetti's (1990) first paradox.

        r1  a a a a a a a a a b
        r2  a a a a a a a a a a

        p_o = 9/10 = 0.90
        marginals: r1 = (0.9, 0.1) ; r2 = (1.0, 0.0)
        p_e = 0.9*1.0 + 0.1*0.0 = 0.90

        kappa = (0.90 - 0.90) / (1 - 0.90) = 0

    The judge and the human agree on nine items in ten and the coefficient says they agree no
    better than chance. Both statements are true, and reporting only one of them is how judge
    evaluations mislead. This is the case ``DESIGN.md`` section 4 earmarks for Gwet's AC1.
    """
    ratings = pair("aaaaaaaaab", "aaaaaaaaaa", level=Level.NOMINAL, categories=("a", "b"))
    result = cohen_kappa(ratings)
    assert result.observed_disagreement == pytest.approx(0.10)
    assert result.expected_disagreement == pytest.approx(0.10)
    assert result.value == pytest.approx(0.0)


def test_cohen_kappa_is_undefined_when_both_raters_never_vary() -> None:
    """Both raters constant on the same category: chance agreement is total and kappa is 0/0."""
    result = cohen_kappa(pair("aaaaa", "aaaaa", level=Level.NOMINAL, categories=("a", "b")))
    assert np.isnan(result.value)
    assert result.undefined_reason is not None
    assert "single category" in result.undefined_reason


# ------------------------------------------------------------------ weighted kappa


def test_weighted_kappa_quadratic_worked_example() -> None:
    """Quadratically weighted kappa on the ordinal fixture = 0.75.

    Confusion matrix over the six units (rows r1, columns r2), as proportions of 6:

                 1     2     3
        1      1/6   1/6     0
        2        0   1/6   1/6
        3        0     0   2/6

    Quadratic disagreement weights with k = 3 categories, w_ij = (i-j)^2 / (k-1)^2:

        w_12 = w_21 = w_23 = w_32 = 1/4 ;  w_13 = w_31 = 1 ;  diagonal 0

        D_o = (1/4)(1/6) + (1/4)(1/6) = 1/12

    Marginals: r1 = (1/3, 1/3, 1/3) ; r2 = (1/6, 1/3, 1/2).

        D_e = (1/4)(1/3)(1/3)  [1,2]  = 1/36
            + (1)  (1/3)(1/2)  [1,3]  = 1/6
            + (1/4)(1/3)(1/6)  [2,1]  = 1/72
            + (1/4)(1/3)(1/2)  [2,3]  = 1/24
            + (1)  (1/3)(1/6)  [3,1]  = 1/18
            + (1/4)(1/3)(1/3)  [3,2]  = 1/36
            = (2 + 12 + 1 + 3 + 4 + 2)/72 = 24/72 = 1/3

        kappa_w = 1 - (1/12)/(1/3) = 1 - 1/4 = 0.75

    Well above the unweighted value on the same data, because both disagreements are between
    adjacent categories and quadratic weights charge those only a quarter of full disagreement.
    """
    ratings = pair(WEIGHTED_R1, WEIGHTED_R2, level=Level.ORDINAL, categories=("1", "2", "3"))
    result = cohen_kappa(ratings, weights="quadratic")
    assert result.observed_disagreement == pytest.approx(1 / 12)
    assert result.expected_disagreement == pytest.approx(1 / 3)
    assert result.value == pytest.approx(0.75)
    assert result.kind == "cohen(quadratic)"


def test_weighted_kappa_linear_worked_example() -> None:
    """Linearly weighted kappa on the same fixture = 0.625.

    Same confusion matrix; linear weights w_ij = |i-j| / (k-1), so w_12 = w_23 = 1/2 and
    w_13 = 1.

        D_o = (1/2)(1/6) + (1/2)(1/6) = 1/6

        D_e = (1/2)(1/3)(1/3)  [1,2]  = 1/18
            + (1)  (1/3)(1/2)  [1,3]  = 1/6
            + (1/2)(1/3)(1/6)  [2,1]  = 1/36
            + (1/2)(1/3)(1/2)  [2,3]  = 1/12
            + (1)  (1/3)(1/6)  [3,1]  = 1/18
            + (1/2)(1/3)(1/3)  [3,2]  = 1/18
            = (2 + 6 + 1 + 3 + 2 + 2)/36 = 16/36 = 4/9

        kappa_w = 1 - (1/6)/(4/9) = 1 - 3/8 = 0.625
    """
    ratings = pair(WEIGHTED_R1, WEIGHTED_R2, level=Level.ORDINAL, categories=("1", "2", "3"))
    result = cohen_kappa(ratings, weights="linear")
    assert result.observed_disagreement == pytest.approx(1 / 6)
    assert result.expected_disagreement == pytest.approx(4 / 9)
    assert result.value == pytest.approx(0.625)


def test_weighted_kappa_refuses_nominal_data() -> None:
    with pytest.raises(DataError, match="needs ordinal data"):
        cohen_kappa(
            pair(COHEN_R1, COHEN_R2, level=Level.NOMINAL, categories=("a", "b")),
            weights="quadratic",
        )


def test_cohen_kappa_refuses_numeric_data() -> None:
    records = [(f"u{u}", f"r{r}", float(u + r)) for u in range(4) for r in range(2)]
    with pytest.raises(DataError, match="categorical data"):
        cohen_kappa(Ratings.from_records(records, level=Level.INTERVAL))


def test_cohen_kappa_requires_two_named_raters_when_ambiguous() -> None:
    ratings = fleiss_fixture()
    with pytest.raises(DataError, match="3 raters"):
        cohen_kappa(ratings)
    assert cohen_kappa(ratings, "r1", "r2").raters == ("r1", "r2")


# ------------------------------------------------------------------ Fleiss' kappa


def test_fleiss_kappa_worked_example() -> None:
    """Fleiss' kappa on the three-rater fixture = 11/35 = 0.314285...

    Category counts per unit (m = 3 raters, N = 4 units):

        u1: a=3, b=0 -> P_1 = (3^2 + 0^2 - 3) / (3*2) = 6/6 = 1
        u2: a=1, b=2 -> P_2 = (1 + 4 - 3) / 6        = 2/6 = 1/3
        u3: a=0, b=3 -> P_3 = 1
        u4: a=1, b=2 -> P_4 = 1/3

        P_bar = (1 + 1/3 + 1 + 1/3) / 4 = (8/3)/4 = 2/3

    Pooled marginals over all 12 ratings: p_a = 5/12, p_b = 7/12.

        P_e = (5/12)^2 + (7/12)^2 = (25 + 49)/144 = 74/144 = 37/72

        kappa = (2/3 - 37/72) / (1 - 37/72) = (11/72) / (35/72) = 11/35
    """
    result = fleiss_kappa(fleiss_fixture())
    assert result.observed_disagreement == pytest.approx(1 / 3)
    assert result.expected_disagreement == pytest.approx(35 / 72)
    assert result.value == pytest.approx(11 / 35)
    assert result.n_units_used == 4


def test_fleiss_kappa_refuses_unbalanced_designs() -> None:
    """The normal judge-evaluation shape is exactly the shape Fleiss cannot handle.

    A judge rates every item and humans rate a subset. Rather than silently rectangularising
    that -- which would change the question being answered -- this refuses and names alpha.
    """
    records = [
        *[(f"u{u}", "judge", "a") for u in range(6)],
        *[(f"u{u}", "human", "b") for u in range(3)],
    ]
    ratings = Ratings.from_records(records, level=Level.NOMINAL, categories=("a", "b"))
    with pytest.raises(DataError, match="Krippendorff's alpha"):
        fleiss_kappa(ratings)


# ------------------------------------------------------------------ the cross-estimator identity


def test_alpha_nominal_and_fleiss_kappa_satisfy_their_exact_identity() -> None:
    """alpha_nominal = 1 - (N-1)/N * (1 - kappa_F) on balanced fully-crossed nominal data.

    Both coefficients compare the same observed disagreement against the same chance model
    built from pooled marginals; they differ only in that alpha applies a small-sample
    correction, dividing expected disagreement by (N-1)/N where N is the **number of ratings**.

    On the three-rater fixture, N = 12:

        kappa_F = 11/35
        1 - (11/12) * (1 - 11/35) = 1 - (11/12)(24/35) = 1 - 22/35 = 13/35 = alpha_nominal

    which is the value the alpha worked example derives independently. Two estimators written
    from different definitions landing on an exact rational identity is the strongest evidence
    in this test suite that neither is subtly wrong.
    """
    for rows in (FLEISS_ROWS, {"r1": "abab", "r2": "aabb", "r3": "abba", "r4": "bbaa"}):
        records = [
            (f"u{index + 1}", rater, value)
            for rater, row in rows.items()
            for index, value in enumerate(row)
        ]
        ratings = Ratings.from_records(records, level=Level.NOMINAL, categories=("a", "b"))
        n_ratings = ratings.n_observations
        expected = 1.0 - (n_ratings - 1) / n_ratings * (1.0 - fleiss_kappa(ratings).value)
        assert alpha(ratings).value == pytest.approx(expected, abs=1e-12)


def test_unweighted_summaries_print_p_o_and_p_e() -> None:
    """Unweighted kappa summaries show the p_o and p_e the decision table promises.

    The table says they are reported beside kappa, "which is why they are reported with it";
    the summary once printed neither.

    Same fixture as the paradox test: p_o = 0.90, p_e = 0.90, kappa = 0.
    """
    ratings = pair("aaaaaaaaab", "aaaaaaaaaa", level=Level.NOMINAL, categories=("a", "b"))
    text = cohen_kappa(ratings).summary()
    assert "p_o=0.9," in text and "p_e=0.9]" in text
    fleiss = fleiss_kappa(ratings).summary()
    assert "p_o=" in fleiss and "p_e=" in fleiss
