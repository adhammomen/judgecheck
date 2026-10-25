"""Krippendorff's alpha, checked against worked examples computed by hand in full.

Per ``DESIGN.md`` section 9.2 every expected value below is derived **inline in the test's own
docstring** -- coincidence matrix, marginals, difference function, ``D_o``, ``D_e``, the
division. The estimator is Krippendorff (2004) ch. 11 / Krippendorff (2011); the arithmetic
here is the ground truth, so a reader can verify each number without owning the source and
without trusting this file's citation.

The examples are deliberately tiny -- four units, two or three raters -- because an example
that cannot be checked by hand cannot serve as a check.
"""

from __future__ import annotations

import numpy as np
import pytest

from judgecheck.agreement import alpha, coincidence_matrix, difference_matrix
from judgecheck.data import DataError, FloatArray, Level, Ratings

# ------------------------------------------------------------------ fixtures

# EXAMPLE A -- three raters, four units, two nominal categories, fully crossed.
#         u1  u2  u3  u4
#   r1     a   a   b   b
#   r2     a   b   b   a
#   r3     a   b   b   b
EXAMPLE_A: dict[str, str] = {
    "r1": "aabb",
    "r2": "abba",
    "r3": "abbb",
}

# EXAMPLE B -- two raters, four units, ordered values 1..3, fully crossed.
#         u1  u2  u3  u4
#   r1     1   2   3   3
#   r2     1   2   2   3
EXAMPLE_B: dict[str, str] = {
    "r1": "1233",
    "r2": "1223",
}

# EXAMPLE C -- unbalanced, with a missing observation and a singly-rated unit.
#         u1  u2  u3  u4
#   r1     a   a   b   .
#   r2     a   b   .   .
#   r3     .   b   b   a
EXAMPLE_C: dict[str, str] = {
    "r1": "aab.",
    "r2": "ab..",
    "r3": ".bba",
}


def build(rows: dict[str, str], *, level: Level, categories: tuple[str, ...] | None) -> Ratings:
    """Build a dataset from the compact row notation above; '.' means no observation."""
    records = [
        (f"u{index + 1}", rater, float(value) if categories is None else value)
        for rater, row in rows.items()
        for index, value in enumerate(row)
        if value != "."
    ]
    return Ratings.from_records(records, level=level, categories=categories)


def example_a() -> Ratings:
    return build(EXAMPLE_A, level=Level.NOMINAL, categories=("a", "b"))


def example_b(level: Level) -> Ratings:
    if level.is_categorical:
        return build(EXAMPLE_B, level=level, categories=("1", "2", "3"))
    return build(EXAMPLE_B, level=level, categories=None)


def example_c() -> Ratings:
    return build(EXAMPLE_C, level=Level.NOMINAL, categories=("a", "b"))


# ------------------------------------------------------------------ coincidence matrix


def test_coincidence_matrix_example_a() -> None:
    """Coincidence matrix of EXAMPLE A, unit by unit.

    Each unit contributes its ordered pairs of ratings divided by ``m_u - 1``; here every unit
    has ``m_u = 3`` so every contribution is halved.

        u1 = (a,a,a): n_a=3      -> o_aa += (3*3 - 3)/2 = 3
        u2 = (a,b,b): n_a=1,n_b=2 -> o_aa += (1*1 - 1)/2 = 0
                                     o_bb += (2*2 - 2)/2 = 1
                                     o_ab += (1*2)/2 = 1 ;  o_ba += 1
        u3 = (b,b,b): n_b=3      -> o_bb += (3*3 - 3)/2 = 3
        u4 = (b,a,b): n_a=1,n_b=2 -> o_bb += 1 ; o_ab += 1 ; o_ba += 1

        o = [[3, 2],
             [2, 5]]

    Marginals n_a = 3 + 2 = 5, n_b = 2 + 5 = 7, total n = 12 -- which is exactly the 12 ratings
    that live in pairable units, as it must be.
    """
    o, grid = coincidence_matrix(example_a())
    assert np.allclose(o, [[3.0, 2.0], [2.0, 5.0]])
    assert np.allclose(grid, [0.0, 1.0])
    assert np.allclose(o.sum(axis=1), [5.0, 7.0])
    assert o.sum() == pytest.approx(12.0)


def test_coincidence_matrix_drops_singly_rated_units() -> None:
    """EXAMPLE C: unit u4 carries one rating, so it forms no pair and contributes nothing.

        u1 = (a,a),   m=2 -> o_aa += (2*2 - 2)/1 = 2
        u2 = (a,b,b), m=3 -> o_bb += (2*2 - 2)/2 = 1 ; o_ab += (1*2)/2 = 1 ; o_ba += 1
        u3 = (b,b),   m=2 -> o_bb += 2
        u4 = (a),     m=1 -> dropped

        o = [[2, 1],
             [1, 3]]

    Total 7 = the seven ratings in u1..u3; the eighth rating (u4) is excluded and counted.
    """
    o, _ = coincidence_matrix(example_c())
    assert np.allclose(o, [[2.0, 1.0], [1.0, 3.0]])
    assert o.sum() == pytest.approx(7.0)


# ------------------------------------------------------------------ the four levels


def test_alpha_nominal_example_a() -> None:
    """alpha_nominal on EXAMPLE A = 13/35 = 0.371428...

    From the coincidence matrix o = [[3,2],[2,5]] with n_a=5, n_b=7, n=12 and the nominal
    difference function (delta^2 = 0 on the diagonal, 1 off it):

        D_o = (o_ab + o_ba) / n            = (2 + 2) / 12       = 1/3
        D_e = (n_a*n_b + n_b*n_a) / (n(n-1)) = (35 + 35) / 132  = 35/66

        alpha = 1 - (1/3) / (35/66) = 1 - 66/105 = 1 - 22/35 = 13/35
    """
    result = alpha(example_a())
    assert result.observed_disagreement == pytest.approx(1 / 3)
    assert result.expected_disagreement == pytest.approx(35 / 66)
    assert result.value == pytest.approx(13 / 35)
    assert result.n_units_used == 4
    assert result.n_units_dropped == 0
    assert result.n_pairable_observations == 12


def test_alpha_ordinal_example_b() -> None:
    """alpha_ordinal on EXAMPLE B = 0.79 exactly.

    Two raters, so each unit's pairs are divided by 1:

        u1 = (1,1) -> o_11 += 2
        u2 = (2,2) -> o_22 += 2
        u3 = (3,2) -> o_23 += 1 ; o_32 += 1
        u4 = (3,3) -> o_33 += 2

    Marginals n_1 = 2, n_2 = 3, n_3 = 3, total n = 8.

    The ordinal metric measures the mass lying between two categories:
    ``delta^2(c,k) = (sum_{g=c..k} n_g - (n_c + n_k)/2)^2``

        delta^2(1,2) = (2+3 - (2+3)/2)^2     = (5 - 2.5)^2 = 6.25
        delta^2(1,3) = (2+3+3 - (2+3)/2)^2   = (8 - 2.5)^2 = 30.25
        delta^2(2,3) = (3+3 - (3+3)/2)^2     = (6 - 3)^2   = 9

        D_o = (1*9 + 1*9) / 8 = 2.25
        D_e = 2*(n_1 n_2 * 6.25 + n_1 n_3 * 30.25 + n_2 n_3 * 9) / (8*7)
            = 2*(6*6.25 + 6*30.25 + 9*9) / 56
            = 2*(37.5 + 181.5 + 81) / 56 = 600/56 = 75/7

        alpha = 1 - 2.25 / (75/7) = 1 - 15.75/75 = 1 - 0.21 = 0.79
    """
    result = alpha(example_b(Level.ORDINAL))
    assert result.observed_disagreement == pytest.approx(2.25)
    assert result.expected_disagreement == pytest.approx(75 / 7)
    assert result.value == pytest.approx(0.79)


def test_alpha_interval_example_b() -> None:
    """alpha_interval on EXAMPLE B = 32/39 = 0.820512...

    Same coincidence matrix (n_1=2, n_2=3, n_3=3, n=8) with delta^2 = (c - k)^2 over the actual
    values 1, 2, 3:

        D_o = (1*1 + 1*1) / 8 = 0.25
        D_e = 2*(n_1 n_2 * 1 + n_1 n_3 * 4 + n_2 n_3 * 1) / 56
            = 2*(6 + 24 + 9) / 56 = 78/56 = 39/28

        alpha = 1 - 0.25 / (39/28) = 1 - 7/39 = 32/39

    Higher than the ordinal 0.79 on identical data: the one disagreement is between adjacent
    values, and interval treats adjacency as a small distance while ordinal weighs it by how
    much of the rating mass sits between the two categories.
    """
    result = alpha(example_b(Level.INTERVAL))
    assert result.observed_disagreement == pytest.approx(0.25)
    assert result.expected_disagreement == pytest.approx(39 / 28)
    assert result.value == pytest.approx(32 / 39)


def test_alpha_ratio_example_b() -> None:
    """alpha_ratio on EXAMPLE B = 337/379 = 0.889182...

    delta^2 = ((c - k) / (c + k))^2, so a one-point gap counts for less the higher up the scale
    it happens:

        delta^2(1,2) = (1/3)^2 = 1/9
        delta^2(1,3) = (2/4)^2 = 1/4
        delta^2(2,3) = (1/5)^2 = 1/25

        D_o = 2 * (1/25) / 8 = 1/100
        D_e = 2*(6*(1/9) + 6*(1/4) + 9*(1/25)) / 56
            = 2*(2/3 + 3/2 + 9/25) / 56 = 2*(379/150) / 56 = 379/4200

        alpha = 1 - (1/100) / (379/4200) = 1 - 42/379 = 337/379
    """
    result = alpha(example_b(Level.RATIO))
    assert result.observed_disagreement == pytest.approx(0.01)
    assert result.expected_disagreement == pytest.approx(379 / 4200)
    assert result.value == pytest.approx(337 / 379)


def test_alpha_unbalanced_example_c() -> None:
    """alpha_nominal on the unbalanced EXAMPLE C = 0.5, with the singleton unit reported.

    From o = [[2,1],[1,3]] with n_a = 3, n_b = 4, n = 7:

        D_o = (1 + 1) / 7 = 2/7
        D_e = (3*4 + 4*3) / (7*6) = 24/42 = 4/7

        alpha = 1 - (2/7)/(4/7) = 1 - 1/2 = 0.5

    Missing observations need no imputation and no sentinel: they are simply absent from the
    pair counts. This is the property that makes alpha the default (``DESIGN.md`` section 4.1).
    """
    result = alpha(example_c())
    assert result.value == pytest.approx(0.5)
    assert result.n_units_used == 3
    assert result.n_units_dropped == 1
    assert result.n_pairable_observations == 7


# ------------------------------------------------------------------ published example

# Krippendorff, K. (2011). "Computing Krippendorff's Alpha-Reliability." Annenberg School for
# Communication, University of Pennsylvania, section C: four observers, twelve units, values
# 1-5, with missing data. The paper reports alpha to three decimals at four levels.
#         u1 u2 u3 u4 u5 u6 u7 u8 u9 u10 u11 u12
#   A      1  2  3  3  2  1  4  1  2  .   .   .
#   B      1  2  3  3  2  2  4  1  2  5   .   3
#   C      .  3  3  3  2  3  4  2  2  5   1   .
#   D      1  2  3  3  2  4  4  1  2  5   1   .
KRIPPENDORFF_2011: dict[str, str] = {
    "A": "123321412...",
    "B": "1233224125.3",
    "C": ".3332342251.",
    "D": "12332441251.",
}


@pytest.mark.parametrize(
    ("level", "published"),
    [
        (Level.NOMINAL, 0.743),
        (Level.ORDINAL, 0.815),
        (Level.INTERVAL, 0.849),
        (Level.RATIO, 0.797),
    ],
)
def test_alpha_matches_krippendorff_2011_published_example(level: Level, published: float) -> None:
    """The canonical published example, at every level, to the paper's three decimals.

    The hand-computed examples above are small enough to check line by line; this one is the
    dataset a reviewer checks first, and it exercises what they cannot at once: missing
    observations, a singly-rated unit (u12, dropped), unequal group sizes, and the ordinal
    metric built from marginals over five values. A tolerance of half a unit in the third
    decimal is the tightest the published rounding allows. An independent exact-fraction
    reimplementation gives nominal 113/152 = 0.743421, ordinal 0.815388, interval
    951/1120 = 0.849107, ratio 0.797403.
    """
    categories = ("1", "2", "3", "4", "5") if level.is_categorical else None
    result = alpha(build(KRIPPENDORFF_2011, level=level, categories=categories))
    assert result.value == pytest.approx(published, abs=5e-4)
    assert result.n_units_used == 11
    assert result.n_units_dropped == 1


# ------------------------------------------------------------------ independent oracle


def alpha_interval_closed_form(ratings: Ratings) -> float:
    """Independently derived O(n) closed form for interval alpha -- a test-only oracle.

    Expanding ``sum_{i != j} (v_i - v_j)^2`` over a group of ``m`` values gives
    ``2*m*sum(v^2) - 2*sum(v)^2``, which removes the coincidence matrix from the computation
    entirely. Agreeing with the coincidence-matrix implementation therefore means two
    structurally different derivations produced the same number (``DESIGN.md`` section 9.3).
    """
    per_unit = ratings.observations_per_unit()
    pairable = np.flatnonzero(per_unit >= 2)
    keep = np.isin(ratings.unit_index, pairable)
    values, units = ratings.values[keep], ratings.unit_index[keep]

    numerator = 0.0
    for unit in pairable:
        group = values[units == unit]
        m = group.size
        numerator += (2 * m * float((group**2).sum()) - 2 * float(group.sum()) ** 2) / (m - 1)

    n = float(values.size)
    d_o = numerator / n
    d_e = (2 * n * float((values**2).sum()) - 2 * float(values.sum()) ** 2) / (n * (n - 1))
    return 1.0 - d_o / d_e


@pytest.mark.parametrize("seed", range(8))
def test_alpha_interval_matches_independent_closed_form(seed: int) -> None:
    rng = np.random.default_rng(seed)
    records = [
        (f"u{u}", f"r{r}", float(rng.integers(1, 8)))
        for u in range(25)
        for r in range(4)
        if rng.random() < 0.75
    ]
    ratings = Ratings.from_records(records, level=Level.INTERVAL)
    assert alpha(ratings).value == pytest.approx(alpha_interval_closed_form(ratings), abs=1e-12)


# ------------------------------------------------------------------ properties


def test_alpha_is_one_for_perfect_agreement() -> None:
    records = [
        (f"u{u}", f"r{r}", str(u % 3 + 1)) for u in range(10) for r in range(3)
    ]  # every rater gives the same value on each unit
    ratings = Ratings.from_records(records, level=Level.NOMINAL, categories=("1", "2", "3"))
    assert alpha(ratings).value == pytest.approx(1.0)


def test_alpha_nominal_is_invariant_under_relabelling() -> None:
    """Renaming nominal categories cannot change agreement; the labels carry no information."""
    original = example_a()
    swapped = Ratings.from_records(
        [
            (f"u{index + 1}", rater, {"a": "b", "b": "a"}[value])
            for rater, row in EXAMPLE_A.items()
            for index, value in enumerate(row)
        ],
        level=Level.NOMINAL,
        categories=("a", "b"),
    )
    assert alpha(swapped).value == pytest.approx(alpha(original).value)


@pytest.mark.parametrize(("scale", "shift"), [(2.0, 0.0), (0.5, 10.0), (-3.0, 7.0)])
def test_alpha_interval_is_invariant_under_affine_rescale(scale: float, shift: float) -> None:
    """delta^2 scales by ``scale^2`` in both D_o and D_e, so the ratio is untouched.

    Concretely: a judge scoring 1-5 and the same judge's scores mapped onto 0-100 must produce
    the same interval alpha, or the coefficient would depend on the unit of measurement.
    """
    base = example_b(Level.INTERVAL)
    rescaled = Ratings.from_records(
        [
            (f"u{index + 1}", rater, scale * float(value) + shift)
            for rater, row in EXAMPLE_B.items()
            for index, value in enumerate(row)
        ],
        level=Level.INTERVAL,
    )
    assert alpha(rescaled).value == pytest.approx(alpha(base).value)


def test_alpha_is_near_zero_for_independent_ratings() -> None:
    """Ratings drawn independently should sit at alpha ~ 0: chance explains all of it."""
    rng = np.random.default_rng(11)
    records = [
        (f"u{u}", f"r{r}", str(int(rng.integers(1, 6)))) for u in range(4000) for r in range(3)
    ]
    ratings = Ratings.from_records(
        records, level=Level.NOMINAL, categories=("1", "2", "3", "4", "5")
    )
    assert abs(alpha(ratings).value) < 0.03


def test_declared_but_unused_categories_do_not_change_alpha() -> None:
    """A category nobody used has marginal zero, so it drops out of D_e.

    Worth pinning down because it is easy to assume otherwise: declaring extra categories
    guards against typos and fixes the ordinal ordering, but it does **not** inflate expected
    disagreement. Only observed marginals do.
    """
    two = build(EXAMPLE_A, level=Level.NOMINAL, categories=("a", "b"))
    four = build(EXAMPLE_A, level=Level.NOMINAL, categories=("a", "b", "c", "d"))
    assert alpha(four).value == pytest.approx(alpha(two).value)
    assert alpha(four).n_categories == 4


def test_difference_matrices_are_symmetric_with_zero_diagonal() -> None:
    grid: FloatArray = np.array([1.0, 2.0, 5.0])
    marginals: FloatArray = np.array([2.0, 3.0, 4.0])
    for level in Level:
        delta2 = difference_matrix(level, grid, marginals)
        assert np.allclose(delta2, delta2.T)
        assert np.allclose(np.diag(delta2), 0.0)
        assert np.all(delta2 >= 0.0)


# ------------------------------------------------------------------ undefined and refused


def test_alpha_is_undefined_when_every_rating_is_identical() -> None:
    """D_e = 0: there is no variation for chance to explain, so alpha is 0/0, not 1.

    Reporting 1.0 here would be the most flattering possible lie -- a judge that emits a
    constant is maximally useless and would score maximally reliable.
    """
    records = [(f"u{u}", f"r{r}", "a") for u in range(5) for r in range(3)]
    result = alpha(Ratings.from_records(records, level=Level.NOMINAL, categories=("a", "b")))
    assert np.isnan(result.value)
    assert not result.is_defined
    assert result.undefined_reason is not None
    assert "expected disagreement is zero" in result.undefined_reason
    assert "undefined" in result.summary()


def test_alpha_is_undefined_when_no_unit_is_rated_twice() -> None:
    records = [(f"u{u}", "r1", "a") for u in range(5)]
    result = alpha(Ratings.from_records(records, level=Level.NOMINAL, categories=("a", "b")))
    assert np.isnan(result.value)
    assert result.n_units_used == 0
    assert result.n_units_dropped == 5


def test_alpha_refuses_interval_on_categorical_data() -> None:
    with pytest.raises(DataError, match="category positions"):
        alpha(example_a(), level=Level.INTERVAL)


def test_alpha_refuses_categorical_level_on_numeric_data() -> None:
    with pytest.raises(DataError, match="without a declared category set"):
        alpha(example_b(Level.INTERVAL), level=Level.ORDINAL)


def test_alpha_refuses_an_unbounded_value_grid() -> None:
    records = [(f"u{u}", f"r{r}", float(u * 2 + r)) for u in range(1500) for r in range(2)]
    with pytest.raises(DataError, match="MAX_DISTINCT_VALUES"):
        alpha(Ratings.from_records(records, level=Level.INTERVAL))


def test_summary_reports_the_dropped_units() -> None:
    assert "1 singly-rated unit(s) excluded" in alpha(example_c()).summary()
