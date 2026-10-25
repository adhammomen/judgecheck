"""Gwet's AC1, against worked examples computed by hand in full.

Definition: Gwet (2008), the ``AC1`` chance-corrected coefficient. Every expected value below is
derived inline in the docstring -- category counts, ``p_a``, ``pi_k``, ``p_e``, the division -- so
the arithmetic rather than the citation is the ground truth (``DESIGN.md`` section 9.2).

The load-bearing test in this file is :func:`test_ac1_equals_fleiss_kappa_under_uniform_marginals`.
Gwet's ``p_e`` and Fleiss' ``p_e`` are different functions of the marginal distribution that
coincide at exactly one point -- the uniform distribution -- so two independently written
estimators must return the identical number there and diverge in a predictable direction
elsewhere. That is a far stronger check than either coefficient matching its own example.
"""

from __future__ import annotations

from itertools import pairwise

import numpy as np
import pytest

from judgecheck.agreement import alpha, cohen_kappa, fleiss_kappa, gwet_ac1
from judgecheck.data import DataError, Level, Ratings

# The Feinstein & Cicchetti paradox fixture from test_kappa.py: 90% raw agreement, kappa = 0.
PARADOX_R1 = "aaaaaaaaab"
PARADOX_R2 = "aaaaaaaaaa"

# An unbalanced three-rater design. "." marks a rating that was not made.
#   u1  a a a     u2  a a b     u3  a b .     u4  a . .
UNBALANCED_ROWS: dict[str, str] = {"r1": "aaaa", "r2": "aab.", "r3": "ab.."}

# Balanced, three raters, four units, with an exactly uniform pooled marginal (6 a's, 6 b's).
#   u1  a a a     u2  b b b     u3  a a b     u4  a b b
UNIFORM_ROWS: dict[str, str] = {"r1": "abaa", "r2": "abab", "r3": "abbb"}


def rows_to_ratings(
    rows: dict[str, str],
    *,
    categories: tuple[str, ...] = ("a", "b"),
    level: Level = Level.NOMINAL,
) -> Ratings:
    """Build a dataset from rater -> per-unit character rows, with ``.`` meaning not rated."""
    records = [
        (f"u{index + 1}", rater, value)
        for rater, row in rows.items()
        for index, value in enumerate(row)
        if value != "."
    ]
    return Ratings.from_records(records, level=level, categories=categories)


# ------------------------------------------------------------------ worked examples


def test_ac1_worked_example_on_the_kappa_paradox_fixture() -> None:
    """AC1 = 161/181 = 0.8895 on the data where Cohen's kappa is exactly 0.

        r1  a a a a a a a a a b
        r2  a a a a a a a a a a

    Two raters, so r_i = 2 on every unit, q = 2 categories.

        units 1-9  : counts (a=2, b=0) -> [2*1 + 0*(-1)] / (2*1) = 1
        unit 10    : counts (a=1, b=1) -> [1*0 + 1*0]    / (2*1) = 0

        p_a  = (9 * 1 + 0) / 10 = 0.9

        pi_a = mean over units of r_ia / r_i = (9 * 1 + 1 * 0.5) / 10 = 0.95
        pi_b = 0.05

        p_e  = 1/(2-1) * [0.95 * 0.05 + 0.05 * 0.95] = 2 * 0.0475 = 0.095

        AC1  = (0.9 - 0.095) / (1 - 0.095) = 0.805 / 0.905 = 161/181 = 0.8895028

    Cohen's kappa on the identical data is 0, because its p_e = 0.9 is *driven up* by the skewed
    marginals while Gwet's p_e = 0.095 is *driven down* by them. Both coefficients are correctly
    computed and they differ by 0.89. That is the whole argument for reporting both.
    """
    ratings = rows_to_ratings({"r1": PARADOX_R1, "r2": PARADOX_R2})
    result = gwet_ac1(ratings)
    assert result.observed_agreement == pytest.approx(0.9)
    assert result.expected_agreement == pytest.approx(0.095)
    assert result.value == pytest.approx(161.0 / 181.0)
    assert cohen_kappa(ratings).value == pytest.approx(0.0)
    assert result.caveat is None


def test_ac1_worked_example_on_an_unbalanced_design() -> None:
    """AC1 = 33/193 = 0.1710 on a design with a different rating count on every unit.

    Convention: Gwet (2014), *Handbook of Inter-Rater Reliability*, 4th ed., ch. 4, AC1 for
    multiple raters with missing ratings -- ``p_a`` averages over the units with at least two
    ratings, ``pi_k`` over **every** rated unit. Cross-checked against Gwet's own ``irrCAC``
    (Python port 0.4.4, ``CAC(df).gwet()``), which returns pa 0.44444, pe 0.32986, AC1 0.17098
    on exactly this table.

        u1  a a a     u2  a a b     u3  a b       u4  a
        r=3           r=3           r=2           r=1 -> no pair: out of p_a, still in pi_k

        per-unit agreement, sum_k r_ik (r_ik - 1) / (r_i (r_i - 1)):
          u1 : (3*2 + 0) / (3*2) = 1
          u2 : (2*1 + 0) / (3*2) = 1/3
          u3 : (1*0 + 1*0) / (2*1) = 0

        p_a  = (1 + 1/3 + 0) / 3 = 4/9

        pi_a = mean of r_ia / r_i over all four rated units = (3/3 + 2/3 + 1/2 + 1/1) / 4
             = (19/6) / 4 = 19/24
        pi_b = 5/24

        p_e  = 1/(2-1) * 2 * (19/24)(5/24) = 190/576 = 95/288

        AC1  = (4/9 - 95/288) / (1 - 95/288) = (128/288 - 95/288) / (193/288) = 33/193
             = 0.1709845

    An earlier version of this module averaged ``pi_k`` over the
    pairable units only, which gives 7/97 = 0.0722 here -- a defensible estimator, but not the
    one the name "Gwet's AC1" refers to, and a user checking against irrCAC would have seen a
    coefficient less than half the reference value.
    """
    result = gwet_ac1(rows_to_ratings(UNBALANCED_ROWS))
    assert result.n_units_used == 3
    assert result.n_units_dropped == 1
    assert result.observed_agreement == pytest.approx(4.0 / 9.0)
    assert result.expected_agreement == pytest.approx(95.0 / 288.0)
    assert result.value == pytest.approx(33.0 / 193.0)
    assert round(result.value, 5) == 0.17098  # irrCAC's printed value
    assert "1 singly-rated unit(s) out of p_a (still in pi_k)" in result.summary()


# ------------------------------------------------------------------ cross-checks


def test_ac1_equals_fleiss_kappa_under_uniform_marginals() -> None:
    """AC1 and Fleiss' kappa are identical -- both 1/3 -- when the pooled marginal is uniform.

    The reason is algebraic. With ``q`` categories,

        Gwet   : p_e = 1/(q-1) * sum_k pi_k (1 - pi_k) = (1 - sum_k pi_k^2) / (q - 1)
        Fleiss : p_e = sum_k pi_k^2

    At ``pi_k = 1/q`` for all k, ``sum pi_k^2 = 1/q``, so Gwet's p_e = (1 - 1/q)/(q - 1) = 1/q and
    Fleiss' p_e = 1/q. Same number. Away from uniform they move in *opposite* directions, which is
    the whole point of AC1.

    The fixture (3 raters, 4 units, 6 a's and 6 b's, so pi = (0.5, 0.5)):

        u1  a a a   -> counts (3,0), sum c^2 = 9 -> (9 - 3)/6 = 1
        u2  b b b   -> counts (0,3)              -> 1
        u3  a a b   -> counts (2,1), sum c^2 = 5 -> (5 - 3)/6 = 1/3
        u4  a b b   -> counts (1,2)              -> 1/3

        p_a = (1 + 1 + 1/3 + 1/3) / 4 = 2/3
        p_e = 0.5 either way
        both coefficients = (2/3 - 1/2) / (1/2) = 1/3
    """
    ratings = rows_to_ratings(UNIFORM_ROWS)
    ac1 = gwet_ac1(ratings)
    fleiss = fleiss_kappa(ratings)
    assert ac1.observed_agreement == pytest.approx(2.0 / 3.0)
    assert ac1.expected_agreement == pytest.approx(0.5)
    assert 1.0 - fleiss.expected_disagreement == pytest.approx(0.5)
    assert ac1.value == pytest.approx(1.0 / 3.0)
    assert fleiss.value == pytest.approx(1.0 / 3.0)
    assert ac1.value == pytest.approx(fleiss.value, abs=1e-12)


def test_the_uniform_marginal_identity_holds_on_randomised_balanced_data() -> None:
    """The identity is exact wherever the pooled marginal is uniform, not just on one fixture.

    Constructed by shuffling a label multiset with equal counts per category, so the pooled
    marginal is uniform by construction while the per-unit distribution varies freely.
    """
    rng = np.random.default_rng(41)
    checked = 0
    for _ in range(60):
        q, m, n = int(rng.integers(2, 5)), int(rng.integers(2, 5)), int(rng.integers(4, 15))
        total = n * m
        if total % q:
            continue
        labels = np.repeat(np.arange(q), total // q)
        rng.shuffle(labels)
        categories = tuple(str(c) for c in range(q))
        records = [
            (f"u{i:03d}", f"r{j}", categories[int(labels[i * m + j])])
            for i in range(n)
            for j in range(m)
        ]
        ratings = Ratings.from_records(records, level=Level.NOMINAL, categories=categories)
        ac1, fleiss = gwet_ac1(ratings).value, fleiss_kappa(ratings).value
        if not (np.isfinite(ac1) and np.isfinite(fleiss)):
            continue
        assert ac1 == pytest.approx(fleiss, abs=1e-12, rel=1e-12)
        checked += 1
    assert checked >= 20, f"only {checked} randomised datasets exercised the identity"


def test_ac1_is_never_below_fleiss_kappa_and_the_gap_grows_with_skew() -> None:
    """``AC1 >= kappa_Fleiss`` always, with equality only at a uniform pooled marginal.

    Provable, not empirical. By Cauchy-Schwarz ``sum_k pi_k^2 >= 1/q``, so

        Gwet's p_e = (1 - sum pi_k^2) / (q - 1)  <=  sum pi_k^2 = Fleiss' p_e

    with equality exactly at ``pi_k = 1/q``. And ``(p_a - p_e) / (1 - p_e)`` has derivative
    ``(p_a - 1) / (1 - p_e)^2 <= 0`` in ``p_e``, so it is non-increasing: the smaller chance term
    yields the larger coefficient. Both coefficients read the same ``p_a``, so the ordering is
    forced.

    The sweep below holds observed agreement at 18/20 and walks the skew from 95% of ratings in
    the modal category down to an even split. The gap runs 0.8895 -> 0.0000, monotonically, and
    the sign never flips. If a future edit inverted either chance term, this is what would catch
    it -- an ordering derived from the definitions is a much stronger invariant than any single
    expected value.
    """
    n = 20
    gaps: list[tuple[float, float]] = []
    for n_b in range(2, n - 1):
        row_a = "b" * n_b + "a" * (n - n_b)
        row_b = "a" * 2 + row_a[2:]  # disagree on the first two units: p_a = 18/20 throughout
        ratings = rows_to_ratings({"r1": row_a, "r2": row_b})
        ac1 = gwet_ac1(ratings)
        fleiss = fleiss_kappa(ratings)
        assert ac1.observed_agreement == pytest.approx(0.9)
        assert ac1.value >= fleiss.value - 1e-12, f"AC1 fell below Fleiss at n_b={n_b}"
        pooled = (row_a + row_b).count("a") / (2 * n)
        gaps.append((abs(pooled - 0.5), ac1.value - fleiss.value))

    # Monotone in skew, and exactly zero where the pooled marginal is even.
    gaps.sort()
    assert gaps[0][0] == pytest.approx(0.0)
    assert gaps[0][1] == pytest.approx(0.0, abs=1e-12)
    assert all(later >= earlier - 1e-12 for (_, earlier), (_, later) in pairwise(gaps))
    assert gaps[-1][1] > 0.85  # the 95%-skew end, where Cohen's kappa is 0


def test_ac1_can_dip_marginally_below_cohens_kappa_at_an_even_pooled_split() -> None:
    """The ``AC1 >= kappa`` ordering holds against **Fleiss'** kappa, not Cohen's.

    Cohen's chance term multiplies *per-rater* marginals; Gwet's and Fleiss' both use one pooled
    distribution. Where the pooled split is exactly even but the two raters' own marginals are
    not, Cohen's ``p_e`` drops below Gwet's and Cohen's kappa comes out slightly higher.

        r1  b x11 then a x9      r2  a a then b x9 then a x9    (p_a = 18/20)

        pooled : 20 a, 20 b -> pi = (0.5, 0.5) -> Gwet p_e = 0.5   -> AC1   = 0.8000
        Cohen  : r1 = (0.45, 0.55), r2 = (0.55, 0.45)
                 p_e = 0.45*0.55 + 0.55*0.45 = 0.495               -> kappa = 0.8020

    The inversion is 0.002 wide and lives only at the balance point. It is pinned here so that
    nobody "fixes" the general ordering test by loosening it against the wrong coefficient.
    """
    n, n_b = 20, 11
    row_a = "b" * n_b + "a" * (n - n_b)
    row_b = "a" * 2 + row_a[2:]
    ratings = rows_to_ratings({"r1": row_a, "r2": row_b})
    ac1 = gwet_ac1(ratings).value
    cohen = cohen_kappa(ratings).value
    fleiss = fleiss_kappa(ratings).value
    assert ac1 == pytest.approx(0.8)
    assert cohen == pytest.approx(0.405 / 0.505)
    assert ac1 == pytest.approx(fleiss, abs=1e-12)
    assert ac1 < cohen
    assert cohen - ac1 < 0.005


# ------------------------------------------------------------------ the flattering edge case


def test_ac1_is_defined_where_kappa_and_alpha_are_zero_over_zero() -> None:
    """A constant judge: AC1 = 1.0, kappa and alpha are nan. The caveat must fire.

    Because ``sum_k pi_k (1 - pi_k) <= 1 - 1/q``, Gwet's ``p_e <= 1/q <= 1/2``, so AC1's
    denominator can never be zero -- it is always defined given one pairable unit. On data where
    every rating is the same category that means ``p_a = 1``, ``p_e = 0``, ``AC1 = 1.0``: the most
    flattering possible reading of the most useless possible judge. The value is returned as
    defined, because it *is* defined, but it carries a caveat so a report cannot print it bare.
    """
    ratings = rows_to_ratings({"r1": "aaaaa", "r2": "aaaaa"})
    result = gwet_ac1(ratings)
    assert result.value == pytest.approx(1.0)
    assert result.is_defined
    assert result.caveat is not None
    assert "says nothing about reliability" in result.caveat
    assert "CAVEAT" in result.summary()

    assert np.isnan(cohen_kappa(ratings).value)
    assert np.isnan(alpha(ratings).value)


def test_the_caveat_does_not_fire_merely_because_marginals_are_skewed() -> None:
    """One dissenting rating is enough variance for the coefficient to mean something."""
    result = gwet_ac1(rows_to_ratings({"r1": PARADOX_R1, "r2": PARADOX_R2}))
    assert result.caveat is None


# ------------------------------------------------------------------ refusals and edges


def test_ac1_is_undefined_when_no_unit_carries_two_ratings() -> None:
    """No pair of ratings of the same thing exists, so there is no agreement to measure."""
    records = [("u1", "r1", "a"), ("u2", "r2", "b")]
    ratings = Ratings.from_records(records, level=Level.NOMINAL, categories=("a", "b"))
    result = gwet_ac1(ratings)
    assert np.isnan(result.value)
    assert result.undefined_reason is not None
    assert "no unit was rated more than once" in result.undefined_reason
    assert "undefined" in result.summary()


def test_ac1_refuses_numeric_data() -> None:
    """AC1 counts category matches; it has no notion of how far apart two scores are."""
    records = [("u1", "r1", 1.0), ("u1", "r2", 2.0)]
    with pytest.raises(DataError, match="categorical data"):
        gwet_ac1(Ratings.from_records(records, level=Level.INTERVAL))


def test_ac1_refuses_a_single_declared_category() -> None:
    """``1/(q-1)`` divides by zero at q = 1, and a one-category scale measures nothing anyway."""
    records = [("u1", "r1", "a"), ("u1", "r2", "a")]
    ratings = Ratings.from_records(records, level=Level.NOMINAL, categories=("a",))
    with pytest.raises(DataError, match="at least two declared categories"):
        gwet_ac1(ratings)


def test_declared_but_unused_categories_change_ac1_unlike_alpha() -> None:
    """A category nobody used lowers p_e through the explicit ``1/(q-1)``, so AC1 rises.

    This is a genuine difference from alpha, where a zero marginal contributes nothing to D_e and
    the coefficient is unchanged (see ``test_alpha.py``). Both behaviours are correct for their
    own definitions; the trap is assuming they match. AC1 depends on the *declared* scale, so
    padding the category list inflates it -- worth knowing before comparing two AC1 values that
    were computed against different scales.

        two categories : pi = (0.95, 0.05), p_e = 0.095       -> AC1 = 161/181 = 0.8895
        three declared : pi = (0.95, 0.05, 0), p_e = 0.0475   -> AC1 = 0.8525/0.9525 = 0.8950
    """
    two = gwet_ac1(rows_to_ratings({"r1": PARADOX_R1, "r2": PARADOX_R2}))
    three = gwet_ac1(
        rows_to_ratings({"r1": PARADOX_R1, "r2": PARADOX_R2}, categories=("a", "b", "c"))
    )
    assert two.expected_agreement == pytest.approx(0.095)
    assert three.expected_agreement == pytest.approx(0.095 / 2.0)
    assert three.value == pytest.approx((0.9 - 0.0475) / (1.0 - 0.0475))
    assert three.value > two.value
    assert three.n_categories == 3

    # Alpha, on the same two datasets, is identical.
    plain = rows_to_ratings({"r1": PARADOX_R1, "r2": PARADOX_R2})
    padded = rows_to_ratings({"r1": PARADOX_R1, "r2": PARADOX_R2}, categories=("a", "b", "c"))
    assert alpha(plain).value == pytest.approx(alpha(padded).value)


def test_ac1_is_one_under_perfect_agreement_and_reaches_its_floor_under_total_disagreement() -> (
    None
):
    """Bounds: perfect agreement gives 1; the minimum is ``-p_e/(1-p_e)``, not -1.

    With two raters over four units, split evenly and always disagreeing:

        r1  a a b b      r2  b b a a

        every unit has counts (1,1) -> p_a = 0
        pi = (0.5, 0.5) -> p_e = 0.5
        AC1 = (0 - 0.5) / 0.5 = -1

    At even marginals the floor happens to be -1; skew the marginals and p_e falls, so the floor
    rises toward 0. A negative AC1 near zero therefore does not mean "nearly chance" -- it can be
    the worst this design admits.
    """
    perfect = gwet_ac1(rows_to_ratings({"r1": "abab", "r2": "abab"}))
    assert perfect.value == pytest.approx(1.0)

    opposed = gwet_ac1(rows_to_ratings({"r1": "aabb", "r2": "bbaa"}))
    assert opposed.observed_agreement == pytest.approx(0.0)
    assert opposed.expected_agreement == pytest.approx(0.5)
    assert opposed.value == pytest.approx(-1.0)
