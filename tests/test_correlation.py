"""Spearman's rho and Kendall's tau-b: hand-computed examples plus a scipy oracle.

``scipy`` is a test-only dependency used deliberately as an independent implementation
(``DESIGN.md`` section 9.3). Matching both a hand computation and a separately written library
to 1e-12 on randomised inputs -- including heavily tied ones, which is where tau-b earns its
name -- means a subtle error would have to occur identically in two places.

The last test in this file is the one the README's argument rests on: a judge with a perfect
rank correlation against humans can have an alpha of essentially zero.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy import stats

from judgecheck.agreement import (
    alpha,
    kendall_tau_b,
    pearson,
    rank_correlations,
    rankdata,
    spearman,
)
from judgecheck.data import DataError, FloatArray, Level, Ratings

# ------------------------------------------------------------------ worked examples


def test_spearman_worked_example() -> None:
    """Rho = 0.8 on two adjacent-swapped orderings.

        x = 1 2 3 4 5      ranks 1 2 3 4 5
        y = 2 1 4 3 5      ranks 2 1 4 3 5

    No ties, so the shortcut ``rho = 1 - 6*sum(d^2) / (n(n^2-1))`` applies with
    d = (-1, +1, -1, +1, 0):

        sum(d^2) = 1 + 1 + 1 + 1 + 0 = 4
        rho = 1 - (6*4) / (5 * 24) = 1 - 24/120 = 0.8
    """
    x: FloatArray = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    y: FloatArray = np.array([2.0, 1.0, 4.0, 3.0, 5.0])
    assert spearman(x, y) == pytest.approx(0.8)


def test_kendall_tau_worked_example() -> None:
    """Tau = 0.6 on the same pair, by enumerating all ten pairs.

    A pair (i, j) is concordant when x and y order it the same way. Discordant pairs here are
    exactly the two swaps: (1,2) has x: 1<2 but y: 2>1, and (3,4) has x: 3<4 but y: 4>3.

        C = 8, D = 2, n0 = 5*4/2 = 10, no ties so n1 = n2 = 0
        tau_b = (8 - 2) / sqrt(10 * 10) = 6/10 = 0.6
    """
    x: FloatArray = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    y: FloatArray = np.array([2.0, 1.0, 4.0, 3.0, 5.0])
    assert kendall_tau_b(x, y) == pytest.approx(0.6)


def test_kendall_tau_b_tie_correction_worked_example() -> None:
    """Tau_b = 0.8 with one tie in each variable.

        x = 1 1 2 3
        y = 1 2 2 3

    Enumerating the six pairs by index:

        (1,2): x tied      -> neither
        (1,3): 1<2, 1<2    -> concordant
        (1,4): 1<3, 1<3    -> concordant
        (2,3): 1<2, y tied -> neither
        (2,4): 1<3, 2<3    -> concordant
        (3,4): 2<3, 2<3    -> concordant

        C = 4, D = 0, n0 = 6
        n1 = one x-tie of size 2 -> 1 ;  n2 = one y-tie of size 2 -> 1
        tau_b = (4 - 0) / sqrt((6-1)(6-1)) = 4/5 = 0.8

    tau-a would divide by n0 = 6 and report 0.667, charging the tool for ties that carry no
    information about order. LLM judges tie constantly, so this correction is not academic.
    """
    x: FloatArray = np.array([1.0, 1.0, 2.0, 3.0])
    y: FloatArray = np.array([1.0, 2.0, 2.0, 3.0])
    assert kendall_tau_b(x, y) == pytest.approx(0.8)


def test_rankdata_averages_ties() -> None:
    ranks = rankdata(np.array([10.0, 20.0, 20.0, 20.0, 30.0]))
    # The three 20s occupy ranks 2, 3 and 4, so each takes their mean, 3.
    assert np.allclose(ranks, [1.0, 3.0, 3.0, 3.0, 5.0])


# ------------------------------------------------------------------ scipy as an oracle


@pytest.mark.parametrize("seed", range(12))
def test_spearman_matches_scipy(seed: int) -> None:
    rng = np.random.default_rng(seed)
    x = rng.normal(size=60)
    y = 0.6 * x + rng.normal(size=60)
    assert spearman(x, y) == pytest.approx(float(stats.spearmanr(x, y).statistic), abs=1e-12)


@pytest.mark.parametrize("seed", range(12))
def test_kendall_tau_b_matches_scipy(seed: int) -> None:
    rng = np.random.default_rng(seed)
    x = rng.normal(size=60)
    y = 0.6 * x + rng.normal(size=60)
    expected = float(stats.kendalltau(x, y, variant="b").statistic)
    assert kendall_tau_b(x, y) == pytest.approx(expected, abs=1e-12)


@pytest.mark.parametrize("seed", range(12))
def test_both_match_scipy_on_heavily_tied_data(seed: int) -> None:
    """The case that actually occurs: 1-5 rubric scores, so most pairs are tied."""
    rng = np.random.default_rng(1000 + seed)
    x = rng.integers(1, 6, size=80).astype(np.float64)
    y = np.clip(x + rng.integers(-1, 2, size=80), 1, 5).astype(np.float64)
    assert spearman(x, y) == pytest.approx(float(stats.spearmanr(x, y).statistic), abs=1e-12)
    assert kendall_tau_b(x, y) == pytest.approx(
        float(stats.kendalltau(x, y, variant="b").statistic), abs=1e-12
    )


# ------------------------------------------------------------------ the point of the module


def test_perfect_rank_correlation_with_near_zero_agreement() -> None:
    """A judge scoring exactly +3 above the humans: rho = 1.00, tau_b = 1.00, alpha ~ 0.

    This is the claim ``DESIGN.md`` section 4 makes, made executable. If you use the judge to
    rank candidates, it is flawless. If you quote its score as an absolute quality level -- "the
    model scores 8.2/10" -- it is useless, and every correlation-based judge report on the
    internet would call it excellent.
    """
    human = np.arange(1.0, 6.0)  # 1 2 3 4 5
    judge = human + 3.0  # 4 5 6 7 8
    assert spearman(human, judge) == pytest.approx(1.0)
    assert kendall_tau_b(human, judge) == pytest.approx(1.0)

    records = [
        *[(f"u{i}", "human", float(v)) for i, v in enumerate(human)],
        *[(f"u{i}", "judge", float(v)) for i, v in enumerate(judge)],
    ]
    ratings = Ratings.from_records(records, level=Level.INTERVAL)
    result = alpha(ratings)
    assert result.value < 0.05
    correlations = rank_correlations(ratings)
    assert correlations.spearman == pytest.approx(1.0)
    assert "association, not agreement" in correlations.summary()


# ------------------------------------------------------------------ dataset-level wrapper


def test_rank_correlations_uses_the_shared_units_only() -> None:
    records = [
        *[(f"u{i}", "judge", float(i)) for i in range(8)],
        *[(f"u{i}", "human", float(i)) for i in range(5)],
    ]
    ratings = Ratings.from_records(records, level=Level.ORDINAL, categories=tuple("01234567"))
    result = rank_correlations(ratings, "judge", "human")
    assert result.n_units_used == 5
    assert result.n_units_dropped == 3
    assert result.spearman == pytest.approx(1.0)


def test_rank_correlations_refuses_nominal_data() -> None:
    records = [(f"u{i}", r, "a" if i % 2 else "b") for i in range(4) for r in ("r1", "r2")]
    ratings = Ratings.from_records(records, level=Level.NOMINAL, categories=("a", "b"))
    with pytest.raises(DataError, match="nominal categories have no order"):
        rank_correlations(ratings)


def test_rank_correlations_report_undefined_for_a_constant_rater() -> None:
    records = [
        *[(f"u{i}", "judge", float(4)) for i in range(6)],
        *[(f"u{i}", "human", float(i)) for i in range(6)],
    ]
    ratings = Ratings.from_records(records, level=Level.INTERVAL)
    result = rank_correlations(ratings)
    assert np.isnan(result.spearman)
    assert np.isnan(result.kendall_tau_b)
    assert result.undefined_reason is not None
    assert "zero variance" in result.undefined_reason


def test_correlation_rejects_mismatched_inputs() -> None:
    with pytest.raises(DataError, match="same length"):
        spearman(np.array([1.0, 2.0]), np.array([1.0, 2.0, 3.0]))
    with pytest.raises(DataError, match="at least two"):
        kendall_tau_b(np.array([1.0]), np.array([2.0]))


def test_pearson_worked_example() -> None:
    """Pearson's r = 6 / sqrt(60) = 0.7745967, by hand.

    Spearman is Pearson on mid-ranks, so this pins the function every rho in the package
    reduces to (it had no direct test before this one; this adds coverage, it fixes no bug).

        x  1  2  3  4  5      mean 3     dx  -2 -1  0  1  2
        y  2  4  5  4  5      mean 4     dy  -2  0  1  0  1

        sum dx dy = 4 + 0 + 0 + 0 + 2 = 6
        sum dx^2  = 10,  sum dy^2 = 4 + 0 + 1 + 0 + 1 = 6

        r = 6 / sqrt(10 * 6) = 6 / sqrt(60) = 0.7745967
    """
    x = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    y = np.array([2.0, 4.0, 5.0, 4.0, 5.0])
    assert pearson(x, y) == pytest.approx(6.0 / np.sqrt(60.0))
    assert pearson(x, -y) == pytest.approx(-6.0 / np.sqrt(60.0))
    assert pearson(x, 3.0 * x + 7.0) == pytest.approx(1.0)
    assert np.isnan(pearson(x, np.full(5, 4.0)))
    with pytest.raises(DataError):
        pearson(x, y[:4])
