"""Calibration: worked examples, the binning rules, and the finite-sample floor.

Every ECE in this file is either computed by hand in the docstring above the assertion or
recovered by simulation from a judge whose calibration is known by construction. The definition
under test is *adapted from* Naeini et al. (2015) / Guo et al. (2017), whose ECE compares a
classifier's predicted confidence with observed accuracy: the same estimator shape (the
count-weighted mean absolute bin gap), applied here to a bin's mean judge score against its mean
human label -- a different statistic, so their published values are not comparable (DESIGN.md
section 8).
"""

from __future__ import annotations

import itertools
import math

import numpy as np
import pytest

from judgecheck.calibration import (
    DEFAULT_SENSITIVITY_BINS,
    SPARSE_BIN,
    BinScheme,
    ScaleMap,
    _equal_mass_group_bins,
    bin_sensitivity,
    ece_interval,
    equal_width_edges,
    folded_normal_mean,
    invert_folded_normal,
    reliability_curve,
)
from judgecheck.data import DataError

#: The worked fixture, five items on a 1-10 judge scale with labels on the same scale.
#: Chosen so the two binning schemes disagree by a factor of nine; the arithmetic is in
#: ``test_worked_example_equal_width`` and ``test_worked_example_equal_mass``.
WORKED_JUDGE = [2.0, 3.0, 9.0, 10.0, 10.0]
WORKED_HUMAN = [6.0, 7.0, 1.0, 8.0, 10.0]
UNIT = ScaleMap.identity(1.0, 10.0)


# --------------------------------------------------------------------------------------
# ScaleMap
# --------------------------------------------------------------------------------------


def test_identity_map_leaves_labels_alone() -> None:
    """The identity map is a no-op and says so when printed."""
    m = ScaleMap.identity(1.0, 10.0)
    assert m.is_identity
    assert np.allclose(m.to_judge(np.array([1.0, 5.5, 10.0])), [1.0, 5.5, 10.0])
    assert "identity" in m.describe()


def test_affine_map_sends_the_human_scale_onto_the_judge_scale() -> None:
    """A 1-5 human scale onto a 1-10 judge scale.

    The map sends ``x`` to ``1 + (x - 1) * 9/4``, so 1 -> 1, 3 -> 5.5 and 5 -> 10, and one
    human point is worth 2.25 judge points.
    """
    m = ScaleMap(human_low=1.0, human_high=5.0, judge_low=1.0, judge_high=10.0)
    assert not m.is_identity
    assert np.allclose(m.to_judge(np.array([1.0, 3.0, 5.0])), [1.0, 5.5, 10.0])
    assert "2.25 judge points" in m.describe()


@pytest.mark.parametrize(
    "kwargs",
    [
        {"human_low": 5.0, "human_high": 5.0, "judge_low": 1.0, "judge_high": 10.0},
        {"human_low": 1.0, "human_high": 5.0, "judge_low": 10.0, "judge_high": 1.0},
    ],
)
def test_degenerate_scales_are_rejected(kwargs: dict[str, float]) -> None:
    with pytest.raises(DataError, match="positive width"):
        ScaleMap(**kwargs)


# --------------------------------------------------------------------------------------
# Worked examples, computed by hand
# --------------------------------------------------------------------------------------


def test_worked_example_equal_width() -> None:
    """Five items, two equal-width bins over the declared 1-10 scale.

    Edges are ``linspace(1, 10, 3) = [1, 5.5, 10]``, so bin 0 is ``[1, 5.5)`` and bin 1 is
    ``[5.5, 10]``, closed at the top.

    ==== ============== ============== ==== ========== =========== ========
    bin  judge scores   human labels   n    judge mean human mean  gap
    ==== ============== ============== ==== ========== =========== ========
    0    2, 3           6, 7           2    2.5        6.5         -4
    1    9, 10, 10      1, 8, 10       3    29/3       19/3        +10/3
    ==== ============== ============== ==== ========== =========== ========

    ECE = (2/5)(4) + (3/5)(10/3) = 1.6 + 2.0 = 3.6.
    Signed bias = (2/5)(-4) + (3/5)(10/3) = -1.6 + 2.0 = 0.4.
    Max gap = 4. Normalised = 3.6 / 9 = 0.4.
    """
    c = reliability_curve(WORKED_JUDGE, WORKED_HUMAN, scale=UNIT, bins=2)
    assert c.n_bins_used == 2
    assert [b.n for b in c.bins] == [2, 3]
    assert c.bins[0].low == pytest.approx(1.0)
    assert c.bins[0].high == pytest.approx(5.5)
    assert c.bins[0].judge_mean == pytest.approx(2.5)
    assert c.bins[0].target_mean == pytest.approx(6.5)
    assert c.bins[0].gap == pytest.approx(-4.0)
    assert c.bins[1].judge_mean == pytest.approx(29 / 3)
    assert c.bins[1].target_mean == pytest.approx(19 / 3)
    assert c.bins[1].gap == pytest.approx(10 / 3)
    assert c.ece == pytest.approx(3.6)
    assert c.signed_bias == pytest.approx(0.4)
    assert c.max_gap == pytest.approx(4.0)
    assert c.ece_normalised == pytest.approx(0.4)


def test_worked_example_equal_mass() -> None:
    """The same five items, two equal-mass bins -- and a ninefold smaller ECE.

    Tie groups in ascending order are 2 (n=1), 3 (n=1), 9 (n=1), 10 (n=2); five items into two
    bins targets ``ceil(5/2) = 3``, which the first three groups reach together, so the split is
    ``{2, 3, 9} | {10, 10}``.

    ==== ============== ============== ==== ========== =========== ====
    bin  judge scores   human labels   n    judge mean human mean  gap
    ==== ============== ============== ==== ========== =========== ====
    0    2, 3, 9        6, 7, 1        3    14/3       14/3        0
    1    10, 10         8, 10          2    10         9           +1
    ==== ============== ============== ==== ========== =========== ====

    ECE = (3/5)(0) + (2/5)(1) = 0.4, against 3.6 for equal-width binning on the same data. Bin 0
    merged an item where the judge was eight points generous with two where it was four points
    harsh, and the absolute value is taken *after* that cancellation. Neither number is wrong;
    quoting one without the other is.

    Signed bias is 0.4 in both, as it must be: it is ``mean(judge) - mean(human)`` =
    ``34/5 - 32/5``, and no partition can change it.
    """
    c = reliability_curve(WORKED_JUDGE, WORKED_HUMAN, scale=UNIT, bins=2, scheme="equal_mass")
    assert [b.n for b in c.bins] == [3, 2]
    assert c.bins[0].judge_mean == pytest.approx(14 / 3)
    assert c.bins[0].target_mean == pytest.approx(14 / 3)
    assert c.bins[0].gap == pytest.approx(0.0)
    assert c.bins[1].gap == pytest.approx(1.0)
    assert c.ece == pytest.approx(0.4)
    assert c.signed_bias == pytest.approx(0.4)
    assert c.max_gap == pytest.approx(1.0)
    # The interior edge is the midpoint between the last score of bin 0 and the first of bin 1.
    assert c.bins[0].high == pytest.approx(9.5)
    assert c.bins[1].low == pytest.approx(9.5)


def test_the_two_schemes_disagree_by_a_factor_of_nine_on_the_same_data() -> None:
    """The headline of the worked example, asserted as one statement."""
    width = reliability_curve(WORKED_JUDGE, WORKED_HUMAN, scale=UNIT, bins=2).ece
    mass = reliability_curve(
        WORKED_JUDGE, WORKED_HUMAN, scale=UNIT, bins=2, scheme=BinScheme.EQUAL_MASS
    ).ece
    assert width == pytest.approx(3.6)
    assert mass == pytest.approx(0.4)
    assert width / mass == pytest.approx(9.0)


def test_worked_example_null_floor_by_hand() -> None:
    """The floor of a two-item bin whose residuals are +1 and -1.

    Judge 4 and 6 against labels 3 and 7: residuals ``judge - human`` are +1 and -1, so the bin
    mean gap is 0 and the sample SD with ``ddof=1`` is
    ``sqrt(((+1 - 0)^2 + (-1 - 0)^2) / 1) = sqrt(2)``.

    The floor for the bin is ``sqrt(2/pi) * sd / sqrt(n) = sqrt(2/pi) * sqrt(2) / sqrt(2)
    = sqrt(2/pi) = 0.797884...``, and with a single occupied bin it is the whole floor.

    The observed ECE is 0, because the two residuals cancel inside the bin. That is the point:
    a judge can score a perfect ECE on data whose bin gaps are pure noise, and the floor says how
    much noise there was.
    """
    c = reliability_curve([4.0, 6.0], [3.0, 7.0], scale=UNIT, bins=1)
    assert c.bins[0].residual_sd == pytest.approx(math.sqrt(2.0))
    assert c.ece == pytest.approx(0.0)
    assert c.null_floor == pytest.approx(math.sqrt(2.0 / math.pi))
    assert c.excess == pytest.approx(-math.sqrt(2.0 / math.pi))
    assert any("do not demonstrate miscalibration" in n for n in c.notes)


def test_scale_map_is_applied_before_anything_else() -> None:
    """A 1-5 human scale against a 1-10 judge, with a hand-computed gap.

    Judge 8 and 10; human 3 and 4 on a 1-5 scale, which the map sends to
    ``1 + (3-1)*2.25 = 5.5`` and ``1 + (4-1)*2.25 = 7.75``. One bin, so the gap is
    ``mean(8, 10) - mean(5.5, 7.75) = 9 - 6.625 = 2.375``.
    """
    m = ScaleMap(human_low=1.0, human_high=5.0, judge_low=1.0, judge_high=10.0)
    c = reliability_curve([8.0, 10.0], [3.0, 4.0], scale=m, bins=1)
    assert c.bins[0].target_mean == pytest.approx(6.625)
    assert c.ece == pytest.approx(2.375)
    assert "human [1, 5] -> judge [1, 10]" in c.summary()


# --------------------------------------------------------------------------------------
# Binning rules
# --------------------------------------------------------------------------------------


def test_equal_width_edges_span_the_declared_scale_not_the_observed_range() -> None:
    """A judge that only used 7-9 still gets bins over its whole declared 1-10 scale."""
    c = reliability_curve([7.0, 8.0, 9.0], [7.0, 8.0, 9.0], scale=UNIT, bins=3)
    assert [b.low for b in c.bins] == pytest.approx([1.0, 4.0, 7.0])
    assert [b.n for b in c.bins] == [0, 0, 3]
    assert c.n_occupied == 1
    assert any("2 of 3 bins are empty" in n for n in c.notes)


def test_equal_width_top_bin_is_closed_at_the_top() -> None:
    """The maximum judge score lands in the last bin, not off the end of the array."""
    edges = equal_width_edges(UNIT, 4)
    assert edges[0] == pytest.approx(1.0)
    assert edges[-1] == pytest.approx(10.0)
    c = reliability_curve([10.0, 1.0], [10.0, 1.0], scale=UNIT, bins=4)
    assert [b.n for b in c.bins] == [1, 0, 0, 1]


def test_equal_mass_never_splits_a_tie_group() -> None:
    """Every item sharing a judge score shares a bin, at every bin count.

    A partition that split them would report two different calibration targets for one judge
    output, which is not a thing that can be true.
    """
    rng = np.random.default_rng(11)
    judge = rng.integers(1, 11, size=200).astype(float)
    human = judge + rng.normal(0.0, 0.5, size=200)
    human = np.clip(human, 1.0, 10.0)
    for k in range(1, 15):
        c = reliability_curve(judge, human, scale=UNIT, bins=k, scheme="equal_mass")
        assignment: dict[float, int] = {}
        for b in c.bins:
            inside = judge[(judge >= b.low) & (judge <= b.high)]
            for v in np.unique(inside):
                assignment.setdefault(float(v), b.index)
        assert len(assignment) == len(np.unique(judge))


def test_equal_mass_bins_are_never_empty_and_are_capped_by_the_distinct_scores() -> None:
    """Eight items on four distinct scores cannot make five bins, and makes four non-empty ones."""
    judge = [7.0, 7.0, 8.0, 8.0, 9.0, 9.0, 10.0, 10.0]
    human = [5.0, 6.0, 6.0, 7.0, 7.0, 8.0, 8.0, 9.0]
    c = reliability_curve(judge, human, scale=UNIT, bins=5, scheme="equal_mass")
    assert c.n_bins_requested == 5
    assert c.n_bins_used == 4
    assert c.n_distinct == 4
    assert [b.n for b in c.bins] == [2, 2, 2, 2]
    assert any("only 4 distinct score(s)" in n for n in c.notes)


def test_equal_mass_ragged_groups_still_open_every_bin() -> None:
    """The regression that motivated the forced close.

    Five tie groups of 75, 71, 87, 78 and 89 items into five bins. The first group falls short of
    the target of ``ceil(400/5) = 80``, so no bin ever closes on the target; an implementation
    that only closed on the target put all 400 items in a single bin and returned an equal-mass
    binning that was not one. Each group must get its own bin here, since there are exactly as
    many groups as bins.
    """
    counts = np.array([75, 71, 87, 78, 89], dtype=np.intp)
    assert list(_equal_mass_group_bins(counts, 5)) == [0, 1, 2, 3, 4]


@pytest.mark.parametrize("n_groups", range(1, 13))
@pytest.mark.parametrize("n_bins", range(1, 13))
def test_equal_mass_assignment_is_surjective_and_monotone(n_groups: int, n_bins: int) -> None:
    """Whatever the group sizes, every requested bin (up to the group count) gets a group."""
    rng = np.random.default_rng(1000 * n_groups + n_bins)
    counts = rng.integers(1, 40, size=n_groups).astype(np.intp)
    used = min(n_bins, n_groups)
    out = _equal_mass_group_bins(counts, used)
    assert list(out) == sorted(out)
    assert set(out.tolist()) == set(range(used))


# --------------------------------------------------------------------------------------
# Properties
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize("scheme", list(BinScheme))
@pytest.mark.parametrize("bins", [1, 2, 3, 5, 10, 25])
def test_signed_bias_is_free_of_the_binning(scheme: BinScheme, bins: int) -> None:
    """Signed bias equals ``mean(judge) - mean(target)`` under every scheme and bin count.

    The bin weight is ``n_b / n`` and the bin gap is the mean residual inside the bin, so the
    weighted sum telescopes to the mean residual over all items and the partition cancels. This
    is why signed bias can be quoted without naming a binning and ECE cannot.
    """
    rng = np.random.default_rng(4242)
    judge = rng.integers(1, 11, size=150).astype(float)
    human = np.clip(judge + rng.normal(0.3, 1.5, size=150), 1.0, 10.0)
    expected = float(judge.mean() - human.mean())
    c = reliability_curve(judge, human, scale=UNIT, bins=bins, scheme=scheme)
    assert c.signed_bias == pytest.approx(expected)


@pytest.mark.parametrize("scheme", list(BinScheme))
@pytest.mark.parametrize("bins", [1, 3, 10])
def test_ece_is_at_least_the_absolute_signed_bias(scheme: BinScheme, bins: int) -> None:
    """``sum w|g| >= |sum w g|`` -- the triangle inequality, and the reason ECE hides direction."""
    rng = np.random.default_rng(99)
    judge = rng.integers(1, 11, size=120).astype(float)
    human = np.clip(judge + rng.normal(-0.8, 2.0, size=120), 1.0, 10.0)
    c = reliability_curve(judge, human, scale=UNIT, bins=bins, scheme=scheme)
    assert c.ece >= abs(c.signed_bias) - 1e-12
    assert c.max_gap >= c.ece - 1e-12


@pytest.mark.parametrize("scheme", list(BinScheme))
@pytest.mark.parametrize("bins", [1, 4, 10])
def test_exact_agreement_gives_zero_everywhere(scheme: BinScheme, bins: int) -> None:
    """A judge whose score is the human label has ECE, signed bias, floor and max gap all zero."""
    judge = np.array([1.0, 3.0, 3.0, 6.0, 9.0, 10.0])
    c = reliability_curve(judge, judge, scale=UNIT, bins=bins, scheme=scheme)
    assert c.ece == pytest.approx(0.0)
    assert c.signed_bias == pytest.approx(0.0)
    assert c.max_gap == pytest.approx(0.0)
    assert c.null_floor == pytest.approx(0.0)


def test_ece_is_invariant_when_the_labels_and_the_map_are_rescaled_together() -> None:
    """Recording the same labels on a 1-5 scale instead of 1-10 changes nothing.

    ECE lives in judge units, so a change of human units that the map absorbs must leave it
    exactly where it was. A map applied in the wrong direction, or not at all, fails this.
    """
    judge = [2.0, 5.0, 8.0, 9.0, 10.0]
    human_ten = [4.0, 4.0, 7.0, 9.0, 6.0]
    ten = reliability_curve(judge, human_ten, scale=UNIT, bins=3)
    human_five = [1.0 + (x - 1.0) * 4.0 / 9.0 for x in human_ten]
    five = reliability_curve(
        judge,
        human_five,
        scale=ScaleMap(human_low=1.0, human_high=5.0, judge_low=1.0, judge_high=10.0),
        bins=3,
    )
    assert five.ece == pytest.approx(ten.ece)
    assert five.signed_bias == pytest.approx(ten.signed_bias)
    assert five.null_floor == pytest.approx(ten.null_floor)


def test_bin_counts_partition_the_items() -> None:
    """Every item lands in exactly one bin, under both schemes."""
    rng = np.random.default_rng(5)
    judge = rng.integers(1, 11, size=77).astype(float)
    human = np.clip(judge + rng.normal(0.0, 1.0, size=77), 1.0, 10.0)
    for scheme in BinScheme:
        for k in (1, 2, 7, 30):
            c = reliability_curve(judge, human, scale=UNIT, bins=k, scheme=scheme)
            assert sum(b.n for b in c.bins) == 77
            assert c.weights.sum() == pytest.approx(1.0)


# --------------------------------------------------------------------------------------
# The finite-sample floor
# --------------------------------------------------------------------------------------


def _perfectly_calibrated(
    n: int, rng: np.random.Generator, offset: float = 0.0
) -> tuple[np.ndarray, np.ndarray]:
    """Return judge scores and human labels with ``E[human | judge] = judge - offset`` exactly.

    A latent quality of 2-8 draws a human label by adding a symmetric ``{-1, 0, +1}`` shock with
    probabilities ``(0.25, 0.5, 0.25)``; the judge reports the latent quality plus ``offset``, so
    a positive offset is a uniformly generous judge and the signed bias is exactly ``offset``.

    The generosity is put on the judge rather than taken off the human because both series must
    stay inside the declared 1-10 scale without clipping, and clipping is what would break the
    construction: truncating the shock at the ends of the scale would make the judge genuinely
    miscalibrated there, and the test would then be measuring the truncation.
    """
    latent = rng.integers(2, 9, size=n).astype(float)
    shock = rng.choice([-1.0, 0.0, 1.0], size=n, p=[0.25, 0.5, 0.25])
    return latent + offset, latent + shock


def test_a_perfectly_calibrated_judge_scores_an_ece_the_floor_predicts() -> None:
    """The central claim: ``E[ECE] ~ null_floor`` when the judge is calibrated by construction.

    400 replications at each sample size, ten equal-width bins. The observed mean ECE tracks the
    mean floor to within a couple of percent, and both fall as ``1/sqrt(n)`` -- which is also the
    statement that **ECE is not comparable across sample sizes**. A judge scored on 50 items is
    handed roughly 0.21 judge points of "miscalibration" for nothing.
    """
    rng = np.random.default_rng(20260816)
    seen = []
    for n in (50, 200, 800):
        eces, floors = [], []
        for _ in range(400):
            judge, human = _perfectly_calibrated(n, rng)
            c = reliability_curve(judge, human, scale=UNIT, bins=10)
            eces.append(c.ece)
            floors.append(c.null_floor)
        mean_ece, mean_floor = float(np.mean(eces)), float(np.mean(floors))
        assert mean_ece == pytest.approx(mean_floor, rel=0.05)
        assert mean_ece > 0.0
        seen.append(mean_ece)
    # Quadrupling n halves the floor: the 1/sqrt(n) decay, to within Monte Carlo error.
    assert seen[0] / seen[1] == pytest.approx(2.0, rel=0.1)
    assert seen[1] / seen[2] == pytest.approx(2.0, rel=0.1)


def test_a_genuinely_biased_judge_shows_up_in_the_excess_not_just_the_ece() -> None:
    """A uniform +0.75 offset is recovered by the signed bias, and the excess is near it.

    The ECE overstates the offset by the floor; the excess removes it. The signed bias recovers
    the offset directly, because a pure shift is exactly what signed bias measures.
    """
    rng = np.random.default_rng(31337)
    judge, human = _perfectly_calibrated(2000, rng, offset=0.75)
    c = reliability_curve(judge, human, scale=UNIT, bins=10)
    assert c.signed_bias == pytest.approx(0.75, abs=0.05)
    assert c.ece == pytest.approx(0.75, abs=0.06)
    assert c.excess == pytest.approx(c.ece - c.null_floor, abs=1e-12)
    assert any("uniform offset" in n for n in c.notes)

    # And the correction that the naive reading of the floor gets wrong. The gaps here are tens
    # of standard errors out, so the estimator has almost no bias left to remove; subtracting the
    # whole floor understates the offset, and the debiased estimate does not.
    assert c.excess < 0.75 - 0.02
    assert c.debiased_ece == pytest.approx(0.75, abs=0.02)
    assert abs(c.debiased_ece - 0.75) < abs(c.excess - 0.75)
    assert any("floor over-subtracts" in n for n in c.notes)


def test_the_floor_is_undefined_when_no_bin_holds_two_items() -> None:
    """Three items, three distinct scores, three equal-mass bins: no noise to estimate."""
    c = reliability_curve([2.0, 5.0, 9.0], [3.0, 4.0, 8.0], scale=UNIT, bins=3, scheme="equal_mass")
    assert [b.n for b in c.bins] == [1, 1, 1]
    assert math.isnan(c.null_floor)
    assert math.isnan(c.excess)
    assert any("null floor is undefined" in n for n in c.notes)
    # An undefined floor is stated in words: a bare ``nan`` in a summary reads as a broken tool.
    assert "nan" not in c.summary()
    assert "null floor undefined" in c.summary()


def test_a_singleton_bin_borrows_the_pooled_residual_sd() -> None:
    """One bin of one item beside a bin with spread: the floor uses the pooled SD, and says so.

    Bin 0 holds judge 2 and 3 against labels 4 and 2, residuals -2 and +1, sample SD
    ``sqrt(((-2 - (-0.5))^2 + (1 - (-0.5))^2) / 1) = sqrt(4.5) = 2.1213...``. Bin 1 holds the
    single item judge 10 against label 9. Pooling over the one bin with spread gives that same
    2.1213, so the floor is
    ``[2 * k * 2.1213/sqrt(2) + 1 * k * 2.1213/sqrt(1)] / 3`` with ``k = sqrt(2/pi)``,
    which is ``k * 2.1213 * (sqrt(2) + 1) / 3 = 1.3621...``.
    """
    c = reliability_curve([2.0, 3.0, 10.0], [4.0, 2.0, 9.0], scale=UNIT, bins=2)
    assert [b.n for b in c.bins] == [2, 1]
    assert c.bins[0].residual_sd == pytest.approx(math.sqrt(4.5))
    assert math.isnan(c.bins[1].residual_sd)
    assert c.pooled_residual_sd == pytest.approx(math.sqrt(4.5))
    expected = math.sqrt(2.0 / math.pi) * math.sqrt(4.5) * (math.sqrt(2.0) + 1.0) / 3.0
    assert c.null_floor == pytest.approx(expected)
    assert any("pooled within-bin residual SD" in n for n in c.notes)


def test_sparse_bins_are_named() -> None:
    """Bins below the sparse threshold are called out rather than quietly averaged in."""
    judge = [1.0, 2.0] + [8.0] * 20
    human = [2.0, 1.0] + [7.0] * 20
    c = reliability_curve(judge, human, scale=UNIT, bins=3)
    assert SPARSE_BIN == 5
    assert c.sparse_bins == (0,)
    assert any("fewer than 5 items" in n for n in c.notes)


def test_folded_normal_mean_matches_its_two_closed_form_endpoints() -> None:
    """``E|N(g, s^2)|`` at ``g = 0`` is ``s sqrt(2/pi)``, and it is asymptotic to ``g`` from above.

    The zero-gap value is the null floor's summand, which is what ties the two together: the
    floor is this function evaluated at a true gap of zero, and nowhere else.

    Hand values at ``s = 1``, from ``s sqrt(2/pi) exp(-g^2/2s^2) + g erf(g / (s sqrt 2))``:
    ``g = 0`` gives 0.7978845608; ``g = 1`` gives ``0.4839414 + 0.6826895 = 1.1666309``;
    ``g = 3`` gives ``0.0088637 + 2.9919006 = 3.0007643``. The bias -- the value minus
    ``g`` -- therefore runs 0.7979, 0.1666, 0.0008: it is the floor only at zero.
    """
    assert folded_normal_mean(0.0, 1.0) == pytest.approx(math.sqrt(2.0 / math.pi))
    assert folded_normal_mean(1.0, 1.0) == pytest.approx(1.1666309, abs=5e-7)
    assert folded_normal_mean(3.0, 1.0) == pytest.approx(3.0007643, abs=5e-7)
    assert folded_normal_mean(-2.0, 1.5) == folded_normal_mean(2.0, 1.5)
    assert folded_normal_mean(4.0, 0.0) == pytest.approx(4.0)
    # Strictly increasing in the gap, and always above it.
    values = [folded_normal_mean(g, 1.0) for g in np.linspace(0.0, 8.0, 60)]
    assert all(b > a for a, b in itertools.pairwise(values))
    for g in np.linspace(0.0, 8.0, 40):
        assert folded_normal_mean(float(g), 1.0) >= g


@pytest.mark.parametrize("s", [0.05, 0.5, 1.0, 3.0])
@pytest.mark.parametrize("g", [0.0, 0.3, 1.0, 4.0, 12.0])
def test_inverting_the_folded_normal_mean_round_trips(g: float, s: float) -> None:
    """``invert(mean(g, s), s) == g`` wherever the inverse exists, and 0 where it does not."""
    observed = folded_normal_mean(g, s)
    recovered = invert_folded_normal(observed, s)
    if observed > folded_normal_mean(0.0, s):
        assert recovered == pytest.approx(g, abs=1e-6)
    else:
        assert recovered == 0.0


def test_a_bin_quieter_than_noise_is_corrected_to_zero_not_to_a_negative_gap() -> None:
    """Below the calibrated bin's own expected gap the moment equation has no solution."""
    assert invert_folded_normal(0.1, 1.0) == 0.0
    assert invert_folded_normal(0.0, 1.0) == 0.0
    assert 0.0 < invert_folded_normal(2.0, 1.0) < 2.0


@pytest.mark.parametrize("scheme", list(BinScheme))
@pytest.mark.parametrize("offset", [0.0, 0.4, 1.2])
def test_the_debiased_ece_is_always_inside_the_excess_to_ece_sandwich(
    scheme: BinScheme, offset: float
) -> None:
    """``excess <= debiased_ece <= ece``, because the per-bin correction is at most the floor's.

    The correction removes ``|observed| - invert(|observed|)``, which is the estimator's bias at
    the inferred gap; that bias is largest at a true gap of zero, where it is exactly the floor's
    summand for the bin. So the debiased ECE can never fall below ``ece - floor``, and since the
    correction is non-negative it can never rise above ``ece``.
    """
    rng = np.random.default_rng(int(1000 * offset) + len(scheme.value))
    judge, human = _perfectly_calibrated(500, rng, offset=offset)
    c = reliability_curve(judge, human, scale=UNIT, bins=8, scheme=scheme)
    assert c.excess - 1e-9 <= c.debiased_ece <= c.ece + 1e-9


def test_the_excess_reaches_zero_on_a_calibrated_judge_and_the_debiased_ece_does_not() -> None:
    """The reason both ship, stated as a measurement.

    400 replications of a judge calibrated by construction, 400 items, ten bins. The excess
    averages to zero -- that is the statistic for *is there anything here*. The debiased estimate
    averages to about 0.045 rather than 0, because inverting a moment equation on one observation
    per bin is not an unbiased operation: it cuts the artefact by roughly 40% and does not remove
    it. Reporting only the debiased number would hand a perfectly calibrated judge a positive
    miscalibration, which is the failure the floor exists to prevent.
    """
    rng = np.random.default_rng(20260816)
    eces, floors, excesses, debiased = [], [], [], []
    for _ in range(400):
        judge, human = _perfectly_calibrated(400, rng)
        c = reliability_curve(judge, human, scale=UNIT, bins=10)
        eces.append(c.ece)
        floors.append(c.null_floor)
        excesses.append(c.excess)
        debiased.append(c.debiased_ece)
    assert float(np.mean(eces)) == pytest.approx(float(np.mean(floors)), rel=0.05)
    assert abs(float(np.mean(excesses))) < 0.01
    assert 0.3 < float(np.mean(debiased)) / float(np.mean(eces)) < 0.8


# --------------------------------------------------------------------------------------
# Bootstrap and the sensitivity strip
# --------------------------------------------------------------------------------------


def test_ece_interval_is_reproducible_and_brackets_the_point() -> None:
    """Same seed, same interval; and the point estimate is the curve's own ECE."""
    rng = np.random.default_rng(808)
    judge, human = _perfectly_calibrated(300, rng, offset=0.6)
    kwargs = {"scale": UNIT, "bins": 10, "n_resamples": 500}
    a = ece_interval(judge, human, seed=1, **kwargs)  # type: ignore[arg-type]
    b = ece_interval(judge, human, seed=1, **kwargs)  # type: ignore[arg-type]
    c = ece_interval(judge, human, seed=2, **kwargs)  # type: ignore[arg-type]
    curve = reliability_curve(judge, human, scale=UNIT, bins=10)
    assert a.point == pytest.approx(curve.ece)
    assert np.array_equal(a.replicates, b.replicates)
    assert not np.array_equal(a.replicates, c.replicates)
    assert a.low <= a.point <= a.high
    assert a.n_units == 300
    assert a.n_resamples == 500


def test_the_default_tail_is_reported_at_the_null_floor() -> None:
    """``P(ECE < floor)`` ships by default, and separates a calibrated judge from a biased one.

    For the perfectly calibrated judge the observed ECE sits at the floor, so a substantial share
    of resamples fall below it. For a judge with a 1.5-point offset, none do.
    """
    rng = np.random.default_rng(2718)
    judge, human = _perfectly_calibrated(400, rng)
    clean = ece_interval(judge, human, scale=UNIT, bins=10, n_resamples=500)
    floor = reliability_curve(judge, human, scale=UNIT, bins=10).null_floor
    assert clean.tail_probabilities[0][0] == pytest.approx(floor)
    assert clean.tail_probabilities[0][1] > 0.1

    judge, human = _perfectly_calibrated(400, rng, offset=1.5)
    biased = ece_interval(judge, human, scale=UNIT, bins=10, n_resamples=500)
    assert biased.tail_probabilities[0][1] == pytest.approx(0.0)


def test_the_bootstrap_rebins_rather_than_freezing_the_partition() -> None:
    """Under equal-mass binning the replicates vary; a frozen partition is a different estimator.

    A resample of a discrete score distribution changes the tie-group counts, which moves the
    equal-mass boundaries. If the boundaries were held fixed the replicate spread would be too
    narrow, so the check is that resampling produces more than a handful of distinct values.
    """
    rng = np.random.default_rng(6)
    judge, human = _perfectly_calibrated(200, rng, offset=0.5)
    r = ece_interval(judge, human, scale=UNIT, bins=4, scheme="equal_mass", n_resamples=400)
    assert np.unique(r.replicates).size > 100
    assert r.high > r.low


def test_bin_sensitivity_saturates_on_a_discrete_judge() -> None:
    """On integer scores, bin counts above the number of distinct scores buy nothing.

    The calibration literature's warning that ECE grows with bin count is a continuous-score
    phenomenon. A judge emitting seven distinct scores has seven tie groups, so equal-mass binning
    caps at seven bins and every larger request returns the same ECE -- the honest answer, and one
    worth printing rather than letting a reader believe a 50-bin ECE was computed.
    """
    rng = np.random.default_rng(1234)
    judge, human = _perfectly_calibrated(600, rng, offset=0.4)
    assert np.unique(judge).size == 7
    strip = bin_sensitivity(judge, human, scale=UNIT, scheme="equal_mass")
    assert [r.n_bins_requested for r in strip.rows] == list(DEFAULT_SENSITIVITY_BINS)
    assert max(r.n_bins_used for r in strip.rows) == 7
    tail = [r for r in strip.rows if r.n_bins_requested >= 10]
    assert len({round(r.ece, 12) for r in tail}) == 1
    assert "ECE vs bin count" in strip.summary()


def test_bin_sensitivity_grows_on_a_continuous_judge() -> None:
    """With continuous scores, more bins means fewer items each means a larger ECE for free.

    The judge here is calibrated by construction, so every point on the strip is bias. The excess
    stays near zero across the strip while the ECE climbs, which is precisely the separation the
    floor exists to make.
    """
    rng = np.random.default_rng(20260816)
    judge = rng.uniform(0.0, 1.0, size=800)
    human = judge + rng.normal(0.0, 0.08, size=800)
    scale = ScaleMap.identity(-1.0, 2.0)
    strip = bin_sensitivity(judge, human, scale=scale, bin_counts=(2, 10, 50))
    eces = [r.ece for r in strip.rows]
    assert eces[0] < eces[1] < eces[2]
    assert eces[2] > 4.0 * eces[0]
    # The ECE more than quadruples across the strip; the excess never leaves a band around zero
    # half as wide as the largest ECE on it. That contrast is the whole argument for the floor.
    for row in strip.rows:
        assert abs(row.excess) < 0.5 * eces[2]


def test_the_strip_never_prints_a_bare_nan_floor() -> None:
    """Found by driving four items through the strip, not by the suite.

    Fine binning on few items is exactly where every bin holds one item and the floor stops
    existing, so a strip is the *common* place for an undefined floor rather than an exotic one.
    It printed ``nan`` and ``+nan`` in two columns, which reads as a broken tool rather than as a
    fact about the data. Now ``--`` with a line saying why.
    """
    strip = bin_sensitivity(
        [1.0, 4.0, 7.0, 10.0], [1.0, 5.0, 6.0, 10.0], scale=UNIT, bin_counts=(1, 4, 20)
    )
    text = strip.summary()
    assert "nan" not in text
    assert text.count("--") >= 4
    assert strip.rows_without_a_floor == (4, 20)
    assert "every bin there held a single item" in text

    # And when no row has a floor at all, the spread line says so instead of printing an empty
    # range: min() over an empty sequence is the other way this used to break.
    none = bin_sensitivity(
        [1.0, 4.0, 7.0, 10.0], [1.0, 5.0, 6.0, 10.0], scale=UNIT, bin_counts=(4, 20)
    )
    assert "no row had a floor" in none.summary()
    assert "nan" not in none.summary()


def test_sensitivity_and_curve_round_trip_to_dict() -> None:
    """Both machine views are JSON-serialisable and carry the numbers the summary prints."""
    import json

    rng = np.random.default_rng(77)
    judge, human = _perfectly_calibrated(120, rng, offset=0.5)
    curve = reliability_curve(judge, human, scale=UNIT, bins=5)
    strip = bin_sensitivity(judge, human, scale=UNIT, bin_counts=(2, 5))
    payload = json.loads(json.dumps({"curve": curve.to_dict(), "strip": strip.to_dict()}))
    assert payload["curve"]["ece"] == pytest.approx(curve.ece)
    assert payload["curve"]["signed_bias"] == pytest.approx(curve.signed_bias)
    assert len(payload["curve"]["bins"]) == curve.n_bins_used
    assert payload["curve"]["scale"]["description"] == UNIT.describe()
    assert len(payload["strip"]["rows"]) == 2


# --------------------------------------------------------------------------------------
# Edge cases are named behaviours, not crashes
# --------------------------------------------------------------------------------------


def test_a_single_item_reports_rather_than_crashing() -> None:
    """One item: a gap exists, a floor does not, and the summary prints no bare ``nan`` gap."""
    c = reliability_curve([8.0], [5.0], scale=UNIT, bins=4)
    assert c.n_items == 1
    assert c.ece == pytest.approx(3.0)
    assert c.signed_bias == pytest.approx(3.0)
    assert math.isnan(c.null_floor)
    assert any("null floor is undefined" in n for n in c.notes)


def test_one_bin_is_the_signed_bias() -> None:
    """With a single bin the ECE is the absolute signed bias, since there is nothing to cancel."""
    rng = np.random.default_rng(3)
    judge, human = _perfectly_calibrated(200, rng, offset=0.9)
    c = reliability_curve(judge, human, scale=UNIT, bins=1)
    assert c.ece == pytest.approx(abs(c.signed_bias))


@pytest.mark.parametrize(
    ("judge", "human", "message"),
    [
        ([1.0, 2.0], [1.0], "pair up"),
        ([], [], "at least one item"),
        ([1.0, float("nan")], [1.0, 2.0], "finite"),
        ([1.0, 11.0], [1.0, 2.0], "judge scores must lie"),
        ([1.0, 2.0], [1.0, 12.0], "human labels must lie"),
    ],
)
def test_bad_input_is_rejected_with_a_reason(
    judge: list[float], human: list[float], message: str
) -> None:
    with pytest.raises(DataError, match=message):
        reliability_curve(judge, human, scale=UNIT, bins=3)


@pytest.mark.parametrize("bins", [0, -1])
def test_non_positive_bin_counts_are_rejected(bins: int) -> None:
    with pytest.raises(DataError, match="at least 1"):
        reliability_curve(WORKED_JUDGE, WORKED_HUMAN, scale=UNIT, bins=bins)


def test_empty_sensitivity_strip_is_rejected() -> None:
    with pytest.raises(DataError, match="at least one bin count"):
        bin_sensitivity(WORKED_JUDGE, WORKED_HUMAN, scale=UNIT, bin_counts=())


def test_zero_resamples_is_rejected() -> None:
    with pytest.raises(DataError, match="n_resamples must be at least 1"):
        ece_interval(WORKED_JUDGE, WORKED_HUMAN, scale=UNIT, bins=2, n_resamples=0)


def test_a_constant_judge_score_is_one_bin_under_equal_mass() -> None:
    """Every item scored 8: one tie group, so one bin, whatever was requested."""
    c = reliability_curve([8.0] * 10, [6.0] * 10, scale=UNIT, bins=10, scheme="equal_mass")
    assert c.n_bins_used == 1
    assert c.n_distinct == 1
    assert c.ece == pytest.approx(2.0)
    assert c.bins[0].residual_sd == pytest.approx(0.0)
    assert c.null_floor == pytest.approx(0.0)
    assert c.excess == pytest.approx(2.0)


def test_summary_renders_on_every_degenerate_shape() -> None:
    """No shape in this file renders a bare ``nan`` where a number is expected."""
    shapes = [
        reliability_curve([8.0], [5.0], scale=UNIT, bins=4),
        reliability_curve([8.0] * 4, [8.0] * 4, scale=UNIT, bins=10, scheme="equal_mass"),
        reliability_curve([2.0, 5.0, 9.0], [3.0, 4.0, 8.0], scale=UNIT, bins=3),
        reliability_curve(WORKED_JUDGE, WORKED_HUMAN, scale=UNIT, bins=25),
    ]
    for c in shapes:
        text = c.summary()
        assert "empty" in text or "n=" in text
        for line in text.splitlines():
            if "gap" in line and "note:" not in line:
                assert "nan" not in line


def test_the_uniform_offset_note_is_based_on_what_removing_the_offset_leaves() -> None:
    """A "mostly a uniform offset" note must mean subtracting the offset removes most of the ECE.

    The old rule, |signed bias| > 0.75 ECE, tests whether the gaps share
    a sign, not whether they are uniform. A pure slope fired it, and on the five-item worked
    example it fired right beside "these data do not demonstrate miscalibration" -- where
    subtracting the offset *raises* ECE.

    Worked by hand, pure slope: judge = human + (human - 1)/3 on human labels 1, 4, 7, 10 (ten
    of each), one bin per score. Gaps are 0, 1, 2, 3; ECE = signed bias = (0+1+2+3)/4 = 1.5.
    Removing the offset leaves |0-1.5|, |1-1.5|, |2-1.5|, |3-1.5| -> mean 1.0, two thirds of
    the ECE: a constant correction would not fix this judge.
    """
    human = np.repeat([1.0, 4.0, 7.0, 10.0], 10)
    judge = human + (human - 1.0) / 3.0
    scale = ScaleMap.identity(1.0, 13.0)
    c = reliability_curve(judge, human, scale=scale, bins=4, scheme="equal_mass")
    assert c.ece == pytest.approx(1.5)
    assert c.signed_bias == pytest.approx(1.5)
    assert c.offset_residual_ece == pytest.approx(1.0)
    assert not any("mostly a uniform offset" in n for n in c.notes)
    assert any("not uniform" in n and "1.0000" in n for n in c.notes)

    # The five-item worked example: no miscalibration demonstrated, so no offset reading at all.
    w = reliability_curve(WORKED_JUDGE, WORKED_HUMAN, scale=UNIT, bins=2, scheme="equal_mass")
    assert any("do not demonstrate miscalibration" in n for n in w.notes)
    assert not any("offset" in n for n in w.notes)
