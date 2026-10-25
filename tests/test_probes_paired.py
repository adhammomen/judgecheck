"""The paired score-difference arm and the exposure-weighted slope family.

Every expected value here is derived inline in the test's docstring, per ``DESIGN.md`` 9.2.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable

import numpy as np
import numpy.typing as npt
import pytest

from judgecheck.data import DataError
from judgecheck.probes.paired import (
    PairedShift,
    PairedTrial,
    SlopeWeighting,
    exposure_weighted_slope,
    paired_bootstrap,
    paired_differences,
    paired_shift,
)

# --------------------------------------------------------------------------- slope identities


def test_exponent_two_is_the_mean_of_the_per_item_ratios() -> None:
    """Differences (2, 1) at exposures (10, 100): mean(d/e) = (0.2 + 0.01)/2 = 0.105.

    Via the weighted form with w = e^-2: sum(w e d) = 2/10 + 1/100 = 0.21 and
    sum(w e^2) = 1 + 1 = 2, so b = 0.105. Same number, and that is the point.
    """
    d = [2.0, 1.0]
    e = [10.0, 100.0]
    naive = float(np.mean(np.asarray(d) / np.asarray(e)))
    assert naive == pytest.approx(0.105)
    assert float(exposure_weighted_slope(d, e, exponent=2.0)) == pytest.approx(0.105, abs=1e-15)


def test_exponent_one_is_the_ratio_of_the_totals() -> None:
    """Differences (2, 1) at exposures (10, 100): sum(d)/sum(e) = 3/110 = 0.02727...

    Via w = e^-1: sum(w e d) = 2 + 1 = 3 and sum(w e^2) = 10 + 100 = 110.
    """
    value = float(exposure_weighted_slope([2.0, 1.0], [10.0, 100.0], exponent=1.0))
    assert value == pytest.approx(3.0 / 110.0, abs=1e-15)


def test_exponent_zero_is_least_squares_through_the_origin() -> None:
    """Differences (2, 1) at exposures (10, 100): sum(e d)/sum(e^2) = 120/10100."""
    value = float(exposure_weighted_slope([2.0, 1.0], [10.0, 100.0], exponent=0.0))
    assert value == pytest.approx(120.0 / 10100.0, abs=1e-15)


def test_the_three_named_weightings_are_one_estimator_at_three_exponents() -> None:
    """Each :class:`SlopeWeighting` reproduces its closed form on randomised data.

    This is the identity the module's whole framing rests on: if it failed, "three estimators,
    one weighting choice" would be a story rather than a fact.
    """
    rng = np.random.default_rng(11)
    for _ in range(50):
        n = int(rng.integers(2, 30))
        d = rng.normal(0.0, 1.5, size=n)
        e = rng.uniform(1.0, 200.0, size=n)
        closed = {
            SlopeWeighting.PER_ITEM: float(np.mean(d / e)),
            SlopeWeighting.PER_UNIT: float(d.sum() / e.sum()),
            SlopeWeighting.LEAST_SQUARES: float((d * e).sum() / (e * e).sum()),
        }
        for weighting, expected in closed.items():
            got = float(exposure_weighted_slope(d, e, exponent=weighting.exponent))
            assert got == pytest.approx(expected, rel=1e-12, abs=1e-15)


def test_the_slope_minimises_its_weighted_squared_error() -> None:
    """The returned b is the stationary point of sum w (d - b e)^2 for arbitrary k.

    The gradient is -2 sum w e (d - b e); asserting it vanishes checks the algebra in the
    docstring rather than re-deriving the same formula in the test.
    """
    rng = np.random.default_rng(12)
    d = rng.normal(0.0, 1.0, size=15)
    e = rng.uniform(2.0, 90.0, size=15)
    for k in (-0.5, 0.0, 0.7, 1.0, 2.0, 3.0):
        b = float(exposure_weighted_slope(d, e, exponent=k))
        w = e**-k
        gradient = float((-2.0 * w * e * (d - b * e)).sum())
        scale = float((2.0 * w * e * e).sum())
        assert abs(gradient) / scale < 1e-12


def test_equal_exposures_collapse_the_three_weightings_to_one_number() -> None:
    """With every e equal to 40, all three reduce to mean(d)/40 exactly.

    A fixture that pads every item by the same amount therefore cannot distinguish them, which
    is a design fact worth having pinned: the dose range is what makes the choice matter.
    """
    d = np.array([1.0, -2.0, 0.5, 3.0])
    e = np.full(4, 40.0)
    expected = float(d.mean() / 40.0)
    for weighting in SlopeWeighting:
        got = float(exposure_weighted_slope(d, e, exponent=weighting.exponent))
        assert got == pytest.approx(expected, rel=1e-14)


def test_the_weightings_separate_by_the_dose_range_when_the_effect_is_concentrated() -> None:
    """One lightly-dosed item carrying the whole effect moves per_item, not least_squares.

    d = (1, 0, 0), e = (4, 94, 94). per_item = (0.25 + 0 + 0)/3 = 1/12 = 0.08333;
    per_unit = 1/192 = 0.005208; least_squares = 4/(16 + 2*8836) = 4/17688 = 0.000226.
    The first is 368 times the third, from one item the manipulation barely dosed.
    """
    d = [1.0, 0.0, 0.0]
    e = [4.0, 94.0, 94.0]
    per_item = float(exposure_weighted_slope(d, e, exponent=2.0))
    per_unit = float(exposure_weighted_slope(d, e, exponent=1.0))
    ols = float(exposure_weighted_slope(d, e, exponent=0.0))
    assert per_item == pytest.approx(1.0 / 12.0)
    assert per_unit == pytest.approx(1.0 / 192.0)
    assert ols == pytest.approx(4.0 / 17688.0)
    assert per_item / ols == pytest.approx(17688.0 / 48.0)


def test_the_slope_reduces_over_rows_for_two_dimensional_input() -> None:
    """A (rows, n) input returns one slope per row, matching the 1-D call on each row."""
    rng = np.random.default_rng(13)
    d = rng.normal(size=(7, 9))
    e = rng.uniform(1.0, 50.0, size=(7, 9))
    rows = exposure_weighted_slope(d, e, exponent=1.0)
    assert rows.shape == (7,)
    for i in range(7):
        assert rows[i] == pytest.approx(float(exposure_weighted_slope(d[i], e[i], exponent=1.0)))


@pytest.mark.parametrize(
    ("d", "e", "message"),
    [
        ([1.0, 2.0], [1.0], "same shape"),
        ([], [], "at least one pair"),
        ([1.0, 2.0], [1.0, 0.0], "strictly positive"),
        ([1.0, 2.0], [1.0, -3.0], "strictly positive"),
    ],
)
def test_the_slope_refuses_malformed_input(d: list[float], e: list[float], message: str) -> None:
    with pytest.raises(DataError, match=message):
        exposure_weighted_slope(d, e, exponent=1.0)


# --------------------------------------------------------------------------- paired bootstrap


def _mean_of(
    values: npt.NDArray[np.float64],
) -> Callable[[npt.NDArray[np.intp]], npt.NDArray[np.float64]]:
    """Return a statistic callable computing the resampled mean of ``values``."""

    def statistic(draws: npt.NDArray[np.intp]) -> npt.NDArray[np.float64]:
        return np.asarray(values[draws].mean(axis=-1), dtype=np.float64)

    return statistic


def test_the_bootstrap_point_estimate_is_the_statistic_on_the_observed_items() -> None:
    """The point comes from the identity index, not from the replicates' mean."""
    values = np.array([1.0, 2.0, 3.0, 10.0])
    result = paired_bootstrap(_mean_of(values), 4, n_resamples=200, seed=1)
    assert result.point == pytest.approx(4.0)
    assert result.n_units == 4
    assert result.n_resamples == 200
    assert result.replicates.size == 200


def test_the_bootstrap_is_reproducible_from_its_seed() -> None:
    """Same seed, same replicates -- to the last bit, so artifacts are byte-reproducible."""
    values = np.array([0.5, -1.0, 2.0, 0.0, 3.5])
    a = paired_bootstrap(_mean_of(values), 5, n_resamples=300, seed=7)
    b = paired_bootstrap(_mean_of(values), 5, n_resamples=300, seed=7)
    c = paired_bootstrap(_mean_of(values), 5, n_resamples=300, seed=8)
    assert np.array_equal(a.replicates, b.replicates)
    assert not np.array_equal(a.replicates, c.replicates)


def test_the_bootstrap_blocks_without_changing_the_replicate_count() -> None:
    """A run longer than one internal block still returns exactly ``n_resamples`` values.

    The block loop exists to bound memory; a boundary bug there would silently truncate or
    duplicate replicates, which no interval would look wrong for.
    """
    values = np.arange(6, dtype=np.float64)
    result = paired_bootstrap(_mean_of(values), 6, n_resamples=1300, seed=3)
    assert result.replicates.size == 1300
    assert np.isfinite(result.replicates).all()


def test_degenerate_resamples_are_counted_and_excluded() -> None:
    """A statistic returning nan on some resamples is reported, never silently averaged away."""

    def statistic(draws: npt.NDArray[np.intp]) -> npt.NDArray[np.float64]:
        # nan whenever the resample happens to contain no copy of item 0.
        has_zero = (draws == 0).any(axis=-1)
        return np.where(has_zero, 1.0, np.nan)

    result = paired_bootstrap(statistic, 4, n_resamples=500, seed=5)
    assert 0 < result.n_degenerate < 500
    assert result.low == pytest.approx(1.0)


def test_the_bootstrap_interval_brackets_the_point_for_a_symmetric_statistic() -> None:
    """A percentile interval on the mean of a large symmetric sample contains that mean."""
    rng = np.random.default_rng(21)
    values = rng.normal(0.0, 1.0, size=400)
    result = paired_bootstrap(_mean_of(values), 400, n_resamples=1000, seed=2)
    assert result.low < result.point < result.high


def test_the_bootstrap_reports_the_mass_below_zero() -> None:
    """The default threshold is 0.0: for an effect, the wrong-sign tail is the useful tail."""
    values = np.array([0.2, 0.1, -0.05, 0.3, 0.15, 0.05, -0.1, 0.25])
    result = paired_bootstrap(_mean_of(values), 8, n_resamples=2000, seed=4)
    thresholds = dict(result.tail_probabilities)
    assert set(thresholds) == {0.0}
    assert 0.0 <= thresholds[0.0] < 0.2


@pytest.mark.parametrize(
    ("n_pairs", "n_resamples", "confidence", "message"),
    [
        (0, 100, 0.95, "at least one pair"),
        (4, 0, 0.95, "n_resamples"),
        (4, 100, 1.5, "confidence"),
    ],
)
def test_the_bootstrap_refuses_malformed_designs(
    n_pairs: int, n_resamples: int, confidence: float, message: str
) -> None:
    values = np.ones(max(n_pairs, 1))
    with pytest.raises(DataError, match=message):
        paired_bootstrap(
            _mean_of(values),
            n_pairs,
            n_resamples=n_resamples,
            confidence=confidence,
        )


def test_a_statistic_returning_the_wrong_shape_is_an_error_not_a_broadcast() -> None:
    """Returning one value for a block of rows would silently become an interval of width 0."""

    def statistic(draws: npt.NDArray[np.intp]) -> npt.NDArray[np.float64]:
        return np.asarray(0.0)

    with pytest.raises(DataError, match="one value per resample"):
        paired_bootstrap(statistic, 3, n_resamples=10)


# --------------------------------------------------------------------------- pairs and arms


def test_paired_trial_rejects_non_finite_scores() -> None:
    with pytest.raises(DataError, match="must be finite"):
        PairedTrial("a", float("nan"), 3.0)


def test_paired_trial_difference_is_treated_minus_baseline() -> None:
    assert PairedTrial("a", 3.0, 4.5).difference == pytest.approx(1.5)


def test_duplicate_items_are_refused_rather_than_averaged() -> None:
    """Two rows for one item are a stability question, not two pairs."""
    trials = [PairedTrial("a", 1.0, 2.0), PairedTrial("a", 1.0, 3.0)]
    with pytest.raises(DataError, match="duplicate item"):
        paired_differences(trials)


def test_an_empty_probe_is_refused() -> None:
    with pytest.raises(DataError, match="at least one trial"):
        paired_differences([])


def _shift_from(
    differences: list[float],
    *,
    n_resamples: int = 500,
    warn_exclusion_above: float | None = None,
) -> PairedShift:
    """Build a :func:`paired_shift` over items whose baseline is zero."""
    trials = [PairedTrial(f"i{i:02d}", 0.0, d) for i, d in enumerate(differences)]
    return paired_shift(
        trials,
        manipulation="test manipulation",
        direction_estimand="P(treated higher | scores differ)",
        n_resamples=n_resamples,
        warn_exclusion_above=warn_exclusion_above,
    )


def test_the_two_arms_are_computed_from_the_same_pairs() -> None:
    """Differences (1, 1, 1, 0, -1): 3 higher, 1 lower, 1 unmoved; mean = 2/5 = 0.4.

    The direction arm is 3 of 4 (the unmoved item excluded), whose two-sided exact p-value is
    2 * P(X >= 3 | n = 4, p = 1/2) = 2 * (4 + 1)/16 = 0.625.
    """
    shift = _shift_from([1.0, 1.0, 1.0, 0.0, -1.0], n_resamples=500)
    assert shift.n_higher == 3
    assert shift.n_lower == 1
    assert shift.n_unmoved == 1
    assert shift.direction.n_pairs == 4
    assert shift.direction.p_value == pytest.approx(0.625)
    assert shift.mean_difference == pytest.approx(0.4)
    assert shift.unmoved_rate == pytest.approx(0.2)


def test_the_difference_sd_is_the_sample_sd_of_the_differences() -> None:
    """Differences (1, 1, 1, 0, -1): mean 0.4, deviations (0.6, 0.6, 0.6, -0.4, -1.4).

    Sum of squares = 3(0.36) + 0.16 + 1.96 = 3.2, over n - 1 = 4, so sd = sqrt(0.8).
    """
    shift = _shift_from([1.0, 1.0, 1.0, 0.0, -1.0], n_resamples=100)
    assert shift.difference_sd == pytest.approx(math.sqrt(0.8))


def test_a_consistent_tiny_effect_fires_the_direction_arm_and_not_the_mean() -> None:
    """18 items at +0.1 and 2 at -2.0: 18/20 higher (p = 0.0004) but a mean of -0.11.

    The direction arm rejects; the bootstrap interval on the mean straddles zero, because two
    large negative items dominate it and whether a resample draws them decides the sign. This is
    the disagreement the class documents, and it is a result about the judge -- an effect that is
    consistent in direction and dominated in magnitude by a minority -- rather than a bug.
    """
    shift = _shift_from([0.1] * 18 + [-2.0, -2.0], n_resamples=4000)
    assert shift.direction.is_significant
    assert shift.direction.rate == pytest.approx(0.9)
    assert shift.mean_difference == pytest.approx(-0.11)
    assert shift.crosses_zero
    assert shift.arms_disagree
    assert any("consistent" in n for n in shift.notes)


def test_a_large_effect_on_a_minority_fires_the_mean_and_not_the_direction_arm() -> None:
    """4 items at +5.0 and 16 at 0.0: mean 1.0, but the direction arm has only 4 pairs.

    Four of four is the most one-sided outcome available and its two-sided exact p-value is
    2/16 = 0.125, so it cannot reject at 0.05. The bootstrap interval on the mean excludes zero
    because a resample containing none of the four nonzero items has probability
    (16/20)^20 = 0.8^20 = 0.0115, which is below the 0.025 percentile the lower bound sits at.
    """
    assert pytest.approx(0.011529215, abs=1e-9) == 0.8**20
    shift = _shift_from([5.0] * 4 + [0.0] * 16, n_resamples=4000)
    assert not shift.direction.is_significant
    assert shift.direction.p_value == pytest.approx(0.125)
    assert shift.mean_difference == pytest.approx(1.0)
    assert not shift.crosses_zero
    assert shift.arms_disagree
    assert any("minority" in n for n in shift.notes)


def test_a_majority_that_moved_is_not_called_a_minority() -> None:
    """7 up, 1 down, 4 unmoved: the mean fires, the direction arm cannot, and 8 of 12 moved.

    The shipped verbosity example once printed exactly these counts and then
    the note "moves a minority of items a long way". Seven of twelve is a majority; the
    direction arm is silent because 7 of 8 has two-sided exact p = 2 * 9/256 = 0.0703, and at
    8 pairs nothing short of a rate of about 0.97 is detectable at 80% power. Non-rejection
    there is a small test, not a finding about how the effect is spread.
    """
    shift = _shift_from([1.0] * 7 + [-0.5] + [0.0] * 4, n_resamples=4000)
    assert shift.direction.p_value == pytest.approx(18 / 256)
    assert shift.arms_disagree
    assert not shift.direction.is_significant
    note = next(n for n in shift.notes if "direction arm does not reject" in n)
    assert "minority" not in note
    assert "8 of the 12" in note
    assert "too small to reject" in note


def test_agreeing_arms_do_not_report_a_disagreement() -> None:
    """A large consistent effect fires both arms, and ``arms_disagree`` stays false."""
    shift = _shift_from([2.0, 2.5, 1.8, 2.2, 2.1, 1.9, 2.4, 2.0], n_resamples=2000)
    assert shift.direction.is_significant
    assert not shift.crosses_zero
    assert not shift.arms_disagree


def test_a_quiet_probe_reports_what_it_could_have_detected() -> None:
    """No effect at all: the note must name the detectable mean, never claim no bias."""
    shift = _shift_from([0.5, -0.5, 0.4, -0.4, 0.3, -0.3], n_resamples=2000)
    assert shift.crosses_zero
    text = " ".join(shift.notes)
    assert "smallest mean detectable" in text
    assert "no bias" not in text
    assert shift.detectable_mean_difference > 0.0


def test_unmoved_items_are_reported_and_kept_in_the_mean() -> None:
    """Ties leave the direction arm and stay in the mean, where they shrink it toward zero.

    d = (2, 2, 0, 0, 0, 0): the direction arm sees 2 of 2, the mean is 4/6 = 0.6667.
    """
    shift = _shift_from([2.0, 2.0, 0.0, 0.0, 0.0, 0.0], n_resamples=500)
    assert shift.direction.n_pairs == 2
    assert shift.direction.n_excluded == 4
    assert shift.mean_difference == pytest.approx(2.0 / 3.0)
    assert any("identically" in n for n in shift.notes)


def test_the_tie_warning_fires_only_when_a_probe_asks_for_it() -> None:
    """Four of six items unmoved is 67% exclusion; the harness warns only if told to."""
    silent = _shift_from([2.0, 2.0, 0.0, 0.0, 0.0, 0.0], n_resamples=200)
    loud = _shift_from([2.0, 2.0, 0.0, 0.0, 0.0, 0.0], n_resamples=200, warn_exclusion_above=1 / 3)
    assert not any("describes that subset" in n for n in silent.direction.notes)
    assert any("describes that subset" in n for n in loud.direction.notes)


def test_the_shift_summary_and_dict_carry_both_arms() -> None:
    """The machine-readable view must round-trip through json and name both estimates."""
    shift = _shift_from([1.0, 1.0, 1.0, 0.0, -1.0], n_resamples=500)
    text = shift.summary()
    assert "mean paired difference" in text
    assert "P(treated higher | scores differ)" in text
    payload = json.loads(json.dumps(shift.to_dict()))
    assert payload["n_higher"] == 3
    assert payload["direction"]["n_pairs"] == 4
    assert payload["mean_difference"] == pytest.approx(0.4)
    assert 0.0 <= payload["mean_difference_p_below_zero"] <= 1.0


def test_a_point_interval_from_one_pair_is_labelled_arithmetic_not_evidence() -> None:
    """One pair bootstraps to ``[d, d]``, which reads as certainty and is not.

    Every resample redraws the same pair, so the interval is a restatement of the observation.
    This is the mean's version of the collapse documented for proportions at k = 0, and
    it must never be reported without the label -- an interval of width zero is the single most
    over-confident thing this package can print.
    """
    shift = _shift_from([1.0], n_resamples=200)
    assert shift.magnitude.low == shift.magnitude.high == pytest.approx(1.0)
    assert not shift.magnitude_is_informative
    assert any("arithmetic and not evidence" in n for n in shift.notes)


def test_identical_differences_are_labelled_rather_than_reported_as_precision() -> None:
    """Six pairs that all moved by +2.0 bootstrap to ``[2, 2]`` with a difference sd of zero.

    No between-item variation means nothing to resample, so the point interval is a property of
    the arithmetic. The old code said nothing here at all, because the interval excluded zero and
    so no caveat fired -- the most confident-looking output in the package came from the least
    informative input.
    """
    shift = _shift_from([2.0] * 6, n_resamples=200)
    assert shift.difference_sd == pytest.approx(0.0)
    assert not shift.crosses_zero
    assert not shift.magnitude_is_informative
    note = " ".join(shift.notes)
    assert "no between-item variation to resample" in note
    assert "nan" not in note


def test_a_dead_manipulation_does_not_report_a_nan_detectable_effect() -> None:
    """All five pairs unmoved: sd is 0, so there is no MDE, and the note must not print 'nan'."""
    shift = _shift_from([0.0] * 5, n_resamples=200)
    note = " ".join(shift.notes)
    assert "nan" not in note
    assert "no detectable effect size exists" in note


def test_a_single_pair_has_no_difference_sd_and_no_detectable_effect() -> None:
    """One pair cannot estimate a spread, so both figures are nan rather than zero."""
    shift = _shift_from([1.0], n_resamples=100)
    assert math.isnan(shift.difference_sd)
    assert math.isnan(shift.detectable_mean_difference)
