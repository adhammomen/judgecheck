"""Adjusting for a confounder measured with error: the four estimators and their four biases.

The claims under test are the probability limits derived in :mod:`judgecheck.probes.adjust`:

    ``mean(d)``            -> ``a + b Q``
    ``mean(d - h)``        -> ``a + (b - 1) Q``
    regression intercept   -> ``a + (1 - rho) b Q``
    disattenuated          -> ``a``

Each is checked two ways: exactly, on a four-item fixture whose arithmetic is written out in the
test, and in the limit, by simulating the model at a sample size where the sampling error is
small enough to distinguish the four.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from judgecheck.data import DataError
from judgecheck.probes.adjust import (
    AdjustedEffect,
    Adjustment,
    adjusted_effect,
    difference_reliability,
    difference_reliability_observed,
    simple_regression,
)

# A four-item fixture on which the judge's difference is an exact linear function of the
# covariate: d = 0.6 + 1.25 h. Every expected value below is derived from these two lines.
EXACT_A = 0.6
EXACT_B = 1.25
EXACT_H = np.array([-1.0, 0.0, 1.0, 2.0])
EXACT_D = EXACT_A + EXACT_B * EXACT_H  # [-0.65, 0.6, 1.85, 3.1]
EXACT_Q = float(EXACT_H.mean())  # 0.5


# --------------------------------------------------------------------------- simple_regression


def test_the_regression_is_the_hand_computed_line() -> None:
    """Fitted by hand on x = (1, 2, 3, 4), y = (2, 3, 5, 4).

    x_bar = 2.5, y_bar = 3.5.
    sum (x - x_bar)(y - y_bar) = (-1.5)(-1.5) + (-0.5)(-0.5) + (0.5)(1.5) + (1.5)(0.5)
                               = 2.25 + 0.25 + 0.75 + 0.75 = 4.0
    sum (x - x_bar)^2          = 2.25 + 0.25 + 0.25 + 2.25 = 5.0
    slope     = 4.0 / 5.0 = 0.8
    intercept = 3.5 - 0.8 * 2.5 = 1.5
    """
    intercept, slope = simple_regression([2.0, 3.0, 5.0, 4.0], [1.0, 2.0, 3.0, 4.0])
    assert float(slope) == pytest.approx(0.8)
    assert float(intercept) == pytest.approx(1.5)


def test_an_exact_line_is_recovered_exactly() -> None:
    intercept, slope = simple_regression(EXACT_D, EXACT_H)
    assert float(slope) == pytest.approx(EXACT_B, abs=1e-12)
    assert float(intercept) == pytest.approx(EXACT_A, abs=1e-12)


def test_the_vectorised_form_agrees_with_fitting_each_row_separately() -> None:
    """The bootstrap fits a block of resamples in one call; it must equal the loop it replaces."""
    rng = np.random.default_rng(11)
    x = rng.normal(size=(7, 40))
    y = 0.3 + 1.7 * x + rng.normal(scale=0.5, size=(7, 40))
    intercept, slope = simple_regression(y, x)
    for row in range(7):
        one_intercept, one_slope = simple_regression(y[row], x[row])
        assert float(slope[row]) == pytest.approx(float(one_slope), abs=1e-12)
        assert float(intercept[row]) == pytest.approx(float(one_intercept), abs=1e-12)


def test_a_covariate_with_no_spread_has_no_line() -> None:
    """Not a numerical accident: with every item equated there is nothing to regress on."""
    intercept, slope = simple_regression([1.0, 2.0, 3.0], [4.0, 4.0, 4.0])
    assert np.isnan(float(slope))
    assert np.isnan(float(intercept))


def test_a_single_item_has_no_line_either() -> None:
    intercept, slope = simple_regression([1.0], [4.0])
    assert np.isnan(float(slope))
    assert np.isnan(float(intercept))


def test_the_regression_refuses_mismatched_shapes() -> None:
    with pytest.raises(DataError, match="same shape"):
        simple_regression([1.0, 2.0], [1.0, 2.0, 3.0])


def test_the_regression_refuses_empty_input() -> None:
    with pytest.raises(DataError, match="at least one item"):
        simple_regression([], [])


# --------------------------------------------------------------- reliability of a difference


def test_uncorrelated_true_qualities_leave_the_difference_as_reliable_as_one_score() -> None:
    """rho_d = rho (1 - 0) / (1 - 0) = rho. The difference-score reputation is about r > 0."""
    for rho in (0.3, 0.5, 0.9, 1.0):
        assert difference_reliability(rho, 0.0) == pytest.approx(rho)


def test_positively_correlated_qualities_make_the_difference_less_reliable() -> None:
    """The case that bites: an easy item is answered well by both models."""
    values = [difference_reliability(0.8, r) for r in (0.0, 0.2, 0.4, 0.6, 0.8, 0.95)]
    assert values == sorted(values, reverse=True)
    assert values[0] == pytest.approx(0.8)
    assert values[-1] < 0.2


def test_negatively_correlated_qualities_make_it_more_reliable() -> None:
    assert difference_reliability(0.6, -0.5) > 0.6


def test_the_reliability_of_a_difference_is_hand_computable() -> None:
    """At rho = 0.8 and r = 0.5: 0.8 * 0.5 / (1 - 0.4) = 0.4 / 0.6 = 2/3."""
    assert difference_reliability(0.8, 0.5) == pytest.approx(2.0 / 3.0)


def test_the_observed_form_is_hand_computable() -> None:
    """At rho = 0.8 and r_obs = 0.5: (0.8 - 0.5) / (1 - 0.5) = 0.6."""
    assert difference_reliability_observed(0.8, 0.5) == pytest.approx(0.6)


def test_the_two_routes_to_the_difference_reliability_agree() -> None:
    """The model implies r_obs = r * rho, and under that the two formulas are one formula.

    They are written independently -- ``rho (1 - r) / (1 - r rho)`` from the variance
    components, ``(rho - r_obs) / (1 - r_obs)`` from observables -- so agreeing on a grid is a
    check on both.
    """
    for rho in (0.2, 0.5, 0.75, 0.9, 1.0):
        for r in (-0.8, -0.3, 0.0, 0.25, 0.6, 0.9):
            assert difference_reliability(rho, r) == pytest.approx(
                difference_reliability_observed(rho, r * rho), abs=1e-12
            )


def test_the_reliabilities_refuse_impossible_arguments() -> None:
    with pytest.raises(DataError, match=r"score_reliability must lie in \(0, 1]"):
        difference_reliability(0.0, 0.5)
    with pytest.raises(DataError, match=r"true_correlation must lie in \[-1, 1\)"):
        difference_reliability(0.5, 1.0)
    with pytest.raises(DataError, match=r"observed_correlation must lie in \[-1, 1\)"):
        difference_reliability_observed(0.5, -1.5)


def test_an_observed_correlation_above_the_reliability_is_refused() -> None:
    """It implies r >= 1: the two scores share more variance than either measures reliably."""
    with pytest.raises(DataError, match="no reliable variance left"):
        difference_reliability_observed(0.5, 0.6)


# ------------------------------------------------------------------ the four estimates, exactly


def _exact_effect(reliability: float | None) -> AdjustedEffect:
    """The four-item exact fixture, run through the adjustment."""
    return adjusted_effect(
        EXACT_D,
        EXACT_H,
        estimand="test",
        covariate_name="covariate",
        reliability=reliability,
        n_resamples=200,
        seed=3,
    )


def test_the_four_estimates_are_the_four_formulas_on_an_exact_fixture() -> None:
    """Set d = 0.6 + 1.25 h on h = (-1, 0, 1, 2), so Q = mean(h) = 0.5 and the noise is zero.

    unadjusted  = mean(d)              = 0.6 + 1.25 * 0.5      = 1.225
    fixed_slope = mean(d) - mean(h)    = 1.225 - 0.5           = 0.725  = a + (b - 1) Q
    regression  = intercept of an exact line                   = 0.6    = a
    disattenuated at rho = 1 is the regression intercept unchanged.
    """
    effect = _exact_effect(1.0)
    assert effect.unadjusted.point == pytest.approx(1.225)
    assert effect.fixed_slope.point == pytest.approx(0.725)
    assert effect.fixed_slope.point == pytest.approx(EXACT_A + (EXACT_B - 1.0) * EXACT_Q)
    assert effect.regression.point == pytest.approx(EXACT_A, abs=1e-12)
    assert effect.slope.point == pytest.approx(EXACT_B, abs=1e-12)
    assert effect.disattenuated is not None
    assert effect.disattenuated.point == pytest.approx(EXACT_A, abs=1e-12)


def test_the_fixed_slope_arm_is_exactly_the_unadjusted_arm_minus_the_covariate_mean() -> None:
    effect = _exact_effect(None)
    assert effect.fixed_slope.point == pytest.approx(
        effect.unadjusted.point - effect.covariate_mean, abs=1e-12
    )


def test_disattenuating_a_noiseless_covariate_over_corrects() -> None:
    """The correction assumes the reliability it is given; supplying too low a value adds bias.

    Here ``h`` is measured without error, so the honest rho is 1. At rho = 0.8 the slope is
    inflated to 1.25 / 0.8 = 1.5625 and the intercept becomes
    1.225 - 1.5625 * 0.5 = 0.44375, which is 0.156 *below* the truth of 0.6. The disattenuated
    arm is not free; it is a trade of one assumption for another.
    """
    effect = _exact_effect(0.8)
    assert effect.disattenuated_slope is not None
    assert effect.disattenuated_slope.point == pytest.approx(1.5625, abs=1e-12)
    assert effect.disattenuated is not None
    assert effect.disattenuated.point == pytest.approx(0.44375, abs=1e-12)
    assert effect.disattenuated.point < EXACT_A


def test_the_exchange_rate_is_the_disattenuated_slope_when_a_reliability_is_known() -> None:
    """The fitted slope estimates b * rho, so quoting it as b understates it by 1 - rho."""
    known = _exact_effect(0.8)
    assert known.exchange_rate == pytest.approx(1.5625, abs=1e-12)
    unknown = _exact_effect(None)
    assert unknown.exchange_rate == pytest.approx(EXACT_B, abs=1e-12)


def test_the_crossover_is_one_over_b_above_one() -> None:
    """Biases (1 - rho) b and |b - 1| cross at rho = 1 - |b - 1| / |b| = 1/b for b > 1.

    At the fitted b = 1.25 that is 0.8: below a covariate reliability of 0.8 the crude
    difference-in-differences is the *less* biased of the two adjustments.
    """
    effect = _exact_effect(1.0)
    assert effect.slope_crossover == pytest.approx(0.8, abs=1e-12)


def test_an_exchange_rate_of_one_makes_the_crossover_unreachable() -> None:
    """At b = 1 the fixed-slope arm is exactly unbiased, so nothing beats it below rho = 1.

    The crossover is ``1 - |1 - 1| / 1 = 1``, i.e. the fixed-slope arm wins at every reliability
    short of a perfectly measured covariate. An earlier draft of this test asserted 0.0, having
    read "unbeatable" off the formula in the wrong direction; the implementation was right.
    """
    effect = adjusted_effect(
        0.4 + EXACT_H,
        EXACT_H,
        estimand="test",
        covariate_name="covariate",
        reliability=1.0,
        n_resamples=100,
        seed=3,
    )
    assert effect.slope_crossover == pytest.approx(1.0, abs=1e-12)
    assert effect.scales_are_commensurate
    assert any(
        "fixed-slope adjustment is the less biased of the two cruder arms at every covariate "
        "reliability below 1" in note
        for note in effect.notes
    )


def test_a_shallow_exchange_rate_makes_the_regression_arm_win_everywhere() -> None:
    """At b = 0.4 the fixed-slope arm subtracts 2.5x too much: 1 - 0.6/0.4 = -0.5 <= 0."""
    effect = adjusted_effect(
        0.4 + 0.4 * EXACT_H,
        EXACT_H,
        estimand="test",
        covariate_name="covariate",
        reliability=1.0,
        n_resamples=100,
        seed=3,
    )
    assert effect.slope_crossover == pytest.approx(-0.5, abs=1e-12)
    assert any("at every covariate reliability" in note for note in effect.notes)


# ------------------------------------------------------------------ the four estimates, in limit


def test_the_probability_limits_hold_under_the_stated_model() -> None:
    """Simulate d = a + b q + e and h = q + u at n = 300,000 and read off all four limits.

    a = 0.6, b = 1.25, q ~ Normal(0.8, 1), u ~ Normal(0, 0.9), e ~ Normal(0, 0.4), so
    rho = Var(q) / Var(h) = 1 / (1 + 0.81) = 0.5525 and Q = 0.8.

    unadjusted    -> a + b Q            = 0.6 + 1.0             = 1.600
    fixed_slope   -> a + (b - 1) Q      = 0.6 + 0.2             = 0.800
    regression    -> a + (1 - rho) b Q  = 0.6 + 0.4475 * 1.0    = 1.048
    disattenuated -> a                                          = 0.600

    The gap between the middle two rows is the finding this module exists for: adjusting for a
    covariate of reliability 0.55 removes 55% of the confound, not all of it.
    """
    rng = np.random.default_rng(20260811)
    n, a, b, q_mean, u_sd = 300_000, 0.6, 1.25, 0.8, 0.9
    q = rng.normal(q_mean, 1.0, n)
    h = q + rng.normal(0.0, u_sd, n)
    d = a + b * q + rng.normal(0.0, 0.4, n)
    rho = 1.0 / (1.0 + u_sd**2)

    effect = adjusted_effect(
        d, h, estimand="test", covariate_name="covariate", reliability=rho, n_resamples=1, seed=5
    )
    assert effect.unadjusted.point == pytest.approx(a + b * q_mean, abs=0.01)
    assert effect.fixed_slope.point == pytest.approx(a + (b - 1.0) * q_mean, abs=0.01)
    assert effect.regression.point == pytest.approx(a + (1.0 - rho) * b * q_mean, abs=0.01)
    assert effect.slope.point == pytest.approx(b * rho, abs=0.01)
    assert effect.disattenuated is not None
    assert effect.disattenuated.point == pytest.approx(a, abs=0.01)


def test_the_regression_intercept_keeps_exactly_one_minus_rho_of_the_confound() -> None:
    """The same simulation, read as a share rather than as a level.

    confound removed = (unadjusted - regression) / (unadjusted - truth) -> rho.
    """
    rng = np.random.default_rng(4242)
    n, a, b, q_mean, u_sd = 200_000, 0.5, 2.0, 1.0, 0.5
    q = rng.normal(q_mean, 1.0, n)
    h = q + rng.normal(0.0, u_sd, n)
    d = a + b * q + rng.normal(0.0, 0.3, n)
    rho = 1.0 / (1.0 + u_sd**2)  # 0.8

    effect = adjusted_effect(
        d, h, estimand="test", covariate_name="covariate", reliability=rho, n_resamples=1, seed=5
    )
    removed = (effect.unadjusted.point - effect.regression.point) / (effect.unadjusted.point - a)
    assert removed == pytest.approx(rho, abs=0.02)


# ------------------------------------------------------------------------- reporting behaviour


def test_the_headline_is_the_best_correction_the_data_supports() -> None:
    assert _exact_effect(0.9).headline is Adjustment.DISATTENUATED
    assert _exact_effect(None).headline is Adjustment.REGRESSION
    flat = adjusted_effect(
        [1.0, 2.0, 3.0],
        [4.0, 4.0, 4.0],
        estimand="test",
        covariate_name="covariate",
        n_resamples=50,
        seed=3,
    )
    assert flat.headline is Adjustment.FIXED_SLOPE


def test_a_flat_covariate_with_a_reliability_does_not_headline_a_nan() -> None:
    """A reliability supplied for a constant covariate makes the disattenuated arm exist as nan.

    Found by driving the degenerate input rather than by a test: the arm was not ``None``, so
    the headline chose it and the summary led with ``-> disattenuated +nan``. The most prominent
    line in the report pointed at a number that was not one.
    """
    flat = adjusted_effect(
        [1.0, 2.0, 3.0],
        [4.0, 4.0, 4.0],
        estimand="test",
        covariate_name="covariate",
        reliability=0.7,
        n_resamples=50,
        seed=3,
    )
    assert flat.disattenuated is not None
    assert np.isnan(flat.disattenuated.point)
    assert flat.headline is Adjustment.FIXED_SLOPE
    assert "-> fixed_slope" in flat.summary()


def test_a_flat_covariate_says_so_and_stops() -> None:
    """No line exists, so the regression and disattenuated arms are not reported as numbers."""
    flat = adjusted_effect(
        [1.0, 2.0, 3.0],
        [4.0, 4.0, 4.0],
        estimand="test",
        covariate_name="covariate",
        n_resamples=50,
        seed=3,
    )
    assert np.isnan(flat.slope.point)
    assert any("no line can be fitted" in note for note in flat.notes)
    assert not any("exchange rate" in note for note in flat.notes)


def test_an_unknown_reliability_is_reported_as_unknown_not_as_complete() -> None:
    notes = " ".join(_exact_effect(None).notes)
    assert "unknown share of the confound" in notes


def test_a_low_reliability_names_the_share_it_leaves_behind() -> None:
    notes = " ".join(_exact_effect(0.5).notes)
    assert "removes 50% of the confound and keeps 50% of it" in notes


def test_a_zero_covariate_mean_says_there_was_nothing_to_adjust() -> None:
    """With mean(h) = 0 the confound is zero and all four estimators agree by construction."""
    centred = EXACT_H - EXACT_H.mean()
    effect = adjusted_effect(
        EXACT_A + EXACT_B * centred,
        centred,
        estimand="test",
        covariate_name="covariate",
        reliability=1.0,
        n_resamples=100,
        seed=3,
    )
    assert effect.unadjusted.point == pytest.approx(effect.regression.point, abs=1e-12)
    assert effect.unadjusted.point == pytest.approx(effect.fixed_slope.point, abs=1e-12)
    assert any("confound these adjustments exist to remove" in note for note in effect.notes)


def test_every_estimate_shares_one_set_of_bootstrap_draws() -> None:
    """One seed, one item frame: a width difference is an estimator difference, not two runs."""
    effect = _exact_effect(0.9)
    seeds = {result.seed for _, result in effect.estimates}
    frames = {result.n_units for _, result in effect.estimates}
    assert seeds == {3}
    assert frames == {4}


def test_the_summary_marks_the_headline() -> None:
    text = _exact_effect(0.9).summary()
    assert "-> disattenuated" in text
    assert "unadjusted" in text


def test_the_dict_view_is_json_serialisable() -> None:
    payload = json.loads(json.dumps(_exact_effect(0.9).to_dict()))
    assert payload["headline"] == "disattenuated"
    assert set(payload["estimates"]) == {
        "unadjusted",
        "fixed_slope",
        "regression",
        "disattenuated",
    }
    assert payload["reliability"] == pytest.approx(0.9)


# --------------------------------------------------------------------------- input validation


def test_mismatched_lengths_are_refused() -> None:
    with pytest.raises(DataError, match="same length"):
        adjusted_effect([1.0, 2.0], [1.0], estimand="e", covariate_name="c")


def test_two_dimensional_input_is_refused() -> None:
    with pytest.raises(DataError, match="must be 1-D"):
        adjusted_effect([[1.0, 2.0]], [[1.0, 2.0]], estimand="e", covariate_name="c")


def test_empty_input_is_refused() -> None:
    with pytest.raises(DataError, match="at least one item"):
        adjusted_effect([], [], estimand="e", covariate_name="c")


def test_non_finite_input_is_refused() -> None:
    with pytest.raises(DataError, match="must be finite"):
        adjusted_effect([1.0, float("nan")], [1.0, 2.0], estimand="e", covariate_name="c")


def test_an_out_of_range_reliability_is_refused() -> None:
    with pytest.raises(DataError, match=r"reliability must lie in \(0, 1]"):
        adjusted_effect(
            EXACT_D, EXACT_H, estimand="e", covariate_name="c", reliability=0.0, n_resamples=10
        )


def test_the_headline_estimand_carries_its_own_minimum_detectable_effect() -> None:
    """DESIGN.md section 6: every probe reports the minimum detectable effect at its n.

    Self-preference once carried its only MDE on the unadjusted, confounded arm, none on the
    adjusted estimand it headlines. The figure is the normal-approximation MDE on the headline
    estimator's own bootstrap standard error, (z_0.975 + z_0.80) * se, computed here with scipy
    from the replicates rather than through power.py.
    """
    from scipy.stats import norm

    rng = np.random.default_rng(11)
    h = rng.normal(0.3, 1.0, 40)
    d = 0.2 + 0.8 * h + rng.normal(0.0, 0.5, 40)
    effect = adjusted_effect(d, h, estimand="e", covariate_name="c", n_resamples=400, seed=5)
    reps = dict(effect.estimates)[effect.headline].replicates
    se = float(np.std(reps[np.isfinite(reps)], ddof=1))
    assert effect.headline_se == pytest.approx(se, rel=1e-12)
    assert effect.headline_mde == pytest.approx((norm.ppf(0.975) + norm.ppf(0.80)) * se, rel=1e-9)
    assert f"{effect.headline_mde:.4f}" in effect.summary()
    assert effect.to_dict()["headline_mde"] == effect.headline_mde


@pytest.mark.parametrize("n", [1, 3])
def test_headline_mde_is_undefined_without_between_item_spread(n: int) -> None:
    """No spread, no MDE: never "a minimum detectable effect of 0.0000".

    With identical per-item differences (or a single item) every bootstrap replicate is the
    same number, so the bootstrap SE is 0 and ``(z + z) * 0 = 0`` would claim the design
    detects any effect at all -- the opposite of the truth at n = 1..3. ``PairedShift`` already
    refuses this case (``sd > 0``); the headline MDE once did not.
    """
    effect = adjusted_effect(
        [1.0] * n, [0.5] * n, estimand="demo", covariate_name="h", n_resamples=200
    )
    assert np.isnan(effect.headline_se)
    assert np.isnan(effect.headline_mde)
    assert "minimum detectable effect of 0.0000" not in effect.summary()
    assert "no minimum detectable effect" in effect.summary()


def test_the_crossover_ranking_says_it_rests_on_the_point_estimate() -> None:
    """The arm ranking is a point-estimate call and must say so.

    The probe once printed "the cruder fixed-slope arm is the better of the
    two" from an exchange rate whose bootstrap interval, carried through the crossover, spans
    both answers. The slope's interval is not propagated into the ranking, so the ranking is
    printed as provisional rather than as a verdict.
    """
    rng = np.random.default_rng(5)
    q = rng.normal(0.0, 1.0, 40)
    d = 0.3 + 1.2 * q + rng.normal(0.0, 0.8, 40)
    e = adjusted_effect(d, q, estimand="demo", covariate_name="h", reliability=0.7, n_resamples=200)
    note = [n for n in e.notes if "covariate reliability of" in n]
    assert note, e.notes
    if "is the better of the two" in note[0] or "arm ranks" in note[0]:
        assert "point estimate" in note[0]
