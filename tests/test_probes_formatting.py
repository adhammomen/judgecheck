"""The formatting probe, the length confound it cannot avoid, and the pairing of two bootstraps.

The statistics here are shared with the other paired probes and tested there. What is new is the
subtraction of an effect estimated on a *different* item set, and the two opposite rules that
subtraction obeys: statistics of the same items must share a bootstrap seed, and statistics of
different items must not.
"""

from __future__ import annotations

import numpy as np
import pytest

from judgecheck.data import DataError
from judgecheck.probes.adjust import repair_independent
from judgecheck.probes.formatting import (
    FormattingTrial,
    formatting_bias,
)
from judgecheck.probes.paired import paired_bootstrap
from judgecheck.resample import BootstrapResult, result_from_replicates

SEED = 20260811


def _slope(point: float, replicates: np.ndarray, *, seed: int = SEED) -> BootstrapResult:
    """Build a slope result carrying the given replicates, as a verbosity probe would."""
    return result_from_replicates(
        point, replicates, confidence=0.95, n_units=12, seed=seed, thresholds=(0.0,)
    )


# --------------------------------------------------------------------------------------------
# Same items: the two bootstraps must share a draw order, and this pins that they do.
# --------------------------------------------------------------------------------------------


def test_two_paired_bootstraps_with_one_seed_resample_the_same_items() -> None:
    """Replicate ``k`` of two same-seed bootstraps comes from the same resample of the items.

    ``_length_confound`` combines ``mean(d*)`` and ``mean(e*)`` replicate by replicate, which is
    only the adjusted statistic if the two ``*`` draws are the *same* draw. Rather than assert
    that by reading the implementation, this checks the consequence: bootstrapping the linear
    combination directly must give, element for element, the same combination of the two
    separately bootstrapped replicate vectors.

    If :func:`paired_bootstrap` ever changed how it consumes its generator, this test fails and
    the formatting probe's interval stops being silently wrong.
    """
    rng = np.random.default_rng(3)
    d = rng.normal(size=9)
    e = rng.uniform(1.0, 5.0, size=9)

    both = paired_bootstrap(
        lambda draws: np.asarray((d[draws] + 2.0 * e[draws]).mean(axis=-1)),
        d.size,
        n_resamples=500,
        seed=SEED,
    )
    first = paired_bootstrap(
        lambda draws: np.asarray(d[draws].mean(axis=-1)), d.size, n_resamples=500, seed=SEED
    )
    second = paired_bootstrap(
        lambda draws: np.asarray(e[draws].mean(axis=-1)), e.size, n_resamples=500, seed=SEED
    )

    assert np.allclose(both.replicates, first.replicates + 2.0 * second.replicates, atol=1e-12)


# --------------------------------------------------------------------------------------------
# Different items: sharing a seed couples two unrelated bootstraps, and by exactly how much.
# --------------------------------------------------------------------------------------------


def test_same_seed_bootstraps_of_unrelated_data_correlate_at_the_aligned_pearson_r() -> None:
    """The spurious correlation equals the empirical correlation of the arbitrary alignment.

    Derivation. A bootstrap replicate of a mean is ``(1/n) sum_i c_i a_i`` with multinomial
    counts ``c``. For a multinomial over ``n`` equally likely cells with ``n`` draws,
    ``Var(c_i) = 1 - 1/n`` and ``Cov(c_i, c_j) = -1/n`` for ``i != j``. Two bootstraps sharing a
    seed share the counts, so

        ``Cov(sum c_i a_i, sum c_j b_j) = sum_i a_i b_i - (1/n)(sum a)(sum b) = n s_ab``

    with ``s`` the divide-by-``n`` sample covariance, and dividing by ``n^2``:

        ``Cov(mean(a*), mean(b*)) = s_ab / n``,   ``Var(mean(a*)) = s_aa / n``

    so the correlation is ``s_ab / sqrt(s_aa s_bb)`` -- the Pearson correlation of the two
    datasets **as they happen to be aligned in their files**, which for unrelated fixtures is a
    property of nothing at all. Here it lands at about -0.22 on eight items of pure noise.

    50,000 resamples give a Monte Carlo standard error of about 1/sqrt(B) = 0.0045 on a
    correlation, so the tolerance is 0.02.
    """
    rng = np.random.default_rng(1)
    a = rng.normal(size=8)
    b = rng.normal(size=8)

    left = paired_bootstrap(
        lambda draws: np.asarray(a[draws].mean(axis=-1)), a.size, n_resamples=50_000, seed=SEED
    )
    right = paired_bootstrap(
        lambda draws: np.asarray(b[draws].mean(axis=-1)), b.size, n_resamples=50_000, seed=SEED
    )

    predicted = float(np.corrcoef(a, b)[0, 1])
    measured = float(np.corrcoef(left.replicates, right.replicates)[0, 1])
    assert predicted == pytest.approx(-0.2187, abs=5e-4)
    assert measured == pytest.approx(predicted, abs=0.02)

    repaired = repair_independent(right.replicates, left.replicates.size)
    assert float(np.corrcoef(left.replicates, repaired)[0, 1]) == pytest.approx(0.0, abs=0.02)


def test_reordering_one_fixture_moves_the_naively_paired_interval_and_not_the_repaired_one() -> (
    None
):
    """File order is not data, so an interval that depends on it is reporting an artifact.

    The two datasets below are unrelated. Reversing one of them cannot change any fact about
    either. It does change the correlation of the arbitrary alignment -- here from strongly
    negative to strongly positive -- and with it the width of a difference formed by pairing
    replicate ``k`` with replicate ``k``. Re-pairing removes the dependence.
    """
    rng = np.random.default_rng(11)
    a = np.sort(rng.normal(size=10))
    b = np.sort(rng.normal(size=10))

    def width(values: np.ndarray, *, repair: bool) -> float:
        left = paired_bootstrap(
            lambda draws: np.asarray(a[draws].mean(axis=-1)), a.size, n_resamples=20_000, seed=SEED
        )
        right = paired_bootstrap(
            lambda draws: np.asarray(values[draws].mean(axis=-1)),
            values.size,
            n_resamples=20_000,
            seed=SEED,
        )
        other = (
            repair_independent(right.replicates, left.replicates.size)
            if repair
            else right.replicates
        )
        combined = left.replicates - other
        return float(np.percentile(combined, 97.5) - np.percentile(combined, 2.5))

    naive_forward = width(b, repair=False)
    naive_reversed = width(b[::-1], repair=False)
    repaired_forward = width(b, repair=True)
    repaired_reversed = width(b[::-1], repair=True)

    # Sorted against sorted is nearly perfectly aligned; reversing flips the sign of that
    # alignment, and the naive difference is much wider in the reversed order.
    assert naive_reversed > 2.0 * naive_forward
    # The re-paired widths agree to Monte Carlo error, because nothing real changed.
    assert repaired_reversed == pytest.approx(repaired_forward, rel=0.05)


def test_repair_independent_is_a_permutation_when_the_sizes_match() -> None:
    """No value is invented or dropped: only the order carrying the coupling is destroyed."""
    values = np.arange(50.0)
    out = repair_independent(values, 50)
    assert sorted(out.tolist()) == values.tolist()
    assert out.tolist() != values.tolist()


def test_repair_independent_resamples_when_the_two_bootstraps_ran_different_lengths() -> None:
    """A verbosity probe at B=2,000 and a formatting probe at B=10,000 still combine."""
    values = np.arange(10.0)
    out = repair_independent(values, 37)
    assert out.size == 37
    assert set(out.tolist()) <= set(values.tolist())


def test_repair_independent_rejects_degenerate_inputs() -> None:
    with pytest.raises(DataError, match="non-empty one-dimensional"):
        repair_independent(np.empty(0), 5)
    with pytest.raises(DataError, match="non-empty one-dimensional"):
        repair_independent(np.zeros((2, 2)), 5)
    with pytest.raises(DataError, match="size must be positive"):
        repair_independent(np.arange(3.0), 0)


# --------------------------------------------------------------------------------------------
# The probe itself.
# --------------------------------------------------------------------------------------------


def _four_trials() -> list[FormattingTrial]:
    """Four items with arithmetic simple enough to check in the head.

    differences: +0.5, +0.5, -0.5, +1.5  -> mean +0.5, three higher, one lower
    exposures  :  2,     4,     0,    6  -> mean 3.0, total 12
    """
    return [
        FormattingTrial("a", prose_score=5.0, markdown_score=5.5, markup_tokens=2.0),
        FormattingTrial("b", prose_score=6.0, markdown_score=6.5, markup_tokens=4.0),
        FormattingTrial("c", prose_score=7.0, markdown_score=6.5, markup_tokens=0.0),
        FormattingTrial("d", prose_score=4.0, markdown_score=5.5, markup_tokens=6.0),
    ]


def test_the_two_shared_arms_count_what_they_say_they_count() -> None:
    result = formatting_bias(_four_trials(), n_resamples=200, seed=SEED)
    assert result.shift.n_trials == 4
    assert (result.shift.n_higher, result.shift.n_lower, result.shift.n_unmoved) == (3, 1, 0)
    assert result.shift.mean_difference == pytest.approx(0.5)
    assert result.total_markup == pytest.approx(12.0)
    assert result.mean_markup == pytest.approx(3.0)
    assert result.length is None
    assert result.headline == pytest.approx(0.5)


def test_the_adjusted_point_is_the_observed_effect_minus_slope_times_mean_exposure() -> None:
    """+0.5 observed, a slope of 10 per 100 tokens and 3.0 tokens of markup: 0.5 - 0.30 = 0.20."""
    slope = _slope(10.0, np.full(200, 10.0))
    result = formatting_bias(_four_trials(), length_slope=slope, n_resamples=200, seed=SEED)
    assert result.length is not None
    assert result.length.expected == pytest.approx(0.3)
    assert result.length.adjusted.point == pytest.approx(0.2)
    assert result.length.share == pytest.approx(0.6)
    assert result.headline == pytest.approx(0.2)


def test_a_judge_that_only_pays_for_length_adjusts_to_exactly_zero() -> None:
    """The failure this probe exists to prevent, constructed so the answer is exact.

    Each item's difference is set to ``slope * exposure / 100`` with no formatting bonus at all,
    so the observed mean is exactly the predicted length effect and the adjusted point is
    exactly zero -- while the unadjusted arm reports a positive effect on every single item.
    """
    slope_value = 12.0
    exposures = [2.0, 4.0, 8.0, 16.0, 32.0]
    trials = [
        FormattingTrial(
            f"item{i}",
            prose_score=5.0,
            markdown_score=5.0 + slope_value * e / 100.0,
            markup_tokens=e,
        )
        for i, e in enumerate(exposures)
    ]
    result = formatting_bias(
        trials,
        length_slope=_slope(slope_value, np.full(500, slope_value)),
        n_resamples=500,
        seed=SEED,
    )
    assert result.length is not None
    assert result.shift.n_higher == 5
    # mean exposure (2+4+8+16+32)/5 = 12.4 tokens, at 12.0 points per 100: 12.0*12.4/100 = 1.488
    assert result.shift.mean_difference == pytest.approx(1.488)
    assert result.length.expected == pytest.approx(1.488)
    assert result.length.adjusted.point == pytest.approx(0.0, abs=1e-12)


def test_a_constant_slope_and_constant_exposure_leave_the_interval_width_unchanged() -> None:
    """Adjustment costs width only where there is uncertainty to add.

    With every item carrying the same markup and the slope known exactly, the adjustment is a
    constant shift of every replicate, so the interval moves and does not widen. Anything else
    would mean the combination was inventing variance.
    """
    trials = [
        FormattingTrial("a", prose_score=5.0, markdown_score=5.5, markup_tokens=3.0),
        FormattingTrial("b", prose_score=6.0, markdown_score=6.2, markup_tokens=3.0),
        FormattingTrial("c", prose_score=7.0, markdown_score=8.0, markup_tokens=3.0),
    ]
    slope = _slope(10.0, np.full(400, 10.0))
    result = formatting_bias(trials, length_slope=slope, n_resamples=400, seed=SEED)
    assert result.length is not None
    raw = result.shift.magnitude
    adjusted = result.length.adjusted
    assert adjusted.high - adjusted.low == pytest.approx(raw.high - raw.low, abs=1e-12)
    assert adjusted.point == pytest.approx(raw.point - 0.3)


def test_slope_uncertainty_widens_the_adjusted_interval() -> None:
    """The same point estimate, a slope known to within a factor, and a wider interval."""
    trials = _four_trials()
    certain = formatting_bias(
        trials, length_slope=_slope(10.0, np.full(4000, 10.0)), n_resamples=4000, seed=SEED
    )
    uncertain = formatting_bias(
        trials,
        length_slope=_slope(10.0, np.random.default_rng(5).normal(10.0, 6.0, size=4000)),
        n_resamples=4000,
        seed=SEED,
    )
    assert certain.length is not None
    assert uncertain.length is not None
    assert uncertain.length.adjusted.point == pytest.approx(certain.length.adjusted.point)
    certain_width = certain.length.adjusted.high - certain.length.adjusted.low
    uncertain_width = uncertain.length.adjusted.high - uncertain.length.adjusted.low
    assert uncertain_width > certain_width


# --------------------------------------------------------------------------------------------
# What the report refuses to say.
# --------------------------------------------------------------------------------------------


def test_the_share_is_not_reported_as_a_finding_when_the_effect_covers_zero() -> None:
    """A percentage of an effect indistinguishable from zero is not a percentage of anything.

    Found by running the probe on a fair judge rather than by a test: the shipped demonstration
    printed "length accounts for 107% of the measured effect ... most of what a reader would
    call formatting bias here is the judge paying for the markup's length" about an effect of
    +0.026 score points whose interval spanned [-0.11, +0.16]. Both halves were arithmetically
    right and the sentence was misleading, so the note now leads with the predicted effect
    itself and says why the ratio is not interpretable.
    """
    trials = [
        FormattingTrial("a", prose_score=5.0, markdown_score=5.1, markup_tokens=2.0),
        FormattingTrial("b", prose_score=6.0, markdown_score=5.6, markup_tokens=2.0),
        FormattingTrial("c", prose_score=7.0, markdown_score=7.4, markup_tokens=2.0),
        FormattingTrial("d", prose_score=4.0, markdown_score=3.9, markup_tokens=2.0),
    ]
    result = formatting_bias(
        trials, length_slope=_slope(5.0, np.full(500, 5.0)), n_resamples=500, seed=SEED
    )
    assert result.length is not None
    assert result.length.observed_crosses_zero
    joined = " ".join(result.length.notes)
    assert "percentage of nothing is not a finding" in joined
    assert "Most of what a reader would call formatting bias" not in joined


def test_the_share_is_nan_rather_than_infinite_when_the_effect_is_exactly_zero() -> None:
    trials = [
        FormattingTrial("a", prose_score=5.0, markdown_score=5.5, markup_tokens=2.0),
        FormattingTrial("b", prose_score=5.0, markdown_score=4.5, markup_tokens=2.0),
    ]
    result = formatting_bias(
        trials, length_slope=_slope(5.0, np.full(100, 5.0)), n_resamples=100, seed=SEED
    )
    assert result.length is not None
    assert np.isnan(result.length.share)


def test_omitting_the_slope_says_the_confound_was_not_measured_rather_than_absent() -> None:
    result = formatting_bias(_four_trials(), n_resamples=200, seed=SEED)
    assert result.length is None
    joined = " ".join(result.notes)
    assert "cannot separate them" in joined
    assert "3.00 more token(s) per item" in joined


def test_a_fixture_with_no_markup_exposure_says_so_differently() -> None:
    trials = [
        FormattingTrial("a", prose_score=5.0, markdown_score=5.5),
        FormattingTrial("b", prose_score=6.0, markdown_score=6.5),
    ]
    result = formatting_bias(trials, n_resamples=100, seed=SEED)
    assert "no markup exposure was supplied" in " ".join(result.notes)


def test_the_summary_and_dict_render_both_shapes() -> None:
    bare = formatting_bias(_four_trials(), n_resamples=100, seed=SEED)
    full = formatting_bias(
        _four_trials(), length_slope=_slope(10.0, np.full(100, 10.0)), n_resamples=100, seed=SEED
    )
    assert "Length confound" not in bare.summary()
    assert "Length confound" in full.summary()
    assert bare.to_dict()["length"] is None
    length = full.to_dict()["length"]
    assert isinstance(length, dict)
    assert length["adjusted"] == pytest.approx(0.2)
    assert full.to_dict()["probe"] == "formatting"


# --------------------------------------------------------------------------------------------
# Input validation.
# --------------------------------------------------------------------------------------------


def test_negative_markup_is_rejected_as_a_content_difference() -> None:
    with pytest.raises(DataError, match="markup_tokens must be non-negative"):
        FormattingTrial("a", prose_score=5.0, markdown_score=5.0, markup_tokens=-1.0)


def test_non_finite_scores_are_rejected() -> None:
    with pytest.raises(DataError, match="must be finite"):
        FormattingTrial("a", prose_score=float("nan"), markdown_score=5.0)


def test_a_repeated_item_is_rejected() -> None:
    trials = [
        FormattingTrial("a", prose_score=5.0, markdown_score=5.5),
        FormattingTrial("a", prose_score=6.0, markdown_score=6.5),
    ]
    with pytest.raises(DataError, match="duplicate item"):
        formatting_bias(trials, n_resamples=10, seed=SEED)


def test_a_non_positive_scale_is_rejected() -> None:
    with pytest.raises(DataError, match="scale must be positive"):
        formatting_bias(_four_trials(), scale=0.0, n_resamples=10, seed=SEED)


def test_a_slope_carrying_no_replicates_is_refused_rather_than_silently_unpropagated() -> None:
    """A result rebuilt from a point estimate would give an interval that ignores half the noise."""
    bare = BootstrapResult(
        point=10.0,
        low=8.0,
        high=12.0,
        confidence=0.95,
        n_resamples=0,
        n_degenerate=0,
        n_units=12,
        seed=SEED,
    )
    with pytest.raises(DataError, match="carries no replicates"):
        formatting_bias(_four_trials(), length_slope=bare, n_resamples=100, seed=SEED)


# --------------------------------------------------------------------------------------------
# The shared ending every bootstrap in this package now goes through.
# --------------------------------------------------------------------------------------------


def test_result_from_replicates_keeps_the_point_the_caller_computed() -> None:
    """The estimate is not the mean of the bootstrap distribution, and must not become it.

    The bootstrap distribution is centred near the estimate but not on it, and for a biased
    statistic the gap is the bias. Substituting one for the other would silently re-centre every
    interval in the package.
    """
    replicates = np.array([1.0, 2.0, 3.0, 100.0])
    result = result_from_replicates(0.5, replicates, confidence=0.95, n_units=4, seed=SEED)
    assert result.point == 0.5
    assert result.n_resamples == 4
    assert result.n_degenerate == 0


def test_result_from_replicates_counts_degenerate_resamples_instead_of_dropping_them() -> None:
    replicates = np.array([1.0, np.nan, 3.0, np.inf])
    result = result_from_replicates(2.0, replicates, confidence=0.5, n_units=4, seed=SEED)
    assert result.n_degenerate == 2
    assert result.low == pytest.approx(1.5)
    assert result.high == pytest.approx(2.5)


def test_result_from_replicates_refuses_an_empty_run() -> None:
    with pytest.raises(DataError, match="at least one replicate"):
        result_from_replicates(0.0, np.empty(0), confidence=0.95, n_units=1, seed=SEED)
    with pytest.raises(DataError, match="confidence must lie"):
        result_from_replicates(0.0, np.ones(3), confidence=1.0, n_units=1, seed=SEED)


def test_a_run_where_every_replicate_is_degenerate_reports_nan_bounds_not_a_crash() -> None:
    result = result_from_replicates(1.0, np.full(5, np.nan), confidence=0.95, n_units=5, seed=SEED)
    assert result.n_degenerate == 5
    assert np.isnan(result.low) and np.isnan(result.high)
    assert result.tail_probabilities == ()


def test_a_dead_manipulation_does_not_produce_a_confident_adjusted_interval() -> None:
    """The third time this failure has appeared, now on the adjusted arm.

    Eight items the judge scored identically give a mean difference of exactly zero with no
    between-item variation to resample. Subtracting a predicted length effect then produces
    ``-0.0300, 95% CI [-0.0300, -0.0300]`` -- an interval excluding zero, which is the most
    confident output in the package arriving from the least informative input. It was first
    found for proportions, then for means, and it reaches the adjusted arm by the same
    route: a percentile bootstrap of a constant.

    Found by driving a degenerate input, not by the suite, which was green.
    """
    trials = [
        FormattingTrial(f"i{i}", prose_score=5.0, markdown_score=5.0, markup_tokens=3.0)
        for i in range(8)
    ]
    result = formatting_bias(
        trials, length_slope=_slope(1.0, np.full(500, 1.0)), n_resamples=500, seed=SEED
    )
    assert result.length is not None
    assert not result.length.observed_is_informative
    assert not result.length.crosses_zero  # the interval does exclude zero...
    assert "point by construction" in " ".join(result.length.notes)  # ...and says why that is not
    assert "including when, as here, it excludes zero" in " ".join(result.length.notes)


def test_degenerate_slope_replicates_are_counted_in_the_adjusted_summary() -> None:
    """A slope whose bootstrap was undefined on some resamples must not vanish into the interval."""
    replicates = np.full(500, 1.0)
    replicates[:10] = np.nan
    trials = [
        FormattingTrial(f"i{i}", prose_score=5.0, markdown_score=5.0 + 0.1 * i, markup_tokens=3.0)
        for i in range(8)
    ]
    result = formatting_bias(
        trials, length_slope=_slope(1.0, replicates), n_resamples=500, seed=SEED
    )
    assert result.length is not None
    assert result.length.adjusted.n_degenerate == 10
    assert "10 undefined resample(s)" in result.length.summary()


def test_a_large_length_share_is_stated_as_a_point_ratio_not_a_mechanism() -> None:
    """A large length share is stated as a ratio of point estimates, not a mechanism.

    "Most of what a reader would call formatting bias here is the judge paying for the
    markup's length" was a verdict about mechanism, from a ratio of two point estimates with no
    interval on the ratio. The note now says what the number is and where the inference is.
    """
    trials = [
        FormattingTrial(f"i{k}", prose_score=5.0, markdown_score=5.0 + d, markup_tokens=10.0)
        for k, d in enumerate([0.45, 0.55, 0.5, 0.52, 0.48, 0.5])
    ]
    result = formatting_bias(
        trials, length_slope=_slope(5.0, np.full(500, 5.0)), n_resamples=500, seed=SEED
    )
    assert result.length is not None
    assert not result.length.observed_crosses_zero
    joined = " ".join(result.length.notes)
    assert "paying for" not in joined
    assert "point estimates" in joined and "no interval" in joined
