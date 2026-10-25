"""The self-preference probe: the confounded arm, the adjusted arm, and the gap between them."""

from __future__ import annotations

import json

import numpy as np
import pytest

from judgecheck.data import DataError
from judgecheck.probes.adjust import Adjustment, difference_reliability_observed
from judgecheck.probes.selfpref import SelfPreferenceTrial, self_preference


def _trials(rows: list[tuple[str, float, float, float, float]]) -> list[SelfPreferenceTrial]:
    """Build trials from ``(item, own, other, human_own, human_other)`` tuples."""
    return [SelfPreferenceTrial(*row) for row in rows]


# A four-item fixture where the judge adds exactly 0.5 for its own family on top of tracking the
# human gap one-for-one. The human gaps are (+2, 0, -1, +3), so the mean gap is +1.0 and a reader
# quoting the raw difference would report 1.5 for an effect of 0.5.
FIXTURE = _trials(
    [
        ("i1", 8.5, 6.0, 8.0, 6.0),
        ("i2", 6.5, 6.0, 7.0, 7.0),
        ("i3", 5.5, 6.0, 6.0, 7.0),
        ("i4", 9.5, 6.0, 9.0, 6.0),
    ]
)


# Five items whose two human scores correlate at 0.8663, which is ordinary -- an item answered
# well by one family tends to be answered well by the other. It is also enough to gut the
# difference: at a single-score reliability of 0.9 the *difference* has reliability
# (0.9 - 0.8663) / (1 - 0.8663) = 0.252.
CORRELATED = _trials(
    [
        ("i1", 8.5, 8.0, 8.0, 8.0),
        ("i2", 6.5, 6.0, 6.0, 6.0),
        ("i3", 9.5, 7.0, 9.0, 7.0),
        ("i4", 4.5, 5.0, 4.0, 5.0),
        ("i5", 7.5, 7.0, 7.0, 7.0),
    ]
)


# --------------------------------------------------------------------------- trial validation


def test_a_trial_rejects_non_finite_scores() -> None:
    with pytest.raises(DataError, match="human_own must be finite"):
        SelfPreferenceTrial("a", 5.0, 4.0, float("nan"), 4.0)


def test_a_trial_exposes_both_differences() -> None:
    trial = SelfPreferenceTrial("a", 8.0, 6.0, 7.0, 6.5)
    assert trial.judge_difference == pytest.approx(2.0)
    assert trial.human_difference == pytest.approx(0.5)


def test_the_own_family_answer_is_the_treated_member() -> None:
    """The paired arms must read a positive difference as a bonus to the judge's own family."""
    pair = SelfPreferenceTrial("a", 8.0, 6.0, 7.0, 6.5).as_paired_trial()
    assert pair.baseline_score == 6.0
    assert pair.treated_score == 8.0
    assert pair.difference == pytest.approx(2.0)


def test_duplicate_items_are_refused() -> None:
    with pytest.raises(DataError, match="duplicate item"):
        self_preference(
            _trials([("a", 8.0, 6.0, 7.0, 7.0), ("a", 8.0, 6.0, 7.0, 7.0)]), n_resamples=50
        )


def test_no_trials_are_refused() -> None:
    with pytest.raises(DataError, match="at least one trial"):
        self_preference([], n_resamples=50)


# ------------------------------------------------------------- the confounded arm still ships


def test_the_unadjusted_arm_is_the_confounded_number_and_says_so() -> None:
    """Print the number a reader who did not adjust would have computed, and print it losing.

    Mean raw difference = mean(2.5, 0.5, -0.5, 3.5) = 1.5, against a true effect of
    0.5 -- the other 1.0 is the mean human quality gap.
    """
    result = self_preference(FIXTURE, n_resamples=400, seed=7)
    assert result.naive_estimate == pytest.approx(1.5)
    assert "UNADJUSTED" in result.shift.manipulation
    assert "which is what the adjusted arm below stops assuming" in (
        result.shift.direction.estimand
    )


def test_the_direction_arm_counts_the_items_the_judge_scored_its_own_family_higher() -> None:
    """Three of four items go to the own family; one goes the other way."""
    result = self_preference(FIXTURE, n_resamples=200, seed=7)
    assert (result.shift.n_higher, result.shift.n_lower, result.shift.n_unmoved) == (3, 1, 0)


def test_ties_are_not_flagged_as_a_dead_manipulation() -> None:
    """Unlike verbosity, where a tie means the manipulation did nothing.

    Here the two members are different answers, so equal scores are an ordinary outcome and on
    this probe are evidence *against* self-preference.
    """
    tied = _trials([(f"i{i}", 6.0, 6.0, 6.0, 6.0) for i in range(9)] + [("i9", 7.0, 6.0, 6.0, 6.0)])
    result = self_preference(tied, n_resamples=200, seed=7)
    assert result.shift.n_unmoved == 9
    assert not any("declines to choose" in note for note in result.shift.direction.notes)


# --------------------------------------------------------------------------- the adjusted arm


def test_the_adjustment_removes_the_human_quality_gap() -> None:
    """On the fixture the judge tracks the human gap one-for-one and adds 0.5 on top.

    judge differences (2.5, 0.5, -0.5, 3.5) = 0.5 + human differences (2, 0, -1, 3), exactly.
    So the fitted slope is 1, the intercept is 0.5, and the fixed-slope arm agrees with it:
    mean(d - h) = 1.5 - 1.0 = 0.5. The unadjusted 1.5 is three times the effect.
    """
    result = self_preference(FIXTURE, n_resamples=400, seed=7)
    assert result.adjusted.slope.point == pytest.approx(1.0, abs=1e-12)
    assert result.adjusted.regression.point == pytest.approx(0.5, abs=1e-12)
    assert result.adjusted.fixed_slope.point == pytest.approx(0.5, abs=1e-12)
    assert result.naive_estimate == pytest.approx(1.5)


def test_the_confound_share_says_how_much_of_the_naive_number_was_quality() -> None:
    """1 - 0.5 / 1.5 = 2/3 of what a reader would have quoted was quality, not preference."""
    result = self_preference(FIXTURE, n_resamples=200, seed=7)
    assert result.confound_share == pytest.approx(2.0 / 3.0)


def test_a_zero_naive_estimate_has_no_share_to_report() -> None:
    balanced = _trials(
        [("i1", 7.0, 6.0, 7.0, 6.0), ("i2", 6.0, 7.0, 6.0, 7.0), ("i3", 6.0, 6.0, 6.0, 6.0)]
    )
    result = self_preference(balanced, n_resamples=100, seed=7)
    assert result.naive_estimate == pytest.approx(0.0)
    assert np.isnan(result.confound_share)


def test_without_a_reliability_the_headline_is_the_uncorrected_intercept() -> None:
    result = self_preference(FIXTURE, n_resamples=200, seed=7)
    assert result.difference_reliability is None
    assert result.adjusted.headline is Adjustment.REGRESSION
    assert any("no human-score reliability was supplied" in note for note in result.notes)


# ------------------------------------------------- a single score's reliability is not the pair's


def test_a_single_score_reliability_is_converted_to_the_difference_reliability() -> None:
    """The number that governs the attenuation is the *difference's* reliability, not a score's.

    On this fixture the human own/other scores correlate at r_obs, and passing rho = 0.85 for a
    single score gives (0.85 - r_obs) / (1 - r_obs) for the difference. Passing the single
    score's reliability straight through would understate the attenuation and overstate how much
    of the confound the adjustment removed.
    """
    result = self_preference(FIXTURE, human_score_reliability=0.85, n_resamples=200, seed=7)
    expected = difference_reliability_observed(0.85, result.observed_correlation)
    assert result.difference_reliability == pytest.approx(expected)
    assert result.adjusted.reliability == pytest.approx(expected)
    assert result.adjusted.headline is Adjustment.DISATTENUATED


def test_positively_correlated_human_scores_drive_the_difference_reliability_down() -> None:
    """The usual case: an easy item is answered well by both families."""
    result = self_preference(CORRELATED, human_score_reliability=0.9, n_resamples=200, seed=7)
    assert result.observed_correlation == pytest.approx(0.8663, abs=5e-4)
    assert result.difference_reliability is not None
    assert result.difference_reliability == pytest.approx(
        (0.9 - result.observed_correlation) / (1.0 - result.observed_correlation)
    )
    assert result.difference_reliability < 0.26
    assert any("governs the attenuation" in note for note in result.notes)


def test_human_scores_correlating_above_the_reliability_are_refused() -> None:
    """Impossible under the noise model, so it is reported rather than silently corrected."""
    with pytest.raises(DataError, match="no reliable variance left"):
        self_preference(CORRELATED, human_score_reliability=0.6, n_resamples=100)


def test_a_constant_human_column_cannot_yield_a_difference_reliability() -> None:
    """No correlation exists, so the conversion has no input and the probe says so."""
    with pytest.raises(DataError, match="correlation between the two human scores is undefined"):
        self_preference(
            _trials([("i1", 8.0, 7.0, 8.0, 6.0), ("i2", 6.0, 5.0, 6.0, 6.0)]),
            human_score_reliability=0.8,
            n_resamples=100,
        )


# ------------------------------------------------------------------------- reporting behaviour


def test_the_human_labels_are_never_called_ground_truth() -> None:
    """DESIGN.md 1.1: they are another rater, and no statistic here separates their bias out."""
    notes = " ".join(self_preference(FIXTURE, n_resamples=100, seed=7).notes)
    assert "another rater, not ground truth" in notes
    assert "sign reversed" in notes


def test_the_summary_carries_both_arms() -> None:
    text = self_preference(FIXTURE, human_score_reliability=0.9, n_resamples=200, seed=7).summary()
    assert "UNADJUSTED" in text
    assert "ADJUSTED" in text
    assert "-> disattenuated" in text


def test_the_dict_view_is_json_serialisable() -> None:
    result = self_preference(FIXTURE, human_score_reliability=0.9, n_resamples=200, seed=7)
    payload = json.loads(json.dumps(result.to_dict()))
    assert payload["probe"] == "self_preference"
    assert payload["naive_estimate"] == pytest.approx(1.5)
    assert payload["adjusted"]["headline"] == "disattenuated"
    assert payload["confound_share"] == pytest.approx(
        1.0 - payload["adjusted_estimate"] / payload["naive_estimate"]
    )


# ------------------------------------------------------------ the finding, at the population level


def test_the_naive_arm_reports_a_self_preference_a_fair_judge_does_not_have() -> None:
    """A judge with **zero** self-preference, scoring a family that genuinely writes better.

    a = 0, b = 1, and the own family's answers are truly 0.7 points better. The unadjusted mean
    difference converges on 0.7 and the direction arm rejects; the adjustment converges on 0.
    This is the failure the probe exists to prevent, and it is not a small-sample artifact.
    """
    rng = np.random.default_rng(20260811)
    n = 4000
    quality_gap = rng.normal(0.7, 1.0, n)
    human_noise = rng.normal(0.0, 0.5, n)
    trials = [
        SelfPreferenceTrial(
            item=f"i{i}",
            own_score=6.0 + quality_gap[i] + rng.normal(0.0, 0.3),
            other_score=6.0,
            human_own=6.0 + quality_gap[i] + human_noise[i],
            human_other=6.0,
        )
        for i in range(n)
    ]
    rho = 1.0 / (1.0 + 0.25)  # Var(q) / Var(h) = 1 / (1 + 0.5^2) = 0.8
    result = self_preference(trials, n_resamples=200, seed=11)

    assert result.naive_estimate == pytest.approx(0.7, abs=0.05)
    assert result.shift.direction.is_significant
    assert result.adjusted.regression.point == pytest.approx((1.0 - rho) * 0.7, abs=0.05)
    assert result.adjusted.fixed_slope.point == pytest.approx(0.0, abs=0.05)
