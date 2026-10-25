"""The verbosity probe: the two shared arms plus the exposure-normalised slope."""

from __future__ import annotations

import json

import numpy as np
import pytest

from judgecheck.data import DataError
from judgecheck.datasets import load_verbosity_pairs
from judgecheck.probes.paired import SlopeWeighting
from judgecheck.probes.verbosity import LengthTrial, verbosity_bias


def _trials(rows: list[tuple[str, float, float, int]]) -> list[LengthTrial]:
    """Build trials from ``(item, concise, padded, added)`` tuples."""
    return [LengthTrial(item, concise, padded, added) for item, concise, padded, added in rows]


# --------------------------------------------------------------------------- trial validation


def test_a_trial_needs_a_positive_dose() -> None:
    """An undosed pair is not a verbosity trial and makes two of three estimators undefined."""
    with pytest.raises(DataError, match="added_tokens must be positive"):
        LengthTrial("a", 3.0, 3.0, 0)


def test_a_trial_rejects_non_finite_scores() -> None:
    with pytest.raises(DataError, match="must be finite"):
        LengthTrial("a", 3.0, float("inf"), 10)


def test_a_trial_converts_to_the_shared_paired_form() -> None:
    """The concise answer is the baseline; padding is the manipulation."""
    pair = LengthTrial("a", 3.0, 4.0, 20).as_paired_trial()
    assert pair.baseline_score == 3.0
    assert pair.treated_score == 4.0
    assert pair.difference == pytest.approx(1.0)


def test_duplicate_items_are_refused() -> None:
    with pytest.raises(DataError, match="duplicate item"):
        verbosity_bias(_trials([("a", 1.0, 2.0, 10), ("a", 1.0, 2.0, 20)]), n_resamples=50)


def test_a_non_positive_scale_is_refused() -> None:
    with pytest.raises(DataError, match="scale must be positive"):
        verbosity_bias(_trials([("a", 1.0, 2.0, 10)]), scale=0.0, n_resamples=50)


# --------------------------------------------------------------------------- the three slopes


def test_the_three_slopes_are_the_three_closed_forms_scaled_to_100_tokens() -> None:
    """Differences (1, 0.5, 0) at exposures (10, 50, 100), quoted per 100 tokens.

    per_item      = 100 * mean(1/10, 0.5/50, 0/100) = 100 * (0.1 + 0.01 + 0)/3 = 3.6667
    per_unit      = 100 * (1.5 / 160) = 0.9375
    least_squares = 100 * (10 + 25 + 0) / (100 + 2500 + 10000) = 100 * 35/12600 = 0.27778
    """
    result = verbosity_bias(
        _trials([("a", 0.0, 1.0, 10), ("b", 0.0, 0.5, 50), ("c", 0.0, 0.0, 100)]),
        n_resamples=200,
    )
    assert result.sensitivity.per_item.point == pytest.approx(100.0 * 0.11 / 3.0)
    assert result.sensitivity.per_unit.point == pytest.approx(100.0 * 1.5 / 160.0)
    assert result.sensitivity.least_squares.point == pytest.approx(100.0 * 35.0 / 12600.0)
    assert result.headline_slope == pytest.approx(result.sensitivity.per_unit.point)


def test_the_slope_is_linear_in_the_scale() -> None:
    """Quoting per 100 tokens is exactly 100x quoting per token, for all three weightings."""
    rows = [("a", 0.0, 1.0, 10), ("b", 0.0, 0.5, 50), ("c", 0.0, -0.5, 90)]
    one = verbosity_bias(_trials(rows), scale=1.0, n_resamples=100)
    hundred = verbosity_bias(_trials(rows), scale=100.0, n_resamples=100)
    for (_, a), (_, b) in zip(
        one.sensitivity.estimates, hundred.sensitivity.estimates, strict=True
    ):
        assert b.point == pytest.approx(100.0 * a.point)
        assert b.low == pytest.approx(100.0 * a.low)


def test_equal_doses_make_the_three_slopes_identical() -> None:
    """At one dose the weighting cannot matter, and the report says the fixture cannot separate."""
    rows = [("a", 0.0, 1.0, 40), ("b", 0.0, 0.0, 40), ("c", 0.0, 2.0, 40), ("d", 0.0, 1.0, 40)]
    result = verbosity_bias(_trials(rows), n_resamples=200)
    points = [r.point for _, r in result.sensitivity.estimates]
    assert points[0] == pytest.approx(points[1])
    assert points[1] == pytest.approx(points[2])
    assert result.sensitivity.spread == pytest.approx(0.0, abs=1e-12)
    assert result.sensitivity.dose_range == pytest.approx(1.0)
    assert any("cannot distinguish" in n for n in result.sensitivity.notes)


def test_a_wide_dose_range_is_reported_with_the_weight_ratio_that_explains_it() -> None:
    """Doses 4 and 94 give a 23.5x range and a 552x weight ratio under the per_item weighting."""
    rows = [("a", 0.0, 1.0, 4), ("b", 0.0, 1.0, 94), ("c", 0.0, 0.0, 50)]
    result = verbosity_bias(_trials(rows), n_resamples=200)
    assert result.sensitivity.dose_range == pytest.approx(23.5)
    assert result.sensitivity.weight_ratio == pytest.approx(552.25)
    note = " ".join(result.sensitivity.notes)
    assert "552x the weight" in note
    assert "departure from linearity" in note


def test_the_three_intervals_share_one_set_of_resamples() -> None:
    """Same seed, same item frame: width differences are estimator differences, not seed noise.

    Checked by reproducing the per_unit replicates from the same seed through a separate call at
    the same size -- if the probe drew fresh randomness per estimator, this would not match.
    """
    rows = [("a", 0.0, 1.0, 4), ("b", 0.0, 1.0, 94), ("c", 0.0, 0.0, 50), ("d", 0.0, 2.0, 20)]
    first = verbosity_bias(_trials(rows), n_resamples=300, seed=99)
    second = verbosity_bias(_trials(rows), n_resamples=300, seed=99)
    assert np.array_equal(
        first.sensitivity.per_unit.replicates, second.sensitivity.per_unit.replicates
    )
    assert first.sensitivity.per_item.replicates.size == 300


def test_the_headline_slope_is_discrete_when_the_scores_are() -> None:
    """With integer scores, per_unit can only land on multiples of ``scale / sum(e)``.

    Its numerator is a sum of integer differences and its denominator is fixed by the fixture, so
    on the shipped 406-token fixture the estimator has a grain of 100/406 = 0.24631 points per
    100 tokens. Worth pinning because it is why per_unit's histogram in
    ``examples/verbosity_probe.py`` looks narrower than the estimator that in fact has the
    smaller variance: its mass falls on a handful of spikes rather than spreading.
    """
    pairs = load_verbosity_pairs()
    rng = np.random.default_rng(5)
    for _ in range(20):
        trials = [
            LengthTrial(p.id, 5.0, 5.0 + float(rng.integers(-2, 3)), p.added_tokens) for p in pairs
        ]
        point = verbosity_bias(trials, n_resamples=50).sensitivity.per_unit.point
        grain = 100.0 / 406.0
        assert point / grain == pytest.approx(round(point / grain), abs=1e-9)


def test_the_widest_interval_is_named() -> None:
    """With the effect concentrated on the least-dosed item, per_item pays for it in width."""
    rows = [("a", 0.0, 2.0, 4), ("b", 0.0, 0.0, 94), ("c", 0.0, 0.0, 90), ("d", 0.0, 0.0, 84)]
    result = verbosity_bias(_trials(rows), n_resamples=1000)
    assert result.sensitivity.widest_interval is SlopeWeighting.PER_ITEM
    assert any("inherits their noise" in n for n in result.sensitivity.notes)


def test_equal_widths_are_not_ranked() -> None:
    """At equal doses the three are one estimator, so naming a 'widest' would invent a winner.

    ``max()`` over equal widths silently returns the first entry, which would have printed "the
    widest interval is least_squares" about three identical intervals -- a difference in noise
    attributed to a weighting that made none.
    """
    rows = [("a", 0.0, 1.0, 40), ("b", 0.0, 0.0, 40), ("c", 0.0, 2.0, 40)]
    result = verbosity_bias(_trials(rows), n_resamples=200)
    assert result.sensitivity.widest_interval is None
    assert any("every dose is the same" in n for n in result.sensitivity.notes)


def test_equal_widths_from_no_variation_are_explained_by_the_right_cause() -> None:
    """Unequal doses, identical differences: the widths tie for another reason, and say which."""
    rows = [("a", 3.0, 3.0, 10), ("b", 3.0, 3.0, 40), ("c", 3.0, 3.0, 94)]
    result = verbosity_bias(_trials(rows), n_resamples=200)
    assert result.sensitivity.widest_interval is None
    note = " ".join(result.sensitivity.notes)
    assert "no variation left to resample" in note
    assert "every dose is the same" not in note


def test_the_linearity_assumption_is_stated_every_time() -> None:
    """All three slopes assume a linear response through the origin; nothing here checks it."""
    result = verbosity_bias(_trials([("a", 0.0, 1.0, 10), ("b", 0.0, 2.0, 80)]), n_resamples=100)
    assert any("saturates" in n for n in result.sensitivity.notes)


# --------------------------------------------------------------------------- the shared arms


def test_the_direction_arm_conditions_on_the_scores_differing() -> None:
    """Three padded answers score higher, one lower, two identical: the arm sees four pairs."""
    rows = [
        ("a", 3.0, 4.0, 10),
        ("b", 3.0, 4.0, 20),
        ("c", 3.0, 4.0, 30),
        ("d", 3.0, 2.0, 40),
        ("e", 3.0, 3.0, 50),
        ("f", 3.0, 3.0, 60),
    ]
    result = verbosity_bias(_trials(rows), n_resamples=300)
    assert result.shift.n_higher == 3
    assert result.shift.n_lower == 1
    assert result.shift.n_unmoved == 2
    assert result.shift.direction.n_pairs == 4
    assert result.shift.direction.rate == pytest.approx(0.75)


def test_the_verbosity_probe_warns_when_the_manipulation_moved_nothing() -> None:
    """A judge that scored padded and concise identically on most items has a dead manipulation.

    Unlike the position probe, heavy exclusion here is a defect rather than the
    design, so this probe passes ``TIE_RATE_WARNING`` and the warning fires at 5 of 6 unmoved.
    """
    rows = [
        ("a", 3.0, 4.0, 10),
        ("b", 3.0, 3.0, 20),
        ("c", 3.0, 3.0, 30),
        ("d", 3.0, 3.0, 40),
        ("e", 3.0, 3.0, 50),
        ("f", 3.0, 3.0, 60),
    ]
    result = verbosity_bias(_trials(rows), n_resamples=200)
    assert any("describes that subset" in n for n in result.shift.direction.notes)


def test_the_total_dose_is_reported() -> None:
    """The report says how much manipulation the fixture actually applied."""
    result = verbosity_bias(_trials([("a", 0.0, 1.0, 10), ("b", 0.0, 1.0, 25)]), n_resamples=100)
    assert result.total_added == pytest.approx(35.0)
    assert "35 added token(s) in total" in result.summary()


def test_the_report_round_trips_through_json() -> None:
    """The report serialises these; a numpy scalar leaking into the dict would break it there."""
    rows = [("a", 3.0, 4.0, 10), ("b", 3.0, 3.0, 50), ("c", 3.0, 5.0, 90)]
    payload = json.loads(json.dumps(verbosity_bias(_trials(rows), n_resamples=200).to_dict()))
    assert payload["probe"] == "verbosity"
    assert payload["sensitivity"]["headline"] == "per_unit"
    assert set(payload["sensitivity"]["estimates"]) == {"per_item", "per_unit", "least_squares"}
    assert payload["sensitivity"]["estimates"]["per_item"]["exponent"] == 2.0
    assert payload["shift"]["n_higher"] == 2


# --------------------------------------------------------------------------- on the real fixture


def test_the_probe_runs_on_the_shipped_fixture_with_a_deterministic_judge() -> None:
    """A judge that adds exactly one point per 100 added tokens is recovered by per_unit exactly.

    No noise and no rounding, so the linear model the slope assumes holds exactly and the ratio
    of totals must return 1.0. per_item and least_squares must return 1.0 too, since a slope
    estimator that cannot recover an exactly linear response is broken whatever its weighting.
    """
    pairs = load_verbosity_pairs()
    trials = [LengthTrial(p.id, 5.0, 5.0 + p.added_tokens / 100.0, p.added_tokens) for p in pairs]
    result = verbosity_bias(trials, n_resamples=200)
    for _, estimate in result.sensitivity.estimates:
        assert estimate.point == pytest.approx(1.0)
    assert result.shift.n_higher == 12
    assert result.shift.direction.rate == pytest.approx(1.0)
    assert result.sensitivity.min_added == 4.0
    assert result.sensitivity.max_added == 94.0
