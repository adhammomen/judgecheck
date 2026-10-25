"""Simulated precision, planning, and the coverage of our own bootstrap interval.

These tests are deliberately small -- a few hundred simulations, a few hundred resamples --
because their job is to pin behaviour, not to produce the numbers a reader should quote. The
publishable runs live in ``examples/how_many_items.py``, which states its own settings.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from judgecheck.data import DataError, Level, Ratings
from judgecheck.precision import (
    alpha_precision,
    bootstrap_coverage,
    estimate_population_alpha,
    inclusion_probability,
    observed_design_sensitivity,
    plan_units,
    precision_curve,
)
from judgecheck.simulate import LatentScaleModel

RUBRIC = LatentScaleModel(latent_alpha=0.75, n_raters=3, scale=(1, 5))


# ------------------------------------------------------------------ the sampling distribution


def test_more_items_narrow_the_band_at_roughly_the_root_n_rate() -> None:
    """Quadrupling the items should roughly halve the half-width.

    "Roughly" is doing real work: alpha is a ratio of two dependent sums, so root-n is the
    behaviour of its linearisation rather than an identity, and the band itself is estimated
    from 300 draws. The assertion is therefore an interval around 2, wide enough to survive
    Monte Carlo noise and narrow enough to fail if the simulation were resampling something
    other than whole datasets.
    """
    small = alpha_precision(RUBRIC, 50, n_simulations=300, seed=1)
    large = alpha_precision(RUBRIC, 200, n_simulations=300, seed=1)
    assert large.half_width < small.half_width
    assert 1.5 < small.half_width / large.half_width < 2.6


def test_alpha_is_biased_low_in_small_samples() -> None:
    """Fifteen items understate alpha by around 0.03 against the same model at 400 items.

    This is not noise: D_o is unbiased for the within-unit disagreement, but D_e is computed
    from the observed spread of ratings, which is itself shrunk at small n. The ratio inherits
    the shrinkage. It is the reason a small pilot's alpha should never be quoted as if it were
    the value a larger run would reproduce. It is *not* enough to show up reliably as one-sided
    misses in the coverage study -- the example script runs that test and cannot resolve the
    direction -- so the bias is asserted here, where 400 simulations can see it, and left
    unasserted there, where a hundred and fifty cannot.
    """
    tiny = alpha_precision(RUBRIC, 15, n_simulations=400, seed=7)
    big = alpha_precision(RUBRIC, 400, n_simulations=400, seed=7)
    assert tiny.mean < big.mean - 0.02
    assert tiny.half_width > 4 * big.half_width


def test_the_split_gap_reports_the_simulation_s_own_error() -> None:
    """The half-width is an estimate too, and the two halves of the run disagree about it."""
    estimate = alpha_precision(RUBRIC, 60, n_simulations=200, seed=2)
    assert estimate.split_gap > 0.0
    assert estimate.split_gap < estimate.half_width


def test_a_precision_estimate_reproduces_from_its_seed() -> None:
    first = alpha_precision(RUBRIC, 40, n_simulations=100, seed=3)
    second = alpha_precision(RUBRIC, 40, n_simulations=100, seed=3)
    assert np.array_equal(first.estimates, second.estimates)
    assert first.summary() == second.summary()


def test_a_single_simulation_cannot_describe_a_distribution() -> None:
    with pytest.raises(DataError, match="at least 2"):
        alpha_precision(RUBRIC, 30, n_simulations=1)


def test_a_continuous_model_refuses_to_exceed_the_coincidence_matrix_cap() -> None:
    """The cost note in the module docstring, enforced with a message that says what to do."""
    continuous = LatentScaleModel(latent_alpha=0.7, n_raters=3, scale=None)
    with pytest.raises(DataError, match="scale=\\(low, high\\)"):
        alpha_precision(continuous, 5000, n_simulations=5)


# ------------------------------------------------------------------ where rounding lands


def test_rounding_to_a_rubric_moves_the_population_alpha_well_away_from_the_latent_value() -> None:
    """A latent alpha of 0.75 emerges from a 1-5 rubric at about 0.69.

    Rounding adds within-rater variance and clipping compresses the tails; both push alpha
    down, and the gap of roughly 0.06 is larger than most of the differences these tools get
    used to argue about. This is exactly why the model's knob is named ``latent_alpha`` and the
    realized value is measured rather than assumed.
    """
    realized = estimate_population_alpha(RUBRIC, n_units=20_000, seed=5)
    assert 0.66 < realized < 0.71
    assert realized < RUBRIC.latent_alpha - 0.03


def test_the_analytic_and_simulated_population_alphas_agree_for_a_continuous_model() -> None:
    """One 600-unit draw against the closed form -- the cheap direction of the same check."""
    continuous = LatentScaleModel(latent_alpha=0.65, n_raters=3, scale=None)
    realized = estimate_population_alpha(continuous, n_units=600, seed=6)
    assert realized == pytest.approx(continuous.latent_population_alpha, abs=0.05)


def test_estimating_a_continuous_population_alpha_at_scale_is_refused_with_a_way_out() -> None:
    continuous = LatentScaleModel(latent_alpha=0.65, scale=None)
    with pytest.raises(DataError, match="latent_population_alpha"):
        estimate_population_alpha(continuous)


# ------------------------------------------------------------------ planning


def test_precision_curve_points_do_not_move_when_the_grid_grows() -> None:
    """Each size is seeded from its own value, so adding a point cannot rewrite the others.

    Without this, a planner who extends the grid to check a larger design would see every
    earlier number shift, and would have no way to tell that from a real effect of the change.
    """
    short = precision_curve(RUBRIC, (40, 80), n_simulations=60, seed=9)
    long = precision_curve(RUBRIC, (80, 40, 160), n_simulations=60, seed=9)
    assert [e.n_units for e in long] == [40, 80, 160]
    assert np.array_equal(short[0].estimates, long[0].estimates)
    assert np.array_equal(short[1].estimates, long[1].estimates)


def test_plan_units_returns_the_smallest_grid_point_that_meets_the_target() -> None:
    plan = plan_units(
        RUBRIC, max_half_width=0.12, unit_counts=(25, 50, 100, 200), n_simulations=200
    )
    assert plan.n_units is not None
    chosen = next(e for e in plan.curve if e.n_units == plan.n_units)
    assert chosen.half_width <= 0.12
    smaller = [e for e in plan.curve if e.n_units < plan.n_units]
    assert all(e.half_width > 0.12 for e in smaller)
    assert "assumes:" in plan.note


def test_plan_units_warns_when_the_margin_is_inside_its_own_monte_carlo_error() -> None:
    """Set the target a hair above what the winner achieved; the plan must say so.

    A planner reading "100 items" off a run whose half-width is uncertain by more than the
    margin is reading the seed, and the note says which grid points are equally consistent.
    """
    baseline = plan_units(
        RUBRIC, max_half_width=0.12, unit_counts=(25, 50, 100, 200), n_simulations=200
    )
    winner = next(e for e in baseline.curve if e.n_units == baseline.n_units)
    marginal = plan_units(
        RUBRIC,
        max_half_width=winner.half_width + winner.split_gap / 2.0,
        unit_counts=(25, 50, 100, 200),
        n_simulations=200,
    )
    assert marginal.n_units == baseline.n_units
    assert "Monte Carlo error" in marginal.note


def test_plan_units_admits_when_no_grid_point_is_good_enough() -> None:
    plan = plan_units(RUBRIC, max_half_width=0.001, unit_counts=(25, 50), n_simulations=60)
    assert plan.n_units is None
    assert "no grid point reaches" in plan.summary()


def test_plan_units_rejects_a_meaningless_target() -> None:
    with pytest.raises(DataError, match="max_half_width must be positive"):
        plan_units(RUBRIC, max_half_width=0.0)


# ------------------------------------------------------------------ coverage of our own interval


def test_the_bootstrap_interval_is_scored_against_a_known_truth() -> None:
    """A small coverage run: it must be near nominal, and must report the miss directions.

    The settings here are too small to publish a coverage figure from -- 40 datasets give a
    standard error of about 0.03 on the coverage itself -- so the assertion is a wide band. The
    real run is in the example script.
    """
    result = bootstrap_coverage(
        RUBRIC, 60, true_alpha=0.688, n_simulations=40, n_resamples=120, seed=4
    )
    assert 0.80 <= result.coverage <= 1.0
    assert result.missed_low + result.missed_high + round(
        result.coverage * result.n_simulations
    ) == (result.n_simulations)
    assert result.standard_error > 0.0
    assert "coverage" in result.summary()


def test_coverage_refuses_to_guess_the_truth_for_a_rounded_model() -> None:
    """``latent_alpha`` is not the truth once the ratings are rounded, so it is not defaulted to."""
    with pytest.raises(DataError, match="true_alpha is required"):
        bootstrap_coverage(RUBRIC, 40, n_simulations=5, n_resamples=20)


def test_coverage_defaults_to_the_analytic_truth_for_a_continuous_model() -> None:
    continuous = LatentScaleModel(latent_alpha=0.7, n_raters=3, scale=None)
    result = bootstrap_coverage(continuous, 40, n_simulations=8, n_resamples=40, seed=8)
    assert result.true_alpha == pytest.approx(0.7, abs=1e-12)


# ------------------------------------------------------------------ survivorship in density


def test_inclusion_probability_inverts_a_hand_computed_density() -> None:
    """Three raters each present with probability 1/2.

    A unit survives unless all three ratings are missing, which happens with probability
    1/8, so the density among surviving units is 0.5 / (1 - 0.125) = 4/7 = 0.571429. The
    inversion must return 0.5 from 4/7 -- that is, it must not confuse "57% of the ratings you
    can see are present" with "57% of the ratings that could have existed do".
    """
    assert inclusion_probability(4 / 7, 3) == pytest.approx(0.5, abs=1e-9)
    assert inclusion_probability(1.0, 3) == 1.0


def test_inclusion_probability_round_trips_through_a_simulation() -> None:
    """The algebra above, checked against data the model actually produced."""
    model = LatentScaleModel(latent_alpha=0.7, n_raters=4, rating_probability=0.4)
    ratings = model.sample(4000, np.random.default_rng(13))
    density = ratings.n_observations / (ratings.n_units * ratings.n_raters)
    assert density > 0.4 + 0.02  # the naive reading is visibly wrong
    assert inclusion_probability(density, 4) == pytest.approx(0.4, abs=0.02)


def test_a_density_below_one_over_m_is_impossible() -> None:
    with pytest.raises(DataError, match="cannot fall below"):
        inclusion_probability(0.2, 3)


# ------------------------------------------------------------------ observed designs


def test_observed_design_sensitivity_copies_the_shape_of_a_real_dataset() -> None:
    """The unit count, rater count, category count and missingness all come from the data."""
    rng = np.random.default_rng(11)
    records = [
        (f"u{u:03d}", f"r{r}", str(int(rng.integers(1, 6))))
        for u in range(80)
        for r in range(3)
        if rng.random() < 0.7
    ]
    ratings = Ratings.from_records(records, level=Level.ORDINAL, categories=tuple("12345"))
    estimate = observed_design_sensitivity(ratings, latent_alpha=0.8, n_simulations=100, seed=12)
    assert estimate.n_units == ratings.n_units
    assert math.isfinite(estimate.half_width)
    assert estimate.half_width > 0.0


def test_observed_design_sensitivity_refuses_nominal_data() -> None:
    """A latent-quality model produces near misses; a nominal judge's errors are not near misses."""
    records = [(f"u{u}", f"r{r}", "allow") for u in range(5) for r in range(2)]
    ratings = Ratings.from_records(records, level=Level.NOMINAL, categories=("allow", "block"))
    with pytest.raises(DataError, match="confusion model"):
        observed_design_sensitivity(ratings, latent_alpha=0.7, n_simulations=10)


def test_observed_design_sensitivity_refuses_continuous_data() -> None:
    records = [(f"u{u}", f"r{r}", float(u + r)) for u in range(5) for r in range(2)]
    ratings = Ratings.from_records(records, level=Level.INTERVAL)
    with pytest.raises(DataError, match="declared categories"):
        observed_design_sensitivity(ratings, latent_alpha=0.7, n_simulations=10)
