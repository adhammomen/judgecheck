"""The generative model, and the algebra that calibrates it.

The model is only useful if the alpha it claims to produce is the alpha it produces. Two of
these tests check that against the derivation in the module docstring, and one of them checks
it against a Monte Carlo run rather than against more algebra.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from judgecheck.agreement import alpha
from judgecheck.data import DataError, Level
from judgecheck.simulate import LatentScaleModel

# ------------------------------------------------------------------ calibration algebra


@pytest.mark.parametrize(
    ("target", "expected_ratio"),
    [(1.0, 0.0), (0.8, 0.5), (0.5, 1.0), (0.2, 2.0)],
)
def test_noise_is_the_inverse_of_the_alpha_identity(target: float, expected_ratio: float) -> None:
    """Sigma / tau = sqrt((1 - alpha) / alpha).

    At alpha = 0.8 that is sqrt(0.25) = 0.5, at 0.5 it is 1, at 0.2 it is sqrt(4) = 2, and at 1
    the raters are noiseless. These four are checkable without a calculator, which is why they
    are the cases pinned.
    """
    model = LatentScaleModel(latent_alpha=target, truth_sd=1.0)
    assert model.rater_noise_sd == pytest.approx(expected_ratio, abs=1e-12)


def test_population_alpha_returns_the_requested_value_without_offsets() -> None:
    """With equal raters the derivation collapses to tau^2 / (tau^2 + sigma^2) = alpha."""
    for target in (0.3, 0.55, 0.9):
        model = LatentScaleModel(latent_alpha=target, scale=None)
        assert model.latent_population_alpha == pytest.approx(target, abs=1e-12)


def test_an_offset_rater_lowers_the_population_alpha_by_a_computable_amount() -> None:
    """Three raters, alpha 0.6 (so sigma^2 = 2/3), offsets (0, 0, 0.8).

    The offsets have population variance 0.64/3 - (0.8/3)^2 = 0.213333 - 0.071111 = 0.142222.
    Observed disagreement carries sigma^2 + m V_c / (m - 1) = 0.666667 + 3(0.142222)/2 = 0.88.
    Expected disagreement carries tau^2 + sigma^2 + V_c = 1 + 0.666667 + 0.142222 = 1.808889.
    So alpha = 1 - 0.88 / 1.808889 = 1 - 18/37 = 19/37 = 0.513514.

    This is the ICC finding in another coefficient's language: a systematic rater offset
    is disagreement that more items cannot average away.
    """
    model = LatentScaleModel(
        latent_alpha=0.6, n_raters=3, scale=None, rater_offsets=(0.0, 0.0, 0.8)
    )
    assert model.latent_population_alpha == pytest.approx(19 / 37, abs=1e-12)
    assert model.latent_population_alpha < model.latent_alpha


def test_a_uniform_offset_changes_nothing() -> None:
    """Shifting every rater by the same amount moves the scale, not the agreement."""
    shifted = LatentScaleModel(latent_alpha=0.7, scale=None, rater_offsets=(2.0, 2.0, 2.0))
    assert shifted.latent_population_alpha == pytest.approx(0.7, abs=1e-12)


def test_simulated_alpha_converges_to_the_derived_population_value() -> None:
    """The algebra above, checked against 200 simulated datasets rather than more algebra.

    Continuous ratings at interval level, 60 units, three raters. The mean of the simulated
    estimates must land on ``latent_population_alpha`` to within Monte Carlo error plus the
    small-sample downward bias of alpha itself, which is a few thousandths at this size. The
    tolerance of 0.025 is roughly five standard errors of the mean, so a mis-derived
    coefficient -- the offsets term is the easy one to get wrong, and dropping the m/(m-1)
    factor would move the target by 0.03 -- fails this test.
    """
    for offsets in ((), (0.0, 0.0, 0.8)):
        model = LatentScaleModel(latent_alpha=0.6, n_raters=3, scale=None, rater_offsets=offsets)
        rng = np.random.default_rng(20260811)
        estimates = [alpha(model.sample(60, rng)).value for _ in range(200)]
        assert float(np.mean(estimates)) == pytest.approx(model.latent_population_alpha, abs=0.025)


# ------------------------------------------------------------------ sampling


def test_a_complete_design_is_fully_crossed_and_declared_ordinal() -> None:
    model = LatentScaleModel(latent_alpha=0.7, n_raters=4, scale=(1, 5))
    ratings = model.sample(50, np.random.default_rng(0))
    assert (ratings.n_units, ratings.n_raters) == (50, 4)
    assert ratings.is_fully_crossed
    assert ratings.level is Level.ORDINAL
    assert ratings.categories == ("1", "2", "3", "4", "5")


def test_rounding_stays_inside_the_declared_scale() -> None:
    """Clipping matters: an unclipped latent draw at tau = 1 leaves the 1-5 scale routinely."""
    model = LatentScaleModel(latent_alpha=0.4, truth_sd=2.0, scale=(1, 5))
    values = model.sample(400, np.random.default_rng(1)).values
    assert values.min() >= 0.0
    assert values.max() <= 4.0  # category positions, i.e. labels "1" through "5"


def test_a_continuous_model_is_declared_interval_with_no_categories() -> None:
    model = LatentScaleModel(latent_alpha=0.7, scale=None)
    ratings = model.sample(20, np.random.default_rng(2))
    assert ratings.level is Level.INTERVAL
    assert ratings.categories is None


def test_missingness_produces_an_unbalanced_design() -> None:
    """The normal shape for a judge that rates everything and humans who rate a subset.

    The observation count is the one that matches ``rating_probability`` directly: 300 units by
    3 raters at 0.5 gives 450 ratings on average. The *realized* unit count is lower than 300,
    because a unit can lose all three of its ratings (probability 0.125), and a unit with no
    ratings is not a row of NaNs -- it is absent, exactly as it would be in real data. That is
    why the naive observed density here comes out near 0.57 rather than 0.5, and why
    ``observed_design_sensitivity`` inverts the relation instead of plugging the density in.
    """
    model = LatentScaleModel(latent_alpha=0.7, n_raters=3, rating_probability=0.5)
    ratings = model.sample(300, np.random.default_rng(3))
    assert not ratings.is_fully_crossed
    assert 420 < ratings.n_observations < 480
    assert 240 < ratings.n_units < 285


def test_the_same_seed_gives_the_same_dataset() -> None:
    model = LatentScaleModel(latent_alpha=0.7)
    first = model.sample(30, np.random.default_rng(4))
    second = model.sample(30, np.random.default_rng(4))
    assert np.array_equal(first.values, second.values)
    assert first.units == second.units


def test_perfect_reliability_produces_identical_raters() -> None:
    """Alpha of 1 means sigma = 0, and every rater returns the latent truth exactly."""
    model = LatentScaleModel(latent_alpha=1.0, scale=None)
    matrix = model.sample(25, np.random.default_rng(5)).matrix()
    assert np.allclose(matrix, matrix[0], atol=1e-12)
    assert alpha(model.sample(25, np.random.default_rng(5))).value == pytest.approx(1.0)


def test_describe_states_the_assumption_a_plan_rests_on() -> None:
    model = LatentScaleModel(latent_alpha=0.75, rating_probability=0.6, rater_offsets=(0, 0, 0.5))
    text = model.describe()
    assert "latent alpha 0.750" in text
    assert "60% of ratings present" in text
    assert "rater offsets" in text


# ------------------------------------------------------------------ validation


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"latent_alpha": 0.0}, "latent_alpha must lie"),
        ({"latent_alpha": 1.2}, "latent_alpha must lie"),
        ({"latent_alpha": 0.5, "n_raters": 1}, "at least two raters"),
        ({"latent_alpha": 0.5, "truth_sd": 0.0}, "truth_sd must be positive"),
        ({"latent_alpha": 0.5, "rating_probability": 0.0}, "rating_probability must lie"),
        ({"latent_alpha": 0.5, "rater_offsets": (0.0, 1.0)}, "rater_offsets has 2 entries"),
        ({"latent_alpha": 0.5, "scale": (5, 1)}, "increasing"),
    ],
)
def test_the_model_refuses_an_inadmissible_configuration(
    kwargs: dict[str, object], message: str
) -> None:
    with pytest.raises(DataError, match=message):
        LatentScaleModel(**kwargs)  # type: ignore[arg-type]


def test_sampling_zero_units_is_an_error() -> None:
    with pytest.raises(DataError, match="n_units must be at least 1"):
        LatentScaleModel(latent_alpha=0.5).sample(0, np.random.default_rng(6))


def test_total_missingness_is_an_error_rather_than_an_empty_dataset() -> None:
    """A one-in-a-million draw, but it must fail loudly rather than return nothing."""
    model = LatentScaleModel(latent_alpha=0.5, n_raters=2, rating_probability=1e-9)
    with pytest.raises(DataError, match="missingness removed every observation"):
        model.sample(3, np.random.default_rng(7))


def test_noise_is_finite_at_the_smallest_admissible_alpha() -> None:
    """Guarding the boundary: alpha just above zero is enormous noise, not an exception."""
    assert math.isfinite(LatentScaleModel(latent_alpha=1e-6).rater_noise_sd)
