"""The cluster bootstrap: resampling units, not ratings.

The behaviour these tests pin down is the design decision in ``DESIGN.md`` section 5. A unit
drawn twice must become two units; the interval must widen when there are fewer items; the seed
must be recorded and honoured; degenerate resamples must be counted rather than dropped.
"""

from __future__ import annotations

import numpy as np
import pytest

from judgecheck.agreement import alpha
from judgecheck.data import DataError, Level, Ratings
from judgecheck.resample import (
    DEFAULT_SEED,
    alpha_with_interval,
    cluster_bootstrap,
    resample_units,
)


def noisy_ratings(n_units: int, *, seed: int, agreement: float = 0.75) -> Ratings:
    """Three raters over ``n_units`` items on a 1-5 ordinal scale, with tunable agreement."""
    rng = np.random.default_rng(seed)
    records = []
    for unit in range(n_units):
        truth = int(rng.integers(1, 6))
        for rater in range(3):
            value = truth if rng.random() < agreement else int(rng.integers(1, 6))
            records.append((f"u{unit:04d}", f"r{rater}", str(value)))
    return Ratings.from_records(records, level=Level.ORDINAL, categories=tuple("12345"))


def perfect_ratings(n_units: int = 30) -> Ratings:
    records = [(f"u{u:03d}", f"r{r}", str(u % 5 + 1)) for u in range(n_units) for r in range(3)]
    return Ratings.from_records(records, level=Level.ORDINAL, categories=tuple("12345"))


# ------------------------------------------------------------------ resample_units


def test_a_unit_drawn_twice_becomes_two_units() -> None:
    """The single most important property here.

    Collapsing a repeated draw into one unit would fabricate raters -- unit ``u0`` rated by
    three raters, drawn twice, would look like one unit rated six times -- and inflate the
    apparent amount of agreement information in the sample. Each draw gets its own identifier.
    """
    ratings = noisy_ratings(5, seed=1)
    drawn = resample_units(ratings, [0, 0, 3])
    assert drawn.n_units == 3
    assert drawn.n_observations == 9
    assert drawn.units == ("0#u0000", "1#u0000", "2#u0003")


def test_resampled_units_stay_lexicographically_sorted() -> None:
    """Draw indices are zero-padded so sort order still equals draw order (data.py invariant)."""
    ratings = noisy_ratings(12, seed=2)
    drawn = resample_units(ratings, list(range(12)))
    assert list(drawn.units) == sorted(drawn.units)
    assert drawn.units[0].startswith("00#")


def test_resampling_preserves_values_and_raters() -> None:
    ratings = noisy_ratings(6, seed=3)
    drawn = resample_units(ratings, [4])
    original = ratings.matrix()[:, 4]
    assert np.allclose(drawn.matrix()[:, 0], original, equal_nan=True)


def test_resample_units_validates_positions() -> None:
    ratings = noisy_ratings(4, seed=4)
    with pytest.raises(DataError, match="at least one unit"):
        resample_units(ratings, [])
    with pytest.raises(DataError, match="out of range"):
        resample_units(ratings, [0, 9])


# ------------------------------------------------------------------ the interval


def test_bootstrap_is_reproducible_from_its_seed() -> None:
    ratings = noisy_ratings(40, seed=5)
    first = alpha_with_interval(ratings, n_resamples=200, seed=7)
    second = alpha_with_interval(ratings, n_resamples=200, seed=7)
    different = alpha_with_interval(ratings, n_resamples=200, seed=8)
    assert np.array_equal(first.replicates, second.replicates)
    assert not np.array_equal(first.replicates, different.replicates)
    assert first.seed == 7


def test_the_seed_is_recorded_in_the_result() -> None:
    result = alpha_with_interval(noisy_ratings(20, seed=6), n_resamples=100)
    assert result.seed == DEFAULT_SEED
    assert f"seed={DEFAULT_SEED}" in result.summary()


def test_the_interval_brackets_the_point_estimate() -> None:
    ratings = noisy_ratings(60, seed=9)
    result = alpha_with_interval(ratings, n_resamples=500)
    assert result.point == pytest.approx(alpha(ratings).value)
    assert result.low <= result.point <= result.high
    assert result.n_units == 60


def test_the_interval_narrows_with_more_items() -> None:
    """Width is a function of the number of *items*, which is what the cluster bootstrap says.

    Resampling individual ratings instead would make width a function of the number of ratings,
    so adding a fourth rater to the same 40 items would appear to buy precision it does not
    buy: those ratings are of the same 40 things.
    """
    narrow = alpha_with_interval(noisy_ratings(400, seed=10), n_resamples=300)
    wide = alpha_with_interval(noisy_ratings(40, seed=10), n_resamples=300)
    assert (narrow.high - narrow.low) < (wide.high - wide.low)


def test_tail_probabilities_are_reported_against_the_conventional_thresholds() -> None:
    result = alpha_with_interval(noisy_ratings(80, seed=12), n_resamples=400)
    thresholds = [t for t, _ in result.tail_probabilities]
    assert thresholds == [0.667, 0.800]
    assert all(0.0 <= p <= 1.0 for _, p in result.tail_probabilities)
    assert "P(<0.667)" in result.summary()


def test_perfect_agreement_gives_a_degenerate_interval_at_one() -> None:
    result = alpha_with_interval(perfect_ratings(), n_resamples=200)
    assert result.point == pytest.approx(1.0)
    assert result.low == pytest.approx(1.0)
    assert result.high == pytest.approx(1.0)
    assert dict(result.tail_probabilities)[0.800] == pytest.approx(0.0)


def test_degenerate_resamples_are_counted_not_dropped_silently() -> None:
    """With few units and a lopsided value distribution some resamples make alpha undefined.

    A resample in which every drawn unit carries the same value has zero expected disagreement,
    so alpha is 0/0. Those resamples cannot enter the percentiles, but hiding them would turn
    the interval into a conditional one without saying so.
    """
    records = [
        *[(f"u{u}", f"r{r}", "a") for u in range(4) for r in range(3)],
        *[("u4", f"r{r}", "b") for r in range(3)],
    ]
    ratings = Ratings.from_records(records, level=Level.NOMINAL, categories=("a", "b"))
    result = cluster_bootstrap(
        ratings, lambda sample: alpha(sample).value, n_resamples=300, seed=13
    )
    assert result.n_degenerate > 0
    assert f"{result.n_degenerate}/300 resamples undefined" in result.summary()


def test_bootstrap_validates_its_arguments() -> None:
    ratings = noisy_ratings(10, seed=14)
    with pytest.raises(DataError, match="n_resamples"):
        alpha_with_interval(ratings, n_resamples=0)
    with pytest.raises(DataError, match="confidence"):
        alpha_with_interval(ratings, confidence=1.0)


def test_bootstrap_works_for_any_statistic_not_only_alpha() -> None:
    """The bootstrap takes a callable, so kappas and probe statistics reuse it unchanged."""
    ratings = noisy_ratings(30, seed=15)
    result = cluster_bootstrap(
        ratings,
        lambda sample: float(np.nanmean(sample.matrix())),
        n_resamples=200,
        seed=16,
        thresholds=(),
    )
    assert result.tail_probabilities == ()
    assert result.low < result.point < result.high
