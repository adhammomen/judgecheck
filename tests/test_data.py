"""Tests for the rating container and the reliability data matrix.

The fixture below is an **unbalanced dataset authored for these tests** -- three observers over
twelve units, with missing observations, singly-rated units and an unused category. It is not
taken from any publication and no coefficient value is asserted against it here; its only job
is to exercise the shape decisions in ``DESIGN.md`` section 2.

The cited worked examples that pin down coefficient *values* arrive with the coefficients
themselves, where each carries its full arithmetic inline so the expected number is
verifiable without owning the cited source (``DESIGN.md`` section 9.2).
"""

from __future__ import annotations

import numpy as np
import pytest

from judgecheck.data import DataError, Level, Observation, Ratings

# Observers A, B, C over units 1..12; "*" denotes a missing observation.
#      unit:  1  2  3  4  5  6  7  8  9 10 11 12
#   obs A  :  *  *  *  *  2  1  3  3  *  3  *  *
#   obs B  :  1  *  2  1  3  3  4  3  *  *  *  *
#   obs C  :  *  *  2  1  3  4  4  *  2  *  1  *
UNBALANCED: dict[str, dict[str, float]] = {
    "A": {"5": 2, "6": 1, "7": 3, "8": 3, "10": 3},
    "B": {"1": 1, "3": 2, "4": 1, "5": 3, "6": 3, "7": 4, "8": 3},
    "C": {"3": 2, "4": 1, "5": 3, "6": 4, "7": 4, "9": 2, "11": 1},
}


def unbalanced_ratings(level: Level = Level.ORDINAL) -> Ratings:
    """Build the unbalanced three-observer fixture described in the module docstring."""
    records = [
        Observation(unit=unit, rater=rater, value=value)
        for rater, row in UNBALANCED.items()
        for unit, value in row.items()
    ]
    return Ratings.from_records(records, level=level, categories=("1", "2", "3", "4"))


def simple() -> Ratings:
    return Ratings.from_records(
        [("u1", "r1", "yes"), ("u1", "r2", "no"), ("u2", "r1", "yes"), ("u2", "r2", "yes")],
        level=Level.NOMINAL,
        categories=("yes", "no"),
    )


# ------------------------------------------------------------------ shape


def test_worked_example_shape() -> None:
    r = unbalanced_ratings()
    # 5 + 7 + 7 = 19 ratings; units 2 and 12 are unrated so 10 units appear.
    assert r.n_observations == 19
    assert r.n_raters == 3
    assert r.n_units == 10
    assert "2" not in r.units and "12" not in r.units
    assert not r.is_fully_crossed


def test_matrix_places_values_and_nans() -> None:
    r = unbalanced_ratings()
    m = r.matrix()
    assert m.shape == (3, 10)
    # 19 observed cells, 3*10 - 19 = 11 missing.
    assert int(np.sum(~np.isnan(m))) == 19
    assert int(np.sum(np.isnan(m))) == 11
    # Codes are positions in the declared categories ("1","2","3","4") -> value 2 is code 1.
    a, u5 = r.raters.index("A"), r.units.index("5")
    assert m[a, u5] == 1.0
    # Observer A did not rate unit 1.
    assert np.isnan(m[a, r.units.index("1")])


def test_units_and_raters_are_sorted_for_reproducibility() -> None:
    shuffled = Ratings.from_records(
        [("u2", "rb", 1.0), ("u1", "ra", 2.0), ("u1", "rb", 3.0), ("u2", "ra", 4.0)],
        level=Level.INTERVAL,
    )
    assert shuffled.units == ("u1", "u2")
    assert shuffled.raters == ("ra", "rb")
    assert np.array_equal(shuffled.matrix(), np.array([[2.0, 4.0], [3.0, 1.0]]))


def test_pairable_units_excludes_singly_rated_units() -> None:
    r = unbalanced_ratings()
    # Units 1, 9, 10 and 11 carry exactly one rating each; the other six carry two or three.
    counts = dict(zip(r.units, r.observations_per_unit().tolist(), strict=True))
    assert counts == {
        "1": 1,
        "3": 2,
        "4": 2,
        "5": 3,
        "6": 3,
        "7": 3,
        "8": 2,
        "9": 1,
        "10": 1,
        "11": 1,
    }
    pairable = {r.units[i] for i in r.pairable_units()}
    assert pairable == {"3", "4", "5", "6", "7", "8"}


# ------------------------------------------------------------------ validation


def test_duplicate_unit_rater_pair_is_rejected() -> None:
    with pytest.raises(DataError, match="duplicate observation"):
        Ratings.from_records(
            [("u1", "r1", 1.0), ("u1", "r1", 2.0)],
            level=Level.INTERVAL,
        )


def test_value_outside_declared_categories_is_rejected() -> None:
    with pytest.raises(DataError, match="not in the declared categories"):
        Ratings.from_records([("u1", "r1", "maybe")], level=Level.NOMINAL, categories=("yes", "no"))


def test_declared_category_nobody_used_is_kept() -> None:
    r = Ratings.from_records(
        [("u1", "r1", "yes"), ("u1", "r2", "yes")],
        level=Level.NOMINAL,
        categories=("yes", "no", "refuse"),
    )
    assert r.categories == ("yes", "no", "refuse")


def test_numeric_level_rejects_string_values() -> None:
    with pytest.raises(DataError, match="requires numeric values"):
        Ratings.from_records([("u1", "r1", "good")], level=Level.INTERVAL)


def test_numeric_level_rejects_non_finite_values() -> None:
    with pytest.raises(DataError, match="finite"):
        Ratings.from_records([("u1", "r1", float("nan"))], level=Level.INTERVAL)


def test_ratio_level_rejects_negative_values() -> None:
    with pytest.raises(DataError, match="non-negative"):
        Ratings.from_records([("u1", "r1", -1.0)], level=Level.RATIO)


def test_categories_are_rejected_for_numeric_levels() -> None:
    with pytest.raises(DataError, match="not meaningful"):
        Ratings.from_records([("u1", "r1", 1.0)], level=Level.INTERVAL, categories=("a",))


def test_empty_dataset_is_rejected() -> None:
    with pytest.raises(DataError, match="no observations"):
        Ratings.from_records([], level=Level.NOMINAL)


def test_booleans_are_not_accepted_as_ratings() -> None:
    """`True` would silently code as 1.0 and hide a schema mistake."""
    with pytest.raises(DataError, match="must be a string or a number"):
        Ratings.from_records([{"unit": "u1", "rater": "r1", "value": True}], level=Level.NOMINAL)


def test_integer_and_string_labels_collapse_to_the_same_category() -> None:
    r = Ratings.from_records(
        [("u1", "r1", 3), ("u1", "r2", "3")], level=Level.ORDINAL, categories=("1", "2", "3")
    )
    assert np.array_equal(r.matrix(), np.array([[2.0], [2.0]]))


# ------------------------------------------------------------------ record forms


def test_mapping_and_tuple_records_agree() -> None:
    from_tuples = simple()
    from_mappings = Ratings.from_records(
        [
            {"unit": "u1", "rater": "r1", "value": "yes"},
            {"unit": "u1", "rater": "r2", "value": "no"},
            {"unit": "u2", "rater": "r1", "value": "yes"},
            {"unit": "u2", "rater": "r2", "value": "yes"},
        ],
        level=Level.NOMINAL,
        categories=("yes", "no"),
    )
    assert np.array_equal(from_tuples.matrix(), from_mappings.matrix())


def test_mapping_record_missing_key_is_rejected() -> None:
    with pytest.raises(DataError, match="missing key"):
        Ratings.from_records([{"unit": "u1", "value": "yes"}], level=Level.NOMINAL)


def test_unrecognised_record_shape_is_rejected() -> None:
    with pytest.raises(DataError, match="cannot interpret record"):
        Ratings.from_records([("u1", "r1")], level=Level.NOMINAL)  # type: ignore[list-item]


# ------------------------------------------------------------------ selection


def test_with_raters_preserves_values_and_categories() -> None:
    r = unbalanced_ratings()
    ab = r.with_raters(["A", "B"])
    assert ab.raters == ("A", "B")
    assert ab.categories == ("1", "2", "3", "4")
    assert ab.n_observations == 12
    # Observer A's rating of unit 5 survives the round-trip through labels.
    assert ab.matrix()[ab.raters.index("A"), ab.units.index("5")] == 1.0


def test_with_raters_rejects_unknown_rater() -> None:
    with pytest.raises(DataError, match="unknown raters"):
        simple().with_raters(["r1", "nope"])


def test_with_units_restricts_to_selected_positions() -> None:
    r = unbalanced_ratings()
    kept = r.with_units(r.pairable_units())
    assert kept.units == ("3", "4", "5", "6", "7", "8")
    assert kept.n_observations == 15


def test_selection_that_empties_the_dataset_is_rejected() -> None:
    with pytest.raises(DataError, match="removed every observation"):
        simple().with_units([])


def test_interval_values_survive_selection_unrounded() -> None:
    r = Ratings.from_records(
        [("u1", "r1", 0.25), ("u1", "r2", 7.5), ("u2", "r1", 3.125)], level=Level.INTERVAL
    )
    kept = r.with_units([0])
    assert sorted(kept.values.tolist()) == [0.25, 7.5]


# ------------------------------------------------------------------ describe


def test_describe_reports_shape_and_excluded_units() -> None:
    text = unbalanced_ratings().describe()
    assert "19 ratings of 10 units by 3 raters" in text
    assert "unbalanced" in text
    assert "4 unit(s) rated only once" in text


def test_level_categorical_flag() -> None:
    assert Level.NOMINAL.is_categorical and Level.ORDINAL.is_categorical
    assert not Level.INTERVAL.is_categorical and not Level.RATIO.is_categorical


# ------------------------------------------------------------------ inferred ordinal order


def test_inferred_ordinal_order_is_numeric_not_lexicographic() -> None:
    """Undeclared ordinal labels ``1..10`` are ordered 1 < 2 < ... < 10, not ``"1" < "10" < "2"``.

    Sorting the labels as strings once put ``10`` between ``1`` and
    ``2``, so a judge agreeing with a human to within a point on a 1-10 rubric -- and scoring 9 and
    10 at the top -- read as ordinal alpha 0.36 rather than 0.96, silently. The order of an ordinal
    scale is the one fact the level asserts; it cannot come from string collation.
    """
    ratings = Ratings.from_records(
        [("u1", "a", 9), ("u1", "b", 10), ("u2", "a", 1), ("u2", "b", 2)], level=Level.ORDINAL
    )
    assert ratings.categories == ("1", "2", "9", "10")
    assert np.array_equal(ratings.matrix(), np.array([[2.0, 0.0], [3.0, 1.0]]))


def test_inferred_ordinal_order_refuses_non_numeric_labels() -> None:
    """``poor/fair/good`` has an order, but only the user knows it; alphabetical is a guess."""
    with pytest.raises(DataError, match="declare 'categories'"):
        Ratings.from_records(
            [("u1", "a", "poor"), ("u1", "b", "good"), ("u2", "a", "fair"), ("u2", "b", "fair")],
            level=Level.ORDINAL,
        )


def test_inferred_nominal_order_is_unaffected() -> None:
    """Nominal alpha ignores order, so non-numeric nominal labels still need no declaration."""
    ratings = Ratings.from_records(
        [("u1", "a", "yes"), ("u1", "b", "no"), ("u2", "a", "no"), ("u2", "b", "no")],
        level=Level.NOMINAL,
    )
    assert ratings.categories == ("no", "yes")
