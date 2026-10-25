"""The DESIGN.md section 4 decision table, exercised branch by branch.

There is no arithmetic to hand-compute here, so these tests check a different property: that
every coefficient the table names is *either* recommended *or* refused with a stated reason, on
every design shape. A decision rule that silently omits an option is worse than one that says no,
because the user cannot tell the difference between "not applicable" and "not implemented".

The load-bearing test is :func:`test_every_named_coefficient_is_accounted_for_on_every_shape` --
a completeness check over the cross-product of shapes.
"""

from __future__ import annotations

from collections.abc import Callable

import pytest

from judgecheck import Level, Observation, Ratings, recommend
from judgecheck.agreement import cohen_kappa, fleiss_kappa, gwet_ac1, icc
from judgecheck.data import DataError
from judgecheck.recommend import SKEW_TRIGGER

#: Every coefficient the section 4 table names. Each must be either recommended or refused.
NAMED = ("cohen", "fleiss", "gwet_ac1", "icc", "spearman/kendall")


def build(
    rows: dict[str, str],
    *,
    level: Level = Level.ORDINAL,
    categories: tuple[str, ...] | None = ("1", "2", "3"),
) -> Ratings:
    """Build a dataset from rater -> per-unit character rows, with ``.`` meaning not rated."""
    records = [
        Observation(f"u{index + 1:02d}", rater, value)
        for rater, row in rows.items()
        for index, value in enumerate(row)
        if value != "."
    ]
    return Ratings.from_records(records, level=level, categories=categories)


def numeric(rows: dict[str, tuple[float, ...]]) -> Ratings:
    """Build a numeric interval-level dataset from rater -> per-unit score rows."""
    records = [
        Observation(f"u{index + 1:02d}", rater, value)
        for rater, row in rows.items()
        for index, value in enumerate(row)
    ]
    return Ratings.from_records(records, level=Level.INTERVAL)


def named(pairs: tuple[tuple[str, str], ...]) -> set[str]:
    """Return the coefficient names from an ``also`` / ``unavailable`` list."""
    return {name.split("(")[0] for name, _ in pairs}


# ------------------------------------------------------------------ the primary


def test_alpha_is_always_the_primary_and_names_the_level() -> None:
    """Alpha is admissible on every shape this container can hold, so it always leads."""
    for ratings in (
        build({"r1": "123", "r2": "231"}),
        build({"r1": "123", "r2": "23.", "r3": "1.."}),
        numeric({"r1": (1.0, 2.0), "r2": (2.0, 3.0)}),
    ):
        assert recommend(ratings).primary.startswith("alpha(")
    assert recommend(build({"r1": "123", "r2": "231"})).primary == "alpha(ordinal)"
    assert recommend(numeric({"r1": (1.0, 2.0), "r2": (2.0, 3.0)})).primary == "alpha(interval)"


def test_the_reason_for_alpha_cites_what_about_this_design_requires_it() -> None:
    """On an unbalanced design the reason must say alpha is the only native option.

    On a balanced one it must concede that the kappa family is admissible too, rather than
    overselling. A decision rule that gives the same reason for every input is not a rule.
    """
    unbalanced = recommend(build({"r1": "123", "r2": "23.", "r3": "1.."}))
    assert "unbalanced" in unbalanced.reason
    assert "only coefficient here that is defined" in unbalanced.reason

    balanced = recommend(build({"r1": "123", "r2": "231"}))
    assert "kappa family is admissible too" in balanced.reason
    assert "unbalanced" not in balanced.reason


def test_ordinal_data_gets_the_squared_rank_distance_note() -> None:
    """The level is the single most consequential choice, so it is spelled out, not implied."""
    assert "1-versus-5 disagreement costs more" in recommend(build({"r1": "12", "r2": "23"})).reason


# ------------------------------------------------------------------ completeness


@pytest.mark.parametrize(
    ("label", "factory"),
    [
        ("two raters ordinal balanced", lambda: build({"r1": "1233", "r2": "2312"})),
        (
            "two raters nominal balanced",
            lambda: build({"r1": "1233", "r2": "2312"}, level=Level.NOMINAL),
        ),
        ("three raters balanced", lambda: build({"r1": "1233", "r2": "2312", "r3": "3121"})),
        ("three raters unbalanced", lambda: build({"r1": "1233", "r2": "231.", "r3": "31.."})),
        (
            "two raters interval crossed",
            lambda: numeric({"r1": (1.0, 2.0, 5.0), "r2": (2.0, 3.0, 4.0)}),
        ),
        (
            "two raters interval gappy",
            lambda: numeric({"r1": (1.0, 2.0), "r2": (2.0, 3.0)}).with_units([0]),
        ),
        (
            "skewed nominal",
            lambda: build({"r1": "1111111112", "r2": "1111111111"}, level=Level.NOMINAL),
        ),
    ],
)
def test_every_named_coefficient_is_accounted_for_on_every_shape(
    label: str, factory: Callable[[], Ratings]
) -> None:
    """Each of the five table entries is either recommended or refused, on every design shape.

    No entry may be silently dropped: a user who came looking for Fleiss' kappa on unbalanced
    data must get the reason it cannot be computed, not an absence.
    """
    ratings = factory()
    result = recommend(ratings)
    accounted = named(result.also) | named(result.unavailable)
    missing = {entry.split("(")[0] for entry in NAMED} - accounted
    assert not missing, f"{label}: unaccounted for -> {sorted(missing)}"
    # And no entry may appear on both sides at once.
    assert not (named(result.also) & named(result.unavailable)), label


@pytest.mark.parametrize(
    ("label", "factory"),
    [
        ("two raters ordinal balanced", lambda: build({"r1": "1233", "r2": "2312"})),
        ("three raters unbalanced", lambda: build({"r1": "1233", "r2": "231.", "r3": "31.."})),
        (
            "two raters interval crossed",
            lambda: numeric({"r1": (1.0, 2.0, 5.0), "r2": (2.0, 3.0, 4.0)}),
        ),
        (
            "nominal three raters",
            lambda: build({"r1": "123", "r2": "231", "r3": "312"}, level=Level.NOMINAL),
        ),
    ],
)
def test_recommendations_actually_run_and_refusals_actually_refuse(
    label: str, factory: Callable[[], Ratings]
) -> None:
    """The table's promises are checked against the coefficients themselves.

    Every coefficient the table recommends must compute without raising, and every one it refuses
    must raise ``DataError`` when called anyway. This is what keeps the decision rule honest as
    the coefficients evolve: drift between the table and the implementations fails here.
    """
    ratings = factory()
    result = recommend(ratings)
    callers = {
        "cohen": lambda r: cohen_kappa(r),
        "fleiss": fleiss_kappa,
        "gwet_ac1": gwet_ac1,
        "icc": icc,
    }
    for entry, _ in result.also:
        name = entry.split("(")[0]
        if name in callers:
            callers[name](ratings)  # must not raise
    for entry, _ in result.unavailable:
        name = entry.split("(")[0]
        if name in callers:
            with pytest.raises(DataError):
                callers[name](ratings)
            continue
        assert name == "spearman/kendall", f"{label}: unexpected refusal {entry!r}"


# ------------------------------------------------------------------ individual branches


def test_cohens_kappa_is_offered_for_two_raters_and_refused_for_three() -> None:
    """The single most common misuse in published judge evaluations gets an explicit refusal."""
    two = recommend(build({"r1": "123", "r2": "231"}, level=Level.NOMINAL))
    assert "cohen" in named(two.also)

    three = recommend(build({"r1": "123", "r2": "231", "r3": "312"}, level=Level.NOMINAL))
    reasons = dict(three.unavailable)
    assert "exactly two raters; this design has 3" in reasons["cohen"]


def test_ordinal_two_rater_data_is_offered_weighted_kappa_with_the_icc_relation() -> None:
    """The weighted form is the right one for ordinal data, and the ICC relation is n-dependent."""
    result = recommend(build({"r1": "123", "r2": "231"}))
    entries = dict(result.also)
    assert "cohen(quadratic)" in entries
    assert "ICC = n k_w / (n - 1 + k_w)" in entries["cohen(quadratic)"]


def test_nominal_two_rater_data_is_warned_about_the_kappa_paradox() -> None:
    """Unweighted kappa gets the paradox warning attached at the point of recommendation."""
    entries = dict(recommend(build({"r1": "123", "r2": "231"}, level=Level.NOMINAL)).also)
    assert "cohen" in entries
    assert "90% raw agreement" in entries["cohen"]


def test_fleiss_is_refused_on_unbalanced_data_with_the_subset_argument() -> None:
    """The refusal must explain why forcing a rectangle is not a neutral fix."""
    reasons = dict(recommend(build({"r1": "1233", "r2": "231.", "r3": "31.."})).unavailable)
    assert "same number of ratings on every unit" in reasons["fleiss"]
    assert "that subset is not random" in reasons["fleiss"]


def test_fleiss_at_two_raters_is_offered_as_scotts_pi_rather_than_omitted() -> None:
    """A computable coefficient must be named, even when a convention is preferred over it.

    At two raters Fleiss' kappa is Scott's pi. It is redundant *in intent* with Cohen's kappa but
    not *in value* -- the two differ only in whether the marginal is pooled or multiplied per
    rater -- so reporting both isolates how much that one modelling choice moved the number. The
    first draft of this module dropped the entry silently at k = 2; the completeness test above is
    what caught it.
    """
    entries = dict(recommend(build({"r1": "1233", "r2": "2312"}, level=Level.NOMINAL)).also)
    assert "At two raters it *is* Scott's pi" in entries["fleiss"]
    three = dict(
        recommend(build({"r1": "123", "r2": "231", "r3": "312"}, level=Level.NOMINAL)).also
    )
    assert "Scott's pi" in three["fleiss"]
    assert "At two raters" not in three["fleiss"]


def test_gwet_is_highlighted_when_marginals_are_skewed_past_the_trigger() -> None:
    """Past the trigger the note says kappa collapses; below it, that AC1 should sit near kappa."""
    skewed = dict(
        recommend(build({"r1": "1" * 19 + "2", "r2": "1" * 20}, level=Level.NOMINAL)).also
    )
    assert "kappa's chance term collapses" in skewed["gwet_ac1"]
    assert f"{SKEW_TRIGGER:.0%}" in skewed["gwet_ac1"]

    even = dict(recommend(build({"r1": "1212", "r2": "1221"}, level=Level.NOMINAL)).also)
    assert "not badly skewed" in even["gwet_ac1"]
    assert "the divergence is the signal" in even["gwet_ac1"]


def test_the_skew_trigger_fires_at_the_documented_threshold() -> None:
    """20 units, 2 raters: 34 of 40 ratings in the modal category is 85%, exactly the trigger."""
    modal = "1" * 17 + "2" * 3
    at_threshold = build({"r1": modal, "r2": modal}, level=Level.NOMINAL)
    assert "collapses" in dict(recommend(at_threshold).also)["gwet_ac1"]

    below = "1" * 16 + "2" * 4  # 32/40 = 80%
    assert (
        "not badly skewed"
        in dict(recommend(build({"r1": below, "r2": below}, level=Level.NOMINAL)).also)["gwet_ac1"]
    )


def test_icc_is_offered_only_on_crossed_numeric_designs_and_says_what_it_adds() -> None:
    """The variance-component argument is the reason to run it, so it is the reason given."""
    entries = dict(recommend(numeric({"r1": (1.0, 2.0, 5.0), "r2": (2.0, 3.0, 4.0)})).also)
    assert "separate a systematic rater offset" in entries["icc"]


def test_icc_is_refused_on_categorical_data_and_points_at_as_interval() -> None:
    """The escape hatch is named, together with the assertion taking it commits you to."""
    reasons = dict(recommend(build({"r1": "123", "r2": "231"})).unavailable)
    assert "as_interval()" in reasons["icc"]
    assert "equally spaced" in reasons["icc"]


def test_rank_correlation_is_always_labelled_association_not_agreement() -> None:
    """The confusion this label prevents is the one that most flatters a judge."""
    entries = dict(recommend(build({"r1": "123", "r2": "231"})).also)
    assert entries["spearman/kendall"].startswith("ASSOCIATION, NOT AGREEMENT")
    assert "three points above the human consensus" in entries["spearman/kendall"]


def test_rank_correlation_is_refused_on_nominal_data_and_beyond_two_raters() -> None:
    """No order means no ranks; more than two raters means it is not a single number."""
    nominal = dict(recommend(build({"r1": "123", "r2": "231"}, level=Level.NOMINAL)).unavailable)
    assert "nominal categories have no order" in nominal["spearman/kendall"]

    three = dict(recommend(build({"r1": "123", "r2": "231", "r3": "312"})).unavailable)
    assert "with_raters()" in three["spearman/kendall"]


# ------------------------------------------------------------------ rendering


def test_summary_renders_the_shape_the_choice_and_both_lists() -> None:
    """The block is what a report header prints, so it must carry all four parts."""
    text = recommend(build({"r1": "1233", "r2": "231.", "r3": "31.."})).summary()
    assert "design    :" in text
    assert "primary   : alpha(ordinal)" in text
    assert "also      :" in text
    assert "not usable: fleiss" in text
    # The shape line is the container's own description, not a paraphrase of it.
    assert "ratings per unit min=" in text


# ---------------------------------------------------------------------- AC1's comparator


def _also(rec: object) -> dict[str, str]:
    return dict(rec.also)  # type: ignore[attr-defined]


def test_ac1_is_never_told_to_sit_near_a_kappa_the_design_cannot_compute() -> None:
    """AC1 must not be told to sit near a kappa the design cannot compute.

    Unbalanced, three raters: neither kappa is usable, so "expect it near kappa" is a
    sentence about a number the report cannot print. Exactly that line once appeared beside
    AC1 0.196 in the shipped example. The comparator must be one that is printed.
    """
    rec = recommend(build({"r1": "1233", "r2": "231.", "r3": "31.."}))
    unusable = {name for name, _ in rec.unavailable}
    assert {"cohen", "fleiss"} <= unusable
    why = _also(rec)["gwet_ac1"]
    assert "near kappa" not in why
    assert "alpha(nominal)" in why
    assert "alpha(nominal)" in _also(rec)  # ordinal data: nominal alpha is a separate line
    assert "unweighted" in why  # on ordinal data AC1 ignores the order


def test_ac1_on_nominal_data_without_kappa_points_at_the_primary() -> None:
    rec = recommend(
        build(
            {"r1": "abba", "r2": "ab.b", "r3": "a..."}, level=Level.NOMINAL, categories=("a", "b")
        )
    )
    why = _also(rec)["gwet_ac1"]
    assert "near kappa" not in why
    assert "primary" in why
    assert "alpha(nominal)" not in _also(rec)  # the primary already is nominal alpha


def test_ac1_names_the_kappa_that_is_printed_when_one_is() -> None:
    rec = recommend(build({"r1": "1233", "r2": "2313"}, level=Level.NOMINAL))
    assert "Cohen's kappa" in _also(rec)["gwet_ac1"]
    rec3 = recommend(build({"r1": "1233", "r2": "2313", "r3": "1213"}, level=Level.NOMINAL))
    assert "Fleiss' kappa" in _also(rec3)["gwet_ac1"]


def test_cohen_on_a_partially_crossed_pair_says_what_it_drops() -> None:
    rec = recommend(build({"r1": "1233", "r2": "231."}, level=Level.NOMINAL))
    assert "3 unit(s) both raters rated" in _also(rec)["cohen"]


def test_a_balanced_interval_design_does_not_call_the_kappa_family_admissible() -> None:
    """The kappa family is named as admissible on categorical levels only.

    On a balanced two-rater interval file the primary's reason once said
    "the kappa family is admissible too", and the next two lines said Cohen and Fleiss need
    categorical data. At interval level the balanced-design companion is the ICC.
    """
    records = [
        Observation(f"u{i}", rater, float(v))
        for i in range(6)
        for rater, v in (("a", i), ("b", i + (i % 2)))
    ]
    rec = recommend(Ratings.from_records(records, level=Level.INTERVAL))
    assert "kappa family is admissible" not in rec.summary()
