"""ICC(2,1) and ICC(2,k), against worked examples computed by hand in full.

Definition: Shrout & Fleiss (1979) form 2; McGraw & Wong (1996) ``ICC(A,1)`` / ``ICC(A,k)``. As
everywhere in this repo, every expected value below is derived inline in the test docstring --
sums of squares, mean squares, variance components, the division -- so the arithmetic rather than
the citation is the ground truth (``DESIGN.md`` section 9.2).

Three independent checks run here, and the third is the one that would be hardest to fool:

1. Two hand-computed ANOVAs, one with zero residual and one with all three components non-zero.
2. The **mean-square closed form** ``(MS_R - MS_E) / (MS_R + (k-1) MS_E + k (MS_C - MS_E) / n)``,
   implemented in this file and checked against ``src``, which builds the coefficient from
   variance components instead.
3. An **exact algebraic identity against quadratically weighted kappa**, which was written
   independently in ``kappa.py`` from a completely different definition (a confusion matrix, not
   an ANOVA):

       ICC(2,1) = n * kappa_w / (n - 1 + kappa_w)

   derived below in :func:`test_icc_equals_quadratic_kappa_by_exact_identity`. Note the shape:
   the two coefficients are *not* equal, they converge as ``n`` grows. ``DESIGN.md`` section 4
   originally claimed plain equivalence, which this identity corrects.
"""

from __future__ import annotations

import numpy as np
import pytest

from judgecheck.agreement import alpha, as_interval, cohen_kappa, icc
from judgecheck.agreement.icc import ICCResult, icc_average, icc_single
from judgecheck.data import DataError, Level, Ratings

# EXAMPLE A -- three raters who rank four units identically but sit at different levels.
# Rater 2 is rater 1 plus one point; rater 3 is rater 1 plus two. Residual is exactly zero.
#
#           r1  r2  r3
#   u1       1   2   3
#   u2       3   4   5
#   u3       5   6   7
#   u4       7   8   9
OFFSET_ROWS: dict[str, tuple[float, ...]] = {
    "r1": (1.0, 3.0, 5.0, 7.0),
    "r2": (2.0, 4.0, 6.0, 8.0),
    "r3": (3.0, 5.0, 7.0, 9.0),
}

# EXAMPLE B -- three units, two raters, all three variance components non-zero.
#
#           r1  r2
#   u1       1   2
#   u2       2   4
#   u3       6   6
NOISY_ROWS: dict[str, tuple[float, ...]] = {"r1": (1.0, 2.0, 6.0), "r2": (2.0, 4.0, 6.0)}

# The ordinal fixture from test_kappa.py, on which quadratically weighted kappa is 0.75.
WEIGHTED_R1 = "112233"
WEIGHTED_R2 = "122333"


def numeric(rows: dict[str, tuple[float, ...]], *, level: Level = Level.INTERVAL) -> Ratings:
    """Build a fully crossed numeric dataset from rater -> per-unit score rows."""
    records = [
        (f"u{index + 1}", rater, value)
        for rater, row in rows.items()
        for index, value in enumerate(row)
    ]
    return Ratings.from_records(records, level=level)


def icc_from_mean_squares(result: ICCResult) -> tuple[float, float]:
    """Return ICC(2,1) and ICC(2,k) from the mean-square closed form.

    This is the form quoted in Shrout & Fleiss and in most software; ``src`` instead builds the
    coefficients from variance components. The two are algebraically identical, so agreeing here
    is a check that the algebra was carried out correctly in both places::

        ICC(2,1) = (MS_R - MS_E) / (MS_R + (k-1) MS_E + k (MS_C - MS_E) / n)
        ICC(2,k) = (MS_R - MS_E) / (MS_R + (MS_C - MS_E) / n)
    """
    n, k = float(result.n_units), float(result.n_raters)
    numerator = result.ms_units - result.ms_error
    single = numerator / (
        result.ms_units + (k - 1.0) * result.ms_error + k * (result.ms_raters - result.ms_error) / n
    )
    average = numerator / (result.ms_units + (result.ms_raters - result.ms_error) / n)
    return single, average


# ------------------------------------------------------------------ worked examples


def test_icc_worked_example_pure_rater_offset() -> None:
    """EXAMPLE A: ICC(2,1) = 20/23, ICC(2,3) = 20/21.

    Values (n = 4 units, k = 3 raters), grand mean = 5:

        unit means : 2, 4, 6, 8        rater means : 4, 5, 6

        SS_R = k * sum (unit mean - grand)^2 = 3 * (9 + 1 + 1 + 9)   = 60
        SS_C = n * sum (rater mean - grand)^2 = 4 * (1 + 0 + 1)      =  8
        SS_T = sum over all 12 cells of (value - 5)^2
             = 16+9+4 + 4+1+0 + 0+1+4 + 4+9+16                       = 68
        SS_E = 68 - 60 - 8                                           =  0

        MS_R = 60 / 3 = 20     MS_C = 8 / 2 = 4     MS_E = 0 / 6 = 0

        var_units  = (20 - 0) / 3 = 20/3
        var_raters = ( 4 - 0) / 4 = 1
        var_error  = 0

        ICC(2,1) = (20/3) / (20/3 + 1 + 0)       = 20/23 = 0.8695652...
        ICC(2,3) = (20/3) / (20/3 + (1 + 0)/3)   = 20/21 = 0.9523810...

    This is the case the toolkit exists for. All three raters rank the four units *identically*
    -- a consistency ICC or a Spearman correlation would be exactly 1.00 -- and absolute-agreement
    ICC(2,1) is 0.87, because they do not agree on the level. A judge running two points high has
    perfect rank agreement and is still not interchangeable with a human.
    """
    result = icc(numeric(OFFSET_ROWS))
    assert result.ms_units == pytest.approx(20.0)
    assert result.ms_raters == pytest.approx(4.0)
    assert result.ms_error == pytest.approx(0.0)
    assert result.var_units == pytest.approx(20.0 / 3.0)
    assert result.var_raters == pytest.approx(1.0)
    assert result.var_error == pytest.approx(0.0)
    assert result.single == pytest.approx(20.0 / 23.0)
    assert result.average == pytest.approx(20.0 / 21.0)
    assert result.is_defined


def test_offset_only_data_puts_every_disagreement_in_the_rater_component() -> None:
    """EXAMPLE A's disagreement is 100% systematic offset and 0% noise.

    That distinction is the ICC's contribution over alpha, which reports only their sum. Here it
    says: do not average more judge samples, fix the scale anchors.
    """
    result = icc(numeric(OFFSET_ROWS))
    assert result.var_error == pytest.approx(0.0)
    assert result.var_raters > 0.0
    # 1 / (20/3 + 1) = 3/23 = 13.0% of total variance is systematic rater offset.
    assert "rater offset 13.0%" in result.summary()
    assert "residual 0.0%" in result.summary()


def test_icc_worked_example_all_components_non_zero() -> None:
    """EXAMPLE B: ICC(2,1) = 6/7, ICC(2,2) = 12/13.

    Values (n = 3 units, k = 2 raters), grand mean = 21/6 = 3.5:

        unit means : 1.5, 3, 6         rater means : 3, 4

        SS_R = 2 * (4 + 0.25 + 6.25)      = 21
        SS_C = 3 * (0.25 + 0.25)          =  1.5
        SS_T = 6.25+2.25 + 2.25+0.25 + 6.25+6.25 = 23.5
        SS_E = 23.5 - 21 - 1.5            =  1

        MS_R = 21 / 2 = 10.5   MS_C = 1.5 / 1 = 1.5   MS_E = 1 / (2*1) = 0.5

        var_units  = (10.5 - 0.5) / 2 = 5
        var_raters = ( 1.5 - 0.5) / 3 = 1/3
        var_error  = 0.5

        ICC(2,1) = 5 / (5 + 1/3 + 1/2)         = 5 / (35/6)  = 6/7   = 0.8571429...
        ICC(2,2) = 5 / (5 + (1/3 + 1/2) / 2)   = 5 / (65/12) = 12/13 = 0.9230769...
    """
    result = icc(numeric(NOISY_ROWS))
    assert result.ms_units == pytest.approx(10.5)
    assert result.ms_raters == pytest.approx(1.5)
    assert result.ms_error == pytest.approx(0.5)
    assert result.var_units == pytest.approx(5.0)
    assert result.var_raters == pytest.approx(1.0 / 3.0)
    assert result.var_error == pytest.approx(0.5)
    assert result.single == pytest.approx(6.0 / 7.0)
    assert result.average == pytest.approx(12.0 / 13.0)


def test_average_rating_icc_is_never_below_the_single_rating_icc() -> None:
    """Averaging k raters cancels rater offset and noise by a factor of k, so ICC(2,k) >= ICC(2,1).

    Checked on both worked examples and on randomised designs.
    """
    for rows in (OFFSET_ROWS, NOISY_ROWS):
        result = icc(numeric(rows))
        assert result.average >= result.single

    rng = np.random.default_rng(11)
    for _ in range(40):
        n, k = int(rng.integers(3, 20)), int(rng.integers(2, 6))
        rows = {f"r{j}": tuple(rng.normal(size=n) * 3.0) for j in range(k)}
        result = icc(numeric(rows))
        if result.is_defined and result.single > 0.0:
            assert result.average >= result.single - 1e-12


# ------------------------------------------------------------------ cross-checks


def test_variance_component_form_matches_the_mean_square_closed_form() -> None:
    """``src`` builds the ICC from variance components; the mean-square form must agree exactly.

    Two ways of writing the same algebra, one of them implemented in this file. Checked over
    randomised balanced designs including a badly-behaved one (a single degenerate rater).
    """
    rng = np.random.default_rng(23)
    for trial in range(60):
        n, k = int(rng.integers(2, 25)), int(rng.integers(2, 7))
        rows = {f"r{j}": tuple(rng.normal(loc=j, scale=1.5, size=n)) for j in range(k)}
        if trial % 7 == 0:  # one rater emitting a constant
            rows["r0"] = (2.0,) * n
        result = icc(numeric(rows))
        if not result.is_defined:
            continue
        single, average = icc_from_mean_squares(result)
        assert result.single == pytest.approx(single, abs=1e-12, rel=1e-12)
        assert result.average == pytest.approx(average, abs=1e-12, rel=1e-12)


def test_the_sums_of_squares_decompose_exactly() -> None:
    """``SS_total = SS_units + SS_raters + SS_error`` for a crossed design.

    ``src`` computes the residual from its own definition rather than by this subtraction, because
    subtracting can land a hair below zero on perfectly additive data and a negative ``MS_E`` would
    push the ICC above 1. The identity is therefore a cross-check here rather than an
    implementation detail there. Recovered from the mean squares, which is all the result carries.
    """
    rng = np.random.default_rng(53)
    for _ in range(40):
        n, k = int(rng.integers(2, 20)), int(rng.integers(2, 6))
        rows = {f"r{j}": tuple(rng.normal(loc=j * 0.4, scale=2.0, size=n)) for j in range(k)}
        ratings = numeric(rows)
        result = icc(ratings)
        ss_units = result.ms_units * (n - 1)
        ss_raters = result.ms_raters * (k - 1)
        ss_error = result.ms_error * (n - 1) * (k - 1)
        scores = ratings.matrix().T
        ss_total = float(((scores - scores.mean()) ** 2).sum())
        assert ss_units + ss_raters + ss_error == pytest.approx(ss_total, rel=1e-12)
        assert ss_error >= 0.0


def test_perfectly_additive_data_never_pushes_the_icc_above_one() -> None:
    """The residual is exactly zero here, so ICC(2,1) must be at or below 1, never a shade over.

    Constructed as ``score = unit effect + rater effect`` with no interaction, at a scale where
    the subtraction ``SS_total - SS_units - SS_raters`` loses precision. If the residual were
    computed that way it could come out negative, making MS_E negative and the coefficient > 1.
    """
    rng = np.random.default_rng(59)
    for _ in range(30):
        n, k = int(rng.integers(3, 15)), int(rng.integers(2, 5))
        unit_effect = rng.normal(scale=1e4, size=n)
        rater_effect = rng.normal(scale=1e-3, size=k)
        rows = {f"r{j}": tuple(unit_effect + rater_effect[j]) for j in range(k)}
        result = icc(numeric(rows))
        assert result.ms_error >= 0.0
        assert result.single <= 1.0
        assert result.average <= 1.0


def test_icc_equals_quadratic_kappa_by_exact_identity() -> None:
    """ICC(2,1) = n * kappa_w / (n - 1 + kappa_w) for two raters and quadratic weights.

    The derivation. Write ``u_i = x_i - xbar``, ``v_i = y_i - ybar``, population variances
    ``s_x^2``, ``s_y^2`` and covariance ``c`` (all dividing by n), and ``S = s_x^2 + s_y^2 +
    (xbar - ybar)^2``.

    Quadratically weighted kappa. Its observed disagreement is ``mean (x_i - y_i)^2`` and its
    expected disagreement is ``E(X - Y)^2`` under independent marginals, which is ``S``. Since
    ``mean (x_i - y_i)^2 = s_x^2 + s_y^2 - 2c + (xbar - ybar)^2 = S - 2c``:

        kappa_w = 1 - (S - 2c) / S = 2c / S

    The ANOVA, for k = 2. With ``r_i`` the unit means and ``d_i = x_i - y_i``:

        SS_R = 2 sum (r_i - grand)^2 = (1/2) sum (u_i + v_i)^2 = (n/2)(s_x^2 + 2c + s_y^2)
        SS_C = n (xbar - ybar)^2 / 2
        SS_E = (1/2) sum (d_i - dbar)^2 = (n/2)(s_x^2 - 2c + s_y^2)

    so ``MS_R - MS_E = 2nc/(n-1)``, and the ICC(2,1) denominator
    ``MS_R + MS_E + 2(MS_C - MS_E)/n`` collapses to ``S + 2c/(n-1)``. Hence

        ICC(2,1) = [2nc/(n-1)] / [S + 2c/(n-1)] = 2nc / [(n-1) S + 2c]

    and substituting ``c = kappa_w * S / 2`` cancels S entirely:

        ICC(2,1) = n kappa_w / (n - 1 + kappa_w)

    On the six-unit ordinal fixture, kappa_w = 0.75 (pinned independently in test_kappa.py), so
    ICC(2,1) = 6 * 0.75 / (5 + 0.75) = 4.5 / 5.75 = 18/23 = 0.7826087.

    Two independently written estimators -- one from a confusion matrix, one from an ANOVA --
    satisfying an exact identity is a stronger check than either matching its own worked example.
    It also corrects the ``DESIGN.md`` section 4 claim of plain equivalence: the coefficients are
    equal only in the limit, and at n = 6 they differ by 0.03.
    """
    records = [
        (f"u{index:02d}", rater, value)
        for rater, row in (("r1", WEIGHTED_R1), ("r2", WEIGHTED_R2))
        for index, value in enumerate(row)
    ]
    ordinal = Ratings.from_records(records, level=Level.ORDINAL, categories=("1", "2", "3"))

    kappa_w = cohen_kappa(ordinal, weights="quadratic").value
    assert kappa_w == pytest.approx(0.75)

    result = icc(as_interval(ordinal))
    n = float(ordinal.n_units)
    assert result.single == pytest.approx(n * kappa_w / (n - 1.0 + kappa_w))
    assert result.single == pytest.approx(18.0 / 23.0)
    assert result.single != pytest.approx(kappa_w, abs=1e-3)  # equal only asymptotically


def test_the_kappa_icc_identity_holds_on_randomised_two_rater_data() -> None:
    """The identity is exact, not approximate: it must hold to floating-point noise everywhere."""
    rng = np.random.default_rng(31)
    for _ in range(120):
        n, q = int(rng.integers(4, 40)), int(rng.integers(2, 8))
        first = rng.integers(0, q, n)
        second = np.clip(first + rng.integers(-q, q + 1, n), 0, q - 1)
        categories = tuple(str(c) for c in range(q))
        records = [
            (f"u{index:03d}", rater, categories[int(value)])
            for rater, row in (("r1", first), ("r2", second))
            for index, value in enumerate(row)
        ]
        ordinal = Ratings.from_records(records, level=Level.ORDINAL, categories=categories)
        kappa_w = cohen_kappa(ordinal, weights="quadratic").value
        result = icc(as_interval(ordinal))
        if not (np.isfinite(kappa_w) and result.is_defined):
            continue
        predicted = n * kappa_w / (n - 1.0 + kappa_w)
        assert result.single == pytest.approx(predicted, abs=1e-12, rel=1e-12)


def test_icc_and_interval_alpha_agree_that_offset_is_disagreement() -> None:
    """Both coefficients must penalise EXAMPLE A's rater offset; neither may report near-perfect.

    They are not equal -- alpha's chance correction is built from the pooled value distribution,
    the ICC's from an ANOVA -- but a systematic offset is absolute disagreement under both, and
    the point of running them together is that they say the same thing about the same failure.
    """
    result = icc(numeric(OFFSET_ROWS))
    interval_alpha = alpha(numeric(OFFSET_ROWS)).value
    assert 0.75 < interval_alpha < 0.95
    assert 0.75 < result.single < 0.95


# ------------------------------------------------------------------ refusals and edges


def test_icc_refuses_categorical_data_and_names_the_alternative() -> None:
    """Category positions are not measurements, so the ICC must refuse rather than average them."""
    records = [
        (f"u{index}", rater, value)
        for rater, row in (("r1", "abab"), ("r2", "abba"))
        for index, value in enumerate(row)
    ]
    ordinal = Ratings.from_records(records, level=Level.ORDINAL, categories=("a", "b"))
    with pytest.raises(DataError, match="interval measurements"):
        icc(ordinal)


def test_icc_refuses_an_unbalanced_design_and_names_alpha() -> None:
    """Form 2 has no definition for a missing cell; refusing beats dropping units silently."""
    records = [("u1", "r1", 1.0), ("u1", "r2", 2.0), ("u2", "r1", 3.0)]
    with pytest.raises(DataError, match="fully crossed"):
        icc(Ratings.from_records(records, level=Level.INTERVAL))


def test_icc_refuses_a_single_unit_because_ms_units_has_no_degrees_of_freedom() -> None:
    """N - 1 = 0 would divide by zero; the message says which quantity ran out."""
    records = [("u1", "r1", 1.0), ("u1", "r2", 2.0)]
    with pytest.raises(DataError, match="at least two units"):
        icc(Ratings.from_records(records, level=Level.INTERVAL))


def test_icc_is_undefined_rather_than_one_when_every_rating_is_identical() -> None:
    """Zero total variance leaves nothing to apportion.

    Returning 1.0 would be the most flattering possible lie -- a judge emitting a constant is
    maximally useless and would score maximally reliable.
    """
    result = icc(numeric({"r1": (4.0, 4.0, 4.0), "r2": (4.0, 4.0, 4.0)}))
    assert np.isnan(result.single)
    assert np.isnan(result.average)
    assert result.undefined_reason is not None
    assert "no variance to apportion" in result.undefined_reason
    assert "undefined" in result.summary()


def test_icc_reports_a_negative_coefficient_rather_than_clamping_it() -> None:
    """Raters who disagree more than chance give MS_R < MS_E, hence a negative ICC.

    Here the two raters are exact opposites, so unit means are constant and MS_R = 0:

        r1  1 5 1 5      r2  5 1 5 1
        unit means : 3 3 3 3   ->  SS_R = 0, MS_R = 0

    A negative value is the estimator saying there is no unit-level signal at all. Clamping it to
    zero would erase the distinction between "no signal" and "actively anti-correlated raters".
    """
    result = icc(numeric({"r1": (1.0, 5.0, 1.0, 5.0), "r2": (5.0, 1.0, 5.0, 1.0)}))
    assert result.ms_units == pytest.approx(0.0)
    assert result.single < 0.0
    assert result.is_defined


def test_variance_components_are_reported_untruncated_and_not_shown_as_shares() -> None:
    """A negative variance component is information, not a bug, so it is not clamped.

    On the anti-correlated fixture, grand mean 3, unit means all 3 and rater means both 3:

        SS_R = 0, SS_C = 0, SS_T = 8 * 2^2 = 32, so SS_E = 32 and MS_E = 32/3

        var_units  = (0 - 32/3) / 2 = -16/3
        var_raters = (0 - 32/3) / 4 =  -8/3
        var_error  = 32/3
        ICC(2,1)   = (-16/3) / (8/3) = -2

    Truncating the components to zero would bias them upward and hide that the estimator cannot
    distinguish the true between-unit variance from zero. The summary must also refuse to print
    percentage shares here, since they would not lie in [0, 1].
    """
    result = icc(numeric({"r1": (1.0, 5.0, 1.0, 5.0), "r2": (5.0, 1.0, 5.0, 1.0)}))
    assert result.var_units == pytest.approx(-16.0 / 3.0)
    assert result.var_raters == pytest.approx(-8.0 / 3.0)
    assert result.var_error == pytest.approx(32.0 / 3.0)
    assert result.single == pytest.approx(-2.0)
    assert "not shown as shares" in result.summary()
    assert "%" not in result.summary().split("variance:")[1]


def test_icc_helpers_return_the_scalar_forms_for_bootstrapping() -> None:
    """``icc_single`` / ``icc_average`` exist so the cluster bootstrap can take them directly."""
    ratings = numeric(NOISY_ROWS)
    assert icc_single(ratings) == pytest.approx(6.0 / 7.0)
    assert icc_average(ratings) == pytest.approx(12.0 / 13.0)


def test_ratio_level_data_is_accepted_since_it_is_interval_plus_a_true_zero() -> None:
    """The ANOVA needs equal spacing, which ratio data has; nothing here uses the zero point."""
    as_ratio = numeric(NOISY_ROWS, level=Level.RATIO)
    assert icc(as_ratio).single == pytest.approx(6.0 / 7.0)


def test_as_interval_preserves_observations_and_refuses_nominal_data() -> None:
    """Re-declaring ordinal as interval is an explicit assertion, and nominal has no spacing."""
    records = [
        (f"u{index}", rater, value)
        for rater, row in (("r1", "121"), ("r2", "233"))
        for index, value in enumerate(row)
    ]
    ordinal = Ratings.from_records(records, level=Level.ORDINAL, categories=("1", "2", "3"))
    converted = as_interval(ordinal)
    assert converted.level is Level.INTERVAL
    assert converted.categories is None
    # Category positions 0..2, not the labels "1".."3": the spacing is what carries over.
    assert sorted(converted.values.tolist()) == [0.0, 0.0, 1.0, 1.0, 2.0, 2.0]

    nominal = Ratings.from_records(records, level=Level.NOMINAL, categories=("1", "2", "3"))
    with pytest.raises(DataError, match="only ordinal data"):
        as_interval(nominal)
