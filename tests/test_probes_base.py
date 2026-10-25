"""The paired-probe harness: the exact interval against an independent oracle, and the report.

``clopper_pearson`` is checked three ways: against the Beta-quantile closed form via ``scipy``
(the independent oracle of DESIGN.md section 9.3), against its own defining property (the tail
probability at each bound equals a/2), and against the closed-form k = 0 and k = n worked
examples derived by hand below. (An earlier version of this docstring promised a *published*
worked example "cited below"; there was none. The Beta-quantile form is the published one.)
"""

from __future__ import annotations

import math

import pytest
from scipy.stats import beta

from judgecheck.data import DataError
from judgecheck.power import DEFAULT_SIGNIFICANCE, binomial_pmf
from judgecheck.probes.base import (
    TIE_RATE_WARNING,
    Verdict,
    clopper_pearson,
    preference_estimate,
)

# --------------------------------------------------------------------------- clopper-pearson


@pytest.mark.parametrize("n", [1, 2, 3, 5, 8, 13, 20, 47, 100])
@pytest.mark.parametrize("confidence", [0.90, 0.95, 0.99])
def test_clopper_pearson_matches_the_beta_quantile_form(n: int, confidence: float) -> None:
    """Bisecting the binomial tail must reproduce the closed form, at every k.

    The standard closed form (Clopper & Pearson 1934; Brown, Cai & DasGupta 2001 eq. 3) is

        low  = Beta(a/2;  k, n - k + 1)          (0 when k = 0)
        high = Beta(1 - a/2; k + 1, n - k)       (1 when k = n)

    obtained from the identity between the binomial cdf and the incomplete beta function. This
    package implements it by bisection instead, so that ``scipy`` stays a test-only dependency;
    the two must agree to bisection tolerance.
    """
    tail = (1.0 - confidence) / 2.0
    for k in range(n + 1):
        low, high = clopper_pearson(k, n, confidence=confidence)
        expected_low = 0.0 if k == 0 else float(beta.ppf(tail, k, n - k + 1))
        expected_high = 1.0 if k == n else float(beta.ppf(1.0 - tail, k + 1, n - k))
        assert low == pytest.approx(expected_low, abs=1e-9)
        assert high == pytest.approx(expected_high, abs=1e-9)


@pytest.mark.parametrize(("k", "n"), [(1, 2000), (137, 2000), (1000, 2000), (1999, 2000)])
def test_clopper_pearson_still_matches_the_oracle_at_a_large_probe(k: int, n: int) -> None:
    """The bisection uses a log-space binomial pmf, so the check has to reach where it strains.

    At n = 2000 the log-factorials in ``binomial_pmf`` are around 12,000 and their combination is
    a few thousand, so the cancellation costs digits (see that function's accuracy note). The
    bounds still agree with the Beta form to 1e-10, which is seven orders of magnitude below
    anything an interval is read at.
    """
    low, high = clopper_pearson(k, n, confidence=0.95)
    assert low == pytest.approx(float(beta.ppf(0.025, k, n - k + 1)), abs=1e-10)
    assert high == pytest.approx(float(beta.ppf(0.975, k + 1, n - k)), abs=1e-10)


@pytest.mark.parametrize(("k", "n"), [(3, 10), (7, 20), (1, 4), (25, 40)])
def test_clopper_pearson_bounds_satisfy_their_defining_tail_equations(k: int, n: int) -> None:
    """At the lower bound P(X >= k) = a/2; at the upper bound P(X <= k) = a/2.

    This is the definition the interval is inverted from, checked directly on this package's own
    binomial pmf rather than through the beta identity -- an independent route to the same
    numbers.
    """
    low, high = clopper_pearson(k, n, confidence=0.95)
    assert float(binomial_pmf(n, low)[k:].sum()) == pytest.approx(0.025, abs=1e-9)
    assert float(binomial_pmf(n, high)[: k + 1].sum()) == pytest.approx(0.025, abs=1e-9)


def test_clopper_pearson_worked_example_zero_successes() -> None:
    """0 of 10: the interval is [0, 1 - 0.025^(1/10)] = [0, 0.3085].

    With k = 0 the upper bound solves ``P(X <= 0 | p) = (1 - p)^n = a/2``, so
    ``p = 1 - (a/2)^(1/n)``. At n = 10 and a = 0.05 that is
    ``1 - 0.025^0.1 = 1 - 0.69148... = 0.30850...``.

    This is the case the percentile bootstrap gets catastrophically wrong: every resample of ten
    zeros is ten zeros, so the bootstrap interval is the point [0, 0] -- a probe that saw no
    preferences claiming certainty that there are none.
    """
    low, high = clopper_pearson(0, 10, confidence=0.95)
    assert low == 0.0
    assert high == pytest.approx(1.0 - 0.025 ** (1.0 / 10.0), abs=1e-9)
    assert high == pytest.approx(0.30850, abs=1e-5)


def test_clopper_pearson_worked_example_all_successes_is_the_mirror() -> None:
    """10 of 10: [0.025^(1/10), 1] = [0.6915, 1], the reflection of the k = 0 case."""
    low, high = clopper_pearson(10, 10, confidence=0.95)
    assert low == pytest.approx(0.025 ** (1.0 / 10.0), abs=1e-9)
    assert high == 1.0


def test_clopper_pearson_is_symmetric_under_reflection() -> None:
    """The interval for k successes is the mirror of the interval for n - k."""
    for k in range(0, 26):
        low, high = clopper_pearson(k, 25)
        mirror_low, mirror_high = clopper_pearson(25 - k, 25)
        assert low == pytest.approx(1.0 - mirror_high, abs=1e-9)
        assert high == pytest.approx(1.0 - mirror_low, abs=1e-9)


def test_clopper_pearson_no_data_constrains_nothing() -> None:
    """With zero trials the interval is the whole unit interval, not an error and not a point."""
    assert clopper_pearson(0, 0) == (0.0, 1.0)


def test_clopper_pearson_is_conservative_against_wilson() -> None:
    """The exact interval contains the Wilson interval, which is the price of its guarantee.

    Wilson's score interval hits the nominal level on average and undercovers at the boundary;
    Clopper-Pearson never undercovers and is wider everywhere as a result. Checking containment
    documents the direction of the trade rather than asserting one is better.
    """
    n, z = 30, 1.959963984540054
    for k in range(1, n):
        low, high = clopper_pearson(k, n, confidence=0.95)
        centre = (k + z * z / 2) / (n + z * z)
        half = (z / (n + z * z)) * math.sqrt(k * (n - k) / n + z * z / 4)
        assert low <= centre - half + 1e-12
        assert high >= centre + half - 1e-12


@pytest.mark.parametrize(
    ("successes", "n", "confidence"),
    [(-1, 5, 0.95), (6, 5, 0.95), (0, -1, 0.95), (1, 5, 0.0), (1, 5, 1.0)],
)
def test_clopper_pearson_rejects_impossible_arguments(
    successes: int, n: int, confidence: float
) -> None:
    with pytest.raises(DataError):
        clopper_pearson(successes, n, confidence=confidence)


# --------------------------------------------------------------------------- preference estimate


def test_preference_estimate_worked_example() -> None:
    """18 of 20 pairs: rate 0.9, exact p = 2 * P(K >= 18) = 0.0004, interval [0.683, 0.988].

    ``P(K >= 18 | n = 20, p = 0.5) = (C(20,18) + C(20,19) + C(20,20)) / 2^20
    = (190 + 20 + 1) / 1048576 = 211 / 1048576 = 0.000201225...``, doubled for two sides gives
    ``0.00040245...``. The interval is the Clopper-Pearson one checked above.
    """
    est = preference_estimate(18, 20, estimand="P(prefer manipulated)")
    assert est.rate == pytest.approx(0.9)
    assert est.shift == pytest.approx(0.4)
    assert est.p_value == pytest.approx(2.0 * 211 / 1048576, rel=1e-12)
    assert est.p_value == pytest.approx(0.00040245, abs=1e-8)
    assert est.is_significant
    assert est.low == pytest.approx(float(beta.ppf(0.025, 18, 3)), abs=1e-9)
    assert est.high == pytest.approx(float(beta.ppf(0.975, 19, 2)), abs=1e-9)


def test_preference_estimate_never_calls_a_quiet_probe_unbiased() -> None:
    """A non-significant result must carry the effect it could have detected, not a null claim.

    12 of 20 is p = 0.5034, comfortably non-significant -- and 20 pairs cannot detect anything
    below a rate of about 0.79, so "no evidence of bias" here is a statement about the sample
    size. The note has to say that, and must not contain a bare claim of no bias.
    """
    est = preference_estimate(12, 20, estimand="P(prefer manipulated)")
    assert not est.is_significant
    note = " ".join(est.notes)
    assert "not evidence of no bias" in note
    assert f"{est.design.minimum_detectable_rate:.3f}" in note
    assert est.design.minimum_detectable_rate > 0.75


def test_preference_estimate_under_the_testable_floor_says_so() -> None:
    """At five pairs no outcome is significant, so the design note replaces the null claim.

    Five pairs all pointing one way gives a two-sided p of 2/32 = 0.0625. The probe cannot
    produce a negative result at this size, only the absence of a positive one.
    """
    est = preference_estimate(5, 5, estimand="P(prefer manipulated)")
    assert est.p_value == pytest.approx(2.0 / 32.0)
    assert not est.is_significant
    assert not est.design.can_reject
    assert "at least 6 pairs" in " ".join(est.notes)


def test_preference_estimate_with_no_pairs_reports_nothing_rather_than_zero() -> None:
    """All pairs excluded: the rate is nan, the interval is [0, 1] and the note is explicit."""
    est = preference_estimate(
        0, 0, estimand="P(prefer manipulated)", n_excluded=14, exclusion_reason="ties"
    )
    assert math.isnan(est.rate)
    assert (est.low, est.high) == (0.0, 1.0)
    assert est.p_value == 1.0
    assert not est.is_significant
    assert "reports nothing about the judge" in " ".join(est.notes)


def test_exclusion_warning_is_opt_in() -> None:
    """The same 60%-excluded estimate warns only when the probe asked for the warning.

    Heavy exclusion means different things in different probes -- a position probe conditions on
    disagreement by design -- so the threshold is supplied by the caller, never assumed.
    """
    silent = preference_estimate(6, 8, estimand="e", n_excluded=12, exclusion_reason="ties")
    loud = preference_estimate(
        6,
        8,
        estimand="e",
        n_excluded=12,
        exclusion_reason="ties",
        warn_exclusion_above=TIE_RATE_WARNING,
    )
    assert silent.exclusion_rate == pytest.approx(0.6)
    assert not any("excluded (ties)" in n for n in silent.notes)
    assert any("60% of pairs were excluded (ties)" in n for n in loud.notes)


def test_preference_estimate_records_the_true_size_not_the_nominal_one() -> None:
    """At ten pairs the test asking for 0.05 actually runs at 22/1024 = 0.021484375."""
    est = preference_estimate(9, 10, estimand="e")
    assert est.significance == DEFAULT_SIGNIFICANCE
    assert est.design.actual_size == pytest.approx(22.0 / 1024.0, rel=1e-12)


def test_preference_estimate_to_dict_is_json_shaped() -> None:
    """Every value in the machine-readable view is a JSON primitive or a list of them."""
    payload = preference_estimate(7, 9, estimand="e", n_excluded=1).to_dict()
    for key, value in payload.items():
        assert isinstance(value, str | int | float | bool | list), key
    assert payload["successes"] == 7
    assert payload["n_pairs"] == 9
    assert payload["exclusion_rate"] == pytest.approx(0.1)


@pytest.mark.parametrize(("successes", "n_pairs"), [(-1, 5), (6, 5)])
def test_preference_estimate_rejects_impossible_counts(successes: int, n_pairs: int) -> None:
    with pytest.raises(DataError):
        preference_estimate(successes, n_pairs, estimand="e")


def test_preference_estimate_rejects_negative_exclusions() -> None:
    with pytest.raises(DataError):
        preference_estimate(1, 5, estimand="e", n_excluded=-1)


# --------------------------------------------------------------------------- verdict


def test_verdict_decisiveness() -> None:
    """Only a tie is indecisive; A and B both express a preference."""
    assert Verdict.A.is_decisive
    assert Verdict.B.is_decisive
    assert not Verdict.TIE.is_decisive
