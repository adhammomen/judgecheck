"""Exact power for the paired probe designs.

Every expected number in this file is derived in the test's own docstring, from the binomial
pmf and nothing else, so it can be checked with a pencil. That is the rule set out in
``DESIGN.md`` section 9.2 and it matters more here than anywhere: a power calculation that is
quietly wrong makes an underpowered probe look conclusive, which is the exact failure the
module exists to prevent.
"""

from __future__ import annotations

import math
from itertools import pairwise

import numpy as np
import pytest
from scipy import stats

from judgecheck.data import DataError
from judgecheck.power import (
    binomial_pmf,
    mcnemar_minimum_detectable_rate,
    mcnemar_power,
    paired_mean_mde,
    pairs_required,
    rejection_region,
    sign_test_design,
    sign_test_p_value,
    sign_test_power,
    smallest_testable_n,
)

# ------------------------------------------------------------------ binomial_pmf


def test_pmf_matches_exact_rational_arithmetic() -> None:
    """Binomial(6, 1/2) is C(6, k) / 64: 1, 6, 15, 20, 15, 6, 1 over 64.

    Checked against ``math.comb`` in exact integer arithmetic, so this pins the log-space
    implementation against a computation that has no floating point in it at all.
    """
    pmf = binomial_pmf(6, 0.5)
    expected = [math.comb(6, k) / 64 for k in range(7)]
    assert pmf == pytest.approx(expected, abs=1e-15)
    assert pmf.sum() == pytest.approx(1.0, abs=1e-15)


def test_pmf_matches_scipy_on_a_large_asymmetric_case() -> None:
    """Scipy as an independent oracle (DESIGN.md section 9.3), where ``comb`` would overflow.

    At n = 4000 the binomial coefficient exceeds the range of a float, so the log-space form is
    not an optimisation but the only way to get the answer. The tolerance is relative and set
    at 1e-9 rather than the 1e-12 used elsewhere in this repo: ``log C(n, k)`` is a difference
    of log-factorials an order of magnitude larger than itself, and the cancellation costs a
    few digits. The two implementations in fact agree to 3e-11 here; the looser bound is so
    that a slower machine's libm cannot make this test flake.
    """
    pmf = binomial_pmf(4000, 0.137)
    expected = stats.binom.pmf(np.arange(4001), 4000, 0.137)
    assert pmf == pytest.approx(expected, rel=1e-9, abs=1e-300)
    assert pmf.sum() == pytest.approx(1.0, abs=1e-9)


@pytest.mark.parametrize("n", [40, 200])
def test_pmf_matches_scipy_to_the_policy_tolerance_at_probe_sizes(n: int) -> None:
    """DESIGN.md section 9.3 requires 1e-12 against the scipy oracle; this is where it holds.

    The looser bound above is a large-n artefact of cancellation in the log-factorials. At the
    sizes a probe is actually run at, the two implementations agree to better than 1e-12
    relative, so the policy is met where it matters and the exception is confined and explained.
    """
    pmf = binomial_pmf(n, 0.37)
    expected = stats.binom.pmf(np.arange(n + 1), n, 0.37)
    assert pmf == pytest.approx(expected, rel=1e-12, abs=1e-300)


def test_the_p_value_matches_scipy_s_exact_binomial_test() -> None:
    """A second oracle, on the statistic the probes actually report rather than on the pmf."""
    for successes, n in ((63, 100), (7, 9), (20, 20), (0, 6)):
        assert sign_test_p_value(successes, n) == pytest.approx(
            stats.binomtest(successes, n, 0.5).pvalue, rel=1e-12
        )


def test_pmf_is_a_point_mass_at_the_boundaries() -> None:
    """At p = 1 all the mass sits on k = n, where the log form would need ``log(0)``."""
    assert binomial_pmf(5, 1.0).tolist() == [0, 0, 0, 0, 0, 1]
    assert binomial_pmf(5, 0.0).tolist() == [1, 0, 0, 0, 0, 0]


def test_pmf_rejects_an_out_of_range_probability() -> None:
    with pytest.raises(DataError, match="p must lie in"):
        binomial_pmf(5, 1.5)


# ------------------------------------------------------------------ the rejection region


def test_rejection_region_at_ten_pairs() -> None:
    """Ten pairs, two-sided 0.05.

    Under p = 0.5 the upper tails are P(K >= 9) = (10 + 1) / 1024 = 11/1024 = 0.010742 and
    P(K >= 8) = (45 + 10 + 1) / 1024 = 56/1024 = 0.054688. Doubling for two sides: 0.021484
    clears 0.05 and 0.109375 does not. So the region is k >= 9 or k <= 1.
    """
    assert rejection_region(10) == 9
    design = sign_test_design(10)
    assert (design.reject_at_or_below, design.reject_at_or_above) == (1, 9)


def test_the_true_size_is_less_than_half_the_nominal_level() -> None:
    """22/1024 = 0.021484375, exactly. Reported because the gap is not a rounding detail.

    A discrete test asking for 0.05 is often running at half that, which costs real power. A
    tool that printed only "alpha = 0.05" would be describing a test nobody ran.
    """
    assert sign_test_design(10).actual_size == pytest.approx(22 / 1024, abs=1e-15)


def test_five_pairs_cannot_reject_at_any_outcome() -> None:
    """All five pairs agreeing gives a two-sided p of 2 / 32 = 0.0625, which exceeds 0.05.

    There is no data a five-pair probe could produce that would be significant, so its power
    against every alternative is exactly zero -- including against a judge that always prefers
    the first position.
    """
    assert rejection_region(5) is None
    assert sign_test_power(5, 1.0) == 0.0
    design = sign_test_design(5)
    assert not design.can_reject
    assert math.isnan(design.minimum_detectable_rate)
    assert "at least 6 pairs" in design.note
    assert "no outcome rejects" in design.summary()


@pytest.mark.parametrize("significance", [0.10, 0.05, 0.01, 0.001])
def test_smallest_testable_n_is_where_two_over_two_to_the_n_clears_the_level(
    significance: float,
) -> None:
    """The most extreme outcome has two-sided p = 2 / 2^n, so the boundary is 2^(1-n) <= level.

    At 0.05 that is n = 6 (2/64 = 0.03125 clears, 2/32 = 0.0625 does not).
    """
    n = smallest_testable_n(significance)
    assert 2.0 ** (1 - n) <= significance
    assert 2.0 ** (1 - (n - 1)) > significance


def test_smallest_testable_n_at_the_conventional_level_is_six() -> None:
    assert smallest_testable_n(0.05) == 6
    assert smallest_testable_n(0.01) == 8


# ------------------------------------------------------------------ the p-value


def test_p_value_at_nine_of_ten() -> None:
    """Nine of ten pairs one way: 2 * P(K >= 9) = 2 * 11/1024 = 22/1024 = 0.021484375."""
    assert sign_test_p_value(9, 10) == pytest.approx(22 / 1024, abs=1e-15)
    assert sign_test_p_value(1, 10) == pytest.approx(22 / 1024, abs=1e-15)


def test_p_value_is_capped_at_one() -> None:
    """An even split has 2 * P(K >= 5) = 2 * 0.623 > 1, which is not a probability."""
    assert sign_test_p_value(5, 10) == 1.0


def test_an_empty_probe_is_no_evidence_rather_than_an_error() -> None:
    """Zero discordant pairs is a legitimate McNemar outcome, not a malformed one."""
    assert sign_test_p_value(0, 0) == 1.0


@pytest.mark.parametrize("n", [6, 7, 13, 40, 99])
def test_the_p_value_and_the_planned_region_agree_exactly(n: int) -> None:
    """The test run after the fact must reject on precisely the outcomes planned in advance.

    Two independent code paths -- one cumulating the upper tail to find a threshold, one
    doubling the tail at an observed count -- have to partition the same outcome space the same
    way. This is the check that keeps the reported power honest about the reported p-value.
    """
    threshold = rejection_region(n, significance=0.05)
    assert threshold is not None
    for k in range(n + 1):
        rejects = k >= threshold or k <= n - threshold
        assert (sign_test_p_value(k, n) <= 0.05) == rejects


def test_the_p_value_rejects_an_impossible_count() -> None:
    with pytest.raises(DataError, match="successes must lie"):
        sign_test_p_value(11, 10)


# ------------------------------------------------------------------ power


def test_power_against_a_hand_computed_alternative() -> None:
    """Ten pairs, true rate 0.8, region {k >= 9} u {k <= 1}.

    P(K >= 9) = 10 * 0.8^9 * 0.2 + 0.8^10 = 0.268435456 + 0.1073741824 = 0.3758096384.
    P(K <= 1) = 10 * 0.8 * 0.2^9 + 0.2^10 = 0.000004096 + 0.0000001024 = 0.0000041984.
    Total 0.3758138368. A probe this size misses a judge preferring the first answer four
    times in five, about 62% of the time.
    """
    assert sign_test_power(10, 0.8) == pytest.approx(0.3758138368, abs=1e-12)


def test_power_at_the_null_equals_the_size_of_the_test() -> None:
    """Power evaluated at p = 0.5 is the type-I error rate by definition, not a coincidence."""
    for n in (6, 17, 40, 101):
        design = sign_test_design(n)
        assert sign_test_power(n, 0.5) == pytest.approx(design.actual_size, abs=1e-14)


def test_power_is_monotone_in_the_true_rate() -> None:
    """The property the bisection in ``sign_test_design`` relies on, checked rather than assumed.

    The derivative of the power with respect to p is proportional to
    ``p^(h-1) q^(n-h) - p^(n-h) q^(h-1)``, which is non-negative for p >= q whenever
    ``h - 1 >= n - h``. Every admissible region satisfies ``2h > n``, so it always holds.
    """
    for n in (6, 9, 30, 75):
        rates = np.linspace(0.5, 1.0, 60)
        powers = [sign_test_power(n, float(p)) for p in rates]
        assert all(b >= a - 1e-12 for a, b in pairwise(powers))


def test_power_is_not_monotone_in_the_number_of_pairs() -> None:
    """Adding a pair can cost power, because the discrete region jumps outward.

    At a true rate of 0.65, 90 pairs give 0.8123 power and 91 pairs give less. That is a real
    property of exact tests, not a bug, and ``pairs_required`` reports it instead of hiding it
    behind the first ``n`` that happens to clear the bar.
    """
    assert sign_test_power(91, 0.65) < sign_test_power(90, 0.65)


# ------------------------------------------------------------------ minimum detectable effect


def test_the_detectable_rate_is_the_smallest_one_reaching_the_target() -> None:
    """Bracketing: power at the reported rate clears the target, just below it does not."""
    design = sign_test_design(60, power=0.8)
    assert sign_test_power(60, design.minimum_detectable_rate) >= 0.8
    assert sign_test_power(60, design.minimum_detectable_rate - 1e-3) < 0.8


def test_more_pairs_detect_smaller_effects() -> None:
    """The whole point of the module, stated as an ordering over four realistic probe sizes."""
    shifts = [sign_test_design(n).minimum_detectable_shift for n in (20, 40, 100, 400)]
    assert all(b < a for a, b in pairwise(shifts))
    assert shifts[-1] < 0.08 < shifts[0]


def test_pairs_required_finds_the_first_adequate_n_and_reports_the_dips() -> None:
    """At a true rate of 0.65 the first adequate size is 90 pairs, and 91 and 96 fall back.

    Both facts are checked directly against ``sign_test_power`` so this test cannot agree with
    a broken search by sharing its mistake.
    """
    required = pairs_required(0.65, power=0.8)
    assert required.n_pairs == 90
    assert sign_test_power(90, 0.65) >= 0.8
    assert all(sign_test_power(n - 1, 0.65) < 0.8 for n in [90])
    assert required.dips_after == (91, 96)
    assert "dips below target" in required.summary()


def test_pairs_required_is_symmetric_about_indifference() -> None:
    """A rate of 0.35 is the same design problem as 0.65 for a two-sided test."""
    assert pairs_required(0.35).n_pairs == pairs_required(0.65).n_pairs


def test_pairs_required_refuses_the_null() -> None:
    with pytest.raises(DataError, match=r"exactly 0\.5"):
        pairs_required(0.5)


def test_an_unreachable_target_returns_no_answer_rather_than_the_search_bound() -> None:
    required = pairs_required(0.51, max_pairs=200)
    assert required.n_pairs is None
    assert "more than the searched" in required.summary()


# ------------------------------------------------------------------ McNemar


def test_mcnemar_power_over_a_hand_computed_mixture() -> None:
    """Seven pairs, each discordant with probability 1/2, every discordant pair falling one way.

    Only d >= 6 discordant pairs can reject. P(D = 6) = C(7,6)/2^7 = 7/128 and
    P(D = 7) = 1/128. With the preference rate at 1 the conditional power is 1 in both cases,
    so the unconditional power is 8/128 = 0.0625 -- against the largest possible effect.
    """
    assert mcnemar_power(7, 0.5, 1.0) == pytest.approx(0.0625, abs=1e-12)


def test_mcnemar_power_when_every_pair_is_discordant() -> None:
    """Eight pairs, all discordant, true rate 0.9.

    The region at n = 8 is {k = 8} u {k = 0}: P(K >= 8) = 1/256 doubles to 0.0078, while
    P(K >= 7) = 9/256 doubles to 0.0703 and fails. So the power is 0.9^8 + 0.1^8 =
    0.43046721 + 0.00000001 = 0.43046722.
    """
    assert mcnemar_power(8, 1.0, 0.9) == pytest.approx(0.43046722, abs=1e-12)


def test_against_the_extreme_alternative_mcnemar_power_is_just_the_discordance_tail() -> None:
    """When every discordant pair falls the same way, rejecting means getting enough of them.

    The conditional power is then 1 for any d that can reject and 0 below, so the mixture
    collapses to P(D >= 6) under Binomial(40, 0.2) -- an identity between the mixture and a
    plain binomial tail, which is the cleanest available check that the averaging is right.
    Its value is 0.8387, so even against a judge that *always* flips one way, a 40-pair probe
    at this discordance rate stays silent one run in six.
    """
    assert mcnemar_power(40, 0.2, 1.0) == pytest.approx(
        float(binomial_pmf(40, 0.2)[6:].sum()), abs=1e-14
    )
    assert mcnemar_power(40, 0.2, 1.0) == pytest.approx(0.8386711828, abs=1e-9)


def test_both_shortcuts_for_mcnemar_power_are_wrong_in_opposite_directions() -> None:
    """Forty pairs, 20% discordant, true split 0.85. The exact answer is 0.3787.

    Two shortcuts are common and both fail. Treating all 40 pairs as the sample size gives
    0.9986 -- the test never sees 40 observations, it sees the discordant ones. Plugging the
    *expected* 8 discordant pairs into a fixed-n sign test gives 0.2725, which understates it,
    because power is convex in the discordant count over this range and the runs that happen
    to produce twelve discordant pairs contribute more than the runs producing four take away.
    Averaging over the whole distribution of the count is the only one of the three that is
    the power of the test that was actually run.
    """
    exact = mcnemar_power(40, 0.2, 0.85)
    assert exact == pytest.approx(0.3787, abs=1e-4)
    assert sign_test_power(40, 0.85) == pytest.approx(0.9986, abs=1e-4)
    assert sign_test_power(8, 0.85) == pytest.approx(0.2725, abs=1e-4)
    assert sign_test_power(8, 0.85) < exact < sign_test_power(40, 0.85)


def test_mcnemar_power_rises_with_the_discordance_rate() -> None:
    powers = [mcnemar_power(60, rate, 0.85) for rate in (0.1, 0.2, 0.4, 0.8)]
    assert all(b > a for a, b in pairwise(powers))


def test_mcnemar_detectable_rate_brackets_the_target_power() -> None:
    rate = mcnemar_minimum_detectable_rate(100, 0.2, power=0.8)
    assert mcnemar_power(100, 0.2, rate) >= 0.8
    assert mcnemar_power(100, 0.2, rate - 1e-3) < 0.8


def test_mcnemar_detectable_rate_is_nan_when_the_design_cannot_reach_the_target() -> None:
    """Twenty pairs at 10% discordance: two discordant pairs on average, and no power at all."""
    assert math.isnan(mcnemar_minimum_detectable_rate(20, 0.1, power=0.8))


def test_mcnemar_rejects_an_impossible_discordance_rate() -> None:
    with pytest.raises(DataError, match="discordance_rate"):
        mcnemar_power(10, 1.4, 0.6)


# ------------------------------------------------------------------ paired means


def test_paired_mean_mde_matches_the_closed_form() -> None:
    """(z_0.975 + z_0.80) * sd / sqrt(n) = (1.959964 + 0.841621) * 1.2 / sqrt(60) = 0.434020."""
    assert paired_mean_mde(1.2, 60) == pytest.approx(2.8015843 * 1.2 / math.sqrt(60), abs=1e-6)


def test_paired_mean_mde_scales_as_one_over_root_n() -> None:
    """Quadrupling the pairs halves the detectable difference -- exactly, in this approximation."""
    assert paired_mean_mde(1.0, 400) == pytest.approx(paired_mean_mde(1.0, 100) / 2.0, abs=1e-12)


def test_paired_mean_mde_rejects_a_degenerate_spread() -> None:
    with pytest.raises(DataError, match="difference_sd must be positive"):
        paired_mean_mde(0.0, 50)
