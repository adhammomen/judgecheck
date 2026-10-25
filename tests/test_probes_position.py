"""The swapped-order probe: the attenuation identity, the counting, and the failure modes.

The arithmetic in these docstrings is the ground truth; the probe is checked against it.
"""

from __future__ import annotations

import math

import pytest

from judgecheck.data import DataError
from judgecheck.power import mcnemar_minimum_detectable_rate, sign_test_p_value
from judgecheck.probes.base import Verdict
from judgecheck.probes.position import PositionBiasResult, SwapTrial, position_bias

A, B, TIE = Verdict.A, Verdict.B, Verdict.TIE


def trials(
    *, concordant_a: int = 0, concordant_b: int = 0, first: int = 0, second: int = 0, ties: int = 0
) -> list[SwapTrial]:
    """Build a trial set with exactly the requested cell counts.

    ``first`` is the (A, B) cell -- A won when A led, B won when B led, so the first-shown
    candidate won both times. ``second`` is its mirror. ``ties`` produces items the judge tied on
    under the second order only.
    """
    rows: list[SwapTrial] = []
    for i in range(concordant_a):
        rows.append(SwapTrial(f"ca{i:04d}", A, A))
    for i in range(concordant_b):
        rows.append(SwapTrial(f"cb{i:04d}", B, B))
    for i in range(first):
        rows.append(SwapTrial(f"f{i:04d}", A, B))
    for i in range(second):
        rows.append(SwapTrial(f"s{i:04d}", B, A))
    for i in range(ties):
        rows.append(SwapTrial(f"t{i:04d}", A, TIE))
    return rows


# --------------------------------------------------------------------------- the identity


@pytest.mark.parametrize(
    ("concordant", "first", "second"),
    [(90, 10, 0), (50, 30, 20), (0, 7, 3), (200, 1, 4), (17, 11, 11), (5, 0, 9)],
)
def test_pooled_shift_equals_discordance_times_conditional_shift(
    concordant: int, first: int, second: int
) -> None:
    """The identity, both sides computed by independent routes, exact to floating point.

    With m decisive items, d1 first-position flips and d2 second-position flips, the pooled
    count of first-position wins over the 2m presentations is ``(m - d1 - d2) * 1 + d1 * 2 +
    d2 * 0`` -- a concordant item always contributes exactly one, since its winner is first under
    one order and second under the other. So

        pooled shift = (m + d1 - d2) / (2m) - 1/2 = (d1 - d2) / (2m)

    and separately, discordance rate x conditional shift
        = ((d1 + d2) / m) * (d1 / (d1 + d2) - 1/2)
        = ((d1 + d2) / m) * ((d1 - d2) / (2 (d1 + d2)))
        = (d1 - d2) / (2m).

    Same expression by two routes. The probe computes the left side from raw presentation counts
    and the right side from the two reported rates, so agreement is a real check on both.
    """
    result = position_bias(trials(concordant_a=concordant, first=first, second=second))
    pooled, factored = result.attenuation_identity()
    assert pooled == pytest.approx(factored, abs=1e-12)
    m = concordant + first + second
    assert pooled == pytest.approx((first - second) / (2 * m), abs=1e-12)


def test_attenuation_bound_caps_what_the_pooled_statistic_can_ever_show() -> None:
    """At 90% consistency the pooled rate cannot exceed 0.55, even under total position bias.

    Ninety concordant items and ten flips, every flip going to the first-shown answer: the
    conditional rate is 1.0, which is as biased as a judge can be. The pooled rate is
    ``(90 + 20) / 200 = 0.55``, and that is the maximum available at this flip rate --
    ``max_pooled_shift`` is ``discordance_rate / 2 = 0.05``. A reader who treats 0.55 as "a mild
    5-point lean" has inverted the finding.
    """
    result = position_bias(trials(concordant_a=90, first=10, second=0))
    assert result.preference.rate == 1.0
    assert result.consistency_rate == pytest.approx(0.90)
    assert result.discordance_rate == pytest.approx(0.10)
    assert result.pooled_first_rate == pytest.approx(0.55)
    assert result.pooled_shift == pytest.approx(result.max_pooled_shift, abs=1e-12)


def test_the_naive_pooled_test_misses_a_judge_that_is_entirely_position_driven() -> None:
    """Same data, two tests: the valid one rejects at p = 0.00195, the naive one does not fire.

    The design above -- 100 items, 10 flips, every flip to the first-shown answer.

    * Valid (conditional, i.e. McNemar): 10 of 10 discordant pairs one way, two-sided exact
      ``p = 2 / 2^10 = 2 / 1024 = 0.001953125``. Rejects.
    * Naive (pooled over 200 presentations): 110 of 200, two-sided exact ``p = 0.178964...``.
      Does not reject at 0.05. (Confirmed independently: ``scipy.stats.binomtest(110, 200, 0.5)``
      returns 0.17896403953325155, matching this package's own sum of the binomial tail to 1e-13.
      An earlier draft of this test asserted a value guessed rather than computed, and it was
      wrong in the fourth decimal.)

    The naive test is invalid -- the two presentations of an item are not independent trials --
    but its practical failure is that it is *quiet*: attenuated by the flip rate and
    under-dispersed by the deterministic contribution of the concordant items. A judge whose
    every disagreement is decided by position passes it.
    """
    result = position_bias(trials(concordant_a=90, first=10, second=0))
    assert result.preference.p_value == pytest.approx(2.0 / 1024.0, rel=1e-12)
    assert result.preference.is_significant
    assert result.naive_pooled_p_value == pytest.approx(sign_test_p_value(110, 200), rel=1e-12)
    assert result.naive_pooled_p_value > 0.05
    assert result.naive_pooled_p_value == pytest.approx(0.178964, abs=1e-6)


# --------------------------------------------------------------------------- counting


def test_cells_partition_the_trials() -> None:
    """Decisive + tie-involved = trials, and concordant + flips = decisive, on a mixed set."""
    result = position_bias(trials(concordant_a=11, concordant_b=7, first=5, second=3, ties=4))
    assert result.n_trials == 30
    assert result.n_decisive == 26
    assert result.n_tie_involved == 4
    assert result.n_decisive + result.n_tie_involved == result.n_trials
    assert result.n_concordant == 18
    assert result.n_discordant == 8
    assert result.n_concordant + result.n_discordant == result.n_decisive


def test_consistency_is_the_same_winner_twice_so_a_tie_counts_against_it() -> None:
    """DESIGN.md section 6.1: consistency = P(same candidate wins under both orders).

    (tie, tie) names no winner, so it is not consistent. This test used
    to assert the opposite -- "identical verdicts, ties included" -- which let a judge that
    abstains on everything print consistency 1.0 beside the label "a decisiveness measure".
    """
    rows = [
        SwapTrial("both-tie", TIE, TIE),
        SwapTrial("half-tie", A, TIE),
        SwapTrial("agree", A, A),
        SwapTrial("flip", A, B),
    ]
    result = position_bias(rows)
    assert result.n_identical == 2
    assert result.consistency_rate == pytest.approx(0.25)
    assert result.n_tie_involved == 2
    assert result.n_decisive == 2
    assert result.n_discordant == 1


def test_an_all_tie_judge_is_not_consistent() -> None:
    result = position_bias([SwapTrial(f"i{k}", TIE, TIE) for k in range(10)])
    assert result.consistency_rate == 0.0


def test_design_sensitivity_counts_only_decisive_items_as_pairs() -> None:
    """Tie-involved items cannot become discordant, so they are not McNemar pairs.

    Take 100 items: 50 tie/tie, 40 concordant, 10 flipped. The design's
    detectable rate was computed as if all 100 were pairs at the decisive discordance of
    10/50 = 0.2 (0.819), reporting a design far more sensitive than the 50 decisive items
    support.
    """
    rows = [SwapTrial(f"t{k}", TIE, TIE) for k in range(50)]
    rows += [SwapTrial(f"c{k}", A, A) for k in range(40)]
    rows += [SwapTrial(f"f{k}", A, B) for k in range(10)]
    result = position_bias(rows)
    assert result.mcnemar_detectable_rate == pytest.approx(
        mcnemar_minimum_detectable_rate(50, 0.2), abs=1e-12
    )
    assert result.mcnemar_detectable_rate > 0.93


def test_a_judge_that_always_picks_the_first_shown_answer_is_read_correctly() -> None:
    """Total position bias: consistency 0, conditional rate 1.0, pooled rate 1.0.

    Every item flips, so every item's winner is whichever came first, in both presentations. This
    is the one configuration where the pooled statistic is not attenuated -- the discordance rate
    is 1 -- which is exactly why it is not the configuration anyone's judge is in.
    """
    result = position_bias(trials(first=25))
    assert result.consistency_rate == 0.0
    assert result.discordance_rate == 1.0
    assert result.preference.rate == 1.0
    assert result.pooled_first_rate == 1.0
    assert result.pooled_shift == pytest.approx(result.max_pooled_shift)


def test_order_corrected_win_rate_excludes_the_items_the_judge_flipped_on() -> None:
    """A wins 30 of the 40 items the judge was stable on; the 12 flips do not vote.

    The order-corrected rate is the honest A-vs-B number precisely because the flipped items
    carry no order-independent opinion. Counting them -- under either order -- would let position
    bias leak into a quality claim.
    """
    result = position_bias(trials(concordant_a=30, concordant_b=10, first=8, second=4))
    assert result.order_corrected.successes == 30
    assert result.order_corrected.n_pairs == 40
    assert result.order_corrected.rate == pytest.approx(0.75)
    assert result.order_corrected.n_excluded == 12
    assert result.order_corrected.is_significant


# --------------------------------------------------------------------------- degenerate designs


def test_a_judge_that_never_flips_is_not_reported_as_unbiased() -> None:
    """No discordant pairs means no information about order, and the note must say both halves.

    Perfect consistency is compatible with no position bias and with a position bias hidden
    behind quality gaps large enough to dominate it. The probe has nothing to test -- zero pairs
    -- and reports that rather than a rate of 0.5 or a clean bill of health.
    """
    result = position_bias(trials(concordant_a=40, concordant_b=40))
    assert result.consistency_rate == 1.0
    assert result.discordance_rate == 0.0
    assert result.preference.n_pairs == 0
    assert math.isnan(result.preference.rate)
    assert not result.preference.is_significant
    assert math.isnan(result.pooled_shift) is False
    assert result.pooled_first_rate == pytest.approx(0.5)
    assert all(math.isnan(side) for side in result.attenuation_identity())
    note = " ".join(result.notes)
    assert "the judge never flipped" in note
    assert "reports nothing either way" in note


def test_a_judge_that_ties_on_every_item_can_say_nothing_about_position() -> None:
    """No decisive item, so every rate is undefined and the note leads with that."""
    result = position_bias([SwapTrial(f"i{i}", TIE, TIE) for i in range(12)])
    assert result.n_decisive == 0
    assert math.isnan(result.discordance_rate)
    assert math.isnan(result.pooled_first_rate)
    assert math.isnan(result.mcnemar_detectable_rate)
    assert result.naive_pooled_p_value == 1.0
    assert "cannot see position bias at all" in " ".join(result.notes)


def test_a_probe_too_small_to_reject_says_so_rather_than_reporting_no_bias() -> None:
    """Four flips, all one way, is p = 0.125: the maximum evidence four pairs can produce.

    ``2 * P(K >= 4 | n = 4, p = 0.5) = 2 / 16 = 0.125``. Below six pairs no outcome reaches 0.05,
    so this probe could not have rejected whatever the judge did.
    """
    result = position_bias(trials(concordant_a=20, first=4))
    assert result.preference.p_value == pytest.approx(0.125)
    assert not result.preference.design.can_reject
    assert "at least 6 pairs" in " ".join(result.preference.notes)


# --------------------------------------------------------------------------- design reporting


def test_the_reported_design_averages_over_the_random_discordant_count() -> None:
    """Two detectable-effect figures, and the unconditional one is the harder target.

    ``preference.design`` conditions on the 10 discordant pairs that occurred; McNemar's figure
    asks what a *fresh* run of 100 trials at this 10% discordance could detect, averaging over
    how many discordant pairs it would get. Since that count is sometimes smaller than 10, the
    unconditional requirement is strictly the more demanding one.
    """
    result = position_bias(trials(concordant_a=90, first=10, second=0))
    conditional = result.preference.design.minimum_detectable_rate
    assert 0.5 < conditional < 1.0
    assert result.mcnemar_detectable_rate > conditional


def test_notes_always_warn_against_reading_the_pooled_rate() -> None:
    """Whatever else it says, the report states the cap the flip rate places on the pooled rate."""
    result = position_bias(trials(concordant_a=60, first=20, second=20))
    assert any("read the conditional rate, not the pooled one" in n for n in result.notes)


def test_summary_and_to_dict_agree_and_serialise() -> None:
    """The human and machine views are built from the same object and must not disagree."""
    result = position_bias(trials(concordant_a=50, concordant_b=20, first=18, second=6, ties=6))
    payload = result.to_dict()
    assert payload["n_trials"] == 100
    assert payload["n_first_position"] == 18
    assert payload["pooled_shift"] == pytest.approx(payload["pooled_shift_factored"], abs=1e-12)
    text = result.summary()
    assert f"{result.preference.rate:.4f}" in text
    assert "not a bias measure" in text
    assert "that test is invalid" in text


# --------------------------------------------------------------------------- input validation


def test_repeated_items_are_rejected_as_a_stability_question() -> None:
    """Two rows for one item is a different design, so the container refuses to average them."""
    rows = [SwapTrial("x", A, B), SwapTrial("x", A, A)]
    with pytest.raises(DataError, match="stability"):
        position_bias(rows)


def test_no_trials_is_an_error() -> None:
    with pytest.raises(DataError):
        position_bias([])


def test_string_verdicts_are_accepted_because_the_data_arrives_as_text() -> None:
    """``SwapTrial("x", "a", "b")`` is the same trial as one built from enum members."""
    from_text = SwapTrial("x", "a", "b")  # type: ignore[arg-type]
    assert from_text.ab_verdict is A
    assert from_text.ba_verdict is B
    assert from_text == SwapTrial("x", A, B)
    assert SwapTrial("y", "tie", "tie").is_identical  # type: ignore[arg-type]


def test_an_unrecognised_verdict_label_is_an_error_not_a_third_outcome() -> None:
    """A typo must not become a tie: it would leave the flip analysis without leaving the count.

    A row silently coerced to "tie" drops out of the discordant pairs -- shrinking the only part
    of the design that carries signal -- while still counting toward ``n_trials`` in the report.
    """
    with pytest.raises(DataError, match="is not a verdict"):
        SwapTrial("x", "A", "b")  # type: ignore[arg-type]
    with pytest.raises(DataError, match="is not a verdict"):
        SwapTrial("x", A, "draw")  # type: ignore[arg-type]


def test_result_is_immutable() -> None:
    """Frozen, so a report cannot be edited after the numbers were argued over."""
    result = position_bias(trials(concordant_a=5, first=3))
    with pytest.raises(AttributeError):
        result.n_trials = 99  # type: ignore[misc]
    assert isinstance(result, PositionBiasResult)


def test_the_design_line_never_prints_nan_as_a_detectable_rate() -> None:
    """A null probe ships with its MDE in words, never as ``nan`` (README, DESIGN section 6).

    An earlier version, given 30 decisive trials, 6 discordant (discordance 0.2), printed
    "detects a flip-direction rate of nan at 80% power". At 30 x 0.2 = 6 expected discordant
    pairs, unconditional McNemar power stays under 0.80 even at a rate of 1, so no rate is
    detectable, and the line must say so.
    """
    trials = [SwapTrial(f"i{k}", Verdict.A, Verdict.A) for k in range(12)]
    trials += [SwapTrial(f"j{k}", Verdict.B, Verdict.B) for k in range(12)]
    trials += [SwapTrial(f"f{k}", Verdict.A, Verdict.B) for k in range(4)]
    trials += [SwapTrial(f"g{k}", Verdict.B, Verdict.A) for k in range(2)]
    r = position_bias(trials)
    assert math.isnan(r.mcnemar_detectable_rate)
    design = [line for line in r.summary().splitlines() if "design:" in line]
    assert design and "nan" not in design[0]
    assert "no flip-direction rate" in design[0]
