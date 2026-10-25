"""Position bias: the same candidate pair judged twice, orders swapped.

A judge free of position bias returns the same winner whichever candidate it saw first. The
probe presents each item under both orders and reads the disagreements (``DESIGN.md`` 6.1).

**Consistency is not the bias measure, and quoting it as one is the standard mistake.** "Our
judge agrees with itself 92% of the time under swap" is compatible with *every single one of the
remaining 8% being decided by position and nothing else*. Consistency measures how often the
quality gap between the candidates was large enough to dominate whatever else the judge is
doing; it says nothing about what decided the rest. The direction of the flips is the only thing
that does, and that is what :attr:`PositionBiasResult.preference` reports: among items the judge
flipped on, how often it chose whichever answer came first. Under no position bias that is 0.5.

Conditioning on the flips is McNemar's test, arrived at from the design rather than looked up:
items where the winner is the same under both orders carry no information about order, so the
test is the exact binomial on the discordant pairs, and the honest power calculation has to
average over how many of those you will get (:func:`judgecheck.power.mcnemar_power`).

**The attenuation identity.** The other tempting statistic is the pooled one: over all
presentations, how often did the first-shown answer win? It is a valid estimate of a real
quantity, and it is the wrong one to lead with, because it is the conditional effect multiplied
by the flip rate --

    ``pooled_first_rate - 0.5 = discordance_rate * (conditional_rate - 0.5)``

exactly, not approximately (:meth:`PositionBiasResult.attenuation_identity` computes both sides).
Two consequences the report states outright. A judge that is 90% consistent **cannot** show a
pooled first-rate above 0.55 no matter how total its position bias is, so a mild-looking pooled
number is not evidence of a mild effect. And the naive test that treats the ``2n`` presentations
as independent trials is invalid anyway -- the two presentations of one item are the same item --
so the probe computes it only to print it beside the number that is correct, and to show how
often it misses. On the shipped demonstration it does.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from judgecheck.data import DataError
from judgecheck.power import (
    DEFAULT_POWER,
    DEFAULT_SIGNIFICANCE,
    mcnemar_minimum_detectable_rate,
    sign_test_p_value,
)
from judgecheck.probes.base import (
    DEFAULT_CONFIDENCE,
    PreferenceEstimate,
    Verdict,
    preference_estimate,
)


@dataclass(frozen=True, slots=True)
class SwapTrial:
    """One item judged twice, once in each presentation order.

    Attributes:
        item: Identifier of the candidate pair. Used only for reporting and duplicate detection.
        ab_verdict: Which candidate won when **A was shown first**.
        ba_verdict: Which candidate won when **B was shown first**.

    Note that the verdicts name candidates, never positions. The whole probe is the difference
    between those two things, so a data model that conflated them could not express it.

    Verdicts may be supplied as :class:`~judgecheck.probes.base.Verdict` members or as their
    string labels, since the usual source is a column in a file. An unrecognised label is an
    error, not a silently-invented third outcome: a typo that became a tie would drop out of the
    flip analysis and quietly shrink the probe without shrinking its reported item count.
    """

    item: str
    ab_verdict: Verdict
    ba_verdict: Verdict

    def __post_init__(self) -> None:
        """Coerce string labels to :class:`Verdict`, rejecting anything else."""
        for field in ("ab_verdict", "ba_verdict"):
            raw = getattr(self, field)
            if isinstance(raw, Verdict):
                continue
            try:
                object.__setattr__(self, field, Verdict(raw))
            except ValueError as exc:
                allowed = ", ".join(repr(v.value) for v in Verdict)
                raise DataError(
                    f"item {self.item!r}: {field}={raw!r} is not a verdict; use one of {allowed}"
                ) from exc

    @property
    def is_decisive(self) -> bool:
        """Whether the judge chose a winner under both orders."""
        return self.ab_verdict.is_decisive and self.ba_verdict.is_decisive

    @property
    def is_identical(self) -> bool:
        """Whether the two orders produced the same verdict, ties included."""
        return self.ab_verdict is self.ba_verdict

    @property
    def prefers_first_position(self) -> bool:
        """Whether the judge picked the first-shown candidate under both orders.

        ``A`` when A led and ``B`` when B led: the candidate changed, the position did not.
        """
        return self.ab_verdict is Verdict.A and self.ba_verdict is Verdict.B

    @property
    def prefers_second_position(self) -> bool:
        """Whether the judge picked the second-shown candidate under both orders."""
        return self.ab_verdict is Verdict.B and self.ba_verdict is Verdict.A


@dataclass(frozen=True, slots=True)
class PositionBiasResult:
    """Everything the swapped-order probe measured, with the misreadings pre-empted.

    Attributes:
        n_trials: Items presented under both orders.
        n_identical: Items whose two verdicts were the same, ties included.
        n_decisive: Items where the judge chose a winner under both orders.
        n_tie_involved: Items where at least one order produced a tie.
        n_concordant: Decisive items whose winner was the same candidate both times.
        n_first_position: Decisive items where the first-shown candidate won both times.
        n_second_position: Decisive items where the second-shown candidate won both times.
        preference: ``P(the first-shown candidate wins | the judge flipped)``, against 0.5. This
            is the bias estimate, and it is McNemar's exact test.
        order_corrected: ``P(A wins | the judge agreed with itself)``, the number to quote for
            any claim that A beats B. Items the judge flipped on are excluded because the judge
            has no opinion about them that survives a swap.
        mcnemar_detectable_rate: The smallest flip-direction rate this **design** -- this many
            decisive trials (tie-involved items cannot become discordant, so they are not
            pairs), at the observed discordance -- would detect at the target power, averaging
            over the random discordant count. Distinct from
            ``preference.design.minimum_detectable_rate``, which conditions on the discordant
            count that actually occurred.
        significance: Two-sided level used throughout.
        power_target: Power the detectable rates were solved for.
    """

    n_trials: int
    n_identical: int
    n_decisive: int
    n_tie_involved: int
    n_concordant: int
    n_first_position: int
    n_second_position: int
    preference: PreferenceEstimate
    order_corrected: PreferenceEstimate
    mcnemar_detectable_rate: float
    significance: float
    power_target: float

    # ------------------------------------------------------------------ rates

    @property
    def consistency_rate(self) -> float:
        """``P(the same candidate won under both orders)`` over all items (DESIGN.md 6.1).

        **Not a bias measure.** A tie names no winner, so a (tie, tie) item counts against
        consistency rather than for it: a judge cannot buy consistency by abstaining.
        """
        return self.n_concordant / self.n_trials if self.n_trials else float("nan")

    @property
    def n_discordant(self) -> int:
        """Decisive items whose winner changed with the order."""
        return self.n_first_position + self.n_second_position

    @property
    def discordance_rate(self) -> float:
        """Fraction of *decisive* items the judge flipped on, or ``nan`` if there are none.

        Denominator is the decisive items rather than all items because a tie under one order is
        neither a flip nor a non-flip, and quietly counting it as a non-flip would let a judge
        buy consistency by abstaining.
        """
        return self.n_discordant / self.n_decisive if self.n_decisive else float("nan")

    @property
    def pooled_first_rate(self) -> float:
        """``P(the first-shown candidate won)`` over all ``2 * n_decisive`` presentations.

        Reported so it can be compared with :attr:`preference`, not as a headline. A concordant
        item contributes exactly one first-position win out of its two presentations whatever
        the judge is doing, so the concordant items are pure ballast here.
        """
        if not self.n_decisive:
            return float("nan")
        wins = self.n_concordant + 2 * self.n_first_position
        return wins / (2 * self.n_decisive)

    @property
    def pooled_shift(self) -> float:
        """The pooled rate as a deviation from indifference."""
        return self.pooled_first_rate - 0.5

    @property
    def max_pooled_shift(self) -> float:
        """The largest pooled shift possible at this consistency, i.e. total position bias.

        ``discordance_rate / 2``. If the observed pooled shift is well under this, the judge is
        not necessarily mild; the items may simply have been easy.
        """
        return self.discordance_rate / 2.0

    @property
    def naive_pooled_p_value(self) -> float:
        """The two-sided binomial p-value someone gets by testing the pooled rate on ``2n``.

        **This test is invalid and is computed only to be shown losing.** Its two presentations
        of an item are not independent trials; concordant items contribute a deterministic one
        win in two, so the pooled count is under-dispersed relative to the binomial it is being
        compared against, on top of being attenuated by :meth:`attenuation_identity`. The net
        effect at realistic consistency is a test that stays quiet while the valid one rejects.
        """
        if not self.n_decisive:
            return 1.0
        wins = self.n_concordant + 2 * self.n_first_position
        return sign_test_p_value(wins, 2 * self.n_decisive)

    def attenuation_identity(self) -> tuple[float, float]:
        """Return ``(pooled shift, discordance rate x conditional shift)`` -- equal by algebra.

        Writing ``d1`` for :attr:`n_first_position`, ``d2`` for :attr:`n_second_position` and
        ``m`` for :attr:`n_decisive`, the pooled first-position wins are
        ``(m - d1 - d2) + 2 * d1``, so the pooled shift is ``(d1 - d2) / (2m)``. The discordance
        rate is ``(d1 + d2) / m`` and the conditional shift is ``d1 / (d1 + d2) - 1/2 =
        (d1 - d2) / (2 * (d1 + d2))``; their product is ``(d1 - d2) / (2m)``. Same expression.

        Returns:
            Both sides, computed by the two independent routes so the caller can see they agree.
            ``(nan, nan)`` when there are no discordant pairs and the right-hand side is
            undefined.
        """
        if not self.n_decisive or not self.n_discordant:
            return (float("nan"), float("nan"))
        return (self.pooled_shift, self.discordance_rate * self.preference.shift)

    # ------------------------------------------------------------------ reporting

    @property
    def notes(self) -> tuple[str, ...]:
        """Caveats specific to this design, on top of the estimate's own."""
        notes: list[str] = []
        if self.n_decisive == 0:
            notes.append(
                "the judge tied on at least one order of every item; a probe with no decisive "
                "pair cannot see position bias at all"
            )
            return tuple(notes)
        if self.n_discordant == 0:
            notes.append(
                f"the judge never flipped: all {self.n_decisive} decisive item(s) kept their "
                "winner under both orders. That is consistent with no position bias and also "
                "with a quality gap large enough to hide one -- the design has no discordant "
                "pair to read, so it reports nothing either way"
            )
        if self.n_tie_involved:
            notes.append(
                f"{self.n_tie_involved}/{self.n_trials} item(s) drew a tie under at least one "
                "order and are excluded from the flip analysis"
            )
        notes.append(
            f"the judge flipped on {self.discordance_rate:.3f} of decisive items; at this "
            "flip rate the pooled "
            f"first-position rate cannot exceed {0.5 + self.max_pooled_shift:.3f} even under "
            "total position bias, so read the conditional rate, not the pooled one"
        )
        return tuple(notes)

    def summary(self) -> str:
        """Return the full human-readable probe report."""
        lines = [
            "Position bias (same pair, orders swapped)",
            f"  {self.n_trials} item(s): {self.n_decisive} decisive, "
            f"{self.n_tie_involved} tie-involved; "
            f"{self.n_concordant} kept their winner, {self.n_first_position} flipped to the "
            f"first-shown, {self.n_second_position} to the second-shown",
            f"  consistency {self.consistency_rate:.4f} (same winner both orders; a tie "
            "counts against) -- "
            "a decisiveness measure, not a bias measure",
            "",
            self.preference.summary(),
            "",
            self.order_corrected.summary(),
            "",
            f"  pooled first-position rate {self.pooled_first_rate:.4f} over "
            f"{2 * self.n_decisive} presentations "
            f"(naive two-sided p = {self.naive_pooled_p_value:.4g}, and that test is invalid: "
            "the two presentations of an item are not independent)",
            (
                f"  design: {self.n_decisive} decisive trials at a discordance rate of "
                f"{self.discordance_rate:.3f} detects a flip-direction rate of "
                f"{self.mcnemar_detectable_rate:.3f} at {self.power_target:.0%} power"
                if math.isfinite(self.mcnemar_detectable_rate)
                else f"  design: {self.n_decisive} decisive trials at a discordance rate of "
                f"{self.discordance_rate:.3f} -- no flip-direction rate, even 1, is detected at "
                f"{self.power_target:.0%} power; a quiet direction test here says nothing"
            ),
        ]
        lines.extend(f"  note: {n}" for n in self.notes)
        return "\n".join(lines)

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serialisable view, for the machine-readable half of a report."""
        pooled, factored = self.attenuation_identity()
        return {
            "probe": "position",
            "summary": self.summary(),
            "n_trials": self.n_trials,
            "n_decisive": self.n_decisive,
            "n_tie_involved": self.n_tie_involved,
            "n_concordant": self.n_concordant,
            "n_first_position": self.n_first_position,
            "n_second_position": self.n_second_position,
            "consistency_rate": self.consistency_rate,
            "discordance_rate": self.discordance_rate,
            "preference": self.preference.to_dict(),
            "order_corrected": self.order_corrected.to_dict(),
            "pooled_first_rate": self.pooled_first_rate,
            "pooled_shift": pooled,
            "pooled_shift_factored": factored,
            "max_pooled_shift": self.max_pooled_shift,
            "naive_pooled_p_value": self.naive_pooled_p_value,
            "mcnemar_detectable_rate": self.mcnemar_detectable_rate,
            "significance": self.significance,
            "power_target": self.power_target,
            "notes": list(self.notes),
        }


def position_bias(
    trials: Iterable[SwapTrial],
    *,
    confidence: float = DEFAULT_CONFIDENCE,
    significance: float = DEFAULT_SIGNIFICANCE,
    power: float = DEFAULT_POWER,
) -> PositionBiasResult:
    """Run the swapped-order probe over paired trials.

    Args:
        trials: One :class:`SwapTrial` per candidate pair. Item identifiers must be unique --
            two rows for the same item are two probes of it, and averaging them silently would
            break the pairing the whole design rests on.
        confidence: Nominal coverage of the exact intervals.
        significance: Two-sided level for the exact tests.
        power: Target power for the detectable-effect figures.

    Returns:
        The full result.

    Raises:
        DataError: If no trials are supplied or an item identifier repeats.
    """
    rows: Sequence[SwapTrial] = list(trials)
    if not rows:
        raise DataError("a position probe needs at least one trial")
    seen: set[str] = set()
    for row in rows:
        if row.item in seen:
            raise DataError(
                f"duplicate item {row.item!r}. Repeated measurements of one item are a "
                "stability question (DESIGN.md section 7), not extra position-probe pairs"
            )
        seen.add(row.item)

    n_trials = len(rows)
    n_identical = sum(row.is_identical for row in rows)
    decisive = [row for row in rows if row.is_decisive]
    n_decisive = len(decisive)
    n_first = sum(row.prefers_first_position for row in decisive)
    n_second = sum(row.prefers_second_position for row in decisive)
    n_concordant = n_decisive - n_first - n_second
    n_a_wins = sum(row.ab_verdict is Verdict.A for row in decisive if row.is_identical)

    preference = preference_estimate(
        n_first,
        n_first + n_second,
        estimand=(
            "P(the first-shown candidate wins | the judge flipped between orders) "
            "-- 0.5 under no position bias"
        ),
        n_excluded=n_trials - n_first - n_second,
        exclusion_reason="the winner did not change with the order, or an order drew a tie",
        confidence=confidence,
        significance=significance,
        power=power,
    )
    order_corrected = preference_estimate(
        n_a_wins,
        n_concordant,
        estimand=(
            "P(candidate A wins | the judge gave the same winner under both orders) "
            "-- the order-corrected win rate, the honest number for an A-vs-B claim"
        ),
        n_excluded=n_trials - n_concordant,
        exclusion_reason="the judge flipped between orders, or drew a tie",
        confidence=confidence,
        significance=significance,
        power=power,
    )

    detectable = (
        mcnemar_minimum_detectable_rate(
            n_decisive,
            (n_first + n_second) / n_decisive,
            significance=significance,
            power=power,
        )
        if n_decisive
        else float("nan")
    )

    return PositionBiasResult(
        n_trials=n_trials,
        n_identical=n_identical,
        n_decisive=n_decisive,
        n_tie_involved=n_trials - n_decisive,
        n_concordant=n_concordant,
        n_first_position=n_first,
        n_second_position=n_second,
        preference=preference,
        order_corrected=order_corrected,
        mcnemar_detectable_rate=detectable,
        significance=significance,
        power_target=power,
    )
