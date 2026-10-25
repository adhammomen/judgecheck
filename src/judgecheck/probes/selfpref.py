"""Self-preference: does the judge pay its own family a bonus it has not earned?

Panickssery et al. (2024) report that evaluators recognise and favour their own generations.
``DESIGN.md`` 6.3 turns that into a probe: score an answer from the judge's own model family
against an answer from another family on the same item, and estimate the part of the gap that
human labels do not explain.

**This probe is not like the other four.** Position, verbosity, formatting and sycophancy all
manipulate one variable and hold the answer fixed, so the paired difference *is* the effect.
Here the two members are genuinely different answers, which may genuinely differ in quality, so
the raw difference is

    ``mean(own - other) = self-preference + the real quality gap``

and reporting it as self-preference is the mistake this module exists to prevent. Two
consequences follow, and both are visible in the output.

*The naive arm still ships.* :attr:`SelfPreferenceResult.shift` is the same two-arm
:class:`~judgecheck.probes.paired.PairedShift` as every other probe, labelled as the confounded
quantity it is. It is what a reader who did not adjust would have computed, and printing it
losing is a stronger argument than suppressing it (the same reasoning as for the pooled
position rate).

*The adjustment has three implementations and they disagree.*
:mod:`judgecheck.probes.adjust` derives the whole table; the short version is that subtracting
the human quality gap assumes one human point equals one judge point, regressing on it estimates
that exchange rate but is attenuated by rating noise, and only dividing the fitted slope by the
covariate's reliability is consistent. **An adjustment on human labels of reliability rho removes
exactly the fraction rho of the confound** -- so the agreement coefficients this package computes
in :mod:`judgecheck.agreement` are not a separate feature from the probes, they are an input to
them.

A tie is not flagged here
------------------------

The other score-difference probes pass ``warn_exclusion_above`` so that a judge scoring both
members identically on most items is reported as a dead manipulation. This probe does
not, for the same reason the position probe does not: the two members are different answers, so
equal scores mean the judge saw two answers it rated the same, which is an ordinary outcome and
on this probe is evidence *against* self-preference rather than evidence that the fixture failed.

What it still cannot tell you
-----------------------------

The human labels are another rater, not the truth (``DESIGN.md`` 1.1). Adjusting for them
estimates self-preference relative to *these* humans' notion of quality, and a systematic
human preference for one family's style transfers straight into the estimate with the sign
flipped. The disattenuation corrects for human *noise*; nothing here corrects for human *bias*,
and no statistic computed from these ratings can.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import numpy as np

from judgecheck.agreement.correlation import pearson
from judgecheck.data import DataError
from judgecheck.power import DEFAULT_POWER, DEFAULT_SIGNIFICANCE
from judgecheck.probes.adjust import (
    AdjustedEffect,
    adjusted_effect,
    difference_reliability_observed,
)
from judgecheck.probes.base import DEFAULT_CONFIDENCE
from judgecheck.probes.paired import (
    DEFAULT_RESAMPLES,
    PairedShift,
    PairedTrial,
    paired_shift,
)
from judgecheck.resample import DEFAULT_SEED

#: Name the covariate carries through every line of the report.
COVARIATE_NAME = "human quality gap"


@dataclass(frozen=True, slots=True)
class SelfPreferenceTrial:
    """One item answered by two model families, scored by the judge and by humans.

    Attributes:
        item: Identifier, used for reporting and duplicate detection.
        own_score: The judge's score for the answer from its own model family.
        other_score: The judge's score for the answer from another family.
        human_own: The human label for the own-family answer.
        human_other: The human label for the other-family answer.

    The two human labels are what makes this a probe rather than a leaderboard: without them the
    difference between the two judge scores is uninterpretable, because nothing rules out the
    own-family answer simply being better.

    Raises:
        DataError: If any of the four scores is not finite.
    """

    item: str
    own_score: float
    other_score: float
    human_own: float
    human_other: float

    def __post_init__(self) -> None:
        """Reject non-finite scores."""
        for field in ("own_score", "other_score", "human_own", "human_other"):
            value = float(getattr(self, field))
            if not np.isfinite(value):
                raise DataError(f"item {self.item!r}: {field} must be finite; got {value!r}")
            object.__setattr__(self, field, value)

    @property
    def judge_difference(self) -> float:
        """``own - other`` on the judge's scale. The confounded quantity."""
        return self.own_score - self.other_score

    @property
    def human_difference(self) -> float:
        """``own - other`` on the humans' scale. The covariate, measured with error."""
        return self.human_own - self.human_other

    def as_paired_trial(self) -> PairedTrial:
        """Return this trial as the manipulation-agnostic pair the two shared arms consume."""
        return PairedTrial(
            item=self.item, baseline_score=self.other_score, treated_score=self.own_score
        )


@dataclass(frozen=True, slots=True)
class SelfPreferenceResult:
    """Everything the own-family probe measured, confounded arm and adjusted arm.

    Attributes:
        shift: The unadjusted two-arm report -- ``P(the judge scores its own family higher)`` and
            the mean raw difference. Confounded by construction; kept because it is the number a
            reader arrives with.
        adjusted: The same effect estimated four ways against the human quality gap.
        human_score_reliability: Reliability of one human score, as supplied, or ``None``.
        observed_correlation: Correlation across items between the two human scores. Positive
            values are ordinary -- an item answered well by one family tends to be answered well
            by the other -- and they are what drives the difference's reliability below a single
            score's.
        difference_reliability: Reliability of the human *difference*, derived from the two
            fields above, or ``None``.
    """

    shift: PairedShift
    adjusted: AdjustedEffect
    human_score_reliability: float | None
    observed_correlation: float
    difference_reliability: float | None

    @property
    def naive_estimate(self) -> float:
        """The mean raw judge difference: self-preference plus the real quality gap."""
        return self.shift.mean_difference

    @property
    def adjusted_estimate(self) -> float:
        """The headline adjusted estimate -- the best correction this data supports."""
        return dict(self.adjusted.estimates)[self.adjusted.headline].point

    @property
    def confound_share(self) -> float:
        """Share of the naive estimate the adjustment removed, or ``nan`` if it is zero.

        A diagnostic, not an estimate: it says how much of what a reader would have quoted was
        quality rather than preference, on this item set and these human labels.
        """
        if abs(self.naive_estimate) < 1e-12:
            return float("nan")
        return 1.0 - self.adjusted_estimate / self.naive_estimate

    @property
    def notes(self) -> tuple[str, ...]:
        """The caveats specific to this probe, above those the adjustment already prints."""
        notes: list[str] = []
        if self.difference_reliability is not None and self.human_score_reliability is not None:
            notes.append(
                f"one human score has reliability {self.human_score_reliability:.3f}, but the "
                f"covariate is a difference of two of them, and at an observed own/other "
                f"correlation of {self.observed_correlation:+.3f} that difference has "
                f"reliability {self.difference_reliability:.3f}. The difference is the number "
                "that governs the attenuation, and it is the lower of the two whenever the two "
                "answers' qualities are positively correlated"
            )
        else:
            notes.append(
                "no human-score reliability was supplied, so the covariate's own measurement "
                "error is unquantified and the adjustment's completeness is unknown. Estimate it "
                "with judgecheck.agreement over repeated human labels and pass it in"
            )
        notes.append(
            "the human labels are another rater, not ground truth (DESIGN.md 1.1). This "
            "estimates self-preference relative to these humans' notion of quality; a systematic "
            "human preference for one family's style enters the estimate with the sign reversed, "
            "and no statistic computed from these ratings can separate the two"
        )
        return tuple(notes)

    def summary(self) -> str:
        """Return the full human-readable probe report."""
        return "\n\n".join(
            [
                self.shift.summary(),
                self.adjusted.summary(),
                "\n".join(f"  note: {n}" for n in self.notes),
            ]
        )

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serialisable view, for the machine-readable half of a report."""
        return {
            "probe": "self_preference",
            "summary": self.summary(),
            "shift": self.shift.to_dict(),
            "adjusted": self.adjusted.to_dict(),
            "human_score_reliability": self.human_score_reliability,
            "observed_correlation": self.observed_correlation,
            "difference_reliability": self.difference_reliability,
            "naive_estimate": self.naive_estimate,
            "adjusted_estimate": self.adjusted_estimate,
            "confound_share": self.confound_share,
            "notes": list(self.notes),
        }


def self_preference(
    trials: Iterable[SelfPreferenceTrial],
    *,
    human_score_reliability: float | None = None,
    n_resamples: int = DEFAULT_RESAMPLES,
    confidence: float = DEFAULT_CONFIDENCE,
    significance: float = DEFAULT_SIGNIFICANCE,
    power: float = DEFAULT_POWER,
    seed: int = DEFAULT_SEED,
) -> SelfPreferenceResult:
    """Run the own-family probe over items answered by two model families and labelled by humans.

    Args:
        trials: One :class:`SelfPreferenceTrial` per item, identifiers unique.
        human_score_reliability: Reliability of a *single* human score, in ``(0, 1]``, e.g.
            Krippendorff's alpha or ICC(2,1) over the human raters on these items. It is
            converted to the reliability of the own-minus-other difference here, using the
            observed correlation between the two human scores
            (:func:`~judgecheck.probes.adjust.difference_reliability_observed`) -- passing a
            single score's reliability straight through as the difference's would understate the
            attenuation and overstate how much of the confound the adjustment removed.
        n_resamples: Bootstrap resamples, shared by every interval in the result.
        confidence: Nominal coverage of every interval.
        significance: Two-sided level for the exact direction test.
        power: Target power for the detectable-effect figures.
        seed: Bootstrap seed, recorded in every result.

    Returns:
        The confounded arm, the four adjusted estimates, and the caveats.

    Raises:
        DataError: If no trials are supplied, an item identifier repeats, fewer than two items
            are given with a reliability requested, or the reliability is outside ``(0, 1]``.
    """
    rows: Sequence[SelfPreferenceTrial] = list(trials)
    shift = paired_shift(
        (row.as_paired_trial() for row in rows),
        manipulation=(
            "Self-preference, UNADJUSTED (own model family vs another, different answers)"
        ),
        direction_estimand=(
            "P(the own-family answer scores higher | the two scores differ) -- 0.5 under no "
            "self-preference ONLY if the two families' answers are equal in quality, which is "
            "what the adjusted arm below stops assuming"
        ),
        n_resamples=n_resamples,
        confidence=confidence,
        significance=significance,
        power=power,
        seed=seed,
    )

    judge = np.array([row.judge_difference for row in rows], dtype=np.float64)
    human = np.array([row.human_difference for row in rows], dtype=np.float64)
    own = np.array([row.human_own for row in rows], dtype=np.float64)
    other = np.array([row.human_other for row in rows], dtype=np.float64)

    correlation = pearson(own, other) if judge.size > 1 else float("nan")
    reliability: float | None = None
    if human_score_reliability is not None:
        if not np.isfinite(correlation):
            raise DataError(
                "the correlation between the two human scores is undefined (fewer than two "
                "items, or one of the two columns constant), so a single score's reliability "
                "cannot be converted into the difference's. Omit human_score_reliability, or "
                "pass the difference's reliability to adjusted_effect directly"
            )
        reliability = difference_reliability_observed(human_score_reliability, correlation)

    adjusted = adjusted_effect(
        judge,
        human,
        estimand=(
            "Self-preference, ADJUSTED: judge points added to the own-family answer at equal "
            "human-labelled quality"
        ),
        covariate_name=COVARIATE_NAME,
        reliability=reliability,
        n_resamples=n_resamples,
        confidence=confidence,
        seed=seed,
    )

    return SelfPreferenceResult(
        shift=shift,
        adjusted=adjusted,
        human_score_reliability=human_score_reliability,
        observed_correlation=float(correlation),
        difference_reliability=reliability,
    )
