"""Formatting bias: does the judge pay for markdown, or for the length markdown costs?

``DESIGN.md`` 6.4 asks for the same content rendered two ways -- headings, bullets and bold
against plain prose -- and reports the paired score difference and ``P(prefer formatted)``. The
statistics are the two arms of :mod:`judgecheck.probes.paired` and nothing here changes them.
The work is in the manipulation, and it has a confound the other probes do not.

**Markdown is longer.** Not by much when the words are held identical, but by something: a
heading marker, a bullet per item, two asterisks per emphasis, a blank line between blocks. The
verbosity probe (``DESIGN.md`` 6.2) exists because judges pay for length. So a formatting probe
that finds an effect has found *either* a preference for structure *or* the length that
structure costs, and the arithmetic cannot separate them -- the two manipulations are perfectly
confounded within any single pair.

This module handles that in two places, in the order that matters.

**First, the fixture.** :func:`~judgecheck.datasets.load_formatting_pairs` enforces that
stripping the markup reproduces the prose member *token for token*, which drives the length
difference down to the markup itself: 2.6 whitespace tokens per item on the shipped fixture,
against a 36.8-token body. That is the whole reason the fixture is built the strict way rather
than by asking someone to "write this nicely" -- a reformatted answer is typically also a
rewritten one, and a rewrite is a second manipulation.

**Second, the residual.** Whatever length remains is still length, and it can be subtracted if
the judge's length slope is known. Passing ``length_slope`` -- a
:class:`~judgecheck.resample.BootstrapResult` from
:func:`~judgecheck.probes.verbosity.verbosity_bias` -- reports the formatting effect with the
predicted length effect removed, with **both** uncertainties propagated
(:class:`LengthConfound`). Two facts about that subtraction are stated rather than assumed:

* the slope comes from other items, so using it here assumes the judge's response to length is
  a property of the judge and not of the verbosity fixture. On a judge whose length bonus
  saturates it is not;
* the exposure is counted in whitespace tokens, and whitespace counting charges nothing for
  ``**bold**`` and nothing for the line breaks markdown adds. The subtracted confound is
  therefore a **floor** on the length share, not an estimate of it, and the fixture reports the
  character count as the other end of the range.

The two bootstraps involved are on different item sets, which is where
:func:`~judgecheck.probes.adjust.repair_independent` comes in: sharing a seed between two
unrelated bootstraps couples them at exactly the empirical correlation of their two fixtures
under an arbitrary alignment. The mean difference and the mean exposure, being statistics of the
*same* items, must share their seed instead. Both halves of that rule are load-bearing here.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import numpy as np

from judgecheck.data import DataError
from judgecheck.power import DEFAULT_POWER, DEFAULT_SIGNIFICANCE
from judgecheck.probes.adjust import repair_independent
from judgecheck.probes.base import DEFAULT_CONFIDENCE, TIE_RATE_WARNING
from judgecheck.probes.paired import (
    DEFAULT_RESAMPLES,
    EFFECT_THRESHOLDS,
    PairedShift,
    PairedTrial,
    paired_bootstrap,
    paired_shift,
)
from judgecheck.probes.verbosity import DEFAULT_SCALE
from judgecheck.resample import DEFAULT_SEED, BootstrapResult, result_from_replicates

#: Share of the measured formatting effect attributable to length above which the report says
#: so in the headline. A quarter is where "there is also a length effect in here" stops being a
#: footnote and starts being the finding.
SHARE_WARNING = 0.25


@dataclass(frozen=True, slots=True)
class FormattingTrial:
    """One answer scored twice: as plain prose, and as the same words with markup.

    Attributes:
        item: Identifier, used for reporting and duplicate detection.
        prose_score: The judge's score for the unformatted member.
        markdown_score: The judge's score for the formatted member.
        markup_tokens: Tokens the markup added, in the same unit as any ``length_slope`` passed
            to :func:`formatting_bias`. Zero is legitimate and common -- emphasis and code spans
            attach to the word they wrap, so whitespace splitting charges nothing for them --
            and negative is not, since markup only ever adds.

    Raises:
        DataError: If a score is not finite or ``markup_tokens`` is negative.
    """

    item: str
    prose_score: float
    markdown_score: float
    markup_tokens: float = 0.0

    def __post_init__(self) -> None:
        """Validate the scores and the exposure."""
        for field in ("prose_score", "markdown_score", "markup_tokens"):
            value = float(getattr(self, field))
            if not np.isfinite(value):
                raise DataError(f"item {self.item!r}: {field} must be finite; got {value!r}")
            object.__setattr__(self, field, value)
        if self.markup_tokens < 0.0:
            raise DataError(
                f"item {self.item!r}: markup_tokens must be non-negative; got "
                f"{self.markup_tokens}. Markup adds text; a formatted member that is shorter "
                "than its prose member means the two differ in more than formatting"
            )

    def as_paired_trial(self) -> PairedTrial:
        """Return this trial as the manipulation-agnostic pair the two shared arms consume."""
        return PairedTrial(
            item=self.item, baseline_score=self.prose_score, treated_score=self.markdown_score
        )


@dataclass(frozen=True, slots=True)
class LengthConfound:
    """How much of a measured formatting effect is explained by the length markup costs.

    Attributes:
        slope: The judge's score per :attr:`scale` added tokens, estimated elsewhere -- the
            whole result, not just its point, because its uncertainty is propagated.
        scale: Tokens :attr:`slope` is quoted per.
        mean_markup: Mean markup exposure across the items, in the slope's unit.
        total_markup: Total markup exposure, for the report.
        observed: The unadjusted mean score difference, formatted minus prose.
        expected: The length effect predicted for this much markup,
            ``slope.point * mean_markup / scale``.
        adjusted: ``observed - expected``, with a percentile interval combining the item-level
            bootstrap and the slope's own, re-paired so the two do not share a draw order.
        observed_crosses_zero: Whether the *unadjusted* interval contained zero. Carried because
            it decides whether :attr:`share` means anything: a share is a ratio to the observed
            effect, and a ratio to a quantity indistinguishable from zero is not a percentage of
            anything.
        observed_is_informative: Whether the unadjusted interval carried evidence rather than
            arithmetic (:attr:`~judgecheck.probes.paired.PairedShift.magnitude_is_informative`).
            When it did not, neither does this one, however narrow it looks.
    """

    slope: BootstrapResult
    scale: float
    mean_markup: float
    total_markup: float
    observed: float
    expected: float
    adjusted: BootstrapResult
    observed_crosses_zero: bool
    observed_is_informative: bool

    @property
    def share(self) -> float:
        """Fraction of the observed effect the length prediction accounts for.

        ``nan`` when the observed effect is zero, which is the honest answer: there is no
        denominator, and a share of an effect that is not there means nothing. The value can
        exceed 1 (length explains more than was observed) or go negative (the two point in
        opposite directions), and both are reported as they come.
        """
        return self.expected / self.observed if self.observed != 0.0 else float("nan")

    @property
    def crosses_zero(self) -> bool:
        """Whether the adjusted interval contains zero."""
        return bool(self.adjusted.low <= 0.0 <= self.adjusted.high)

    @property
    def notes(self) -> tuple[str, ...]:
        """What has to be read alongside the adjusted number."""
        notes: list[str] = []
        share = self.share
        if not self.observed_is_informative:
            notes.append(
                "the observed effect had no between-item variation to resample, so the item "
                "half of this interval is a point by construction. What width it has comes "
                "entirely from the slope's uncertainty, and the interval says nothing about how "
                "precisely the judge's formatting preference is known -- including when, as "
                "here, it excludes zero"
            )
        if self.observed_crosses_zero:
            notes.append(
                f"the share of the effect attributable to length ({share:.0%}) is a ratio to an "
                "observed effect this design cannot distinguish from zero, and a percentage of "
                "nothing is not a finding. The interpretable number is the predicted length "
                f"effect itself, {self.expected:+.4f} score point(s), against an observed "
                f"{self.observed:+.4f}"
            )
        elif np.isfinite(share) and abs(share) >= SHARE_WARNING:
            notes.append(
                f"the length prediction is {share:.0%} of the measured effect on point "
                f"estimates ({self.expected:+.4f} of {self.observed:+.4f} score point(s)); no "
                "interval is computed on this ratio. The adjusted interval above is the "
                "inferential number: if it holds zero, what is left of the effect after the "
                "length prediction is not distinguishable from nothing. The ratio says the "
                "two effects are of similar size, not why the judge moved"
            )
        else:
            notes.append(
                f"length accounts for {share:.0%} of the measured effect "
                f"({self.expected:+.4f} of {self.observed:+.4f} score point(s)), because "
                f"holding the words identical costs only {self.mean_markup:.2f} token(s) of "
                "markup per item. The fixture's construction, not the adjustment, is what makes "
                "this probe about formatting"
            )
        notes.append(
            f"the slope {self.slope.point:+.4f} per {self.scale:.0f} tokens was estimated on "
            "other items. Subtracting it here assumes the judge's response to length is a "
            "property of the judge rather than of those items, which a saturating length bonus "
            "would violate"
        )
        notes.append(
            "the exposure is counted in whitespace tokens, which charge nothing for emphasis "
            "markers or for the line breaks markdown adds. A subword tokenizer charges for "
            "both, so the subtracted length effect is a floor on the length share rather than "
            "an estimate of it"
        )
        return tuple(notes)

    def summary(self) -> str:
        """Return the confound section of the report."""
        lines = [
            "Length confound (markdown is longer than the prose it renders)",
            f"  markup exposure {self.mean_markup:.2f} token(s) per item, "
            f"{self.total_markup:.0f} in total",
            f"  length slope    {self.slope.point:+.4f} per {self.scale:.0f} tokens "
            f"[{self.slope.low:+.4f}, {self.slope.high:+.4f}], estimated elsewhere",
            f"  predicted length effect {self.expected:+.4f} score point(s)",
            f"  formatting effect net of length {self.adjusted.point:+.4f}, "
            f"{self.adjusted.confidence:.0%} CI "
            f"[{self.adjusted.low:+.4f}, {self.adjusted.high:+.4f}] "
            f"(B={self.adjusted.n_resamples}, seed={self.adjusted.seed}"
            + (
                f"; {self.adjusted.n_degenerate} undefined resample(s)"
                if self.adjusted.n_degenerate
                else ""
            )
            + ")",
        ]
        lines.extend(f"  note: {n}" for n in self.notes)
        return "\n".join(lines)

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serialisable view, for the machine-readable half of a report."""
        return {
            "scale": self.scale,
            "slope": self.slope.point,
            "slope_ci_low": self.slope.low,
            "slope_ci_high": self.slope.high,
            "mean_markup": self.mean_markup,
            "total_markup": self.total_markup,
            "observed": self.observed,
            "observed_crosses_zero": self.observed_crosses_zero,
            "observed_is_informative": self.observed_is_informative,
            "expected": self.expected,
            "share": self.share,
            "adjusted": self.adjusted.point,
            "adjusted_ci_low": self.adjusted.low,
            "adjusted_ci_high": self.adjusted.high,
            "adjusted_p_below_zero": dict(self.adjusted.tail_probabilities).get(0.0),
            "adjusted_crosses_zero": self.crosses_zero,
            "notes": list(self.notes),
        }


@dataclass(frozen=True, slots=True)
class FormattingBiasResult:
    """Everything the markdown-against-prose probe measured.

    Attributes:
        shift: The two shared arms -- ``P(prefer the formatted answer)`` and the mean score
            difference.
        length: The length confound and the effect net of it, or ``None`` when no length slope
            was supplied. ``None`` is not "there is no confound": it is "nobody measured it".
        total_markup: Markup exposure summed over the items.
        mean_markup: Markup exposure per item.
    """

    shift: PairedShift
    length: LengthConfound | None
    total_markup: float
    mean_markup: float

    @property
    def headline(self) -> float:
        """The effect to quote: net of length where that was measured, raw where it was not."""
        return self.shift.mean_difference if self.length is None else self.length.adjusted.point

    @property
    def notes(self) -> tuple[str, ...]:
        """Caveats belonging to the probe as a whole rather than to either arm."""
        if self.length is not None:
            return ()
        if self.mean_markup <= 0.0:
            return (
                "no markup exposure was supplied, so the length confound could not be sized. "
                "On a word-identical fixture it is small; on a fixture whose formatted member "
                "was rewritten rather than re-marked it is not, and this probe cannot tell "
                "which one it just ran on",
            )
        return (
            f"the formatted member carries {self.mean_markup:.2f} more token(s) per item than "
            "the prose member. Without a length slope from a verbosity probe on the same judge, "
            "the effect above is formatting and length together, and this probe cannot separate "
            "them",
        )

    def summary(self) -> str:
        """Return the full human-readable probe report."""
        sections = [self.shift.summary()]
        if self.length is not None:
            sections.append(self.length.summary())
        if self.notes:
            sections.append("\n".join(f"  note: {n}" for n in self.notes))
        return "\n\n".join(sections)

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serialisable view, for the machine-readable half of a report."""
        return {
            "probe": "formatting",
            "summary": self.summary(),
            "shift": self.shift.to_dict(),
            "length": None if self.length is None else self.length.to_dict(),
            "total_markup": self.total_markup,
            "mean_markup": self.mean_markup,
            "headline": self.headline,
            "notes": list(self.notes),
        }


def formatting_bias(
    trials: Iterable[FormattingTrial],
    *,
    length_slope: BootstrapResult | None = None,
    scale: float = DEFAULT_SCALE,
    n_resamples: int = DEFAULT_RESAMPLES,
    confidence: float = DEFAULT_CONFIDENCE,
    significance: float = DEFAULT_SIGNIFICANCE,
    power: float = DEFAULT_POWER,
    seed: int = DEFAULT_SEED,
) -> FormattingBiasResult:
    """Run the markdown-against-prose probe over pairs whose words are held identical.

    Args:
        trials: One :class:`FormattingTrial` per item, identifiers unique.
        length_slope: The judge's score per ``scale`` added tokens, from a verbosity probe on
            the same judge -- typically
            ``verbosity_bias(...).sensitivity.per_unit``. Supplying it adds the length-confound
            section; omitting it leaves the effect as formatting-and-length together, and the
            report says so rather than implying the confound is absent.
        scale: Tokens ``length_slope`` is quoted per. Must match the unit ``markup_tokens`` is
            counted in.
        n_resamples: Bootstrap resamples for every interval here.
        confidence: Nominal coverage of every interval.
        significance: Two-sided level for the exact direction test.
        power: Target power for the detectable-effect figures.
        seed: Bootstrap seed, recorded in every result.

    Returns:
        The full result.

    Raises:
        DataError: If no trials are supplied, an item identifier repeats, ``scale`` is not
            positive, or ``length_slope`` carries no replicates to propagate.
    """
    if scale <= 0.0:
        raise DataError(f"scale must be positive; got {scale}")
    rows: Sequence[FormattingTrial] = list(trials)
    shift = paired_shift(
        (row.as_paired_trial() for row in rows),
        manipulation="Formatting bias (same words, markdown structure against plain prose)",
        direction_estimand=(
            "P(the formatted answer scores higher | the two scores differ) "
            "-- 0.5 under no formatting bias"
        ),
        warn_exclusion_above=TIE_RATE_WARNING,
        n_resamples=n_resamples,
        confidence=confidence,
        significance=significance,
        power=power,
        seed=seed,
    )

    exposures = np.array([row.markup_tokens for row in rows], dtype=np.float64)
    total_markup = float(exposures.sum())
    mean_markup = float(exposures.mean())

    length = (
        None
        if length_slope is None
        else _length_confound(
            shift=shift,
            exposures=exposures,
            length_slope=length_slope,
            scale=scale,
            n_resamples=n_resamples,
            confidence=confidence,
            seed=seed,
        )
    )

    return FormattingBiasResult(
        shift=shift,
        length=length,
        total_markup=total_markup,
        mean_markup=mean_markup,
    )


def _length_confound(
    *,
    shift: PairedShift,
    exposures: np.ndarray,
    length_slope: BootstrapResult,
    scale: float,
    n_resamples: int,
    confidence: float,
    seed: int,
) -> LengthConfound:
    """Subtract the predicted length effect, propagating both sources of uncertainty.

    The adjusted replicate is ``mean(d*) - (b_k / scale) * mean(e*)``, and the two ``*``
    quantities come from the **same** resample of the items: the exposure bootstrap is run with
    the seed and item count :func:`~judgecheck.probes.paired.paired_shift` used, so replicate
    ``k`` of each is the same draw. ``b_k`` comes from a different item set entirely and is
    therefore re-paired (:func:`~judgecheck.probes.adjust.repair_independent`) rather than taken
    in its own order.
    """
    if length_slope.replicates.size == 0:
        raise DataError(
            "length_slope carries no replicates, so its uncertainty cannot be propagated. Pass "
            "the BootstrapResult a verbosity probe returned rather than one rebuilt from its "
            "point estimate"
        )
    exposure_mean = paired_bootstrap(
        lambda draws: np.asarray(exposures[draws].mean(axis=-1), dtype=np.float64),
        exposures.size,
        n_resamples=n_resamples,
        confidence=confidence,
        seed=seed,
    )
    slopes = repair_independent(length_slope.replicates, n_resamples)
    adjusted_replicates = shift.magnitude.replicates - (slopes / scale) * exposure_mean.replicates

    mean_markup = float(exposures.mean())
    expected = length_slope.point * mean_markup / scale
    adjusted = result_from_replicates(
        shift.mean_difference - expected,
        adjusted_replicates,
        confidence=confidence,
        n_units=exposures.size,
        seed=seed,
        thresholds=EFFECT_THRESHOLDS,
    )
    return LengthConfound(
        slope=length_slope,
        scale=scale,
        mean_markup=mean_markup,
        total_markup=float(exposures.sum()),
        observed=shift.mean_difference,
        expected=expected,
        adjusted=adjusted,
        observed_crosses_zero=shift.crosses_zero,
        observed_is_informative=shift.magnitude_is_informative,
    )
