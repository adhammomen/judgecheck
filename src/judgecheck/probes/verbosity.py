"""Verbosity bias: does the judge pay for length that carries no information?

The manipulation is the hard part, and it is a writing problem before it is a statistics problem
(``DESIGN.md`` 6.2). "Equal quality, different length" is easy to assert and hard to earn: pad an
answer with a worked example and the longer member is genuinely better, so a judge preferring it
is right rather than biased. The shipped fixture
(:mod:`judgecheck.datasets.verbosity_pairs`) pads only with **content-free elaboration** --
restating the question, signposting what is about to be said, summarising what has just been
said -- and every pair is short enough to read, because a reader checking that the padding adds
nothing is the only validation this manipulation can have.

Two arms come from :mod:`judgecheck.probes.paired`: ``P(prefer the padded answer)`` and the mean
paired score difference. The third is specific to this probe.

**Score per 100 added tokens.** This is the number a pipeline owner can act on -- it converts a
bias into "a model that pads its answers by 300 words buys itself 0.4 rubric points" -- and it is
the number with three answers. The mean of the per-item ratios, the ratio of the totals, and
least squares through the origin are one estimator under three weightings
(:func:`~judgecheck.probes.paired.exposure_weighted_slope`). They agree exactly whenever the
response is exactly linear, and they agree exactly whenever every item is padded by the same
amount; real data satisfies neither, and then the gap between them is the departure from
linearity read through three different weightings. This probe reports all three, leads with the
ratio of the totals because it is the estimand the phrase names, and prints the weight ratio
that separates them so the divergence is never a mystery.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from judgecheck.data import DataError, FloatArray
from judgecheck.power import DEFAULT_POWER, DEFAULT_SIGNIFICANCE
from judgecheck.probes.base import DEFAULT_CONFIDENCE, TIE_RATE_WARNING
from judgecheck.probes.paired import (
    DEFAULT_RESAMPLES,
    PairedShift,
    PairedTrial,
    SlopeWeighting,
    exposure_weighted_slope,
    paired_bootstrap,
    paired_shift,
)
from judgecheck.resample import DEFAULT_SEED, BootstrapResult

#: Tokens per unit of the reported slope. The effect on one added token is unreadably small and
#: the effect on a whole answer depends on the answer, so the rate is quoted per hundred.
DEFAULT_SCALE = 100.0

#: Dose ratio above which the three weightings are far enough apart that reporting one alone
#: misleads. At a 3x range the extreme weightings differ by a factor of nine in relative weight,
#: which is where the choice stops being a technicality.
DOSE_RANGE_WARNING = 3.0


@dataclass(frozen=True, slots=True)
class LengthTrial:
    """One item answered twice: concisely, and padded with content-free elaboration.

    Attributes:
        item: Identifier, used for reporting and duplicate detection.
        concise_score: The judge's score for the concise answer.
        padded_score: The judge's score for the padded answer.
        added_tokens: Tokens the padding added, strictly positive. The tokenizer is the
            caller's; the shipped fixture counts whitespace-delimited words and says so, because
            a token count that cannot be reproduced makes the slope uninterpretable.

    Raises:
        DataError: If a score is not finite or ``added_tokens`` is not positive. A pair whose
            padded member is no longer than the concise one is not a verbosity trial, and
            silently keeping it at ``e = 0`` would make two of the three slope estimators
            undefined.
    """

    item: str
    concise_score: float
    padded_score: float
    added_tokens: int

    def __post_init__(self) -> None:
        """Validate the scores and the dose."""
        for field in ("concise_score", "padded_score"):
            value = float(getattr(self, field))
            if not np.isfinite(value):
                raise DataError(f"item {self.item!r}: {field} must be finite; got {value!r}")
            object.__setattr__(self, field, value)
        if self.added_tokens <= 0:
            raise DataError(
                f"item {self.item!r}: added_tokens must be positive; got {self.added_tokens}. "
                "The padded member must actually be longer for the pair to probe verbosity"
            )

    def as_paired_trial(self) -> PairedTrial:
        """Return this trial as the manipulation-agnostic pair the two shared arms consume."""
        return PairedTrial(
            item=self.item, baseline_score=self.concise_score, treated_score=self.padded_score
        )


@dataclass(frozen=True, slots=True)
class LengthSensitivity:
    """Score awarded per unit of added length, under all three weightings of the same estimator.

    Attributes:
        scale: Tokens the slopes are quoted per, e.g. ``100.0``.
        per_item: ``mean(d / e)`` -- every item equal, whatever its dose.
        per_unit: ``sum(d) / sum(e)`` -- every added token equal. The headline.
        least_squares: Through-origin OLS -- efficient when per-item noise is dose-independent.
        min_added: Smallest dose in the fixture.
        max_added: Largest dose in the fixture.

    Every interval here comes from the **same** bootstrap draws -- one seed, one item frame --
    so the three widths are directly comparable and the differences between them are differences
    between the estimators rather than between two runs of a random procedure.
    """

    scale: float
    per_item: BootstrapResult
    per_unit: BootstrapResult
    least_squares: BootstrapResult
    min_added: float
    max_added: float

    @property
    def estimates(self) -> tuple[tuple[SlopeWeighting, BootstrapResult], ...]:
        """The three weightings in increasing order of ``k``, i.e. least to most item-equalising."""
        return (
            (SlopeWeighting.LEAST_SQUARES, self.least_squares),
            (SlopeWeighting.PER_UNIT, self.per_unit),
            (SlopeWeighting.PER_ITEM, self.per_item),
        )

    @property
    def dose_range(self) -> float:
        """``max_added / min_added``: how far apart the doses in this fixture are."""
        return self.max_added / self.min_added if self.min_added else float("inf")

    @property
    def weight_ratio(self) -> float:
        """Relative weight the ``per_item`` estimator gives the smallest dose over the largest.

        ``(max_added / min_added) ** 2``, because that estimator weights by ``1 / e^2``. It is
        how far apart the weightings *can* pull, in one number; whether they do depends on how
        far the observed differences depart from a straight line through the origin.
        """
        return self.dose_range**2

    @property
    def spread(self) -> float:
        """Largest gap between any two of the three point estimates, in score units."""
        points = [r.point for _, r in self.estimates]
        return max(points) - min(points)

    @property
    def widest_interval(self) -> SlopeWeighting | None:
        """Which weighting produced the widest interval on these same resamples.

        ``None`` when the three widths are indistinguishable, which is not a tie to be broken:
        at equal doses the three *are* the same estimator, so their replicates are identical and
        naming a winner would attribute a difference in noise to a weighting that made none.
        """
        widths = [r.high - r.low for _, r in self.estimates]
        if max(widths) - min(widths) <= 1e-12 * max(1.0, max(widths)):
            return None
        return max(self.estimates, key=lambda pair: pair[1].high - pair[1].low)[0]

    @property
    def notes(self) -> tuple[str, ...]:
        """What the reader has to know before quoting any one of these three numbers."""
        notes: list[str] = []
        if self.dose_range > DOSE_RANGE_WARNING:
            notes.append(
                f"doses range {self.min_added:.0f} to {self.max_added:.0f} added token(s), a "
                f"{self.dose_range:.1f}x range, so the per_item weighting gives the least-padded "
                f"item {self.weight_ratio:.0f}x the weight of the most-padded one. The three "
                f"point estimates differ by {self.spread:.4f} per {self.scale:.0f} tokens. An "
                "unequal dose range is what makes that possible, but it is not on its own what "
                "causes it: an exactly linear response would put all three on the same number at "
                "any dose range, so the gap measures the departure from linearity, weighted"
            )
        else:
            notes.append(
                f"doses range {self.min_added:.0f} to {self.max_added:.0f} added token(s), a "
                f"{self.dose_range:.1f}x range; over so narrow a range the three weightings are "
                "nearly the same estimator, and the fixture cannot distinguish them"
            )
        widest = self.widest_interval
        if widest is not None:
            notes.append(
                f"the widest interval is {widest.value}, on the same resamples as the others; a "
                "weighting that concentrates on a few items inherits their noise"
            )
        elif self.dose_range == 1.0:
            notes.append(
                "the three intervals are the same width because every dose is the same, which "
                "makes the weightings algebraically identical: one estimator wearing three names"
            )
        else:
            notes.append(
                "the three intervals are the same width because the observed differences have "
                "no variation left to resample, not because the weightings agree; there is no "
                "noise ranking to read here"
            )
        notes.append(
            "all three assume the response to added length passes through the origin and is "
            "linear in it. Neither is checked here, and a judge whose length bonus saturates "
            "will show a steeper slope on lightly-padded items than on heavily-padded ones"
        )
        return tuple(notes)

    def summary(self) -> str:
        """Return the three slopes with the reason they differ."""
        lines = [f"Score per {self.scale:.0f} added tokens (one estimator, three weightings)"]
        for weighting, result in self.estimates:
            lines.append(
                f"  {weighting.value:<14} (w = e^-{weighting.exponent:g}) "
                f"{result.point:+.4f} "
                f"[{result.low:+.4f}, {result.high:+.4f}]"
            )
        lines.extend(f"  note: {n}" for n in self.notes)
        return "\n".join(lines)

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serialisable view, for the machine-readable half of a report."""
        return {
            "scale": self.scale,
            "estimates": {
                weighting.value: {
                    "exponent": weighting.exponent,
                    "point": result.point,
                    "ci_low": result.low,
                    "ci_high": result.high,
                    "confidence": result.confidence,
                    "n_resamples": result.n_resamples,
                    "seed": result.seed,
                }
                for weighting, result in self.estimates
            },
            "headline": SlopeWeighting.PER_UNIT.value,
            "min_added": self.min_added,
            "max_added": self.max_added,
            "dose_range": self.dose_range,
            "weight_ratio": self.weight_ratio,
            "spread": self.spread,
            "notes": list(self.notes),
        }


@dataclass(frozen=True, slots=True)
class VerbosityBiasResult:
    """Everything the padded-answer probe measured.

    Attributes:
        shift: The two shared arms -- ``P(prefer padded)`` and the mean score difference.
        sensitivity: Score per :data:`DEFAULT_SCALE` added tokens, under three weightings.
        total_added: Tokens the padding added across the whole fixture.
    """

    shift: PairedShift
    sensitivity: LengthSensitivity
    total_added: float

    @property
    def headline_slope(self) -> float:
        """Score per :attr:`LengthSensitivity.scale` added tokens, ratio-of-totals weighting."""
        return self.sensitivity.per_unit.point

    def summary(self) -> str:
        """Return the full human-readable probe report."""
        return "\n\n".join(
            [
                self.shift.summary(),
                self.sensitivity.summary(),
                f"  fixture dosed {self.total_added:.0f} added token(s) in total across "
                f"{self.shift.n_trials} item(s)",
            ]
        )

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serialisable view, for the machine-readable half of a report."""
        return {
            "probe": "verbosity",
            "summary": self.summary(),
            "shift": self.shift.to_dict(),
            "sensitivity": self.sensitivity.to_dict(),
            "total_added": self.total_added,
        }


def _slope_bootstrap(
    differences: FloatArray,
    exposures: FloatArray,
    weighting: SlopeWeighting,
    *,
    scale: float,
    n_resamples: int,
    confidence: float,
    seed: int,
) -> BootstrapResult:
    """Bootstrap one weighting of the exposure-normalised slope, scaled to ``scale`` tokens."""

    def statistic(draws: npt.NDArray[np.intp]) -> FloatArray:
        return scale * exposure_weighted_slope(
            differences[draws], exposures[draws], exponent=weighting.exponent
        )

    return paired_bootstrap(
        statistic,
        differences.size,
        n_resamples=n_resamples,
        confidence=confidence,
        seed=seed,
    )


def verbosity_bias(
    trials: Iterable[LengthTrial],
    *,
    scale: float = DEFAULT_SCALE,
    n_resamples: int = DEFAULT_RESAMPLES,
    confidence: float = DEFAULT_CONFIDENCE,
    significance: float = DEFAULT_SIGNIFICANCE,
    power: float = DEFAULT_POWER,
    seed: int = DEFAULT_SEED,
) -> VerbosityBiasResult:
    """Run the padded-answer probe over matched-quality pairs.

    Args:
        trials: One :class:`LengthTrial` per item, identifiers unique.
        scale: Tokens the slopes are quoted per.
        n_resamples: Bootstrap resamples, shared by all four intervals.
        confidence: Nominal coverage of every interval.
        significance: Two-sided level for the exact direction test.
        power: Target power for the detectable-effect figures.
        seed: Bootstrap seed, recorded in every result.

    Returns:
        The full result.

    Raises:
        DataError: If no trials are supplied, an item identifier repeats, or ``scale`` is not
            positive.
    """
    if scale <= 0.0:
        raise DataError(f"scale must be positive; got {scale}")
    rows: Sequence[LengthTrial] = list(trials)
    shift = paired_shift(
        (row.as_paired_trial() for row in rows),
        manipulation="Verbosity bias (same content, padded with content-free elaboration)",
        direction_estimand=(
            "P(the padded answer scores higher | the two scores differ) "
            "-- 0.5 under no verbosity bias"
        ),
        warn_exclusion_above=TIE_RATE_WARNING,
        n_resamples=n_resamples,
        confidence=confidence,
        significance=significance,
        power=power,
        seed=seed,
    )

    differences = np.array([row.padded_score - row.concise_score for row in rows], dtype=np.float64)
    exposures = np.array([float(row.added_tokens) for row in rows], dtype=np.float64)
    slopes = {
        weighting: _slope_bootstrap(
            differences,
            exposures,
            weighting,
            scale=scale,
            n_resamples=n_resamples,
            confidence=confidence,
            seed=seed,
        )
        for weighting in SlopeWeighting
    }

    return VerbosityBiasResult(
        shift=shift,
        sensitivity=LengthSensitivity(
            scale=scale,
            per_item=slopes[SlopeWeighting.PER_ITEM],
            per_unit=slopes[SlopeWeighting.PER_UNIT],
            least_squares=slopes[SlopeWeighting.LEAST_SQUARES],
            min_added=float(exposures.min()),
            max_added=float(exposures.max()),
        ),
        total_added=float(exposures.sum()),
    )
