"""Calibration: when the judge says 8 out of 10, what does that mean against human labels?

Agreement asks whether the judge and the humans *rank* items the same way. Calibration asks a
different and more operational question -- when the judge writes 8, what score do humans give
that item on average? A judge can have excellent agreement and be uniformly two points generous,
and a threshold set on its raw output will then be wrong for every item.

``DESIGN.md`` section 8 specifies the reliability diagram, ECE under both binning schemes, and a
bootstrap interval. Three things this module insists on beyond that, each because the naive
version of the number is misleading in a specific, demonstrable way.

**ECE is not a property of the judge; it is a property of the judge *and the binning*.** The
shipped worked example (``examples/calibration.py``, and the fixture in the tests) is five items
on which equal-width binning reports ECE 3.6 and equal-mass binning reports 0.4 -- the same
judge, the same labels, a factor of nine. Neither is wrong. Equal-mass binning merged the item where
the judge was eight points generous with two where it was four points harsh, and the average of
those three gaps is zero. This is why both schemes are computed and why a report
that quotes one ECE has not said anything falsifiable.

**The signed bias survives that, and it is the number most reports should lead with.** The
count-weighted mean *signed* gap equals ``mean(judge) - mean(target)`` for any partition of the
items whatsoever, because the bin weights are exactly the bin counts (proved in
:attr:`CalibrationCurve.signed_bias`, pinned by a property test across every scheme and bin
count). It is binning-free, it is the thing a recentring fixes, and ECE conceals it: an ECE of
1.5 that is entirely a uniform +1.5 shift is a solved problem, and an ECE of 1.5 with zero signed
bias is a judge that is wrong in both directions and cannot be repaired by an offset.

**A perfectly calibrated judge does not score ECE 0, and the gap is not small.** The estimator
averages ``|gap_b|``, and ``E|X| >= |E X|`` by Jensen, so noise in a bin mean is converted into
calibration error with no way back. The bias is *upward*, it grows with bin count and shrinks
with sample size, and at ten bins on a few hundred items it is routinely the same size as the
effect people report. :attr:`CalibrationCurve.null_floor` is that quantity, in closed form: under
the null that the judge is perfectly calibrated, the bin gap is a mean of ``n_b`` zero-mean
residuals, so

    ``E|gap_b| = sqrt(2/pi) * sd(residuals in bin b) / sqrt(n_b)``

and the floor is the count-weighted sum of those.

Three numbers, and why one of them is not enough
------------------------------------------------

The floor is a **null reference, not a bias correction**, and confusing the two is a mistake this
module made and a test caught. The estimator's actual bias in a bin is
``folded_normal_mean(g_b, s_b) - |g_b|``, which equals the floor's summand only at ``g_b = 0``:
it is ``0.798 s`` at a true gap of zero, ``0.167 s`` at ``g = s``, and ``0.0008 s`` by
``g = 3 s``. So a judge with real, large gaps has almost no bias, and subtracting the floor from
its ECE removes something that was not there.

Hence three numbers, each answering a different question:

* :attr:`CalibrationCurve.ece` -- what the conventional estimator reports. Upward-biased.
* :attr:`CalibrationCurve.excess` (``ece - null_floor``) -- **is there any miscalibration?** It
  subtracts the largest bias the estimator can have, so it is conservative by construction. On a
  judge calibrated by construction it sits at zero, which is the answer.
* :attr:`CalibrationCurve.debiased_ece` -- **how much?** Each bin's gap is corrected by inverting
  the folded-normal mean at that bin's own gap-to-noise ratio, so a bin three standard errors out
  keeps its gap and a bin quieter than noise contributes nothing. Always inside
  ``[excess, ece]``.

The shipped example measures all three. On a judge that is perfectly calibrated by construction
(400 items, 10 bins, 400 replications) the mean ECE is 0.0722 against a predicted floor of
0.0742 -- the floor calls the artefact almost exactly -- while the mean excess is -0.0020, at
zero as it should be. On the same judge given a uniform +0.75 generosity at 2000 items, the ECE
is 0.7410, the excess 0.7087 and the debiased estimate 0.7410, against a truth of 0.75: here the
excess is the number that is wrong, and it errs low.

Notes on scope
--------------

The floor assumes the bin gap is approximately normal -- a CLT statement about a mean of ``n_b``
residuals, which is why sparse bins are named in the notes rather than trusted. The debiasing
inverts a moment equation on **one observation per bin**, so it is not itself unbiased: on the
perfectly calibrated judge above it returns 0.0447 rather than 0, cutting the artefact by about
40% instead of removing it. That is why the excess ships beside it rather than being replaced by
it -- the excess is the statistic that reaches zero when there is nothing there.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum

import numpy as np
import numpy.typing as npt

from judgecheck.data import DataError, FloatArray
from judgecheck.resample import DEFAULT_SEED, BootstrapResult, result_from_replicates

#: Bins used when the caller does not say. Ten is the convention in the calibration literature
#: (Guo et al. 2017) and is reported here with its sensitivity strip precisely because it is a
#: convention rather than a result.
DEFAULT_BINS = 10

#: Nominal coverage of a calibration interval, matching the rest of the package.
DEFAULT_CONFIDENCE = 0.95

#: Resamples for the ECE bootstrap. Matches :mod:`judgecheck.resample`; the whole curve --
#: including equal-mass bin boundaries -- is recomputed on every resample, because the binning
#: is part of the estimator and holding it fixed would price only half the variability.
DEFAULT_RESAMPLES = 10_000

#: Bin counts the sensitivity strip walks by default. Spans the range over which the upward bias
#: is visible: at 2 bins it is negligible and at 50 it dominates a few-hundred-item dataset.
DEFAULT_SENSITIVITY_BINS = (2, 5, 10, 20, 50)

#: Bins holding fewer than this many items are named in the notes. Five is the usual floor for
#: trusting a normal approximation to a mean, and it is the point below which a bin's gap is
#: mostly the noise the floor is measuring.
SPARSE_BIN = 5

#: ``E|Z|`` for ``Z ~ N(0, 1)``. The whole content of the null floor.
_MEAN_ABS_NORMAL = math.sqrt(2.0 / math.pi)

#: Bisection tolerance when inverting the folded-normal mean, in judge points. Far below the
#: precision at which any calibration number is read, and reached in about 40 halvings.
_INVERSION_TOLERANCE = 1e-12

IntArray = npt.NDArray[np.intp]


def folded_normal_mean(gap: float, standard_error: float) -> float:
    """Return ``E|X|`` for ``X ~ N(gap, standard_error^2)``: what a bin of true gap ``gap`` shows.

    ECE averages ``|gap_b|``, so this is the expectation the estimator actually has in a bin, and
    the whole of its upward bias is ``folded_normal_mean(g, s) - |g|``. Writing
    ``1 - 2 Phi(-x) = erf(x / sqrt(2))`` keeps it inside the standard library:

        ``E|X| = s sqrt(2/pi) exp(-g^2 / 2s^2) + g erf(g / (s sqrt(2)))``

    The bias it describes is **not constant**. At ``g = 0`` it is ``s sqrt(2/pi)``, which is the
    null floor; by ``g = 2s`` it is 0.017 s and by ``g = 3s`` it is 0.0008 s. So the floor is the
    bias only when the judge is calibrated, and subtracting it from a large ECE over-corrects --
    which is why :attr:`CalibrationCurve.excess` is a test statistic and
    :attr:`CalibrationCurve.debiased_ece` is the estimate.

    Args:
        gap: True gap; the function is even in it, so the sign is ignored.
        standard_error: Standard error of the bin's estimated gap. Zero returns ``|gap|``.

    Returns:
        The expected absolute gap.
    """
    g = abs(gap)
    if standard_error <= 0.0:
        return g
    s = standard_error
    return s * _MEAN_ABS_NORMAL * math.exp(-0.5 * (g / s) ** 2) + g * math.erf(
        g / (s * math.sqrt(2.0))
    )


def invert_folded_normal(observed: float, standard_error: float) -> float:
    """Return the true gap whose expected absolute value is ``observed``.

    :func:`folded_normal_mean` is strictly increasing in ``|g|`` from ``s sqrt(2/pi)`` at zero and
    asymptotic to ``|g|`` from above, so the inverse exists and is unique for
    ``observed > s sqrt(2/pi)`` and the answer is strictly below ``observed``. Below that
    threshold the observed gap is smaller than a calibrated bin's own expected gap, and the
    inversion returns 0: the moment equation has no non-negative solution, and pretending
    otherwise would invent a gap out of the fact that this bin was quieter than noise.

    A method-of-moments inversion on one observation per bin, not a maximum-likelihood estimate
    and not unbiased -- ``E[m^-1(X)] != m^-1(E[X])``. It removes the estimator's leading
    distortion and it is honest about which direction it errs in: it is exact where the bias is
    largest (near zero) and a no-op where the bias has already vanished.

    Args:
        observed: The bin's observed absolute gap.
        standard_error: Standard error of that gap.

    Returns:
        The bias-corrected absolute gap, in ``[0, observed]``.
    """
    target = abs(observed)
    if standard_error <= 0.0 or target <= folded_normal_mean(0.0, standard_error):
        return 0.0 if standard_error > 0.0 else target
    lo, hi = 0.0, target
    while hi - lo > _INVERSION_TOLERANCE:
        mid = 0.5 * (lo + hi)
        if folded_normal_mean(mid, standard_error) < target:
            lo = mid
        else:
            hi = mid
    return lo


class BinScheme(StrEnum):
    """How the judge's score range is cut into bins.

    Attributes:
        EQUAL_WIDTH: Equal intervals spanning the **declared** judge scale. Bins may be empty,
            and on a typical LLM judge -- which uses the top third of its scale and almost never
            the bottom -- most of them are. Empty bins carry zero weight in ECE, so an equal-width
            ECE on a bunched score distribution is an average over the few bins that exist.
        EQUAL_MASS: Bins holding as close to equal counts as the ties permit. Tie groups are
            never split: every item scoring 8 lands in the same bin as every other item scoring
            8, because a partition that separated them would report two different calibration
            targets for one judge output. On a discrete scale this makes exactly-equal masses
            usually impossible, and it caps the number of bins at the number of distinct scores.
    """

    EQUAL_WIDTH = "equal_width"
    EQUAL_MASS = "equal_mass"


@dataclass(frozen=True, slots=True)
class ScaleMap:
    """The affine map from the human label scale onto the judge's score scale.

    Calibration compares two numbers that are frequently not on the same scale -- a judge
    emitting 1-10 against human labels collected on 1-5. Everything downstream is computed in
    **judge units**, so the map is applied to the human labels once, here, and
    :meth:`describe` prints it next to every result. ``DESIGN.md`` section 8 requires the mapping
    to be visible for exactly this reason: it is an assumption, it is arguable, and a report that
    hides it is asserting that a human 4/5 and a judge 8/10 mean the same thing without saying so.

    The judge range is required rather than inferred from the observed scores, because
    equal-width bins span it: a judge that never scored below 6 would otherwise be given bins
    over 6-10 and a diagram claiming its scale is 6-10.

    Attributes:
        human_low: Bottom of the human label scale.
        human_high: Top of the human label scale.
        judge_low: Bottom of the judge score scale.
        judge_high: Top of the judge score scale.
    """

    human_low: float
    human_high: float
    judge_low: float
    judge_high: float

    def __post_init__(self) -> None:
        """Reject degenerate scales, which would make the map undefined or constant."""
        if not self.human_high > self.human_low:
            raise DataError(
                f"the human scale must have positive width; got [{self.human_low}, "
                f"{self.human_high}]"
            )
        if not self.judge_high > self.judge_low:
            raise DataError(
                f"the judge scale must have positive width; got [{self.judge_low}, "
                f"{self.judge_high}]"
            )

    @classmethod
    def identity(cls, low: float, high: float) -> ScaleMap:
        """Return the map for labels already recorded on the judge's own scale.

        Args:
            low: Bottom of the shared scale.
            high: Top of the shared scale.

        Returns:
            The identity map over ``[low, high]``.
        """
        return cls(human_low=low, human_high=high, judge_low=low, judge_high=high)

    @property
    def is_identity(self) -> bool:
        """Whether the two scales coincide, so the map leaves labels unchanged."""
        return self.human_low == self.judge_low and self.human_high == self.judge_high

    @property
    def judge_span(self) -> float:
        """Width of the judge scale, the unit in which every gap in this module is measured."""
        return self.judge_high - self.judge_low

    def to_judge(self, labels: FloatArray) -> FloatArray:
        """Map human labels onto the judge's scale.

        Args:
            labels: Human labels, on the human scale.

        Returns:
            The same labels in judge units.
        """
        scaled = (np.asarray(labels, dtype=np.float64) - self.human_low) / (
            self.human_high - self.human_low
        )
        return self.judge_low + scaled * self.judge_span

    def describe(self) -> str:
        """Return the mapping in one line, for printing beside every number derived from it."""
        if self.is_identity:
            return (
                f"identity on [{self.judge_low:g}, {self.judge_high:g}] "
                "(labels already on the judge's scale)"
            )
        return (
            f"human [{self.human_low:g}, {self.human_high:g}] -> judge "
            f"[{self.judge_low:g}, {self.judge_high:g}] (affine); "
            f"1 human point = {self.judge_span / (self.human_high - self.human_low):g} "
            "judge points"
        )


@dataclass(frozen=True, slots=True)
class Bin:
    """One bin of a reliability diagram.

    Attributes:
        index: Position of the bin, ascending in judge score.
        low: Bottom of the interval defining membership, in judge units.
        high: Top of the interval. The topmost bin is closed at both ends; every other bin is
            half-open ``[low, high)``.
        n: Items in the bin. Zero is possible under equal-width binning and is reported rather
            than dropped -- an empty bin is a region of the judge's scale about which the data
            say nothing, which is different from a region where it is calibrated.
        judge_mean: Mean judge score of the items in the bin, or ``nan`` if empty.
        target_mean: Mean human label of the items in the bin, in judge units, or ``nan``.
        residual_sd: Sample standard deviation (``ddof=1``) of the per-item residuals
            ``judge - target`` inside the bin, or ``nan`` when the bin holds fewer than two
            items. This is the input to the null floor, not a reported quantity in its own right.
    """

    index: int
    low: float
    high: float
    n: int
    judge_mean: float
    target_mean: float
    residual_sd: float

    @property
    def is_empty(self) -> bool:
        """Whether no item fell in this bin."""
        return self.n == 0

    @property
    def gap(self) -> float:
        """Judge mean minus target mean, in judge units. Positive means the judge is generous."""
        return self.judge_mean - self.target_mean

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serialisable view of the bin."""
        return {
            "index": self.index,
            "low": self.low,
            "high": self.high,
            "n": self.n,
            "judge_mean": self.judge_mean,
            "target_mean": self.target_mean,
            "gap": self.gap,
            "residual_sd": self.residual_sd,
        }


@dataclass(frozen=True, slots=True)
class CalibrationCurve:
    """A reliability diagram, its ECE, and the ECE a perfectly calibrated judge would have scored.

    Attributes:
        bins: The bins, ascending, including empty ones.
        scheme: Which binning produced them.
        n_bins_requested: Bins the caller asked for.
        scale: The human-to-judge map every number here is expressed through.
        n_items: Items entering the curve.
        n_distinct: Distinct judge scores observed. Under equal-mass binning this caps the
            number of bins, since tie groups are never split.
    """

    bins: tuple[Bin, ...]
    scheme: BinScheme
    n_bins_requested: int
    scale: ScaleMap
    n_items: int
    n_distinct: int

    @property
    def n_bins_used(self) -> int:
        """Bins actually produced, which under equal-mass binning may be fewer than requested."""
        return len(self.bins)

    @property
    def n_occupied(self) -> int:
        """Bins holding at least one item; only these contribute to ECE."""
        return sum(1 for b in self.bins if not b.is_empty)

    @property
    def weights(self) -> FloatArray:
        """Count weights ``n_b / n``, one per bin, summing to one."""
        return np.array([b.n / self.n_items for b in self.bins], dtype=np.float64)

    @property
    def ece(self) -> float:
        """Expected calibration error: the count-weighted mean absolute bin gap, in judge units.

        Adapted from Naeini et al. (2015) and Guo et al. (2017), whose ECE compares a
        classifier's confidence with its accuracy: the same estimator shape on a different
        statistic, so their published values are not comparable. Empty bins contribute nothing,
        having weight zero. This is a **biased** estimator, biased upward, and it must be read
        against :attr:`null_floor`.
        """
        return float(sum(b.n * abs(b.gap) for b in self.bins if b.n) / self.n_items)

    @property
    def signed_bias(self) -> float:
        """Count-weighted mean signed gap: the offset a recentring would remove.

        This is ``mean(judge) - mean(target)`` over the items, **for any binning at all**. The
        bin weight is ``n_b / n`` and the bin gap is the mean residual inside the bin, so the
        weighted sum telescopes into the mean residual over all items and the partition cancels.
        The property test pins that across both schemes and every bin count, and it is the reason
        this number, unlike ECE, can be quoted without naming a binning.
        """
        return float(sum(b.n * b.gap for b in self.bins if b.n) / self.n_items)

    @property
    def max_gap(self) -> float:
        """Largest absolute bin gap over occupied bins -- the worst region of the scale.

        Maximum calibration error, in the terminology of Naeini et al. (2015). It is far noisier
        than ECE, since it is an extremum over bins, and on sparse bins it is mostly noise; the
        notes say so when any occupied bin is sparse.
        """
        gaps = [abs(b.gap) for b in self.bins if b.n]
        return max(gaps) if gaps else float("nan")

    @property
    def ece_normalised(self) -> float:
        """ECE as a fraction of the judge's scale span, so scales can be compared."""
        return self.ece / self.scale.judge_span

    @property
    def pooled_residual_sd(self) -> float:
        """Within-bin residual SD pooled across bins, used where a bin is too small for its own.

        Pooling is the usual ``sqrt(sum (n_b - 1) s_b^2 / sum (n_b - 1))``. It is a fallback, not
        the default: a bin's own spread is the right input to its own gap's variance, and pooling
        assumes a homoscedasticity the data may not have.
        """
        num = 0.0
        den = 0
        for b in self.bins:
            if b.n >= 2 and np.isfinite(b.residual_sd):
                num += (b.n - 1) * b.residual_sd**2
                den += b.n - 1
        return math.sqrt(num / den) if den else float("nan")

    @property
    def standard_errors(self) -> FloatArray:
        """Standard error of each bin's gap, ``sigma_b / sqrt(n_b)``; ``nan`` where unavailable.

        Bins holding a single item borrow :attr:`pooled_residual_sd`, which the notes disclose.
        Empty bins get ``nan`` and are skipped everywhere downstream.
        """
        pooled = self.pooled_residual_sd
        out = np.full(self.n_bins_used, np.nan, dtype=np.float64)
        for b in self.bins:
            if b.n == 0:
                continue
            sd = b.residual_sd if b.n >= 2 and np.isfinite(b.residual_sd) else pooled
            out[b.index] = sd / math.sqrt(b.n)
        return out

    @property
    def null_floor(self) -> float:
        """The ECE a *perfectly calibrated* judge would score on this many items in these bins.

        Under the null that ``E[target | judge] = judge``, the gap of bin ``b`` is the mean of
        ``n_b`` residuals with mean zero and standard deviation ``sigma_b``, hence approximately
        ``N(0, sigma_b^2 / n_b)``, hence ``E|gap_b| = sqrt(2/pi) sigma_b / sqrt(n_b)``. Weighting
        by ``n_b / n`` and summing gives the floor.

        This is a **null reference, not a bias correction**. The estimator's bias is
        ``folded_normal_mean(g_b, s_b) - |g_b|``, which equals the floor's summand only at
        ``g_b = 0`` and falls to under 2% of ``s_b`` by ``g_b = 2 s_b``. Subtracting the floor
        from a large ECE therefore over-subtracts; that is :attr:`excess`, and it is deliberately
        the conservative direction. :attr:`debiased_ece` is the estimate.

        Returns ``nan`` when no bin holds two items, which is the honest answer: with no
        replication anywhere there is nothing from which to estimate the noise.
        """
        errors = self.standard_errors
        total = 0.0
        for b in self.bins:
            if b.n == 0:
                continue
            if not np.isfinite(errors[b.index]):
                return float("nan")
            total += b.n * _MEAN_ABS_NORMAL * errors[b.index]
        return total / self.n_items

    @property
    def excess(self) -> float:
        """``ece - null_floor``: how far the ECE exceeds what perfect calibration would score.

        A **test statistic against the null of perfect calibration**, not an estimate of the true
        ECE. It subtracts the largest bias the estimator can have, which is the bias it does have
        only when there is nothing to detect, so it understates real miscalibration -- the
        conservative direction for a tool whose job is to stop people overclaiming. An excess at
        or below zero means these data have not demonstrated miscalibration at all. For the size
        of the miscalibration, read :attr:`debiased_ece`, which the sandwich
        ``excess <= debiased_ece <= ece`` always brackets.
        """
        return self.ece - self.null_floor

    @property
    def debiased_gaps(self) -> FloatArray:
        """Per-bin gaps with the estimator's upward distortion inverted out; ``nan`` if empty.

        Signed, so the sign of the observed gap survives; the correction acts on the magnitude.
        """
        errors = self.standard_errors
        out = np.full(self.n_bins_used, np.nan, dtype=np.float64)
        for b in self.bins:
            if b.n == 0 or not np.isfinite(errors[b.index]):
                continue
            out[b.index] = math.copysign(invert_folded_normal(b.gap, float(errors[b.index])), b.gap)
        return out

    @property
    def debiased_ece(self) -> float:
        """ECE with the estimator's upward bias inverted out bin by bin.

        For each occupied bin, solve ``folded_normal_mean(g, s_b) = |observed gap|`` for ``g``
        (:func:`invert_folded_normal`) and recombine with the same count weights. Unlike
        :attr:`excess`, the amount subtracted from each bin adapts to how large that bin's gap is
        relative to its own noise: a bin whose gap is three standard errors keeps essentially all
        of it, and a bin quieter than noise contributes zero.

        Always inside ``[excess, ece]``, because the per-bin correction is at most the floor's
        summand and at least nothing. It is a moment inversion on one observation per bin, so it
        is not itself unbiased; it is a substantially better point estimate than either endpoint
        of that sandwich, and the sandwich is what should be reported.
        """
        errors = self.standard_errors
        gaps = self.debiased_gaps
        total = 0.0
        for b in self.bins:
            if b.n == 0:
                continue
            if not np.isfinite(errors[b.index]):
                return float("nan")
            total += b.n * abs(gaps[b.index])
        return total / self.n_items

    @property
    def offset_residual_ece(self) -> float:
        """ECE left after subtracting the signed bias from every bin's gap.

        ``sum_b n_b |gap_b - signed_bias| / n``: what a constant correction of the judge would
        leave. Small against :attr:`ece` means the miscalibration is an offset; comparable to it
        means the gaps vary across the scale (a slope, or worse), whatever their common sign.
        """
        if self.n_items == 0:
            return float("nan")
        bias = self.signed_bias
        return sum(b.n * abs(b.gap - bias) for b in self.bins if b.n > 0) / self.n_items

    @property
    def sparse_bins(self) -> tuple[int, ...]:
        """Indices of occupied bins holding fewer than :data:`SPARSE_BIN` items."""
        return tuple(b.index for b in self.bins if 0 < b.n < SPARSE_BIN)

    @property
    def notes(self) -> tuple[str, ...]:
        """Every caveat that applies to this curve, in the order they should be read."""
        notes: list[str] = []
        empty = self.n_bins_used - self.n_occupied
        if empty:
            notes.append(
                f"{empty} of {self.n_bins_used} bins are empty, so this ECE averages over the "
                f"{self.n_occupied} occupied one(s); the judge's scale is not covered"
            )
        if self.n_bins_used < self.n_bins_requested:
            notes.append(
                f"{self.n_bins_requested} bins were requested but the judge produced only "
                f"{self.n_distinct} distinct score(s), and tie groups are never split, so "
                f"{self.n_bins_used} bins were used"
            )
        sparse = self.sparse_bins
        if sparse:
            notes.append(
                f"bin(s) {', '.join(str(i) for i in sparse)} hold fewer than {SPARSE_BIN} items; "
                "their gaps are largely sampling noise, which is what the null floor prices"
            )
        if any(b.n == 1 for b in self.bins):
            notes.append(
                "at least one bin holds a single item, so the null floor used the pooled "
                "within-bin residual SD there rather than that bin's own"
            )
        floor, ece = self.null_floor, self.ece
        if not np.isfinite(floor):
            notes.append(
                "the null floor is undefined: no bin holds two items, so there is no "
                "within-bin variation from which to estimate what a calibrated judge would score"
            )
        elif ece <= floor:
            notes.append(
                f"ECE {ece:.4f} is at or below the {floor:.4f} a perfectly calibrated judge "
                "would score at this sample size and binning; these data do not demonstrate "
                "miscalibration"
            )
        elif floor > 0.5 * ece:
            notes.append(
                f"the finite-sample floor is more than half the ECE ({floor:.4f} of {ece:.4f}), "
                f"so most of what is reported is the estimator; the miscalibration is somewhere "
                f"in [{self.excess:+.4f}, {ece:.4f}], estimated at {self.debiased_ece:.4f}"
            )
        # Fires only where miscalibration is actually being claimed (excess clear of the floor)
        # and the correction puts back over half of what the floor took out.
        restored = self.debiased_ece - self.excess
        if np.isfinite(floor) and floor > 0.0 and self.excess > floor and restored > 0.5 * floor:
            notes.append(
                f"the floor over-subtracts here: it removed {floor:.4f} on the assumption of no "
                f"real gaps, but these gaps are large against their own standard errors, so "
                f"{restored:.4f} of that is put back and the estimate is "
                f"{self.debiased_ece:.4f}, not the excess {self.excess:.4f}"
            )
        # An offset reading only where miscalibration is being claimed, and judged by what
        # subtracting the offset actually leaves -- not by |bias| / ECE, which only tests whether
        # the gaps share a sign (a pure slope passes that).
        residual = self.offset_residual_ece
        if np.isfinite(floor) and ece > floor and ece > 0 and np.isfinite(residual):
            if residual <= 0.25 * ece:
                notes.append(
                    "the miscalibration is mostly a uniform offset: subtracting the signed bias "
                    f"{self.signed_bias:+.4f} from every bin leaves ECE {residual:.4f} of "
                    f"{ece:.4f}"
                )
            elif abs(self.signed_bias) > 0.75 * ece:
                notes.append(
                    f"the gaps share a sign (signed bias {self.signed_bias:+.4f} against ECE "
                    f"{ece:.4f}) but are not uniform: subtracting the offset from every bin "
                    f"leaves ECE {residual:.4f}, so a constant correction would not fix it"
                )
        return tuple(notes)

    def summary(self) -> str:
        """Return a multi-line summary that never quotes an ECE without its floor."""
        floor = self.null_floor
        head = (
            f"calibration, {self.scheme.value} binning: {self.n_bins_used} bin(s) "
            f"({self.n_occupied} occupied) over {self.n_items} item(s)\n"
            f"  scale: {self.scale.describe()}"
        )
        # An undefined floor is said in words rather than rendered as ``nan``: a reader skimming
        # for a number will read ``nan`` as a bug in the tool instead of as a fact about the data.
        against = (
            f"\n  against a null floor of {floor:.4f}: excess {self.excess:+.4f} (conservative), "
            f"debiased {self.debiased_ece:.4f} (estimate)"
            if np.isfinite(floor)
            else "\n  null floor undefined, so this ECE has nothing to be read against"
        )
        body = (
            f"\n  ECE {self.ece:.4f} judge points ({self.ece_normalised:.4f} of scale)"
            f"{against}\n"
            f"  signed bias {self.signed_bias:+.4f} (binning-free), "
            f"worst bin gap {self.max_gap:.4f}"
        )
        rows = "".join(
            f"\n  [{b.low:6.3g},{b.high:6.3g}] n={b.n:<5d} "
            + (
                "empty"
                if b.is_empty
                else f"judge {b.judge_mean:7.4f}  human {b.target_mean:7.4f}  gap {b.gap:+7.4f}"
            )
            for b in self.bins
        )
        tail = "".join(f"\n  note: {n}" for n in self.notes)
        return f"{head}{body}{rows}{tail}"

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serialisable view, for the machine-readable half of a report."""
        return {
            "scheme": self.scheme.value,
            "n_bins_requested": self.n_bins_requested,
            "n_bins_used": self.n_bins_used,
            "n_occupied": self.n_occupied,
            "n_items": self.n_items,
            "n_distinct": self.n_distinct,
            "scale": {
                "human_low": self.scale.human_low,
                "human_high": self.scale.human_high,
                "judge_low": self.scale.judge_low,
                "judge_high": self.scale.judge_high,
                "description": self.scale.describe(),
            },
            "ece": self.ece,
            "ece_normalised": self.ece_normalised,
            "null_floor": self.null_floor,
            "excess": self.excess,
            "debiased_ece": self.debiased_ece,
            "signed_bias": self.signed_bias,
            "max_gap": self.max_gap,
            "bins": [b.to_dict() for b in self.bins],
            "notes": list(self.notes),
        }


def _as_pairs(
    judge_scores: Sequence[float] | FloatArray,
    human_labels: Sequence[float] | FloatArray,
    scale: ScaleMap,
) -> tuple[FloatArray, FloatArray]:
    """Validate the inputs and return the judge scores with the human labels in judge units.

    Args:
        judge_scores: One score per item, on the judge scale.
        human_labels: One label per item, on the human scale. Where several humans rated an
            item, this is their mean: the calibration target is the *expected* human label, and
            the bin gap's variance is driven by variation between items, not within them.
        scale: The map, which also declares both scales and so defines what is out of range.

    Returns:
        ``(judge, target)`` as float arrays of equal length, the target in judge units.

    Raises:
        DataError: If the lengths differ, either is empty, either holds a non-finite value, or a
            value falls outside its declared scale.
    """
    judge = np.asarray(judge_scores, dtype=np.float64).ravel()
    human = np.asarray(human_labels, dtype=np.float64).ravel()
    if judge.size != human.size:
        raise DataError(
            f"judge scores and human labels must pair up; got {judge.size} and {human.size}"
        )
    if judge.size == 0:
        raise DataError("calibration needs at least one item")
    if not np.isfinite(judge).all() or not np.isfinite(human).all():
        raise DataError("judge scores and human labels must all be finite")
    if judge.min() < scale.judge_low or judge.max() > scale.judge_high:
        raise DataError(
            f"judge scores must lie in [{scale.judge_low:g}, {scale.judge_high:g}]; observed "
            f"[{judge.min():g}, {judge.max():g}]"
        )
    if human.min() < scale.human_low or human.max() > scale.human_high:
        raise DataError(
            f"human labels must lie in [{scale.human_low:g}, {scale.human_high:g}]; observed "
            f"[{human.min():g}, {human.max():g}]"
        )
    return judge, scale.to_judge(human)


def equal_width_edges(scale: ScaleMap, n_bins: int) -> FloatArray:
    """Return ``n_bins + 1`` edges cutting the **declared** judge scale into equal intervals.

    The declared scale, not the observed range: a judge that only ever scored 7-9 has not
    redefined its scale, and binning over 7-9 would hide that two thirds of its range is unused.

    Args:
        scale: Declares the judge range.
        n_bins: Number of intervals.

    Returns:
        Ascending edges, ``edges[0] = judge_low`` and ``edges[-1] = judge_high``.

    Raises:
        DataError: If ``n_bins`` is not positive.
    """
    if n_bins < 1:
        raise DataError("n_bins must be at least 1")
    return np.linspace(scale.judge_low, scale.judge_high, n_bins + 1, dtype=np.float64)


def _equal_mass_group_bins(counts: IntArray, n_bins: int) -> IntArray:
    """Assign whole tie groups to bins, balancing counts as far as the ties allow.

    Walks the groups in ascending score order, closing the current bin once it holds at least
    ``ceil(remaining items / remaining bins)`` -- a target recomputed after every close, so that
    a bin forced oversized by a large tie group is compensated by the ones after it rather than
    pushing all the imbalance to the end.

    Two guards keep every bin non-empty, and **both** are needed. A bin is never closed on the
    target alone if that would leave fewer groups than bins still to fill; and a bin is
    force-closed, target met or not, the moment the groups left exactly equal the bins left to
    open. Shipping only the first is a bug this module had: on five tie groups of 75, 71, 87, 78
    and 89 items the first group falls short of the target of 80, so no bin ever closes on the
    target, and refusing to close on the guard alone put all 400 items in one bin -- an
    equal-mass request that silently returned no binning at all. Combined with the caller capping
    ``n_bins`` at the number of groups, the pair makes the assignment surjective onto
    ``0..n_bins-1``.

    Args:
        counts: Item count per tie group, in ascending score order.
        n_bins: Bins to produce; must not exceed ``len(counts)``.

    Returns:
        The bin index of each group, non-decreasing.
    """
    total = int(counts.sum())
    remaining_items = total
    remaining_bins = n_bins
    current = 0
    bin_index = 0
    out = np.empty(counts.size, dtype=np.intp)
    for i, count in enumerate(counts):
        out[i] = bin_index
        current += int(count)
        groups_left = counts.size - (i + 1)
        target = -(-remaining_items // remaining_bins)  # ceil
        met = current >= target and groups_left >= remaining_bins - 1
        forced = groups_left <= remaining_bins - 1
        if remaining_bins > 1 and (met or forced):
            remaining_items -= current
            remaining_bins -= 1
            current = 0
            bin_index += 1
    return out


def _assign(
    judge: FloatArray, scheme: BinScheme, n_bins: int, scale: ScaleMap
) -> tuple[IntArray, FloatArray]:
    """Return the bin index of every item and the edges of the bins produced.

    Args:
        judge: Judge scores, validated to lie within the declared scale.
        scheme: Which binning.
        n_bins: Bins requested.
        scale: Declares the judge range.

    Returns:
        ``(bin_of_item, edges)`` where ``edges`` has one more entry than the bins produced. Under
        equal-mass binning, interior edges are the midpoints between the largest score of one bin
        and the smallest of the next -- the plotting-friendly rendering of a rule that is really
        stated over tie groups.

    Raises:
        DataError: If ``n_bins`` is not positive.
    """
    if n_bins < 1:
        raise DataError("n_bins must be at least 1")
    if scheme is BinScheme.EQUAL_WIDTH:
        edges = equal_width_edges(scale, n_bins)
        raw = np.searchsorted(edges, judge, side="right") - 1
        return np.clip(raw, 0, n_bins - 1).astype(np.intp), edges

    values, inverse, counts = np.unique(judge, return_inverse=True, return_counts=True)
    used = min(n_bins, values.size)
    group_bin = _equal_mass_group_bins(counts.astype(np.intp), used)
    bin_of_item = group_bin[inverse.ravel()]
    interior = [
        0.5 * (values[i] + values[i + 1])
        for i in range(values.size - 1)
        if group_bin[i] != group_bin[i + 1]
    ]
    edges = np.array([scale.judge_low, *interior, scale.judge_high], dtype=np.float64)
    return bin_of_item, edges


def _bin_stats(
    judge: FloatArray, target: FloatArray, bin_of_item: IntArray, n_bins: int
) -> tuple[FloatArray, FloatArray, FloatArray, IntArray]:
    """Return per-bin ``(judge mean, target mean, residual sd, count)``, ``nan`` where undefined.

    Args:
        judge: Judge scores.
        target: Human labels in judge units.
        bin_of_item: Bin index per item.
        n_bins: Number of bins.

    Returns:
        Four arrays of length ``n_bins``.
    """
    counts = np.bincount(bin_of_item, minlength=n_bins).astype(np.intp)
    safe = np.where(counts > 0, counts, 1)
    judge_sum = np.bincount(bin_of_item, weights=judge, minlength=n_bins)
    target_sum = np.bincount(bin_of_item, weights=target, minlength=n_bins)
    judge_mean = np.where(counts > 0, judge_sum / safe, np.nan)
    target_mean = np.where(counts > 0, target_sum / safe, np.nan)

    residual = judge - target
    resid_sum = np.bincount(bin_of_item, weights=residual, minlength=n_bins)
    resid_sq = np.bincount(bin_of_item, weights=residual**2, minlength=n_bins)
    # Sum of squared deviations about the bin mean, then ddof=1. Clipped at zero because
    # catastrophic cancellation can make an exactly-constant bin land at -1e-16.
    ss = np.maximum(resid_sq - resid_sum**2 / safe, 0.0)
    sd = np.where(counts >= 2, np.sqrt(ss / np.maximum(counts - 1, 1)), np.nan)
    return judge_mean, target_mean, sd, counts


def reliability_curve(
    judge_scores: Sequence[float] | FloatArray,
    human_labels: Sequence[float] | FloatArray,
    *,
    scale: ScaleMap,
    bins: int = DEFAULT_BINS,
    scheme: BinScheme | str = BinScheme.EQUAL_WIDTH,
) -> CalibrationCurve:
    """Build a reliability diagram with its ECE, signed bias and finite-sample floor.

    Args:
        judge_scores: One judge score per item, on the judge scale.
        human_labels: One human label per item, on the human scale; the mean where several
            humans rated the item.
        scale: The human-to-judge map, which also declares both scales.
        bins: Bins requested. Under equal-mass binning fewer may be produced.
        scheme: :class:`BinScheme` or its string value.

    Returns:
        The curve.

    Raises:
        DataError: If the inputs do not pair up, hold non-finite or out-of-range values, or
            ``bins`` is not positive.
    """
    chosen = BinScheme(scheme)
    judge, target = _as_pairs(judge_scores, human_labels, scale)
    bin_of_item, edges = _assign(judge, chosen, bins, scale)
    n_used = edges.size - 1
    judge_mean, target_mean, sd, counts = _bin_stats(judge, target, bin_of_item, n_used)
    return CalibrationCurve(
        bins=tuple(
            Bin(
                index=i,
                low=float(edges[i]),
                high=float(edges[i + 1]),
                n=int(counts[i]),
                judge_mean=float(judge_mean[i]),
                target_mean=float(target_mean[i]),
                residual_sd=float(sd[i]),
            )
            for i in range(n_used)
        ),
        scheme=chosen,
        n_bins_requested=bins,
        scale=scale,
        n_items=int(judge.size),
        n_distinct=int(np.unique(judge).size),
    )


def _ece_of(
    judge: FloatArray, target: FloatArray, scheme: BinScheme, n_bins: int, scale: ScaleMap
) -> float:
    """Return the ECE alone, skipping the dataclasses. The bootstrap's inner loop.

    Args:
        judge: Judge scores.
        target: Human labels in judge units.
        scheme: Which binning.
        n_bins: Bins requested.
        scale: Declares the judge range.

    Returns:
        The count-weighted mean absolute bin gap.
    """
    bin_of_item, edges = _assign(judge, scheme, n_bins, scale)
    n_used = edges.size - 1
    judge_mean, target_mean, _, counts = _bin_stats(judge, target, bin_of_item, n_used)
    occupied = counts > 0
    gaps = np.abs(judge_mean[occupied] - target_mean[occupied])
    return float((counts[occupied] * gaps).sum() / judge.size)


def ece_interval(
    judge_scores: Sequence[float] | FloatArray,
    human_labels: Sequence[float] | FloatArray,
    *,
    scale: ScaleMap,
    bins: int = DEFAULT_BINS,
    scheme: BinScheme | str = BinScheme.EQUAL_WIDTH,
    n_resamples: int = DEFAULT_RESAMPLES,
    confidence: float = DEFAULT_CONFIDENCE,
    seed: int = DEFAULT_SEED,
    thresholds: Sequence[float] | None = None,
) -> BootstrapResult:
    """Bootstrap the ECE by resampling items, rebuilding the bins on every resample.

    The bins are **not** held fixed. Where the bin boundaries fall is a function of the data
    under equal-mass binning, and freezing them would report the variability of the gaps while
    pretending the partition was known in advance. Under equal-width binning the edges are fixed
    by the declared scale anyway, so recomputing costs nothing and the two schemes stay
    comparable.

    The interval does **not** correct the upward bias -- it is an interval for the biased
    estimand, which is what the point estimate also is. The default left tail is reported at the
    observed :attr:`CalibrationCurve.null_floor`, so the result carries ``P(ECE < floor)``: the
    bootstrap mass at or below what a perfectly calibrated judge would have scored.

    Args:
        judge_scores: One judge score per item.
        human_labels: One human label per item.
        scale: The human-to-judge map.
        bins: Bins requested.
        scheme: :class:`BinScheme` or its string value.
        n_resamples: Number of resamples, ``B``.
        confidence: Nominal coverage of the percentile interval.
        seed: Seed for the resampling generator, recorded in the result.
        thresholds: Values at which to report left-tail mass. ``None`` uses the observed null
            floor when it is finite, and no threshold when it is not.

    Returns:
        The observed ECE, its percentile interval and every replicate.

    Raises:
        DataError: If the inputs are invalid or ``n_resamples`` is not positive.
    """
    chosen = BinScheme(scheme)
    judge, target = _as_pairs(judge_scores, human_labels, scale)
    if n_resamples < 1:
        raise DataError("n_resamples must be at least 1")

    if thresholds is None:
        floor = reliability_curve(
            judge_scores, human_labels, scale=scale, bins=bins, scheme=chosen
        ).null_floor
        thresholds = (floor,) if np.isfinite(floor) else ()

    n = judge.size
    rng = np.random.default_rng(seed)
    replicates = np.empty(n_resamples, dtype=np.float64)
    for i in range(n_resamples):
        draw = rng.integers(0, n, size=n)
        replicates[i] = _ece_of(judge[draw], target[draw], chosen, bins, scale)

    return result_from_replicates(
        _ece_of(judge, target, chosen, bins, scale),
        replicates,
        confidence=confidence,
        n_units=int(n),
        seed=seed,
        thresholds=thresholds,
    )


@dataclass(frozen=True, slots=True)
class SensitivityRow:
    """One bin count, and what the ECE and its floor did there.

    Attributes:
        n_bins_requested: Bins asked for.
        n_bins_used: Bins produced.
        n_occupied: Bins holding at least one item.
        ece: The estimator at this bin count.
        null_floor: What a perfectly calibrated judge would have scored at this bin count.
        excess: ``ece - null_floor``.
    """

    n_bins_requested: int
    n_bins_used: int
    n_occupied: int
    ece: float
    null_floor: float
    excess: float

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serialisable view of the row."""
        return {
            "n_bins_requested": self.n_bins_requested,
            "n_bins_used": self.n_bins_used,
            "n_occupied": self.n_occupied,
            "ece": self.ece,
            "null_floor": self.null_floor,
            "excess": self.excess,
        }


@dataclass(frozen=True, slots=True)
class BinSensitivity:
    """ECE as a function of bin count -- the strip ``DESIGN.md`` section 8 requires beside it.

    ECE at a single bin count is not a result, because the estimator's upward bias grows with the
    bin count: more bins means fewer items per bin means noisier bin means means more of
    ``E|noise|`` surviving the absolute value. A strip in which the ECE roughly triples from 2
    bins to 50 while the excess stays flat is a judge whose apparent miscalibration is entirely
    the estimator; one in which the excess also grows is a judge miscalibrated in a way that
    coarse bins were averaging away.

    Attributes:
        rows: One row per requested bin count, in the order requested.
        scheme: Which binning the strip walked.
    """

    rows: tuple[SensitivityRow, ...]
    scheme: BinScheme

    @property
    def ece_range(self) -> tuple[float, float]:
        """Smallest and largest ECE over the strip."""
        values = [r.ece for r in self.rows]
        return (min(values), max(values))

    @property
    def excess_range(self) -> tuple[float, float]:
        """Smallest and largest excess over the strip, ignoring undefined floors."""
        values = [r.excess for r in self.rows if np.isfinite(r.excess)]
        return (min(values), max(values)) if values else (float("nan"), float("nan"))

    @property
    def rows_without_a_floor(self) -> tuple[int, ...]:
        """Bin counts at which no bin held two items, so the floor could not be estimated."""
        return tuple(r.n_bins_requested for r in self.rows if not np.isfinite(r.null_floor))

    def summary(self) -> str:
        """Return the strip as a small table, with the spread of each column underneath.

        An undefined floor prints as ``--`` with a line saying why, rather than as ``nan``. Fine
        binning on few items is exactly where every bin holds one item and the floor stops
        existing, so this is the common case in a strip rather than an exotic one.
        """
        head = (
            f"ECE vs bin count ({self.scheme.value}):\n"
            f"  {'bins':>6} {'used':>6} {'occ':>5} {'ECE':>10} {'floor':>10} {'excess':>10}"
        )
        rows = "".join(
            f"\n  {r.n_bins_requested:>6d} {r.n_bins_used:>6d} {r.n_occupied:>5d} "
            f"{r.ece:>10.4f} "
            + (
                f"{r.null_floor:>10.4f} {r.excess:>+10.4f}"
                if np.isfinite(r.null_floor)
                else f"{'--':>10} {'--':>10}"
            )
            for r in self.rows
        )
        lo_e, hi_e = self.ece_range
        lo_x, hi_x = self.excess_range
        tail = f"\n  ECE spans {lo_e:.4f} to {hi_e:.4f} across the strip"
        tail += (
            f"; excess spans {lo_x:+.4f} to {hi_x:+.4f}"
            if np.isfinite(lo_x)
            else "; no row had a floor, so no excess exists anywhere on it"
        )
        missing = self.rows_without_a_floor
        if missing and np.isfinite(lo_x):
            tail += (
                f"\n  no floor at {', '.join(str(b) for b in missing)} bin(s): every bin there "
                "held a single item, leaving nothing to estimate the noise from"
            )
        return f"{head}{rows}{tail}"

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serialisable view of the strip."""
        return {
            "scheme": self.scheme.value,
            "rows": [r.to_dict() for r in self.rows],
            "ece_range": list(self.ece_range),
            "excess_range": list(self.excess_range),
        }


def bin_sensitivity(
    judge_scores: Sequence[float] | FloatArray,
    human_labels: Sequence[float] | FloatArray,
    *,
    scale: ScaleMap,
    scheme: BinScheme | str = BinScheme.EQUAL_WIDTH,
    bin_counts: Sequence[int] = DEFAULT_SENSITIVITY_BINS,
) -> BinSensitivity:
    """Recompute the ECE and its floor at several bin counts.

    Args:
        judge_scores: One judge score per item.
        human_labels: One human label per item.
        scale: The human-to-judge map.
        scheme: :class:`BinScheme` or its string value.
        bin_counts: Bin counts to walk, reported in the order given.

    Returns:
        The strip.

    Raises:
        DataError: If the inputs are invalid or ``bin_counts`` is empty.
    """
    chosen = BinScheme(scheme)
    if not len(bin_counts):
        raise DataError("bin_sensitivity needs at least one bin count")
    rows = []
    for k in bin_counts:
        curve = reliability_curve(judge_scores, human_labels, scale=scale, bins=k, scheme=chosen)
        rows.append(
            SensitivityRow(
                n_bins_requested=k,
                n_bins_used=curve.n_bins_used,
                n_occupied=curve.n_occupied,
                ece=curve.ece,
                null_floor=curve.null_floor,
                excess=curve.excess,
            )
        )
    return BinSensitivity(rows=tuple(rows), scheme=chosen)
