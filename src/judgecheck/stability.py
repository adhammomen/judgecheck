"""Stability: the same items through the same judge k times, and what self-agreement caps.

Temperature 0 does not imply determinism. Batched inference, non-associative floating-point
reductions and varying kv-cache/batch composition make repeated identical requests differ in
practice, so a stability run is required evidence, not a formality (``DESIGN.md`` section 7).
This module treats the k repeats as raters and scores them with the same Krippendorff's alpha
as everything else -- **alpha_self** -- beside the per-unit dispersion a coefficient averages
away: how many verdicts moved at all, and by how much.

What alpha_self estimates, and the ceiling it implies
-----------------------------------------------------

Under the classical model -- each run is the judge's true score for the unit plus independent
noise, ``x = t + e`` with ``rho = Var(t) / (Var(t) + Var(e))`` -- exchangeable runs are parallel
measurements, and interval-level alpha over them converges to ``rho``, the reliability of a
*single* run. That number caps agreement with any other rater, but **not at alpha_self**, and
the difference is the point of this module's ceiling arithmetic.

Take a second rater ``y`` sharing the judge's true scores (``corr(t_x, t_y) = R``), with its own
reliability ``rho_o``, and normalise ``Var(x) = 1``, ``Var(y) = v``. With equal means,
interval alpha between them converges to ``1 - E[(x-y)^2] / (2 Var_pooled)``, which works out to

    ``alpha(x, y) -> 2 R sqrt(rho rho_o v) / (1 + v)``

``sqrt(v) / (1 + v)`` is maximised at ``v = 1``, so over every such rater

    ``alpha(x, y) <= R sqrt(rho rho_o) <= sqrt(rho rho_o)``

-- the Spearman (1904) disattenuation bound, met with matched variances and a shared notion of
quality. Two special cases anchor it:

* the second rater is another run of the same judge (``R = 1``, ``rho_o = rho``, ``v = 1``):
  alpha is ``rho`` -- alpha_self again, as it must be;
* the second rater is the judge's own true score (``R = 1``, ``rho_o = 1``, ``v = rho``):
  alpha is ``2 rho / (1 + rho)`` -- **above** ``rho`` whenever ``rho < 1``.

So a judge with alpha_self 0.64 does not cap out at 0.64 against careful humans: against a
perfectly reliable rater who shares its notion of quality it tends to 0.78, and the ceiling over
all such raters is 0.80. Self-agreement charges the judge's noise **twice** -- once per run --
where agreement with a reliable partner charges it once. The chain

    ``rho  <=  2 rho / (1 + rho)  <=  sqrt(rho)``

holds for every ``rho`` in ``[0, 1]`` (both inequalities are ``(sqrt(rho) - 1)^2 >= 0`` in
disguise) and is a property test. The practical readings run both ways: a judge whose alpha_self
is 0.36 cannot reach 0.667 with anyone (``sqrt(0.36) = 0.6``), and an observed agreement with
another rater *above* the ceiling is evidence against the model -- correlated errors, e.g. both
raters responding to the same surface features -- rather than a better judge.

Averaging runs buys reliability at a published exchange rate
------------------------------------------------------------

The mean of k runs has reliability ``k rho / (1 + (k - 1) rho)`` -- the Spearman-Brown formula
(Spearman 1910; Brown 1910) -- because averaging shrinks the noise variance by ``k`` and leaves
the true score alone. :func:`spearman_brown` computes it and :func:`runs_needed` inverts it,
which turns a stability run into a design decision: how many samples per item before a
mean-of-k judge clears a target. Averaging integer scores is an interval claim on the scale,
and the report says so where it applies.

Everything here is closed-form algebra plus the package's own alpha and bootstrap; the
asymptotic identities above are verified by simulation in the tests, not taken on faith.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from judgecheck.agreement.alpha import AlphaResult, alpha
from judgecheck.data import DataError, Level, Ratings, Value
from judgecheck.probes.base import clopper_pearson
from judgecheck.resample import (
    DEFAULT_SEED,
    DEFAULT_THRESHOLDS,
    BootstrapResult,
    cluster_bootstrap,
    result_from_replicates,
)

#: Default resamples, matching :func:`judgecheck.resample.alpha_with_interval`.
DEFAULT_RESAMPLES = 10_000

#: Nominal coverage shared by every interval in a stability report.
DEFAULT_CONFIDENCE = 0.95


# ---------------------------------------------------------------------- closed forms


def alpha_vs_true_score(alpha_self: float) -> float:
    """Return the large-sample alpha of one run against the judge's own true score.

    Under the classical model a judge with single-run reliability ``rho``, scored against a
    perfectly reliable rater sharing its notion of quality (the true score itself), shows
    interval alpha ``2 rho / (1 + rho)`` -- derived in the module docstring and verified by
    simulation in the tests. It exceeds ``rho`` whenever ``rho < 1``, which is the direct
    counterexample to reading alpha_self as a ceiling.

    Args:
        alpha_self: The single-run reliability, in ``[0, 1]``.

    Returns:
        ``2 alpha_self / (1 + alpha_self)``.

    Raises:
        DataError: If ``alpha_self`` is outside ``[0, 1]``.
    """
    if not 0.0 <= alpha_self <= 1.0:
        raise DataError(f"alpha_self must lie in [0, 1]; got {alpha_self}")
    return 2.0 * alpha_self / (1.0 + alpha_self)


def agreement_ceiling(alpha_self: float, partner_reliability: float = 1.0) -> float:
    """Return the ceiling on alpha between this judge and an independent rater.

    ``sqrt(alpha_self * partner_reliability)`` -- the Spearman (1904) disattenuation bound,
    reached when the two raters share true scores and have matched variances. Assumes the
    classical model with errors independent between the raters; observed agreement above this
    value is evidence of correlated errors (both raters rewarding the same surface features),
    not of a better judge.

    Args:
        alpha_self: The judge's single-run reliability estimate, at most 1. Non-positive values
            return ``nan``: a reliability is a variance share and cannot be negative, so a
            negative alpha_self estimate is sampling noise or a violated model, and no ceiling
            can honestly be quoted from it.
        partner_reliability: Self-reliability of the other rater, in ``[0, 1]``. Default 1
            (a perfectly reliable partner) gives the weakest -- most generous -- ceiling; 0
            (labels with no reliability above chance) gives a ceiling of 0.

    Returns:
        The ceiling, or ``nan`` when ``alpha_self`` is non-positive or not finite.

    Raises:
        DataError: If ``alpha_self`` exceeds 1 or ``partner_reliability`` is outside ``[0, 1]``.
    """
    if not 0.0 <= partner_reliability <= 1.0:
        raise DataError(f"partner_reliability must lie in [0, 1]; got {partner_reliability}")
    if alpha_self > 1.0:
        raise DataError(f"alpha_self cannot exceed 1; got {alpha_self}")
    if not math.isfinite(alpha_self) or alpha_self <= 0.0:
        return float("nan")
    return math.sqrt(alpha_self * partner_reliability)


def spearman_brown(reliability: float, n_runs: float) -> float:
    """Return the reliability of the mean of ``n_runs`` parallel runs.

    The Spearman-Brown prophecy formula (Spearman 1910; Brown 1910):
    ``k rho / (1 + (k - 1) rho)``. Averaging divides the noise variance by ``k`` and leaves the
    true-score variance alone. At ``k = 1`` it is the identity; as ``k`` grows it tends to 1
    for any positive ``rho``.

    Args:
        reliability: Single-run reliability ``rho``, in ``(0, 1]``.
        n_runs: Number of runs averaged, at least 1. Non-integer values are allowed for
            plotting the curve; a design uses integers.

    Returns:
        The reliability of the mean of ``n_runs`` runs.

    Raises:
        DataError: If ``reliability`` is outside ``(0, 1]`` or ``n_runs`` is below 1.
    """
    if not 0.0 < reliability <= 1.0:
        raise DataError(f"reliability must lie in (0, 1]; got {reliability}")
    if n_runs < 1:
        raise DataError(f"n_runs must be at least 1; got {n_runs}")
    return n_runs * reliability / (1.0 + (n_runs - 1.0) * reliability)


def runs_needed(reliability: float, target: float) -> int:
    """Return the smallest number of runs whose mean reaches a target reliability.

    Inverts :func:`spearman_brown`: ``k = target (1 - rho) / (rho (1 - target))``, rounded up.
    The rounding is then verified against the forward formula rather than trusted, so a
    floating-point wobble at an exact hit (``rho = 0.5``, ``target = 0.8`` needs exactly 4)
    cannot add a run.

    Args:
        reliability: Single-run reliability ``rho``, in ``(0, 1)``. A judge at 1 needs one run;
            a judge at or below 0 cannot be rescued by averaging and raises.
        target: The reliability to reach, in ``(0, 1)``.

    Returns:
        The minimal ``k`` with ``spearman_brown(reliability, k) >= target``.

    Raises:
        DataError: If ``reliability`` or ``target`` is outside its range.
    """
    if not 0.0 < reliability < 1.0:
        raise DataError(
            f"reliability must lie in (0, 1); got {reliability}. At or below zero the runs "
            "share no true score for averaging to recover, and at 1 a single run suffices."
        )
    if not 0.0 < target < 1.0:
        raise DataError(f"target must lie in (0, 1); got {target}")
    if target <= reliability:
        return 1
    k = math.ceil(target * (1.0 - reliability) / (reliability * (1.0 - target)))
    while k > 1 and spearman_brown(reliability, k - 1) >= target:
        k -= 1
    return k


def ceiling_result(
    alpha_self: BootstrapResult, partner_reliability: float = 1.0
) -> BootstrapResult:
    """Map an alpha_self bootstrap through :func:`agreement_ceiling`, replicate by replicate.

    The ceiling is a monotone transform of alpha_self, so its percentile interval is the
    percentile interval of the transformed replicates -- no fresh resampling, and the two
    results describe the same draws. Replicates at or below zero have no defined ceiling and
    are counted in :attr:`~judgecheck.resample.BootstrapResult.n_degenerate` rather than
    clamped: clamping would silently invent a floor of 0 for a quantity that is undefined
    there, and the count is how a reader learns the interval is conditional.

    Args:
        alpha_self: The bootstrap of alpha over the repeated runs, replicates included.
        partner_reliability: Self-reliability of the hypothetical other rater, in ``[0, 1]``.

    Returns:
        The ceiling with its interval, thresholds reported as
        ``P(ceiling < 0.667)`` / ``P(ceiling < 0.8)`` -- the probability that no rater exists
        this judge could reach the conventional agreement bars with.

    Raises:
        DataError: If ``partner_reliability`` is outside ``[0, 1]``.
    """
    if not 0.0 <= partner_reliability <= 1.0:
        raise DataError(f"partner_reliability must lie in [0, 1]; got {partner_reliability}")
    replicates = np.asarray(alpha_self.replicates, dtype=np.float64)
    positive = np.isfinite(replicates) & (replicates > 0.0)
    mapped = np.where(positive, np.sqrt(np.abs(replicates) * partner_reliability), np.nan)
    point = (
        agreement_ceiling(alpha_self.point, partner_reliability)
        if math.isfinite(alpha_self.point) and alpha_self.point <= 1.0
        else float("nan")
    )
    return result_from_replicates(
        point,
        mapped,
        confidence=alpha_self.confidence,
        n_units=alpha_self.n_units,
        seed=alpha_self.seed,
        thresholds=DEFAULT_THRESHOLDS,
    )


# ---------------------------------------------------------------------- data plumbing


def runs_to_ratings(
    runs: Sequence[Sequence[Value | None]],
    *,
    level: Level | str,
    categories: Sequence[str] | None = None,
    unit_ids: Sequence[str] | None = None,
) -> Ratings:
    """Build a :class:`~judgecheck.data.Ratings` treating each run as a rater.

    Args:
        runs: One inner sequence per run, each a complete pass over the same items in the same
            order. ``None`` marks a score that run did not produce (a refusal, a parse
            failure); it becomes an absent observation, never a value.
        level: Measurement level of the judge's scale.
        categories: Declared category set for categorical levels, in canonical order.
        unit_ids: Identifiers for the items, one per column. Defaults to ``u000``-style ids.

    Returns:
        The dataset, with raters named ``run00``, ``run01``, ... zero-padded so lexicographic
        order is run order.

    Raises:
        DataError: If fewer than two runs are supplied, the runs differ in length, there are no
            items, unit ids are duplicated or mismatched in count, or every score is ``None``.
    """
    passes = [list(run) for run in runs]
    if len(passes) < 2:
        raise DataError(
            f"stability needs at least two runs; got {len(passes)}. One run of a judge "
            "contains no information about whether a second would agree with it."
        )
    n_units = len(passes[0])
    if any(len(run) != n_units for run in passes):
        raise DataError(
            f"every run must score the same items: got lengths "
            f"{[len(run) for run in passes]}. Mark a missing score with None."
        )
    if n_units == 0:
        raise DataError("no items supplied")

    if unit_ids is None:
        width = max(len(str(n_units - 1)), 1)
        units = [f"u{i:0{width}d}" for i in range(n_units)]
    else:
        units = [str(u) for u in unit_ids]
        if len(units) != n_units:
            raise DataError(f"{len(units)} unit ids for {n_units} items")
        if len(set(units)) != len(units):
            raise DataError("unit ids must be unique")

    run_width = max(len(str(len(passes) - 1)), 1)
    records = [
        (units[i], f"run{j:0{run_width}d}", value)
        for j, run in enumerate(passes)
        for i, value in enumerate(run)
        if value is not None
    ]
    if not records:
        raise DataError("every score is None; there is nothing to measure")
    return Ratings.from_records(records, level=level, categories=categories)


@dataclass(frozen=True, slots=True)
class StabilityReport:
    """Self-agreement of a judge across repeated runs, with the dispersion behind it.

    Attributes:
        alpha_self: Krippendorff's alpha treating the runs as raters, with its
            cluster-bootstrap interval over items. Estimates the reliability of a single run.
        alpha_detail: The point computation, kept for the undefined reason and the pairable
            counts.
        ceiling: ``sqrt(alpha_self * partner_reliability)`` with the interval mapped through
            the same replicates -- the most agreement this judge can show with an independent
            rater of that reliability under the classical model. ``None`` when alpha_self is
            undefined or non-positive.
        partner_reliability: The partner reliability the ceiling was computed against.
        level: Measurement level of the scale.
        n_runs: Runs supplied.
        n_units: Items supplied.
        n_units_multirun: Items scored by at least two runs -- the denominator for every
            dispersion figure.
        n_units_moved: Items on which any two runs disagreed exactly.
        mean_spread: Mean over multiply-run items of (max minus min) within the item, in
            :attr:`spread_unit`; ``None`` at nominal level, where the categories have no order
            for a spread to live on.
        max_spread: The largest such spread.
        spread_unit: ``"score point(s)"`` for numeric scales, ``"scale step(s)"`` for ordinal
            (distance in the declared order), ``None`` for nominal.
        mean_run_sd: Mean over multiply-run items of the within-item standard deviation
            (ddof=1) across runs. Interval/ratio scales only: computing it on an ordinal scale
            asserts the declared order is equally spaced, which is an interval claim the caller
            has not made.
        max_run_sd: The largest such standard deviation, on the same terms.
    """

    alpha_self: BootstrapResult
    alpha_detail: AlphaResult
    ceiling: BootstrapResult | None
    partner_reliability: float
    level: Level
    n_runs: int
    n_units: int
    n_units_multirun: int
    n_units_moved: int
    mean_spread: float | None
    max_spread: float | None
    spread_unit: str | None
    mean_run_sd: float | None
    max_run_sd: float | None

    @property
    def flip_share(self) -> float:
        """Share of multiply-run items on which any verdict moved, or ``nan`` with none."""
        if self.n_units_multirun == 0:
            return float("nan")
        return self.n_units_moved / self.n_units_multirun

    @property
    def notes(self) -> tuple[str, ...]:
        """Caveats and readings, in the order the summary prints them."""
        notes: list[str] = []
        if not self.alpha_detail.is_defined:
            notes.append(f"alpha_self is undefined: {self.alpha_detail.undefined_reason}")
        elif self.alpha_self.point <= 0.0:
            notes.append(
                "alpha_self is non-positive: the runs disagree at least as much as chance "
                "predicts. A reliability cannot be negative, so this estimate is sampling "
                "noise or a violated model, and no agreement ceiling is quoted from it"
            )
        else:
            against_truth = alpha_vs_true_score(min(self.alpha_self.point, 1.0))
            notes.append(
                "alpha_self is NOT a ceiling on agreement with other raters -- self-agreement "
                "charges the judge's noise twice, once per run. Under the classical model this "
                f"judge, scored against a perfectly reliable rater sharing its notion of "
                f"quality, tends to alpha = {against_truth:.4f} (2a/(1+a)), and the ceiling "
                f"over all independent raters is the sqrt bound above. Observed agreement "
                "beyond the ceiling is evidence of correlated errors, not a better judge"
            )
            if self.level.is_categorical:
                notes.append(
                    "the ceiling arithmetic is derived at interval level under the classical "
                    f"model; on {self.level.value} data read it as an approximation, checked "
                    "by simulation only for the interval case"
                )
        if self.ceiling is not None and self.ceiling.n_degenerate:
            notes.append(
                f"{self.ceiling.n_degenerate}/{self.ceiling.n_resamples} bootstrap "
                "resample(s) had a non-positive alpha_self and therefore no defined ceiling. "
                "They are excluded from the ceiling interval and counted -- and they are "
                "precisely the LOW resamples, so the exclusion is one-sided: read the ceiling "
                "interval as an overstatement, and the alpha_self interval as the honest one"
            )
        if self.n_units_moved == 0 and self.n_units_multirun > 0:
            # A zero count supports a one-sided claim, so the bound is the one-sided 95%
            # upper limit -- the exact form of the rule of three, obtained from the two-sided
            # routine at confidence 0.90 (whose upper tail is then exactly 0.05).
            _, upper = clopper_pearson(0, self.n_units_multirun, confidence=0.90)
            notes.append(
                f"no verdict moved on any of the {self.n_units_multirun} multiply-run "
                f"item(s). This is consistent with a deterministic serving path for these "
                f"items but is not proof of one -- temperature 0 does not imply determinism "
                f"(batching, kv-cache composition, non-associative reductions) -- and at this "
                f"sample it bounds the per-item flip rate only below {upper:.4f} "
                "(one-sided 95% Clopper-Pearson)"
            )
        if self.level is Level.ORDINAL:
            notes.append(
                "per-run standard deviation is not reported on an ordinal scale: it would "
                "assert the declared order is equally spaced. The spread is in scale steps"
            )
        if self.alpha_detail.n_units_dropped:
            notes.append(
                f"{self.alpha_detail.n_units_dropped} item(s) scored by fewer than two runs "
                "contribute nothing to any figure here"
            )
        return tuple(notes)

    def summary(self) -> str:
        """Return the full human-readable stability report."""
        scale = (
            f"{self.level.value}, {self.alpha_detail.n_categories} categories"
            if self.level.is_categorical
            else self.level.value
        )
        lines = [
            f"Stability: {self.n_runs} run(s) of the same judge over "
            f"{self.n_units} item(s) ({scale})",
            f"  alpha_self = {self.alpha_self.summary()}",
        ]
        if self.n_units_multirun:
            lines.append(
                f"  verdict moved on {self.n_units_moved}/{self.n_units_multirun} "
                f"multiply-run item(s) ({self.flip_share:.1%})"
            )
        if self.mean_spread is not None and self.spread_unit is not None:
            lines.append(
                f"  within-item spread (max minus min): mean {self.mean_spread:.4f}, "
                f"max {self.max_spread:g} {self.spread_unit}"
            )
        if self.mean_run_sd is not None:
            lines.append(
                f"  within-item run sd: mean {self.mean_run_sd:.4f}, "
                f"max {self.max_run_sd:.4f} score point(s)"
            )
        if self.ceiling is not None:
            lines.append(
                f"  ceiling on alpha with an independent rater of reliability "
                f"{self.partner_reliability:g}: {self.ceiling.summary()}"
            )
        lines.extend(f"  note: {note}" for note in self.notes)
        return "\n".join(lines)

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serialisable view, for the machine-readable half of a report."""
        return {
            "report": "stability",
            "level": self.level.value,
            "n_runs": self.n_runs,
            "n_units": self.n_units,
            "n_units_multirun": self.n_units_multirun,
            "n_units_moved": self.n_units_moved,
            "flip_share": self.flip_share,
            "alpha_self": self.alpha_self.point,
            "alpha_self_ci_low": self.alpha_self.low,
            "alpha_self_ci_high": self.alpha_self.high,
            "alpha_self_tail_probabilities": [list(t) for t in self.alpha_self.tail_probabilities],
            "alpha_self_defined": self.alpha_detail.is_defined,
            "alpha_self_undefined_reason": self.alpha_detail.undefined_reason,
            "ceiling": None if self.ceiling is None else self.ceiling.point,
            "ceiling_ci_low": None if self.ceiling is None else self.ceiling.low,
            "ceiling_ci_high": None if self.ceiling is None else self.ceiling.high,
            "ceiling_tail_probabilities": (
                None if self.ceiling is None else [list(t) for t in self.ceiling.tail_probabilities]
            ),
            "partner_reliability": self.partner_reliability,
            "mean_spread": self.mean_spread,
            "max_spread": self.max_spread,
            "spread_unit": self.spread_unit,
            "mean_run_sd": self.mean_run_sd,
            "max_run_sd": self.max_run_sd,
            "confidence": self.alpha_self.confidence,
            "n_resamples": self.alpha_self.n_resamples,
            "seed": self.alpha_self.seed,
            "notes": list(self.notes),
            "summary": self.summary(),
        }


def stability(
    runs: Sequence[Sequence[Value | None]],
    *,
    level: Level | str,
    categories: Sequence[str] | None = None,
    unit_ids: Sequence[str] | None = None,
    partner_reliability: float = 1.0,
    n_resamples: int = DEFAULT_RESAMPLES,
    confidence: float = DEFAULT_CONFIDENCE,
    seed: int = DEFAULT_SEED,
) -> StabilityReport:
    """Measure a judge's stability across repeated runs of the same items.

    Args:
        runs: One inner sequence per run, each a complete pass over the same items in the same
            order; ``None`` marks a missing score. At least two runs.
        level: Measurement level of the judge's scale. A 1-10 rubric score is ordinal unless a
            specific argument is made otherwise (``DESIGN.md`` section 3).
        categories: Declared category set for categorical levels, in canonical order.
        unit_ids: Identifiers for the items; defaults to ``u000``-style ids.
        partner_reliability: Self-reliability of the hypothetical other rater the ceiling is
            computed against, in ``[0, 1]``. Default 1 gives the most generous ceiling.
        n_resamples: Bootstrap resamples for the alpha_self interval.
        confidence: Nominal coverage of the intervals.
        seed: Bootstrap seed, recorded in the result.

    Returns:
        The report: alpha_self with its interval, the flip share, the spread, the run sd where
        the scale supports it, and the agreement ceiling.

    Raises:
        DataError: If the runs are malformed (see :func:`runs_to_ratings`) or a parameter is
            out of range.
    """
    if not 0.0 <= partner_reliability <= 1.0:
        raise DataError(f"partner_reliability must lie in [0, 1]; got {partner_reliability}")
    ratings = runs_to_ratings(runs, level=level, categories=categories, unit_ids=unit_ids)
    detail = alpha(ratings)
    boot = cluster_bootstrap(
        ratings,
        lambda sample: alpha(sample).value,
        n_resamples=n_resamples,
        confidence=confidence,
        seed=seed,
        thresholds=DEFAULT_THRESHOLDS,
    )
    ceiling = (
        ceiling_result(boot, partner_reliability)
        if detail.is_defined and boot.point > 0.0
        else None
    )

    n_multirun = 0
    n_moved = 0
    spreads: list[float] = []
    sds: list[float] = []
    numeric = ratings.level in (Level.INTERVAL, Level.RATIO)
    ordinal = ratings.level is Level.ORDINAL
    for u in range(ratings.n_units):
        values = ratings.values[ratings.unit_index == u]
        if values.size < 2:
            continue
        n_multirun += 1
        if float(values.max()) != float(values.min()):
            n_moved += 1
        if numeric or ordinal:
            spreads.append(float(values.max() - values.min()))
        if numeric:
            sds.append(float(np.std(values, ddof=1)))

    spread_unit: str | None = None
    if numeric:
        spread_unit = "score point(s)"
    elif ordinal:
        spread_unit = "scale step(s)"

    return StabilityReport(
        alpha_self=boot,
        alpha_detail=detail,
        ceiling=ceiling,
        partner_reliability=partner_reliability,
        level=ratings.level,
        n_runs=len(runs),
        n_units=len(runs[0]),
        n_units_multirun=n_multirun,
        n_units_moved=n_moved,
        mean_spread=float(np.mean(spreads)) if spreads else None,
        max_spread=float(np.max(spreads)) if spreads else None,
        spread_unit=spread_unit,
        mean_run_sd=float(np.mean(sds)) if sds else None,
        max_run_sd=float(np.max(sds)) if sds else None,
    )
