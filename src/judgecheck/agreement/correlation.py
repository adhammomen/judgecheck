"""Rank correlation: Spearman's rho and Kendall's tau-b.

**These measure association, not agreement.** A judge that scores every item exactly three
points above the human consensus has rho = 1.00 and alpha near zero. Which one is the right
statistic depends entirely on how the judge's output is used: rank items or gate on a relative
threshold and rho is the honest number; quote the score as an absolute quality level and rho
flatters the judge while alpha tells the truth (``DESIGN.md`` section 4).

``judgecheck`` therefore reports both, always, and says which the caller's use case implies.

Implemented from the definitions with no scipy at runtime; the tests check them against
scipy's ``spearmanr`` / ``kendalltau`` on randomised inputs, and against hand-computed examples.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from judgecheck.agreement._raters import resolve_pair
from judgecheck.data import DataError, FloatArray, Level, Ratings


@dataclass(frozen=True, slots=True)
class CorrelationResult:
    """Rank association between two raters over the units both of them rated.

    Attributes:
        spearman: Spearman's rho (Pearson correlation of mid-ranks), ``nan`` if undefined.
        kendall_tau_b: Kendall's tau-b, tie-corrected, ``nan`` if undefined.
        raters: The pair compared.
        n_units_used: Units rated by both.
        n_units_dropped: Units excluded because only one of them rated it.
        undefined_reason: Why the coefficients are ``nan``, or ``None`` when defined.
    """

    spearman: float
    kendall_tau_b: float
    raters: tuple[str, str]
    n_units_used: int
    n_units_dropped: int
    undefined_reason: str | None = None

    def summary(self) -> str:
        """Return a one-line human summary that names what rank correlation is not."""
        if self.undefined_reason is not None:
            return f"rank correlation undefined: {self.undefined_reason}"
        return (
            f"spearman rho = {self.spearman:.4f}, kendall tau-b = {self.kendall_tau_b:.4f} "
            f"over {self.n_units_used} unit(s) rated by both {self.raters[0]} and "
            f"{self.raters[1]} (association, not agreement)"
        )


def rank_correlations(
    ratings: Ratings, rater_a: str | None = None, rater_b: str | None = None
) -> CorrelationResult:
    """Compute Spearman's rho and Kendall's tau-b between two raters.

    Args:
        ratings: The dataset. For categorical levels the category *positions* are ranked, so
            this is meaningful for ordinal data and meaningless for nominal data.
        rater_a: First rater. Optional when the dataset has exactly two raters.
        rater_b: Second rater. Optional when the dataset has exactly two raters.

    Returns:
        Both coefficients over the units rated by both raters.

    Raises:
        DataError: If the level is nominal, or the raters cannot be resolved.
    """
    if ratings.level is Level.NOMINAL:
        raise DataError(
            "rank correlation orders the values; nominal categories have no order. Use alpha "
            "or kappa at nominal level."
        )
    a, b = resolve_pair(ratings, rater_a, rater_b)
    matrix = ratings.matrix()
    row_a = matrix[ratings.raters.index(a)]
    row_b = matrix[ratings.raters.index(b)]
    both = ~np.isnan(row_a) & ~np.isnan(row_b)
    n_used = int(both.sum())
    n_dropped = ratings.n_units - n_used

    if n_used < 2:
        return CorrelationResult(
            spearman=float("nan"),
            kendall_tau_b=float("nan"),
            raters=(a, b),
            n_units_used=n_used,
            n_units_dropped=n_dropped,
            undefined_reason=f"{a} and {b} share only {n_used} unit(s); at least 2 are needed",
        )

    x, y = row_a[both], row_b[both]
    rho = spearman(x, y)
    tau = kendall_tau_b(x, y)
    reason = None
    if np.isnan(rho) and np.isnan(tau):
        reason = "at least one rater gave the same value to every shared unit (zero variance)"
    return CorrelationResult(
        spearman=rho,
        kendall_tau_b=tau,
        raters=(a, b),
        n_units_used=n_used,
        n_units_dropped=n_dropped,
        undefined_reason=reason,
    )


def rankdata(values: FloatArray) -> FloatArray:
    """Return mid-ranks (ties share the average of the ranks they span), 1-based.

    Args:
        values: One-dimensional numeric array.

    Returns:
        Ranks in the same order as ``values``.
    """
    values = np.asarray(values, dtype=np.float64)
    order = np.argsort(values, kind="stable")
    ordered = values[order]
    ranks = np.empty(values.size, dtype=np.float64)
    # Boundaries of runs of equal values in sorted order.
    starts = np.flatnonzero(np.r_[True, ordered[1:] != ordered[:-1]])
    ends = np.r_[starts[1:], values.size]
    for start, end in zip(starts, ends, strict=True):
        ranks[order[start:end]] = (start + end + 1) / 2.0
    return ranks


def pearson(x: FloatArray, y: FloatArray) -> float:
    """Return the Pearson correlation, or ``nan`` if either input has zero variance.

    Args:
        x: One-dimensional numeric array.
        y: One-dimensional numeric array of the same length.

    Returns:
        The correlation coefficient.

    Raises:
        DataError: If the arrays differ in length or have fewer than two elements.
    """
    x, y = _validated(x, y)
    dx, dy = x - x.mean(), y - y.mean()
    denominator = float(np.sqrt((dx**2).sum() * (dy**2).sum()))
    if denominator == 0.0:
        return float("nan")
    return float((dx * dy).sum() / denominator)


def spearman(x: FloatArray, y: FloatArray) -> float:
    """Return Spearman's rho: the Pearson correlation of mid-ranks.

    Args:
        x: One-dimensional numeric array.
        y: One-dimensional numeric array of the same length.

    Returns:
        Spearman's rho, or ``nan`` if either input is constant.

    Raises:
        DataError: If the arrays differ in length or have fewer than two elements.
    """
    x, y = _validated(x, y)
    return pearson(rankdata(x), rankdata(y))


def kendall_tau_b(x: FloatArray, y: FloatArray) -> float:
    """Return Kendall's tau-b, the tie-corrected rank concordance.

    ``tau_b = (C - D) / sqrt((n0 - n1) * (n0 - n2))`` where ``C`` and ``D`` count concordant and
    discordant pairs, ``n0 = n(n-1)/2``, and ``n1``/``n2`` count pairs tied in ``x``/``y``.
    tau-b rather than tau-a because judge scores tie constantly -- LLM judges compress into a
    handful of values, and tau-a would treat those ties as evidence against association.

    Args:
        x: One-dimensional numeric array.
        y: One-dimensional numeric array of the same length.

    Returns:
        Kendall's tau-b, or ``nan`` if either input is constant.

    Raises:
        DataError: If the arrays differ in length or have fewer than two elements.
    """
    x, y = _validated(x, y)
    n = x.size
    # Row-wise rather than a full outer product: O(n) memory instead of O(n^2).
    concordant_minus_discordant = 0.0
    for i in range(n - 1):
        sign_x = np.sign(x[i + 1 :] - x[i])
        sign_y = np.sign(y[i + 1 :] - y[i])
        concordant_minus_discordant += float((sign_x * sign_y).sum())

    n0 = n * (n - 1) / 2.0
    n1 = _tied_pairs(x)
    n2 = _tied_pairs(y)
    denominator = float(np.sqrt((n0 - n1) * (n0 - n2)))
    if denominator == 0.0:
        return float("nan")
    return concordant_minus_discordant / denominator


def _tied_pairs(values: FloatArray) -> float:
    counts = np.unique(values, return_counts=True)[1].astype(np.float64)
    return float((counts * (counts - 1.0) / 2.0).sum())


def _validated(x: FloatArray, y: FloatArray) -> tuple[FloatArray, FloatArray]:
    x = np.asarray(x, dtype=np.float64).ravel()
    y = np.asarray(y, dtype=np.float64).ravel()
    if x.size != y.size:
        raise DataError(f"paired arrays must be the same length; got {x.size} and {y.size}")
    if x.size < 2:
        raise DataError("correlation needs at least two paired observations")
    if not (np.all(np.isfinite(x)) and np.all(np.isfinite(y))):
        raise DataError("correlation inputs must be finite")
    return x, y
