"""Krippendorff's alpha, computed from the coincidence matrix for all four measurement levels.

``alpha = 1 - D_o / D_e`` where ``D_o`` is disagreement observed among pairs of ratings of the
same unit and ``D_e`` is the disagreement expected if ratings were assigned by chance from the
observed marginal distribution of values (``DESIGN.md`` section 4.1).

The measurement level enters through one place only -- the difference function ``delta^2`` --
which is why a single estimator covers nominal, ordinal, interval and ratio data with any
number of raters and arbitrary missingness.

Everything here is implemented from the definition. Nothing imports ``scipy``; the tests use
scipy and independently derived closed forms as oracles (``DESIGN.md`` section 9.3).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from judgecheck.data import DataError, FloatArray, Level, Ratings

IntArray = npt.NDArray[np.intp]

#: Above this many distinct values the coincidence matrix stops being a sensible
#: representation (memory grows as the square). Continuous scores should be binned, or
#: declared at interval level and analysed with the closed form in ``DESIGN.md`` section 4.1.
MAX_DISTINCT_VALUES = 2048


@dataclass(frozen=True, slots=True)
class AlphaResult:
    """Krippendorff's alpha together with the quantities it was built from.

    The intermediate disagreements are kept because they are what makes a surprising alpha
    diagnosable: a near-zero alpha with a tiny ``expected_disagreement`` means the ratings had
    almost no variance to begin with, which is a different problem from raters disagreeing.

    Attributes:
        value: The coefficient, or ``nan`` when undefined (see :attr:`undefined_reason`).
        level: Measurement level the difference function was taken from.
        observed_disagreement: ``D_o``.
        expected_disagreement: ``D_e``.
        n_units_used: Units contributing at least one pair of ratings.
        n_units_dropped: Units carrying a single rating, which carry no agreement information.
        n_pairable_observations: Ratings belonging to the units that were used.
        n_categories: Size of the value grid the coincidence matrix was built over.
        undefined_reason: Why the coefficient is ``nan``, or ``None`` when it is defined.
    """

    value: float
    level: Level
    observed_disagreement: float
    expected_disagreement: float
    n_units_used: int
    n_units_dropped: int
    n_pairable_observations: int
    n_categories: int
    undefined_reason: str | None = None

    @property
    def is_defined(self) -> bool:
        """Whether the coefficient has a value."""
        return self.undefined_reason is None

    def summary(self) -> str:
        """Return a one-line human summary, honest about the undefined case."""
        if not self.is_defined:
            return f"alpha ({self.level.value}) undefined: {self.undefined_reason}"
        dropped = (
            f"; {self.n_units_dropped} singly-rated unit(s) excluded"
            if self.n_units_dropped
            else ""
        )
        return (
            f"alpha ({self.level.value}) = {self.value:.4f} "
            f"[D_o={self.observed_disagreement:.6g}, D_e={self.expected_disagreement:.6g}] "
            f"over {self.n_units_used} unit(s), "
            f"{self.n_pairable_observations} rating(s){dropped}"
        )


def alpha(ratings: Ratings, *, level: Level | str | None = None) -> AlphaResult:
    """Compute Krippendorff's alpha.

    Args:
        ratings: The dataset. Units rated only once are excluded and counted.
        level: Override the dataset's measurement level. Supplying this is an explicit
            statistical claim -- treating an ordinal rubric score as interval asserts that the
            gap from 3 to 4 equals the gap from 8 to 9 (``DESIGN.md`` section 3). Categorical
            data cannot be re-declared as interval or ratio here, because the numeric codes are
            category positions and arithmetic on them would be meaningless.

    Returns:
        The coefficient and the quantities behind it. ``value`` is ``nan`` when alpha is
        undefined rather than raising, because "these data cannot support a reliability claim"
        is an answer, not an error.

    Raises:
        DataError: If ``level`` contradicts the shape of the data, or the value grid is larger
            than :data:`MAX_DISTINCT_VALUES`.
    """
    use = ratings.level if level is None else Level(level)
    if ratings.categories is not None and not use.is_categorical:
        raise DataError(
            f"cannot compute alpha at level {use.value!r} on categorical data: the stored "
            "values are category positions, not measurements. Re-declare the dataset with "
            f"level={use.value!r} and numeric values if the scale really is {use.value}."
        )
    if ratings.categories is None and use.is_categorical:
        raise DataError(
            f"cannot compute alpha at level {use.value!r} on numeric data without a declared "
            "category set; rebuild the dataset with categories=(...)."
        )

    grid, codes = _value_grid(ratings)
    coincidence = _coincidence(ratings, codes, grid.size)
    marginals = coincidence.sum(axis=1)
    total = float(marginals.sum())

    per_unit = ratings.observations_per_unit()
    n_used = int(np.sum(per_unit >= 2))
    n_dropped = int(np.sum(per_unit < 2))

    def undefined(reason: str, d_o: float = float("nan"), d_e: float = float("nan")) -> AlphaResult:
        return AlphaResult(
            value=float("nan"),
            level=use,
            observed_disagreement=d_o,
            expected_disagreement=d_e,
            n_units_used=n_used,
            n_units_dropped=n_dropped,
            n_pairable_observations=round(total),
            n_categories=grid.size,
            undefined_reason=reason,
        )

    if total < 2:
        return undefined(
            "no unit was rated more than once, so no pair of ratings of the same thing exists"
        )

    delta2 = difference_matrix(use, grid, marginals)
    d_o = float((coincidence * delta2).sum() / total)
    d_e = float((np.outer(marginals, marginals) * delta2).sum() / (total * (total - 1.0)))

    if d_e == 0.0:
        return undefined(
            "expected disagreement is zero -- every rating in the pairable units takes the "
            "same value, so there is no variation for chance to explain and alpha is 0/0",
            d_o,
            d_e,
        )

    return AlphaResult(
        value=1.0 - d_o / d_e,
        level=use,
        observed_disagreement=d_o,
        expected_disagreement=d_e,
        n_units_used=n_used,
        n_units_dropped=n_dropped,
        n_pairable_observations=round(total),
        n_categories=grid.size,
    )


def coincidence_matrix(ratings: Ratings) -> tuple[FloatArray, FloatArray]:
    """Return the coincidence matrix and the value grid it is indexed by.

    The coincidence matrix ``o[c, k]`` counts ordered pairs of ratings of the same unit taking
    values ``c`` and ``k``, each unit's pairs weighted by ``1 / (m_u - 1)`` so that a unit rated
    by many raters does not dominate one rated by two. Its grand total is the number of ratings
    that live in pairable units, which is what makes ``D_o`` and ``D_e`` commensurable.

    Args:
        ratings: The dataset.

    Returns:
        A ``(k, k)`` coincidence matrix and the ``(k,)`` value grid. For categorical data the
        grid is the category positions ``0..k-1``; for numeric data it is the sorted distinct
        observed values.

    Raises:
        DataError: If the value grid exceeds :data:`MAX_DISTINCT_VALUES`.
    """
    grid, codes = _value_grid(ratings)
    return _coincidence(ratings, codes, grid.size), grid


def difference_matrix(level: Level, grid: FloatArray, marginals: FloatArray) -> FloatArray:
    """Return the ``delta^2`` matrix for a measurement level.

    Args:
        level: The measurement level.
        grid: Value grid, ascending. Category positions for categorical levels.
        marginals: Coincidence-matrix marginals ``n_c``. Used only by the ordinal metric, whose
            distances are defined in terms of how much probability mass lies between two
            categories rather than by their labels.

    Returns:
        A symmetric ``(k, k)`` matrix with a zero diagonal.
    """
    k = grid.size
    if level is Level.NOMINAL:
        delta2 = 1.0 - np.eye(k, dtype=np.float64)
    elif level is Level.ORDINAL:
        # delta^2(c,k) = ( sum_{g=c..k} n_g  -  (n_c + n_k)/2 )^2, for c <= k.
        cumulative = np.cumsum(marginals)
        spanned = cumulative[None, :] - cumulative[:, None] + marginals[:, None]
        upper = np.triu((spanned - (marginals[:, None] + marginals[None, :]) / 2.0) ** 2)
        delta2 = upper + np.triu(upper, 1).T
    elif level is Level.INTERVAL:
        delta2 = (grid[:, None] - grid[None, :]) ** 2
    else:  # Level.RATIO
        summed = grid[:, None] + grid[None, :]
        delta2 = np.where(
            summed > 0.0,
            ((grid[:, None] - grid[None, :]) / np.where(summed > 0.0, summed, 1.0)) ** 2,
            0.0,
        )
    np.fill_diagonal(delta2, 0.0)
    return np.asarray(delta2, dtype=np.float64)


def _value_grid(ratings: Ratings) -> tuple[FloatArray, IntArray]:
    """Return the ascending value grid and each observation's index into it."""
    if ratings.categories is not None:
        grid = np.arange(len(ratings.categories), dtype=np.float64)
        return grid, ratings.values.astype(np.intp)
    grid = np.unique(ratings.values)
    if grid.size > MAX_DISTINCT_VALUES:
        raise DataError(
            f"{grid.size} distinct values exceeds MAX_DISTINCT_VALUES={MAX_DISTINCT_VALUES}; "
            "the coincidence matrix would be quadratic in that. Bin the scores first."
        )
    return grid, np.searchsorted(grid, ratings.values).astype(np.intp)


def _coincidence(ratings: Ratings, codes: IntArray, k: int) -> FloatArray:
    """Build the coincidence matrix from per-unit value counts."""
    flat = np.bincount(ratings.unit_index * k + codes, minlength=ratings.n_units * k)
    counts = flat.reshape(ratings.n_units, k).astype(np.float64)
    per_unit = counts.sum(axis=1)

    pairable = per_unit >= 2
    if not pairable.any():
        return np.zeros((k, k), dtype=np.float64)

    used = counts[pairable]
    weighted = used / (per_unit[pairable] - 1.0)[:, None]
    coincidence = used.T @ weighted
    coincidence[np.diag_indices(k)] -= weighted.sum(axis=0)
    return np.asarray(coincidence, dtype=np.float64)
