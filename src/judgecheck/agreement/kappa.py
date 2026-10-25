"""Cohen's kappa, weighted kappa and Fleiss' kappa.

These are reported for comparability with the literature, not because they are the right
default -- Krippendorff's alpha is (``DESIGN.md`` section 4). Each is restricted to the design
it is actually defined for, and refuses rather than silently generalising:

* **Cohen's kappa** -- exactly two raters, categorical, on the units both of them rated.
* **Weighted kappa** (Cohen 1968) -- the same, with ordinal categories and linear or quadratic
  disagreement weights.
* **Fleiss' kappa** (Fleiss 1971) -- any number of raters, but the same *number* of ratings per
  unit. Note it generalises Scott's pi, not Cohen's kappa: it pools the marginal distribution
  across raters instead of multiplying per-rater marginals.

All three are written as ``1 - D_o / D_e`` so they line up structurally with alpha. For the
unweighted coefficients that is the same number as ``(p_o - p_e) / (1 - p_e)`` with
``D_o = 1 - p_o`` and ``D_e = 1 - p_e``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

from judgecheck.agreement._raters import resolve_pair
from judgecheck.data import DataError, FloatArray, Level, Ratings

#: Disagreement weighting schemes for two-rater ordinal data.
type Weighting = Literal["unweighted", "linear", "quadratic"]


@dataclass(frozen=True, slots=True)
class KappaResult:
    """A kappa coefficient with the quantities it was built from.

    Attributes:
        value: The coefficient, or ``nan`` when undefined.
        kind: Which coefficient this is, e.g. ``"cohen"``, ``"cohen(quadratic)"``, ``"fleiss"``.
        observed_disagreement: ``D_o``. For unweighted kappas this is ``1 - p_o``.
        expected_disagreement: ``D_e``. For unweighted kappas this is ``1 - p_e``.
        raters: The raters the coefficient was computed over.
        n_units_used: Units that contributed.
        n_units_dropped: Units excluded because the design required them to be.
        undefined_reason: Why the coefficient is ``nan``, or ``None`` when defined.
    """

    value: float
    kind: str
    observed_disagreement: float
    expected_disagreement: float
    raters: tuple[str, ...]
    n_units_used: int
    n_units_dropped: int
    undefined_reason: str | None = None

    @property
    def is_defined(self) -> bool:
        """Whether the coefficient has a value."""
        return self.undefined_reason is None

    def summary(self) -> str:
        """Return a one-line human summary, honest about the undefined case."""
        if not self.is_defined:
            return f"{self.kind} undefined: {self.undefined_reason}"
        dropped = f"; {self.n_units_dropped} unit(s) excluded" if self.n_units_dropped else ""
        # Unweighted kappas are shown with the agreement proportions they are built from, so
        # the paradox case (high p_o, kappa near 0 because p_e is high) is visible on the line.
        # Weighted kappas have disagreements, not proportions, and keep the bare form.
        parts = (
            ""
            if "(" in self.kind
            else f" [p_o={1.0 - self.observed_disagreement:.6g}, "
            f"p_e={1.0 - self.expected_disagreement:.6g}]"
        )
        return (
            f"{self.kind} = {self.value:.4f}{parts} over {self.n_units_used} unit(s) "
            f"rated by {', '.join(self.raters)}{dropped}"
        )


def cohen_kappa(
    ratings: Ratings,
    rater_a: str | None = None,
    rater_b: str | None = None,
    *,
    weights: Weighting = "unweighted",
) -> KappaResult:
    """Compute Cohen's kappa, optionally weighted, between two raters.

    Only units rated by *both* raters contribute; Cohen's kappa has no definition for a unit
    one of them did not rate. The number excluded is reported rather than absorbed.

    Args:
        ratings: A categorical dataset.
        rater_a: First rater. Optional when the dataset has exactly two raters.
        rater_b: Second rater. Optional when the dataset has exactly two raters.
        weights: ``"unweighted"``, or ``"linear"`` / ``"quadratic"`` disagreement weights over
            the declared category order. Weighted variants require ordinal data.

    Returns:
        The coefficient and the quantities behind it.

    Raises:
        DataError: If the data are not categorical, if the raters cannot be resolved, if
            weighted kappa is asked for on nominal data, or if the two raters share no unit.
    """
    if ratings.categories is None:
        raise DataError(
            "Cohen's kappa is defined for categorical data; this dataset is "
            f"{ratings.level.value}. Use alpha at interval level instead (DESIGN.md section 4)."
        )
    if weights != "unweighted" and ratings.level is not Level.ORDINAL:
        raise DataError(
            f"weighted kappa orders the categories, so it needs ordinal data; this dataset is "
            f"{ratings.level.value}"
        )
    a, b = resolve_pair(ratings, rater_a, rater_b)

    matrix = ratings.matrix()
    row_a = matrix[ratings.raters.index(a)]
    row_b = matrix[ratings.raters.index(b)]
    both = ~np.isnan(row_a) & ~np.isnan(row_b)
    n_used = int(both.sum())
    n_dropped = ratings.n_units - n_used
    k = len(ratings.categories)
    kind = "cohen" if weights == "unweighted" else f"cohen({weights})"

    if n_used == 0:
        return KappaResult(
            value=float("nan"),
            kind=kind,
            observed_disagreement=float("nan"),
            expected_disagreement=float("nan"),
            raters=(a, b),
            n_units_used=0,
            n_units_dropped=n_dropped,
            undefined_reason=f"{a} and {b} have no unit in common",
        )

    codes_a = row_a[both].astype(np.intp)
    codes_b = row_b[both].astype(np.intp)
    confusion = np.bincount(codes_a * k + codes_b, minlength=k * k).reshape(k, k) / n_used

    weight = _disagreement_weights(k, weights)
    d_o = float((confusion * weight).sum())
    d_e = float((np.outer(confusion.sum(axis=1), confusion.sum(axis=0)) * weight).sum())

    if d_e == 0.0:
        return KappaResult(
            value=float("nan"),
            kind=kind,
            observed_disagreement=d_o,
            expected_disagreement=d_e,
            raters=(a, b),
            n_units_used=n_used,
            n_units_dropped=n_dropped,
            undefined_reason=(
                "expected disagreement is zero -- at least one rater used a single category "
                "throughout, so chance agreement is total and kappa is 0/0"
            ),
        )

    return KappaResult(
        value=1.0 - d_o / d_e,
        kind=kind,
        observed_disagreement=d_o,
        expected_disagreement=d_e,
        raters=(a, b),
        n_units_used=n_used,
        n_units_dropped=n_dropped,
    )


def fleiss_kappa(ratings: Ratings) -> KappaResult:
    """Compute Fleiss' kappa over any number of raters.

    Fleiss' kappa needs the same *number* of ratings on every unit -- not the same raters. It
    is undefined on the unbalanced designs that are normal for judge evaluation (a judge rates
    every item, humans rate a subset), which is exactly why alpha is the default. This function
    refuses such data rather than quietly dropping units to force a rectangle.

    Args:
        ratings: A categorical dataset with a constant number of ratings per unit.

    Returns:
        The coefficient and the quantities behind it.

    Raises:
        DataError: If the data are not categorical or the ratings-per-unit count varies.
    """
    if ratings.categories is None:
        raise DataError(
            f"Fleiss' kappa is defined for categorical data; this dataset is {ratings.level.value}"
        )
    per_unit = ratings.observations_per_unit()
    distinct = np.unique(per_unit)
    if distinct.size != 1:
        raise DataError(
            "Fleiss' kappa requires the same number of ratings on every unit; this dataset has "
            f"{int(per_unit.min())}..{int(per_unit.max())}. Use Krippendorff's alpha, which is "
            "defined for unbalanced designs (DESIGN.md section 4)."
        )
    m = int(distinct[0])
    if m < 2:
        raise DataError("Fleiss' kappa needs at least two ratings per unit")

    k = len(ratings.categories)
    codes = ratings.values.astype(np.intp)
    counts = (
        np.bincount(ratings.unit_index * k + codes, minlength=ratings.n_units * k)
        .reshape(ratings.n_units, k)
        .astype(np.float64)
    )

    # p_i, the proportion of rater pairs on unit i that agree.
    agreeing = ((counts**2).sum(axis=1) - m) / (m * (m - 1.0))
    p_bar = float(agreeing.mean())
    marginal = counts.sum(axis=0) / (ratings.n_units * m)
    p_expected = float((marginal**2).sum())

    d_o, d_e = 1.0 - p_bar, 1.0 - p_expected
    if d_e == 0.0:
        return KappaResult(
            value=float("nan"),
            kind="fleiss",
            observed_disagreement=d_o,
            expected_disagreement=d_e,
            raters=ratings.raters,
            n_units_used=ratings.n_units,
            n_units_dropped=0,
            undefined_reason=(
                "expected disagreement is zero -- every rating took the same category, so "
                "kappa is 0/0"
            ),
        )
    return KappaResult(
        value=1.0 - d_o / d_e,
        kind="fleiss",
        observed_disagreement=d_o,
        expected_disagreement=d_e,
        raters=ratings.raters,
        n_units_used=ratings.n_units,
        n_units_dropped=0,
    )


def _disagreement_weights(k: int, weights: Weighting) -> FloatArray:
    """Return the ``(k, k)`` disagreement weight matrix, zero on the diagonal."""
    if weights == "unweighted":
        return np.asarray(1.0 - np.eye(k, dtype=np.float64))
    if k < 2:
        raise DataError("weighted kappa needs at least two categories")
    positions = np.arange(k, dtype=np.float64)
    gap = np.abs(positions[:, None] - positions[None, :])
    if weights == "linear":
        return np.asarray(gap / (k - 1.0))
    return np.asarray((gap / (k - 1.0)) ** 2)
