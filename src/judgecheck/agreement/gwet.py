"""Gwet's AC1 -- the chance correction that does not collapse under skewed marginals.

Every chance-corrected coefficient has the shape ``(p_a - p_e) / (1 - p_e)``. They differ only in
``p_e``, the agreement attributed to chance, and that choice is where kappa's notorious paradox
lives (Feinstein & Cicchetti 1990).

Take two raters who agree on 9 items in 10, both calling almost everything ``pass``. Cohen's
``p_e = 0.90``, so kappa is ``(0.90 - 0.90) / 0.10 = 0``: the coefficient reports no
better-than-chance agreement while the raters visibly agreed nine times out of ten. The cause is
that kappa's ``p_e`` is **maximised** by skewed marginals -- it assumes raters guess *in the
observed proportions*, so if 95% of ratings are ``pass``, guessing gets you almost all the way.

Gwet (2008) argues chance agreement cannot be estimated from the marginals of the very data whose
reliability is in question, and proposes instead::

    p_e = 1/(q-1) * sum_k pi_k (1 - pi_k)

which is **maximised at uniform marginals and vanishes as they skew** -- the opposite behaviour.
The intuition: raters only resort to guessing on the *hard* items, and the harder a category
distinction is, the closer to even the split. On the example above AC1 is 0.8895 where kappa is 0.

This is not "the fixed kappa". AC1 answers a different question and is more generous by
construction; on prevalence-balanced data with heavy real disagreement it will sit close to
kappa. `judgecheck` reports **both**, always, and never AC1 alone -- a single coefficient chosen
after seeing which one flattered the judge is not a measurement.

Relationship to the rest of the toolkit: when the pooled marginal distribution is exactly
uniform, ``p_e`` here equals Fleiss' ``p_e`` and the two coefficients are identical. The test
suite pins that identity, which is how two independently written estimators check each other.

One consequence of that ``p_e`` deserves stating plainly, because it cuts against AC1. Since
``sum_k pi_k (1 - pi_k) = 1 - sum_k pi_k^2 <= 1 - 1/q``, the chance term is bounded by
``p_e <= 1/q <= 1/2``, so AC1's denominator is never zero and **AC1 is always defined** -- in
particular on the constant-rater data where kappa and alpha are ``0/0``. It is defined there at
**1.0**: a judge that emits the same verdict for every item is maximally useless and scores
maximally reliable. That is the most flattering possible failure mode, so this module attaches a
:attr:`GwetResult.caveat` to it rather than returning a bare 1.0 that a report would print
without comment.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from judgecheck.data import DataError, Ratings


@dataclass(frozen=True, slots=True)
class GwetResult:
    """Gwet's AC1 with the agreement probabilities it was built from.

    Stored as disagreements, ``1 - p``, so the fields line up with :class:`~judgecheck.agreement.
    kappa.KappaResult` and with alpha's ``D_o``/``D_e``; the agreement forms Gwet writes the
    coefficient in are available as properties.

    Attributes:
        value: The coefficient, or ``nan`` when undefined.
        observed_disagreement: ``1 - p_a``.
        expected_disagreement: ``1 - p_e``.
        n_units_used: Units with at least two ratings, which are the ones that carry agreement.
        n_units_dropped: Singly-rated units: out of ``p_a`` (no pair), still in ``pi_k``.
        n_categories: Declared categories, ``q``. Unused declared categories *do* change AC1 --
            unlike alpha -- because ``q`` appears explicitly in the ``1/(q-1)`` factor.
        undefined_reason: Why the coefficient is ``nan``, or ``None`` when defined.
        caveat: A warning that applies to a value that *is* defined -- set when the ratings carry
            no variance, where AC1 is 1.0 for a reason that has nothing to do with reliability.
    """

    value: float
    observed_disagreement: float
    expected_disagreement: float
    n_units_used: int
    n_units_dropped: int
    n_categories: int
    undefined_reason: str | None = None
    caveat: str | None = None

    @property
    def observed_agreement(self) -> float:
        """``p_a``, the proportion of within-unit rater pairs that agree."""
        return 1.0 - self.observed_disagreement

    @property
    def expected_agreement(self) -> float:
        """``p_e``, Gwet's chance-agreement probability."""
        return 1.0 - self.expected_disagreement

    @property
    def is_defined(self) -> bool:
        """Whether the coefficient has a value."""
        return self.undefined_reason is None

    def summary(self) -> str:
        """Return a one-line human summary, honest about the undefined case."""
        if not self.is_defined:
            return f"Gwet's AC1 undefined: {self.undefined_reason}"
        dropped = (
            f"; {self.n_units_dropped} singly-rated unit(s) out of p_a (still in pi_k)"
            if self.n_units_dropped
            else ""
        )
        warning = f"\n  CAVEAT: {self.caveat}" if self.caveat else ""
        return (
            f"gwet_ac1 = {self.value:.4f} "
            f"[p_a={self.observed_agreement:.6g}, p_e={self.expected_agreement:.6g}] "
            f"over {self.n_units_used} unit(s){dropped}{warning}"
        )


def gwet_ac1(ratings: Ratings) -> GwetResult:
    """Compute Gwet's AC1 over any number of raters, with missing ratings allowed.

    Unbalanced designs are native here, as they are for alpha: each unit's observed agreement is
    the proportion of *its own* rater pairs that agree, so units rated by different numbers of
    raters combine without rectangularising anything::

        p_a  = mean over pairable units (r_i >= 2) of  sum_k r_ik (r_ik - 1) / (r_i (r_i - 1))
        pi_k = mean over every rated unit  (r_i >= 1) of  r_ik / r_i
        p_e  = 1/(q-1) * sum_k pi_k (1 - pi_k)
        AC1  = (p_a - p_e) / (1 - p_e)

    where ``r_ik`` counts raters placing unit ``i`` in category ``k`` and ``r_i`` is that unit's
    rating count. ``pi_k`` averages *within-unit proportions* rather than pooling all ratings, so
    a unit rated ten times does not outweigh one rated twice. The two averages deliberately run
    over different unit sets: this is Gwet's own convention for missing ratings (Gwet 2014,
    *Handbook of Inter-Rater Reliability*, 4th ed., ch. 4; the same as his ``irrCAC`` package).
    A singly-rated unit carries no pair, so it cannot inform ``p_a``, but it does carry a
    classification, so it informs the category propensities ``pi_k``. On balanced data the two
    sets coincide and the distinction vanishes.

    Args:
        ratings: A categorical (nominal or ordinal) dataset. AC1 is unweighted: it treats every
            disagreement as total, so on ordinal data a 1-versus-5 disagreement counts the same
            as 4-versus-5. Use alpha at ordinal level, or quadratically weighted kappa, when the
            size of a disagreement matters.

    Returns:
        The coefficient and the probabilities behind it. Because ``p_e <= 1/q``, the coefficient
        is defined whenever at least one unit carries two ratings; ``nan`` with a reason
        otherwise. A defined value may still carry a :attr:`GwetResult.caveat`.

    Raises:
        DataError: If the data are not categorical, or fewer than two categories are declared.
    """
    if ratings.categories is None:
        raise DataError(
            f"Gwet's AC1 is defined for categorical data; this dataset is {ratings.level.value}"
        )
    q = len(ratings.categories)
    if q < 2:
        raise DataError("Gwet's AC1 needs at least two declared categories; 1/(q-1) divides by 0")

    counts = (
        np.bincount(
            ratings.unit_index * q + ratings.values.astype(np.intp),
            minlength=ratings.n_units * q,
        )
        .reshape(ratings.n_units, q)
        .astype(np.float64)
    )
    per_unit = counts.sum(axis=1)
    pairable = per_unit >= 2
    n_used = int(pairable.sum())
    n_dropped = int(ratings.n_units - n_used)

    if n_used == 0:
        return GwetResult(
            value=float("nan"),
            observed_disagreement=float("nan"),
            expected_disagreement=float("nan"),
            n_units_used=0,
            n_units_dropped=n_dropped,
            n_categories=q,
            undefined_reason=(
                "no unit was rated more than once, so no pair of ratings of the same thing exists"
            ),
        )

    used = counts[pairable]
    sizes = per_unit[pairable]
    p_a = float(((used * (used - 1.0)).sum(axis=1) / (sizes * (sizes - 1.0))).mean())
    rated = per_unit >= 1
    pi = (counts[rated] / per_unit[rated][:, None]).mean(axis=0)
    p_e = float((pi * (1.0 - pi)).sum() / (q - 1.0))

    # p_e <= 1/q <= 1/2, so d_e >= 1/2 and the division is always safe.
    d_o, d_e = 1.0 - p_a, 1.0 - p_e
    constant = int(np.count_nonzero(used.sum(axis=0))) == 1
    return GwetResult(
        value=(p_a - p_e) / d_e,
        observed_disagreement=d_o,
        expected_disagreement=d_e,
        n_units_used=n_used,
        n_units_dropped=n_dropped,
        n_categories=q,
        caveat=(
            "every rating in the pairable units took the same category, so p_a = 1 and AC1 is "
            "1.0 by construction. This says nothing about reliability -- a judge "
            "that always answers the same thing would score the same. Kappa and alpha are 0/0 "
            "on these data; that is the more honest report"
            if constant
            else None
        ),
    )
