"""The DESIGN.md section 4 decision table, as executable code.

Choosing an agreement coefficient is where most judge evaluations go wrong, and the mistakes are
not exotic: Cohen's kappa reported for three raters, Pearson's r called agreement, a quadratically
weighted kappa on nominal labels, an ICC on a design where the humans and the judge overlap on a
third of the items. Each of those is a number that looks like a measurement and answers a question
nobody asked.

So the table is code, and it explains itself. :func:`recommend` inspects the shape of a dataset and
returns the branch it took, what else is worth reporting alongside, and -- the half that usually
matters more -- **which coefficients are unavailable on this design and why**. A user who came
looking for Fleiss' kappa on unbalanced data should get the reason, not silence.

Two rules are wired in rather than left to the caller:

* **Krippendorff's alpha is always the primary.** It is admissible for every shape this container
  can hold, so there is no design on which the report has nothing to lead with.
* **Rank correlation is always also reported, and always labelled as association.** A judge that
  scores every item three points above the human consensus has ``rho = 1.00`` and ``alpha`` near
  zero. Which one is "right" depends entirely on whether you use the judge's scores as absolute
  numbers or only to rank -- so both are shown and the report states what each implies.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from judgecheck.data import Level, Ratings

#: Modal-category share of all ratings above which the report highlights Gwet's AC1 next to
#: kappa. A reporting trigger, not a statistical test: kappa's paradox has no threshold at which
#: it switches on, it worsens continuously as the marginals skew. 0.85 is the point at which the
#: gap between the two coefficients is usually large enough that showing only one is misleading.
SKEW_TRIGGER = 0.85


@dataclass(frozen=True, slots=True)
class Recommendation:
    """Which coefficients this design supports, and why.

    Attributes:
        shape: One-line description of the design that drove the decision.
        primary: The coefficient to lead with, e.g. ``"alpha(ordinal)"``.
        reason: Why that one.
        also: ``(coefficient, why it is worth reporting alongside)`` pairs.
        unavailable: ``(coefficient, why this design cannot support it)`` pairs.
    """

    shape: str
    primary: str
    reason: str
    also: tuple[tuple[str, str], ...]
    unavailable: tuple[tuple[str, str], ...]

    def summary(self) -> str:
        """Return the decision as a multi-line block suitable for a report header."""
        lines = [
            f"design    : {self.shape}",
            f"primary   : {self.primary}",
            f"            {self.reason}",
        ]
        for name, why in self.also:
            lines.append(f"also      : {name}")
            lines.append(f"            {why}")
        for name, why in self.unavailable:
            lines.append(f"not usable: {name}")
            lines.append(f"            {why}")
        return "\n".join(lines)


def recommend(ratings: Ratings) -> Recommendation:
    """Apply the section 4 decision table to a dataset.

    Args:
        ratings: The dataset to classify.

    Returns:
        The recommended primary coefficient, what to report alongside it, and every table entry
        this design rules out together with the reason.
    """
    per_unit = ratings.observations_per_unit()
    balanced = bool(np.unique(per_unit).size == 1 and per_unit[0] >= 2)
    crossed = ratings.is_fully_crossed
    categorical = ratings.categories is not None
    k = ratings.n_raters

    also: list[tuple[str, str]] = []
    unavailable: list[tuple[str, str]] = []

    # -------------------------------------------------------------- Cohen's kappa
    if not categorical:
        unavailable.append(
            (
                "cohen",
                f"Cohen's kappa needs categorical data; this dataset is {ratings.level.value}. "
                "Bin the scores into categories if the coefficient is wanted for comparability.",
            )
        )
    elif k != 2:
        unavailable.append(
            ("cohen", f"Cohen's kappa is defined for exactly two raters; this design has {k}.")
        )
    else:
        partial = (
            ""
            if crossed
            else f" This pair is not fully crossed: it is computed over the "
            f"{int(np.sum(per_unit == 2))} unit(s) both raters rated, and the rest are dropped."
        )
        also.append(
            (
                "cohen" + ("(quadratic)" if ratings.level is Level.ORDINAL else ""),
                "the two-rater convention, reported for comparability with published numbers."
                + partial
                + " "
                + (
                    "Quadratic weights make near-misses count less than far-misses; note the "
                    "relation to ICC(2,1) is exact but n-dependent, ICC = n k_w / (n - 1 + k_w)."
                    if ratings.level is Level.ORDINAL
                    else "Watch its paradox: highly skewed marginals drive kappa toward 0 even "
                    "at 90% raw agreement, which is why p_o and p_e are reported with it."
                ),
            )
        )

    # -------------------------------------------------------------- Fleiss' kappa
    if not categorical:
        unavailable.append(
            (
                "fleiss",
                f"Fleiss' kappa needs categorical data; this dataset is {ratings.level.value}.",
            )
        )
    elif not balanced:
        unavailable.append(
            (
                "fleiss",
                "Fleiss' kappa requires the same number of ratings on every unit; this design "
                f"has {int(per_unit.min())}..{int(per_unit.max())}. Forcing a rectangle would "
                "change the question to 'do these raters agree on the subset everyone covered', "
                "and that subset is not random.",
            )
        )
    else:
        also.append(
            (
                "fleiss",
                "the convention for balanced categorical designs. It generalises Scott's pi, not "
                "Cohen's kappa: the marginal is pooled across raters rather than multiplied per "
                "rater."
                + (
                    " At two raters it *is* Scott's pi, so reading it next to Cohen's kappa "
                    "isolates how much the choice of marginal estimator alone moved the number."
                    if k == 2
                    else ""
                ),
            )
        )

    # -------------------------------------------------------------- Gwet's AC1
    if not categorical:
        unavailable.append(
            ("gwet_ac1", f"AC1 needs categorical data; this dataset is {ratings.level.value}.")
        )
    else:
        share = _modal_share(ratings)
        skewed = share >= SKEW_TRIGGER
        # AC1 is unweighted, so its comparator must be an unweighted coefficient this report
        # actually prints. Quadratic Cohen on ordinal pairs does not qualify.
        comparator_line: tuple[str, str] | None = None
        if k == 2 and ratings.level is Level.NOMINAL:
            comparator = "Cohen's kappa"
        elif balanced:
            comparator = "Fleiss' kappa"
        elif ratings.level is Level.NOMINAL:
            comparator = (
                "the primary alpha, which is nominal here and whose chance term, like kappa's, "
                "comes from the observed marginals (no unweighted kappa is usable on this design)"
            )
        else:
            comparator = (
                "alpha(nominal), printed alongside, whose chance term, like kappa's, comes from "
                "the observed marginals (no unweighted kappa is usable on this design)"
            )
            comparator_line = (
                "alpha(nominal)",
                "the unweighted counterpart of the primary, printed only as AC1's comparator: "
                "it ignores the scale's order exactly as AC1 does, so the gap between the two is "
                "mostly the chance terms disagreeing -- though AC1's category shares also count "
                "singly-rated units, and its observed agreement weights units equally where "
                "alpha weights them by rating count. It is not a second reading of the panel's "
                "reliability; the ordinal primary is.",
            )
        unweighted = (
            " AC1 is unweighted: on this ordinal scale a 1-versus-5 disagreement counts the "
            "same as a 4-versus-5 one."
            if ratings.level is Level.ORDINAL
            else ""
        )
        also.append(
            (
                "gwet_ac1",
                (
                    f"the modal category holds {share:.0%} of all ratings, past the "
                    f"{SKEW_TRIGGER:.0%} point where kappa's chance term collapses the "
                    f"coefficient while agreement is genuinely high. Read it against "
                    f"{comparator}; neither alone."
                    if skewed
                    else "a chance correction that does not collapse under skewed marginals. "
                    f"Marginals here are not badly skewed ({share:.0%} in the modal category), "
                    f"so expect it near {comparator} -- the divergence is the signal, not the "
                    "level."
                )
                + unweighted,
            )
        )
        if comparator_line is not None:
            also.append(comparator_line)

    # -------------------------------------------------------------- ICC
    if categorical:
        unavailable.append(
            (
                "icc",
                "the ICC treats scores as interval measurements; this dataset holds category "
                f"positions ({ratings.level.value}). Re-declare it at interval level -- "
                "as_interval() -- only if you will assert the categories are equally spaced.",
            )
        )
    elif not crossed:
        unavailable.append(
            (
                "icc",
                "ICC form 2 needs a balanced, fully crossed design; this one has "
                f"{ratings.n_observations} of {ratings.n_units * k} possible ratings.",
            )
        )
    elif k < 2 or ratings.n_units < 2:
        unavailable.append(
            (
                "icc",
                f"the ANOVA needs at least 2 units and 2 raters; this has {ratings.n_units} "
                f"and {k}.",
            )
        )
    else:
        also.append(
            (
                "icc",
                "form 2, absolute agreement. Its variance components are the reason to run it: "
                "they separate a systematic rater offset (fixable by recalibrating the scale "
                "anchors) from residual noise (fixable by averaging more samples). Alpha "
                "reports their sum.",
            )
        )

    # -------------------------------------------------------------- rank correlation
    if ratings.level is Level.NOMINAL:
        unavailable.append(
            (
                "spearman/kendall",
                "rank correlation needs an ordered scale; nominal categories have no order.",
            )
        )
    elif k != 2:
        unavailable.append(
            (
                "spearman/kendall",
                f"rank correlation is pairwise; this design has {k} raters. Compute it per pair "
                "with with_raters(), or use alpha for the whole panel.",
            )
        )
    else:
        also.append(
            (
                "spearman/kendall",
                "ASSOCIATION, NOT AGREEMENT. A judge scoring every item three points above the "
                "human consensus scores rho = 1.00 here and alpha near 0. Use these only if you "
                "rank or threshold with the judge; use alpha if you read its scores as absolute.",
            )
        )

    return Recommendation(
        shape=ratings.describe(),
        primary=f"alpha({ratings.level.value})",
        reason=_alpha_reason(ratings, balanced=balanced, crossed=crossed),
        also=tuple(also),
        unavailable=tuple(unavailable),
    )


def _alpha_reason(ratings: Ratings, *, balanced: bool, crossed: bool) -> str:
    """Explain why alpha is the primary, naming what about this design makes it necessary."""
    if not crossed:
        detail = (
            "This design is unbalanced, and alpha is the only coefficient here that is defined "
            "natively over it rather than by dropping units."
        )
    elif not balanced:
        detail = "Ratings per unit vary, which alpha handles natively."
    elif ratings.categories is not None:
        detail = (
            "The design is balanced, so the kappa family is admissible too; alpha still leads "
            "because it corrects for chance against the observed value distribution rather than "
            "per-rater marginals, and because the same estimator covers every measurement level."
        )
    else:
        detail = (
            "The design is balanced, so the ICC is admissible too; alpha still leads because the "
            "same estimator covers every measurement level."
        )
    if ratings.level is Level.ORDINAL:
        detail += (
            " Level is ordinal, so the difference function is squared rank distance: a 1-versus-5 "
            "disagreement costs more than a 4-versus-5 one."
        )
    return detail


def _modal_share(ratings: Ratings) -> float:
    """Return the share of all ratings falling in the most-used category."""
    counts = np.bincount(ratings.values.astype(np.intp), minlength=1)
    return float(counts.max() / counts.sum())
