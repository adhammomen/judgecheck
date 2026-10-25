"""Agreement coefficients.

Krippendorff's alpha is the default and the one to reach for; the kappas are here for
comparability with the literature, and the rank correlations are here because they answer a
different question that is constantly confused with agreement. ``DESIGN.md`` section 4 is the
decision table.
"""

from judgecheck.agreement.alpha import (
    MAX_DISTINCT_VALUES,
    AlphaResult,
    alpha,
    coincidence_matrix,
    difference_matrix,
)
from judgecheck.agreement.correlation import (
    CorrelationResult,
    kendall_tau_b,
    pearson,
    rank_correlations,
    rankdata,
    spearman,
)
from judgecheck.agreement.gwet import GwetResult, gwet_ac1
from judgecheck.agreement.icc import (
    ICCResult,
    as_interval,
    icc,
    icc_average,
    icc_single,
)
from judgecheck.agreement.kappa import KappaResult, Weighting, cohen_kappa, fleiss_kappa

__all__ = [
    "MAX_DISTINCT_VALUES",
    "AlphaResult",
    "CorrelationResult",
    "GwetResult",
    "ICCResult",
    "KappaResult",
    "Weighting",
    "alpha",
    "as_interval",
    "cohen_kappa",
    "coincidence_matrix",
    "difference_matrix",
    "fleiss_kappa",
    "gwet_ac1",
    "icc",
    "icc_average",
    "icc_single",
    "kendall_tau_b",
    "pearson",
    "rank_correlations",
    "rankdata",
    "spearman",
]
