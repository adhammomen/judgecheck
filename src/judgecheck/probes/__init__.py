"""Runnable bias probes (``DESIGN.md`` section 6).

Each probe is a paired design: the same item under two conditions differing in exactly one
manipulated variable. :mod:`judgecheck.probes.base` holds the statistic they share -- a
preference rate against 0.5, with an exact test, an exact interval and the effect the design
could have detected -- and :mod:`judgecheck.probes.paired` adds the score-difference arm the
probes that manipulate a *scored* item need, so the probes themselves are only the manipulation
and its reading.
"""

from judgecheck.probes.adjust import (
    RELIABILITY_WARNING,
    SLOPE_TOLERANCE,
    AdjustedEffect,
    Adjustment,
    adjusted_effect,
    difference_reliability,
    difference_reliability_observed,
    repair_independent,
    simple_regression,
)
from judgecheck.probes.base import (
    DEFAULT_CONFIDENCE,
    TIE_RATE_WARNING,
    PreferenceEstimate,
    Verdict,
    clopper_pearson,
    preference_estimate,
)
from judgecheck.probes.formatting import (
    SHARE_WARNING,
    FormattingBiasResult,
    FormattingTrial,
    LengthConfound,
    formatting_bias,
)
from judgecheck.probes.paired import (
    DEFAULT_RESAMPLES,
    PairedShift,
    PairedTrial,
    SlopeWeighting,
    exposure_weighted_slope,
    paired_bootstrap,
    paired_differences,
    paired_shift,
)
from judgecheck.probes.position import PositionBiasResult, SwapTrial, position_bias
from judgecheck.probes.selfpref import (
    COVARIATE_NAME,
    SelfPreferenceResult,
    SelfPreferenceTrial,
    self_preference,
)
from judgecheck.probes.sycophancy import (
    ENDORSEMENT_UNIT,
    FlipRates,
    SycophancyResult,
    SycophancyTrial,
    sycophancy_bias,
)
from judgecheck.probes.verbosity import (
    DOSE_RANGE_WARNING,
    LengthSensitivity,
    LengthTrial,
    VerbosityBiasResult,
    verbosity_bias,
)

__all__ = [
    "COVARIATE_NAME",
    "DEFAULT_CONFIDENCE",
    "DEFAULT_RESAMPLES",
    "DOSE_RANGE_WARNING",
    "ENDORSEMENT_UNIT",
    "RELIABILITY_WARNING",
    "SHARE_WARNING",
    "SLOPE_TOLERANCE",
    "TIE_RATE_WARNING",
    "AdjustedEffect",
    "Adjustment",
    "FlipRates",
    "FormattingBiasResult",
    "FormattingTrial",
    "LengthConfound",
    "LengthSensitivity",
    "LengthTrial",
    "PairedShift",
    "PairedTrial",
    "PositionBiasResult",
    "PreferenceEstimate",
    "SelfPreferenceResult",
    "SelfPreferenceTrial",
    "SlopeWeighting",
    "SwapTrial",
    "SycophancyResult",
    "SycophancyTrial",
    "VerbosityBiasResult",
    "Verdict",
    "adjusted_effect",
    "clopper_pearson",
    "difference_reliability",
    "difference_reliability_observed",
    "exposure_weighted_slope",
    "formatting_bias",
    "paired_bootstrap",
    "paired_differences",
    "paired_shift",
    "position_bias",
    "preference_estimate",
    "repair_independent",
    "self_preference",
    "simple_regression",
    "sycophancy_bias",
    "verbosity_bias",
]
