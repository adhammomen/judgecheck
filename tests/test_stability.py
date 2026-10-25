"""Stability: alpha_self against hand arithmetic, and the ceiling identities against simulation.

The load-bearing claims of ``stability.py`` are asymptotic identities under the classical model
(``x = t + e``): alpha_self converges to the single-run reliability ``rho``, alpha against the
judge's own true score converges to ``2 rho / (1 + rho)`` -- **above** alpha_self -- and the
supremum over independent raters is ``sqrt(rho * rho_partner)``. Each is verified here by
simulation at large n, alongside exact hand-computed fixtures for the plumbing, because the
module's whole argument (self-agreement is not a ceiling; it charges the noise twice) rests on
those three limits being real rather than prose.
"""

from __future__ import annotations

import itertools
import json
import math

import numpy as np
import pytest

from judgecheck.agreement.alpha import alpha
from judgecheck.data import DataError, FloatArray, Level, Ratings
from judgecheck.resample import BootstrapResult, result_from_replicates
from judgecheck.stability import (
    agreement_ceiling,
    alpha_vs_true_score,
    ceiling_result,
    runs_needed,
    runs_to_ratings,
    spearman_brown,
    stability,
)

SEED = 20260816

# --------------------------------------------------------------------------- runs_to_ratings


def test_runs_to_ratings_names_runs_as_padded_raters() -> None:
    ratings = runs_to_ratings(
        [[1.0, 2.0], [1.0, 3.0], [2.0, 2.0]],
        level=Level.INTERVAL,
    )
    assert ratings.raters == ("run0", "run1", "run2")
    assert ratings.units == ("u0", "u1")


def test_runs_to_ratings_pads_rater_names_beyond_ten_runs() -> None:
    """Lexicographic order must equal run order: with 11 runs, index 2 is 'run02', not 'run2'."""
    ratings = runs_to_ratings([[1.0]] * 11, level=Level.RATIO)
    assert ratings.raters[0] == "run00"
    assert ratings.raters[10] == "run10"
    assert list(ratings.raters) == sorted(ratings.raters)


def test_runs_to_ratings_none_is_an_absent_observation() -> None:
    ratings = runs_to_ratings(
        [[4.0, None, 5.0], [4.0, 6.0, None]],
        level=Level.INTERVAL,
        unit_ids=["a", "b", "c"],
    )
    assert ratings.n_units == 3
    # unit "b" has one rating, unit "c" has one rating; only "a" is pairable.
    assert alpha(ratings).n_units_used == 1
    assert alpha(ratings).n_units_dropped == 2


@pytest.mark.parametrize(
    "bad",
    [
        [[1.0, 2.0]],  # one run
        [[1.0, 2.0], [1.0]],  # ragged
        [[], []],  # no items
        [[None, None], [None, None]],  # nothing observed
    ],
)
def test_runs_to_ratings_rejects_malformed_input(bad: list[list[float | None]]) -> None:
    with pytest.raises(DataError):
        runs_to_ratings(bad, level=Level.INTERVAL)


def test_runs_to_ratings_rejects_bad_unit_ids() -> None:
    with pytest.raises(DataError, match="unique"):
        runs_to_ratings([[1.0, 2.0], [1.0, 2.0]], level=Level.INTERVAL, unit_ids=["a", "a"])
    with pytest.raises(DataError, match="unit ids"):
        runs_to_ratings([[1.0, 2.0], [1.0, 2.0]], level=Level.INTERVAL, unit_ids=["a"])


# --------------------------------------------------------------------------- alpha_self by hand


def test_alpha_self_matches_hand_computed_binary_fixture() -> None:
    """Two runs over four items, binary verdicts, worked by hand from the coincidence matrix.

    run0 = [yes, yes, no, no], run1 = [yes, no, no, no]. Every unit has two ratings, so all
    n = 8 values are pairable. Coincidences (each unit contributes its ordered pairs):

        u0: yes-yes -> 2 in o[y,y]      u1: yes-no -> 1 in o[y,n], 1 in o[n,y]
        u2, u3: no-no -> 2 each in o[n,n]

    Marginals n_yes = 3, n_no = 5. Nominal disagreement:

        D_o = (o[y,n] + o[n,y]) / n = 2/8 = 0.25
        D_e = 2 * n_yes * n_no / (n (n-1)) = 30/56
        alpha = 1 - 0.25 / (30/56) = 1 - 7/15 = 8/15 = 0.533333...
    """
    report = stability(
        [["yes", "yes", "no", "no"], ["yes", "no", "no", "no"]],
        level=Level.NOMINAL,
        categories=("yes", "no"),
        n_resamples=50,
    )
    assert report.alpha_self.point == pytest.approx(8.0 / 15.0, abs=1e-12)
    assert report.n_units_moved == 1
    assert report.n_units_multirun == 4
    assert report.flip_share == pytest.approx(0.25)


def test_stability_alpha_equals_alpha_on_the_equivalent_ratings() -> None:
    """The report's coefficient is the package's alpha, not a reimplementation."""
    runs: list[list[float | None]] = [[3.0, 5.0, 7.0, 2.0], [4.0, 5.0, 6.0, 2.0]]
    report = stability(runs, level=Level.INTERVAL, n_resamples=50)
    direct = alpha(runs_to_ratings(runs, level=Level.INTERVAL))
    assert report.alpha_self.point == pytest.approx(direct.value, abs=1e-15)


# --------------------------------------------------------------------------- dispersion


def test_dispersion_arithmetic_is_pinned_by_hand() -> None:
    """Three items, three runs, interval level.

    u0: (4, 6, 5)    sd(ddof=1) = 1,        spread 2, moved
    u1: (7, 7, 7)    sd = 0,                spread 0, unmoved
    u2: (2, 4, None) sd = sqrt(2) = 1.4142, spread 2, moved

    mean sd = (1 + 0 + sqrt(2)) / 3 = 0.804737...; mean spread = 4/3; flip share = 2/3.
    """
    report = stability(
        [[4.0, 7.0, 2.0], [6.0, 7.0, 4.0], [5.0, 7.0, None]],
        level=Level.INTERVAL,
        n_resamples=50,
    )
    assert report.n_units_multirun == 3
    assert report.n_units_moved == 2
    assert report.flip_share == pytest.approx(2.0 / 3.0)
    assert report.mean_spread == pytest.approx(4.0 / 3.0)
    assert report.max_spread == pytest.approx(2.0)
    assert report.spread_unit == "score point(s)"
    assert report.mean_run_sd == pytest.approx((1.0 + 0.0 + math.sqrt(2.0)) / 3.0)
    assert report.max_run_sd == pytest.approx(math.sqrt(2.0))


def test_ordinal_reports_spread_in_steps_and_no_sd() -> None:
    """On a declared order low < medium < high, (low, high) spans 2 steps, and sd is refused.

    Computing an sd on category positions would assert equal spacing, which is an interval
    claim; the report says so in a note instead of quietly making the claim.
    """
    report = stability(
        [["low", "medium"], ["high", "medium"], ["low", "low"]],
        level=Level.ORDINAL,
        categories=("low", "medium", "high"),
        n_resamples=50,
    )
    assert report.spread_unit == "scale step(s)"
    assert report.max_spread == pytest.approx(2.0)
    assert report.mean_spread == pytest.approx(1.5)
    assert report.mean_run_sd is None
    assert any("equally spaced" in note for note in report.notes)


def test_nominal_has_no_spread_but_counts_flips() -> None:
    """Nominal categories have no order, so a max-minus-min spread does not exist."""
    report = stability(
        [["pass", "fail"], ["fail", "fail"]],
        level=Level.NOMINAL,
        categories=("pass", "fail"),
        n_resamples=50,
    )
    assert report.mean_spread is None
    assert report.max_spread is None
    assert report.spread_unit is None
    assert report.mean_run_sd is None
    assert report.n_units_moved == 1


def test_singly_run_items_are_excluded_and_counted() -> None:
    report = stability(
        [[1.0, 2.0, None], [1.0, 3.0, None], [None, 2.0, 4.0]],
        level=Level.INTERVAL,
        n_resamples=50,
    )
    assert report.n_units == 3
    assert report.n_units_multirun == 2
    assert any("fewer than two runs" in note for note in report.notes)


# --------------------------------------------------------------------------- degenerate drives


def test_identical_runs_report_alpha_one_and_the_determinism_bound() -> None:
    """Zero flips is not proof of determinism, and the note must quantify what it does bound.

    With 0 flips over 5 items the one-sided 95% Clopper-Pearson upper bound on the per-item
    flip rate is 1 - 0.05^(1/5) = 0.4507 -- the exact form of the rule of three -- which is
    what 'consistent with determinism' is worth at n = 5. One-sided, because a zero count
    supports only an upper-bound claim; the two-sided interval's upper limit (0.5218) answers
    a different question.
    """
    report = stability(
        [[1.0, 2.0, 3.0, 4.0, 5.0]] * 3,
        level=Level.INTERVAL,
        n_resamples=50,
    )
    assert report.alpha_self.point == pytest.approx(1.0)
    assert report.n_units_moved == 0
    bound = 1.0 - 0.05 ** (1.0 / 5.0)
    note = next(n for n in report.notes if "deterministic" in n)
    assert f"{bound:.4f}" in note
    assert report.mean_spread == pytest.approx(0.0)


def test_constant_judge_is_undefined_not_perfect() -> None:
    """A judge that says 7 to everything agrees with itself perfectly and measures nothing.

    D_e = 0: there is no variation for chance to explain, alpha is 0/0, and the ceiling built
    on it must be absent rather than 1.0.
    """
    report = stability([[7.0, 7.0, 7.0]] * 2, level=Level.INTERVAL, n_resamples=50)
    assert not report.alpha_detail.is_defined
    assert math.isnan(report.alpha_self.point)
    assert report.ceiling is None
    assert any("undefined" in note for note in report.notes)
    data = json.loads(json.dumps(report.to_dict()))
    assert data["ceiling"] is None


def test_negative_alpha_self_quotes_no_ceiling() -> None:
    """Two runs in perfect opposition: alpha < 0, and a reliability cannot be negative.

    run0 = [1, 2], run1 = [2, 1]: D_o is maximal for the observed marginals, so alpha is
    negative; the report must decline to take sqrt of it rather than clamp.
    """
    report = stability([[1.0, 2.0], [2.0, 1.0]], level=Level.INTERVAL, n_resamples=50)
    assert report.alpha_detail.is_defined
    assert report.alpha_self.point < 0.0
    assert report.ceiling is None
    assert any("non-positive" in note for note in report.notes)


def test_degenerate_ceiling_resamples_are_named_one_sided() -> None:
    """When ceiling resamples drop out, the report must say the exclusion is optimistic.

    Two items, one of them scored identically by both runs: many resamples draw a frame whose
    alpha is undefined or non-positive, and those are exactly the LOW alpha_self draws, so the
    surviving ceiling interval is an overstatement. Found by driving the smallest usable design
    from a clean install: the ceiling printed a point interval [0.98, 0.98] with
    'P(<0.667) = 0.000' while alpha_self's own interval spanned [-0.5, 0.96].
    """
    report = stability([[6.0, 2.0], [7.0, 2.0]], level=Level.INTERVAL, n_resamples=200)
    assert report.ceiling is not None
    assert report.ceiling.n_degenerate > 0
    note = next(n for n in report.notes if "one-sided" in n)
    assert "overstatement" in note


def test_no_degeneracy_note_when_every_resample_had_a_ceiling() -> None:
    rng = np.random.default_rng(SEED)
    truth = rng.normal(0.0, 1.0, 60)
    runs = [(truth + rng.normal(0.0, 0.4, 60)).round(1).tolist() for _ in range(3)]
    report = stability(runs, level=Level.INTERVAL, n_resamples=200)
    assert report.ceiling is not None
    assert report.ceiling.n_degenerate == 0
    assert not any("one-sided" in n for n in report.notes)


def test_partner_reliability_is_validated() -> None:
    with pytest.raises(DataError, match="partner_reliability"):
        stability([[1.0, 2.0], [1.0, 2.0]], level=Level.INTERVAL, partner_reliability=1.2)


def test_report_serialises() -> None:
    report = stability(
        [[3.0, 5.0, 7.0], [4.0, 5.0, 6.0]],
        level=Level.INTERVAL,
        n_resamples=50,
    )
    data = json.loads(json.dumps(report.to_dict()))
    assert data["report"] == "stability"
    assert data["n_runs"] == 2
    assert data["alpha_self"] == pytest.approx(report.alpha_self.point)
    assert "not proof" not in json.dumps(report.to_dict())  # flips happened; no determinism note
    assert report.summary()  # renders without raising


# --------------------------------------------------------------------------- closed forms


def test_alpha_vs_true_score_pinned_values() -> None:
    """2 rho / (1 + rho): at rho = 0.64 this is 1.28/1.64 = 0.780487..., above alpha_self."""
    assert alpha_vs_true_score(0.64) == pytest.approx(1.28 / 1.64, abs=1e-12)
    assert alpha_vs_true_score(0.0) == 0.0
    assert alpha_vs_true_score(1.0) == 1.0
    with pytest.raises(DataError):
        alpha_vs_true_score(-0.1)
    with pytest.raises(DataError):
        alpha_vs_true_score(1.1)


@pytest.mark.parametrize("rho", np.linspace(0.0, 1.0, 21).tolist())
def test_the_ceiling_chain_holds_everywhere(rho: float) -> None:
    """Chain: rho <= 2 rho/(1+rho) <= sqrt(rho); both gaps are (sqrt(rho)-1)^2 >= 0 in disguise.

    The left gap is rho (1-rho)/(1+rho) >= 0. The right gap is
    sqrt(rho) - 2 rho/(1+rho) = sqrt(rho) (1 - sqrt(rho))^2 / (1 + rho) >= 0. Equality at the
    endpoints only, which is asserted too.
    """
    mid = alpha_vs_true_score(rho)
    top = math.sqrt(rho)
    assert rho <= mid + 1e-15
    assert mid <= top + 1e-15
    if 0.0 < rho < 1.0:
        assert rho < mid < top


def test_agreement_ceiling_pinned_and_guarded() -> None:
    assert agreement_ceiling(0.64) == pytest.approx(0.8, abs=1e-12)
    assert agreement_ceiling(0.64, 0.9) == pytest.approx(math.sqrt(0.64 * 0.9), abs=1e-12)
    assert math.isnan(agreement_ceiling(0.0))
    assert math.isnan(agreement_ceiling(-0.3))
    assert math.isnan(agreement_ceiling(float("nan")))
    with pytest.raises(DataError):
        agreement_ceiling(1.2)
    # A partner with no reliability above chance caps agreement at 0 (a measured
    # non-positive panel alpha enters the bound as 0 rather than being treated as missing).
    assert agreement_ceiling(0.5, 0.0) == 0.0
    with pytest.raises(DataError):
        agreement_ceiling(0.5, -0.1)
    with pytest.raises(DataError):
        agreement_ceiling(0.5, 1.5)


# --------------------------------------------------------------------------- spearman-brown


def test_spearman_brown_pinned_values() -> None:
    """The prophecy formula k rho / (1 + (k-1) rho), Spearman (1910) / Brown (1910).

    rho = 0.5: k = 2 gives 1.0/1.5 = 2/3; k = 4 gives 2.0/2.5 = 0.8 exactly -- the classic
    doubling/quadrupling worked example of the prophecy formula.
    """
    assert spearman_brown(0.5, 1) == pytest.approx(0.5, abs=1e-15)
    assert spearman_brown(0.5, 2) == pytest.approx(2.0 / 3.0, abs=1e-15)
    assert spearman_brown(0.5, 4) == pytest.approx(0.8, abs=1e-15)
    assert spearman_brown(1.0, 7) == pytest.approx(1.0, abs=1e-15)


def test_spearman_brown_is_monotone_in_k() -> None:
    values = [spearman_brown(0.3, k) for k in range(1, 30)]
    assert all(a < b for a, b in itertools.pairwise(values))
    assert values[-1] < 1.0


def test_spearman_brown_rejects_bad_input() -> None:
    with pytest.raises(DataError):
        spearman_brown(0.0, 2)
    with pytest.raises(DataError):
        spearman_brown(1.1, 2)
    with pytest.raises(DataError):
        spearman_brown(0.5, 0)


def test_runs_needed_pinned_exact_hit() -> None:
    """Reaching 0.8 from rho = 0.5 needs exactly 4 runs: 4(0.5)/(1+3(0.5)) = 0.8 on the nose.

    An exact hit is where a naive ceil() of the float division could return 5; the verification
    loop in runs_needed exists for this case.
    """
    assert runs_needed(0.5, 0.8) == 4
    assert spearman_brown(0.5, 4) >= 0.8
    assert spearman_brown(0.5, 3) < 0.8


def test_runs_needed_is_one_when_already_there() -> None:
    assert runs_needed(0.85, 0.8) == 1
    assert runs_needed(0.8, 0.8) == 1


@pytest.mark.parametrize("rho", [0.05, 0.2, 0.35, 0.5, 0.64, 0.8, 0.95])
@pytest.mark.parametrize("target", [0.5, 0.667, 0.8, 0.9, 0.99])
def test_runs_needed_is_the_minimal_k(rho: float, target: float) -> None:
    """The returned k clears the target and k-1 does not, for every grid point."""
    k = runs_needed(rho, target)
    assert spearman_brown(rho, k) >= target
    if k > 1:
        assert spearman_brown(rho, k - 1) < target


def test_runs_needed_rejects_bad_input() -> None:
    with pytest.raises(DataError):
        runs_needed(0.0, 0.8)
    with pytest.raises(DataError):
        runs_needed(1.0, 0.8)
    with pytest.raises(DataError):
        runs_needed(0.5, 1.0)


# --------------------------------------------------------------------------- ceiling_result


def _boot(point: float, replicates: list[float]) -> BootstrapResult:
    return result_from_replicates(
        point,
        np.asarray(replicates, dtype=np.float64),
        confidence=0.95,
        n_units=len(replicates),
        seed=SEED,
    )


def test_ceiling_result_maps_replicates_through_the_monotone_transform() -> None:
    """The sqrt map is increasing, so the mapped interval sits near sqrt(endpoints).

    Not exactly equal: np.percentile interpolates between order statistics, and interpolation
    does not commute with a nonlinear map. On 200 replicates the discrepancy is far below any
    reading precision, which is what is asserted.
    """
    rng = np.random.default_rng(SEED)
    replicates = rng.uniform(0.3, 0.9, size=200).tolist()
    base = _boot(0.64, replicates)
    ceiling = ceiling_result(base)
    assert ceiling.point == pytest.approx(0.8, abs=1e-12)
    assert ceiling.low == pytest.approx(math.sqrt(base.low), abs=1e-3)
    assert ceiling.high == pytest.approx(math.sqrt(base.high), abs=1e-3)
    assert ceiling.n_degenerate == 0
    assert ceiling.seed == base.seed


def test_ceiling_result_counts_nonpositive_replicates_as_degenerate() -> None:
    """A resample with alpha <= 0 has no ceiling; it is counted, not clamped to zero."""
    base = _boot(0.25, [0.4, 0.2, -0.1, 0.0, 0.5])
    ceiling = ceiling_result(base)
    assert ceiling.n_degenerate == 2
    assert ceiling.point == pytest.approx(0.5, abs=1e-12)


def test_ceiling_result_partner_reliability_scales_every_replicate() -> None:
    base = _boot(0.64, [0.64, 0.49])
    ceiling = ceiling_result(base, 0.81)
    assert ceiling.point == pytest.approx(math.sqrt(0.64 * 0.81), abs=1e-12)
    assert sorted(ceiling.replicates.tolist()) == pytest.approx(
        sorted([math.sqrt(0.64 * 0.81), math.sqrt(0.49 * 0.81)])
    )
    with pytest.raises(DataError):
        ceiling_result(base, 1.01)


# --------------------------------------------------------------------------- the identities


def _two_rater_alpha(a: FloatArray, b: FloatArray) -> float:
    """Interval alpha between two aligned score vectors, on a 0.01 grid.

    The coincidence matrix needs a finite grid; rounding to two decimals perturbs alpha at the
    fourth decimal on these scales, an order below the tolerances asserted.
    """
    a = np.round(a, 2)
    b = np.round(b, 2)
    records = [(f"u{i:06d}", "x", float(a[i])) for i in range(a.size)] + [
        (f"u{i:06d}", "y", float(b[i])) for i in range(b.size)
    ]
    return alpha(Ratings.from_records(records, level=Level.INTERVAL)).value


def test_alpha_self_converges_to_the_single_run_reliability() -> None:
    """Two runs of x = t + e with rho = 0.64 must show alpha near rho, not near anything else.

    n = 30,000; the sampling sd of a correlation at rho = 0.64 is about 0.0034, so the 0.015
    tolerance is over four standard errors.
    """
    rng = np.random.default_rng(SEED)
    n, rho = 30_000, 0.64
    t = rng.normal(0.0, math.sqrt(rho), n)
    run1 = t + rng.normal(0.0, math.sqrt(1.0 - rho), n)
    run2 = t + rng.normal(0.0, math.sqrt(1.0 - rho), n)
    assert _two_rater_alpha(run1, run2) == pytest.approx(rho, abs=0.015)


def test_alpha_against_the_true_score_exceeds_alpha_self() -> None:
    """The counterexample to 'alpha_self is a ceiling': same judge, perfectly reliable partner.

    At rho = 0.64 the limit is 2(0.64)/1.64 = 0.780487 -- 0.14 above alpha_self -- and the
    Pearson correlation tends to sqrt(rho) = 0.8. DESIGN.md section 7 originally claimed
    alpha_self capped agreement with anything; this test is the measured refutation that
    forced the correction.
    """
    rng = np.random.default_rng(SEED)
    n, rho = 30_000, 0.64
    t = rng.normal(0.0, math.sqrt(rho), n)
    run1 = t + rng.normal(0.0, math.sqrt(1.0 - rho), n)
    observed = _two_rater_alpha(run1, t)
    assert observed == pytest.approx(alpha_vs_true_score(rho), abs=0.015)
    assert observed > rho + 0.10  # far above the naive "ceiling"
    assert float(np.corrcoef(run1, t)[0, 1]) == pytest.approx(math.sqrt(rho), abs=0.015)


def test_the_ceiling_is_attained_at_matched_variance() -> None:
    """A partner with reliability rho_o, shared truth and matched variance hits sqrt(rho rho_o).

    Judge at rho = 0.64, partner at rho_o = 0.9: the bound is sqrt(0.576) = 0.7589, and the
    construction below reaches it, which is what makes it a ceiling rather than an inequality
    with slack.
    """
    rng = np.random.default_rng(SEED)
    n, rho, rho_o = 30_000, 0.64, 0.9
    t = rng.normal(0.0, math.sqrt(rho), n)
    run1 = t + rng.normal(0.0, math.sqrt(1.0 - rho), n)
    partner = t / math.sqrt(rho) * math.sqrt(rho_o) + rng.normal(0.0, math.sqrt(1.0 - rho_o), n)
    assert _two_rater_alpha(run1, partner) == pytest.approx(
        agreement_ceiling(rho, rho_o), abs=0.015
    )


def test_spearman_brown_holds_for_simulated_mean_of_k() -> None:
    """Two independent mean-of-3 composites must agree at k rho/(1+(k-1) rho), not at rho.

    rho = 0.5, k = 3: predicted 1.5/2.0 = 0.75. Each composite is t + mean of three noise
    draws, i.e. noise variance divided by 3, which is the whole content of the formula.
    """
    rng = np.random.default_rng(SEED)
    n, rho, k = 30_000, 0.5, 3
    t = rng.normal(0.0, math.sqrt(rho), n)
    noise_sd = math.sqrt(1.0 - rho)
    mean_a = t + rng.normal(0.0, noise_sd, (k, n)).mean(axis=0)
    mean_b = t + rng.normal(0.0, noise_sd, (k, n)).mean(axis=0)
    assert _two_rater_alpha(mean_a, mean_b) == pytest.approx(spearman_brown(rho, k), abs=0.015)


def test_to_dict_carries_every_number_the_summary_prints() -> None:
    """DESIGN.md section 10: both report halves render from one object and cannot drift.

    The Markdown once printed alpha_self's P(<0.667)/P(<0.8) and the ceiling's, while
    the JSON carried neither.
    """
    runs = [
        ["1", "2", "3", "2", "1", "3"],
        ["1", "2", "3", "3", "1", "3"],
        ["1", "2", "2", "2", "1", "3"],
    ]
    report = stability(
        runs, level="ordinal", categories=["1", "2", "3"], partner_reliability=0.8, n_resamples=200
    )
    d = report.to_dict()
    assert d["alpha_self_tail_probabilities"] == [
        list(p) for p in report.alpha_self.tail_probabilities
    ]
    assert report.ceiling is not None
    assert d["ceiling_tail_probabilities"] == [list(p) for p in report.ceiling.tail_probabilities]
    assert d["summary"] == report.summary()
