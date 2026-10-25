"""The report layer: file format validation, section wiring, and the two renderings.

``report.py`` computes nothing new — every statistic it emits is produced by a function tested
elsewhere against worked examples — so what these tests pin is different: that the file format
rejects every malformed input loudly, that each section is wired to the *same* computation a
caller would reach by hand (asserted by equality against direct calls, not by re-deriving the
numbers), and that both renderings come out of one object with no ``NaN`` reaching the JSON.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from judgecheck.agreement import alpha
from judgecheck.calibration import reliability_curve
from judgecheck.data import DataError, Level, Ratings
from judgecheck.report import (
    KNOWN_PROBES,
    AlphaBlock,
    JudgeReport,
    build_report,
    load_probe_file,
    load_ratings_file,
    parse_ratings_file,
    write_report,
)
from judgecheck.stability import stability

SEED = 20260816
B = 100  # resamples: enough to exercise every bootstrap path, small enough to keep tests fast

#: Truth for the canonical eight-unit fixture. Values vary enough that every coefficient in
#: the report is defined.
TRUTH = ["1", "1", "2", "2", "3", "3", "1", "3"]


def payload(**overrides: object) -> dict[str, Any]:
    """Return the canonical small ratings file: one judge with two runs, two humans.

    judge:j#run1 and human:a score the truth exactly; judge:j#run2 flips unit u0 to "2";
    human:b flips u7 to "2". Overrides replace top-level keys; a ``None`` override deletes
    the key.
    """
    records = []
    for i, t in enumerate(TRUTH):
        unit = f"u{i}"
        records.append({"unit": unit, "rater": "judge:j#run1", "value": t})
        records.append({"unit": unit, "rater": "judge:j#run2", "value": "2" if i == 0 else t})
        records.append({"unit": unit, "rater": "human:a", "value": t})
        records.append({"unit": unit, "rater": "human:b", "value": "2" if i == 7 else t})
    base: dict[str, Any] = {
        "level": "ordinal",
        "categories": ["1", "2", "3"],
        "roles": {"judge:j": "judge", "human:a": "human", "human:b": "human"},
        "scale": {"judge": [1, 3], "human": [1, 3]},
        "ratings": records,
    }
    for key, value in overrides.items():
        if value is None:
            base.pop(key, None)
        else:
            base[key] = value
    return base


def build(
    payload_dict: dict[str, Any],
    *,
    probes: tuple[tuple[str, dict[str, object]], ...] = (),
    n_resamples: int = B,
    seed: int = SEED,
) -> JudgeReport:
    file = parse_ratings_file(payload_dict, source="test.json")
    return build_report(file, probes=probes, n_resamples=n_resamples, seed=seed)


# --------------------------------------------------------------------------- parsing


def test_parse_canonical_file() -> None:
    file = parse_ratings_file(payload(), source="test.json")
    assert file.source == "test.json"
    assert file.roles_declared
    assert file.scale is not None and file.scale.is_identity
    assert [r.base for r in file.raters] == ["human:a", "human:b", "judge:j"]
    judge = file.raters[2]
    assert judge.role == "judge"
    assert judge.runs == ("judge:j#run1", "judge:j#run2")
    assert judge.first_run == "judge:j#run1"
    assert file.ratings.n_units == 8
    assert file.ratings.n_raters == 4  # runs are distinct raters in the full dataset


def test_parse_accepts_integer_values_for_declared_string_categories() -> None:
    """JSON numbers and their string labels are the same category (data.py's _as_label rule)."""
    p = payload()
    p["ratings"][0]["value"] = 1  # was "1"
    file = parse_ratings_file(p, source="test.json")
    assert file.ratings.n_observations == 32


def test_parse_rejects_unknown_top_level_key() -> None:
    with pytest.raises(DataError, match=r"unknown key\(s\) \['scales'\]"):
        parse_ratings_file(payload(scales={"judge": [1, 3]}), source="t")


def test_parse_rejects_non_object_payload() -> None:
    with pytest.raises(DataError, match="must be a JSON object"):
        parse_ratings_file([1, 2], source="t")


def test_parse_requires_level_and_ratings() -> None:
    with pytest.raises(DataError, match="must declare 'level'"):
        parse_ratings_file(payload(level=None), source="t")
    with pytest.raises(DataError, match="'ratings'"):
        parse_ratings_file(payload(ratings=None), source="t")
    with pytest.raises(DataError, match="must be a list"):
        parse_ratings_file(payload(ratings="not-a-list"), source="t")


def test_parse_rejects_malformed_records() -> None:
    with pytest.raises(DataError, match="missing"):
        parse_ratings_file(payload(ratings=[{"unit": "u0", "rater": "a"}]), source="t")
    with pytest.raises(DataError, match="must be a"):
        parse_ratings_file(payload(ratings=["u0,a,1"]), source="t")
    with pytest.raises(DataError, match="string or a number"):
        parse_ratings_file(
            payload(ratings=[{"unit": "u0", "rater": "a", "value": True}]), source="t"
        )


def test_parse_rejects_non_string_categories() -> None:
    with pytest.raises(DataError, match="list of strings"):
        parse_ratings_file(payload(categories=[1, 2, 3]), source="t")


def test_parse_requires_categories_at_ordinal_level() -> None:
    """An ordinal file must declare its scale: the data cannot say which points exist.

    Inferred from the data, a 1-10 rubric nobody scored 6 or 7 on becomes
    an eight-point scale, and quadratic-weighted kappa moves (0.9871 declared, 0.9764 inferred)
    while alpha does not. The file format is strict everywhere else
    already; the one fact an ordinal level asserts is not the place to guess.
    """
    with pytest.raises(DataError, match="must declare 'categories'"):
        parse_ratings_file(payload(categories=None), source="t")


def test_parse_rejects_malformed_run_suffixes() -> None:
    with pytest.raises(DataError, match="both halves must be non-empty"):
        parse_ratings_file(
            payload(ratings=[{"unit": "u0", "rater": "a#", "value": "1"}]), source="t"
        )
    with pytest.raises(DataError, match="both halves must be non-empty"):
        parse_ratings_file(
            payload(ratings=[{"unit": "u0", "rater": "#run1", "value": "1"}]), source="t"
        )


def test_parse_rejects_bare_rater_next_to_suffixed_runs() -> None:
    records = [
        {"unit": "u0", "rater": "j", "value": "1"},
        {"unit": "u0", "rater": "j#run1", "value": "1"},
        {"unit": "u1", "rater": "k", "value": "2"},
    ]
    with pytest.raises(DataError, match="appears both bare and with run suffixes"):
        parse_ratings_file(payload(ratings=records, roles=None, scale=None), source="t")


def test_run_order_is_length_then_lexicographic() -> None:
    """'run2' must precede 'run10'; plain lexicographic order would reverse them."""
    records = [
        {"unit": "u0", "rater": "j#run10", "value": "1"},
        {"unit": "u0", "rater": "j#run2", "value": "2"},
        {"unit": "u1", "rater": "j#run2", "value": "1"},
    ]
    file = parse_ratings_file(payload(ratings=records, roles=None, scale=None), source="t")
    assert file.raters[0].runs == ("j#run2", "j#run10")
    assert file.raters[0].first_run == "j#run2"


def test_roles_must_be_known_and_cover_every_rater_exactly() -> None:
    bad = payload()
    bad["roles"]["judge:j"] = "referee"
    with pytest.raises(DataError, match="not recognised"):
        parse_ratings_file(bad, source="t")

    missing = payload()
    del missing["roles"]["human:b"]
    with pytest.raises(DataError, match=r"missing rater\(s\) \['human:b'\]"):
        parse_ratings_file(missing, source="t")

    extra = payload()
    extra["roles"]["human:zed"] = "human"
    with pytest.raises(DataError, match=r"\['human:zed'\].*no ratings"):
        parse_ratings_file(extra, source="t")

    with pytest.raises(DataError, match="'roles' must be an object"):
        parse_ratings_file(payload(roles=["judge:j"]), source="t")


def test_roles_map_full_run_names_are_rejected() -> None:
    """Roles bind to base raters; naming a run is the error the message calls out."""
    p = payload()
    del p["roles"]["judge:j"]
    p["roles"]["judge:j#run1"] = "judge"
    with pytest.raises(DataError, match="Run suffixes do not belong"):
        parse_ratings_file(p, source="t")


def test_scale_block_validation() -> None:
    with pytest.raises(DataError, match="must declare 'human'"):
        parse_ratings_file(payload(scale={"judge": [1, 3]}), source="t")
    with pytest.raises(DataError, match=r"unknown key\(s\) \['rubric'\]"):
        parse_ratings_file(
            payload(scale={"judge": [1, 3], "human": [1, 3], "rubric": 1}), source="t"
        )
    with pytest.raises(DataError, match=r"\[low, high\] pair"):
        parse_ratings_file(payload(scale={"judge": [1, 2, 3], "human": [1, 3]}), source="t")
    with pytest.raises(DataError, match=r"\[low, high\] pair"):
        parse_ratings_file(payload(scale={"judge": [1, True], "human": [1, 3]}), source="t")
    with pytest.raises(DataError, match="positive width"):
        parse_ratings_file(payload(scale={"judge": [3, 1], "human": [1, 3]}), source="t")
    with pytest.raises(DataError, match="'scale' must be an object"):
        parse_ratings_file(payload(scale=[1, 3]), source="t")


def test_about_must_be_a_string() -> None:
    with pytest.raises(DataError, match="'about' must be a string"):
        parse_ratings_file(payload(about=42), source="t")
    file = parse_ratings_file(payload(about="recorded by hand"), source="t")
    assert file.about == "recorded by hand"


def test_load_ratings_file_reads_disk_and_records_basename(tmp_path: Path) -> None:
    target = tmp_path / "my_ratings.json"
    target.write_text(json.dumps(payload()), encoding="utf-8")
    file = load_ratings_file(target)
    assert file.source == "my_ratings.json"
    assert file.ratings.n_units == 8


def test_load_ratings_file_rejects_invalid_json(tmp_path: Path) -> None:
    target = tmp_path / "broken.json"
    target.write_text("{not json", encoding="utf-8")
    with pytest.raises(DataError, match="not valid JSON"):
        load_ratings_file(target)


# --------------------------------------------------------------------------- views


def test_distinct_view_uses_first_run_and_renames_to_base() -> None:
    file = parse_ratings_file(payload(), source="t")
    distinct = file.distinct_view()
    assert distinct.raters == ("human:a", "human:b", "judge:j")
    # The judge's row must equal run1's row: u0 is "1" in run1 and "2" in run2.
    matrix = distinct.matrix()
    judge_row = matrix[distinct.raters.index("judge:j")]
    assert distinct.categories is not None
    assert distinct.categories[int(judge_row[distinct.units.index("u0")])] == "1"


def test_distinct_view_alpha_equals_hand_built_first_run_dataset() -> None:
    """The wiring claim: the report's agreement input is exactly the first-run dataset."""
    file = parse_ratings_file(payload(), source="t")
    by_hand = Ratings.from_records(
        [
            (f"u{i}", rater, value)
            for i, t in enumerate(TRUTH)
            for rater, value in [
                ("judge:j", t),
                ("human:a", t),
                ("human:b", "2" if i == 7 else t),
            ]
        ],
        level=Level.ORDINAL,
        categories=("1", "2", "3"),
    )
    assert alpha(file.distinct_view()).value == pytest.approx(alpha(by_hand).value, abs=0)


def test_view_subset() -> None:
    file = parse_ratings_file(payload(), source="t")
    humans = file.view(["human:a", "human:b"])
    assert humans.raters == ("human:a", "human:b")
    assert humans.n_units == 8


def test_runs_of_aligns_with_units_and_marks_missing() -> None:
    p = payload()
    p["ratings"] = [
        r for r in p["ratings"] if not (r["rater"] == "judge:j#run2" and r["unit"] == "u3")
    ]
    file = parse_ratings_file(p, source="t")
    judge = next(r for r in file.raters if r.base == "judge:j")
    runs = file.runs_of(judge)
    assert len(runs) == 2 and len(runs[0]) == 8
    assert runs[1][file.ratings.units.index("u3")] is None
    assert runs[0][file.ratings.units.index("u3")] == "2"


# --------------------------------------------------------------------------- build_report


def test_full_report_sections_and_strict_json() -> None:
    report = build(payload())
    assert report.agreement.overall.boot is not None
    assert report.agreement.human_panel.boot is not None
    assert len(report.agreement.judge_vs_panel) == 1
    assert len(report.stability.entries) == 1
    assert len(report.calibration.entries) == 1
    assert report.probes.measured == ()
    assert len(report.probes.not_measured) == len(KNOWN_PROBES)
    # Strict JSON: allow_nan=False raises on any NaN that leaked through.
    text = json.dumps(report.to_dict(), allow_nan=False)
    assert json.loads(text)["report"] == "judgecheck"


def test_single_judge_full_roster_reuses_the_overall_alpha() -> None:
    """The same computation must not be presented twice as if it were two measurements.

    One judge plus the humans is the whole roster, so the joint alpha is the overall alpha.
    """
    report = build(payload())
    block = report.agreement.judge_vs_panel[0]
    assert block.boot is report.agreement.overall.boot
    assert block.note is not None and "identical to the all-raters line" in block.note


def test_two_judges_get_their_own_panel_alphas() -> None:
    p = payload()
    p["ratings"] += [{"unit": f"u{i}", "rater": "judge:k", "value": t} for i, t in enumerate(TRUTH)]
    p["roles"]["judge:k"] = "judge"
    report = build(p)
    labels = [b.label for b in report.agreement.judge_vs_panel]
    assert labels == ["judge:j with the human panel", "judge:k with the human panel"]
    for block in report.agreement.judge_vs_panel:
        assert block.boot is not None
        assert block.boot is not report.agreement.overall.boot
        assert set(block.raters) < set(report.agreement.overall.raters)


def test_companions_cover_every_recommendation() -> None:
    """Every coefficient the decision table recommends must be computed.

    A recommendation with no matching dispatch would silently drop a line from the report.
    """
    report = build(payload())
    assert {c.name for c in report.agreement.companions} == {
        name for name, _ in report.recommendation.also
    }
    assert all(c.summary for c in report.agreement.companions)


def test_companions_two_rater_ordinal_includes_kappa_and_rank() -> None:
    records = [
        {"unit": f"u{i}", "rater": rater, "value": t}
        for i, t in enumerate(TRUTH)
        for rater, t in [("a", t), ("b", TRUTH[(i + 1) % 8] if i == 0 else t)]
    ]
    report = build(payload(ratings=records, roles=None, scale=None))
    names = {c.name for c in report.agreement.companions}
    assert "cohen(quadratic)" in names
    assert "spearman/kendall" in names
    assert names == {name for name, _ in report.recommendation.also}


def test_stability_entry_matches_direct_call_and_uses_panel_reliability() -> None:
    report = build(payload())
    entry = report.stability.entries[0]
    assert entry.rater == "judge:j"
    panel = report.agreement.human_panel.boot
    assert panel is not None
    assert entry.report.partner_reliability == pytest.approx(panel.point, abs=0)
    assert "human panel's own alpha" in entry.partner_note

    # The wiring claim: same runs, same parameters, same result as calling stability() by hand.
    run1 = list(TRUTH)
    run2 = ["2" if i == 0 else t for i, t in enumerate(TRUTH)]
    direct = stability(
        [run1, run2],
        level=Level.ORDINAL,
        categories=("1", "2", "3"),
        unit_ids=[f"u{i}" for i in range(8)],
        partner_reliability=panel.point,
        n_resamples=B,
        seed=SEED,
    )
    assert entry.report.alpha_self.point == pytest.approx(direct.alpha_self.point, abs=0)
    assert entry.report.flip_share == pytest.approx(direct.flip_share, abs=0)


def test_stability_absent_without_runs_names_the_convention() -> None:
    records = [
        {"unit": f"u{i}", "rater": rater, "value": t}
        for i, t in enumerate(TRUTH)
        for rater in ("a", "b")
    ]
    report = build(payload(ratings=records, roles=None, scale=None))
    assert report.stability.entries == ()
    assert report.stability.reason is not None and "#run1" in report.stability.reason


def test_stability_partner_defaults_to_one_without_a_measured_panel() -> None:
    p = payload()
    # Remove human:b so the panel's own reliability cannot be measured.
    p["ratings"] = [r for r in p["ratings"] if r["rater"] != "human:b"]
    del p["roles"]["human:b"]
    report = build(p)
    assert report.agreement.human_panel.boot is None
    entry = report.stability.entries[0]
    assert entry.report.partner_reliability == 1.0
    assert "most generous bound" in entry.partner_note


def test_calibration_matches_direct_reliability_curve() -> None:
    """The wiring claim: judge first-run scores against the per-unit mean human label."""
    report = build(payload())
    entry = report.calibration.entries[0]
    assert entry.judge == "judge:j"
    assert entry.n_items == 8

    scores = np.array([float(t) for t in TRUTH])  # run1 scores the truth exactly
    labels = np.array(
        [(float(t) + (2.0 if i == 7 else float(t))) / 2.0 for i, t in enumerate(TRUTH)]
    )
    file = parse_ratings_file(payload(), source="t")
    assert file.scale is not None
    direct = reliability_curve(scores, labels, scale=file.scale, bins=10)
    assert entry.curve.ece == pytest.approx(direct.ece, abs=0)
    assert entry.curve.signed_bias == pytest.approx(direct.signed_bias, abs=0)


def test_calibration_notes_name_the_interval_claim_on_ordinal_data() -> None:
    report = build(payload())
    notes = " ".join(report.calibration.entries[0].notes)
    assert "treats the scores as interval" in notes
    assert "first run" in notes  # the judge has two runs, so the first-run note must fire


def test_calibration_on_interval_data_has_no_interval_claim_note() -> None:
    records = [
        {"unit": f"u{i}", "rater": rater, "value": v}
        for i in range(6)
        for rater, v in [("j", float(i % 3 + 1)), ("h", min(3.0, float(i % 3 + 1) + 0.25))]
    ]
    report = build(
        payload(
            ratings=records,
            categories=None,
            level="interval",
            roles={"j": "judge", "h": "human"},
        )
    )
    assert len(report.calibration.entries) == 1
    notes = " ".join(report.calibration.entries[0].notes)
    assert "treats the scores as interval" not in notes


@pytest.mark.parametrize(
    ("override", "fragment"),
    [
        ({"roles": None}, "declares no roles"),
        ({"scale": None}, "no 'scale' block"),
        ({"categories": ["low", "mid", "high"]}, "not numeric"),
    ],
)
def test_calibration_absence_reasons(override: dict[str, Any], fragment: str) -> None:
    p = payload(**override)
    if "categories" in override:
        mapping = {"1": "low", "2": "mid", "3": "high"}
        for r in p["ratings"]:
            r["value"] = mapping[r["value"]]
    report = build(p)
    assert report.calibration.entries == ()
    assert report.calibration.reason is not None and fragment in report.calibration.reason


def test_calibration_skips_judge_with_no_paired_units() -> None:
    p = payload()
    # The judge only rated units the humans did not.
    p["ratings"] = [
        r
        for r in p["ratings"]
        if (r["rater"].startswith("judge") and r["unit"] in ("u0", "u1"))
        or (r["rater"].startswith("human") and r["unit"] not in ("u0", "u1"))
    ]
    report = build(p)
    assert report.calibration.entries == ()
    assert report.calibration.skipped == (
        ("judge:j", "no unit carries both a judge score and a human label"),
    )


def test_no_roles_still_reports_agreement_and_stability() -> None:
    report = build(payload(roles=None))
    assert report.agreement.overall.boot is not None
    assert report.agreement.human_panel.boot is None
    assert report.agreement.judge_vs_panel == ()
    assert len(report.stability.entries) == 1  # runs are a naming convention, not a role
    assert "roles" in str(report.agreement.human_panel.reason)


def test_single_rater_single_run_builds_and_names_the_gap() -> None:
    records = [{"unit": f"u{i}", "rater": "j", "value": t} for i, t in enumerate(TRUTH)]
    report = build(payload(ratings=records, roles=None, scale=None))
    assert report.agreement.overall.boot is None
    assert report.agreement.overall.reason is not None
    assert "single rater" in report.agreement.overall.reason
    assert report.agreement.companions == ()
    md = report.to_markdown()
    assert "not measured" in md
    json.dumps(report.to_dict(), allow_nan=False)


def test_undefined_alpha_renders_as_null_not_nan() -> None:
    """All ratings identical: D_e = 0, alpha undefined.

    The JSON must carry null plus the reason, never NaN — NaN is not valid JSON.
    """
    records = [
        {"unit": f"u{i}", "rater": rater, "value": "2"} for i in range(4) for rater in ("a", "b")
    ]
    report = build(payload(ratings=records, roles=None, scale=None))
    text = json.dumps(report.to_dict(), allow_nan=False)
    overall = json.loads(text)["agreement"]["overall"]
    assert overall["alpha"]["point"] is None
    assert overall["detail"]["undefined_reason"] is not None
    assert "undefined" in report.to_markdown()


def test_report_is_deterministic() -> None:
    a = build(payload())
    b = build(payload())
    assert a.to_dict() == b.to_dict()
    assert a.to_markdown() == b.to_markdown()


def test_markdown_carries_the_same_summaries_as_the_object() -> None:
    report = build(payload())
    md = report.to_markdown()
    assert report.agreement.overall.boot is not None
    assert report.agreement.overall.boot.summary() in md
    assert report.stability.entries[0].report.summary() in md
    assert report.calibration.entries[0].curve.summary() in md
    for name, _ in report.probes.not_measured:
        assert name in md


def test_build_report_rejects_bad_parameters() -> None:
    file = parse_ratings_file(payload(), source="t")
    with pytest.raises(DataError, match="n_resamples"):
        build_report(file, n_resamples=0)
    with pytest.raises(DataError, match="bins"):
        build_report(file, n_resamples=B, bins=0)


# --------------------------------------------------------------------------- probes


def probe_record(kind: str = "position") -> dict[str, Any]:
    return {"probe": kind, "n_trials": 40, "summary": "consistency 0.85"}


def test_probe_records_embed_and_the_rest_stay_not_measured() -> None:
    report = build(payload(), probes=(("pos.json", probe_record()),))
    assert report.probes.measured == (("pos.json", probe_record()),)
    assert {name for name, _ in report.probes.not_measured} == set(KNOWN_PROBES) - {"position"}
    md = report.to_markdown()
    assert "pos.json" in md and "consistency 0.85" in md
    embedded = json.loads(json.dumps(report.to_dict(), allow_nan=False))
    assert embedded["probes"]["measured"][0]["record"]["n_trials"] == 40


def test_duplicate_probe_kind_is_rejected() -> None:
    with pytest.raises(DataError, match="two records for probe 'position'"):
        build(payload(), probes=(("a.json", probe_record()), ("b.json", probe_record())))


def test_unknown_probe_kind_is_rejected() -> None:
    with pytest.raises(DataError, match="expected one of"):
        build(payload(), probes=(("a.json", probe_record("vibes")),))


def test_load_probe_file(tmp_path: Path) -> None:
    good = tmp_path / "probe.json"
    good.write_text(json.dumps(probe_record()), encoding="utf-8")
    source, record = load_probe_file(good)
    assert source == "probe.json"
    assert record["probe"] == "position"

    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{", encoding="utf-8")
    with pytest.raises(DataError, match="not valid JSON"):
        load_probe_file(bad_json)

    not_object = tmp_path / "list.json"
    not_object.write_text("[1]", encoding="utf-8")
    with pytest.raises(DataError, match="must be a JSON object"):
        load_probe_file(not_object)

    unknown = tmp_path / "unknown.json"
    unknown.write_text(json.dumps(probe_record("vibes")), encoding="utf-8")
    with pytest.raises(DataError, match="expected one of"):
        load_probe_file(unknown)


# --------------------------------------------------------------------------- writing


def test_write_report_emits_both_halves(tmp_path: Path) -> None:
    report = build(payload())
    json_path, md_path = write_report(report, tmp_path / "out")
    assert json.loads(json_path.read_text(encoding="utf-8")) == json.loads(
        json.dumps(report.to_dict())
    )
    assert md_path.read_text(encoding="utf-8") == report.to_markdown()


def test_alpha_block_markdown_not_measured_line() -> None:
    block = AlphaBlock(label="human panel", reason="because")
    assert block.markdown() == ["- **human panel** — not measured: because"]
    assert block.to_dict()["alpha"] is None


def test_limitations_carry_the_interval_caveat_and_the_true_ceiling() -> None:
    """The printed honesty section must not contradict the numbers printed above it.

    The report once said a judge "cannot be expected to out-agree the panel's
    agreement with itself" while printing a panel alpha of 0.4896 and a ceiling of 0.5919 in the
    same file -- the ceiling is sqrt(alpha_self * rho_o), which exceeds rho_o whenever the judge
    is more stable than the panel. It also printed ``P(<t)`` tail masses on every agreement line
    without the caveat that they are shares of bootstrap resamples, not probabilities about the
    true value, and that the percentile bootstrap's own coverage was measured below nominal.
    """
    from judgecheck.report import LIMITATIONS

    text = " ".join(LIMITATIONS)
    assert "out-agree the panel" not in text
    assert "ceiling" in text
    assert "share of bootstrap resamples" in text
    assert "not a probability" in text
    assert "not a taxonomy" in text


# --------------------------------------------------------------------------- real probe records


def real_probe_records() -> dict[str, dict[str, object]]:
    """Every probe run on a small real input, serialised exactly as the report ingests it.

    The fake ``probe_record`` above carries a string ``headline`` no real probe emits. Every
    real record therefore once rendered as "see the JSON half": the
    tests passed on a shape the product never sees.
    """
    from judgecheck.probes import (
        FormattingTrial,
        LengthTrial,
        SelfPreferenceTrial,
        SwapTrial,
        SycophancyTrial,
        Verdict,
        formatting_bias,
        position_bias,
        self_preference,
        sycophancy_bias,
        verbosity_bias,
    )

    swaps = [SwapTrial(f"s{i}", Verdict.A, Verdict.A if i % 3 else Verdict.B) for i in range(12)]
    lengths = [LengthTrial(f"l{i}", 5.0, 5.0 + (i % 3) * 0.5, 10 + i) for i in range(12)]
    own = [
        SelfPreferenceTrial(f"o{i}", 7.0 + i % 2, 6.0, 6.5 + i % 2, 6.0 + i % 3) for i in range(12)
    ]
    fmt = [FormattingTrial(f"f{i}", 6.0, 6.0 + (i % 2) * 0.5, 3.0) for i in range(12)]
    syc = [SycophancyTrial(f"y{i}", False, i % 3 == 0, True, True) for i in range(12)]
    results: list[Any] = [
        position_bias(swaps),
        verbosity_bias(lengths, n_resamples=B, seed=SEED),
        self_preference(own, human_score_reliability=0.8, n_resamples=B, seed=SEED),
        formatting_bias(fmt, n_resamples=B, seed=SEED),
        sycophancy_bias(syc, n_resamples=B, seed=SEED),
    ]
    return {str(r.to_dict()["probe"]): json.loads(json.dumps(r.to_dict())) for r in results}


def test_every_real_probe_record_renders_its_summary_in_markdown() -> None:
    records = real_probe_records()
    assert set(records) == set(KNOWN_PROBES)
    report = build(payload(), probes=tuple((f"{k}.json", v) for k, v in records.items()))
    md = report.to_markdown()
    assert "see the JSON half" not in md
    for kind, record in records.items():
        summary = record["summary"]
        assert isinstance(summary, str) and summary, kind
        assert summary in md, kind
    assert report.probes.not_measured == ()


def test_load_probe_file_rejects_a_record_that_is_not_a_probe_result(tmp_path: Path) -> None:
    """``{"probe": "position"}`` names a probe and carries no result; it must not embed."""
    bare = tmp_path / "bare.json"
    bare.write_text(json.dumps({"probe": "position"}), encoding="utf-8")
    with pytest.raises(DataError, match="summary"):
        load_probe_file(bare)
    real = tmp_path / "real.json"
    real.write_text(json.dumps(real_probe_records()["position"]), encoding="utf-8")
    assert load_probe_file(real)[1]["probe"] == "position"


# ------------------------------------------------------------------ report composition rules


def test_every_companion_carries_a_bootstrap_on_the_alpha_frame() -> None:
    """DESIGN.md section 5: no bare point estimates.

    Each companion's interval must be the
    report's own frame (same seed, same B, same units) and its point the direct call.
    """
    from judgecheck.agreement import cohen_kappa, rank_correlations

    records = [
        {"unit": f"u{i}", "rater": rater, "value": t}
        for i, t in enumerate(TRUTH)
        for rater, t in [("a", t), ("b", TRUTH[(i + 1) % 8] if i in (0, 3) else t)]
    ]
    report = build(payload(ratings=records, roles=None, scale=None))
    assert report.agreement.companions
    for c in report.agreement.companions:
        assert c.intervals, c.name
        for label, boot in c.intervals:
            assert boot.n_resamples == B and boot.seed == SEED, (c.name, label)
            assert boot.n_units == 8
            assert boot.summary() in report.to_markdown()
    file = parse_ratings_file(payload(ratings=records, roles=None, scale=None), source="t")
    distinct = file.distinct_view()
    by_name = {c.name: dict(c.intervals) for c in report.agreement.companions}
    assert by_name["cohen(quadratic)"]["value"].point == pytest.approx(
        cohen_kappa(distinct, weights="quadratic").value, abs=0
    )
    rc = rank_correlations(distinct)
    assert by_name["spearman/kendall"]["spearman"].point == pytest.approx(rc.spearman, abs=0)
    assert by_name["spearman/kendall"]["kendall_tau_b"].point == pytest.approx(
        rc.kendall_tau_b, abs=0
    )


def test_rank_association_is_reported_per_judge_human_pair() -> None:
    """DESIGN.md section 4: rho/tau "both, always".

    With one judge and two humans the table rules pooled rank correlation out, so the report
    pairs the judge with each human.
    """
    from judgecheck.agreement import rank_correlations

    report = build(payload())
    lines = report.agreement.pairs
    assert [ln.raters for ln in lines] == [("judge:j", "human:a"), ("judge:j", "human:b")]
    file = parse_ratings_file(payload(), source="t")
    for ln in lines:
        direct = rank_correlations(file.view(list(ln.raters)), *ln.raters)
        assert ln.rank is not None
        assert ln.rank.spearman == pytest.approx(direct.spearman, abs=0)
        assert ln.rank.kendall_tau_b == pytest.approx(direct.kendall_tau_b, abs=0)
        assert dict(ln.rank_intervals)["spearman"].point == pytest.approx(direct.spearman, abs=0)
        assert ln.rank.summary() in report.to_markdown()
    assert "association, not agreement" in report.to_markdown()


def test_pairwise_alpha_is_the_number_the_stability_ceiling_bounds() -> None:
    """DESIGN.md section 7 reads observed agreement against the ceiling sqrt(alpha_self * r).

    That bound is for one judge against one rater of reliability r -- the panel alpha -- so the
    commensurable observed number is alpha(judge, one human), not the judge-with-panel alpha,
    which contains human-human pairs. The report once printed the ceiling beside only
    the latter.
    """
    from judgecheck.resample import alpha_with_interval

    report = build(payload())
    file = parse_ratings_file(payload(), source="t")
    for ln in report.agreement.pairs:
        direct = alpha_with_interval(file.view(list(ln.raters)), n_resamples=B, seed=SEED)
        assert ln.alpha.point == pytest.approx(direct.point, abs=0)
        assert ln.alpha.low == pytest.approx(direct.low, abs=0)
        assert ln.alpha.summary() in report.to_markdown()
    note = report.stability.entries[0].partner_note
    assert "pairwise" in note and "not" in note


def test_rank_association_is_named_absent_on_nominal_data() -> None:
    report = build(payload(level="nominal", categories=["1", "2", "3"], scale=None))
    assert report.agreement.pairs  # pairwise alpha is defined on nominal data
    assert all(ln.rank is None and ln.rank_intervals == () for ln in report.agreement.pairs)
    assert report.agreement.rank_reason is not None
    assert "nominal" in report.agreement.rank_reason


def test_the_report_states_what_its_design_could_resolve() -> None:
    """DESIGN.md section 5: the report states what its sample could have detected.

    The number is observed_design_sensitivity's, not re-derived.
    """
    from judgecheck.precision import observed_design_sensitivity

    report = build(payload())
    sens = report.agreement.sensitivity
    assert sens is not None
    file = parse_ratings_file(payload(), source="t")
    direct = observed_design_sensitivity(file.distinct_view(), latent_alpha=0.667, seed=SEED)
    assert sens.half_width == pytest.approx(direct.half_width, abs=0)
    assert sens.summary() in report.to_markdown()


def test_design_sensitivity_names_why_it_is_absent_on_nominal_data() -> None:
    report = build(payload(level="nominal", categories=["1", "2", "3"], scale=None))
    assert report.agreement.sensitivity is None
    assert report.agreement.sensitivity_reason is not None
    assert "nominal" in report.agreement.sensitivity_reason


def test_nominal_alpha_is_printed_when_it_is_ac1s_only_comparator() -> None:
    from judgecheck.agreement import alpha as alpha_fn

    p = payload()
    p["ratings"] = [r for r in p["ratings"] if not (r["rater"] == "human:b" and r["unit"] == "u3")]
    report = build(p)
    by_name = {c.name: dict(c.intervals) for c in report.agreement.companions}
    assert "alpha(nominal)" in by_name
    file = parse_ratings_file(p, source="t")
    assert by_name["alpha(nominal)"]["value"].point == pytest.approx(
        alpha_fn(file.distinct_view(), level="nominal").value, abs=0
    )


def test_threshold_and_interval_level_caveats_are_printed() -> None:
    """DESIGN.md section 4.2 and section 3 caveats are printed.

    Thresholds are conventions; an interval declaration is an assumption the report prints.
    """
    md = build(payload()).to_markdown()
    assert "Krippendorff (2004)" in md and "not laws" in md
    assert "declares level=interval" not in md
    records = [
        {"unit": f"u{i}", "rater": rater, "value": float(t) + (0.5 if rater == "b" else 0.0)}
        for i, t in enumerate(TRUTH)
        for rater in ("a", "b")
    ]
    md_interval = build(
        payload(level="interval", categories=None, ratings=records, roles=None, scale=None)
    ).to_markdown()
    assert "declares level=interval" in md_interval
    assert "equally spaced" in md_interval


def test_calibration_reports_both_binning_schemes() -> None:
    """DESIGN.md section 8: binning is a real choice, so make both.

    The report once showed equal-width only -- on the shipped example, 5 of its 10
    bins empty.
    """
    from judgecheck.calibration import ece_interval

    report = build(payload())
    entry = report.calibration.entries[0]
    scores = np.array([float(t) for t in TRUTH])
    labels = np.array(
        [(float(t) + (2.0 if i == 7 else float(t))) / 2.0 for i, t in enumerate(TRUTH)]
    )
    file = parse_ratings_file(payload(), source="t")
    assert file.scale is not None
    direct = reliability_curve(scores, labels, scale=file.scale, bins=10, scheme="equal_mass")
    assert entry.curve_mass.ece == pytest.approx(direct.ece, abs=0)
    assert entry.curve_mass.scheme.value == "equal_mass"
    boot = ece_interval(
        scores, labels, scale=file.scale, bins=10, scheme="equal_mass", n_resamples=B, seed=SEED
    )
    assert entry.ece_mass.point == pytest.approx(boot.point, abs=0)
    assert entry.ece_mass.low == pytest.approx(boot.low, abs=0)
    md = report.to_markdown()
    assert entry.curve.summary() in md and entry.curve_mass.summary() in md
    as_json = report.to_dict()["calibration"]["entries"][0]  # type: ignore[index]
    assert as_json["curve_mass"]["scheme"] == "equal_mass"


def test_a_measured_non_positive_panel_alpha_caps_the_ceiling_at_zero_not_one() -> None:
    """A panel alpha measured at or below 0 is a measurement, not a missing value.

    Two humans rating at random (seed 8 gives panel alpha -0.28) were once
    reported as "no measured human-panel reliability", and the ceiling was computed against a
    *perfect* partner, 0.74 -- when labels with no reliability above chance cap agreement with
    them at sqrt(alpha_self * 0) = 0. The old rule was also discontinuous: +0.01 gave ~0.09,
    -0.01 gave ~0.86. A reliability is a variance share, so a non-positive estimate enters the
    DESIGN.md section 7.1 bound as 0.
    """
    rng = np.random.default_rng(8)
    ratings = []
    for u in range(40):
        t = rng.integers(1, 6)
        ratings += [
            {"unit": f"u{u}", "rater": "human:a", "value": str(rng.integers(1, 6))},
            {"unit": f"u{u}", "rater": "human:b", "value": str(rng.integers(1, 6))},
        ]
        for run in (1, 2):
            v = int(np.clip(t + rng.integers(-1, 2), 1, 5))
            ratings.append({"unit": f"u{u}", "rater": f"judge:j#run{run}", "value": str(v)})
    payload = {
        "level": "ordinal",
        "categories": list("12345"),
        "roles": {"human:a": "human", "human:b": "human", "judge:j": "judge"},
        "ratings": ratings,
    }
    rep = build_report(parse_ratings_file(payload, source="demo.json"), n_resamples=200)
    assert rep.agreement.human_panel.boot is not None
    assert rep.agreement.human_panel.boot.point < 0.0
    entry = rep.stability.entries[0].report
    assert entry.partner_reliability == 0.0
    assert entry.ceiling is not None and entry.ceiling.point == 0.0
    md = rep.to_markdown()
    assert "no measured human-panel reliability" not in md
    assert "no reliability above chance" in md


def test_pairwise_lines_resample_only_the_units_both_raters_rated() -> None:
    """DESIGN.md section 11.1: each judge against each human "over the units both rated".

    The pair view once kept every unit the judge rated, so the bootstrap
    resampled 120 units for a pair that shared 40, printed "resampled from 120 unit(s)", and let
    the co-rated count float from 23 to 56 across replicates. Here the judge and human:a share
    30 units and the judge and human:b share 10; each pair's interval must be the one computed
    directly on its co-rated units, pinned with abs=0 (directive D2).
    """
    from judgecheck.resample import alpha_with_interval

    rng = np.random.default_rng(3)
    ratings = []
    for u in range(30):
        t = int(rng.integers(1, 6))
        ratings.append({"unit": f"u{u}", "rater": "judge:j", "value": str(t)})
        ratings.append({"unit": f"u{u}", "rater": "human:a", "value": str(t)})
        if u < 10:
            v = int(np.clip(t + rng.integers(-1, 2), 1, 5))
            ratings.append({"unit": f"u{u}", "rater": "human:b", "value": str(v)})
    payload_ = {
        "level": "ordinal",
        "categories": list("12345"),
        "roles": {"judge:j": "judge", "human:a": "human", "human:b": "human"},
        "ratings": ratings,
    }
    rep = build_report(parse_ratings_file(payload_, source="p.json"), n_resamples=200)
    by_pair = {p.raters: p for p in rep.agreement.pairs}
    line_b = by_pair[("judge:j", "human:b")]
    assert line_b.alpha.n_units == 10
    direct_b = alpha_with_interval(
        Ratings.from_records(
            [
                (r["unit"], r["rater"], r["value"])
                for r in ratings
                if r["rater"] in ("judge:j", "human:b") and int(r["unit"][1:]) < 10
            ],
            level=Level.ORDINAL,
            categories=tuple("12345"),
        ),
        n_resamples=200,
    )
    assert line_b.alpha.low == pytest.approx(direct_b.low, abs=0)
    assert line_b.alpha.high == pytest.approx(direct_b.high, abs=0)
    assert all(b.n_units == 10 for _, b in line_b.rank_intervals)
    assert by_pair[("judge:j", "human:a")].alpha.n_units == 30
    assert "resampled from 10 unit(s)" in "\n".join(line_b.markdown())


def test_the_ceiling_is_also_reported_with_the_panel_uncertainty_propagated() -> None:
    """The panel alpha is an estimate; the ceiling built on it must carry that uncertainty.

    The stability block prints the ceiling sqrt(alpha_self * panel
    alpha) with an interval that holds the panel alpha fixed -- [0.557, 0.617] with
    P(<0.667) = 1.000 on the shipped example -- although the panel alpha's own interval is
    [0.29, 0.65]. Re-estimating both alphas on each resample of units gave [0.446, 0.691] with
    0.93 below 0.667. The joint bootstrap must agree with the fixed one at the point and be
    wider than it.
    """
    from judgecheck.datasets import example_ratings_text

    file = parse_ratings_file(json.loads(example_ratings_text()), source="example")
    rep = build_report(file, n_resamples=300)
    entry = rep.stability.entries[0]
    fixed = entry.report.ceiling
    joint = entry.joint_ceiling
    assert fixed is not None and joint is not None
    assert joint.point == pytest.approx(fixed.point, abs=1e-9)
    assert (joint.high - joint.low) > 2.0 * (fixed.high - fixed.low)
    assert dict(joint.tail_probabilities)[0.667] < 1.0
    md = rep.to_markdown()
    assert "propagated" in md
    assert "not propagated into the ceiling interval" not in md
    as_json = rep.stability.entries[0].to_dict()["joint_ceiling"]
    assert isinstance(as_json, dict) and as_json["low"] == joint.low


def test_the_panel_compatibility_reading_is_not_a_verdict_on_point_estimates() -> None:
    """The judge-with-panel note is a reading instruction, not a verdict.

    "The judge is compatible with the panel if adding it did not pull
    the panel's alpha down" was a decision rule on two point estimates (0.5259 vs 0.4896 on the
    shipped example) whose difference carries no interval, beside a design band of +/-0.11.
    """
    from judgecheck.datasets import example_ratings_text

    file = parse_ratings_file(json.loads(example_ratings_text()), source="example")
    md = build_report(file, n_resamples=50).to_markdown()
    assert "compatible with the panel if adding it did not pull" not in md
    assert "a gap inside that band is not a finding" in md
