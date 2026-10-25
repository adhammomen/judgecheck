"""The command line: exit codes, error presentation, and the files it leaves behind.

The contract under test is the one a shell script relies on: 0 with both report files written
and the Markdown on stdout, or 2 with a one-line ``error:`` on stderr and no traceback. The
statistics behind the report are tested in ``test_report.py``; here they only need to exist.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from judgecheck import __version__
from judgecheck.cli import main
from judgecheck.datasets import example_ratings_text
from judgecheck.datasets.generate import render

RATINGS = {
    "level": "ordinal",
    "categories": ["1", "2", "3"],
    "roles": {"j": "judge", "h1": "human", "h2": "human"},
    "scale": {"judge": [1, 3], "human": [1, 3]},
    "ratings": [
        {"unit": f"u{i}", "rater": rater, "value": value}
        for i, t in enumerate(["1", "2", "3", "1", "2", "3", "2", "1"])
        for rater, value in [
            ("j#run1", t),
            ("j#run2", "2" if i == 3 else t),
            ("h1", t),
            ("h2", "3" if i == 0 else t),
        ]
    ],
}


@pytest.fixture()
def ratings_path(tmp_path: Path) -> Path:
    path = tmp_path / "ratings.json"
    path.write_text(json.dumps(RATINGS), encoding="utf-8")
    return path


def test_report_command_writes_both_halves_and_prints_markdown(
    ratings_path: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "out"
    code = main(["report", str(ratings_path), "--out", str(out), "--resamples", "100"])
    captured = capsys.readouterr()
    assert code == 0
    assert (out / "report.json").is_file() and (out / "report.md").is_file()
    assert captured.out.startswith("# judgecheck report — ratings.json")
    assert captured.out == (out / "report.md").read_text(encoding="utf-8")
    assert "written:" in captured.err
    machine = json.loads((out / "report.json").read_text(encoding="utf-8"))
    assert machine["n_resamples"] == 100
    assert machine["version"] == __version__


def test_missing_file_is_exit_2_with_error_line(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = main(["report", str(tmp_path / "absent.json"), "--out", str(tmp_path / "o")])
    captured = capsys.readouterr()
    assert code == 2
    assert captured.err.startswith("error:")
    assert "Traceback" not in captured.err


def test_invalid_json_is_exit_2(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    bad = tmp_path / "bad.json"
    bad.write_text("{oops", encoding="utf-8")
    assert main(["report", str(bad), "--out", str(tmp_path / "o")]) == 2
    assert "not valid JSON" in capsys.readouterr().err


def test_file_and_example_together_is_exit_2(
    ratings_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["report", str(ratings_path), "--example"]) == 2
    assert "not both" in capsys.readouterr().err


def test_no_file_and_no_example_is_exit_2(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["report"]) == 2
    assert "--example" in capsys.readouterr().err


def test_negative_resamples_is_exit_2(
    ratings_path: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = main(["report", str(ratings_path), "--out", str(tmp_path / "o"), "--resamples", "-5"])
    assert code == 2
    assert "n_resamples" in capsys.readouterr().err


def test_bad_probe_file_is_exit_2(
    ratings_path: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    probe = tmp_path / "probe.json"
    probe.write_text(json.dumps({"probe": "vibes"}), encoding="utf-8")
    code = main(["report", str(ratings_path), "--out", str(tmp_path / "o"), "--probe", str(probe)])
    assert code == 2
    assert "expected one of" in capsys.readouterr().err


def test_probe_file_is_embedded(
    ratings_path: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    probe = tmp_path / "probe.json"
    probe.write_text(
        json.dumps({"probe": "position", "n_trials": 10, "summary": "no flip observed"}),
        encoding="utf-8",
    )
    out = tmp_path / "o"
    code = main(
        [
            "report",
            str(ratings_path),
            "--out",
            str(out),
            "--resamples",
            "100",
            "--probe",
            str(probe),
        ]
    )
    capsys.readouterr()
    assert code == 0
    machine = json.loads((out / "report.json").read_text(encoding="utf-8"))
    assert machine["probes"]["measured"][0]["source"] == "probe.json"
    assert machine["probes"]["measured"][0]["record"]["n_trials"] == 10


def test_example_runs_from_the_shipped_dataset(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "o"
    code = main(["report", "--example", "--out", str(out), "--resamples", "50"])
    captured = capsys.readouterr()
    assert code == 0
    assert "example_ratings.json (shipped with judgecheck)" in captured.out
    assert "SYNTHETIC" in captured.out  # the file's own provenance line must surface
    machine = json.loads((out / "report.json").read_text(encoding="utf-8"))
    assert len(machine["stability"]["entries"]) == 1
    assert len(machine["calibration"]["entries"]) == 1


def test_version_flag() -> None:
    with pytest.raises(SystemExit) as excinfo:
        main(["--version"])
    assert excinfo.value.code == 0


def test_missing_subcommand_is_a_usage_error() -> None:
    with pytest.raises(SystemExit) as excinfo:
        main([])
    assert excinfo.value.code == 2


# --------------------------------------------------------------------------- shipped example


def test_shipped_example_matches_its_generator_byte_for_byte() -> None:
    """DESIGN.md section 10: a generated dataset must regenerate identically.

    The committed script and fixed seed are the file's provenance; byte equality is what keeps
    the file from drifting away from its documented model.
    """
    assert example_ratings_text() == render()


def test_shipped_example_declares_its_provenance() -> None:
    payload = json.loads(example_ratings_text())
    assert "SYNTHETIC" in payload["about"]
    assert payload["roles"]["judge:frontier"] == "judge"
    assert sorted(payload["scale"]) == ["human", "judge"]
