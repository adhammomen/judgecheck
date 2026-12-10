"""The committed MT-Bench ratings still load, with the shape the README describes.

``examples/mt_bench.py`` runs the report on ``examples/data/mt_bench_ratings.json``, but only
``make readme-check`` runs the examples, so a change to the ratings-file format that stopped
this real-data file loading would otherwise pass the suite. The counts are the release's own:
3,355 human votes, less one repeated vote, plus 2,400 GPT-4 votes; 80 questions, two turns and
15 pairs of six models give the 2,400 units GPT-4 voted on, 1,814 of which have a human vote.
"""

from __future__ import annotations

from pathlib import Path

from judgecheck.data import Level
from judgecheck.report import load_ratings_file

FILE = Path(__file__).resolve().parent.parent / "examples" / "data" / "mt_bench_ratings.json"


def test_the_mt_bench_file_loads_with_its_declared_shape() -> None:
    file = load_ratings_file(FILE)
    ratings = file.ratings
    assert ratings.level is Level.NOMINAL
    assert ratings.categories == ("A", "B", "tie")
    assert ratings.n_observations == 3354 + 2400
    assert ratings.n_units == 80 * 2 * 15
    assert [r.base for r in file.judges] == ["judge:gpt4_pair"]
    assert len(file.humans) == 65
    assert file.about is not None and "CC BY 4.0" in file.about
    humans = file.view([r.base for r in file.humans])
    assert humans.n_units == 1814
