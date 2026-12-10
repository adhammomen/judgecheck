"""Convert the MT-Bench human-judgment release into a judgecheck ratings file.

    pip install pyarrow
    python tools/mt_bench_ratings.py human.parquet gpt4_pair.parquet

reads the two Parquet files of ``lmsys/mt_bench_human_judgments`` on Hugging Face (Zheng et al.,
2023, "Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena"; CC BY 4.0) and writes
``examples/data/mt_bench_ratings.json``, which ``examples/mt_bench.py`` reads. It is the only
step that needs the download, and the converted file is committed, so nothing else does.

The conversion, which is the "changes made" CC BY 4.0 asks a redistributor to state:

- a unit is one question, one turn and one unordered pair of models, so a pair the humans saw
  as (a, b) and GPT-4 as (b, a) is the same unit;
- the value is ``A`` or ``B`` for the alphabetically first or second model of the pair, or
  ``tie`` for any of the release's ties (``tie``, ``tie (bothbad)``, and GPT-4's
  ``tie (inconsistent)``, its verdict when swapping the answer order changed its pick);
- raters are ``human:<judge id>`` and ``judge:gpt4_pair``;
- a second vote by the same human on the same unit is dropped (the release has one, a repeated
  ``tie``), because a ratings file holds one value per rater and unit;
- the conversation text is not copied.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pyarrow.parquet as pq

OUT = Path(__file__).resolve().parent.parent / "examples" / "data" / "mt_bench_ratings.json"
REVISION = "f7d2896d2cc5d80f8b55c2bbc722613555233c25"
TIES = {"tie", "tie (bothbad)", "tie (inconsistent)"}
ABOUT = (
    "MT-Bench human judgments: pairwise votes by 65 human raters and by GPT-4 (pair mode) on "
    "MT-Bench answers from six models. Source: lmsys/mt_bench_human_judgments on Hugging Face, "
    f"revision {REVISION[:7]} (Zheng et al., 2023), licensed CC BY 4.0 "
    "(https://creativecommons.org/licenses/by/4.0/). Converted by tools/mt_bench_ratings.py: "
    "unit = question, turn and model pair; A/B = the alphabetically first/second model of the "
    "pair; every kind of tie = tie; one repeated human vote dropped; conversations not copied."
)
COLUMNS = ["question_id", "model_a", "model_b", "winner", "judge", "turn"]


def convert(human: Path, gpt4_pair: Path) -> str:
    """Return the ratings file for the two release files, as the text to commit.

    Args:
        human: The release's ``human`` split, as Parquet.
        gpt4_pair: The release's ``gpt4_pair`` split, as Parquet.

    Returns:
        The ratings file, one rating per line so a change shows as a readable diff.
    """
    records: list[dict[str, str]] = []
    roles: dict[str, str] = {}
    seen: set[tuple[str, str]] = set()
    for path, role in ((human, "human"), (gpt4_pair, "judge")):
        for row in pq.read_table(path, columns=COLUMNS).to_pylist():
            first, second = sorted([row["model_a"], row["model_b"]])
            if row["winner"] in TIES:
                value = "tie"
            else:
                winner = row["model_a"] if row["winner"] == "model_a" else row["model_b"]
                value = "A" if winner == first else "B"
            unit = f"q{row['question_id']}-t{row['turn']}:{first}|{second}"
            rater = f"{role}:{row['judge']}"
            roles[rater] = role
            if (unit, rater) in seen:
                continue
            seen.add((unit, rater))
            records.append({"unit": unit, "rater": rater, "value": value})
    head = {
        "about": ABOUT,
        "level": "nominal",
        "categories": ["A", "B", "tie"],
        "roles": dict(sorted(roles.items())),
    }
    lines = ["{"]
    lines += [f"  {json.dumps(key)}: {json.dumps(value)}," for key, value in head.items()]
    lines.append('  "ratings": [')
    lines.append(",\n".join(f"    {json.dumps(record)}" for record in records))
    lines += ["  ]", "}"]
    return "\n".join(lines) + "\n"


def main(argv: list[str]) -> int:
    """Write the converted file.

    Args:
        argv: The paths of the ``human`` and ``gpt4_pair`` Parquet files.

    Returns:
        Process exit code.
    """
    if len(argv) != 2:
        print(__doc__, file=sys.stderr)
        return 2
    OUT.write_text(convert(Path(argv[0]), Path(argv[1])), encoding="utf-8")
    print(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
