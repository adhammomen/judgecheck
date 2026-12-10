"""GPT-4 and 65 human raters on MT-Bench: the one-command report on real, published votes.

Run with ``python examples/mt_bench.py``. No API key and no network: it reads
``examples/data/mt_bench_ratings.json``, which ``tools/mt_bench_ratings.py`` converted from the
MT-Bench human-judgment release (``lmsys/mt_bench_human_judgments``, Zheng et al., 2023,
CC BY 4.0). Every other example generates its ratings; this one is the check that the report
holds up on ratings nobody here made.

The design is the awkward one real annotation produces: 65 humans, each voting on a different,
mostly small subset of model pairs, one to eight votes per pair, and a judge that voted on every
pair. The values are nominal (``A``, ``B``, ``tie``), so the report picks nominal alpha, prints
why every other coefficient is unusable here, and reads the judge against the human panel's own
alpha rather than against an imagined ground truth.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

from judgecheck.cli import main as judgecheck

RATINGS = Path(__file__).resolve().parent / "data" / "mt_bench_ratings.json"


def main() -> None:
    """Print the report ``judgecheck report`` writes for the MT-Bench ratings."""
    with tempfile.TemporaryDirectory() as out:
        code = judgecheck(["report", str(RATINGS), "--out", out])
    if code != 0:
        raise SystemExit(code)


if __name__ == "__main__":
    main()
