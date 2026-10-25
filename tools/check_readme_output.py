"""Check that every number the README quotes as program output really is program output.

The README is this repo's main claim surface, and most of it is fenced blocks introduced by a
`$ python examples/....py` prompt. A block like that is a promise: run this, get these bytes.
The promise decays silently — an estimator changes, a seed moves, a line gets reflowed to fit
the page — and the failure mode is a document that quotes numbers no longer produced by the
code it documents. That is the exact defect class this package exists to police in other
people's judge reports, so it is not one to leave unchecked here.

So: run every example and the shipped-example report, collect their real stdout, and require
that every line of every non-`bash`/`json` fenced block in the README **containing a digit**
appears in that output. Lines with no digit at all are prose or column headers and are the
author's business; a line carrying a number is a factual claim about what the code prints.

Elision is allowed and is the only permitted edit: a bare `...` line drops whole lines, and
`...` inside a line drops a span, in which case every surviving fragment must appear in the
real output *in order*. Nothing else — no reflowing, no annotating a quoted line with a
formula, no merging two output lines into one — because each of those produces a line the
program never emitted.

Usage (from the repo root, in the venv; see `make readme-check`):

    python tools/check_readme_output.py

Exit 0 if every quoted line is real, 1 otherwise with each unmatched line printed. Takes as
long as the examples do -- minutes rather than seconds -- which is why it is a separate target
and not part of `make check`.
"""

from __future__ import annotations

import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
README = ROOT / "README.md"
EXAMPLES = ROOT / "examples"

# Blocks in these languages are commands to run, not output to match.
NOT_OUTPUT = {"bash", "json"}


def collect_output() -> str:
    """Run every example and the shipped-example report; return their combined stdout.

    Examples are run with the current interpreter from a scratch working directory, so that
    `report --example` writes its `judgecheck-report/` into the temporary directory rather
    than into the repo. The figures are *not* redirected by this: every example resolves
    `artifacts/` off its own `__file__`, so running this rewrites the repo's figures — which
    is harmless (they are build outputs, uncommitted) but worth knowing before running it on
    a dirty tree. Any non-zero exit is fatal: a README cannot be verified against output that
    was never produced.

    Returns:
        The concatenated stdout of every example plus `judgecheck report --example`.

    Raises:
        SystemExit: if any example or the report command fails.
    """
    chunks: list[str] = []
    with tempfile.TemporaryDirectory() as scratch:
        commands: list[list[str]] = [
            [sys.executable, str(path)] for path in sorted(EXAMPLES.glob("*.py"))
        ]
        commands.append([sys.executable, "-m", "judgecheck.cli", "report", "--example"])
        for command in commands:
            label = command[-1] if command[-1].endswith(".py") else "report --example"
            print(f"  running {Path(label).name} ...", flush=True)
            done = subprocess.run(command, cwd=scratch, capture_output=True, text=True)
            if done.returncode != 0:
                print(f"FAILED ({done.returncode}): {' '.join(command)}", file=sys.stderr)
                print(done.stderr, file=sys.stderr)
                raise SystemExit(1)
            chunks.append(done.stdout)
    return "\n".join(chunks)


def normalise(text: str) -> str:
    """Collapse runs of whitespace, so a README's line wrapping is not itself a failure.

    Args:
        text: any fragment of README or program output.

    Returns:
        The fragment with every whitespace run reduced to a single space, trimmed.
    """
    return re.sub(r"\s+", " ", text).strip()


def quoted_lines(readme: str) -> list[str]:
    """Extract the lines of the README that assert something about program output.

    Args:
        readme: the full text of README.md.

    Returns:
        Every line inside a fenced block whose language is not in `NOT_OUTPUT`, that
        contains at least one digit, and that is not a shell prompt or a bare elision.
    """
    lines: list[str] = []
    for language, body in re.findall(r"```(\w*)\n(.*?)```", readme, re.S):
        if language in NOT_OUTPUT:
            continue
        for raw in body.splitlines():
            line = raw.strip()
            if not line or line.startswith("$") or line == "..." or not re.search(r"\d", line):
                continue
            lines.append(line)
    return lines


def is_present(line: str, corpus: str) -> bool:
    """Say whether one quoted line appears in the real output, honouring `...` elisions.

    Args:
        line: a single line quoted by the README.
        corpus: the normalised combined stdout of every example.

    Returns:
        True if every non-empty fragment of the line (split on `...`) occurs in the corpus
        in the order the README gives them.
    """
    position = 0
    for fragment in (f for f in line.split("...") if f.strip()):
        # A trailing '.' is prose punctuation the author added at the end of a quote.
        found = corpus.find(normalise(fragment.rstrip(".")), position)
        if found < 0:
            return False
        position = found
    return True


def main() -> int:
    """Check the README against freshly generated output.

    Returns:
        0 if every quoted line is real, 1 otherwise.
    """
    print("generating output to check the README against")
    corpus = normalise(collect_output())
    lines = quoted_lines(README.read_text())
    missing = [line for line in lines if not is_present(line, corpus)]

    print(f"\nchecked {len(lines)} quoted output line(s) carrying a number")
    if not missing:
        print("every one of them appears in output produced by this run")
        return 0
    print(f"{len(missing)} line(s) are NOT in the real output:\n")
    for line in missing:
        print(f"  {line}")
    print(
        "\nEach of these is a line the README presents as program output and the program does "
        "not print.\nQuote the real bytes, or mark the edit with '...'."
    )
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
