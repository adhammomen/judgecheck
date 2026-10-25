"""The ``judgecheck`` command.

One subcommand for now: ``judgecheck report`` takes a ratings file and writes the full
judge-quality report — ``report.json`` and ``report.md``, both rendered from the same computed
object — printing the Markdown half to stdout. ``judgecheck report --example`` runs the same
pipeline on the shipped synthetic dataset, so the quickstart works before the user has any
ratings of their own.

Everything here is argument parsing and error presentation; the work happens in
:mod:`judgecheck.report`. Expected failures (a malformed file, an impossible request) leave via
exit code 2 with a one-line ``error:`` on stderr, not a traceback: a traceback says "bug in the
tool", and a bad input file is not one.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from judgecheck import __version__
from judgecheck.data import DataError
from judgecheck.datasets import example_ratings_text
from judgecheck.report import (
    REPORT_RESAMPLES,
    build_report,
    load_probe_file,
    load_ratings_file,
    parse_ratings_file,
    write_report,
)
from judgecheck.resample import DEFAULT_SEED

EXAMPLE_SOURCE = "example_ratings.json (shipped with judgecheck)"


def build_parser() -> argparse.ArgumentParser:
    """Build the argument parser.

    Returns:
        The parser, with ``report`` as its one subcommand.
    """
    parser = argparse.ArgumentParser(
        prog="judgecheck",
        description="Measure an LLM judge's reliability: agreement, stability, calibration and "
        "recorded bias probes. Reliability, not validity: it cannot say the judge is right.",
    )
    parser.add_argument("--version", action="version", version=f"judgecheck {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    report = sub.add_parser(
        "report",
        help="report every statistic a ratings file supports, and name the ones it cannot",
        description="Ratings file in, report out: agreement, stability, calibration, and "
        "recorded bias probes, as report.json and report.md from the same computed object.",
    )
    report.add_argument(
        "ratings",
        nargs="?",
        default=None,
        help="path to a ratings JSON file (see the README for the format)",
    )
    report.add_argument(
        "--example",
        action="store_true",
        help="run on the shipped synthetic example instead of a file",
    )
    report.add_argument(
        "--probe",
        action="append",
        default=[],
        metavar="FILE",
        help="a recorded probe result (a probe result's to_dict() as JSON); repeatable",
    )
    report.add_argument(
        "--out",
        default="judgecheck-report",
        metavar="DIR",
        help="directory to write report.json and report.md into (default: %(default)s)",
    )
    report.add_argument(
        "--resamples",
        type=int,
        default=REPORT_RESAMPLES,
        metavar="B",
        help="bootstrap resamples for every interval (default: %(default)s)",
    )
    report.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        metavar="N",
        help="bootstrap seed, recorded in the report (default: %(default)s)",
    )
    report.add_argument(
        "--bins",
        type=int,
        default=10,
        metavar="N",
        help="calibration bins, for both schemes: equal-width over the declared judge scale, "
        "and equal-mass, which caps at the number of distinct scores (default: %(default)s)",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command line.

    Args:
        argv: Arguments to parse; ``None`` uses ``sys.argv``.

    Returns:
        Process exit code: 0 on success, 2 on an expected input error.
    """
    args = build_parser().parse_args(argv)
    try:
        if args.example and args.ratings is not None:
            raise DataError("pass a ratings file or --example, not both")
        if args.example:
            file = parse_ratings_file(json.loads(example_ratings_text()), source=EXAMPLE_SOURCE)
        elif args.ratings is not None:
            file = load_ratings_file(args.ratings)
        else:
            raise DataError("pass a ratings file, or --example to use the shipped dataset")
        probes = [load_probe_file(p) for p in args.probe]
        report = build_report(
            file,
            probes=probes,
            n_resamples=args.resamples,
            seed=args.seed,
            bins=args.bins,
            version=__version__,
        )
        json_path, md_path = write_report(report, Path(args.out))
    except (DataError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(report.to_markdown(), end="")
    print(f"\nwritten: {json_path} and {md_path}", file=sys.stderr)
    return 0


if __name__ == "__main__":  # pragma: no cover - exercised via the console script
    sys.exit(main())
