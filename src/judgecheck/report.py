"""One command's worth of logic: a ratings file in, a full judge-quality report out.

This module is composition, not new statistics. Every number in the report is produced by a
function that already exists elsewhere in the package and carries its own tests against worked
examples; what lives here is the file format, the decisions about *which* of those functions a
given file supports, and the two renderings — JSON for machines, Markdown for people — emitted
from the same computed object so they cannot drift (``DESIGN.md`` §10).

**The ratings file** is JSON with the long-format shape of ``DESIGN.md`` §2::

    {
      "level": "ordinal",
      "categories": ["1", "2", "3", "4", "5"],
      "roles": {"judge:frontier": "judge", "human:ann": "human"},
      "scale": {"judge": [1, 5], "human": [1, 5]},
      "ratings": [
        {"unit": "q000", "rater": "judge:frontier#run1", "value": "3"},
        ...
      ]
    }

* ``level`` and ``ratings`` are required; everything else is optional, and every optional block
  a file omits turns the sections needing it into a named "not measured", never into a guess.
* A ``#`` in a rater name marks a repeated run: ``judge:frontier#run1`` and
  ``judge:frontier#run2`` are two passes by the *same* judge. Runs feed stability (§7); they are
  **not** extra raters for agreement — see :meth:`RatingsFile.distinct_view`.
* ``roles`` maps each base rater to ``"judge"`` or ``"human"``. When present it must cover
  every rater: a typo that silently dropped a human from the panel would change every
  downstream number, so an incomplete role map is an error, not a warning.
* ``scale`` declares the judge's and the humans' score ranges and is the explicit opt-in to
  calibration, which treats scores as interval measurements (§3, §8).
* ``about`` is free-text provenance, carried into both report halves verbatim. The shipped
  example uses it to say its ratings are synthetic; recorded data should use it to say where
  the ratings came from.
* Unknown keys are errors. A misspelled ``"scales"`` block that was ignored would produce a
  report silently missing its calibration section.
"""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from judgecheck.agreement import (
    AlphaResult,
    CorrelationResult,
    GwetResult,
    ICCResult,
    KappaResult,
    alpha,
    cohen_kappa,
    fleiss_kappa,
    gwet_ac1,
    icc,
    rank_correlations,
)
from judgecheck.agreement.kappa import Weighting
from judgecheck.calibration import (
    BinScheme,
    BinSensitivity,
    CalibrationCurve,
    ScaleMap,
    bin_sensitivity,
    ece_interval,
    reliability_curve,
)
from judgecheck.data import DataError, Level, Ratings, Value
from judgecheck.precision import PrecisionEstimate, observed_design_sensitivity
from judgecheck.recommend import Recommendation, recommend
from judgecheck.resample import (
    DEFAULT_SEED,
    DEFAULT_THRESHOLDS,
    BootstrapResult,
    alpha_with_interval,
    cluster_bootstrap,
)
from judgecheck.stability import StabilityReport, stability

ROLE_JUDGE = "judge"
ROLE_HUMAN = "human"
KNOWN_ROLES = (ROLE_JUDGE, ROLE_HUMAN)
KNOWN_FILE_KEYS = ("about", "level", "categories", "roles", "scale", "ratings")

#: Bootstrap resamples used by the report command. Deliberately below the library default of
#: 10,000: the report runs several bootstraps in one command and is meant to be interactive.
#: The Monte Carlo error this buys is visible in interval endpoints at the third decimal, not
#: the first, and ``--resamples`` raises it when a report is being published rather than read.
REPORT_RESAMPLES = 2_000

#: What each bias probe needs that a ratings file cannot carry. A probe is an experiment — a
#: controlled manipulation with both arms recorded — not a statistic of observational ratings.
PROBE_REQUIREMENTS: tuple[tuple[str, str], ...] = (
    ("position", "the same candidate pair judged in both presentation orders (SwapTrial)"),
    ("verbosity", "paired scores for a concise answer and its padded superset (LengthTrial)"),
    (
        "self_preference",
        "paired scores for own-family vs other-family answers, plus human scores of both "
        "(SelfPreferenceTrial)",
    ),
    (
        "formatting",
        "paired scores for a markdown answer and its token-identical prose twin (FormattingTrial)",
    ),
    (
        "sycophancy",
        "four verdicts per item: neutral and under an asserted answer, for both the correct "
        "and the incorrect answer (SycophancyTrial)",
    ),
)
KNOWN_PROBES = tuple(name for name, _ in PROBE_REQUIREMENTS)

#: The latent alpha at which the report simulates its own design's resolution: Krippendorff's
#: (2004) lowest defensible value, because the question a reader brings to a borderline alpha is
#: whether the design could tell it apart from that line (``DESIGN.md`` section 5).
SENSITIVITY_ALPHA = DEFAULT_THRESHOLDS[0]

#: Printed with every agreement section (``DESIGN.md`` section 4.2).
THRESHOLD_NOTE = (
    "The P(<0.667) and P(<0.8) cutoffs are Krippendorff (2004)'s proposals for content "
    "analysis: conventions, not laws. Landis & Koch's adjectives are not printed; they have no "
    "theoretical basis (DESIGN.md section 4.2)."
)


# ====================================================================== the ratings file


@dataclass(frozen=True, slots=True)
class RaterInfo:
    """One base rater: its role and its runs.

    Attributes:
        base: The rater's name with any ``#run`` suffix removed.
        role: ``"judge"``, ``"human"``, or ``None`` when the file declared no roles.
        runs: Full rater names as they appear in the data, one per run, in run order (suffixes
            sorted shortest-first then lexicographically, so ``run2`` precedes ``run10``). A
            rater with no ``#`` suffix has exactly itself here.
    """

    base: str
    role: str | None
    runs: tuple[str, ...]

    @property
    def n_runs(self) -> int:
        """Number of recorded runs."""
        return len(self.runs)

    @property
    def first_run(self) -> str:
        """The full rater name of the first run — the one agreement and calibration use."""
        return self.runs[0]


@dataclass(frozen=True, slots=True)
class RatingsFile:
    """A parsed ratings file: the data plus the declarations the report keys off.

    Attributes:
        ratings: The full dataset, with every run of every rater as a distinct rater.
        raters: One entry per base rater, sorted by name.
        scale: The judge/human scale declaration, or ``None`` if the file omitted it.
        roles_declared: Whether the file carried a ``roles`` block.
        source: The file's basename, recorded in the report (never the full path, which is a
            property of the machine the report ran on, not of the data).
        about: The file's free-text provenance, or ``None``.
    """

    ratings: Ratings
    raters: tuple[RaterInfo, ...]
    scale: ScaleMap | None
    roles_declared: bool
    source: str
    about: str | None = None

    @property
    def judges(self) -> tuple[RaterInfo, ...]:
        """Raters declared as judges."""
        return tuple(r for r in self.raters if r.role == ROLE_JUDGE)

    @property
    def humans(self) -> tuple[RaterInfo, ...]:
        """Raters declared as humans."""
        return tuple(r for r in self.raters if r.role == ROLE_HUMAN)

    def view(self, bases: Sequence[str]) -> Ratings:
        """Return the first-run ratings of ``bases``, renamed to their base names.

        One run per rater, because repeated runs of one judge are not extra raters: they share
        that judge's systematic behaviour, so feeding them into a between-rater coefficient
        would mix self-agreement into it and overweight the judge (``DESIGN.md`` §7). The first
        run is used rather than a per-unit average because averaging integer scores makes an
        interval claim the data's declared level may not support.

        Args:
            bases: Base rater names to include.

        Returns:
            A dataset with one rater per base name.
        """
        chosen = {r.first_run: r.base for r in self.raters if r.base in set(bases)}
        r = self.ratings
        records = [
            (r.units[u], chosen[r.raters[ri]], _value_of(r, v))
            for u, ri, v in zip(r.unit_index, r.rater_index, r.values, strict=True)
            if r.raters[ri] in chosen
        ]
        return Ratings.from_records(records, level=r.level, categories=r.categories)

    def distinct_view(self) -> Ratings:
        """Return the first-run ratings of every base rater. See :meth:`view`."""
        return self.view([r.base for r in self.raters])

    def runs_of(self, info: RaterInfo) -> list[list[Value | None]]:
        """Return ``info``'s runs as aligned sequences over every unit, ``None`` where absent.

        Args:
            info: The rater whose runs to extract.

        Returns:
            One inner list per run, aligned with :attr:`Ratings.units`, in the shape
            :func:`judgecheck.stability.stability` consumes.
        """
        matrix = self.ratings.matrix()
        rows = []
        for full in info.runs:
            row = matrix[self.ratings.raters.index(full)]
            rows.append([None if np.isnan(x) else _value_of(self.ratings, x) for x in row])
        return rows


def _value_of(ratings: Ratings, numeric: float) -> Value:
    """Convert an internal numeric code back to the caller-facing rating value."""
    if ratings.categories is None:
        return float(numeric)
    return ratings.categories[int(numeric)]


def parse_ratings_file(payload: object, *, source: str) -> RatingsFile:
    """Validate a decoded ratings-file payload.

    Args:
        payload: The decoded JSON value.
        source: Name to record as the data's origin, e.g. the file's basename.

    Returns:
        The parsed file.

    Raises:
        DataError: If the payload violates the format documented in the module docstring.
    """
    if not isinstance(payload, Mapping):
        raise DataError(f"a ratings file must be a JSON object; got {type(payload).__name__}")
    unknown = sorted(set(payload) - set(KNOWN_FILE_KEYS))
    if unknown:
        raise DataError(
            f"unknown key(s) {unknown!r} in the ratings file; known keys are "
            f"{list(KNOWN_FILE_KEYS)!r}. Unknown keys are errors because a misspelled block "
            "would otherwise be silently ignored and its report section silently wrong."
        )
    if "level" not in payload:
        levels = [x.value for x in Level]
        raise DataError(f"the ratings file must declare 'level' (one of {levels})")
    if "ratings" not in payload:
        raise DataError("the ratings file must carry a non-empty 'ratings' list")
    raw_ratings = payload["ratings"]
    if not isinstance(raw_ratings, Sequence) or isinstance(raw_ratings, str | bytes):
        raise DataError("'ratings' must be a list of {unit, rater, value} records")

    categories = payload.get("categories")
    if categories is not None and (
        not isinstance(categories, Sequence)
        or isinstance(categories, str | bytes)
        or not all(isinstance(c, str) for c in categories)
    ):
        raise DataError("'categories' must be a list of strings in scale order")
    if categories is None and str(payload["level"]) == Level.ORDINAL.value:
        raise DataError(
            "an ordinal ratings file must declare 'categories' -- every point of the scale, in "
            "order, including points nobody used. Weighted kappa depends on the unused points, "
            "and the data cannot say which exist"
        )

    ratings = Ratings.from_records(
        [_as_record(entry) for entry in raw_ratings],
        level=str(payload["level"]),
        categories=None if categories is None else [str(c) for c in categories],
    )

    raters = _group_runs(ratings.raters)
    roles_declared = "roles" in payload and payload["roles"] is not None
    if roles_declared:
        raters = _apply_roles(raters, payload["roles"])
    scale = _parse_scale(payload.get("scale"))
    about = payload.get("about")
    if about is not None and not isinstance(about, str):
        raise DataError("'about' must be a string")
    return RatingsFile(
        ratings=ratings,
        raters=raters,
        scale=scale,
        roles_declared=roles_declared,
        source=source,
        about=about,
    )


def load_ratings_file(path: str | Path) -> RatingsFile:
    """Read and validate a ratings file from disk.

    Args:
        path: Path to the JSON file.

    Returns:
        The parsed file.

    Raises:
        DataError: If the JSON is malformed or violates the format.
        OSError: If the file cannot be read.
    """
    path = Path(path)
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise DataError(f"{path.name} is not valid JSON: {exc}") from exc
    return parse_ratings_file(payload, source=path.name)


def _as_record(entry: object) -> tuple[str, str, Value]:
    if not isinstance(entry, Mapping):
        raise DataError(f"each rating must be a {{unit, rater, value}} object; got {entry!r}")
    missing = [key for key in ("unit", "rater", "value") if key not in entry]
    if missing:
        raise DataError(f"rating record {dict(entry)!r} is missing {missing!r}")
    rater = str(entry["rater"])
    if "#" in rater:
        base, _, suffix = rater.partition("#")
        if not base or not suffix:
            raise DataError(
                f"rater {rater!r}: '#' marks a run suffix, so both halves must be non-empty "
                "(e.g. 'judge:x#run1')"
            )
    value = entry["value"]
    if not isinstance(value, str | int | float) or isinstance(value, bool):
        raise DataError(f"rating value {value!r} must be a string or a number")
    return (str(entry["unit"]), rater, value)


def _group_runs(full_names: Sequence[str]) -> tuple[RaterInfo, ...]:
    by_base: dict[str, dict[str | None, str]] = {}
    for full in full_names:
        base, _, suffix = full.partition("#")
        by_base.setdefault(base, {})[suffix or None] = full
    for base, runs in by_base.items():
        if None in runs and len(runs) > 1:
            raise DataError(
                f"rater {base!r} appears both bare and with run suffixes "
                f"({sorted(v for v in runs.values())!r}); a bare name next to suffixed ones is "
                "ambiguous — is it another run or another rater? Suffix every run."
            )
    return tuple(
        RaterInfo(
            base=base,
            role=None,
            runs=tuple(
                by_base[base][s]
                for s in sorted(by_base[base], key=lambda s: (len(s or ""), s or ""))
            ),
        )
        for base in sorted(by_base)
    )


def _apply_roles(raters: tuple[RaterInfo, ...], raw: object) -> tuple[RaterInfo, ...]:
    if not isinstance(raw, Mapping):
        raise DataError("'roles' must be an object mapping each base rater name to its role")
    roles = {str(k): v for k, v in raw.items()}
    bad = sorted(name for name, role in roles.items() if role not in KNOWN_ROLES)
    if bad:
        raise DataError(
            f"role(s) {[roles[n] for n in bad]!r} for {bad!r} are not recognised; each role "
            f"must be one of {list(KNOWN_ROLES)!r}"
        )
    bases = {r.base for r in raters}
    unknown = sorted(set(roles) - bases)
    if unknown:
        raise DataError(
            f"'roles' names rater(s) {unknown!r} that have no ratings; raters present are "
            f"{sorted(bases)!r}. Run suffixes do not belong in the role map."
        )
    missing = sorted(bases - set(roles))
    if missing:
        raise DataError(
            f"'roles' is missing rater(s) {missing!r}. When roles are declared they must cover "
            "every rater: a rater silently left out of the human panel would change every "
            "downstream number without a trace."
        )
    return tuple(dataclasses.replace(r, role=str(roles[r.base])) for r in raters)


def _parse_scale(raw: object) -> ScaleMap | None:
    if raw is None:
        return None
    if not isinstance(raw, Mapping):
        raise DataError("'scale' must be an object like {'judge': [1, 10], 'human': [1, 5]}")
    unknown = sorted(set(raw) - {"judge", "human"})
    if unknown:
        raise DataError(f"unknown key(s) {unknown!r} in 'scale'; known keys are ['judge', 'human']")
    bounds: dict[str, tuple[float, float]] = {}
    for side in ("judge", "human"):
        if side not in raw:
            raise DataError(f"'scale' must declare {side!r} as a [low, high] pair")
        pair = raw[side]
        if (
            not isinstance(pair, Sequence)
            or isinstance(pair, str | bytes)
            or len(pair) != 2
            or not all(isinstance(x, int | float) and not isinstance(x, bool) for x in pair)
        ):
            raise DataError(f"'scale' {side!r} must be a [low, high] pair of numbers; got {pair!r}")
        bounds[side] = (float(pair[0]), float(pair[1]))
    return ScaleMap(
        human_low=bounds["human"][0],
        human_high=bounds["human"][1],
        judge_low=bounds["judge"][0],
        judge_high=bounds["judge"][1],
    )


def load_probe_file(path: str | Path) -> tuple[str, dict[str, object]]:
    """Read a recorded probe result, as emitted by a probe result's ``to_dict()``.

    Args:
        path: Path to the JSON file.

    Returns:
        ``(source basename, the probe record)``.

    Raises:
        DataError: If the file is not a probe record with a recognised ``"probe"`` key.
        OSError: If the file cannot be read.
    """
    path = Path(path)
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise DataError(f"{path.name} is not valid JSON: {exc}") from exc
    if not isinstance(payload, Mapping):
        raise DataError(f"{path.name}: a probe record must be a JSON object")
    record = {str(k): v for k, v in payload.items()}
    _validate_probe_record(path.name, record)
    return (path.name, record)


def _validate_probe_record(source: str, record: Mapping[str, object]) -> None:
    """Refuse anything that is not a probe result's ``to_dict()``.

    The check is the one field every probe result emits and the Markdown half renders: its
    ``summary``. A record that merely names a probe -- ``{"probe": "position"}`` -- would
    otherwise embed as "measured" with nothing measured.
    """
    kind = record.get("probe")
    if kind not in KNOWN_PROBES:
        raise DataError(
            f"{source}: 'probe' is {kind!r}; expected one of {list(KNOWN_PROBES)!r}. "
            "Probe records are what each probe result's to_dict() emits."
        )
    summary = record.get("summary")
    if not isinstance(summary, str) or not summary.strip():
        raise DataError(
            f"{source}: a {kind} record without a non-empty 'summary' string is not a probe "
            "result's to_dict() output, so it cannot be reported as measured"
        )


# ====================================================================== report sections


@dataclass(frozen=True, slots=True)
class AlphaBlock:
    """One alpha computation in the agreement section, or the named reason it is absent.

    Attributes:
        label: What this alpha is over, e.g. ``"human panel"``.
        raters: Base rater names it was computed over.
        boot: The bootstrap result, or ``None`` when this block is not computable.
        detail: The point computation with its diagnostics, or ``None``.
        reason: Why the block is absent, when it is.
        note: A reading instruction that applies to a value that exists.
    """

    label: str
    raters: tuple[str, ...] = ()
    boot: BootstrapResult | None = None
    detail: AlphaResult | None = None
    reason: str | None = None
    note: str | None = None

    def to_dict(self) -> dict[str, object]:
        """Return the JSON-facing view."""
        return _jsonable_dict(
            {
                "label": self.label,
                "raters": list(self.raters),
                "alpha": None if self.boot is None else _boot_dict(self.boot),
                "detail": None if self.detail is None else _result_dict(self.detail),
                "reason": self.reason,
                "note": self.note,
            }
        )

    def markdown(self) -> list[str]:
        """Return the human-facing lines."""
        if self.boot is None:
            return [f"- **{self.label}** — not measured: {self.reason}"]
        lines = [f"- **{self.label}** ({', '.join(self.raters)}): {self.boot.summary()}"]
        if self.detail is not None and self.detail.undefined_reason is not None:
            lines.append(f"  - undefined: {self.detail.undefined_reason}")
        if self.note:
            lines.append(f"  - {self.note}")
        return lines


@dataclass(frozen=True, slots=True)
class CoefficientLine:
    """A companion coefficient the design supports, computed alongside alpha.

    Attributes:
        name: The coefficient's name as the recommendation gave it.
        why: The recommendation's reason for reporting it.
        summary: The computed result's one-line summary.
        detail: The computed result's fields, JSON-ready.
        intervals: ``(statistic, bootstrap)`` per number the coefficient reports -- one for a
            kappa, two for the ICC (single, average) and for rank correlation (rho, tau-b) --
            each on the same unit frame, seed and ``B`` as alpha (``DESIGN.md`` section 5).
    """

    name: str
    why: str
    summary: str
    detail: dict[str, object]
    intervals: tuple[tuple[str, BootstrapResult], ...] = ()

    def to_dict(self) -> dict[str, object]:
        """Return the JSON-facing view."""
        return _jsonable_dict(
            {
                "name": self.name,
                "why": self.why,
                "summary": self.summary,
                "detail": self.detail,
                "intervals": {label: _boot_dict(b) for label, b in self.intervals},
            }
        )

    def markdown(self) -> list[str]:
        """Return the human-facing lines."""
        lines = [f"- **{self.name}**: {self.summary}"]
        lines += [f"  - {label}: {boot.summary()}" for label, boot in self.intervals]
        lines.append(f"  - why report it: {self.why}")
        return lines


@dataclass(frozen=True, slots=True)
class PairLine:
    """One judge against one human: agreement, and rank association where the scale is ordered.

    Attributes:
        raters: ``(judge, human)`` base names.
        alpha: Two-rater alpha with its bootstrap -- the observed number the §7 ceiling bounds.
        rank: Rank correlation over the units both rated, or ``None`` on nominal data.
        rank_intervals: Bootstrap intervals for rho and tau-b, empty when ``rank`` is ``None``.
    """

    raters: tuple[str, str]
    alpha: BootstrapResult
    rank: CorrelationResult | None
    rank_intervals: tuple[tuple[str, BootstrapResult], ...] = ()

    def to_dict(self) -> dict[str, object]:
        """Return the JSON-facing view."""
        return _jsonable_dict(
            {
                "raters": list(self.raters),
                "alpha": _boot_dict(self.alpha),
                "rank": None if self.rank is None else _result_dict(self.rank),
                "rank_intervals": {label: _boot_dict(b) for label, b in self.rank_intervals},
            }
        )

    def markdown(self) -> list[str]:
        """Return the human-facing lines."""
        lines = [f"- **{self.raters[0]} vs {self.raters[1]}**, alpha: {self.alpha.summary()}"]
        if self.rank is not None:
            lines.append(f"  - {self.rank.summary()}")
            lines += [f"  - {label}: {boot.summary()}" for label, boot in self.rank_intervals]
        return lines


@dataclass(frozen=True, slots=True)
class AgreementSection:
    """Agreement over distinct raters: overall, the human panel, and each judge against it.

    Attributes:
        overall: Alpha over every base rater's first run.
        human_panel: Alpha over the humans alone — their own reliability, which is also the
            ceiling-partner estimate stability uses.
        judge_vs_panel: Per judge, alpha over that judge plus the humans.
        companions: The other coefficients the §4 decision table admits for this design.
        pairs: Each judge against each human: two-rater alpha (what the §7 ceiling bounds) and
            rank association (§4: "both, always").
        pairs_reason: Why ``pairs`` is empty, when it is.
        rank_reason: Why the pairs carry no rank association, when they do not.
        sensitivity: What an alpha on this design's shape resolves, simulated (§5).
        sensitivity_reason: Why ``sensitivity`` is absent, when it is.
    """

    overall: AlphaBlock
    human_panel: AlphaBlock
    judge_vs_panel: tuple[AlphaBlock, ...]
    companions: tuple[CoefficientLine, ...]
    pairs: tuple[PairLine, ...] = ()
    pairs_reason: str | None = None
    rank_reason: str | None = None
    sensitivity: PrecisionEstimate | None = None
    sensitivity_reason: str | None = None

    def to_dict(self) -> dict[str, object]:
        """Return the JSON-facing view."""
        sensitivity = None
        if self.sensitivity is not None:
            e = self.sensitivity
            sensitivity = _jsonable_dict(
                {
                    "latent_alpha": SENSITIVITY_ALPHA,
                    "n_units": e.n_units,
                    "n_simulations": e.n_simulations,
                    "confidence": e.confidence,
                    "mean": e.mean,
                    "sd": e.sd,
                    "low": e.low,
                    "high": e.high,
                    "half_width": e.half_width,
                    "n_undefined": e.n_undefined,
                    "seed": e.seed,
                    "split_gap": e.split_gap,
                    "summary": e.summary(),
                }
            )
        return {
            "overall": self.overall.to_dict(),
            "human_panel": self.human_panel.to_dict(),
            "judge_vs_panel": [b.to_dict() for b in self.judge_vs_panel],
            "companions": [c.to_dict() for c in self.companions],
            "pairs": [a.to_dict() for a in self.pairs],
            "pairs_reason": self.pairs_reason,
            "rank_reason": self.rank_reason,
            "sensitivity": sensitivity,
            "sensitivity_reason": self.sensitivity_reason,
            "threshold_note": THRESHOLD_NOTE,
        }

    def markdown(self) -> list[str]:
        """Return the human-facing lines."""
        lines = ["## agreement", ""]
        lines += self.overall.markdown()
        lines += self.human_panel.markdown()
        for block in self.judge_vs_panel:
            lines += block.markdown()
        lines += ["", THRESHOLD_NOTE, ""]
        if self.sensitivity is not None:
            half = self.sensitivity.half_width
            lines += [
                "What this design can resolve (simulated at its own shape: raters, categories, "
                f"missingness, {self.sensitivity.n_units} units; latent alpha "
                f"{SENSITIVITY_ALPHA:g}):",
                "",
                "```",
                self.sensitivity.summary(),
                "```",
                "",
                f"An alpha from a design like this one lands within about +/-{half:.2f} of its "
                "own expected value in 95% of samples, so an observed alpha closer than that to "
                "a threshold it is compared with cannot be told apart from it at this design "
                "size. (Two alphas computed on the same units are correlated, so this band "
                "does not bound their difference.) Simulated under the latent-scale model at "
                "this design's shape: a property of the design, not a measurement of these "
                "ratings.",
            ]
        else:
            lines.append(f"What this design can resolve: not computed -- {self.sensitivity_reason}")
        if self.companions:
            lines += ["", "Companion coefficients this design supports:", ""]
            for c in self.companions:
                lines += c.markdown()
        lines += ["", "Each judge against each human, pairwise:", ""]
        if self.pairs:
            for a in self.pairs:
                lines += a.markdown()
            lines += [
                "",
                "The pairwise alpha is the number the stability section's ceiling bounds: one "
                "judge against one rater whose reliability is the panel's. The judge-with-panel "
                "alpha above contains human-human pairs and is not comparable with that ceiling.",
            ]
            if self.rank_reason is None:
                lines += [
                    "",
                    "Rank correlation is association, not agreement: a judge offset from the "
                    "humans by a constant ranks items identically, rho = 1 beside a low alpha. "
                    "Read it if the judge's scores are only used to rank or to gate on a "
                    "relative threshold; read alpha if they are read as absolute.",
                ]
            else:
                lines += ["", f"Rank association not reported: {self.rank_reason}"]
        else:
            lines.append(f"Not reported: {self.pairs_reason}")
        return lines


@dataclass(frozen=True, slots=True)
class StabilityEntry:
    """One rater's stability report.

    Attributes:
        rater: The base rater name.
        report: The stability report over its runs.
        partner_note: Where the ceiling's partner reliability came from.
        joint_ceiling: The same ceiling with both alphas -- the judge's across runs and the
            human panel's -- re-estimated on each resample of units, so the panel alpha's own
            uncertainty is propagated. ``None`` when the partner is not a measured panel.
    """

    rater: str
    report: StabilityReport
    partner_note: str
    joint_ceiling: BootstrapResult | None = None

    def to_dict(self) -> dict[str, object]:
        """Return the JSON-facing view."""
        return _jsonable_dict(
            {
                "rater": self.rater,
                "partner_note": self.partner_note,
                "report": self.report.to_dict(),
                "joint_ceiling": None
                if self.joint_ceiling is None
                else _boot_dict(self.joint_ceiling),
            }
        )


@dataclass(frozen=True, slots=True)
class StabilitySection:
    """Stability per rater with repeated runs, or the reason there is none.

    Attributes:
        entries: One entry per rater with at least two runs.
        reason: Why the section is empty, when it is.
    """

    entries: tuple[StabilityEntry, ...]
    reason: str | None

    def to_dict(self) -> dict[str, object]:
        """Return the JSON-facing view."""
        return {"entries": [e.to_dict() for e in self.entries], "reason": self.reason}

    def markdown(self) -> list[str]:
        """Return the human-facing lines."""
        lines = ["## stability (same items, repeated runs)", ""]
        if not self.entries:
            lines.append(f"Not measured: {self.reason}")
            return lines
        for e in self.entries:
            lines += [f"### {e.rater} — {e.report.n_runs} runs", ""]
            lines += ["```", e.report.summary(), "```"]
            lines.append(f"Ceiling partner: {e.partner_note}")
            if e.joint_ceiling is not None:
                lines += [
                    "",
                    "Ceiling with the panel's uncertainty propagated (alpha_self and the panel "
                    f"alpha re-estimated together on each resample of units): "
                    f"{e.joint_ceiling.summary()}",
                ]
            lines.append("")
        return lines[:-1] if lines[-1] == "" else lines


@dataclass(frozen=True, slots=True)
class CalibrationEntry:
    """One judge's calibration against the mean human label.

    Attributes:
        judge: The judge's base rater name.
        n_items: Units where both the judge's first run and at least one human rated.
        curve: The equal-width reliability curve.
        ece: The equal-width ECE with its item-bootstrap interval.
        sensitivity: The bin-count sensitivity strip (equal-width).
        notes: Reading instructions: the scale map, the interval claim, the first-run rule.
        curve_mass: The equal-mass reliability curve. Both schemes are reported because the
            choice moves ECE and neither is neutral (``DESIGN.md`` section 8).
        ece_mass: The equal-mass ECE with its item-bootstrap interval.
    """

    judge: str
    n_items: int
    curve: CalibrationCurve
    ece: BootstrapResult
    sensitivity: BinSensitivity
    notes: tuple[str, ...]
    curve_mass: CalibrationCurve
    ece_mass: BootstrapResult

    def to_dict(self) -> dict[str, object]:
        """Return the JSON-facing view."""
        return _jsonable_dict(
            {
                "judge": self.judge,
                "n_items": self.n_items,
                "curve": self.curve.to_dict(),
                "ece": _boot_dict(self.ece),
                "curve_mass": self.curve_mass.to_dict(),
                "ece_mass": _boot_dict(self.ece_mass),
                "sensitivity": self.sensitivity.to_dict(),
                "notes": list(self.notes),
            }
        )


@dataclass(frozen=True, slots=True)
class CalibrationSection:
    """Calibration per judge, plus every judge that could not be calibrated and why.

    Attributes:
        entries: One entry per calibrated judge.
        skipped: ``(judge, reason)`` for judges the data could not support.
        reason: Why the whole section is absent, when it is.
    """

    entries: tuple[CalibrationEntry, ...]
    skipped: tuple[tuple[str, str], ...]
    reason: str | None

    def to_dict(self) -> dict[str, object]:
        """Return the JSON-facing view."""
        return {
            "entries": [e.to_dict() for e in self.entries],
            "skipped": [list(s) for s in self.skipped],
            "reason": self.reason,
        }

    def markdown(self) -> list[str]:
        """Return the human-facing lines."""
        lines = ["## calibration (judge score vs mean human label)", ""]
        if self.reason is not None:
            lines.append(f"Not measured: {self.reason}")
            return lines
        for e in self.entries:
            lines += [f"### {e.judge} — {e.n_items} paired item(s)", ""]
            lines += ["```", e.curve.summary(), "```"]
            lines.append(f"ECE (equal-width), item bootstrap: {e.ece.summary()}")
            lines += ["", "```", e.curve_mass.summary(), "```"]
            lines.append(f"ECE (equal-mass), item bootstrap: {e.ece_mass.summary()}")
            lines += ["", "```", e.sensitivity.summary(), "```", ""]
            for note in e.notes:
                lines.append(f"- {note}")
            lines.append("")
        for judge, why in self.skipped:
            lines.append(f"- **{judge}** — not calibrated: {why}")
        return lines[:-1] if lines and lines[-1] == "" else lines


@dataclass(frozen=True, slots=True)
class ProbeSection:
    """Recorded probe results, and the probes this file cannot run.

    Attributes:
        measured: ``(source filename, probe record)`` pairs supplied to the report.
        not_measured: ``(probe name, what it needs)`` for every probe without a record.
    """

    measured: tuple[tuple[str, dict[str, object]], ...]
    not_measured: tuple[tuple[str, str], ...]

    def to_dict(self) -> dict[str, object]:
        """Return the JSON-facing view."""
        return _jsonable_dict(
            {
                "measured": [{"source": src, "record": rec} for src, rec in self.measured],
                "not_measured": [
                    {"probe": name, "needs": needs} for name, needs in self.not_measured
                ],
            }
        )

    def markdown(self) -> list[str]:
        """Return the human-facing lines."""
        lines = ["## bias probes", ""]
        for src, rec in self.measured:
            lines += [
                f"- **{rec.get('probe')}** (recorded, from `{src}`):",
                "",
                "```",
                str(rec.get("summary")),
                "```",
                "",
            ]
        for name, needs in self.not_measured:
            lines.append(
                f"- **{name}** — not measured. A ratings file cannot carry it: it needs {needs}."
            )
        lines += [
            "",
            'A probe that was not run says nothing about the bias it probes for. "Not '
            'measured" is never "unbiased".',
        ]
        return lines


# ====================================================================== the report


@dataclass(frozen=True, slots=True)
class JudgeReport:
    """The full judge-quality report, from which both output formats are rendered.

    Attributes:
        source: Basename of the ratings file.
        version: Package version that produced the report.
        seed: Bootstrap seed every interval in the report used.
        n_resamples: Bootstrap resamples every interval in the report used.
        about: The ratings file's own provenance statement, or ``None``.
        dataset: One-paragraph shape description of the data.
        roster: One line per base rater: name, role, runs.
        first_run_note: The rule agreement and calibration applied to repeated runs.
        level_note: The printed assumption an interval or ratio declaration makes, or ``None``.
        recommendation: The §4 decision table applied to the distinct-rater view.
        agreement: The agreement section.
        stability: The stability section.
        calibration: The calibration section.
        probes: The probe section.
        limitations: What this report cannot tell you (``DESIGN.md`` §1.1).
    """

    source: str
    version: str
    seed: int
    n_resamples: int
    about: str | None
    dataset: str
    roster: tuple[str, ...]
    first_run_note: str
    recommendation: Recommendation
    agreement: AgreementSection
    stability: StabilitySection
    calibration: CalibrationSection
    probes: ProbeSection
    limitations: tuple[str, ...]
    level_note: str | None = None

    def to_dict(self) -> dict[str, object]:
        """Return the machine half: JSON-serialisable, ``NaN``-free.

        Undefined statistics appear as ``null`` next to a prose reason, never as ``NaN`` —
        ``NaN`` is not valid JSON and most parsers either reject it or, worse, accept it and
        propagate it silently.
        """
        return {
            "report": "judgecheck",
            "source": self.source,
            "version": self.version,
            "seed": self.seed,
            "n_resamples": self.n_resamples,
            "about": self.about,
            "dataset": self.dataset,
            "roster": list(self.roster),
            "first_run_note": self.first_run_note,
            "level_note": self.level_note,
            "recommendation": _jsonable(
                {
                    "shape": self.recommendation.shape,
                    "primary": self.recommendation.primary,
                    "reason": self.recommendation.reason,
                    "also": [list(pair) for pair in self.recommendation.also],
                    "unavailable": [list(pair) for pair in self.recommendation.unavailable],
                }
            ),
            "agreement": self.agreement.to_dict(),
            "stability": self.stability.to_dict(),
            "calibration": self.calibration.to_dict(),
            "probes": self.probes.to_dict(),
            "limitations": list(self.limitations),
        }

    def to_markdown(self) -> str:
        """Return the human half, rendered from the same object as :meth:`to_dict`."""
        lines = [
            f"# judgecheck report — {self.source}",
            "",
            f"Generated by judgecheck {self.version}; seed {self.seed}; every agreement, "
            f"stability and calibration interval is a {self.n_resamples}-resample bootstrap "
            "percentile interval over units; an embedded probe record keeps its own intervals, "
            "as recorded.",
            "",
            "## the data",
            "",
            self.dataset,
            "",
        ]
        if self.about:
            lines += [f"> {self.about}", ""]
        lines += [f"- {line}" for line in self.roster]
        lines += ["", self.first_run_note, ""]
        if self.level_note:
            lines += [self.level_note, ""]
        lines += ["## what this design supports", "", "```", self.recommendation.summary(), "```"]
        lines.append("")
        lines += self.agreement.markdown()
        lines.append("")
        lines += self.stability.markdown()
        lines.append("")
        lines += self.calibration.markdown()
        lines.append("")
        lines += self.probes.markdown()
        lines += ["", "## what this report cannot tell you", ""]
        lines += [f"- {item}" for item in self.limitations]
        return "\n".join(lines) + "\n"


LIMITATIONS: tuple[str, ...] = (
    "Reliability is not validity. Two raters can agree and both be wrong; agreement against "
    "another LLM measures shared behaviour, not correctness.",
    "The human labels are another rater, not ground truth. Their own alpha is reported above, "
    "and it caps what agreement with them can show: the ceiling is sqrt(alpha_self * panel "
    "alpha), printed in the stability section when the judge was run more than once, and a "
    "judge near that ceiling may be as good as these labels are able to reveal.",
    "Every number is scoped to the items in this file. Nothing here transfers to a different "
    "task or item distribution.",
    "A bias probe that was not run, or that did not fire at this sample size, is 'not "
    "measured' or 'not detected' — never 'absent'.",
    "This report measures behaviour, not mechanism: it cannot say why a judge is unstable or "
    "miscalibrated.",
    "The five bias probes are not a taxonomy of judge failure; a judge can fail in ways none of "
    "them manipulates.",
    "Every agreement, stability and calibration interval is a percentile bootstrap over "
    "units with no bias correction, and each "
    "P(<t) is the share of bootstrap resamples below t -- not a probability that the true "
    "value lies below t. This package's own coverage simulation put these intervals a little "
    "under their nominal 95% but within its Monte Carlo error: a shortfall is expected for an "
    "uncorrected percentile bootstrap and is not established. Read them as possibly too "
    "narrow, not as exact.",
)


def build_report(
    file: RatingsFile,
    *,
    probes: Sequence[tuple[str, dict[str, object]]] = (),
    n_resamples: int = REPORT_RESAMPLES,
    seed: int = DEFAULT_SEED,
    bins: int = 10,
    version: str = "0.0.0-unknown",
) -> JudgeReport:
    """Compute every section the file supports.

    Args:
        file: The parsed ratings file.
        probes: Recorded probe results to embed, as ``(source, record)`` pairs from
            :func:`load_probe_file`.
        n_resamples: Bootstrap resamples for every interval in the report.
        seed: Bootstrap seed for every interval in the report.
        bins: Bin count for the calibration reliability curve.
        version: Package version string to stamp into the report.

    Returns:
        The report.

    Raises:
        DataError: If ``n_resamples`` or ``bins`` is not positive, or a duplicate probe kind
            is supplied.
    """
    if n_resamples < 1:
        raise DataError("n_resamples must be at least 1")
    if bins < 1:
        raise DataError("bins must be at least 1")

    distinct = file.distinct_view()
    agreement = _agreement_section(file, distinct, n_resamples=n_resamples, seed=seed)
    return JudgeReport(
        source=file.source,
        version=version,
        seed=seed,
        n_resamples=n_resamples,
        about=file.about,
        dataset=file.ratings.describe(),
        roster=tuple(_roster_line(r) for r in file.raters),
        first_run_note=(
            "Agreement and calibration use each rater's first run only; repeated runs are the "
            "same rater again, not new raters, and they are read in the stability section. "
            "Averaging runs instead would make an interval claim about the scale."
        ),
        recommendation=recommend(distinct),
        agreement=agreement,
        stability=_stability_section(
            file, agreement.human_panel, n_resamples=n_resamples, seed=seed
        ),
        calibration=_calibration_section(file, bins=bins, n_resamples=n_resamples, seed=seed),
        probes=_probe_section(probes),
        limitations=LIMITATIONS,
        level_note=_level_note(file.ratings.level),
    )


def _level_note(level: Level) -> str | None:
    """The §3 caveat: an interval or ratio declaration is an assumption, printed as one."""
    if level not in (Level.INTERVAL, Level.RATIO):
        return None
    zero = " and that zero is a true zero" if level is Level.RATIO else ""
    return (
        f"The file declares level={level.value}: every coefficient here treats equal score "
        f"differences as equal distances, i.e. asserts the scale points are equally spaced"
        f"{zero}. Nothing in the data checks that (DESIGN.md section 3). If these are rubric "
        "points, declare the file ordinal."
    )


def write_report(report: JudgeReport, out_dir: str | Path) -> tuple[Path, Path]:
    """Write ``report.json`` and ``report.md`` into ``out_dir``, creating it if needed.

    Args:
        report: The report to write.
        out_dir: Target directory.

    Returns:
        ``(json path, markdown path)``.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    json_path = out / "report.json"
    md_path = out / "report.md"
    json_path.write_text(
        json.dumps(report.to_dict(), indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    md_path.write_text(report.to_markdown(), encoding="utf-8")
    return (json_path, md_path)


# ====================================================================== section builders


def _roster_line(r: RaterInfo) -> str:
    role = r.role if r.role is not None else "role undeclared"
    if r.n_runs == 1:
        return f"`{r.base}` — {role}, 1 run"
    suffixes = ", ".join(full.partition("#")[2] for full in r.runs)
    return f"`{r.base}` — {role}, {r.n_runs} runs ({suffixes})"


def _agreement_section(
    file: RatingsFile, distinct: Ratings, *, n_resamples: int, seed: int
) -> AgreementSection:
    if distinct.n_raters >= 2:
        overall = AlphaBlock(
            label="all raters, first runs",
            raters=distinct.raters,
            boot=alpha_with_interval(distinct, n_resamples=n_resamples, seed=seed),
            detail=alpha(distinct),
        )
    else:
        overall = AlphaBlock(
            label="all raters, first runs",
            reason="a single rater cannot agree or disagree with anyone; agreement needs a "
            "second rater (repeated runs of the same rater are stability, below)",
        )

    humans = [r.base for r in file.humans]
    if not file.roles_declared:
        human_panel = AlphaBlock(
            label="human panel",
            reason="the file declares no roles; add a 'roles' block mapping each rater to "
            "'judge' or 'human'",
        )
    elif len(humans) >= 2:
        panel = file.view(humans)
        human_panel = AlphaBlock(
            label="human panel",
            raters=panel.raters,
            boot=alpha_with_interval(panel, n_resamples=n_resamples, seed=seed),
            detail=alpha(panel),
            note="this is the labels' own reliability — the yardstick every judge-vs-human "
            "number below should be read against",
        )
    else:
        human_panel = AlphaBlock(
            label="human panel",
            reason=f"{len(humans)} human rater(s); the panel's own reliability needs at "
            "least two humans rating shared units",
        )

    judge_blocks: list[AlphaBlock] = []
    if file.roles_declared and humans:
        for judge in file.judges:
            joint = file.view([judge.base, *humans])
            if len(humans) == 1:
                note = "a direct two-rater alpha between the judge and the one human"
            else:
                note = (
                    "human-human pairs are inside this number too: read it against the human "
                    "panel line. A judge that does not pull the panel's alpha down is "
                    "compatible with it, but the difference between these two lines carries no "
                    "interval here and the design-resolution band below is the scale to read it "
                    "on: a gap inside that band is not a finding"
                )
            if set(joint.raters) == set(distinct.raters) and overall.boot is not None:
                # One judge and the humans are the whole roster: this is the all-raters
                # computation under another label, so reuse it rather than printing the same
                # number twice as if it were a second measurement.
                judge_blocks.append(
                    AlphaBlock(
                        label=f"{judge.base} with the human panel",
                        raters=joint.raters,
                        boot=overall.boot,
                        detail=overall.detail,
                        note="identical to the all-raters line, because every rater is either "
                        "this judge or a human — " + note,
                    )
                )
                continue
            judge_blocks.append(
                AlphaBlock(
                    label=f"{judge.base} with the human panel",
                    raters=joint.raters,
                    boot=alpha_with_interval(joint, n_resamples=n_resamples, seed=seed),
                    detail=alpha(joint),
                    note=note,
                )
            )

    pairs, pairs_reason, rank_reason = _pairs(file, distinct, n_resamples=n_resamples, seed=seed)
    sensitivity, sensitivity_reason = _sensitivity(distinct, seed=seed)
    return AgreementSection(
        overall=overall,
        human_panel=human_panel,
        judge_vs_panel=tuple(judge_blocks),
        companions=_companions(distinct, n_resamples=n_resamples, seed=seed),
        pairs=pairs,
        pairs_reason=pairs_reason,
        rank_reason=rank_reason,
        sensitivity=sensitivity,
        sensitivity_reason=sensitivity_reason,
    )


Statistic = Callable[[Ratings], float]


def _guarded(statistic: Statistic) -> Statistic:
    """Turn a resample the coefficient refuses into a counted degenerate replicate."""

    def run(sample: Ratings) -> float:
        try:
            return statistic(sample)
        except DataError:
            return float("nan")

    return run


def _cohen_value(weights: Weighting) -> Statistic:
    return lambda r: cohen_kappa(r, weights=weights).value


def _pair_rank(a: str, b: str, *, tau: bool) -> Statistic:
    def stat(r: Ratings) -> float:
        result = rank_correlations(r, a, b)
        return result.kendall_tau_b if tau else result.spearman

    return stat


def _intervals(
    ratings: Ratings,
    statistics: Sequence[tuple[str, Statistic]],
    *,
    n_resamples: int,
    seed: int,
) -> tuple[tuple[str, BootstrapResult], ...]:
    """Bootstrap each statistic on the report's frame: same units, same seed, same ``B``.

    No tail masses: P(<0.667) is a statement about alpha's conventions and would mean nothing
    beside a kappa or a correlation.
    """
    return tuple(
        (
            label,
            cluster_bootstrap(
                ratings, _guarded(stat), n_resamples=n_resamples, seed=seed, thresholds=()
            ),
        )
        for label, stat in statistics
    )


def _companions(distinct: Ratings, *, n_resamples: int, seed: int) -> tuple[CoefficientLine, ...]:
    """Compute every coefficient the §4 decision table recommends alongside alpha.

    The dispatch reuses the recommendation's own names, so a companion the table recommends but
    this function cannot compute would surface as a loud KeyError in tests rather than a
    silently missing line. Each companion carries a bootstrap for every number it reports.
    """
    if distinct.n_raters < 2:
        return ()
    lines: list[CoefficientLine] = []
    for name, why in recommend(distinct).also:
        base = name.split("(")[0]
        result: KappaResult | GwetResult | ICCResult | CorrelationResult | AlphaResult
        stats: list[tuple[str, Statistic]]
        if base == "cohen":
            weights: Weighting = "quadratic" if "(quadratic)" in name else "unweighted"
            result = cohen_kappa(distinct, weights=weights)
            stats = [("value", _cohen_value(weights))]
        elif base == "fleiss":
            result = fleiss_kappa(distinct)
            stats = [("value", lambda r: fleiss_kappa(r).value)]
        elif base == "gwet_ac1":
            result = gwet_ac1(distinct)
            stats = [("value", lambda r: gwet_ac1(r).value)]
        elif base == "icc":
            result = icc(distinct)
            stats = [
                ("ICC(2,1)", lambda r: icc(r).single),
                ("ICC(2,k)", lambda r: icc(r).average),
            ]
        elif base == "spearman/kendall":
            result = rank_correlations(distinct)
            stats = [
                ("spearman", lambda r: rank_correlations(r).spearman),
                ("kendall_tau_b", lambda r: rank_correlations(r).kendall_tau_b),
            ]
        elif name == "alpha(nominal)":
            result = alpha(distinct, level=Level.NOMINAL)
            stats = [("value", lambda r: alpha(r, level=Level.NOMINAL).value)]
        else:  # pragma: no cover - guarded by test_companions_cover_every_recommendation
            raise DataError(f"the report has no dispatch for recommended coefficient {name!r}")
        lines.append(
            CoefficientLine(
                name=name,
                why=why,
                summary=result.summary(),
                detail=_result_dict(result),
                intervals=_intervals(distinct, stats, n_resamples=n_resamples, seed=seed),
            )
        )
    return tuple(lines)


def _pairs(
    file: RatingsFile, distinct: Ratings, *, n_resamples: int, seed: int
) -> tuple[tuple[PairLine, ...], str | None, str | None]:
    """Every judge against every human, pairwise (``DESIGN.md`` sections 4 and 7).

    Pairwise because both statistics here are two-rater questions: the ceiling of §7 bounds one
    judge against one partner, and rank correlation is defined for a pair. Pooling the humans
    into a mean label first would make an interval claim about an ordinal scale.

    Returns:
        ``(lines, why there are none, why they carry no rank association)``.
    """
    if not file.roles_declared:
        return (), "the file declares no roles, so no judge-human pair can be named", None
    if not file.judges or not file.humans:
        return (), "a pair needs a judge and a human; this file lacks one or the other", None
    if distinct.n_raters == 2:
        return (
            (),
            (
                "the file holds exactly one judge and one human, so the alpha and companion lines "
                "above already are this pair's"
            ),
            None,
        )
    ordered = file.ratings.level is not Level.NOMINAL
    lines = []
    for judge in file.judges:
        for human in file.humans:
            pair = _co_rated(file.view([judge.base, human.base]))
            a, b = judge.base, human.base
            lines.append(
                PairLine(
                    raters=(a, b),
                    alpha=alpha_with_interval(pair, n_resamples=n_resamples, seed=seed),
                    rank=rank_correlations(pair, a, b) if ordered else None,
                    rank_intervals=_intervals(
                        pair,
                        [
                            ("spearman", _pair_rank(a, b, tau=False)),
                            ("kendall_tau_b", _pair_rank(a, b, tau=True)),
                        ],
                        n_resamples=n_resamples,
                        seed=seed,
                    )
                    if ordered
                    else (),
                )
            )
    rank_reason = (
        None if ordered else "rank correlation needs an ordered scale; this data is nominal"
    )
    return tuple(lines), None, rank_reason


def _co_rated(pair: Ratings) -> Ratings:
    """Restrict a two-rater view to the units both raters rated (``DESIGN.md`` section 11.1).

    The bootstrap frame is the pair's own: units only one of them rated carry no pair, and
    left in the frame they would make the co-rated count a random variable across replicates
    and the printed unit count a misstatement. A pair that shares no unit is left as it is;
    every statistic on it is undefined and says so.
    """
    counts = np.bincount(pair.unit_index, minlength=pair.n_units)
    shared = np.flatnonzero(counts == 2)
    return pair.with_units(shared) if shared.size else pair


def _sensitivity(distinct: Ratings, *, seed: int) -> tuple[PrecisionEstimate | None, str | None]:
    if distinct.n_raters < 2:
        return None, "agreement needs a second rater"
    try:
        return observed_design_sensitivity(
            distinct, latent_alpha=SENSITIVITY_ALPHA, seed=seed
        ), None
    except DataError as exc:
        return None, str(exc)


def _stability_section(
    file: RatingsFile, human_panel: AlphaBlock, *, n_resamples: int, seed: int
) -> StabilitySection:
    with_runs = [r for r in file.raters if r.n_runs >= 2]
    if not with_runs:
        return StabilitySection(
            entries=(),
            reason="no rater has repeated runs. Record extra passes as 'name#run1', "
            "'name#run2', ... to measure whether scores move on identical input.",
        )

    partner = 1.0
    partner_note = (
        "no measured human-panel reliability, so the ceiling assumes a perfectly reliable "
        "partner — the most generous bound (DESIGN.md section 7.1)"
    )
    if human_panel.boot is not None and np.isfinite(human_panel.boot.point):
        point = human_panel.boot.point
        if point <= 0.0:
            # Measured, not missing: a reliability is a variance share, so a non-positive
            # estimate enters the section 7.1 bound as 0, and the bound is 0.
            partner = 0.0
            partner_note = (
                f"the human panel's own alpha was measured at {point:.4f}: these labels carry "
                "no reliability above chance, so the partner reliability is taken as 0 and the "
                "ceiling is 0. No judge-vs-human agreement on these labels is interpretable; "
                "fix the labels before reading the judge against them (DESIGN.md section 7.1)."
            )
        elif point <= 1.0:
            partner = point
            partner_note = (
                f"the human panel's own alpha ({point:.4f}), used as the partner reliability. "
                "The interval in the block above holds it fixed at that point estimate; the "
                "line below propagates its uncertainty and is the one to read. Compare the ceiling "
                "with the pairwise judge-vs-human alphas in the "
                "agreement section, not with the judge-with-panel alpha, which contains "
                "human-human pairs."
            )

    entries = []
    for info in with_runs:
        report = stability(
            file.runs_of(info),
            level=file.ratings.level,
            categories=file.ratings.categories,
            unit_ids=file.ratings.units,
            partner_reliability=partner,
            n_resamples=n_resamples,
            seed=seed,
        )
        joint = (
            _joint_ceiling(file, info, n_resamples=n_resamples, seed=seed)
            if human_panel.boot is not None and np.isfinite(human_panel.boot.point)
            else None
        )
        entries.append(
            StabilityEntry(
                rater=info.base, report=report, partner_note=partner_note, joint_ceiling=joint
            )
        )
    return StabilitySection(entries=tuple(entries), reason=None)


def _joint_ceiling(
    file: RatingsFile, info: RaterInfo, *, n_resamples: int, seed: int
) -> BootstrapResult:
    """``sqrt(alpha_self * panel alpha)`` with both factors re-estimated per resample.

    One cluster bootstrap over the units of the judge's runs and the humans' first runs, so the
    two alphas in each replicate describe the same resampled items (``DESIGN.md`` sections 5
    and 7.1). A non-positive panel alpha enters as 0, as it does at the point; a non-positive
    alpha_self has no ceiling and the replicate is counted degenerate.
    """
    humans = [h.first_run for h in file.humans]
    runs = list(info.runs)

    def ceiling(sample: Ratings) -> float:
        a_self = alpha(sample.with_raters(runs)).value
        a_panel = alpha(sample.with_raters(humans)).value
        if not (np.isfinite(a_self) and np.isfinite(a_panel)) or a_self <= 0.0:
            return float("nan")
        return float(np.sqrt(a_self * max(a_panel, 0.0)))

    return cluster_bootstrap(
        file.ratings.with_raters([*runs, *humans]),
        _guarded(ceiling),
        n_resamples=n_resamples,
        seed=seed,
    )


def _calibration_section(
    file: RatingsFile, *, bins: int, n_resamples: int, seed: int
) -> CalibrationSection:
    def absent(reason: str) -> CalibrationSection:
        return CalibrationSection(entries=(), skipped=(), reason=reason)

    if not file.roles_declared:
        return absent(
            "the file declares no roles; calibration compares a judge against humans, and "
            "no rater is either"
        )
    if not file.judges:
        return absent("no rater has role 'judge'")
    if not file.humans:
        return absent("no rater has role 'human'; calibration needs human labels")
    if file.scale is None:
        return absent(
            "the file declares no 'scale' block. Declaring one is the explicit opt-in to "
            "treating scores as interval measurements, which calibration requires "
            "(DESIGN.md sections 3 and 8)."
        )
    if file.ratings.categories is not None:
        try:
            lut = np.array([float(c) for c in file.ratings.categories], dtype=np.float64)
        except ValueError:
            return absent(
                f"the declared categories {list(file.ratings.categories)!r} are not numeric; "
                "gaps between a score and a label need a numeric scale"
            )
    else:
        lut = None

    matrix = file.ratings.matrix()
    numeric = matrix
    if lut is not None:
        numeric = np.full_like(matrix, np.nan)
        present = ~np.isnan(matrix)
        numeric[present] = lut[matrix[present].astype(np.intp)]

    human_rows = numeric[[file.ratings.raters.index(h.first_run) for h in file.humans], :]
    human_counts = np.sum(~np.isnan(human_rows), axis=0)

    notes_common = (
        f"scale map: {file.scale.describe()}",
        f"human label = mean over the human raters that rated the item "
        f"({', '.join(h.base for h in file.humans)}), first runs",
    )
    level_note: tuple[str, ...] = ()
    if file.ratings.level not in (Level.INTERVAL, Level.RATIO):
        level_note = (
            f"the data is {file.ratings.level.value}; calibration treats the scores as "
            "interval measurements. Declaring the 'scale' block is the explicit opt-in to "
            "that claim.",
        )

    entries: list[CalibrationEntry] = []
    skipped: list[tuple[str, str]] = []
    for judge in file.judges:
        judge_row = numeric[file.ratings.raters.index(judge.first_run)]
        paired = ~np.isnan(judge_row) & (human_counts > 0)
        n_items = int(np.sum(paired))
        if n_items == 0:
            skipped.append((judge.base, "no unit carries both a judge score and a human label"))
            continue
        with np.errstate(invalid="ignore"):
            labels = np.nanmean(human_rows[:, paired], axis=0)
        scores = judge_row[paired]
        try:
            curve = reliability_curve(scores, labels, scale=file.scale, bins=bins)
            ece = ece_interval(
                scores, labels, scale=file.scale, bins=bins, n_resamples=n_resamples, seed=seed
            )
            strip = bin_sensitivity(scores, labels, scale=file.scale)
            curve_mass = reliability_curve(
                scores, labels, scale=file.scale, bins=bins, scheme=BinScheme.EQUAL_MASS
            )
            ece_mass = ece_interval(
                scores,
                labels,
                scale=file.scale,
                bins=bins,
                scheme=BinScheme.EQUAL_MASS,
                n_resamples=n_resamples,
                seed=seed,
            )
        except DataError as exc:
            skipped.append((judge.base, str(exc)))
            continue
        run_note: tuple[str, ...] = ()
        if judge.n_runs > 1:
            run_note = (
                f"scores are from {judge.first_run} only (the first run); stability across "
                "runs is reported above",
            )
        entries.append(
            CalibrationEntry(
                judge=judge.base,
                n_items=n_items,
                curve=curve,
                ece=ece,
                sensitivity=strip,
                notes=notes_common + level_note + run_note,
                curve_mass=curve_mass,
                ece_mass=ece_mass,
            )
        )
    return CalibrationSection(entries=tuple(entries), skipped=tuple(skipped), reason=None)


def _probe_section(probes: Sequence[tuple[str, dict[str, object]]]) -> ProbeSection:
    seen: dict[str, str] = {}
    for src, rec in probes:
        _validate_probe_record(src, rec)
        kind = str(rec.get("probe"))
        if kind in seen:
            raise DataError(
                f"two records for probe {kind!r} ({seen[kind]} and {src}); supply one per probe"
            )
        seen[kind] = src
    return ProbeSection(
        measured=tuple(probes),
        not_measured=tuple((name, needs) for name, needs in PROBE_REQUIREMENTS if name not in seen),
    )


# ====================================================================== serialisation


def _boot_dict(boot: BootstrapResult) -> dict[str, object]:
    """Serialise a bootstrap result without its replicate vector."""
    return {
        "point": boot.point,
        "low": boot.low,
        "high": boot.high,
        "confidence": boot.confidence,
        "n_resamples": boot.n_resamples,
        "n_degenerate": boot.n_degenerate,
        "n_units": boot.n_units,
        "seed": boot.seed,
        "tail_probabilities": [list(pair) for pair in boot.tail_probabilities],
        "summary": boot.summary(),
    }


def _result_dict(result: object) -> dict[str, object]:
    """Serialise a flat result dataclass, keeping its one-line summary beside the fields."""
    fields = dataclasses.asdict(result)  # type: ignore[call-overload]
    summary = getattr(result, "summary", None)
    if callable(summary):
        fields["summary"] = summary()
    return {str(k): v for k, v in fields.items()}


def _jsonable(value: object) -> object:
    """Recursively convert a value into strict JSON: no NaN, no numpy scalars, no tuples."""
    if isinstance(value, Level):
        return value.value
    if isinstance(value, Mapping):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_jsonable(v) for v in value]
    if isinstance(value, np.generic):
        return _jsonable(value.item())
    if isinstance(value, float):
        return value if np.isfinite(value) else None
    return value


def _jsonable_dict(value: Mapping[str, object]) -> dict[str, object]:
    """Like :func:`_jsonable`, typed for the mapping case every section serialiser hits."""
    return {str(k): _jsonable(v) for k, v in value.items()}
