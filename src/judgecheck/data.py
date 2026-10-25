"""Rating data: measurement levels, the long-format container, the reliability matrix.

Every statistic in `judgecheck` is computed from a :class:`Ratings` object. The container
enforces the shape decisions argued in ``DESIGN.md`` §2–3:

* Ratings are **long format** — one row per (unit, rater) observation.
* Missing data is an **absent row**, never a sentinel. Unbalanced designs are the normal case.
* The **measurement level** travels with the data, because it decides which coefficients are
  admissible. Rubric scores default to ordinal; interval must be asked for explicitly.
* Categories for nominal/ordinal data are **declared, not inferred**, so an unexpected label is
  an error rather than a silently-invented category, and so the ordinal difference function
  ranks by the declared order rather than by how the labels happen to sort. Note that a
  declared category nobody used does *not* change alpha: expected disagreement is built from
  observed marginals, and a zero marginal contributes nothing.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum

import numpy as np
import numpy.typing as npt

FloatArray = npt.NDArray[np.float64]

#: A raw rating as supplied by a caller: a category label, or a number.
type Value = str | int | float


class DataError(ValueError):
    """Raised when supplied ratings cannot form a well-defined dataset."""


class Level(StrEnum):
    """Measurement level of a rating scale.

    The level is not cosmetic: it selects the difference function used by Krippendorff's alpha
    and gates which coefficients may legally be applied (``DESIGN.md`` §4).

    Attributes:
        NOMINAL: Unordered categories, e.g. ``{pass, fail, refuse}`` or ``{A, B, tie}``.
        ORDINAL: Ordered categories with no meaningful spacing. **A 1-10 judge score is
            ordinal** unless a specific argument is made otherwise.
        INTERVAL: Equal spacing is meaningful, zero is arbitrary.
        RATIO: Equal spacing is meaningful and zero is true.
    """

    NOMINAL = "nominal"
    ORDINAL = "ordinal"
    INTERVAL = "interval"
    RATIO = "ratio"

    @property
    def is_categorical(self) -> bool:
        """Whether this level is defined over a declared, finite category set."""
        return self in (Level.NOMINAL, Level.ORDINAL)


@dataclass(frozen=True, slots=True)
class Observation:
    """One rater's judgement of one unit."""

    unit: str
    rater: str
    value: Value


@dataclass(frozen=True, slots=True)
class Ratings:
    """A long-format set of ratings with a declared measurement level.

    Construct via :meth:`from_records`; the constructor is not intended to be called directly
    because it performs no validation.

    Attributes:
        units: Unique unit identifiers, lexicographically sorted for reproducibility.
        raters: Unique rater identifiers, lexicographically sorted for reproducibility.
        level: Measurement level of the scale.
        categories: Declared category labels in canonical order for categorical levels;
            ``None`` for interval/ratio data.
        unit_index: Index into :attr:`units` for each observation.
        rater_index: Index into :attr:`raters` for each observation.
        values: Numeric value of each observation. For categorical levels this is the index of
            the category within :attr:`categories`; for interval/ratio it is the number itself.
    """

    units: tuple[str, ...]
    raters: tuple[str, ...]
    level: Level
    categories: tuple[str, ...] | None
    unit_index: npt.NDArray[np.intp]
    rater_index: npt.NDArray[np.intp]
    values: FloatArray

    # ---------------------------------------------------------------- construction

    @classmethod
    def from_records(
        cls,
        records: Iterable[Observation | Mapping[str, object] | tuple[str, str, Value]],
        *,
        level: Level | str,
        categories: Sequence[str] | None = None,
    ) -> Ratings:
        """Build a validated :class:`Ratings` from long-format records.

        Args:
            records: Observations, as :class:`Observation`, as mappings with ``unit``/``rater``/
                ``value`` keys, or as ``(unit, rater, value)`` tuples.
            level: The measurement level of the scale.
            categories: For nominal/ordinal levels, the declared category set in canonical
                order. Ordinal difference functions depend on this order, so declaring it is
                strongly preferred: if omitted, the observed labels are used in *lexicographic*
                order, which silently ranks ``{low, medium, high}`` as ``high < low < medium``.

        Returns:
            A validated dataset.

        Raises:
            DataError: If a (unit, rater) pair is duplicated, if a value falls outside the
                declared categories, if a categorical value is not usable as a label, if a
                numeric level receives a non-numeric value, or if there are no observations.
        """
        level = Level(level)
        obs = [_coerce(record) for record in records]
        if not obs:
            raise DataError("no observations supplied")

        seen: set[tuple[str, str]] = set()
        for o in obs:
            key = (o.unit, o.rater)
            if key in seen:
                raise DataError(
                    f"duplicate observation for unit={o.unit!r} rater={o.rater!r}. "
                    "Repeated ratings by the same judge are separate raters "
                    "(e.g. 'judge:x#run1', 'judge:x#run2') -- see DESIGN.md section 7."
                )
            seen.add(key)

        units = tuple(sorted({o.unit for o in obs}))
        raters = tuple(sorted({o.rater for o in obs}))
        unit_pos = {u: i for i, u in enumerate(units)}
        rater_pos = {r: i for i, r in enumerate(raters)}

        declared: tuple[str, ...] | None
        if level.is_categorical:
            declared = (
                tuple(categories)
                if categories is not None
                else _inferred_categories({_as_label(o.value) for o in obs}, level)
            )
            if len(set(declared)) != len(declared):
                raise DataError(f"duplicate category labels in {declared!r}")
            code = {label: i for i, label in enumerate(declared)}
            numeric = np.empty(len(obs), dtype=np.float64)
            for i, o in enumerate(obs):
                label = _as_label(o.value)
                if label not in code:
                    raise DataError(
                        f"value {label!r} for unit={o.unit!r} rater={o.rater!r} is not in the "
                        f"declared categories {declared!r}"
                    )
                numeric[i] = code[label]
        else:
            if categories is not None:
                raise DataError(f"categories are not meaningful for level {level.value!r}")
            declared = None
            numeric = np.empty(len(obs), dtype=np.float64)
            for i, o in enumerate(obs):
                if isinstance(o.value, bool) or not isinstance(o.value, int | float):
                    raise DataError(
                        f"level {level.value!r} requires numeric values; got {o.value!r} for "
                        f"unit={o.unit!r} rater={o.rater!r}"
                    )
                numeric[i] = float(o.value)
            if not np.all(np.isfinite(numeric)):
                raise DataError("numeric ratings must be finite (no NaN or inf)")
            if level is Level.RATIO and np.any(numeric < 0):
                raise DataError("ratio-level ratings must be non-negative")

        return cls(
            units=units,
            raters=raters,
            level=level,
            categories=declared,
            unit_index=np.array([unit_pos[o.unit] for o in obs], dtype=np.intp),
            rater_index=np.array([rater_pos[o.rater] for o in obs], dtype=np.intp),
            values=numeric,
        )

    # ---------------------------------------------------------------- shape

    @property
    def n_observations(self) -> int:
        """Number of (unit, rater) observations."""
        return int(self.values.size)

    @property
    def n_units(self) -> int:
        """Number of distinct units."""
        return len(self.units)

    @property
    def n_raters(self) -> int:
        """Number of distinct raters."""
        return len(self.raters)

    @property
    def is_fully_crossed(self) -> bool:
        """Whether every rater rated every unit (no missing observations)."""
        return self.n_observations == self.n_units * self.n_raters

    def matrix(self) -> FloatArray:
        """Return the reliability data matrix: ``(n_raters, n_units)``, ``NaN`` where missing.

        This is the canonical form consumed by the agreement coefficients. Values are the
        numeric codes described on :attr:`values`.
        """
        m = np.full((self.n_raters, self.n_units), np.nan, dtype=np.float64)
        m[self.rater_index, self.unit_index] = self.values
        return m

    def observations_per_unit(self) -> npt.NDArray[np.intp]:
        """Count of ratings per unit, aligned with :attr:`units`."""
        return np.bincount(self.unit_index, minlength=self.n_units).astype(np.intp)

    def pairable_units(self) -> npt.NDArray[np.intp]:
        """Indices of units rated by at least two raters.

        Units with a single rating carry no agreement information: no pair of ratings of the
        same unit can be formed from them. Coefficients drop them, and report how many.
        """
        return np.flatnonzero(self.observations_per_unit() >= 2).astype(np.intp)

    # ---------------------------------------------------------------- selection

    def with_raters(self, raters: Sequence[str]) -> Ratings:
        """Return the subset of observations made by ``raters``.

        Args:
            raters: Rater identifiers to keep.

        Returns:
            A new dataset containing only those raters, re-indexed.

        Raises:
            DataError: If a requested rater is not present, or none is.
        """
        missing = [r for r in raters if r not in self.raters]
        if missing:
            raise DataError(f"unknown raters {missing!r}; dataset has {list(self.raters)!r}")
        if not raters:
            raise DataError("at least one rater must be selected")
        keep = np.isin(self.rater_index, [self.raters.index(r) for r in raters])
        return self._select(keep)

    def with_units(self, unit_positions: Sequence[int] | npt.NDArray[np.intp]) -> Ratings:
        """Return the subset of observations belonging to the given unit positions.

        Args:
            unit_positions: Positions into :attr:`units` to keep. Duplicates are ignored; use
                the resampling helpers for a bootstrap, which must keep duplicates distinct.

        Returns:
            A new dataset restricted to those units, re-indexed.
        """
        keep = np.isin(self.unit_index, np.asarray(unit_positions, dtype=np.intp))
        return self._select(keep)

    def _select(self, keep: npt.NDArray[np.bool_]) -> Ratings:
        if not keep.any():
            raise DataError("selection removed every observation")
        return Ratings.from_records(
            [
                Observation(self.units[u], self.raters[r], self._label(v))
                for u, r, v in zip(
                    self.unit_index[keep], self.rater_index[keep], self.values[keep], strict=True
                )
            ],
            level=self.level,
            categories=self.categories,
        )

    def _label(self, numeric: float) -> Value:
        if self.categories is None:
            return float(numeric)
        return self.categories[int(numeric)]

    # ---------------------------------------------------------------- reporting

    def describe(self) -> str:
        """Return a one-paragraph human summary of the dataset's shape."""
        per_unit = self.observations_per_unit()
        singletons = int(np.sum(per_unit < 2))
        cats = f", categories={list(self.categories)}" if self.categories is not None else ""
        crossed = "fully crossed" if self.is_fully_crossed else "unbalanced"
        return (
            f"{self.n_observations} ratings of {self.n_units} units by {self.n_raters} raters "
            f"({crossed}), level={self.level.value}{cats}; "
            f"ratings per unit min={int(per_unit.min())} max={int(per_unit.max())}; "
            f"{singletons} unit(s) rated only once (excluded from agreement)"
        )


def _coerce(record: Observation | Mapping[str, object] | tuple[str, str, Value]) -> Observation:
    if isinstance(record, Observation):
        return record
    if isinstance(record, Mapping):
        try:
            unit, rater, value = record["unit"], record["rater"], record["value"]
        except KeyError as exc:
            raise DataError(f"record {dict(record)!r} is missing key {exc}") from exc
        return Observation(str(unit), str(rater), _as_value(value))
    if isinstance(record, tuple) and len(record) == 3:
        unit, rater, value = record
        return Observation(str(unit), str(rater), value)
    raise DataError(f"cannot interpret record {record!r} as an observation")


def _as_value(value: object) -> Value:
    if isinstance(value, str | int | float) and not isinstance(value, bool):
        return value
    raise DataError(f"rating value {value!r} must be a string or a number")


def _inferred_categories(labels: set[str], level: Level) -> tuple[str, ...]:
    """Order undeclared category labels, refusing to guess an ordinal order.

    Nominal metrics ignore order, so any stable order will do. An ordinal scale's order is the
    one fact the level asserts: numeric labels are ordered numerically (``"10"`` after ``"9"``,
    never between ``"1"`` and ``"2"`` as string collation would put it), and any other labels
    must be declared, because alphabetical ``fair < good < poor`` is a guess.
    """
    if level is not Level.ORDINAL:
        return tuple(sorted(labels))
    try:
        keyed = sorted((float(label), label) for label in labels)
    except ValueError:
        raise DataError(
            f"ordinal labels {sorted(labels)!r} are not all numeric, so their order cannot be "
            "inferred; declare 'categories' in scale order"
        ) from None
    return tuple(label for _, label in keyed)


def _as_label(value: Value) -> str:
    """Render a categorical rating as its label.

    Integers are rendered without a decimal point so that a dataset written as ``1..5`` and one
    written as ``"1".."5"`` produce the same categories.
    """
    if isinstance(value, str):
        return value
    if isinstance(value, int) or (isinstance(value, float) and float(value).is_integer()):
        return str(int(value))
    return str(value)
