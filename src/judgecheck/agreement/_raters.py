"""Shared rater-pair resolution for the two-rater coefficients."""

from __future__ import annotations

from judgecheck.data import DataError, Ratings


def resolve_pair(ratings: Ratings, a: str | None, b: str | None) -> tuple[str, str]:
    """Resolve the two raters a pairwise coefficient is computed over.

    Args:
        ratings: The dataset.
        a: First rater, or ``None`` to infer when the dataset has exactly two.
        b: Second rater, or ``None`` to infer when the dataset has exactly two.

    Returns:
        The two rater identifiers.

    Raises:
        DataError: If inference is ambiguous, a named rater is absent, or both name the same
            rater.
    """
    if a is None or b is None:
        if ratings.n_raters != 2:
            raise DataError(
                f"dataset has {ratings.n_raters} raters, so both must be named explicitly; "
                f"available: {list(ratings.raters)}"
            )
        return ratings.raters[0], ratings.raters[1]
    missing = [r for r in (a, b) if r not in ratings.raters]
    if missing:
        raise DataError(f"unknown raters {missing!r}; dataset has {list(ratings.raters)!r}")
    if a == b:
        raise DataError("a pairwise coefficient needs two distinct raters")
    return a, b
