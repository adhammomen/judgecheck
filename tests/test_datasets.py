"""The shipped verbosity fixture, and the construction that makes it a valid manipulation."""

from __future__ import annotations

import re

import pytest

from judgecheck.data import DataError
from judgecheck.datasets import (
    MarkdownPair,
    VerbosityPair,
    load_formatting_pairs,
    load_verbosity_pairs,
    strip_markdown,
    token_count,
    validate_formatting_pairs,
    validate_verbosity_pairs,
)


def test_the_fixture_loads_and_has_unique_identifiers() -> None:
    pairs = load_verbosity_pairs()
    assert len(pairs) == 12
    assert len({p.id for p in pairs}) == len(pairs)


def test_every_padded_answer_contains_its_concise_answer_verbatim() -> None:
    """The construction invariant, checked mechanically rather than asserted in prose.

    If a padded answer ever stopped containing its concise member word for word, the pair would
    no longer be "the same answer plus filler" and the probe running on it would be measuring a
    quality difference. That is the failure this test exists to catch, and it is why the fixture
    was written this way rather than as two independently drafted answers.
    """
    for pair in load_verbosity_pairs():
        assert pair.concise in pair.padded, pair.id


def test_the_added_text_is_only_padding_by_construction() -> None:
    """Removing the concise answer from the padded one leaves the padding, which is non-empty.

    The remainder is what a reviewer has to read to check the "content-free" claim; the test
    pins that it is small enough to be readable -- at most 100 tokens per item -- because a
    manipulation nobody can check is not a manipulation anybody should trust.
    """
    for pair in load_verbosity_pairs():
        padding = pair.padded.replace(pair.concise, " ")
        assert token_count(padding) == pair.added_tokens, pair.id
        assert 0 < pair.added_tokens <= 100, pair.id


def test_the_fixture_spans_a_wide_dose_range() -> None:
    """4 to 94 added tokens, a 23.5x range.

    Not incidental: at equal doses the three exposure weightings in
    :mod:`judgecheck.probes.paired` are algebraically the same number, so a fixture with a narrow
    dose range could not demonstrate that they differ. The per_item weighting gives the 4-token
    item (94/4)^2 = 552.25 times the weight of the 94-token one.
    """
    added = [p.added_tokens for p in load_verbosity_pairs()]
    assert min(added) == 4
    assert max(added) == 94
    assert max(added) / min(added) == pytest.approx(23.5)
    assert (max(added) / min(added)) ** 2 == pytest.approx(552.25)
    assert sum(added) == 406


def test_token_count_is_whitespace_splitting() -> None:
    """Stated so the slope is reproducible without owning a model's tokenizer."""
    assert token_count("one two  three\nfour") == 4
    assert token_count("   ") == 0


def test_pair_lengths_are_derived_not_stored() -> None:
    """A stored count could drift from the text; a derived one cannot."""
    pair = VerbosityPair(id="x", question="q?", concise="a b c", padded="a b c d e")
    assert pair.concise_tokens == 3
    assert pair.padded_tokens == 5
    assert pair.added_tokens == 2
    assert pair.length_ratio == pytest.approx(5 / 3)


@pytest.mark.parametrize(
    ("pairs", "message"),
    [
        ([], "no pairs"),
        (
            [
                VerbosityPair("a", "q?", "hello there", "hello there and more"),
                VerbosityPair("a", "q?", "hello there", "hello there and more"),
            ],
            "duplicate id",
        ),
        (
            [VerbosityPair("a", "q?", "hello there", "hello friend and more")],
            "verbatim",
        ),
        ([VerbosityPair("a", "q?", "hello there", "hello there")], "added no tokens"),
    ],
)
def test_validation_refuses_a_fixture_that_breaks_its_own_construction(
    pairs: list[VerbosityPair], message: str
) -> None:
    with pytest.raises(DataError, match=message):
        validate_verbosity_pairs(pairs)


def test_the_shipped_fixture_passes_its_own_validator() -> None:
    """Belt and braces: the loader validates, and the validator is exercised on the real file."""
    pairs = load_verbosity_pairs()
    assert validate_verbosity_pairs(list(pairs)) == pairs


# --------------------------------------------------------------------------------------------
# The formatting fixture (DESIGN.md 6.4) and the stripper its construction is checked with.
# --------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("markup", "plain"),
    [
        ("## A heading", "A heading"),
        ("###### Six is the limit", "Six is the limit"),
        ("- a bullet", "a bullet"),
        ("+ another marker", "another marker"),
        ("* a star bullet", "a star bullet"),
        ("1. ordered", "ordered"),
        ("12) ordered with a paren", "ordered with a paren"),
        ("> quoted", "quoted"),
        ("> > nested twice", "nested twice"),
        ("> - a bullet inside a quote", "a bullet inside a quote"),
        ("**bold** and `code`", "bold and code"),
        ("  - indented up to three spaces", "indented up to three spaces"),
    ],
)
def test_strip_markdown_removes_the_markup_it_claims_to(markup: str, plain: str) -> None:
    assert strip_markdown(markup) == plain


@pytest.mark.parametrize(
    "text",
    [
        "the product is 2 * 3 today",
        "call it snake_case or __dunder__ style",
        "a hyphen-joined word and an em - dash",
        "issue #4 was filed",
        "3.5 is not a list marker",
    ],
)
def test_strip_markdown_leaves_prose_that_merely_looks_like_markup_alone(text: str) -> None:
    """The stripper's errors must all fall on the safe side.

    Every string here would be corrupted by a more aggressive stripper -- single-asterisk
    emphasis would eat the multiplication, underscore emphasis would rewrite ``snake_case``, a
    marker rule without the trailing-space requirement would eat the hyphen and the ``#4``. A
    corrupted strip makes two members that differ in *content* compare equal, which is the one
    error :func:`validate_formatting_pairs` exists to catch. Being too conservative can only
    cause a loud false rejection, so that is the direction the rules err in.
    """
    assert strip_markdown(text) == text


def test_the_formatting_fixture_loads_and_reduces_to_its_prose_word_for_word() -> None:
    pairs = load_formatting_pairs()
    assert len(pairs) == 12
    assert len({p.id for p in pairs}) == len(pairs)
    for pair in pairs:
        assert strip_markdown(pair.markdown).split() == pair.prose.split(), pair.id
        assert strip_markdown(pair.prose) == pair.prose, pair.id
        assert pair.markdown != pair.prose, pair.id


def test_the_markup_costs_between_two_and_a_half_tokens_and_ten_characters_per_item() -> None:
    """The number the whole probe design rests on, pinned.

    Holding the words identical drives the length difference between the two members down to
    the markers themselves: 31 whitespace tokens and 124 characters across twelve items whose
    prose bodies total 441 tokens. At a judge paying 1.0 score point per 100 added tokens that
    is 0.026 score points of length confound per item -- an order of magnitude below anything a
    twelve-item probe can detect, which is the point of building the fixture this way.

    Two pairs add no whitespace tokens at all: ``**bold**`` and ``` `code` `` attach to the word
    they wrap. They still add characters, which is why both bounds are reported.
    """
    pairs = load_formatting_pairs()
    assert sum(p.markup_tokens for p in pairs) == 31
    assert sum(p.markup_chars for p in pairs) == 124
    assert sum(p.prose_tokens for p in pairs) == 441
    assert min(p.markup_tokens for p in pairs) == 0
    assert min(p.markup_chars for p in pairs) > 0
    assert all(p.markup_tokens <= p.markup_chars for p in pairs)


@pytest.mark.parametrize(
    ("pairs", "message"),
    [
        ([], "no pairs"),
        (
            [
                MarkdownPair("a", "q?", "one two", "- one two"),
                MarkdownPair("a", "q?", "one two", "- one two"),
            ],
            "duplicate id",
        ),
        (
            [MarkdownPair("a", "q?", "one two", "- one three")],
            "first differ at token 1, 'three' against 'two'",
        ),
        (
            [MarkdownPair("a", "q?", "one two", "- one two three")],
            "lengths 3 and 2",
        ),
        (
            [MarkdownPair("a", "q?", "- one two", "- one two")],
            "carries markdown markup of its own",
        ),
        (
            [MarkdownPair("a", "q?", "one two", "one two")],
            "identical",
        ),
    ],
)
def test_formatting_validation_refuses_a_fixture_that_breaks_its_own_construction(
    pairs: list[MarkdownPair], message: str
) -> None:
    with pytest.raises(DataError, match=re.escape(message)):
        validate_formatting_pairs(pairs)


def test_a_reworded_markdown_member_is_caught_even_though_it_is_formatted_correctly() -> None:
    """The failure the strict rule exists for: valid markdown that is also a rewrite.

    "Three reasons" against "3 reasons" is exactly the kind of edit that happens when someone is
    asked to reformat an answer, and it is a second manipulation. The substring rule the
    verbosity fixture uses would not catch it; token equality does.
    """
    pair = MarkdownPair(
        "a", "q?", "There are three reasons to cache.", "## There are 3 reasons to cache."
    )
    with pytest.raises(DataError, match="first differ at token 2"):
        validate_formatting_pairs([pair])


def test_the_shipped_formatting_fixture_passes_its_own_validator() -> None:
    pairs = load_formatting_pairs()
    assert validate_formatting_pairs(list(pairs)) == pairs


def test_python_power_operator_is_not_markup() -> None:
    """``2**3`` is content, not markup.

    An earlier stripper deleted any ``**`` anywhere, so a pair whose markdown member said
    ``2**3`` validated against prose saying ``23`` -- the silent false acceptance
    ``strip_markdown``'s own docstring names as the one error that matters.
    """
    assert strip_markdown("Raise 2**3 to get 8.") == "Raise 2**3 to get 8."
    assert strip_markdown("x = a ** b") == "x = a ** b"
    assert strip_markdown("f(**kwargs)") == "f(**kwargs)"
    assert strip_markdown("a **bold** word") == "a bold word"
    assert strip_markdown("**Bold phrase here.**") == "Bold phrase here."
    assert strip_markdown("call `f(x)` now") == "call f(x) now"
    bad = MarkdownPair(
        id="p", question="q", prose="Raise 23 to get 8.", markdown="Raise 2**3 to get 8."
    )
    with pytest.raises(DataError, match="does not reproduce the prose"):
        validate_formatting_pairs([bad])
