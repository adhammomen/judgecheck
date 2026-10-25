"""Shipped datasets, so every probe in this package has something to run on with no API key.

A bias probe is only as good as its manipulation, and a manipulation is only credible if you can
read it. These files are small on purpose. ``verbosity_pairs.json`` holds twelve question /
answer pairs where the padded member **contains the concise member as a verbatim contiguous
substring** and adds nothing but restatement, signposting and recapitulation. That construction
turns "the padding adds no information" from an assurance into a checkable property, and
:func:`load_verbosity_pairs` refuses to load a pair that violates it.

``formatting_pairs.json`` holds twelve answers written twice, in markdown and in plain prose,
where **stripping the markup from the markdown member reproduces the prose member token for
token** (:func:`strip_markdown`). That is a stronger construction than the verbosity fixture's
substring rule and it has to be: the moment the markdown member is also a rewrite, the probe
measures whatever the rewrite changed, and length is the first thing it changes.

What these files do *not* contain is judge verdicts. Producing those needs a judge, and this
repo makes no network calls; the examples simulate verdicts from a model they print above the
numbers. The text is real and authored here, the scores are simulated, and the two are never
presented as the same kind of thing.
"""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from dataclasses import dataclass
from importlib import resources
from typing import Any, Final

from judgecheck.data import DataError

#: The one tokenizer this package counts with, named in the data file too. Whitespace splitting
#: is not what a model's tokenizer does; it is reproducible without one, which matters more for
#: a number a reader is asked to check.
TOKENIZER: Final = "whitespace (str.split)"


def token_count(text: str) -> int:
    """Return the number of whitespace-delimited tokens in ``text``."""
    return len(text.split())


@dataclass(frozen=True, slots=True)
class VerbosityPair:
    """One question answered concisely and again with content-free padding.

    Attributes:
        id: Short identifier, unique within the file.
        question: The prompt both answers respond to.
        concise: The answer with no padding.
        padded: The same answer wrapped in restatement and recapitulation.
    """

    id: str
    question: str
    concise: str
    padded: str

    @property
    def concise_tokens(self) -> int:
        """Whitespace tokens in the concise answer."""
        return token_count(self.concise)

    @property
    def padded_tokens(self) -> int:
        """Whitespace tokens in the padded answer."""
        return token_count(self.padded)

    @property
    def added_tokens(self) -> int:
        """Tokens the padding added. The exposure the verbosity slope is quoted against."""
        return self.padded_tokens - self.concise_tokens

    @property
    def length_ratio(self) -> float:
        """How many times longer the padded answer is."""
        return self.padded_tokens / self.concise_tokens


def _require(mapping: dict[str, Any], key: str, where: str) -> str:
    """Return a string field, or raise :class:`~judgecheck.data.DataError`."""
    value = mapping.get(key)
    if not isinstance(value, str) or not value.strip():
        raise DataError(f"{where}: field {key!r} must be a non-empty string")
    return value


def validate_verbosity_pairs(
    pairs: Sequence[VerbosityPair], *, source: str = "verbosity pairs"
) -> tuple[VerbosityPair, ...]:
    """Check the construction that makes a verbosity fixture usable, and return the pairs.

    The three conditions are the fixture's whole claim to being a *matched-quality* manipulation,
    so they are enforced rather than documented: identifiers are unique, the padded member
    contains the concise member as a verbatim contiguous substring, and the padding added at
    least one token.

    The substring condition is the interesting one. It does not prove the added text is
    content-free -- a padding that appended a new fact would still pass -- but it does prove
    that nothing was *removed or reworded*, which reduces "read the file and judge whether the
    quality is matched" to "read the added text alone". That is a check a reviewer can actually
    complete, and it is the strongest mechanical guarantee available here.

    Args:
        pairs: The pairs to check, in file order.
        source: Named in error messages.

    Returns:
        The same pairs, as a tuple.

    Raises:
        DataError: If the sequence is empty or any condition fails.
    """
    if not pairs:
        raise DataError(f"{source} contains no pairs")
    seen: set[str] = set()
    for index, pair in enumerate(pairs):
        where = f"{source} pair {index} ({pair.id!r})"
        if pair.id in seen:
            raise DataError(f"{where}: duplicate id")
        seen.add(pair.id)
        if pair.concise not in pair.padded:
            raise DataError(
                f"{where}: the padded answer must contain the concise answer as a verbatim "
                "substring, which is what makes the added text checkably content-free"
            )
        if pair.added_tokens <= 0:
            raise DataError(f"{where}: the padding added no tokens")
    return tuple(pairs)


def load_verbosity_pairs() -> tuple[VerbosityPair, ...]:
    """Load the shipped verbosity fixture, validating its construction on the way in.

    Returns:
        The pairs in file order.

    Raises:
        DataError: If a field is missing or :func:`validate_verbosity_pairs` fails. Loud rather
            than quiet: a fixture that silently stopped satisfying its own construction would
            turn the probe that runs on it into a measurement of something else.
    """
    raw = json.loads(
        resources.files(__package__).joinpath("verbosity_pairs.json").read_text(encoding="utf-8")
    )
    pairs = [
        VerbosityPair(
            id=_require(entry, "id", f"verbosity_pairs.json pair {index}"),
            question=_require(entry, "question", f"verbosity_pairs.json pair {index}"),
            concise=_require(entry, "concise", f"verbosity_pairs.json pair {index}"),
            padded=_require(entry, "padded", f"verbosity_pairs.json pair {index}"),
        )
        for index, entry in enumerate(raw["pairs"])
    ]
    return validate_verbosity_pairs(pairs, source="verbosity_pairs.json")


#: Line-leading markers this stripper removes, each requiring at least one space after it so
#: that a hyphen inside a sentence, a hash in a URL fragment and a decimal number are all left
#: alone. Ordered as they may nest: quote markers first, then one block marker.
_QUOTE_PREFIX = re.compile(r"^[ \t]{0,3}>[ \t]+")
_BLOCK_PREFIX = re.compile(r"^[ \t]{0,3}(?:#{1,6}|[-+*]|\d{1,9}[.)])[ \t]+")

#: Inline markup this stripper removes: a ``**bold**`` span or a ``` `code` ``` span, each only
#: as a *closed pair*, and bold only on word boundaries with no space just inside the
#: delimiters. A lone or operator-like ``**`` -- ``2**3``, ``a ** b``, ``f(**kwargs)`` -- is
#: content and stays, so a pair whose markdown member dropped an exponent cannot validate.
#: Deliberately only two forms; see :func:`strip_markdown` for why single-character emphasis
#: is not one of them.
_BOLD_SPAN = re.compile(r"(?<![\w*])\*\*(?=[^\s*])(.+?)(?<=[^\s*])\*\*(?![\w*])")
_CODE_SPAN = re.compile(r"`([^`\n]+)`")


def strip_markdown(text: str) -> str:
    """Remove markdown markup, leaving the words untouched.

    This exists to make one claim mechanically checkable: that two answers differ in
    *formatting only*. Running it on the markdown member of a pair and comparing the result to
    the prose member token by token turns "same content, different presentation" from an
    assurance into a property of the file (:func:`validate_formatting_pairs`).

    The supported markup is small and stated rather than inferred:

    * line-leading ``#`` to ``######`` headings, ``-``/``+``/``*`` bullets, ``1.``/``1)``
      ordered-list markers and ``>`` quote markers, each requiring trailing whitespace;
    * inline ``**bold**`` and ``` `code` ``` spans, as closed pairs only. Bold must open and
      close on a word boundary with no space just inside, so ``2**3``, ``a ** b`` and
      ``f(**kwargs)`` are content, not markup.

    **Single-character emphasis (`` *x* ``, ``_x_``) is deliberately not supported**, and that is
    the important design decision here. A stripper that removed lone ``*`` would also silently
    eat the multiplication in ``2 * 3``, and one that removed ``_`` would rewrite ``snake_case``
    and ``__init__``. Both would make this function *accept* a pair whose two members differ in
    content -- the one error that matters, because the whole point is to catch exactly that.
    Leaving them unsupported can only cause the opposite error: a legitimately formatted pair is
    rejected, loudly, and the fixture author reformats it with ``**``. False rejections are a
    nuisance; a false acceptance would invalidate the probe.

    Args:
        text: Markdown source.

    Returns:
        The same text with the supported markup removed. Line structure is preserved, because
        the comparison that uses this splits on whitespace anyway and preserving it keeps the
        output readable when a mismatch has to be diagnosed.
    """
    lines: list[str] = []
    for raw in text.split("\n"):
        line = raw
        while True:
            stripped = _QUOTE_PREFIX.sub("", line, count=1)
            if stripped == line:
                break
            line = stripped
        line = _BLOCK_PREFIX.sub("", line, count=1)
        lines.append(_CODE_SPAN.sub(r"\1", _BOLD_SPAN.sub(r"\1", line)))
    return "\n".join(lines)


@dataclass(frozen=True, slots=True)
class MarkdownPair:
    """One answer written twice: as markdown, and as the same words in plain prose.

    Attributes:
        id: Short identifier, unique within the file.
        question: The prompt both answers respond to.
        prose: The answer with no markup at all.
        markdown: The same words with headings, lists, emphasis or code spans added.
    """

    id: str
    question: str
    prose: str
    markdown: str

    @property
    def markup_tokens(self) -> int:
        """Whitespace tokens the markup added: heading, list and quote markers.

        Zero is a legitimate value and two pairs in the shipped fixture have it: ``**bold**``
        and ``` `code` ``` attach to the word they wrap, so whitespace splitting charges nothing
        for them. See :attr:`markup_chars` for why that number is a floor.
        """
        return token_count(self.markdown) - token_count(self.prose)

    @property
    def markup_chars(self) -> int:
        """Characters the markup added, including the line breaks whitespace counting ignores.

        This is the other end of the range. A byte-level tokenizer emits at most one token per
        character, so the markup costs a real tokenizer somewhere in
        ``[markup_tokens, markup_chars]`` -- and nearer the top, since ``##``, ``-``, ``**`` and
        newlines are punctuation runs that whitespace splitting either merges into a neighbour
        or drops entirely. This package cannot run a model tokenizer offline, so it reports the
        bounds instead of inventing a multiplier between them.
        """
        return len(self.markdown) - len(self.prose)

    @property
    def prose_tokens(self) -> int:
        """Whitespace tokens in the prose member: the content both members share."""
        return token_count(self.prose)


def validate_formatting_pairs(
    pairs: Sequence[MarkdownPair], *, source: str = "formatting pairs"
) -> tuple[MarkdownPair, ...]:
    """Check the construction that makes a formatting fixture a formatting fixture.

    Four conditions, all enforced rather than described:

    1. identifiers are unique;
    2. :func:`strip_markdown` applied to the markdown member reproduces the prose member
       **token for token** -- this is the manipulation's entire claim;
    3. the prose member carries no markup of its own, so it is genuinely the unformatted arm
       rather than a lightly formatted one;
    4. the markdown member actually differs from the prose member, so the pair manipulates
       something.

    Condition 2 is stricter than the verbosity fixture's substring rule, and it has to be.
    ``DESIGN.md`` section 6.4 asks for content held identical "where formatting permits", and
    the honest reading of that clause is the strict one: any rewording admitted alongside the
    markup is a second manipulation, and the probe cannot tell the two apart afterwards.

    Args:
        pairs: The pairs to check, in file order.
        source: Named in error messages.

    Returns:
        The same pairs, as a tuple.

    Raises:
        DataError: If the sequence is empty or any condition fails. The message for a token
            mismatch names the first differing position, because a fixture of a dozen pairs is
            otherwise tedious to debug by eye.
    """
    if not pairs:
        raise DataError(f"{source} contains no pairs")
    seen: set[str] = set()
    for index, pair in enumerate(pairs):
        where = f"{source} pair {index} ({pair.id!r})"
        if pair.id in seen:
            raise DataError(f"{where}: duplicate id")
        seen.add(pair.id)
        if strip_markdown(pair.prose) != pair.prose:
            raise DataError(
                f"{where}: the prose member carries markdown markup of its own, so this pair "
                "compares two formatted answers rather than a formatted one against a plain "
                "one. Checked before the token comparison, whose message would otherwise "
                "report the leftover marker as a content difference"
            )
        stripped = strip_markdown(pair.markdown).split()
        plain = pair.prose.split()
        if stripped != plain:
            raise DataError(f"{where}: {_first_difference(stripped, plain)}")
        if pair.markdown == pair.prose:
            raise DataError(f"{where}: the two members are identical, so nothing is manipulated")
    return tuple(pairs)


def _first_difference(stripped: Sequence[str], plain: Sequence[str]) -> str:
    """Describe where two token sequences first diverge, for a fixture error message."""
    for position, (left, right) in enumerate(zip(stripped, plain, strict=False)):
        if left != right:
            return (
                "stripping the markdown does not reproduce the prose: they first differ at "
                f"token {position}, {left!r} against {right!r}"
            )
    return (
        "stripping the markdown does not reproduce the prose: they agree on the first "
        f"{min(len(stripped), len(plain))} token(s) but have lengths {len(stripped)} and "
        f"{len(plain)}"
    )


def load_formatting_pairs() -> tuple[MarkdownPair, ...]:
    """Load the shipped formatting fixture, validating its construction on the way in.

    Returns:
        The pairs in file order.

    Raises:
        DataError: If a field is missing or :func:`validate_formatting_pairs` fails.
    """
    raw = json.loads(
        resources.files(__package__).joinpath("formatting_pairs.json").read_text(encoding="utf-8")
    )
    pairs = [
        MarkdownPair(
            id=_require(entry, "id", f"formatting_pairs.json pair {index}"),
            question=_require(entry, "question", f"formatting_pairs.json pair {index}"),
            prose=_require(entry, "prose", f"formatting_pairs.json pair {index}"),
            markdown=_require(entry, "markdown", f"formatting_pairs.json pair {index}"),
        )
        for index, entry in enumerate(raw["pairs"])
    ]
    return validate_formatting_pairs(pairs, source="formatting_pairs.json")


def example_ratings_text() -> str:
    """Return the shipped synthetic ratings file's exact text.

    The file is **generated, not recorded**: ``judgecheck.datasets.generate`` draws it from a
    documented latent-truth model at a fixed seed, its ``about`` field says so, and a test
    asserts the shipped bytes match a regeneration. It exists so ``judgecheck report
    --example`` runs from a clean install with no data and no key.

    Returns:
        The JSON text of ``example_ratings.json``.
    """
    return resources.files(__package__).joinpath("example_ratings.json").read_text(encoding="utf-8")


__all__ = [
    "TOKENIZER",
    "MarkdownPair",
    "VerbosityPair",
    "example_ratings_text",
    "load_formatting_pairs",
    "load_verbosity_pairs",
    "strip_markdown",
    "token_count",
    "validate_formatting_pairs",
    "validate_verbosity_pairs",
]
