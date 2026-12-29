#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Shared handling of how an amount is written, for the number-like transforms."""

import re
import unicodedata
from collections.abc import Iterable
from functools import cache


def alternation(words: Iterable[str]) -> str:
    """Join words into a regex alternation, longest first so prefixes don't win.

    With no words, the alternation never matches.
    """
    return "|".join(re.escape(w) for w in sorted(words, key=len, reverse=True)) or "(?!)"


@cache
def word_character_class() -> str:
    """Return a regex class of the characters that continue a word.

    ``re`` doesn't count combining marks as word characters, but scripts such as
    Devanagari and Tamil write their vowels with them. A word ending in a mark,
    or continued by one, would otherwise look finished in the middle, so a scale
    word such as Hindi "करोड़" would not match in full and "लाख" would still
    match at the start of "लाखों". Variation selectors are marks too, but only
    change how the character before them is drawn, so they stay out.
    """
    marks = "".join(
        char
        for char in map(chr, range(0x300, 0x20000))
        if unicodedata.category(char) in ("Mn", "Mc") and not "\ufe00" <= char <= "\ufe0f"
    )
    return rf"[\w{marks}]"


def grouped_digits(group: str, lakh: bool) -> str:
    """Build a pattern for a whole number written with or without grouping.

    Meant to sit inside a capture group.

    Args:
        group: The thousands separator (``","`` in "1,000,000").
        lakh: Also accept Indian lakh/crore grouping ("1,00,000").

    Returns:
        The regex fragment.
    """
    g = re.escape(group)
    plain = rf"\d{{1,3}}(?:{g}\d{{3}})*|\d+"
    return rf"\d{{1,2}}(?:{g}\d{{2}})+{g}\d{{3}}|{plain}" if lakh else plain


def minus_before(amount_start: str) -> re.Pattern[str]:
    """Build a pattern for a minus sign touching an amount.

    The sign must not follow a word character, ``.`` or ``,``, so a hyphen
    inside "5-10", "555-1234" or "COVID-19" is not a minus. A spaced dash such
    as "10 - 5" does not touch the amount, so it is not matched either.

    Args:
        amount_start: Regex fragment for the first character of the amount.

    Returns:
        A compiled pattern matching only the sign (hyphen or Unicode minus).
    """
    return re.compile(rf"(?<![\w.,])[-−](?={amount_start})")


def say_minus(pattern: re.Pattern[str], text: str, minus: str) -> str:
    """Replace each sign matched by ``pattern`` with the word for it ("minus ")."""
    return pattern.sub(f"{minus} ", text)


def missing_zero(amount_end: str, decimal: str) -> re.Pattern[str]:
    """Build a pattern for the missing leading zero of a decimal such as ".5".

    Substituting ``"0"`` at each match writes the decimal in full (``"0.5"``), so
    a transform reads it like any other. The separator must not follow a word
    character or another separator, so the end of a dotted sequence ("1.2.3",
    "v1.5") or an ellipsis ("...5") is not a decimal.

    Args:
        amount_end: Regex fragment for what must follow the decimal's digits.
        decimal: The decimal separator, ``"."`` or ``","``.

    Returns:
        A compiled pattern matching the empty position in front of the separator.
    """
    d = re.escape(decimal)
    return re.compile(rf"(?<![\w{d}])(?={d}\d+{amount_end})")


_WORD_AFTER = re.compile(r"\s+([^\W\d_]+)")


def word_after(text: str, pos: int) -> str | None:
    """The word that follows *pos* after whitespace ("away" in "5-10 km away"), if one does."""
    found = _WORD_AFTER.match(text, pos)
    return found[1] if found else None


_WORD_BEFORE = re.compile(r"([^\W\d_]+)\s+\Z")


def word_before(text: str, pos: int) -> str | None:
    """The word that precedes *pos* before whitespace ("at" in "at 9:05"), if one does."""
    # A word and its space fit in the last 40 characters, so only those are searched.
    found = _WORD_BEFORE.search(text, max(0, pos - 40), pos)
    return found[1] if found else None


SPACES = "[ \u00a0\u202f]"
"""Regex class for the spaces that group a number's thousands ("10 000")."""

# One to three digits, the most a group has: the year in "2023 100%" starts none. A
# lookbehind has a fixed width, so each length is its own.
_GROUP_DIGITS = [rf"(?<!\d)\d{{{n}}}" for n in (1, 2, 3)]
_AFTER_GROUP = "|".join(rf"(?<={digits})" for digits in _GROUP_DIGITS)
_AFTER_GROUP_AND_SPACE = "|".join(rf"(?<={digits}{SPACES})" for digits in _GROUP_DIGITS)

NOT_AFTER_SPACE_GROUP = rf"(?!(?:{_AFTER_GROUP_AND_SPACE})\d{{3}}(?!\d))"
"""Lookahead: not three digits after a group of digits and a space, a group of thousands."""

NOT_BEFORE_SPACE_GROUP = rf"(?!(?:{_AFTER_GROUP}){SPACES}\d{{3}}(?!\d))"
"""Lookahead, right after a number: not followed by a group of thousands after a space."""


def ungroup(number: str, group: str) -> str:
    """The digits of a whole number, without its thousands separators or spaces."""
    return re.sub(SPACES, "", number.replace(group, ""))
