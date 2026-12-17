#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Shared handling of how an amount is written, for the number-like transforms."""

import re

from num2words import num2words

# Indian lakh/crore grouping: two-digit groups before the last three digits.
_INDIAN_GROUPED_DIGITS = r"\d{1,2}(?:,\d{2})+,\d{3}"

# A whole number written with thousands grouping ("1,000,000"), Indian lakh/crore
# grouping ("1,00,000") or no grouping. Meant to sit inside a capture group.
GROUPED_DIGITS = rf"{_INDIAN_GROUPED_DIGITS}|\d{{1,3}}(?:,\d{{3}})*|\d+"

_INDIAN_GROUPED_RE = re.compile(_INDIAN_GROUPED_DIGITS)


def whole_to_words(written: str) -> str:
    """Spell the whole number *written*, in the scale its grouping is written in.

    A number with Indian lakh/crore grouping reads in lakh and crore
    ("12,50,000" is "twelve lakh, fifty thousand"), the way someone who writes
    it says it. Any other number reads in thousands and millions.

    Args:
        written: The whole part as written, with any grouping commas.

    Returns:
        The number in words.
    """
    whole = int(written.replace(",", "") or "0")
    if _INDIAN_GROUPED_RE.fullmatch(written):
        try:
            return num2words(whole, lang="en_IN")
        except OverflowError:
            # num2words' Indian English stops below 10^10 (a thousand crore).
            pass
    return num2words(whole, lang="en")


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


def say_minus(pattern: re.Pattern[str], text: str) -> str:
    """Replace each sign matched by ``pattern`` with the word "minus "."""
    return pattern.sub("minus ", text)


def missing_zero(amount_end: str) -> re.Pattern[str]:
    """Build a pattern for the missing leading zero of a decimal such as ".5".

    Substituting ``"0"`` at each match writes the decimal in full (``"0.5"``), so
    a transform reads it like any other. The dot must not follow a word
    character or another dot, so the end of a dotted sequence ("1.2.3", "v1.5")
    or an ellipsis ("...5") is not a decimal.

    Args:
        amount_end: Regex fragment for what must follow the decimal's digits.

    Returns:
        A compiled pattern matching the empty position in front of the dot.
    """
    return re.compile(rf"(?<![\w.])(?=\.\d+{amount_end})")
