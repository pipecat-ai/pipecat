#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Shared handling of how an amount is written, for the number-like transforms."""

import re
from collections.abc import Iterable


def alternation(words: Iterable[str]) -> str:
    """Join words into a regex alternation, longest first so prefixes don't win."""
    return "|".join(re.escape(w) for w in sorted(words, key=len, reverse=True))


def grouped_digits(group: str = ",", lakh: bool = True) -> str:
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


# A whole number written with thousands grouping ("1,000,000"), Indian lakh/crore
# grouping ("1,00,000") or no grouping. Meant to sit inside a capture group.
GROUPED_DIGITS = grouped_digits()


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


def say_minus(pattern: re.Pattern[str], text: str, minus: str = "minus") -> str:
    """Replace each sign matched by ``pattern`` with the word for it ("minus ")."""
    return pattern.sub(f"{minus} ", text)


def missing_zero(amount_end: str, decimal: str = ".") -> re.Pattern[str]:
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
