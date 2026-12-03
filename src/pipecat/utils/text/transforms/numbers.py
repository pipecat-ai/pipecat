#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Expand numeric expressions into spoken form for TTS."""

import re

from num2words import num2words

from pipecat.frames.frames import TextType
from pipecat.utils.text.transforms._minus import minus_before, say_minus
from pipecat.utils.text.transforms.text_transform import TextTransform

# Matches integers and decimals, with optional thousand separators. A dotted
# sequence such as a version ("1.2.3") or an IP address is not a decimal, and a
# clock time ("9:05") or ratio ("3:1") is not two numbers, so no part of either
# matches.
_NUMBER_RE = re.compile(r"(?<!\d[.:])\b(\d{1,3}(?:,\d{3})*|\d+)(?:\.(\d+))?\b(?![.:]\d)")

_NEGATIVE_NUMBER_RE = minus_before(r"\d")

# A decimal written without its leading zero (".5", ".25") would otherwise match
# only from its first digit, leaving the dot in front of the spoken words (".five").
# Insert the zero so the dot is read as "point". The dot must not follow a word
# character or another dot, so a version ("1.2.3") or an IP ("192.168.1.1") keeps
# its dots and a normal decimal ("3.5") is not rewritten to "30.5".
_LEADING_DOT_DECIMAL_RE = re.compile(r"(?<![\w.])\.(\d)")


def expand_numbers(
    digit_cutoff: int | None = 2025,
) -> TextTransform:
    """Return a transform that expands numbers to their spoken form.

    When *digit_cutoff* is set, numbers above it are read digit-by-digit
    (e.g. ``"2026"`` → ``"2 0 2 6"``). Numbers at or below the cutoff, and
    numbers written with thousand separators (``"5,000"``), are expanded as
    quantities (e.g. ``"42"`` → ``"forty-two"``). Pass ``None`` to expand all
    numbers as words regardless of magnitude.

    Decimals are read as the whole part followed by their fractional digits, one at a
    time, so every written digit is spoken (``"1.0"`` → ``"one point zero"``).

    Args:
        digit_cutoff: Numbers larger than this value are read digit-by-digit,
            unless written with thousand separators. ``None`` disables the
            cutoff so every number is expanded as a word.

    Returns:
        An async transform callable compatible with ``text_transforms``.

    Example::

        transform = expand_numbers(digit_cutoff=2025)
        result = await transform("Room 42 has 1234 seats and opens in 2026", "*")
        # "Room forty-two has one thousand, two hundred and thirty-four seats and opens in 2 0 2 6"
    """

    def _num_to_words(match: re.Match) -> str:
        whole_str = match.group(1).replace(",", "")
        frac_str = match.group(2)
        whole = int(whole_str)
        # Thousand separators mark a quantity ("5,000 people"), never an ID or a year.
        grouped = whole_str != match.group(1)

        if digit_cutoff is not None and whole > digit_cutoff and not grouped:
            result = " ".join(whole_str)
            if frac_str:
                result += " point " + " ".join(frac_str)
            return result

        if frac_str:
            # Reading the fraction one digit at a time keeps trailing zeros audible,
            # which also keeps a decimal agreeing with the plural unit expand_units
            # picks for it ("1.0 kilometers").
            return f"{num2words(whole, lang='en')} point " + " ".join(
                num2words(int(digit), lang="en") for digit in frac_str
            )

        return num2words(whole, lang="en")

    async def _transform(text: str, text_type: str | TextType) -> str:
        text = _LEADING_DOT_DECIMAL_RE.sub(r"0.\g<1>", text)
        text = say_minus(_NEGATIVE_NUMBER_RE, text)
        return _NUMBER_RE.sub(_num_to_words, text)

    return _transform
