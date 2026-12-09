#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Expand unit abbreviations into their spoken form for TTS."""

import re
from collections.abc import Callable

from pipecat.frames.frames import TextType
from pipecat.utils.text.transforms._amount import missing_zero
from pipecat.utils.text.transforms.currency import CURRENCY_AMOUNT_RE

# Maps unit abbreviation to (singular, plural) spoken forms.
_UNIT_MAP: dict[str, tuple[str, str]] = {
    "km": ("kilometer", "kilometers"),
    "kms": ("kilometer", "kilometers"),
    "m": ("meter", "meters"),
    "cm": ("centimeter", "centimeters"),
    "mm": ("millimeter", "millimeters"),
    "mi": ("mile", "miles"),
    "ft": ("foot", "feet"),
    "in": ("inch", "inches"),
    "yd": ("yard", "yards"),
    "kg": ("kilogram", "kilograms"),
    "kgs": ("kilogram", "kilograms"),
    "g": ("gram", "grams"),
    "mg": ("milligram", "milligrams"),
    "lb": ("pound", "pounds"),
    "lbs": ("pound", "pounds"),
    "oz": ("ounce", "ounces"),
    "l": ("liter", "liters"),
    "ml": ("milliliter", "milliliters"),
    "mph": ("mile per hour", "miles per hour"),
    "kph": ("kilometer per hour", "kilometers per hour"),
    "kmh": ("kilometer per hour", "kilometers per hour"),
    "gb": ("gigabyte", "gigabytes"),
    "mb": ("megabyte", "megabytes"),
    "kb": ("kilobyte", "kilobytes"),
    "tb": ("terabyte", "terabytes"),
    "hz": ("hertz", "hertz"),
    "khz": ("kilohertz", "kilohertz"),
    "mhz": ("megahertz", "megahertz"),
    "ghz": ("gigahertz", "gigahertz"),
    "hr": ("hour", "hours"),
    "hrs": ("hour", "hours"),
    "min": ("minute", "minutes"),
    "mins": ("minute", "minutes"),
    "sec": ("second", "seconds"),
    "secs": ("second", "seconds"),
}

# Maps a time unit written after a slash to its spoken form, making the unit
# before the slash a rate: "km/h", "m/s", "MB/s".
_PER_UNIT_MAP: dict[str, str] = {
    "h": "hour",
    "hr": "hour",
    "hour": "hour",
    "s": "second",
    "sec": "second",
    "second": "second",
    "min": "minute",
    "minute": "minute",
}

# Single-letter units that are also common English words: only expand when
# they appear immediately after a digit with no intervening space, e.g. "5m"
# but not "1 m people" (where "m" is a word) or "1 in 5" (preposition).
_AMBIGUOUS_UNITS = {"in", "m", "g", "l"}


def _alternation(units) -> str:
    """Join units into a regex alternation, longest first so prefixes don't win."""
    return "|".join(re.escape(u) for u in sorted(units, key=len, reverse=True))


def _degree_tail(scale: str) -> str:
    """Build the regex for a degree sign and its optional scale letter."""
    return rf"°(?:\s*{scale}(?![a-zA-Z])|(?![a-zA-Z\d]))"


_ALL_UNITS = _alternation(_UNIT_MAP)
_PER_UNITS = _alternation(_PER_UNIT_MAP)
_UNAMBIGUOUS_UNITS = _alternation(u for u in _UNIT_MAP if u not in _AMBIGUOUS_UNITS)
# Liters are also written with a capital "L".
_AMBIGUOUS_UNIT_ALT = _alternation(_AMBIGUOUS_UNITS | {"L"})
# Time units skipped in capitals, where they collide with acronyms ("the Q3 HR report").
_NOT_ACRONYM_UNIT = r"(?!(?-i:HRS?|MINS?|SECS?)\b)"

# A rate expands whole, so it is matched before single units. The slash marks
# any unit as one, so even an ambiguous unit may follow a space ("9.8 m/s").
# Optional spaces around the slash cover the common written form "km / h".
_RATE_RE = re.compile(
    rf"(\d+(?:\.\d+)?)\s*{_NOT_ACRONYM_UNIT}({_ALL_UNITS})\s*/\s*({_PER_UNITS})\b",
    re.IGNORECASE,
)

# Unambiguous units allow optional whitespace between the number and the unit.
_UNIT_RE = re.compile(
    rf"(\d+(?:\.\d+)?)\s*{_NOT_ACRONYM_UNIT}({_UNAMBIGUOUS_UNITS})\b", re.IGNORECASE
)

# Ambiguous units require the unit to follow the digit with no space, and match
# case-sensitively: "5M" (million) and "5G" (the network) are not meters or grams.
_AMBIGUOUS_UNIT_RE = re.compile(rf"(\d+(?:\.\d+)?)({_AMBIGUOUS_UNIT_ALT})\b")

# Degrees: "25°C", "25°c", "72 °F", "a 90° turn". The degree sign is not a word, so a TTS
# engine may skip it or read the scale letter on its own ("twenty-five C").
_DEGREE_RE = re.compile(rf"(\d+(?:\.\d+)?)\s*{_degree_tail('([CFcf])')}")
_DEGREE_SCALES = {"C": " Celsius", "F": " Fahrenheit"}

# What follows the number of a quantity that expand_units will rewrite: a degree,
# a rate, an unambiguous unit, or an ambiguous unit written tight against the number.
_ATTACHED_UNIT = (
    rf"(?:\s*{_degree_tail('[CFcf]')}"
    rf"|\s*(?:{_ALL_UNITS})\s*/\s*(?:{_PER_UNITS})\b"
    rf"|\s*(?:{_UNAMBIGUOUS_UNITS})\b"
    rf"|(?:{_AMBIGUOUS_UNIT_ALT})\b)"
)
_UNIT_QUANTITY = r"\d[\d,]*(?:\.\d+)?" + _ATTACHED_UNIT

_MISSING_ZERO_RE = missing_zero(_ATTACHED_UNIT)

# A range such as "5-10km" or "20 – 25°C": the dash becomes "to". The first
# number must not be glued to a word or another dash ("Q3-5km", "1-2-3km"), and
# the dash is spaced on both sides or neither, so "5km -2km" keeps its minus sign.
# An optional leading minus on either end is spoken as "minus", including a
# Unicode minus, which is also excluded from the lookbehind so "−5–10°C" is
# not treated as a positive range that leaves the sign behind.
_UNIT_RANGE_RE = re.compile(
    r"(?<![\w.,\-–−])(?:([-−])\s*)?(\d[\d,]*(?:\.\d+)?" + _ATTACHED_UNIT + r"?)"
    r"(?:[-–]|\s[-–]\s)(?:([-−])\s*)?(?=" + _UNIT_QUANTITY + r")"
)

# A minus sign in front of a unit quantity, not a hyphen joined to a preceding
# word or number. Like _NEGATIVE_PERCENT_RE, also exclude + and / so a
# tolerance such as "+/-0.5°C" is left alone.
_NEGATIVE_UNIT_RE = re.compile(rf"(?<![\w.,/+])[-−](?={_UNIT_QUANTITY})")


def _sub_outside_currency(
    pattern: re.Pattern[str], repl: Callable[[re.Match], str], text: str
) -> str:
    """Substitute *pattern* in *text*, except where a match starts inside a price.

    The number of "$5cm" is an amount of money, not a quantity of the unit after it.
    """
    prices = [m.span() for m in CURRENCY_AMOUNT_RE.finditer(text)]

    def _replace(match: re.Match) -> str:
        if any(start <= match.start() < end for start, end in prices):
            return match.group(0)
        return repl(match)

    return pattern.sub(_replace, text)


async def expand_units(text: str, text_type: str | TextType) -> str:
    """Expand unit abbreviations to their full spoken form.

    A quantity of exactly one takes the singular form of the unit.

    Args:
        text: Input text possibly containing unit expressions.
        text_type: Text type of the text frame (unused).

    Returns:
        Text with unit abbreviations replaced by spoken equivalents.

    Example::

        result = await expand_units("Run 5km at 100kph", "*")
        # "Run 5 kilometers at 100 kilometers per hour"

        result = await expand_units("Only 1km left", "*")
        # "Only 1 kilometer left"
    """

    def _replace(match: re.Match) -> str:
        number = match.group(1)
        singular, plural = _UNIT_MAP[match.group(2).lower()]
        # Only a bare "1" takes the singular; a decimal such as "1.0" reads as
        # plural in speech.
        return f"{number} {singular if number == '1' else plural}"

    def _replace_degrees(match: re.Match) -> str:
        number = match.group(1)
        degrees = "degree" if number == "1" else "degrees"
        return f"{number} {degrees}{_DEGREE_SCALES.get((match.group(2) or '').upper(), '')}"

    def _replace_rate(match: re.Match) -> str:
        return f"{_replace(match)} per {_PER_UNIT_MAP[match.group(3).lower()]}"

    def _replace_range(match: re.Match) -> str:
        first_minus = "minus " if match.group(1) else ""
        second_minus = "minus " if match.group(3) else ""
        return f"{first_minus}{match.group(2).rstrip()} to {second_minus}"

    text = _sub_outside_currency(_MISSING_ZERO_RE, lambda _: "0", text)
    text = _sub_outside_currency(_UNIT_RANGE_RE, _replace_range, text)
    text = _sub_outside_currency(_NEGATIVE_UNIT_RE, lambda _: "minus ", text)
    text = _sub_outside_currency(_DEGREE_RE, _replace_degrees, text)
    text = _sub_outside_currency(_RATE_RE, _replace_rate, text)
    text = _sub_outside_currency(_UNIT_RE, _replace, text)
    return _sub_outside_currency(_AMBIGUOUS_UNIT_RE, _replace, text)
