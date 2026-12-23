#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Expand unit abbreviations into their spoken form for TTS."""

import re
from collections.abc import Awaitable
from typing import overload

from pipecat.frames.frames import TextType
from pipecat.utils.deprecation import warn_deprecated
from pipecat.utils.text.transforms._amount import missing_zero, say_minus
from pipecat.utils.text.transforms.text_transform import TextTransform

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


@overload
def expand_units() -> TextTransform: ...


@overload
def expand_units(text: str, text_type: str | TextType) -> Awaitable[str]: ...


def expand_units(
    text: str | None = None,
    text_type: str | TextType | None = None,
) -> TextTransform | Awaitable[str]:
    """Return a transform that expands unit abbreviations to their full spoken form.

    A quantity of exactly one takes the singular form of the unit.

    Args:
        text: Text to transform directly, when ``expand_units`` itself is used
            as the transform.

            .. deprecated:: 1.19.0
                Use ``expand_units()`` instead, which returns the transform.
                Will be removed in 2.0.0.

        text_type: Text type of the text frame, with *text*.

            .. deprecated:: 1.19.0
                Use ``expand_units()`` instead, which returns the transform.
                Will be removed in 2.0.0.

    Returns:
        An async transform callable compatible with ``text_transforms``.

    Example::

        transform = expand_units()
        result = await transform("Run 5km at 100kph", "*")
        # "Run 5 kilometers at 100 kilometers per hour"

        result = await transform("Only 1km left", "*")
        # "Only 1 kilometer left"
    """
    if text is not None:
        warn_deprecated(
            "`expand_units(text, text_type)` is deprecated since 1.19.0 and will be "
            "removed in 2.0.0. Use `expand_units()` instead.",
            stacklevel=2,
        )
        return _units_transform()(text, text_type or "")
    return _units_transform()


def _units_transform() -> TextTransform:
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

    async def _transform(text: str, text_type: str | TextType) -> str:
        text = _MISSING_ZERO_RE.sub("0", text)
        text = _UNIT_RANGE_RE.sub(_replace_range, text)
        text = say_minus(_NEGATIVE_UNIT_RE, text)
        text = _DEGREE_RE.sub(_replace_degrees, text)
        text = _RATE_RE.sub(_replace_rate, text)
        text = _UNIT_RE.sub(_replace, text)
        return _AMBIGUOUS_UNIT_RE.sub(_replace, text)

    return _transform
