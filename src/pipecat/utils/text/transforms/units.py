#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Expand unit abbreviations into their spoken form for TTS."""

import re
from collections.abc import Mapping
from dataclasses import dataclass
from functools import cache

from pipecat.frames.frames import TextType
from pipecat.transcriptions.language import Language
from pipecat.utils.text.transforms._amount import missing_zero, say_minus
from pipecat.utils.text.transforms._numbers_language import NumberLanguage, number_language
from pipecat.utils.text.transforms.text_transform import language_entry, transform_language

# Maps unit abbreviation to (singular, plural) spoken forms, in English. Every
# language names the same abbreviations.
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

_SPANISH_UNIT_MAP: dict[str, tuple[str, str]] = {
    "km": ("kilómetro", "kilómetros"),
    "kms": ("kilómetro", "kilómetros"),
    "m": ("metro", "metros"),
    "cm": ("centímetro", "centímetros"),
    "mm": ("milímetro", "milímetros"),
    "mi": ("milla", "millas"),
    "ft": ("pie", "pies"),
    "in": ("pulgada", "pulgadas"),
    "yd": ("yarda", "yardas"),
    "kg": ("kilogramo", "kilogramos"),
    "kgs": ("kilogramo", "kilogramos"),
    "g": ("gramo", "gramos"),
    "mg": ("miligramo", "miligramos"),
    "lb": ("libra", "libras"),
    "lbs": ("libra", "libras"),
    "oz": ("onza", "onzas"),
    "l": ("litro", "litros"),
    "ml": ("mililitro", "mililitros"),
    "mph": ("milla por hora", "millas por hora"),
    "kph": ("kilómetro por hora", "kilómetros por hora"),
    "kmh": ("kilómetro por hora", "kilómetros por hora"),
    "gb": ("gigabyte", "gigabytes"),
    "mb": ("megabyte", "megabytes"),
    "kb": ("kilobyte", "kilobytes"),
    "tb": ("terabyte", "terabytes"),
    "hz": ("hercio", "hercios"),
    "khz": ("kilohercio", "kilohercios"),
    "mhz": ("megahercio", "megahercios"),
    "ghz": ("gigahercio", "gigahercios"),
    "hr": ("hora", "horas"),
    "hrs": ("hora", "horas"),
    "min": ("minuto", "minutos"),
    "mins": ("minuto", "minutos"),
    "sec": ("segundo", "segundos"),
    "secs": ("segundo", "segundos"),
}

_SPANISH_PER_UNIT_MAP: dict[str, str] = {
    "h": "hora",
    "hr": "hora",
    "hour": "hora",
    "s": "segundo",
    "sec": "segundo",
    "second": "segundo",
    "min": "minuto",
    "minute": "minuto",
}


# Compared by identity; the tables are module constants.
@dataclass(frozen=True, eq=False)
class _UnitLanguage:
    """The words one language says units with.

    Parameters:
        units: Each unit abbreviation's (singular, plural) spoken forms.
        per_units: Each time unit written after a slash, as it is said in a rate.
        per: The word that joins a rate's units ("per").
        degree: The (singular, plural) word for a degree.
        degree_scales: Each temperature scale letter's spoken name, with a leading
            space.
    """

    units: Mapping[str, tuple[str, str]]
    per_units: Mapping[str, str]
    per: str
    degree: tuple[str, str]
    degree_scales: Mapping[str, str]


# The languages this transform writes; text in any other language is left unchanged.
_LANGUAGES: dict[Language, _UnitLanguage] = {
    Language.EN: _UnitLanguage(
        units=_UNIT_MAP,
        per_units=_PER_UNIT_MAP,
        per="per",
        degree=("degree", "degrees"),
        degree_scales={"C": " Celsius", "F": " Fahrenheit"},
    ),
    Language.ES: _UnitLanguage(
        units=_SPANISH_UNIT_MAP,
        per_units=_SPANISH_PER_UNIT_MAP,
        per="por",
        degree=("grado", "grados"),
        degree_scales={"C": " Celsius", "F": " Fahrenheit"},
    ),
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


@dataclass(frozen=True)
class _UnitPatterns:
    rate: re.Pattern[str]
    unit: re.Pattern[str]
    ambiguous_unit: re.Pattern[str]
    degree: re.Pattern[str]
    missing_zero: re.Pattern[str]
    range: re.Pattern[str]
    negative: re.Pattern[str]


@cache
def _patterns(numbers: NumberLanguage) -> _UnitPatterns:
    """Build the patterns for quantities written the way *numbers* writes them."""
    d, g = re.escape(numbers.decimal), re.escape(numbers.group)
    # A number as it is written before a unit, and as part of a range.
    number = rf"\d+(?:{d}\d+)?"
    grouped = rf"\d[\d{g}]*(?:{d}\d+)?"

    # What follows the number of a quantity that expand_units will rewrite: a
    # degree, a rate, an unambiguous unit, or an ambiguous unit written tight
    # against the number.
    attached = (
        rf"(?:\s*{_degree_tail('[CFcf]')}"
        rf"|\s*(?:{_ALL_UNITS})\s*/\s*(?:{_PER_UNITS})\b"
        rf"|\s*(?:{_UNAMBIGUOUS_UNITS})\b"
        rf"|(?:{_AMBIGUOUS_UNIT_ALT})\b)"
    )
    quantity = grouped + attached

    return _UnitPatterns(
        # A rate expands whole, so it is matched before single units. The slash
        # marks any unit as one, so even an ambiguous unit may follow a space
        # ("9.8 m/s"). Optional spaces around the slash cover the common written
        # form "km / h".
        rate=re.compile(
            rf"({number})\s*{_NOT_ACRONYM_UNIT}({_ALL_UNITS})\s*/\s*({_PER_UNITS})\b",
            re.IGNORECASE,
        ),
        # Unambiguous units allow optional whitespace between the number and the unit.
        unit=re.compile(
            rf"({number})\s*{_NOT_ACRONYM_UNIT}({_UNAMBIGUOUS_UNITS})\b", re.IGNORECASE
        ),
        # Ambiguous units require the unit to follow the digit with no space, and
        # match case-sensitively: "5M" (million) and "5G" (the network) are not
        # meters or grams.
        ambiguous_unit=re.compile(rf"({number})({_AMBIGUOUS_UNIT_ALT})\b"),
        # Degrees: "25°C", "25°c", "72 °F", "a 90° turn". The degree sign is not a
        # word, so a TTS engine may skip it or read the scale letter on its own
        # ("twenty-five C").
        degree=re.compile(rf"({number})\s*{_degree_tail('([CFcf])')}"),
        missing_zero=missing_zero(attached, numbers.decimal),
        # A range such as "5-10km" or "20 – 25°C": the dash becomes the language's
        # "to". The first number must not be glued to a word or another dash
        # ("Q3-5km", "1-2-3km"), and the dash is spaced on both sides or neither, so
        # "5km -2km" keeps its minus sign. An optional leading minus on either end
        # is spoken as "minus", including a Unicode minus, which is also excluded
        # from the lookbehind so "−5–10°C" is not treated as a positive range that
        # leaves the sign behind.
        range=re.compile(
            r"(?<![\w.,\-–−])(?:([-−])\s*)?(" + grouped + attached + r"?)"
            r"(?:[-–]|\s[-–]\s)(?:([-−])\s*)?(?=" + quantity + r")"
        ),
        # A minus sign in front of a unit quantity, not a hyphen joined to a
        # preceding word or number. Like the percentage transform, also exclude + and
        # / so a tolerance such as "+/-0.5°C" is left alone.
        negative=re.compile(rf"(?<![\w.,/+])[-−](?={quantity})"),
    )


async def expand_units(
    text: str, text_type: str | TextType, language: Language | None = None
) -> str:
    """Expand unit abbreviations to their full spoken form.

    A quantity of exactly one takes the singular form of the unit.

    Args:
        text: Input text possibly containing unit expressions.
        text_type: Text type of the text frame (unused).
        language: Language of the text. English and Spanish are supported, each
            read with its own decimal separator; text in any other language is left
            unchanged. ``None`` (unknown) is read as English.

    Returns:
        Text with unit abbreviations replaced by spoken equivalents.

    Example::

        result = await expand_units("Run 5km at 100kph", "*")
        # "Run 5 kilometers at 100 kilometers per hour"

        result = await expand_units("Only 1km left", "*")
        # "Only 1 kilometer left"

        result = await expand_units("Faltan 2,5 km", "*", Language.ES)
        # "Faltan 2,5 kilómetros"
    """
    language = transform_language("expand_units", language, _LANGUAGES)
    words = language_entry(_LANGUAGES, language) if language else None
    if language is None or words is None:
        return text
    numbers = number_language(language)
    patterns = _patterns(numbers)

    def _replace(match: re.Match) -> str:
        number = match.group(1)
        singular, plural = words.units[match.group(2).lower()]
        # Only a bare "1" takes the singular; a decimal such as "1.0" reads as
        # plural in speech.
        return f"{number} {singular if number == '1' else plural}"

    def _replace_degrees(match: re.Match) -> str:
        number = match.group(1)
        degrees = words.degree[0] if number == "1" else words.degree[1]
        scale = words.degree_scales.get((match.group(2) or "").upper(), "")
        return f"{number} {degrees}{scale}"

    def _replace_rate(match: re.Match) -> str:
        return f"{_replace(match)} {words.per} {words.per_units[match.group(3).lower()]}"

    def _replace_range(match: re.Match) -> str:
        first_minus = f"{numbers.minus} " if match.group(1) else ""
        second_minus = f"{numbers.minus} " if match.group(3) else ""
        return f"{first_minus}{match.group(2).rstrip()} {numbers.to} {second_minus}"

    text = patterns.missing_zero.sub("0", text)
    text = patterns.range.sub(_replace_range, text)
    text = say_minus(patterns.negative, text, numbers.minus)
    text = patterns.degree.sub(_replace_degrees, text)
    text = patterns.rate.sub(_replace_rate, text)
    text = patterns.unit.sub(_replace, text)
    return patterns.ambiguous_unit.sub(_replace, text)
