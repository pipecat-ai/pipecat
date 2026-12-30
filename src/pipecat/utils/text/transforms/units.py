#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Expand unit abbreviations into their spoken form for TTS."""

import re
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from functools import cache
from typing import overload

from pipecat.frames.frames import TextType
from pipecat.transcriptions.language import Language
from pipecat.utils.deprecation import warn_deprecated
from pipecat.utils.text.transforms._amount import (
    SPACES,
    alternation,
    missing_zero,
    say_minus,
    word_after,
)
from pipecat.utils.text.transforms._matches import is_sure_at, say_matches
from pipecat.utils.text.transforms.languages import (
    Noun,
    PluralCategory,
    SpokenLanguage,
    TemperatureScale,
    TransformCategory,
    Unit,
    write_in_language,
)
from pipecat.utils.text.transforms.languages.base import RATE_UNITS
from pipecat.utils.text.transforms.text_transform import TextTransform

# The unit each abbreviation is written for, lowercase.
_ABBREVIATIONS = {
    "km": Unit.KILOMETER,
    "kms": Unit.KILOMETER,
    "m": Unit.METER,
    "cm": Unit.CENTIMETER,
    "mm": Unit.MILLIMETER,
    "mi": Unit.MILE,
    "ft": Unit.FOOT,
    "in": Unit.INCH,
    "yd": Unit.YARD,
    "kg": Unit.KILOGRAM,
    "kgs": Unit.KILOGRAM,
    "g": Unit.GRAM,
    "mg": Unit.MILLIGRAM,
    "lb": Unit.POUND,
    "lbs": Unit.POUND,
    "oz": Unit.OUNCE,
    "l": Unit.LITER,
    "ml": Unit.MILLILITER,
    "mph": Unit.MILES_PER_HOUR,
    "kph": Unit.KILOMETERS_PER_HOUR,
    "kmh": Unit.KILOMETERS_PER_HOUR,
    "kb": Unit.KILOBYTE,
    "mb": Unit.MEGABYTE,
    "gb": Unit.GIGABYTE,
    "tb": Unit.TERABYTE,
    "hz": Unit.HERTZ,
    "khz": Unit.KILOHERTZ,
    "mhz": Unit.MEGAHERTZ,
    "ghz": Unit.GIGAHERTZ,
    "hr": Unit.HOUR,
    "hrs": Unit.HOUR,
    "min": Unit.MINUTE,
    "mins": Unit.MINUTE,
    "sec": Unit.SECOND,
    "secs": Unit.SECOND,
    "ms": Unit.MILLISECOND,
    "v": Unit.VOLT,
    "kw": Unit.KILOWATT,
    "kwh": Unit.KILOWATT_HOUR,
    "cm²": Unit.SQUARE_CENTIMETER,
    "m²": Unit.SQUARE_METER,
    "km²": Unit.SQUARE_KILOMETER,
    "m³": Unit.CUBIC_METER,
}

# A time unit written after a slash makes the unit before it a rate: "km/h", "m/s",
# "MB/s". Lowercase.
_PER_UNITS = {
    "h": Unit.HOUR,
    "hr": Unit.HOUR,
    "hour": Unit.HOUR,
    "s": Unit.SECOND,
    "sec": Unit.SECOND,
    "second": Unit.SECOND,
    "min": Unit.MINUTE,
    "minute": Unit.MINUTE,
}

# Units written with a letter or word that is also a common word, with how each is
# written: only expanded right after a digit, as written, so "5m" but not "1 m
# people" (where "m" is a word) or "1 in 5" (a preposition). Liters are also written
# "L", and volts only "V". A language where one isn't a word lets it follow a space too
# (SpokenLanguage.spaced_units).
_AMBIGUOUS_UNITS = {"in": ("in",), "m": ("m",), "g": ("g",), "l": ("l", "L"), "v": ("V",)}


def _degree_tail(scale: str) -> str:
    """Build the regex for a degree sign and its optional scale letter."""
    return rf"°(?:\s*{scale}(?![a-zA-Z])|(?![a-zA-Z\d]))"


# Text before a quantity's number that makes the number part of something longer: a
# letter or digit ("Q3", "2023100"), a separator ("1.500", "05/10/2023", ".5"), or one
# to three digits and a space, which groups thousands in Spanish ("10 000"). A minus
# sign or a range's dash is a word by the time units are read.
_CONTINUES = re.compile(rf"(?:[\w.,/:\-–−]|(?<!\d)\d{{1,3}}{SPACES})\Z")

# What puts three digits last in a number grouped in thousands ("1,001", "10 001").
_GROUPED_BEFORE = re.compile(rf"(?:\d[.,]|(?<!\d)\d{{1,3}}{SPACES})\Z")


def _continues(text: str, pos: int) -> bool:
    """Whether the number at *pos* is part of something longer."""
    # The pattern spans at most four characters, so only those are searched.
    return _CONTINUES.search(text, max(0, pos - 4), pos) is not None


def _is_last_group(text: str, pos: int, whole: str) -> bool:
    """Whether *whole*, written at *pos*, is the last group of a longer number."""
    return len(whole) == 3 and _GROUPED_BEFORE.search(text, max(0, pos - 4), pos) is not None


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
    duration: re.Pattern[str]


@cache
def _written_units(spoken: SpokenLanguage) -> tuple[dict[str, Unit], dict[str, Unit]]:
    """The unit each abbreviation is written for, and each one that ends a rate.

    The language's own abbreviations join the shared ones, and its abbreviations for
    an hour, minute or second also end a rate ("m/seg").
    """
    units = {**_ABBREVIATIONS, **spoken.unit_abbreviations}
    rates = {a: u for a, u in spoken.unit_abbreviations.items() if u in RATE_UNITS}
    return units, {**_PER_UNITS, **rates}


@cache
def _patterns(spoken: SpokenLanguage) -> _UnitPatterns:
    """Build the patterns for the quantities *spoken* names, written the way it writes them."""
    d, g = re.escape(spoken.decimal), re.escape(spoken.group)
    units, rates = _written_units(spoken)
    named = {a for a, unit in units.items() if unit in spoken.unit_names}
    all_units = alternation(named)
    per_units = alternation(a for a, unit in rates.items() if unit in spoken.unit_names)
    ambiguous = named & set(_AMBIGUOUS_UNITS)
    unambiguous_units = alternation(u for u in named if u not in ambiguous)
    ambiguous_units = alternation(w for a in ambiguous for w in _AMBIGUOUS_UNITS[a])
    # The ones the language also writes after a space ("5 V").
    spaced_units = alternation(
        w for a in ambiguous if units[a] in spoken.spaced_units for w in _AMBIGUOUS_UNITS[a]
    )
    # Degrees are read only by a language that names them.
    reads_degrees = Unit.DEGREE in spoken.unit_names
    degree = _degree_tail("[CFcf]") if reads_degrees else "(?!)"
    degree_with_scale = _degree_tail("([CFcf])") if reads_degrees else "(?!)"
    # A number as it is written before a unit, and as part of a range.
    # It starts at its first digit, so a long run of digits is tried only once.
    number = rf"(?<!\d)\d+(?:{d}\d+)?"
    grouped = rf"\d[\d{g}]*(?:{d}\d+)?"

    # What follows the number of a quantity that expand_units will rewrite: a
    # degree, a rate, an unambiguous unit, or an ambiguous unit written tight
    # against the number, or after a space where the language allows it.
    attached = (
        rf"(?:\s*{degree}"
        rf"|\s*(?:{all_units})\s*/\s*(?:{per_units})\b"
        rf"|\s*(?:{unambiguous_units})\b"
        rf"|(?:\s*(?:{spaced_units})|(?:{ambiguous_units}))\b)"
    )
    quantity = grouped + attached

    def written(unit: Unit) -> str:
        """The language's and the shared abbreviations for *unit*, none in capitals."""
        abbreviations = alternation(a for a, u in units.items() if u is unit and a != "m")
        return rf"{_NOT_ACRONYM_UNIT}(?i:{abbreviations})"

    # A duration: "1h 30m", "1hr 30m 10s", "45m 30s". Its minutes and seconds are below
    # 60, so "100m 12s" and "1 hour 500m" keep their meters.
    hour = rf"(?:h|(?i:hours?)|{written(Unit.HOUR)})"
    minute = rf"(?:m|{written(Unit.MINUTE)})"
    second = rf"(?:s|{written(Unit.SECOND)})"
    below_60 = r"[0-5]?\d"
    duration = re.compile(
        rf"(?<![\w.,])(?:(\d+(?:[.,]\d+)*)\s*{hour}{SPACES}*)?"
        rf"({below_60})\s*{minute}"
        rf"(?:{SPACES}*({below_60}(?:[.,]\d+)?)\s*{second})?\b"
        # Seconds spelled out mark a duration and stay as written.
        rf"(?P<spelled>(?={SPACES}*{below_60}(?:[.,]\d+)?\s*(?i:seconds?)\b))?"
    )

    return _UnitPatterns(
        duration=duration,
        # A rate expands whole, so it is matched before single units. The slash
        # marks any unit as one, so even an ambiguous unit may follow a space
        # ("9.8 m/s"). Optional spaces around the slash cover the common written
        # form "km / h".
        rate=re.compile(
            rf"({number})\s*{_NOT_ACRONYM_UNIT}({all_units})\s*/\s*({per_units})\b",
            re.IGNORECASE,
        ),
        # Unambiguous units allow optional whitespace between the number and the unit.
        unit=re.compile(rf"({number})\s*{_NOT_ACRONYM_UNIT}({unambiguous_units})\b", re.IGNORECASE),
        # Ambiguous units require the unit to follow the digit with no space, unless
        # the language allows one, and match case-sensitively: "5M" (million) and "5G"
        # (the network) are not meters or grams.
        ambiguous_unit=re.compile(
            rf"({number})(?:\s+(?=(?:{spaced_units})\b))?({ambiguous_units})\b"
        ),
        # Degrees: "25°C", "25°c", "72 °F", "a 90° turn". The degree sign is not a
        # word, so a TTS engine may skip it or read the scale letter on its own
        # ("twenty-five C").
        degree=re.compile(rf"({number})\s*{degree_with_scale}"),
        missing_zero=missing_zero(attached, spoken.decimal),
        # A range such as "5-10km" or "20 – 25°C": the dash becomes the language's
        # range word. The first number must not be glued to a word or another dash
        # ("Q3-5km", "1-2-3km"), and the dash is spaced on both sides or neither, so
        # "5km -2km" keeps its minus sign. An optional leading minus on either end
        # is spoken as "minus", including a Unicode minus, which is also excluded
        # from the lookbehind so "−5–10°C" is not treated as a positive range that
        # leaves the sign behind.
        range=re.compile(
            r"(?<![\w.,\-–−])(?:([-−])\s*)?(" + grouped + attached + r"?)"
            r"(?:[-–]|\s[-–]\s)(?:([-−])\s*)?(?=(" + quantity + r"))"
        ),
        # A minus sign in front of a unit quantity, not a hyphen joined to a
        # preceding word or number. Like the percentage transform, also exclude + and
        # / so a tolerance such as "+/-0.5°C" is left alone.
        negative=re.compile(rf"(?<![\w.,/+])[-−](?={quantity})"),
    )


def _write_units(spoken: SpokenLanguage, text: str) -> str:
    patterns = _patterns(spoken)
    units, rates = _written_units(spoken)
    names = spoken.unit_names

    def _quantity(match: re.Match, noun: Noun) -> tuple[str, Noun]:
        # Only a bare one takes the singular; a decimal such as "1.0" reads as
        # plural in speech. The language may spell the number ("una milla",
        # "two point five kilometers"), unless it ends a longer number ("1.500 km")
        # or another expression ("05/10/2023 kg").
        number = match.group(1)
        whole, _, fraction = number.partition(spoken.decimal)
        start = match.start(1)
        # The "001" of "1,001" counts as a thousand and one, not as one.
        count = int(whole) + (1000 if _is_last_group(match.string, start, whole) else 0)
        name = noun.form(spoken.plural_category(count, fraction))
        if not _continues(match.string, start):
            number = spoken.spell_quantity(int(whole), fraction, noun) or number
        return spoken.with_noun(number, name), noun

    def _unit_at(string: str, pos: int) -> Noun | None:
        """The unit of the quantity written at *pos*, if one is."""
        if patterns.degree.match(string, pos):
            return names[Unit.DEGREE]
        for pattern in (patterns.rate, patterns.unit, patterns.ambiguous_unit):
            if match := pattern.match(string, pos):
                return names[units[match.group(2).lower()]]
        return None

    def _replace(match: re.Match) -> tuple[str, Noun]:
        return _quantity(match, names[units[match.group(2).lower()]])

    def _replace_degrees(match: re.Match) -> tuple[str, Noun | None]:
        letter = (match.group(2) or "").upper()
        scale = spoken.temperature_scales.get(TemperatureScale(letter)) if letter else None
        degrees, noun = _quantity(match, names[Unit.DEGREE])
        # What was said ends with the scale's name ("Celsius"), not a named noun.
        return (f"{degrees} {scale}", None) if scale else (degrees, noun)

    def _replace_rate(match: re.Match) -> tuple[str, Noun]:
        per_unit = names[rates[match.group(3).lower()]]
        quantity, _ = _replace(match)
        words = (quantity, spoken.per, per_unit.form(PluralCategory.ONE))
        return " ".join(w for w in words if w), per_unit

    def _replace_range(match: re.Match) -> str:
        if not is_sure_at(
            spoken,
            TransformCategory.UNITS,
            match.string,
            match.start(),
            match.end(4),
            is_range=True,
        ):
            return match.group(0)
        first_minus = f"{spoken.minus} " if match.group(1) else ""
        second_minus = f"{spoken.minus} " if match.group(3) else ""
        # The first number agrees with the unit written after the second.
        first = match.group(2).rstrip()
        noun = _unit_at(match.string, match.end())
        if noun and first.isdigit() and not _continues(match.string, match.start()):
            first = spoken.spell_range_start(int(first), noun) or first
        word = spoken.range_word(word_after(match.string, match.end(4)))
        return f"{first_minus}{first} {word} {second_minus}"

    def _replace_duration(match: re.Match) -> str:
        hours, minutes, seconds = match.group(1, 2, 3)
        if not (hours or seconds or match["spelled"] is not None) or patterns.rate.match(
            match.string, match.start(2)
        ):
            # "45m" on its own is meters, and so is the "m" of a rate ("1h 5m/s").
            return match.group(0)
        if not is_sure_at(spoken, TransformCategory.UNITS, match.string, *match.span()):
            return match.group(0)
        # The patterns below read these abbreviations, which only stand for time.
        parts = ((hours, "hr"), (minutes, "min"), (seconds, "sec"))
        return " ".join(f"{number} {unit}" for number, unit in parts if number)

    # Durations are read only by a language that names hours, minutes and seconds.
    if RATE_UNITS <= set(names):
        text = patterns.duration.sub(_replace_duration, text)
    text = patterns.missing_zero.sub("0", text)
    text = patterns.range.sub(_replace_range, text)
    text = say_minus(patterns.negative, text, spoken.minus)
    text = say_matches(patterns.degree, _replace_degrees, text, spoken, TransformCategory.UNITS)
    text = say_matches(patterns.rate, _replace_rate, text, spoken, TransformCategory.UNITS)
    text = say_matches(patterns.unit, _replace, text, spoken, TransformCategory.UNITS)
    return say_matches(patterns.ambiguous_unit, _replace, text, spoken, TransformCategory.UNITS)


@overload
def expand_units() -> TextTransform: ...


@overload
def expand_units(
    text: str, text_type: str | TextType, language: Language | str | None = None
) -> Awaitable[str]: ...


def expand_units(
    text: str | None = None,
    text_type: str | TextType | None = None,
    language: Language | str | None = None,
) -> TextTransform | Awaitable[str]:
    """Return a transform that expands unit abbreviations to their spoken form.

    A quantity of exactly one takes the singular form of the unit. The number is
    kept as written unless the language spells it: Spanish spells a whole number in
    agreement with the unit (``"1 mi"`` is ``"una milla"``) and keeps a decimal.

    ``m`` is minutes in a duration (``"1h 30m"``, ``"5m 30s"``) and meters anywhere else.

    The transform writes English, Spanish, Turkish and any language registered with
    :func:`~pipecat.utils.text.transforms.languages.register_language`, each read
    with its own decimal separator; text in any other language is left unchanged.
    Text whose language is unknown is read as English.

    Args:
        text: Text to transform directly, when ``expand_units`` itself is used
            as the transform.

            .. deprecated:: 1.20.0
                Use ``expand_units()`` instead, which returns the transform.
                Will be removed in 2.0.0.

        text_type: Text type of the text frame, with *text*.

            .. deprecated:: 1.20.0
                Use ``expand_units()`` instead, which returns the transform.
                Will be removed in 2.0.0.

        language: Language of the text, with *text*.

            .. deprecated:: 1.20.0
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

        result = await transform("It takes 1h 30m", "*")
        # "It takes 1 hour 30 minutes"

        result = await transform("Faltan 2,5 km", "*", Language.ES)
        # "Faltan 2,5 kilómetros"

        result = await transform("Corre 200 mi", "*", Language.ES)
        # "Corre doscientas millas"
    """
    if text is not None:
        warn_deprecated(
            "`expand_units(text, text_type)` is deprecated since 1.20.0 and will be "
            "removed in 2.0.0. Use `expand_units()` instead.",
            stacklevel=2,
        )
        return _unit_transform()(text, text_type or "", language)
    return _unit_transform()


def _unit_transform() -> Callable[[str, str | TextType, Language | str | None], Awaitable[str]]:
    async def _transform(
        text: str, text_type: str | TextType, language: Language | str | None = None
    ) -> str:
        return await write_in_language(TransformCategory.UNITS, text, language, _write_units)

    return _transform
