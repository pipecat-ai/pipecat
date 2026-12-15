#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Expand unit abbreviations into their spoken form for TTS."""

import re
from dataclasses import dataclass
from functools import cache

from pipecat.frames.frames import TextType
from pipecat.transcriptions.language import Language
from pipecat.utils.text.transforms._amount import alternation, missing_zero, say_minus
from pipecat.utils.text.transforms.languages import UNITS, number_language
from pipecat.utils.text.transforms.languages.base import NumberLanguage, Unit, UnitLanguage
from pipecat.utils.text.transforms.text_transform import transform_entry

# Single-letter units that are also common English words: only expand when
# they appear immediately after a digit with no intervening space, e.g. "5m"
# but not "1 m people" (where "m" is a word) or "1 in 5" (preposition).
_AMBIGUOUS_UNITS = {"in", "m", "g", "l"}


def _degree_tail(scale: str) -> str:
    """Build the regex for a degree sign and its optional scale letter."""
    return rf"°(?:\s*{scale}(?![a-zA-Z])|(?![a-zA-Z\d]))"


# Text before a quantity's number that makes the number part of something longer: a
# letter or digit ("Q3", "2023100"), a separator ("1.500", "05/10/2023", ".5"), or a
# digit and a space, which groups thousands in Spanish ("10 000"). A minus sign or a
# range's dash is a word by the time units are read.
_CONTINUES = re.compile(r"(?:[\w.,/:\-–−]|\d[ \u00a0\u202f])\Z")


def _continues(text: str, pos: int) -> bool:
    """Whether the number at *pos* is part of something longer."""
    # The pattern spans at most two characters, so only those are searched.
    return _CONTINUES.search(text, max(0, pos - 2), pos) is not None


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
def _patterns(units: UnitLanguage, numbers: NumberLanguage) -> _UnitPatterns:
    """Build the patterns for the quantities *units* reads, written the way *numbers* writes them."""
    d, g = re.escape(numbers.decimal), re.escape(numbers.group)
    all_units = alternation(units.units)
    per_units = alternation(units.per_units)
    ambiguous = _AMBIGUOUS_UNITS & set(units.units)
    unambiguous_units = alternation(u for u in units.units if u not in ambiguous)
    # Liters are also written with a capital "L".
    ambiguous_units = alternation(ambiguous | ({"L"} if "l" in ambiguous else set()))
    # A number as it is written before a unit, and as part of a range.
    number = rf"\d+(?:{d}\d+)?"
    grouped = rf"\d[\d{g}]*(?:{d}\d+)?"

    # What follows the number of a quantity that expand_units will rewrite: a
    # degree, a rate, an unambiguous unit, or an ambiguous unit written tight
    # against the number.
    attached = (
        rf"(?:\s*{_degree_tail('[CFcf]')}"
        rf"|\s*(?:{all_units})\s*/\s*(?:{per_units})\b"
        rf"|\s*(?:{unambiguous_units})\b"
        rf"|(?:{ambiguous_units})\b)"
    )
    quantity = grouped + attached

    return _UnitPatterns(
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
        # Ambiguous units require the unit to follow the digit with no space, and
        # match case-sensitively: "5M" (million) and "5G" (the network) are not
        # meters or grams.
        ambiguous_unit=re.compile(rf"({number})({ambiguous_units})\b"),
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
    text: str, text_type: str | TextType, language: Language | str | None = None
) -> str:
    """Expand unit abbreviations to their full spoken form.

    A quantity of exactly one takes the singular form of the unit. The number is
    kept as written, except where a language makes a number agree with its noun:
    there a whole number is spelled in agreement with the unit (``"1 mi"`` is ``"una
    milla"`` in Spanish), and a decimal is kept.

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

        result = await expand_units("Corre 200 mi", "*", Language.ES)
        # "Corre doscientas millas"
    """
    found = transform_entry("expand_units", language, UNITS)
    if found is None:
        return text
    language, words = found
    numbers = number_language(language)
    patterns = _patterns(words, numbers)

    def _quantity(match: re.Match, unit: Unit) -> str:
        # Only a bare "1" takes the singular; a decimal such as "1.0" reads as
        # plural in speech. Where a number agrees with its noun, a whole number is
        # spelled in agreement ("una milla", "doscientas millas"), unless it ends a
        # longer number ("1.500 km") or another expression ("05/10/2023 kg").
        number = match.group(1)
        name = unit.singular if number == "1" else unit.plural
        if not _continues(match.string, match.start(1)):
            number = numbers.spell_for_noun(number, unit.feminine)
        return numbers.with_noun(number, name)

    def _unit_at(string: str, pos: int) -> Unit | None:
        """The unit of the quantity written at *pos*, if one is."""
        if patterns.degree.match(string, pos):
            return words.degree
        for pattern in (patterns.rate, patterns.unit, patterns.ambiguous_unit):
            if match := pattern.match(string, pos):
                return words.units[match.group(2).lower()]
        return None

    def _replace(match: re.Match) -> str:
        return _quantity(match, words.units[match.group(2).lower()])

    def _replace_degrees(match: re.Match) -> str:
        scale = words.degree_scales.get((match.group(2) or "").upper())
        degrees = _quantity(match, words.degree)
        return f"{degrees} {scale}" if scale else degrees

    def _replace_rate(match: re.Match) -> str:
        return f"{_replace(match)} {words.per} {words.per_units[match.group(3).lower()]}"

    def _replace_range(match: re.Match) -> str:
        first_minus = f"{numbers.minus} " if match.group(1) else ""
        second_minus = f"{numbers.minus} " if match.group(3) else ""
        # The first number agrees with the unit written after the second.
        first = match.group(2).rstrip()
        unit = _unit_at(match.string, match.end())
        if unit and not _continues(match.string, match.start()):
            first = numbers.spell_range_start(first, unit.feminine)
        return f"{first_minus}{first} {numbers.to} {second_minus}"

    text = patterns.missing_zero.sub("0", text)
    text = patterns.range.sub(_replace_range, text)
    text = say_minus(patterns.negative, text, numbers.minus)
    text = patterns.degree.sub(_replace_degrees, text)
    text = patterns.rate.sub(_replace_rate, text)
    text = patterns.unit.sub(_replace, text)
    return patterns.ambiguous_unit.sub(_replace, text)
