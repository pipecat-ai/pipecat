#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Shared pieces of the tests for each language the text transforms write.

Each language has its own test file, ``test_text_transform_language_<code>.py``,
with a ``CASES`` dict mapping a transform's name in :data:`TRANSFORMS` to its cases,
``(language, written, spoken)``. Its ``EVERYDAY`` list holds sentences a bot commonly says,
``(written, spoken by default, spoken with every option on)``, so a change made for one
way of writing shows what it does to the others. Its ``READINGS`` dict says what the
language does in each of :data:`SITUATIONS`.
"""

from dataclasses import dataclass

import pytest

from pipecat.transcriptions.language import Language
from pipecat.utils.text.transforms import (
    VoiceFormatter,
    email_to_speech,
    expand_abbreviations,
    expand_currency,
    expand_numbers,
    expand_ordinals,
    expand_percentages,
    expand_units,
    normalize_dates,
    normalize_times,
)
from pipecat.utils.text.transforms.languages import TransformCategory

Cases = dict[str, list[tuple[Language, str, str]]]


@dataclass(frozen=True)
class Gap:
    """A reading that is known to be wrong, so it isn't mistaken for a right one.

    Its test is expected to fail, and fails once the reading is right, so the gap is
    then made an ordinary reading.

    Parameters:
        language: The language of the text.
        written: The text.
        spoken: What should be said, not what is.
        reason: Why the language can't say it yet.
    """

    language: Language
    written: str
    spoken: str
    reason: str


Reading = tuple[Language, str, str] | Gap
Readings = dict[str, list[Reading] | str]

SITUATIONS: dict[str, tuple[TransformCategory, str]] = {
    # Numbers
    "one before a noun": (
        TransformCategory.NUMBERS,
        "A 1 before a noun, for each gender the language has, and with an adjective between.",
    ),
    "number ends a sentence": (
        TransformCategory.NUMBERS,
        "A number that ends a sentence, with another sentence after it.",
    ),
    "opening hours": (
        TransformCategory.NUMBERS,
        "Opening hours in whole hours, joined by a dash, with and without the word or abbreviation for the hour.",
    ),
    "counted range": (TransformCategory.NUMBERS, "A range of whole numbers before a noun."),
    "phone number": (
        TransformCategory.NUMBERS,
        "A phone number as the country writes it, and with its country code.",
    ),
    "day and month name": (
        TransformCategory.NUMBERS,
        "A day of the month and the month's name, alone and after a common preposition.",
    ),
    "year": (
        TransformCategory.NUMBERS,
        "A year of the 1900s and one of the 2000s, no date around.",
    ),
    "grouped number": (
        TransformCategory.NUMBERS,
        "A number over a thousand before a noun, in each region that groups differently.",
    ),
    # Percentages
    "one percent": (
        TransformCategory.PERCENTAGES,
        "1 %, on its own and after an article or a preposition.",
    ),
    "percent range": (TransformCategory.PERCENTAGES, "A range of percentages in a sentence."),
    # Currency
    "one of a currency": (
        TransformCategory.CURRENCY,
        "An amount of one after a verb, and after a preposition.",
    ),
    "local currency": (
        TransformCategory.CURRENCY,
        "An everyday price in each region's own currency, by symbol and by code.",
    ),
    "large amount": (
        TransformCategory.CURRENCY,
        "An amount in millions, the scale as a word and as its usual abbreviation.",
    ),
    # Units
    "one of a unit": (
        TransformCategory.UNITS,
        "One of a unit, for each gender the language has, after a verb and a preposition.",
    ),
    "decimal unit": (TransformCategory.UNITS, "A decimal quantity of a unit."),
    "unit range": (TransformCategory.UNITS, "A range that starts at one, before a unit."),
    # Dates
    "date in a sentence": (
        TransformCategory.DATES,
        "A numeric date after a common preposition or article.",
    ),
    "date without a year": (TransformCategory.DATES, "A day and a month in digits, no year."),
    # Times
    "time in a sentence": (
        TransformCategory.TIMES,
        "A time on the hour and one past it, with the word usually written after a time.",
    ),
    # Ordinals
    "ordinal in a sentence": (
        TransformCategory.ORDINALS,
        "An ordinal after an article and after a preposition, before a common noun.",
    ),
    "ordinal mark ends a sentence": (
        TransformCategory.ORDINALS,
        "An ordinal that ends a sentence, with another sentence after it.",
    ),
}
"""What each language says what it does in, with the category it is about.

Each is a way real text is easy to misread. ``READINGS`` in a language's test file has an
entry for each one of a category the language writes: sentences with every option on, or,
where the language has no such thing, a sentence that says why.
"""

TRANSFORMS = {
    "expand_numbers": expand_numbers(digit_cutoff=None),
    "expand_numbers(digit_cutoff=2025)": expand_numbers(digit_cutoff=2025),
    "expand_percentages": expand_percentages(),
    "expand_percentages(read_trailing_zeros=True)": expand_percentages(read_trailing_zeros=True),
    "expand_currency": expand_currency,
    "expand_units": expand_units,
    "email_to_speech": email_to_speech,
    "normalize_dates": normalize_dates,
    "normalize_times": normalize_times,
    "expand_ordinals": expand_ordinals,
    "expand_abbreviations": expand_abbreviations,
    "VoiceFormatter": VoiceFormatter(),
    "VoiceFormatter(all)": VoiceFormatter(
        normalize_times=True, expand_ordinals=True, expand_abbreviations=True
    ),
}
"""Each transform a case may name."""

DEFAULT_FORMATTER = VoiceFormatter()
FULL_FORMATTER = VoiceFormatter(
    expand_numbers=True, normalize_times=True, expand_ordinals=True, expand_abbreviations=True
)


def transform_category(transform: str) -> TransformCategory | None:
    """The category a transform, named as in :data:`TRANSFORMS`, writes, if it writes one."""
    name = transform.split("(")[0]
    return next((c for c in TransformCategory if c.value == name), None)


def case_params(cases: Cases) -> list:
    """One test parameter per case: ``(transform, language, written, spoken)``."""
    return [
        pytest.param(transform, language, written, spoken, id=f"{transform}-{written}")
        for transform, transform_cases in cases.items()
        for language, written, spoken in transform_cases
    ]


def reading_params(readings: Readings) -> list:
    """One test parameter per reading: ``(language, written, spoken)``."""
    params = []
    for situation, entries in readings.items():
        for entry in entries if isinstance(entries, list) else []:
            if isinstance(entry, Gap):
                entry, marks = (
                    (entry.language, entry.written, entry.spoken),
                    pytest.mark.xfail(reason=entry.reason, raises=AssertionError, strict=True),
                )
            else:
                marks = ()
            params.append(pytest.param(*entry, id=f"{situation}-{entry[1]}", marks=marks))
    return params


def categories_with_cases(cases: Cases) -> set[TransformCategory]:
    """The categories the cases cover."""
    return {c for transform in cases if (c := transform_category(transform)) is not None}
