#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Expand date expressions into spoken form for TTS."""

import re
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime

from num2words import num2words

from pipecat.frames.frames import TextType
from pipecat.transcriptions.language import Language
from pipecat.utils.text.transforms.text_transform import language_entry, transform_language

# ISO dates: 2023-05-10
_ISO_DATE_RE = re.compile(r"\b(\d{4})-(\d{2})-(\d{2})\b")
# Numeric dates: 05/10/2023 or 05-10-2023, month or day first by language (not matched
# by ISO because ISO has 4-digit year first)
_NUMERIC_DATE_RE = re.compile(r"\b(\d{1,2})[/\-](\d{1,2})[/\-](\d{4})\b")

_ORDINAL_SUFFIXES = {1: "st", 2: "nd", 3: "rd"}

# Indexed by month - 1. Hardcoded rather than derived from strftime("%B"), which
# renders the month in the process's LC_TIME locale and would produce a
# mixed-language result alongside the English year and ordinal suffix.
_MONTH_NAMES = (
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
)

_SPANISH_MONTH_NAMES = (
    "enero",
    "febrero",
    "marzo",
    "abril",
    "mayo",
    "junio",
    "julio",
    "agosto",
    "septiembre",
    "octubre",
    "noviembre",
    "diciembre",
)


def _ordinal(n: int) -> str:
    suffix = _ORDINAL_SUFFIXES.get(n % 10 if n % 100 not in (11, 12, 13) else 0, "th")
    return f"{n}{suffix}"


def _english_date(dt: datetime) -> str:
    # Read the year the way a date is said aloud ("nineteen ninety-nine"), not as
    # a cardinal quantity ("one thousand, nine hundred and ninety-nine").
    year_words = num2words(dt.year, lang="en", to="year")
    month = _MONTH_NAMES[dt.month - 1]
    day = _ordinal(dt.day)
    return f"{month} {day}, {year_words}"


def _spanish_date(first_day: str) -> Callable[[datetime], str]:
    """Say a date in Spanish ("diez de mayo de dos mil veintitrés").

    Args:
        first_day: How the first of the month is said: "uno" in Spain, "primero" in
            much of Latin America.
    """

    def say(dt: datetime) -> str:
        day = first_day if dt.day == 1 else num2words(dt.day, lang="es")
        month = _SPANISH_MONTH_NAMES[dt.month - 1]
        return f"{day} de {month} de {num2words(dt.year, lang='es')}"

    return say


@dataclass(frozen=True)
class _DateLanguage:
    """How one language writes a numeric date, and how it says a date.

    Parameters:
        day_first: Whether a numeric date puts the day before the month
            ("05/10/2023" is 5 October).
        say: Says a date.
    """

    day_first: bool
    say: Callable[[datetime], str]


# The languages this transform writes; text in any other language is left unchanged.
# Spain says the first of the month "uno"; Latin America mostly "primero".
_LATIN_AMERICAN_SPANISH = _DateLanguage(day_first=True, say=_spanish_date("primero"))
_LANGUAGES: dict[Language, _DateLanguage] = {
    Language.EN: _DateLanguage(day_first=False, say=_english_date),
    Language.ES: _DateLanguage(day_first=True, say=_spanish_date("uno")),
    Language.ES_419: _LATIN_AMERICAN_SPANISH,
    Language.ES_AR: _LATIN_AMERICAN_SPANISH,
    Language.ES_CL: _LATIN_AMERICAN_SPANISH,
    Language.ES_CO: _LATIN_AMERICAN_SPANISH,
    Language.ES_MX: _LATIN_AMERICAN_SPANISH,
    Language.ES_US: _LATIN_AMERICAN_SPANISH,
    Language.ES_UY: _LATIN_AMERICAN_SPANISH,
}


def _replace(say: Callable[[datetime], str], year: str, month: str, day: str) -> str | None:
    try:
        return say(datetime(int(year), int(month), int(day)))
    except ValueError:
        return None


async def normalize_dates(
    text: str, text_type: str | TextType, language: Language | None = None
) -> str:
    """Expand date expressions to their spoken form.

    Handles ISO format (``YYYY-MM-DD``) and numeric dates (``05/10/2023`` or
    ``05-10-2023``), read month first in English (``MM/DD/YYYY``) and day first in
    Spanish (``DD/MM/YYYY``).

    Args:
        text: Input text possibly containing date expressions.
        text_type: Text type of the text frame (unused).
        language: Language of the text. English and Spanish are supported; text in
            any other language is left unchanged. ``None`` (unknown) is read as
            English.

    Returns:
        Text with date expressions replaced by spoken equivalents.

    Example::

        result = await normalize_dates("Meeting on 2023-05-10", "*")
        # "Meeting on May 10th, twenty twenty-three"

        result = await normalize_dates("La reunión es el 10/05/2023", "*", Language.ES)
        # "La reunión es el diez de mayo de dos mil veintitrés"
    """
    language = transform_language("normalize_dates", language, _LANGUAGES)
    dates = language_entry(_LANGUAGES, language) if language else None
    if dates is None:
        return text

    def _iso(match: re.Match) -> str:
        year, month, day = match.group(1), match.group(2), match.group(3)
        return _replace(dates.say, year, month, day) or match.group(0)

    def _numeric(match: re.Match) -> str:
        first, second, year = match.group(1), match.group(2), match.group(3)
        day, month = (first, second) if dates.day_first else (second, first)
        return _replace(dates.say, year, month, day) or match.group(0)

    text = _ISO_DATE_RE.sub(_iso, text)
    return _NUMERIC_DATE_RE.sub(_numeric, text)
