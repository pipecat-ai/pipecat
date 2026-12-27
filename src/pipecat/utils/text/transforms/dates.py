#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Expand date expressions into spoken form for TTS."""

import re
from collections.abc import Callable
from datetime import datetime
from functools import cache

from pipecat.frames.frames import TextType
from pipecat.transcriptions.language import Language
from pipecat.utils.text.transforms._matches import say_matches
from pipecat.utils.text.transforms.languages import (
    SpokenLanguage,
    TransformCategory,
    write_in_language,
)

# ISO dates: 2023-05-10
_ISO_DATE_RE = re.compile(r"\b(\d{4})-(\d{2})-(\d{2})\b")


@cache
def _numeric_date(separators: str) -> re.Pattern[str]:
    """Numeric dates such as 05/10/2023, written with the language's separators.

    Month or day first by language; not matched by ISO because ISO has the 4-digit
    year first. One that more digits join with a "." or "/" is left as written: it is
    part of a longer number ("12.05.2024/118").
    """
    sep = f"[{re.escape(separators)}]"
    return re.compile(rf"(?<!\d[./])\b(\d{{1,2}}){sep}(\d{{1,2}}){sep}(\d{{4}})\b(?![./]\d)")


def _replace(say: Callable[[datetime], str], year: str, month: str, day: str) -> str | None:
    try:
        return say(datetime(int(year), int(month), int(day)))
    except ValueError:
        return None


def _write_dates(spoken: SpokenLanguage, text: str) -> str:
    def _iso(match: re.Match) -> str:
        year, month, day = match.group(1), match.group(2), match.group(3)
        return _replace(spoken.say_date, year, month, day) or match.group(0)

    def _numeric(match: re.Match) -> str:
        first, second, year = match.group(1), match.group(2), match.group(3)
        day, month = (first, second) if spoken.day_first else (second, first)
        return _replace(spoken.say_date, year, month, day) or match.group(0)

    text = say_matches(_ISO_DATE_RE, _iso, text, spoken, TransformCategory.DATES)
    return say_matches(
        _numeric_date(spoken.date_separators), _numeric, text, spoken, TransformCategory.DATES
    )


async def normalize_dates(
    text: str, text_type: str | TextType, language: Language | str | None = None
) -> str:
    """Expand date expressions to their spoken form.

    Handles ISO format (``YYYY-MM-DD``) and numeric dates (``05/10/2023`` or
    ``05-10-2023``), read in the order the language and region write them: month
    first in American English (``MM/DD/YYYY``), day first in Spanish and British
    English (``DD/MM/YYYY``).

    Args:
        text: Input text possibly containing date expressions.
        text_type: Text type of the text frame (unused).
        language: Language of the text. English, Spanish, Turkish and any language
            registered with
            :func:`~pipecat.utils.text.transforms.languages.register_language` are
            supported; text in any other language is left unchanged. ``None``
            (unknown) is read as English.

    Returns:
        Text with date expressions replaced by spoken equivalents.

    Example::

        result = await normalize_dates("Meeting on 2023-05-10", "*")
        # "Meeting on May 10th, twenty twenty-three"

        result = await normalize_dates("La reunión es el 10/05/2023", "*", Language.ES)
        # "La reunión es el diez de mayo de dos mil veintitrés"
    """
    return await write_in_language(TransformCategory.DATES, text, language, _write_dates)
