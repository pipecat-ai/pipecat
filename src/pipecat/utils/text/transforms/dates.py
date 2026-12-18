#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Expand date expressions into spoken form for TTS."""

import re
from collections.abc import Callable
from datetime import datetime

from pipecat.frames.frames import TextType
from pipecat.transcriptions.language import Language
from pipecat.utils.text.transforms.languages import (
    SpokenLanguage,
    TransformCategory,
    write_in_language,
)

# ISO dates: 2023-05-10
_ISO_DATE_RE = re.compile(r"\b(\d{4})-(\d{2})-(\d{2})\b")
# Numeric dates: 05/10/2023 or 05-10-2023, month or day first by language (not matched
# by ISO because ISO has 4-digit year first)
_NUMERIC_DATE_RE = re.compile(r"\b(\d{1,2})[/\-](\d{1,2})[/\-](\d{4})\b")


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

    text = _ISO_DATE_RE.sub(_iso, text)
    return _NUMERIC_DATE_RE.sub(_numeric, text)


async def normalize_dates(
    text: str, text_type: str | TextType, language: Language | str | None = None
) -> str:
    """Expand date expressions to their spoken form.

    Handles ISO format (``YYYY-MM-DD``) and numeric dates (``05/10/2023`` or
    ``05-10-2023``), read month first in English (``MM/DD/YYYY``) and day first in
    Spanish (``DD/MM/YYYY``).

    Args:
        text: Input text possibly containing date expressions.
        text_type: Text type of the text frame (unused).
        language: Language of the text. English, Spanish and any language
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
