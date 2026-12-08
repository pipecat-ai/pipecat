#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Expand date expressions into spoken form for TTS."""

import re
from datetime import datetime
from functools import partial

from num2words import num2words

from pipecat.frames.frames import TextType

# ISO dates: 2023-05-10
_ISO_DATE_RE = re.compile(r"\b(\d{4})-(\d{2})-(\d{2})\b")
# US dates: 05/10/2023 or 05-10-2023 (not matched by ISO because ISO has 4-digit year first)
_US_DATE_RE = re.compile(r"\b(\d{1,2})[/\-](\d{1,2})[/\-](\d{4})\b")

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


def _ordinal(n: int) -> str:
    suffix = _ORDINAL_SUFFIXES.get(n % 10 if n % 100 not in (11, 12, 13) else 0, "th")
    return f"{n}{suffix}"


def _date_to_spoken(dt: datetime) -> str:
    # Read the year the way a date is said aloud ("nineteen ninety-nine"), not as
    # a cardinal quantity ("one thousand, nine hundred and ninety-nine").
    year_words = num2words(dt.year, lang="en", to="year")
    month = _MONTH_NAMES[dt.month - 1]
    day = _ordinal(dt.day)
    return f"{month} {day}, {year_words}"


def _iso_replace(match: re.Match) -> str:
    try:
        dt = datetime(int(match.group(1)), int(match.group(2)), int(match.group(3)))
        return _date_to_spoken(dt)
    except ValueError:
        return match.group(0)


def _us_replace(match: re.Match, *, day_first: bool) -> str:
    try:
        if day_first:
            dt = datetime(int(match.group(3)), int(match.group(2)), int(match.group(1)))
        else:
            dt = datetime(int(match.group(3)), int(match.group(1)), int(match.group(2)))
        return _date_to_spoken(dt)
    except ValueError:
        return match.group(0)


async def normalize_dates(text: str, text_type: str | TextType, *, day_first: bool = False) -> str:
    """Expand date expressions to their spoken form.

    Handles ISO format (``YYYY-MM-DD``) and numeric dates (``MM/DD/YYYY`` or
    ``MM-DD-YYYY`` by default, ``DD/MM/YYYY`` or ``DD-MM-YYYY`` when ``day_first``
    is set).

    Args:
        text: Input text possibly containing date expressions.
        text_type: Text type of the text frame (unused).
        day_first: Read numeric dates as day-first instead of month-first.
            Defaults to ``False``.

    Returns:
        Text with date expressions replaced by spoken equivalents.

    Example::

        result = await normalize_dates("Meeting on 2023-05-10", "*")
        # "Meeting on May 10th, twenty twenty-three"

        result = await normalize_dates("Termin am 03/04/2026", "*", day_first=True)
        # "Termin am April 3rd, twenty twenty-six"
    """
    text = _ISO_DATE_RE.sub(_iso_replace, text)
    text = _US_DATE_RE.sub(partial(_us_replace, day_first=day_first), text)
    return text
