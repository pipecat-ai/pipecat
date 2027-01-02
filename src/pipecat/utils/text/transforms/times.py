#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Expand clock times into spoken form for TTS."""

import re
from functools import cache

from pipecat.frames.frames import TextType
from pipecat.transcriptions.language import Language
from pipecat.utils.text.transforms._amount import word_after
from pipecat.utils.text.transforms._matches import is_sure_at, say_matches
from pipecat.utils.text.transforms.languages import (
    SpokenLanguage,
    TransformCategory,
    write_in_language,
)

# "am" or "pm" after a time, however it is written ("9:00 am", "9:00 a.m.").
_AM_PM = re.compile(r"\s+[ap](?:m\b|\.\s?m\b)", re.IGNORECASE)

# A dotted pair before am/pm is a clock time ("10.30 am"), not a decimal.
_DOTTED_TIME = re.compile(
    r"(?<![\w.,:])(\d{1,2})\.(\d{2})(?![\w:]|[.,]\d)(?=\s+[ap](?:m\b|\.\s?m\b))",
    re.IGNORECASE,
)


def _is_hour_with_am_pm(match: re.Match, minute: str) -> bool:
    """Whether a match ends with a time on the hour before "am" or "pm".

    It is left as written: the words a language says on the hour, such as "o'clock",
    don't go with "am".
    """
    return minute == "00" and _AM_PM.match(match.string, match.end()) is not None


def _said(spoken: SpokenLanguage, hour: str, minute: str) -> str | None:
    h, m = int(hour), int(minute)
    return spoken.say_time(h, m) if h <= 23 and m <= 59 else None


def _say_dotted(match: re.Match, spoken: SpokenLanguage) -> str:
    if _is_hour_with_am_pm(match, match[2]):
        return match.group(0)
    return _said(spoken, match[1], match[2]) or match.group(0)


def _say_dotted_times(spoken: SpokenLanguage, text: str) -> str:
    """Expand dotted clock times before am/pm; times on the hour are left written."""
    if TransformCategory.TIMES not in spoken.categories:
        return text

    def say(match: re.Match) -> str:
        # Respect number-level exclusions such as a version number before reading
        # the dotted pair as a time ("version 2.10 am I affected?").
        if not is_sure_at(
            spoken,
            TransformCategory.NUMBERS,
            match.string,
            match.start(),
            match.end(),
        ):
            return match.group(0)
        return _say_dotted(match, spoken)

    return say_matches(
        _DOTTED_TIME,
        say,
        text,
        spoken,
        TransformCategory.TIMES,
    )


@cache
def _patterns(separators: str) -> tuple[re.Pattern[str], re.Pattern[str]]:
    """A clock time ("9:05", "14:30"), and a range of two, written with these separators.

    Hours and minutes stand alone: no part of a longer number, a date ("05.03.2026")
    or a ratio with more parts ("1:2:3") is read. A range's dash is unspaced or
    spaced on both sides ("13:00-17:00", "13:00 - 17:00").
    """
    time = rf"(\d{{1,2}})[{re.escape(separators)}](\d{{2}})"
    before, after = r"(?<![\w.,:])", r"(?![\w:]|[.,]\d)"
    return (
        re.compile(before + time + after),
        re.compile(before + time + r"(?:[-–]|\s[-–]\s)" + time + after),
    )


def _write_times(spoken: SpokenLanguage, text: str) -> str:
    time, time_range = _patterns(spoken.time_separators)

    def say(match: re.Match) -> str:
        in_range = any(start <= match.start() < end for start, end in ranges_left)
        if in_range or _is_hour_with_am_pm(match, match[2]):
            return match.group(0)
        return _said(spoken, match[1], match[2]) or match.group(0)

    def say_range(match: re.Match) -> str:
        if _is_hour_with_am_pm(match, match[4]):
            return match.group(0)
        # A range with a time that isn't one is left for each time to be read alone.
        first = _said(spoken, match[1], match[2])
        second = _said(spoken, match[3], match[4])
        if first is None or second is None:
            return match.group(0)
        word = spoken.range_word(word_after(match.string, match.end()))
        return f"{first} {word} {second}"

    text = say_matches(time_range, say_range, text, spoken, TransformCategory.TIMES, is_range=True)
    ranges_left = [m.span() for m in time_range.finditer(text) if _is_hour_with_am_pm(m, m[4])]
    text = say_matches(time, say, text, spoken, TransformCategory.TIMES)
    return _say_dotted_times(spoken, text)


async def normalize_times(
    text: str, text_type: str | TextType, language: Language | str | None = None
) -> str:
    """Expand clock times to their spoken form.

    A time is hours and two-digit minutes, from ``0:00`` to ``23:59``, joined by a
    separator the language writes (``":"``, or ``"."`` in some). Two times
    joined by a dash are a range, its dash read as the language's range word
    (``"9:00-17:00"`` is ``"nine o'clock to seventeen hundred"``). A time on the hour
    before "am" or "pm" (``"9:00 am"``) is left as written, and so is what a language isn't
    sure is a time: each built-in language reads one beside a cue such as "at" or "las",
    and leave ``"John 3:16"``. A dotted time before "am" or "pm" (``"10.30 am"``) is
    read as a time; a bare decimal (``"10.30"``) is not.

    Args:
        text: Input text possibly containing clock times.
        text_type: Text type of the text frame (unused).
        language: Language of the text. English, Spanish, Turkish and any language
            registered with
            :func:`~pipecat.utils.text.transforms.languages.register_language` that
            writes times are supported; text in any other language is left
            unchanged. ``None`` (unknown) is read as English.

    Returns:
        Text with clock times replaced by spoken equivalents.

    Example::

        result = await normalize_times("The call is at 9:05", "*")
        # "The call is at nine oh five"

        result = await normalize_times("La llamada es a las 14:30", "*", Language.ES)
        # "La llamada es a las catorce y treinta"
    """
    return await write_in_language(TransformCategory.TIMES, text, language, _write_times)
