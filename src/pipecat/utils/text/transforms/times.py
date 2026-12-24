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
from pipecat.utils.text.transforms._amount import alternation
from pipecat.utils.text.transforms._matches import say_matches
from pipecat.utils.text.transforms.languages import (
    Context,
    SpokenLanguage,
    TransformCategory,
    write_in_language,
)

# "am" or "pm" after a time, however it is written ("9:00 am", "9:00 a.m.").
_AM_PM = re.compile(r"\s+[ap](?:m\b|\.\s?m\b)", re.IGNORECASE)


def _is_hour_with_am_pm(match: re.Match, minute: str) -> bool:
    """Whether a match ends with a time on the hour before "am" or "pm".

    It is left as written: the words a language says on the hour, such as "o'clock",
    don't go with "am".
    """
    return minute == "00" and _AM_PM.match(match.string, match.end()) is not None


@cache
def _patterns(separators: str, words: frozenset[str]) -> tuple[re.Pattern[str], re.Pattern[str]]:
    """A clock time ("9:05", "14:30"), and a range of two, written with these separators.

    One of *words* right after a time is part of it ("14:30 Uhr").

    Hours and minutes stand alone: no part of a longer number, a date ("05.03.2026")
    or a ratio with more parts ("1:2:3") is read. A range's dash is unspaced or
    spaced on both sides ("13:00-17:00", "13:00 - 17:00").
    """
    time = rf"(\d{{1,2}})[{re.escape(separators)}](\d{{2}})"
    before = r"(?<![\w.,:])"
    word = rf"\s?(?:{alternation(words)})(?!\w)"
    after = rf"(?:{word}|(?![\w:]|[.,]\d))"
    return (
        re.compile(before + time + after),
        re.compile(before + time + rf"(?:{word})?(?:[-–]|\s[-–]\s)" + time + after),
    )


def _write_times(spoken: SpokenLanguage, text: str) -> str:
    time, time_range = _patterns(spoken.time_separators, spoken.time_words)

    def said(hour: str, minute: str, context: Context) -> str | None:
        h, m = int(hour), int(minute)
        return spoken.say_time(h, m, context) if h <= 23 and m <= 59 else None

    def say(match: re.Match, context: Context) -> str:
        in_range = any(start <= match.start() < end for start, end in ranges_left)
        if in_range or _is_hour_with_am_pm(match, match[2]):
            return match.group(0)
        return said(match[1], match[2], context) or match.group(0)

    def say_range(match: re.Match, context: Context) -> str:
        if _is_hour_with_am_pm(match, match[4]):
            return match.group(0)
        # A range with a time that isn't one is left for each time to be read alone.
        first, second = said(match[1], match[2], context), said(match[3], match[4], context)
        if first is None or second is None:
            return match.group(0)
        return f"{first} {spoken.range_word(context.after)} {second}"

    text = say_matches(time_range, say_range, text, spoken, TransformCategory.TIMES, is_range=True)
    ranges_left = [m.span() for m in time_range.finditer(text) if _is_hour_with_am_pm(m, m[4])]
    return say_matches(time, say, text, spoken, TransformCategory.TIMES)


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
    and leave ``"John 3:16"``.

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
