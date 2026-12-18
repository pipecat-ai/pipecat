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
from pipecat.utils.text.transforms._suffix import sub_with_suffix
from pipecat.utils.text.transforms.languages import (
    SpokenLanguage,
    TransformCategory,
    write_in_language,
)


@cache
def _time_pattern(separators: str) -> re.Pattern[str]:
    """A clock time ("9:05", "14:30"), written with the language's separators.

    Hours and minutes stand alone: no part of a longer number, a date ("05.03.2026")
    or a ratio with more parts ("1:2:3") is read.
    """
    sep = f"[{re.escape(separators)}]"
    return re.compile(rf"(?<![\w.,:])(\d{{1,2}}){sep}(\d{{2}})(?![\w:]|[.,]\d)")


def _write_times(spoken: SpokenLanguage, text: str) -> str:
    def say(match: re.Match) -> str:
        hour, minute = int(match.group(1)), int(match.group(2))
        if hour > 23 or minute > 59:
            return match.group(0)
        return spoken.say_time(hour, minute)

    return sub_with_suffix(_time_pattern(spoken.time_separators), say, text, spoken)


async def normalize_times(
    text: str, text_type: str | TextType, language: Language | str | None = None
) -> str:
    """Expand clock times to their spoken form.

    A time is hours and two-digit minutes, from ``0:00`` to ``23:59``, joined by a
    separator the language writes (``":"``, and ``"."`` in Turkish).

    Args:
        text: Input text possibly containing clock times.
        text_type: Text type of the text frame (unused).
        language: Language of the text. English, Spanish and any language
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
