#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Suffixes written after what a transform rewrites ("5'te" in Turkish)."""

import re
from collections.abc import Callable
from functools import cache
from typing import TYPE_CHECKING

from pipecat.utils.text.transforms._amount import alternation

if TYPE_CHECKING:
    from pipecat.utils.text.transforms.languages.base import Noun, SpokenLanguage


@cache
def _suffix_pattern(marks: frozenset[str]) -> re.Pattern[str]:
    # A mark, then the letters of the suffix.
    return re.compile(rf"(?:{alternation(marks)})([^\W\d_]+)")


def sub_with_suffix(
    pattern: re.Pattern[str],
    say: "Callable[[re.Match], str | tuple[str, Noun | None]]",
    text: str,
    spoken: "SpokenLanguage",
) -> str:
    """Replace each match of *pattern* with what *say* returns, keeping its suffix.

    Like ``pattern.sub(say, text)``. In a language with suffix marks, a suffix
    written right after a match ("5'te") is joined to what was said with
    :meth:`~pipecat.utils.text.transforms.languages.SpokenLanguage.attach_suffix`,
    unless *say* left the match as written.

    Args:
        pattern: What to replace.
        say: Says a match: the words, or the words and the noun they end with,
            which is given to ``attach_suffix``.
        text: The text.
        spoken: The language of the text.

    Returns:
        The text with every match said.
    """
    if not spoken.suffix_marks:
        return pattern.sub(lambda m: _words(say(m))[0], text)
    suffix = _suffix_pattern(spoken.suffix_marks)
    parts: list[str] = []
    pos = 0
    for match in pattern.finditer(text):
        if match.start() < pos:
            # Inside a suffix already joined to the match before.
            continue
        words, noun = _words(say(match))
        end = match.end()
        if words != match.group(0) and (written := suffix.match(text, end)):
            words = spoken.attach_suffix(words, written.group(1), noun)
            end = written.end()
        parts += [text[pos : match.start()], words]
        pos = end
    parts.append(text[pos:])
    return "".join(parts)


def _words(said: "str | tuple[str, Noun | None]") -> "tuple[str, Noun | None]":
    return said if isinstance(said, tuple) else (said, None)
