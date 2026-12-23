#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Saying what a transform matched, when the language is sure of it, with its suffix."""

import re
from collections.abc import Callable
from functools import cache
from typing import TYPE_CHECKING

from pipecat.utils.text.transforms._amount import alternation, word_after, word_before

if TYPE_CHECKING:
    from pipecat.utils.text.transforms.languages.base import (
        Noun,
        SpokenLanguage,
        TransformCategory,
    )


@cache
def _suffix_pattern(marks: frozenset[str]) -> re.Pattern[str]:
    # A mark, then the letters of the suffix.
    return re.compile(rf"(?:{alternation(marks)})([^\W\d_]+)")


# The most digits a match may have. num2words raises for a longer number in some
# languages (from 28 digits in Spanish).
_MAX_DIGITS = 24


def is_period_ordinal(spoken: "SpokenLanguage", text: str, end: int) -> bool:
    """Whether the number ending at *end* is written as an ordinal with a period mark.

    It is when the language marks ordinals with a period and a lowercase word follows
    ("3. kerta"); a period before anything else may end the sentence.
    """
    return any(
        mark.endswith(".")
        and text.startswith(mark, end)
        and (word_after(text, end + len(mark)) or "")[:1].islower()
        for mark in spoken.ordinal_marks
    )


def is_sure_at(
    spoken: "SpokenLanguage",
    category: "TransformCategory",
    text: str,
    start: int,
    end: int,
    suffix: str | None = None,
    is_range: bool = False,
) -> bool:
    """Whether the language is sure of what is written in ``text[start:end]``.

    Args:
        spoken: The language of the text.
        category: The category the transform reads it as.
        text: The text.
        start: Where what was written starts.
        end: Where it ends, before any suffix.
        suffix: The suffix written after it, without its mark, if one is.
        is_range: Whether it is a range.

    Returns:
        What :meth:`~pipecat.utils.text.transforms.languages.SpokenLanguage.is_sure`
        answers, or ``False`` for a number too long to say.
    """
    if sum(c.isdigit() for c in text[start:end]) > _MAX_DIGITS:
        return False
    # Imported here: the languages import this package's helpers.
    from pipecat.utils.text.transforms.languages.base import Context

    after_end = end + len(suffix) + 1 if suffix else end
    context = Context(
        written=text[start:end],
        before=word_before(text, start),
        after=word_after(text, after_end),
        suffix=suffix,
        is_range=is_range,
    )
    return spoken.is_sure(category, context)


def say_matches(
    pattern: re.Pattern[str],
    say: "Callable[[re.Match], str | tuple[str, Noun | None]]",
    text: str,
    spoken: "SpokenLanguage",
    category: "TransformCategory",
    is_range: bool = False,
) -> str:
    """Replace each match of *pattern* the language is sure of with what *say* returns.

    Like ``pattern.sub(say, text)``, but a match the language isn't sure of (see
    :meth:`~pipecat.utils.text.transforms.languages.SpokenLanguage.is_sure`) is left
    as written for the TTS service to read. In a language with suffix marks, a suffix
    written right after a match ("EU:n") is joined to what was said with
    :meth:`~pipecat.utils.text.transforms.languages.SpokenLanguage.attach_suffix`,
    unless *say* left the match as written.

    Args:
        pattern: What to replace.
        say: Says a match: the words, or the words and the noun they end with,
            which is given to ``attach_suffix``.
        text: The text.
        spoken: The language of the text.
        category: The category the transform reads the matches as.
        is_range: Whether the matches are ranges.

    Returns:
        The text with every match the language is sure of said.
    """
    suffix = _suffix_pattern(spoken.suffix_marks) if spoken.suffix_marks else None
    parts: list[str] = []
    pos = 0
    for match in pattern.finditer(text):
        if match.start() < pos:
            # Inside a suffix already joined to the match before.
            continue
        written = suffix.match(text, match.end()) if suffix else None
        written_suffix = written.group(1) if written else None
        start, end = match.span()
        if not is_sure_at(spoken, category, text, start, end, written_suffix, is_range):
            continue
        words, noun = _words(say(match))
        end = match.end()
        if written and words != match.group(0):
            words = spoken.attach_suffix(words, written.group(1), noun)
            end = written.end()
        parts += [text[pos : match.start()], words]
        pos = end
    parts.append(text[pos:])
    return "".join(parts)


def _words(said: "str | tuple[str, Noun | None]") -> "tuple[str, Noun | None]":
    return said if isinstance(said, tuple) else (said, None)
