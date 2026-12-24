#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Expand a language's abbreviations into spoken form for TTS."""

import re
from functools import cache

from pipecat.frames.frames import TextType
from pipecat.transcriptions.language import Language
from pipecat.utils.text.transforms._amount import alternation
from pipecat.utils.text.transforms._matches import say_matches, unread_prices
from pipecat.utils.text.transforms.languages import (
    Context,
    Noun,
    SpokenLanguage,
    TransformCategory,
    write_in_language,
)


@cache
def _pattern(spoken: SpokenLanguage) -> re.Pattern[str]:
    # Whole words only, so an abbreviation isn't read inside a longer word.
    return re.compile(rf"(?<!\w)(?:{alternation(spoken.abbreviations)})(?!\w)")


def _write_abbreviations(spoken: SpokenLanguage, text: str) -> str:
    # The currency of an amount that may be thousands is left with it ("1,500 TL").
    prices = unread_prices(spoken, text, thousands_only=True)

    def say(match: re.Match, _: Context) -> str | tuple[str, Noun | None]:
        if any(start <= match.start() < end for start, end in prices):
            return match[0]
        said = spoken.abbreviations[match[0]]
        return (said.one, said) if isinstance(said, Noun) else (said, None)

    return say_matches(_pattern(spoken), say, text, spoken, TransformCategory.ABBREVIATIONS)


async def expand_abbreviations(
    text: str, text_type: str | TextType, language: Language | str | None = None
) -> str:
    """Expand the abbreviations a language lists to how they are said.

    Each language that writes abbreviations lists them in
    :attr:`~pipecat.utils.text.transforms.languages.SpokenLanguage.abbreviations`,
    matched case-sensitively as whole words.

    Args:
        text: Input text possibly containing abbreviations.
        text_type: Text type of the text frame (unused).
        language: Language of the text. Any language registered with
            :func:`~pipecat.utils.text.transforms.languages.register_language` that
            lists abbreviations is supported; text in any other language is left
            unchanged.

    Returns:
        Text with abbreviations replaced by spoken equivalents.
    """
    return await write_in_language(
        TransformCategory.ABBREVIATIONS, text, language, _write_abbreviations
    )
