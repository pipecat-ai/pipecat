#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Normalize acronyms so TTS pronounces each letter individually."""

import re

from pipecat.frames.frames import TextType
from pipecat.transcriptions.language import Language
from pipecat.utils.text.transforms._matches import is_period_ordinal, unclear_prices
from pipecat.utils.text.transforms.languages import spoken_language
from pipecat.utils.text.transforms.ordinals import roman_value
from pipecat.utils.text.transforms.text_transform import to_language

# Two or more consecutive uppercase letters not immediately followed by a lowercase
# letter (to avoid splitting CamelCase words like "iPhone" or "McDonalds").
_ACRONYM_RE = re.compile(r"\b[A-Z]{2,}(?![a-z])\b")


async def normalize_acronyms(
    text: str, text_type: str | TextType, language: Language | str | None = None
) -> str:
    """Insert spaces between letters of uppercase acronyms.

    This transformer is alphanumeric-preserving: the same letters are kept,
    only spaces are added between them, so the :class:`WordCompletionTracker`
    requires no segment-map overhead.

    A Roman numeral written as an ordinal ("XIX. yüzyıl") is not an acronym in a language
    that writes ordinals that way, and is left as written. So is the currency code of an
    amount left as written ("US$1,500" in Spanish).

    Args:
        text: Input text possibly containing acronyms like API or HTTP.
        text_type: Text type of the text frame (unused).
        language: Language of the text. Acronyms are spaced out in every language.

    Returns:
        Text with acronyms letter-spaced (e.g. ``"API"`` → ``"A P I"``).

    Example::

        result = await normalize_acronyms("Use the API or HTTP endpoint", "*")
        # "Use the A P I or H T T P endpoint"
    """
    found = to_language(language)
    spoken = spoken_language(found) if found else None

    prices = unclear_prices(spoken, text) if spoken else []

    def space_out(match: re.Match) -> str:
        if any(start <= match.start() < end for start, end in prices):
            return match.group(0)
        if (
            spoken
            and spoken.roman_ordinals
            and is_period_ordinal(spoken, text, match.end())
            and set(match.group(0)) <= set("IVXLCDM")
            and roman_value(match.group(0)) is not None
        ):
            return match.group(0)
        return " ".join(match.group(0))

    return _ACRONYM_RE.sub(space_out, text)
