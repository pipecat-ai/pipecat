#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Normalize acronyms so TTS pronounces each letter individually."""

import re

from pipecat.frames.frames import TextType
from pipecat.transcriptions.language import Language
from pipecat.utils.text.transforms._matches import is_period_ordinal, unread_prices
from pipecat.utils.text.transforms.languages import spoken_language
from pipecat.utils.text.transforms.ordinals import roman_value
from pipecat.utils.text.transforms.text_transform import to_language

# Two or more consecutive uppercase letters not immediately followed by a lowercase
# letter (to avoid splitting CamelCase words like "iPhone" or "McDonalds").
_ACRONYM_RE = re.compile(r"\b[A-Z]{2,}(?![a-z])\b")


def _is_roman_numeral(word: str, is_ordinal: bool) -> bool:
    """Whether a word in capitals is a Roman numeral, not an acronym or the size "XL"."""
    # C, D and M spell acronyms more often ("CD", "MD"), so a numeral with one of them is
    # recognized only as an ordinal.
    if not is_ordinal and (word == "XL" or not set(word).isdisjoint("CDM")):
        return False
    return set(word) <= set("IVXLCDM") and roman_value(word) is not None


async def normalize_acronyms(
    text: str, text_type: str | TextType, language: Language | str | None = None
) -> str:
    """Insert spaces between letters of uppercase acronyms.

    This transformer is alphanumeric-preserving: the same letters are kept,
    only spaces are added between them, so the :class:`WordCompletionTracker`
    requires no segment-map overhead.

    A Roman numeral ("World War II") is left as written for the TTS service to read. One
    with a C, D or M is more often an acronym ("CD"), and "XL" is a size, so those are left
    only as ordinals ("CXX. yıl"), in a language that writes ordinals that way. The currency
    code of an amount left as written ("US$1,500" in Spanish) is left too.

    Args:
        text: Input text possibly containing acronyms like API or HTTP.
        text_type: Text type of the text frame (unused).
        language: Language of the text. Acronyms are spaced out in every language.

    Returns:
        Text with acronyms letter-spaced (e.g. ``"API"`` → ``"A P I"``).

    Example::

        result = await normalize_acronyms("Use the API or HTTP endpoint", "*")
        # "Use the A P I or H T T P endpoint"

        result = await normalize_acronyms("A DVD about World War II", "*")
        # "A D V D about World War II"
    """
    found = to_language(language)
    spoken = spoken_language(found) if found else None

    prices = unread_prices(spoken, text) if spoken else []

    def space_out(match: re.Match) -> str:
        word = match.group(0)
        if any(start <= match.start() < end for start, end in prices):
            return word
        is_ordinal = (
            spoken is not None
            and spoken.roman_ordinals
            and is_period_ordinal(spoken, text, match.end())
        )
        return word if _is_roman_numeral(word, is_ordinal) else " ".join(word)

    return _ACRONYM_RE.sub(space_out, text)
