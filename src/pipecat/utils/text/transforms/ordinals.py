#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Expand ordinals into spoken form for TTS."""

import re
from functools import cache

from pipecat.frames.frames import TextType
from pipecat.transcriptions.language import Language
from pipecat.utils.text.transforms._amount import alternation, word_after
from pipecat.utils.text.transforms._matches import say_matches
from pipecat.utils.text.transforms.languages import (
    SpokenLanguage,
    TransformCategory,
    write_in_language,
)

_ROMAN_VALUES = {"I": 1, "V": 5, "X": 10, "L": 50, "C": 100, "D": 500, "M": 1000}
_ROMAN_NUMERALS = [
    (1000, "M"), (900, "CM"), (500, "D"), (400, "CD"), (100, "C"), (90, "XC"),
    (50, "L"), (40, "XL"), (10, "X"), (9, "IX"), (5, "V"), (4, "IV"), (1, "I"),
]  # fmt: skip


def roman_value(numeral: str) -> int | None:
    """The value of a Roman numeral, or ``None`` unless it is written the usual way."""
    value = 0
    for i, letter in enumerate(numeral):
        n = _ROMAN_VALUES[letter]
        following = _ROMAN_VALUES[numeral[i + 1]] if i + 1 < len(numeral) else 0
        value += -n if n < following else n
    written, rest = "", value
    for n, letters in _ROMAN_NUMERALS:
        count, rest = divmod(rest, n)
        written += letters * count
    return value if written == numeral else None


@cache
def _patterns(spoken: SpokenLanguage) -> tuple[re.Pattern[str], re.Pattern[str] | None]:
    """The patterns for an ordinal in digits and, if the language reads them, in Roman numerals."""
    # The number must stand alone, not end a longer number ("2.500") or a word, and
    # the mark must end the word ("3rd", not "3rds"; "3.", not "3.5").
    sep = re.escape("".join(dict.fromkeys(".," + spoken.other_separators)))
    digits = re.compile(rf"(?<![\w{sep}])(\d{{1,4}})({alternation(spoken.ordinal_marks)})(?!\w)")
    if not spoken.roman_ordinals or "." not in spoken.ordinal_marks:
        return digits, None
    return digits, re.compile(r"(?<![\w.,])([IVXLCDM]{1,7})\.(?!\w)")


def _write_ordinals(spoken: SpokenLanguage, text: str) -> str:
    digits, roman = _patterns(spoken)

    def say(match: re.Match, n: int | None, mark: str) -> str:
        if n is None:
            return match.group(0)
        before_noun = spoken.precedes_noun(word_after(match.string, match.end()))
        return spoken.say_ordinal(n, spoken.ordinal_marks[mark], before_noun)

    text = say_matches(
        digits, lambda m: say(m, int(m[1]), m[2]), text, spoken, TransformCategory.ORDINALS
    )
    if roman:
        text = say_matches(
            roman,
            lambda m: say(m, roman_value(m[1]), "."),
            text,
            spoken,
            TransformCategory.ORDINALS,
        )
    return text


async def expand_ordinals(
    text: str, text_type: str | TextType, language: Language | str | None = None
) -> str:
    """Expand ordinals to their spoken form.

    An ordinal is a number followed by a mark the language writes it with:
    ``"3rd"`` in English, ``"3.º"`` or ``"3.ª"`` in Spanish, ``"3."`` in a language
    that writes ordinals with a period.
    By default, a mark that ends in a period makes an ordinal only before a lowercase
    word, so a number that ends a sentence is left as written; a language can change
    when a mark makes an ordinal with
    :meth:`~pipecat.utils.text.transforms.languages.SpokenLanguage.is_sure`.

    Args:
        text: Input text possibly containing ordinals.
        text_type: Text type of the text frame (unused).
        language: Language of the text. English, Spanish, Turkish and any language
            registered with
            :func:`~pipecat.utils.text.transforms.languages.register_language` that
            writes ordinals are supported; text in any other language is left
            unchanged. ``None`` (unknown) is read as English.

    Returns:
        Text with ordinals replaced by spoken equivalents.

    Example::

        result = await expand_ordinals("She finished 3rd", "*")
        # "She finished third"

        result = await expand_ordinals("Vive en el 1.º piso", "*", Language.ES)
        # "Vive en el primer piso"
    """
    return await write_in_language(TransformCategory.ORDINALS, text, language, _write_ordinals)
