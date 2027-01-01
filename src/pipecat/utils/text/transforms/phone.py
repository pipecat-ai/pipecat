#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Expand phone numbers into space-separated digit sequences for TTS."""

import re
from functools import lru_cache

from pipecat.frames.frames import TextType
from pipecat.transcriptions.language import Language
from pipecat.utils.text.transforms._amount import alternation, word_after
from pipecat.utils.text.transforms.languages import (
    CURRENCY_SYMBOLS,
    SpokenLanguage,
    registered_languages,
    spoken_language,
)
from pipecat.utils.text.transforms.text_transform import to_language

# Matches common phone formats: (123) 456-7890, 123-456-7890, 123.456.7890,
# +1 800 555 1234, etc.
_PHONE_RE = re.compile(
    r"(?<!\d)"  # not preceded by a digit (no partial match inside a longer number)
    r"(?<!\d\.)"  # not the fraction of a decimal ("3.1415926535")
    rf"(?<![{re.escape(''.join(CURRENCY_SYMBOLS))}])"  # not a currency amount ("$2500000000")
    r"(\+?1[\s.\-]?)?"  # optional country code
    r"(\(?\d{3}\)?[\s.\-]?)"  # area code
    r"(\d{3}[\s.\-]?)"  # exchange
    r"(\d{4})"  # subscriber
    r"(?!\d)"  # not followed by a digit
)


@lru_cache(maxsize=1)
def _currency_suffix(languages: tuple[type[SpokenLanguage], ...]) -> re.Pattern[str]:
    """Match currency markers that can follow an amount in a registered language."""
    codes = {code for lang in languages if lang.symbol_after for code in lang.currency_codes}
    symbols = alternation(CURRENCY_SYMBOLS)
    return re.compile(
        r"(?:[.,]\d{1,2})?\s?"
        rf"(?P<marker>{symbols}|(?:{alternation(codes)})(?!\w))"
        r"(?![.,]?\d)"  # A price like "$20" or "$.50" starts at the symbol.
    )


_SPACED_NUMBER = re.compile(r"\s+[.,]?\d")


def _is_amount(match: re.Match, language: Language | str | None) -> bool:
    suffix = _currency_suffix(registered_languages()).match(match.string, match.end())
    if not suffix:
        return False
    marker = suffix["marker"]
    spoken = spoken_language(to_language(language) or Language.EN)
    # In "12 € 3 meses" the euro belongs to 12, but in English "$ 20" starts a price.
    if _SPACED_NUMBER.match(match.string, suffix.end()):
        return bool(
            spoken
            and spoken.symbol_after
            and (marker in spoken.currency_symbols or marker in spoken.currency_codes)
        )
    # TRY can start an English instruction after a phone number ("TRY AGAIN").
    if marker == "TRY" and word_after(match.string, suffix.end()):
        return spoken is not None and marker in spoken.currency_codes
    return True


async def expand_phone_numbers(
    text: str, text_type: str | TextType, language: Language | str | None = None
) -> str:
    """Space out phone number digits so TTS reads them individually.

    This transformer is alphanumeric-preserving: digits are kept, only separators
    change to spaces, so the :class:`WordCompletionTracker` requires no segment-map
    overhead.

    Args:
        text: Input text possibly containing phone numbers.
        text_type: Text type of the text frame (unused).
        language: Language of the text, used to disambiguate currency codes.

    Returns:
        Text with phone numbers replaced by space-separated digit sequences.

    Example::

        result = await expand_phone_numbers("Call 123-456-7890 now", "*")
        # "Call 1 2 3 4 5 6 7 8 9 0 now"
    """

    def _space_digits(match: re.Match) -> str:
        number = match.group(0)
        if number.isdigit() and _is_amount(match, language):
            return number
        return " ".join(re.sub(r"\D", "", number))

    return _PHONE_RE.sub(_space_digits, text)
