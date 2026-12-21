#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Expand phone numbers into space-separated digit sequences for TTS."""

import re

from pipecat.frames.frames import TextType

# Matches common phone formats: (123) 456-7890, 123-456-7890, 123.456.7890,
# +1 800 555 1234, etc.
_PHONE_RE = re.compile(
    r"(?<!\w)"  # not preceded by a word character (digit, letter, or underscore)
    r"(?<!\d\.)"  # not the fraction of a decimal ("3.1415926535")
    r"(?<![$€£¥₹])"  # not a currency amount ("$2500000000")
    r"(\+?1[\s.\-]?)?"  # optional country code
    r"((?:\(\d{3}\)|\d{3})[\s.\-]?)"  # area code (balanced parentheses or bare digits)
    r"(\d{3}[\s.\-]?)"  # exchange
    r"(\d{4})"  # subscriber
    r"(?!\w)"  # not followed by a word character (digit, letter, or unit suffix)
    r"(?!\.\d)"  # not the integer part of a decimal ("1234567890.5")
)


def _space_digits(match: re.Match) -> str:
    digits = re.sub(r"\D", "", match.group(0))
    return " ".join(digits)


async def expand_phone_numbers(text: str, text_type: str | TextType) -> str:
    """Space out phone number digits so TTS reads them individually.

    This transformer is alphanumeric-preserving: digits are kept, only separators
    change to spaces, so the :class:`WordCompletionTracker` requires no segment-map
    overhead.

    Args:
        text: Input text possibly containing phone numbers.
        text_type: Text type of the text frame (unused).

    Returns:
        Text with phone numbers replaced by space-separated digit sequences.

    Example::

        result = await expand_phone_numbers("Call 123-456-7890 now", "*")
        # "Call 1 2 3 4 5 6 7 8 9 0 now"
    """
    return _PHONE_RE.sub(_space_digits, text)
