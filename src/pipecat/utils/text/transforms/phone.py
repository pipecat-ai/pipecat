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
    r"(?<!\d)"  # not preceded by a digit (no partial match inside a longer number)
    r"(?<!\d\.)"  # not the fraction of a decimal ("3.1415926535")
    r"(\+?1[\s.\-]?)?"  # optional country code
    r"((?:\(\d{3}\)|\d{3})[\s.\-]?)"  # area code (parentheses must be paired)
    r"(\d{3}[\s.\-]?)"  # exchange
    r"(\d{4})"  # subscriber
    r"(?!\d)"  # not followed by a digit
)

# Currency symbol or code ahead of an amount ("$2500000000", "$ 2500000000",
# "Rs 2500000000", "Rs.2500000000", "$123456.7890", "$.1234567890").
_CURRENCY_PREFIX_RE = re.compile(r"(?:[$€£¥₹]|(?<!\w)Rs\.?)\s*\Z")


def _is_currency_amount(text: str, prefix: str) -> bool:
    if text.replace(".", "", 1).isdigit() and _CURRENCY_PREFIX_RE.search(prefix):
        return True
    return (
        text.isdigit()
        and prefix.endswith(".")
        and not prefix.endswith("..")
        and bool(_CURRENCY_PREFIX_RE.search(prefix[:-1]))
    )


def _space_digits(match: re.Match) -> str:
    text = match.group(0)
    if _is_currency_amount(text, match.string[: match.start()]):
        return text
    digits = re.sub(r"\D", "", text)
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
