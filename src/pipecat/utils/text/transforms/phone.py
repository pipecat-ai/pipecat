#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Expand phone numbers into space-separated digit sequences for TTS."""

import re

from pipecat.frames.frames import TextType

# Indian numbers with a country code. Grouping varies (+91 98765 43210,
# +91-80-2345-6789), so this counts ten digits. Without the +91, "98765 43210"
# could be two separate numbers.
_INDIAN_PHONE_RE = re.compile(r"(?<!\w)\+91(?:[\s.\-]?\d){10}(?!\d)")

# Matches common phone formats: (123) 456-7890, 123-456-7890, 123.456.7890,
# +1 800 555 1234, etc.
_PHONE_RE = re.compile(
    r"(?<!\d)"  # not preceded by a digit (no partial match inside a longer number)
    r"(?<!\d\.)"  # not the fraction of a decimal ("3.1415926535")
    r"(?<![$€£¥₹])"  # not a currency amount ("$2500000000")
    r"(\+?1[\s.\-]?)?"  # optional country code
    r"(\(?\d{3}\)?[\s.\-]?)"  # area code
    r"(\d{3}[\s.\-]?)"  # exchange
    r"(\d{4})"  # subscriber
    r"(?!\d)"  # not followed by a digit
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
    # Runs first because _PHONE_RE matches "+91 987 654 3210" without its "+91".
    text = _INDIAN_PHONE_RE.sub(_space_digits, text)
    return _PHONE_RE.sub(_space_digits, text)
