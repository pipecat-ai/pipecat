#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Expand phone numbers into space-separated digit sequences for TTS."""

import re

from pipecat.frames.frames import TextType

# A "+" followed by groups of digits: a candidate international number.
_INTERNATIONAL_RE = re.compile(r"(?<![\w+])\+[1-9]\d*(?:[\s.\-]\d+)*(?!\d)")

# Most digits in a fixed-line or mobile number after the country calling code,
# from libphonenumber, for the countries named by ``Language``. Knowing the
# limit keeps a number that follows ("24 hours") from being read as part of the
# phone number. Countries whose numbers can use nearly all 15 digits are left out.
_CALLING_CODES_BY_MAX_DIGITS = {
    8: (
        "45 47 65 216 257 356 370 371 372 374 386 389 502 503 504 505 506 507 509 591 598 "
        "852 961 965 968 973 974"
    ),
    9: (
        "27 32 33 34 36 40 41 46 48 51 56 61 66 93 94 212 213 218 233 240 250 251 252 254 "
        "255 256 261 351 354 355 359 375 380 385 387 420 421 593 595 855 886 962 963 966 "
        "967 971 994 995 996 998"
    ),
    10: (
        "1 7 20 30 44 52 53 57 58 60 63 64 81 82 84 90 91 92 95 98 234 353 358 856 880 964 976 977"
    ),
    11: "31 54 55 86 352",
    12: "39 62",
}
_MAX_NATIONAL_DIGITS = {
    code: digits for digits, codes in _CALLING_CODES_BY_MAX_DIGITS.items() for code in codes.split()
}

# A signed decimal ("+3.14159"), which is not a phone number.
_SIGNED_DECIMAL_RE = re.compile(r"\+\d+\.\d+")

# Toll-free and other service numbers that run longer than their country's limit,
# by the digits they start with, country code included: Australia, Singapore, India.
_LONG_SERVICE_PREFIXES = ("611300", "611800", "611900", "651800", "651900", "911800", "911860")

# Digit counts, country code included, for any "+" number. E.164 allows 15.
_MIN_INTERNATIONAL_DIGITS = 8
_MAX_INTERNATIONAL_DIGITS = 15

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


def _max_digits(digits: str) -> int:
    if digits.startswith(_LONG_SERVICE_PREFIXES):
        return _MAX_INTERNATIONAL_DIGITS
    # No calling code is the start of another, so at most one prefix matches.
    for length in (1, 2, 3):
        national = _MAX_NATIONAL_DIGITS.get(digits[:length])
        if national:
            return length + national
    return _MAX_INTERNATIONAL_DIGITS


def _space_international(match: re.Match) -> str:
    candidate = match.group(0)
    if _SIGNED_DECIMAL_RE.fullmatch(candidate):
        return candidate
    groups = list(re.finditer(r"\d+", candidate))
    limit = _max_digits("".join(group.group() for group in groups))

    # Take whole groups for as long as they fit in a number of that country.
    digits, end = "", 0
    for group in groups:
        if len(digits) + len(group.group()) > limit:
            break
        digits += group.group()
        end = group.end()

    if len(digits) < _MIN_INTERNATIONAL_DIGITS:
        return candidate
    return " ".join(digits) + candidate[end:]


async def expand_phone_numbers(text: str, text_type: str | TextType) -> str:
    """Space out phone number digits so TTS reads them individually.

    A number written with "+" and a country code is recognized however its digits
    are grouped by spaces, dots or hyphens ("+91 98765 43210"). Without the "+",
    only the North American layout is recognized.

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
    # International numbers go first: _PHONE_RE would match the last ten digits of
    # "+91 987 654 3210" and leave its country code behind.
    text = _INTERNATIONAL_RE.sub(_space_international, text)
    return _PHONE_RE.sub(_space_digits, text)
