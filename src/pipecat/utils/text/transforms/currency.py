#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Expand currency amounts into spoken form for TTS."""

import re

from num2words import num2words

from pipecat.frames.frames import TextType
from pipecat.utils.text.transforms._minus import minus_before, say_minus

# Maps currency symbol to (singular, plural, cents_singular, cents_plural)
_CURRENCY_MAP: dict[str, tuple[str, str, str | None, str | None]] = {
    "$": ("dollar", "dollars", "cent", "cents"),
    "€": ("euro", "euros", "cent", "cents"),
    "£": ("pound", "pounds", "penny", "pence"),
    "¥": ("yen", "yen", None, None),
    "₹": ("rupee", "rupees", "paisa", "paise"),
}

# Abbreviated scales written directly after an amount ("$5k", "$2.5m", "$1.5bn").
_SCALE_ABBREVIATIONS: dict[str, str] = {
    "k": "thousand",
    "m": "million",
    "mn": "million",
    "b": "billion",
    "bn": "billion",
    "t": "trillion",
    "tn": "trillion",
    "cr": "crore",
}

# Written scale word to spoken one. Indian scales are always singular in speech,
# so "₹5 lakhs" reads "five lakh rupees", never "five lakhs rupees".
_SCALE_WORDS: dict[str, str] = {
    "thousand": "thousand",
    "million": "million",
    "billion": "billion",
    "trillion": "trillion",
    "lakh": "lakh",
    "lakhs": "lakh",
    "lac": "lakh",
    "lacs": "lakh",
    "crore": "crore",
    "crores": "crore",
}

# An amount may be followed by a scale word ("$2.5 billion") or its abbreviation
# ("$2.5bn"), which multiplies the whole amount, so the fraction is part of the
# number rather than a subunit. The amount must end at a word boundary, so an
# unrecognised suffix ("$1.5x") is left alone instead of being read as cents.
# The whole amount accepts Indian lakh/crore grouping ("₹1,00,000") as well as
# thousands grouping ("$1,000,000").
_CURRENCY_RE = re.compile(
    r"([€£¥₹\$])\s*(\d{1,2}(?:,\d{2})+,\d{3}|\d{1,3}(?:,\d{3})*|\d+)(?!\d)(?:\.(\d+))?(?!\.\d)"
    r"(?:\s+(thousand|million|billion|trillion|lakh|lakhs|lac|lacs|crore|crores)\b"
    r"|(k|mn|m|bn|b|tn|t|cr)\b)?(?!\w)",
    re.IGNORECASE,
)

_NEGATIVE_CURRENCY_RE = minus_before(r"[€£¥₹\$]")


def _amount_to_words(n: float, singular: str, plural: str) -> str:
    words = num2words(n, lang="en")
    unit = singular if n == 1 else plural
    return f"{words} {unit}"


def _spell_decimal(whole: int, frac_str: str) -> str:
    """Spell *whole* and the digits of *frac_str* ("2", "50" is "two point five").

    Trailing zeros in *frac_str* are not read out.
    """
    number = num2words(whole, lang="en")
    fraction = frac_str.rstrip("0")
    if fraction:
        number += " point " + " ".join(num2words(int(d), lang="en") for d in fraction)
    return number


def _currency_match(match: re.Match) -> str:
    symbol = match.group(1)
    whole_str = match.group(2).replace(",", "")
    frac_str = match.group(3)

    currency = _CURRENCY_MAP.get(symbol, ("unit", "units", "cent", "cents"))
    singular, plural, c_singular, c_plural = currency

    whole = int(whole_str)

    scale = match.group(4)
    if not scale and match.group(5):
        scale = _SCALE_ABBREVIATIONS[match.group(5).lower()]
    if scale:
        # "$2.5 billion" and "$2.5bn" read "two point five billion dollars": the fraction
        # belongs to the scaled number, and the unit is always plural.
        return f"{_spell_decimal(whole, frac_str or '')} {_SCALE_WORDS[scale.lower()]} {plural}"

    result = _amount_to_words(whole, singular, plural)

    if frac_str and c_singular and c_plural:
        frac = int(frac_str[:2].ljust(2, "0"))
        if frac > 0:
            result += " and " + _amount_to_words(frac, c_singular, c_plural)
        elif frac_str.strip("0"):
            # No whole cents but a non-zero fraction ("$0.0085"): "zero dollars" would
            # misstate the price, so read the amount as a decimal.
            return f"{_spell_decimal(whole, frac_str)} {plural}"

    return result


def _keep_code_apart(match: re.Match) -> str:
    """Expand *match*, keeping a currency code written directly before the symbol separate.

    ``US$5`` otherwise becomes ``USfive dollars``: the substitution replaces the
    symbol, so the code and the spoken amount end up glued together.
    """
    spoken = _currency_match(match)
    if match.start() and match.string[match.start() - 1].isalpha():
        return " " + spoken
    return spoken


async def expand_currency(text: str, text_type: str | TextType) -> str:
    """Expand currency amounts to their spoken form.

    Args:
        text: Input text possibly containing currency expressions.
        text_type: Text type of the text frame (unused).

    Returns:
        Text with currency amounts replaced by spoken equivalents.

    Example::

        result = await expand_currency("Your balance is $42.50", "*")
        # "Your balance is forty-two dollars and fifty cents"
    """
    text = say_minus(_NEGATIVE_CURRENCY_RE, text)
    return _CURRENCY_RE.sub(_keep_code_apart, text)
