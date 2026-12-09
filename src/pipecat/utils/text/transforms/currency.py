#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Expand currency amounts into spoken form for TTS."""

import re

from num2words import num2words

from pipecat.frames.frames import TextType
from pipecat.utils.text.transforms._amount import GROUPED_DIGITS, minus_before, say_minus

# Maps currency symbol to (singular, plural, cents_singular, cents_plural)
_CURRENCY_MAP: dict[str, tuple[str, str, str | None, str | None]] = {
    "$": ("dollar", "dollars", "cent", "cents"),
    "€": ("euro", "euros", "cent", "cents"),
    "£": ("pound", "pounds", "penny", "pence"),
    "¥": ("yen", "yen", None, None),
    "₹": ("rupee", "rupees", "paisa", "paise"),
}

# Spoken form of a scale written after an amount, as a word ("$2.5 billion") or as an
# abbreviation directly after it ("$2.5bn"). Indian scales are always singular in
# speech, so "₹5 lakhs" reads "five lakh rupees".
_SCALES: dict[str, str] = {
    "thousand": "thousand",
    "k": "thousand",
    "million": "million",
    "m": "million",
    "mm": "million",
    "mn": "million",
    "billion": "billion",
    "b": "billion",
    "bn": "billion",
    "trillion": "trillion",
    "t": "trillion",
    "tn": "trillion",
    "lakh": "lakh",
    "lakhs": "lakh",
    "lac": "lakh",
    "lacs": "lakh",
    "crore": "crore",
    "crores": "crore",
    "l": "lakh",
    "cr": "crore",
}

_SCALE_WORD = r"(?:thousand|million|billion|trillion|lakhs?|lacs?|crores?)"

# Scale abbreviations written straight after an amount ("$2.5bn"). "MM" is finance
# shorthand for million and "L" for lakh ("₹5L").
_SCALE_ABBREVIATION = r"(?:k|mm|mn|m|bn|b|tn|t|cr|l)"

# Codes read as the currency they stand for, so "Rs 500" is rupees. "INR" is left out:
# it is also the International Normalized Ratio ("Patient INR 3.1 on warfarin"), and an
# unexpanded "INR 500" still reads fine as letters.
_CURRENCY_CODES: dict[str, str] = {
    "Rs": "₹",
}

# A currency is written as a symbol ("$5") or as a code ("Rs 5", "Rs. 5"). A code must
# start at a word boundary so it is not read inside a word ("cars 500"); a symbol needs
# no such guard because a code may sit right in front of it ("US$5"). The codes are
# matched case-sensitively ((?-i:...)) so "RS232 port" or "Audi RS3" is not read as
# rupees, and the trailing dot of "Rs." is allowed by the ``\.?`` suffix.
_CURRENCY_START = rf"(?:[€£¥₹\$]|(?<!\w)(?-i:{'|'.join(_CURRENCY_CODES)})\.?)"

# An amount may be followed by scale words ("$2.5 billion", "₹1.5 lakh crore") or an
# abbreviation ("$2.5bn"), which multiply the whole amount, so the fraction is part
# of the number rather than a subunit. The amount must end at a word boundary, so an
# unrecognised suffix ("$1.5x") is left alone instead of being read as cents.
# The whole amount accepts Indian lakh/crore grouping ("₹1,00,000") as well as
# thousands grouping ("$1,000,000"), and may be left out before a fraction ("$.99");
# the lookbehind after the fraction keeps a bare symbol from matching.
_CURRENCY_RE = re.compile(
    rf"({_CURRENCY_START})\s*({GROUPED_DIGITS}|(?=\.\d))(?!\d)"
    r"(?:\.(\d+))?(?<=\d)(?!\.\d)"
    rf"(?:\s+({_SCALE_WORD}(?:\s+{_SCALE_WORD})*)\b|({_SCALE_ABBREVIATION})\b)?(?!\w)",
    re.IGNORECASE,
)

# An amount followed by a dash (unspaced, or with a space on both sides) and another
# amount is a range. A dash before the second amount's symbol with a space only on
# its left ("$10 -$5") is a minus sign instead.
_CURRENCY_RANGE_RE = re.compile(
    rf"({_CURRENCY_RE.pattern})(?:[-–]|\s[-–]\s)(?={_CURRENCY_START}\s*\d)",
    re.IGNORECASE,
)

# A range may write the symbol only once, and a scale only on its last amount ("$10-20",
# "$20-30 million"). Only an unspaced dash counts here, since "$50 - 2 nights" is not a
# range, and the second number must not be part of a percentage, a word or a longer
# dashed number ("$10-20%", "$50-3-day pass"). The scale is possessive, so a word joined
# to it ("$3-4 million-a-year") rejects the range instead of leaving the scale out.
_SHARED_SYMBOL_RANGE_RE = re.compile(
    rf"({_CURRENCY_RE.pattern})[-–](\d[\d,]*(?:\.\d+)?)"
    rf"(\s+{_SCALE_WORD}(?:\s+{_SCALE_WORD})*\b|{_SCALE_ABBREVIATION}\b)?+"
    r"(?![\w%]|[.,/:]\d|[-–]\w|\s*%)",
    re.IGNORECASE,
)

_NEGATIVE_CURRENCY_RE = minus_before(rf"{_CURRENCY_START}\s*\.?\d")

# A currency symbol or code and the number written after it ("$5", "Rs 1,00,000",
# "$.99"). expand_units leaves these numbers alone, so a suffix the currency step
# does not read ("$5cm") is not read as a unit either.
CURRENCY_AMOUNT_RE = re.compile(
    rf"{_CURRENCY_START}\s*(?:{GROUPED_DIGITS}|(?=\.\d))(?:\.\d+)?", re.IGNORECASE
)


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
    # A code stands for a symbol: "Rs 500" is read like "₹500".
    code: str = match.group(1)
    symbol = _CURRENCY_CODES.get(code.rstrip("."), code)
    # An amount without a leading zero ("$.99") has no whole part.
    whole_str = match.group(2).replace(",", "") or "0"
    frac_str = match.group(3)

    currency = _CURRENCY_MAP.get(symbol, ("unit", "units", "cent", "cents"))
    singular, plural, c_singular, c_plural = currency

    whole = int(whole_str)

    scale: str | None = match.group(4) or match.group(5)
    if scale:
        # "$2.5 billion" and "$2.5bn" read "two point five billion dollars": the fraction
        # belongs to the scaled number, and the unit is always plural. IGNORECASE also
        # matches look-alike letters ("thouſand"), which are read as written.
        spoken = " ".join(_SCALES.get(word, word) for word in scale.lower().split())
        return f"{_spell_decimal(whole, frac_str or '')} {spoken} {plural}"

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


def _repeat_symbol(match: re.Match) -> str:
    """Write a range with one symbol ("$10-20") in full ("$10 to $20")."""
    first, symbol, whole, fraction = match.group(1, 2, 3, 4)
    second, second_scale = match.group(7), match.group(8) or ""
    if not (match.group(5) or match.group(6)):
        # A range goes up: in "$99-12 month plan" the second number is not a price.
        low = float(f"{whole.replace(',', '') or '0'}.{fraction or '0'}")
        if float(second.replace(",", "")) <= low:
            return match.group(0)
        first += second_scale
    elif not second_scale:
        return match.group(0)
    return f"{first} to {symbol}{second}{second_scale}"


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
    text = _SHARED_SYMBOL_RANGE_RE.sub(_repeat_symbol, text)
    text = _CURRENCY_RANGE_RE.sub(lambda m: f"{m.group(1)} to ", text)
    text = say_minus(_NEGATIVE_CURRENCY_RE, text)
    return _CURRENCY_RE.sub(_keep_code_apart, text)
