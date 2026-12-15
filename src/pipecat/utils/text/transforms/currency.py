#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Expand currency amounts into spoken form for TTS."""

import re
from dataclasses import dataclass
from functools import cache

from pipecat.frames.frames import TextType
from pipecat.transcriptions.language import Language
from pipecat.utils.text.transforms._amount import alternation, minus_before, say_minus
from pipecat.utils.text.transforms.languages import CURRENCY, number_language
from pipecat.utils.text.transforms.languages.base import CurrencyLanguage, NumberLanguage
from pipecat.utils.text.transforms.text_transform import transform_entry


@dataclass(frozen=True)
class _CurrencyPatterns:
    amount: re.Pattern[str]
    range: re.Pattern[str]
    shared_symbol_range: re.Pattern[str]
    negative: re.Pattern[str]
    amount_after: re.Pattern[str] | None
    range_after: re.Pattern[str] | None
    negative_after: re.Pattern[str] | None


@cache
def _patterns(currency: CurrencyLanguage, numbers: NumberLanguage) -> _CurrencyPatterns:
    """Build the patterns for amounts written the way *currency* and *numbers* write them."""
    d, g = re.escape(numbers.decimal), re.escape(numbers.group)
    # A dot next to an amount continues it in every language, and so does the
    # language's decimal separator.
    joined = re.escape("".join(dict.fromkeys("." + numbers.decimal)))
    symbols = [s for s in currency.currencies if s not in currency.codes]
    scale_word = rf"(?:{alternation(currency.scale_words)})"
    abbreviations = alternation(currency.scale_abbreviations)

    # A currency is written as a symbol ("$5") or as a code ("Rs 5", "Rs. 5"). A code
    # must start at a word boundary so it is not read inside a word ("cars 500"); a
    # symbol needs no such guard because a code may sit right in front of it ("US$5").
    # The codes are matched case-sensitively ((?-i:...)) so "RS232 port" or "Audi RS3"
    # is not read as rupees, and the trailing dot of "Rs." is allowed by the ``\.?``
    # suffix.
    start = rf"(?:[{''.join(re.escape(s) for s in symbols)}]"
    if currency.codes:
        start += rf"|(?<!\w)(?-i:{alternation(currency.codes)})\.?"
    start += ")"

    # An amount may be followed by scale words ("$2.5 billion", "₹1.5 lakh crore") or
    # an abbreviation ("$2.5bn"), which multiply the whole amount, so the fraction is
    # part of the number rather than a subunit. The amount must end at a word
    # boundary, so an unrecognised suffix ("$1.5x") is left alone instead of being
    # read as cents. The whole amount accepts the language's grouping ("$1,000,000",
    # and in English also lakh/crore grouping, "₹1,00,000"), and may be left out
    # before a fraction ("$.99"); the lookbehind after the fraction keeps a bare
    # symbol from matching.
    scale = rf"\s+({scale_word}(?:\s+{scale_word})*)\b"
    abbreviation = rf"|({abbreviations})\b" if abbreviations else "|()(?!)"
    amount = re.compile(
        rf"({start})\s*({numbers.grouped_digits}|(?={d}\d))(?!\d)"
        rf"(?:{d}(\d+))?(?<=\d)(?![{joined}]\d)"
        rf"(?:{scale}{abbreviation})?(?!\w)",
        re.IGNORECASE,
    )

    # An amount followed by a dash (unspaced, or with a space on both sides) and
    # another amount is a range. A dash before the second amount's symbol with a
    # space only on its left ("$10 -$5") is a minus sign instead.
    range_ = re.compile(
        rf"({amount.pattern})(?:[-–]|\s[-–]\s)(?={start}\s*\d)",
        re.IGNORECASE,
    )

    # A range may write the symbol only once, and a scale only on its last amount
    # ("$10-20", "$20-30 million"). Only an unspaced dash counts here, since "$50 - 2
    # nights" is not a range, and the second number must not be part of a percentage,
    # a word or a longer dashed number ("$10-20%", "$50-3-day pass"). The scale is
    # possessive, so a word joined to it ("$3-4 million-a-year") rejects the range
    # instead of leaving the scale out.
    second_scale = rf"\s+{scale_word}(?:\s+{scale_word})*\b"
    if abbreviations:
        second_scale += rf"|(?:{abbreviations})\b"
    shared_symbol_range = re.compile(
        rf"({amount.pattern})[-–](\d[\d{g}]*(?:{d}\d+)?)"
        rf"({second_scale})?+"
        r"(?![\w%]|[.,/:]\d|[-–]\w|\s*%)",
        re.IGNORECASE,
    )

    negative = minus_before(rf"{start}\s*{d}?\d")

    if not currency.symbol_after:
        return _CurrencyPatterns(amount, range_, shared_symbol_range, negative, None, None, None)

    # An amount written before its symbol ("42,50 €", "42,50€"). It must start a
    # number, so no part of a longer number or a dotted sequence is read.
    after = rf"(?:[{''.join(re.escape(s) for s in symbols)}])"
    number = rf"\d[\d{g}]*(?:{d}\d+)?"
    amount_after = re.compile(
        rf"(?<![\w.,])({numbers.grouped_digits}|(?={d}\d))(?!\d)"
        rf"(?:{d}(\d+))?(?<=\d)(?![.,]\d)\s?({after})"
    )
    # A range of them writes the symbol once, after the second amount ("10-20 €"):
    # the dash becomes the language's "to". The symbol is captured, so the first
    # number can agree with the currency.
    range_after = re.compile(rf"(?<![\w.,\-–])({number})(?:[-–]|\s[-–]\s)(?={number}\s?({after}))")
    negative_after = minus_before(rf"{number}\s?{after}")
    return _CurrencyPatterns(
        amount, range_, shared_symbol_range, negative, amount_after, range_after, negative_after
    )


def _say_amount(
    currency: CurrencyLanguage,
    numbers: NumberLanguage,
    written: str,
    whole_str: str,
    frac_str: str | None,
    scale: str | None = None,
) -> str:
    """Say an amount of the currency *written* ("$" or "Rs.") is."""
    # A code stands for its currency, with or without its dot: "Rs. 500" is rupees.
    unit = currency.currencies[
        written.rstrip(".") if written not in currency.currencies else written
    ]
    # An amount without a leading zero ("$.99") has no whole part.
    whole = int(whole_str.replace(numbers.group, "") or "0")

    if scale:
        # "$2.5 billion" and "$2.5bn" read "two point five billion dollars": the
        # fraction belongs to the scaled number, and the unit is always plural.
        # IGNORECASE also matches look-alike letters ("thouſand"), which are read as
        # written.
        scales = {**currency.scale_words, **currency.scale_abbreviations}
        words = [scales.get(word, word) for word in scale.lower().split()]
        fraction = (frac_str or "").rstrip("0")
        if whole == 1 and not fraction:
            # A range writes its scale once and shares it ("$1-2 millones"), so an
            # amount of one may carry a plural scale.
            words[0] = currency.singular_scales.get(words[0], words[0])
            if words[0] in currency.scales_without_one:
                return numbers.with_noun(" ".join(words), unit.plural)
        spoken = " ".join(words)
        if fraction:
            number = numbers.spell_decimal(whole, fraction)
        else:
            # The number agrees with the unit, unless a large scale comes between
            # them ("doscientas mil libras", but "doscientos millones de libras").
            masculine = spoken.rpartition(" ")[2] in numbers.large_scales
            number = numbers.count(whole, unit.feminine and not masculine)
        return numbers.with_noun(f"{number} {spoken}", unit.plural)

    result = numbers.with_noun(
        numbers.count(whole, unit.feminine), unit.singular if whole == 1 else unit.plural
    )

    if frac_str and unit.cent_singular and unit.cent_plural:
        cents = int(frac_str[:2].ljust(2, "0"))
        if cents > 0:
            spoken_cents = numbers.count(cents, False)
            cent = unit.cent_singular if cents == 1 else unit.cent_plural
            result += f" {currency.cents_joiner} {spoken_cents} {cent}"
        elif frac_str.strip("0"):
            # No whole cents but a non-zero fraction ("$0.0085"): "zero dollars" would
            # misstate the price, so read the amount as a decimal.
            fraction = frac_str.rstrip("0")
            return numbers.with_noun(numbers.spell_decimal(whole, fraction), unit.plural)

    return result


def _range_start(
    currency: CurrencyLanguage, numbers: NumberLanguage, number: str, written: str
) -> str:
    """Say the first number of a range written with its symbol after the second.

    A whole number agrees with the currency where the language makes it ("una a dos
    libras"); any other number is left for the TTS service, or expand_numbers, to read.
    """
    whole = number.replace(numbers.group, "")
    if not numbers.agrees_with_noun or not whole.isdigit():
        return number
    return numbers.spell_range_start(whole, currency.currencies[written].feminine)


def _repeat_symbol(match: re.Match, numbers: NumberLanguage) -> str:
    """Write a range with one symbol ("$10-20") in full ("$10 to $20")."""
    first, symbol, whole, fraction = match.group(1, 2, 3, 4)
    second, second_scale = match.group(7), match.group(8) or ""
    if not (match.group(5) or match.group(6)):
        # A range goes up: in "$99-12 month plan" the second number is not a price.
        low = float(f"{whole.replace(numbers.group, '') or '0'}.{fraction or '0'}")
        high = second.replace(numbers.group, "").replace(numbers.decimal, ".")
        if float(high) <= low:
            return match.group(0)
        first += second_scale
    elif not second_scale:
        return match.group(0)
    return f"{first} {numbers.to} {symbol}{second}{second_scale}"


def _keep_code_apart(match: re.Match, spoken: str) -> str:
    """Keep a currency code written directly before the symbol apart from *spoken*.

    ``US$5`` otherwise becomes ``USfive dollars``: the substitution replaces the
    symbol, so the code and the spoken amount end up glued together.
    """
    if match.start() and match.string[match.start() - 1].isalpha():
        return " " + spoken
    return spoken


async def expand_currency(
    text: str, text_type: str | TextType, language: Language | str | None = None
) -> str:
    """Expand currency amounts to their spoken form.

    Args:
        text: Input text possibly containing currency expressions.
        text_type: Text type of the text frame (unused).
        language: Language of the text. English and Spanish are supported, each
            read with its own separators; text in any other language is left
            unchanged. ``None`` (unknown) is read as English.

    Returns:
        Text with currency amounts replaced by spoken equivalents.

    Example::

        result = await expand_currency("Your balance is $42.50", "*")
        # "Your balance is forty-two dollars and fifty cents"

        result = await expand_currency("Cuesta 42,50 €", "*", Language.ES)
        # "Cuesta cuarenta y dos euros con cincuenta céntimos"
    """
    found = transform_entry("expand_currency", language, CURRENCY)
    if found is None:
        return text
    language, currency = found
    numbers = number_language(language)
    patterns = _patterns(currency, numbers)

    def say(match: re.Match) -> str:
        spoken = _say_amount(
            currency,
            numbers,
            match.group(1),
            match.group(2),
            match.group(3),
            match.group(4) or match.group(5),
        )
        return _keep_code_apart(match, spoken)

    text = patterns.shared_symbol_range.sub(lambda m: _repeat_symbol(m, numbers), text)
    text = patterns.range.sub(lambda m: f"{m.group(1)} {numbers.to} ", text)
    text = say_minus(patterns.negative, text, numbers.minus)
    text = patterns.amount.sub(say, text)
    if patterns.amount_after and patterns.range_after and patterns.negative_after:
        text = patterns.range_after.sub(
            lambda m: f"{_range_start(currency, numbers, m.group(1), m.group(2))} {numbers.to} ",
            text,
        )
        text = say_minus(patterns.negative_after, text, numbers.minus)
        text = patterns.amount_after.sub(
            lambda m: _say_amount(currency, numbers, m.group(3), m.group(1), m.group(2)), text
        )
    return text
