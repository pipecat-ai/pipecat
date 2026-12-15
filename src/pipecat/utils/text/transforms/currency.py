#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Expand currency amounts into spoken form for TTS."""

import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from functools import cache

from pipecat.frames.frames import TextType
from pipecat.transcriptions.language import Language
from pipecat.utils.text.transforms._amount import minus_before, say_minus
from pipecat.utils.text.transforms._numbers_language import NumberLanguage, number_language
from pipecat.utils.text.transforms.text_transform import language_entry, transform_language


@dataclass(frozen=True)
class _Currency:
    """A currency's name and its subunit's, in one language.

    Parameters:
        singular: The name of one unit ("dollar").
        plural: The name of several units ("dollars").
        cent_singular: The name of one subunit ("cent"), or ``None`` when the
            currency has none spoken.
        cent_plural: The name of several subunits ("cents").
        feminine: Whether the name is feminine, where the language makes a number
            agree with it ("una libra").
    """

    singular: str
    plural: str
    cent_singular: str | None = None
    cent_plural: str | None = None
    feminine: bool = False


# Compared by identity, so the patterns built for each table can be cached.
@dataclass(frozen=True, eq=False)
class _CurrencyLanguage:
    """How one language writes currency amounts, and the words it says them with.

    Parameters:
        currencies: Each currency, by the symbol or code it is written with.
        codes: The keys of *currencies* that are codes rather than symbols. A code
            starts at a word boundary, is matched case-sensitively and may end
            with a dot ("Rs. 500").
        scale_words: Scale words written after an amount ("$2.5 billion"), lowercase,
            with how each is said.
        scale_abbreviations: Scale abbreviations written directly after an amount
            ("$2.5bn"), lowercase, with how each is said.
        cents_joiner: The word between the units and the subunits ("and").
        symbol_after: Whether an amount may also be written before its symbol
            ("42,50 €").
    """

    currencies: Mapping[str, _Currency]
    codes: frozenset[str]
    scale_words: Mapping[str, str]
    scale_abbreviations: Mapping[str, str] = field(default_factory=dict)
    cents_joiner: str = "and"
    symbol_after: bool = False


_ENGLISH = _CurrencyLanguage(
    currencies={
        "$": _Currency("dollar", "dollars", "cent", "cents"),
        "€": _Currency("euro", "euros", "cent", "cents"),
        "£": _Currency("pound", "pounds", "penny", "pence"),
        "¥": _Currency("yen", "yen"),
        "₹": _Currency("rupee", "rupees", "paisa", "paise"),
        # Codes read as the currency they stand for, so "Rs 500" is rupees. "INR" is
        # left out: it is also the International Normalized Ratio ("Patient INR 3.1
        # on warfarin"), and an unexpanded "INR 500" still reads fine as letters.
        "Rs": _Currency("rupee", "rupees", "paisa", "paise"),
    },
    codes=frozenset({"Rs"}),
    # Indian scales are always singular in speech, so "₹5 lakhs" reads "five lakh
    # rupees".
    scale_words={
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
    },
    scale_abbreviations={
        "k": "thousand",
        "m": "million",
        "mn": "million",
        "b": "billion",
        "bn": "billion",
        "t": "trillion",
        "tn": "trillion",
        "cr": "crore",
    },
)

_SPANISH_CURRENCIES = {
    "$": _Currency("dólar", "dólares", "centavo", "centavos"),
    "US$": _Currency("dólar", "dólares", "centavo", "centavos"),
    "MX$": _Currency("peso", "pesos", "centavo", "centavos"),
    "€": _Currency("euro", "euros", "céntimo", "céntimos"),
    "£": _Currency("libra", "libras", "penique", "peniques", feminine=True),
    "¥": _Currency("yen", "yenes"),
    "₹": _Currency("rupia", "rupias", "paisa", "paisas", feminine=True),
}

_SPANISH_SCALE_WORDS = {
    "mil": "mil",
    "millón": "millón",
    "millon": "millón",
    "millones": "millones",
    "billón": "billón",
    "billon": "billón",
    "billones": "billones",
}

_SPANISH = _CurrencyLanguage(
    currencies=_SPANISH_CURRENCIES,
    codes=frozenset({"US$", "MX$"}),
    scale_words=_SPANISH_SCALE_WORDS,
    cents_joiner="con",
    symbol_after=True,
)

# Where "$" is the peso rather than the dollar, and "US$" is the dollar.
_SPANISH_PESO = _CurrencyLanguage(
    currencies={**_SPANISH_CURRENCIES, "$": _SPANISH_CURRENCIES["MX$"]},
    codes=_SPANISH.codes,
    scale_words=_SPANISH_SCALE_WORDS,
    cents_joiner="con",
    symbol_after=True,
)

# The languages this transform writes; text in any other language is left unchanged.
# Spanish writes the symbol before the amount ("$42.50") or after it ("42,50 €").
_LANGUAGES: dict[Language, _CurrencyLanguage] = {
    Language.EN: _ENGLISH,
    Language.ES: _SPANISH,
    Language.ES_MX: _SPANISH_PESO,
    Language.ES_AR: _SPANISH_PESO,
    Language.ES_CL: _SPANISH_PESO,
    Language.ES_CO: _SPANISH_PESO,
    Language.ES_UY: _SPANISH_PESO,
}


def _alternation(words) -> str:
    """Join words into a regex alternation, longest first so prefixes don't win."""
    return "|".join(re.escape(w) for w in sorted(words, key=len, reverse=True))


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
def _patterns(currency: _CurrencyLanguage, numbers: NumberLanguage) -> _CurrencyPatterns:
    """Build the patterns for amounts written the way *currency* and *numbers* write them."""
    d, g = re.escape(numbers.decimal), re.escape(numbers.group)
    # A dot next to an amount continues it in every language, and so does the
    # language's decimal separator.
    joined = re.escape("".join(dict.fromkeys("." + numbers.decimal)))
    symbols = [s for s in currency.currencies if s not in currency.codes]
    scale_word = rf"(?:{_alternation(currency.scale_words)})"
    abbreviations = _alternation(currency.scale_abbreviations)

    # A currency is written as a symbol ("$5") or as a code ("Rs 5", "Rs. 5"). A code
    # must start at a word boundary so it is not read inside a word ("cars 500"); a
    # symbol needs no such guard because a code may sit right in front of it ("US$5").
    # The codes are matched case-sensitively ((?-i:...)) so "RS232 port" or "Audi RS3"
    # is not read as rupees, and the trailing dot of "Rs." is allowed by the ``\.?``
    # suffix.
    start = rf"(?:[{''.join(re.escape(s) for s in symbols)}]"
    if currency.codes:
        start += rf"|(?<!\w)(?-i:{_alternation(currency.codes)})\.?"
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
    # the dash becomes the language's "to".
    range_after = re.compile(rf"(?<![\w.,\-–])({number})(?:[-–]|\s[-–]\s)(?={number}\s?{after})")
    negative_after = minus_before(rf"{number}\s?{after}")
    return _CurrencyPatterns(
        amount, range_, shared_symbol_range, negative, amount_after, range_after, negative_after
    )


def _say_amount(
    currency: _CurrencyLanguage,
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
        spoken = " ".join(scales.get(word, word) for word in scale.lower().split())
        fraction = (frac_str or "").rstrip("0")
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
    text: str, text_type: str | TextType, language: Language | None = None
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
    language = transform_language("expand_currency", language, _LANGUAGES)
    currency = language_entry(_LANGUAGES, language) if language else None
    if language is None or currency is None:
        return text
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
        text = patterns.range_after.sub(lambda m: f"{m.group(1)} {numbers.to} ", text)
        text = say_minus(patterns.negative_after, text, numbers.minus)
        text = patterns.amount_after.sub(
            lambda m: _say_amount(currency, numbers, m.group(3), m.group(1), m.group(2)), text
        )
    return text
