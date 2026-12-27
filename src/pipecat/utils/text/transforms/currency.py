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
from pipecat.utils.text.transforms._amount import (
    NOT_AFTER_SPACE_GROUP,
    NOT_BEFORE_SPACE_GROUP,
    SPACES,
    alternation,
    minus_before,
    say_minus,
    ungroup,
    word_after,
)
from pipecat.utils.text.transforms._matches import (
    is_sure_at,
    may_be_thousands,
    number_separators,
    say_matches,
)
from pipecat.utils.text.transforms.languages import (
    Currency,
    CurrencyName,
    Noun,
    PluralCategory,
    SpokenLanguage,
    TransformCategory,
    write_in_language,
)

# The currencies written "$". A name after the amount says which it is ("$20 dólares" in
# Mexico, where "$" alone is the peso).
_DOLLAR_SIGN = "$"
_DOLLAR_SIGN_CURRENCIES = frozenset({Currency.DOLLAR, Currency.PESO})

# The word between two amounts ("$10 y $20").
_ONE_WORD = re.compile(r"\s+([^\W\d_]+)\s+")

# Where a phrase ends, so no noun follows: closing punctuation, or the end of the line.
_PHRASE_END = re.compile(r"[.,;:!?)\]…/”\"]|\s*(?:\n|\Z)")


@dataclass(frozen=True)
class _CurrencyPatterns:
    amount: re.Pattern[str]
    amount_named: re.Pattern[str]
    range: re.Pattern[str]
    shared_symbol_range: re.Pattern[str]
    shared_scale_range: re.Pattern[str]
    negative: re.Pattern[str]
    amount_after: re.Pattern[str] | None
    range_after: re.Pattern[str] | None
    negative_after: re.Pattern[str] | None


@cache
def _names(spoken: SpokenLanguage) -> dict[str, Currency]:
    """The currency each name written after an amount is, by the name in lowercase.

    A name is a noun's form ("pesos") or a code without a symbol ("USD").
    """
    named = spoken.currency_names
    symbols = tuple(spoken.currency_symbols)
    nouns = {form.lower(): c for c, n in named.items() for form in (n.unit.one, n.unit.other)}
    codes = {
        code.lower(): c
        for code, c in spoken.currency_codes.items()
        if c in named and not code.endswith(symbols)
    }
    return {**nouns, **codes}


def _name_after(spoken: SpokenLanguage) -> str:
    """Regex for the currency's name written again after an amount ("$500 pesos").

    A code right before a number belongs to that number ("$5 USD 10").
    """
    names = _names(spoken)
    codes = [code for code in spoken.currency_codes if code.lower() in names]
    nouns = names.keys() - {code.lower() for code in codes}
    linker = rf"(?:{re.escape(spoken.currency_linker)}{SPACES}+)?" if spoken.currency_linker else ""
    name = rf"{alternation(nouns)}|(?-i:{alternation(codes)})(?!\s*\d)"
    return rf"(?P<named>{SPACES}+{linker}(?P<name>{name})(?!\w))?"


def _not_a_suffix(spoken: SpokenLanguage) -> str:
    """Regex guard before a symbol or code: it isn't written after an amount.

    In a language that writes the symbol after the amount, the symbol in "12 € 3 meses"
    belongs to the 12. One after a space is a prefix only when it touches the next
    number ("Plan 1 $20").
    """
    if not spoken.symbol_after:
        return ""
    # A symbol that ends a code is read with the code's letters before it ("US$").
    symbols = tuple(spoken.currency_symbols)
    codes = {c[:-1] for c in spoken.currency_codes if c.endswith(symbols)}
    starts = ["", *(re.escape(c) for c in sorted(codes))]
    ends = [r"\d", *(rf"\b{re.escape(w)}" for w in spoken.scale_words)]
    touching = "".join(rf"(?<!\d{start})" for start in starts)
    spaced = "|".join(rf"(?<={end}\s{start})" for end in ends for start in starts)
    written = alternation([*spoken.currency_symbols, *spoken.currency_codes])
    return rf"{touching}(?!(?:{spaced})(?:{written})\s)"


@cache
def _patterns(spoken: SpokenLanguage) -> _CurrencyPatterns:
    """Build the patterns for amounts written the way *spoken* writes them."""
    d, g = re.escape(spoken.decimal), re.escape(spoken.group)
    joined = re.escape(number_separators(spoken))
    named = spoken.currency_names
    symbols = alternation(s for s, c in spoken.currency_symbols.items() if c in named)
    codes = alternation(code for code, c in spoken.currency_codes.items() if c in named)
    scale_word = rf"(?:{alternation(spoken.scale_words)})"
    abbreviations = alternation(spoken.scale_abbreviations)
    # The whole part, grouped as the language groups numbers, or with spaces where
    # it groups amounts that way ("1 234,50 €").
    whole = spoken.grouped_digits
    if spoken.space_grouped_amounts:
        whole = rf"\d{{1,3}}(?:{SPACES}\d{{3}})+|{whole}"
    # The decimal separator, or the alternate one where it can't be a thousands
    # separator, with one or two digits after it ("2.50 €").
    point = d
    if spoken.alternate_decimal:
        point = rf"(?:{d}|{re.escape(spoken.alternate_decimal)}(?=\d{{1,2}}(?!\d)))"

    # A currency is written as a symbol ("$5") or as a code ("Rs 5", "Rs. 5"). A code
    # must start at a word boundary so it is not read inside a word ("cars 500"); a
    # symbol needs no such guard because a code may sit right in front of it ("US$5").
    # The codes are matched case-sensitively ((?-i:...)) so "RS232 port" or "Audi RS3"
    # is not read as rupees, and the trailing dot of "Rs." is allowed by the ``\.?``
    # suffix.
    start = rf"{_not_a_suffix(spoken)}(?:{symbols}|(?<!\w)(?-i:{codes})\.?)"

    # An amount may be followed by scale words ("$2.5 billion", "₹1.5 lakh crore") or
    # an abbreviation ("$2.5bn"), which multiply the whole amount, so the fraction is
    # part of the number rather than a subunit. The amount must end at a word
    # boundary, so an unrecognised suffix ("$1.5x") is left alone instead of being
    # read as cents. The whole amount accepts the language's grouping ("$1,000,000",
    # and in English also lakh/crore grouping, "₹1,00,000"), and may be left out
    # before a fraction ("$.99"); the lookbehind after the fraction keeps a bare
    # symbol from matching.
    scale = rf"\s+({scale_word}(?:\s+{scale_word})*)\b"
    abbreviation = rf"|({abbreviations})\b"
    amount = re.compile(
        rf"({start})\s*({whole}|(?={d}\d))(?!\d)"
        rf"(?:{point}(\d+))?(?<=\d)(?![{joined}]\d){NOT_BEFORE_SPACE_GROUP}"
        rf"(?:{scale}{abbreviation})?(?!\w)",
        re.IGNORECASE,
    )

    amount_named = re.compile(amount.pattern + _name_after(spoken), re.IGNORECASE)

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
    second_scale = rf"\s+{scale_word}(?:\s+{scale_word})*\b|(?:{abbreviations})\b"
    shared_symbol_range = re.compile(
        rf"({amount.pattern})[-–](\d[\d{g}]*(?:{d}\d+)?)"
        rf"({second_scale})?+"
        r"(?![\w%]|[.,/:]\d|[-–]\w|\s*%)",
        re.IGNORECASE,
    )

    # Amounts joined by a word, or with a symbol each, may also write the scale only on
    # the last one ("$2 to 3 million", "$2-$3 million"). A name after it is captured, not
    # matched.
    to = rf"{SPACES}+{re.escape(spoken.to)}{SPACES}+"
    shared_scale_range = re.compile(
        rf"({amount.pattern})(?P<joiner>(?:[-–]|\s[-–]\s)(?={start})|{to})"
        rf"(?:(?P<symbol>{start})\s*)?(?P<whole>{whole}|(?={d}\d))"
        rf"(?:{point}(?P<fraction>\d+))?(?P<scale>{second_scale})(?={_name_after(spoken)})",
        re.IGNORECASE,
    )

    negative = minus_before(rf"{start}\s*{d}?\d")

    if not spoken.symbol_after:
        return _CurrencyPatterns(
            amount,
            amount_named,
            range_,
            shared_symbol_range,
            shared_scale_range,
            negative,
            None,
            None,
            None,
        )

    # An amount written before its symbol or code ("42,50 €", "42,50€", "500 US$"),
    # with any scale words between ("2,5 millones €"). It must start a number, so no
    # part of a longer number, a number grouped with spaces ("10 000 €"), a dotted
    # sequence, or a time or ratio after a colon ("14:30 €") is read. A code must
    # end at a word boundary ("500 US$X" isn't dollars).
    after = rf"(?:{symbols}|(?-i:{codes})(?!\w))"
    number = rf"\d[\d{g}]*(?:{d}\d+)?"
    amount_after = re.compile(
        rf"(?<![\w.,:]){NOT_AFTER_SPACE_GROUP}({whole}|(?={d}\d))(?!\d)"
        rf"(?:{point}(\d+))?(?<=\d)(?![.,]\d){NOT_BEFORE_SPACE_GROUP}"
        rf"(?:\s+(?i:({scale_word}(?:\s+{scale_word})*)))?\s?({after})(?i:{_name_after(spoken)})"
    )
    # A range of them writes the symbol after the second amount ("10-20 €") or after
    # both ("10 €-20 €"): the dash becomes the language's range word. The second amount
    # and its symbol are captured, so the first number can agree with the currency and
    # the word after the range is found.
    range_after = re.compile(
        rf"(?<![\w.,\-–])({number})(\s?{after})?(?:[-–]|\s[-–]\s)(?=({number}\s?({after})))"
    )
    negative_after = minus_before(rf"{number}\s?{after}")
    return _CurrencyPatterns(
        amount,
        amount_named,
        range_,
        shared_symbol_range,
        shared_scale_range,
        negative,
        amount_after,
        range_after,
        negative_after,
    )


def _currency_of(spoken: SpokenLanguage, written: str) -> Currency:
    """The currency a symbol or code is written for ("$", "Rs.")."""
    written_as = {**spoken.currency_symbols, **spoken.currency_codes}
    # A code stands for its currency, with or without its dot: "Rs. 500" is rupees.
    return written_as.get(written) or written_as[written.rstrip(".")]


def _currency_named(
    spoken: SpokenLanguage, written: str, whole: str, name: str | None
) -> Currency | None:
    """The currency *name* gives an amount written with *written*, or ``None``.

    It gives one when it repeats the amount's own currency, or says which currency a
    "$" is. A singular counts only after one: "a $5 pound of coffee" names no currency.
    """
    named = _names(spoken).get(name.lower()) if name else None
    if name is None or named is None:
        return None
    noun = spoken.currency_names[named].unit
    is_singular = name.lower() == noun.one.lower() != noun.other.lower()
    if is_singular and ungroup(whole, spoken.group) != "1":
        return None
    own = _currency_of(spoken, written)
    which_dollar = written == _DOLLAR_SIGN and {own, named} <= _DOLLAR_SIGN_CURRENCIES
    return named if named is own or which_dollar else None


def _say_amount(
    spoken: SpokenLanguage,
    which: Currency,
    whole_str: str,
    frac_str: str | None,
    scale: str | None = None,
) -> tuple[str, Noun]:
    """Say an amount of a currency, and the noun it ends with."""
    currency = spoken.currency_names[which]
    # An amount without a leading zero ("$.99") has no whole part.
    whole = int(ungroup(whole_str, spoken.group) or "0")
    if not scale:
        said = spoken.say_amount(whole, frac_str or "", currency)
    else:
        # IGNORECASE also matches look-alike letters ("thouſand"), which are read as
        # written.
        scales = {**spoken.scale_words, **spoken.scale_abbreviations}
        words = [scales.get(word, word) for word in scale.lower().split()]
        said = spoken.say_scaled_amount(whole, (frac_str or "").rstrip("0"), words, currency)
    return said, _last_noun(said, currency)


def _last_noun(said: str, currency: CurrencyName) -> Noun:
    """The noun an amount ends with: its subunit when cents are said, else its unit."""
    subunit = currency.subunit
    forms = [subunit.form(c) for c in PluralCategory] if subunit else []
    return subunit if subunit and said.endswith(tuple(forms)) else currency.unit


def _range_start(spoken: SpokenLanguage, number: str, written: str) -> str:
    """Say the first number of a range written with its symbol after the second.

    A whole number agrees with the currency where the language makes it ("una a dos
    libras"); any other number, such as "2.50" in Spanish, is left for the TTS service, or
    expand_numbers, to read.
    """
    if not re.fullmatch(spoken.grouped_digits, number):
        return number
    whole = ungroup(number, spoken.group)
    noun = spoken.currency_names[_currency_of(spoken, written)].unit
    return spoken.spell_range_start(int(whole), noun) or number


def _repeat_symbol(match: re.Match, spoken: SpokenLanguage) -> str:
    """Write a range with one symbol ("$10-20") in full ("$10 to $20")."""
    if not is_sure_at(
        spoken, TransformCategory.CURRENCY, match.string, *match.span(), is_range=True
    ):
        return match.group(0)
    first, symbol, whole, fraction = match.group(1, 2, 3, 4)
    second, second_scale = match.group(7), match.group(8) or ""
    if not (match.group(5) or match.group(6)):
        # A range goes up: in "$99-12 month plan" the second number is not a price.
        low = float(f"{ungroup(whole, spoken.group) or '0'}.{fraction or '0'}")
        high = ungroup(second, spoken.group).replace(spoken.decimal, ".")
        if float(high) <= low:
            return match.group(0)
        first += second_scale
    elif not second_scale:
        return match.group(0)
    word = spoken.range_word(word_after(match.string, match.end()))
    return f"{first} {word} {symbol}{second}{second_scale}"


def _repeat_scale(match: re.Match, spoken: SpokenLanguage) -> str:
    """Write a range with one scale ("$2 to 3 million") in full ("$2 million to $3 million")."""
    first, symbol, whole, fraction = match.group(1, 2, 3, 4)
    has_scale = match.group(5) or match.group(6)
    if has_scale or may_be_thousands(spoken, whole, fraction):
        return match.group(0)
    # A range goes up: "$500 to $1 million" starts at five hundred dollars.
    low, high = (
        float(f"{ungroup(w, spoken.group) or '0'}.{f or '0'}")
        for w, f in ((whole, fraction), match.group("whole", "fraction"))
    )
    if not 0 < low < high:
        return match.group(0)
    if match["symbol"]:
        is_price = _currency_of(spoken, match["symbol"]) is _currency_of(spoken, symbol)
    else:
        # The last number may count a noun after it: "gave $2 to 3 million people".
        is_price = _PHRASE_END.match(match.string, match.end()) or _currency_named(
            spoken, symbol, match["whole"], match["name"]
        )
    if not is_price or not is_sure_at(
        spoken, TransformCategory.CURRENCY, match.string, *match.span(), is_range=True
    ):
        return match.group(0)
    last = match.string[match.start("whole") : match.end()]
    return f"{first}{match['scale']}{match['joiner']}{match['symbol'] or symbol}{last}"


def _keep_code_apart(match: re.Match, spoken: str) -> str:
    """Keep a currency code written directly before the symbol apart from *spoken*.

    ``US$5`` otherwise becomes ``USfive dollars``: the substitution replaces the
    symbol, so the code and the spoken amount end up glued together.
    """
    if match.start() and match.string[match.start() - 1].isalpha():
        return " " + spoken
    return spoken


def _write_currency(spoken: SpokenLanguage, text: str) -> str:
    patterns = _patterns(spoken)

    def say_named(
        match: re.Match, written: str, whole: str, fraction: str | None, scale: str | None
    ) -> tuple[str, Noun | None]:
        name = match["name"]
        currency = _currency_named(spoken, written, whole, name)
        if name and currency is None:
            # A word that names another currency, or something else, is kept.
            said, _ = _say_amount(spoken, _currency_of(spoken, written), whole, fraction, scale)
            return said + match["named"], None
        if currency is None:
            currency = range_currency(match, written) or _currency_of(spoken, written)
        return _say_amount(spoken, currency, whole, fraction, scale)

    def range_currency(match: re.Match, written: str) -> Currency | None:
        # The first amount of a range takes the name after the second ("$10 a $20 dólares").
        joined = re.compile(rf"\s+{re.escape(spoken.to)}\s+").match(match.string, match.end())
        second = patterns.amount_named.match(match.string, joined.end()) if joined else None
        if second is None or second.group(1) != written:
            return None
        return _currency_named(spoken, written, second.group(2), second["name"])

    def is_unclear_dollar(match: re.Match) -> bool:
        # A "$" beside one that a name makes another currency may be either
        # ("entre $10 y $20 dólares" in Mexico, where "$" alone is the peso).
        if match["name"] or match.group(1) != _DOLLAR_SIGN:
            return False
        joined = _ONE_WORD.match(match.string, match.end())
        if joined is None or joined[1] == spoken.to:
            return False
        second = patterns.amount_named.match(match.string, joined.end())
        if second is None or second.group(1) != _DOLLAR_SIGN:
            return False
        named = _currency_named(spoken, _DOLLAR_SIGN, second.group(2), second["name"])
        return named not in (None, _currency_of(spoken, _DOLLAR_SIGN))

    def say(match: re.Match) -> str | tuple[str, Noun | None]:
        scale = match.group(4) or match.group(5)
        if not scale and may_be_thousands(spoken, match.group(2), match.group(3)):
            return match.group(0)
        if is_unclear_dollar(match):
            return match.group(0)
        said, noun = say_named(match, match.group(1), match.group(2), match.group(3), scale)
        return _keep_code_apart(match, said), noun

    def say_after(match: re.Match) -> str | tuple[str, Noun | None]:
        whole, fraction, scale, written = match.group(1, 2, 3, 4)
        if not scale and may_be_thousands(spoken, whole, fraction):
            return match.group(0)
        return say_named(match, written, whole, fraction, scale)

    text = patterns.shared_symbol_range.sub(lambda m: _repeat_symbol(m, spoken), text)
    text = patterns.shared_scale_range.sub(lambda m: _repeat_scale(m, spoken), text)

    def range_word(match: re.Match) -> str:
        # The word after the range follows the second amount, which starts at the
        # end of the match.
        second = patterns.amount.match(match.string, match.end())
        end = second.end() if second else match.end()
        if not is_sure_at(
            spoken, TransformCategory.CURRENCY, match.string, match.start(), end, is_range=True
        ):
            return match.group(0)
        return f"{match.group(1)} {spoken.range_word(word_after(match.string, end))} "

    text = patterns.range.sub(range_word, text)
    text = say_minus(patterns.negative, text, spoken.minus)
    text = say_matches(patterns.amount_named, say, text, spoken, TransformCategory.CURRENCY)
    if patterns.amount_after and patterns.range_after and patterns.negative_after:

        def range_after(m: re.Match) -> str:
            if not is_sure_at(
                spoken, TransformCategory.CURRENCY, m.string, m.start(), m.end(3), is_range=True
            ):
                return m.group(0)
            word = spoken.range_word(word_after(m.string, m.end(3)))
            if m.group(2):
                # The first amount has its own symbol, and is said with it below.
                return f"{m.group(1)}{m.group(2)} {word} "
            return f"{_range_start(spoken, m.group(1), m.group(4))} {word} "

        text = patterns.range_after.sub(range_after, text)
        text = say_minus(patterns.negative_after, text, spoken.minus)
        text = say_matches(
            patterns.amount_after,
            say_after,
            text,
            spoken,
            TransformCategory.CURRENCY,
        )
    return text


async def expand_currency(
    text: str, text_type: str | TextType, language: Language | str | None = None
) -> str:
    """Expand currency amounts to their spoken form.

    Args:
        text: Input text possibly containing currency expressions.
        text_type: Text type of the text frame (unused).
        language: Language of the text. English, Spanish, Turkish and any language
            registered with
            :func:`~pipecat.utils.text.transforms.languages.register_language` are
            supported, each read with its own separators; text in any other
            language is left unchanged. ``None`` (unknown) is read as English.

    Returns:
        Text with currency amounts replaced by spoken equivalents.

    Example::

        result = await expand_currency("Your balance is $42.50", "*")
        # "Your balance is forty-two dollars and fifty cents"

        result = await expand_currency("Cuesta 42,50 €", "*", Language.ES)
        # "Cuesta cuarenta y dos euros con cincuenta céntimos"
    """
    return await write_in_language(TransformCategory.CURRENCY, text, language, _write_currency)
