#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Bengali, for the transforms that write words.

Bengali counts in lakhs and crores ("1,25,000", "এক লাখ পঁচিশ হাজার"), calls both the
Indian rupee and the Bangladeshi taka "টাকা", and has words of its own for one and a
half, two and a half and the halves after them ("2.5 লাখ", "আড়াই লাখ"). A number doesn't
agree with its noun, and a noun keeps one form after any number. Digits may be written
"123" or "১২৩".
"""

import re
from datetime import datetime

from pipecat.transcriptions.language import Language
from pipecat.utils.text.transforms._amount import alternation, grouped_digits, ungroup
from pipecat.utils.text.transforms.languages.base import (
    Context,
    Currency,
    CurrencyName,
    EmailWords,
    Gender,
    Noun,
    SpokenLanguage,
    TemperatureScale,
    TransformCategory,
    Unit,
)

# Every number below a hundred has a word of its own. Spelled as CLDR spells them, but for
# 88, where CLDR has "অষ্টআশি".
_BELOW_HUNDRED = (
    "শূন্য এক দুই তিন চার পাঁচ ছয় সাত আট নয় "
    "দশ এগারো বারো তেরো চৌদ্দ পনেরো ষোলো সতেরো আঠারো উনিশ "
    "কুড়ি একুশ বাইশ তেইশ চব্বিশ পঁচিশ ছাব্বিশ সাতাশ আঠাশ উনত্রিশ "
    "ত্রিশ একত্রিশ বত্রিশ তেত্রিশ চৌত্রিশ পঁয়ত্রিশ ছত্রিশ সাঁইত্রিশ আটত্রিশ উনচল্লিশ "
    "চল্লিশ একচল্লিশ বিয়াল্লিশ তেতাল্লিশ চুয়াল্লিশ পঁয়তাল্লিশ ছেচল্লিশ সাতচল্লিশ আটচল্লিশ উনপঞ্চাশ "
    "পঞ্চাশ একান্ন বায়ান্ন তিপান্ন চুয়ান্ন পঞ্চান্ন ছাপান্ন সাতান্ন আটান্ন উনষাট "
    "ষাট একষট্টি বাষট্টি তেষট্টি চৌষট্টি পঁয়ষট্টি ছেষট্টি সাতষট্টি আটষট্টি উনসত্তর "
    "সত্তর একাত্তর বাহাত্তর তিয়াত্তর চুয়াত্তর পঁচাত্তর ছিয়াত্তর সাতাত্তর আটাত্তর উনআশি "
    "আশি একাশি বিরাশি তিরাশি চুরাশি পঁচাশি ছিয়াশি সাতাশি অষ্টাশি উননব্বই "
    "নব্বই একানব্বই বিরানব্বই তিরানব্বই চুরানব্বই পঁচানব্বই ছিয়ানব্বই সাতানব্বই আটানব্বই নিরানব্বই"
).split()

# Twenty is "কুড়ি" in West Bengal and "বিশ" in Bangladesh, and in a date everywhere ("বিশে").
_TWENTY_BD = "বিশ"

# The whole numbers a half is said with in its own word ("সাড়ে তিন").
_HALVED = frozenset(_BELOW_HUNDRED[1:]) | {_TWENTY_BD}

# Above a crore the count starts again: "একশো পঞ্চাশ কোটি".
_SCALES = ((10**7, " কোটি"), (10**5, " লাখ"), (10**3, " হাজার"), (100, "শো"))

_MONTH_NAMES = (
    "জানুয়ারি",
    "ফেব্রুয়ারি",
    "মার্চ",
    "এপ্রিল",
    "মে",
    "জুন",
    "জুলাই",
    "আগস্ট",
    "সেপ্টেম্বর",
    "অক্টোবর",
    "নভেম্বর",
    "ডিসেম্বর",
)

# The mark each ordinal is written with ("3য়"), and how it is said. From eleven on, the mark
# is "তম".
_ORDINALS = {
    (1, "ম"): "প্রথম",
    (2, "য়"): "দ্বিতীয়",
    (3, "য়"): "তৃতীয়",
    (4, "র্থ"): "চতুর্থ",
    (5, "ম"): "পঞ্চম",
    (6, "ষ্ঠ"): "ষষ্ঠ",
    (7, "ম"): "সপ্তম",
    (8, "ম"): "অষ্টম",
    (9, "ম"): "নবম",
    (10, "ম"): "দশম",
    # A day of the month ("1লা বৈশাখ"). Days 5 to 18 take "ই" and days 19 to 31 "শে".
    (1, "লা"): "পয়লা",
    (2, "রা"): "দোসরা",
    (3, "রা"): "তেসরা",
    (4, "ঠা"): "চৌঠা",
}

# Python's "\b" and "\w" leave out the vowel signs Bengali words are written with, so a word
# ends where no letter, digit or sign of the Bengali block follows.
_WORD_END = r"(?![\w\u0980-\u09ff])"

# "য়" is one character or two, by how the text was typed.
_ORDINAL = re.compile(rf"(?<![\w.,])(\d{{1,4}})(ম|য়|\u09df|র্থ|ষ্ঠ|তম|লা|রা|ঠা|ই|শে){_WORD_END}")


def _noun(name: str) -> Noun:
    return Noun(name, name)


def _ascii(digits: str) -> str:
    """Digits as "0" to "9", however they are written, so trailing zeros are found."""
    return "".join(str(int(d)) for d in digits)


# A letter or sign of a Bengali word; its vowel signs aren't word characters to ``re``.
_LETTERS = r"[\u0980-\u09e3\u09f0\u09f1\u09fc\u200c\u200d]"

# The endings read on a scale word or a currency: a case ("লাখের", "কোটিতে"), an emphasis
# ("লাখও", "লাখই") or both ("লাখেরও").
_ENDING = re.compile(r"(?:(?P<genitive>ের|র)|(?P<locative>ে|তে|য়|\u09df))?(?P<emphasis>[ওই])?")


def _inflect(words: str, ending: re.Match) -> str:
    """Put an ending on the last word, as that word takes it: "টাকার", but "ডলারের"."""
    ends_in_consonant = words[-1].isalpha()
    if ending["genitive"]:
        words += "ের" if ends_in_consonant else "র"
    elif ending["locative"]:
        words += "ে" if ends_in_consonant else "য়" if words.endswith("া") else "তে"
    return words + (ending["emphasis"] or "")


class Bengali(SpokenLanguage):
    """Bengali, which writes every category but clock times and abbreviations."""

    language = Language.BN
    categories = frozenset(TransformCategory) - {
        TransformCategory.TIMES,
        TransformCategory.ABBREVIATIONS,
    }

    decimal = "."
    group = ","
    lakh_grouping = True
    point = "দশমিক"
    minus = "মাইনাস"
    to = "থেকে"

    percent = "শতাংশ"

    # The rupee and the taka share a spoken name, so they share a member.
    currency_symbols = {**SpokenLanguage.currency_symbols, "৳": Currency.RUPEE}
    # The names are read as codes after an amount, so that "42.50 টাকা" has paise and
    # "2.5 লাখ টাকা" its own word for the half. "পাউন্ড" is left out: it is also the weight.
    currency_codes = {
        "Rs": Currency.RUPEE,
        "INR": Currency.RUPEE,
        "Tk": Currency.RUPEE,
        "BDT": Currency.RUPEE,
        "USD": Currency.DOLLAR,
        "US$": Currency.DOLLAR,
        "EUR": Currency.EURO,
        "GBP": Currency.POUND,
        "টাকা": Currency.RUPEE,
        "ডলার": Currency.DOLLAR,
        "ইউরো": Currency.EURO,
    }
    currency_names = {
        Currency.RUPEE: CurrencyName(_noun("টাকা"), _noun("পয়সা")),
        Currency.DOLLAR: CurrencyName(_noun("ডলার"), _noun("সেন্ট")),
        Currency.EURO: CurrencyName(_noun("ইউরো"), _noun("সেন্ট")),
        Currency.POUND: CurrencyName(_noun("পাউন্ড"), _noun("পেন্স")),
        Currency.YEN: CurrencyName(_noun("ইয়েন")),
        Currency.LIRA: CurrencyName(_noun("লিরা")),
    }
    scale_words = {
        "হাজার": "হাজার",
        "লাখ": "লাখ",
        "লক্ষ": "লক্ষ",
        "কোটি": "কোটি",
        "মিলিয়ন": "মিলিয়ন",
        "বিলিয়ন": "বিলিয়ন",
        "ট্রিলিয়ন": "ট্রিলিয়ন",
        "lakh": "লাখ",
        "lakhs": "লাখ",
        "crore": "কোটি",
        "crores": "কোটি",
        "million": "মিলিয়ন",
        "billion": "বিলিয়ন",
        "trillion": "ট্রিলিয়ন",
    }
    # "বিয়াল্লিশ টাকা পঞ্চাশ পয়সা"
    cents_joiner = ""
    symbol_after = True

    unit_names = {
        Unit.KILOMETER: _noun("কিলোমিটার"),
        Unit.METER: _noun("মিটার"),
        Unit.CENTIMETER: _noun("সেন্টিমিটার"),
        Unit.MILLIMETER: _noun("মিলিমিটার"),
        Unit.MILE: _noun("মাইল"),
        Unit.FOOT: _noun("ফুট"),
        Unit.INCH: _noun("ইঞ্চি"),
        Unit.YARD: _noun("গজ"),
        Unit.KILOGRAM: _noun("কিলোগ্রাম"),
        Unit.GRAM: _noun("গ্রাম"),
        Unit.MILLIGRAM: _noun("মিলিগ্রাম"),
        Unit.POUND: _noun("পাউন্ড"),
        Unit.OUNCE: _noun("আউন্স"),
        Unit.LITER: _noun("লিটার"),
        Unit.MILLILITER: _noun("মিলিলিটার"),
        Unit.MILES_PER_HOUR: _noun("মাইল প্রতি ঘণ্টা"),
        Unit.KILOMETERS_PER_HOUR: _noun("কিলোমিটার প্রতি ঘণ্টা"),
        Unit.KILOBYTE: _noun("কিলোবাইট"),
        Unit.MEGABYTE: _noun("মেগাবাইট"),
        Unit.GIGABYTE: _noun("গিগাবাইট"),
        Unit.TERABYTE: _noun("টেরাবাইট"),
        Unit.HERTZ: _noun("হার্জ"),
        Unit.KILOHERTZ: _noun("কিলোহার্জ"),
        Unit.MEGAHERTZ: _noun("মেগাহার্জ"),
        Unit.GIGAHERTZ: _noun("গিগাহার্জ"),
        Unit.HOUR: _noun("ঘণ্টা"),
        Unit.MINUTE: _noun("মিনিট"),
        Unit.SECOND: _noun("সেকেন্ড"),
        Unit.MILLISECOND: _noun("মিলিসেকেন্ড"),
        Unit.DEGREE: _noun("ডিগ্রি"),
        Unit.VOLT: _noun("ভোল্ট"),
        Unit.KILOWATT: _noun("কিলোওয়াট"),
        Unit.KILOWATT_HOUR: _noun("কিলোওয়াট ঘণ্টা"),
        Unit.SQUARE_CENTIMETER: _noun("বর্গ সেন্টিমিটার"),
        Unit.SQUARE_METER: _noun("বর্গ মিটার"),
        Unit.SQUARE_KILOMETER: _noun("বর্গ কিলোমিটার"),
        Unit.CUBIC_METER: _noun("ঘন মিটার"),
    }
    # None of these letters is a Bengali word, so each may follow a space ("5 V").
    spaced_units = frozenset({Unit.METER, Unit.GRAM, Unit.LITER, Unit.VOLT})
    per = "প্রতি"
    temperature_scales = {
        TemperatureScale.CELSIUS: "সেলসিয়াস",
        TemperatureScale.FAHRENHEIT: "ফারেনহাইট",
    }

    email_words = EmailWords(
        at="অ্যাট",
        dot="ডট",
        underscore="আন্ডারস্কোর",
        dash="হাইফেন",
        plus="প্লাস",
        domains={"com": "কম", "co": "কো", "in": "ইন", "gmail": "জিমেইল"},
    )

    day_first = True
    date_separators = "/-."

    ordinal_marks = dict.fromkeys(("ম", "য়", "\u09df", "র্থ", "ষ্ঠ", "তম", "লা", "রা", "ঠা", "ই", "শে"))

    def cardinal(self, n: int) -> str:
        """Spell a whole number ("এক লাখ পঁচিশ হাজার").

        num2words spells some of these words another way, and counts hundreds with the
        written form "শত".
        """
        if n == 20 and self.region is Language.BN_BD:
            return _TWENTY_BD
        if n < 100:
            return _BELOW_HUNDRED[n]
        value, scale = next((v, s) for v, s in _SCALES if n >= v)
        count, rest = divmod(n, value)
        # "দুশো", not "দুইশো".
        words = "দুশো" if value == 100 and count == 2 else f"{self.cardinal(count)}{scale}"
        return f"{words} {self.cardinal(rest)}" if rest else words

    def _say_half(self, number: str) -> str:
        """Say a spelled number that ends in a half in its own word ("আড়াই")."""
        whole, point, _ = number.partition(f" {self.point} পাঁচ")
        # Above a hundred "সাড়ে" would be heard as half of the last scale: "সাড়ে তিনশো" is 350.
        if not point or number != whole + point or whole not in _HALVED:
            return number
        return {"এক": "দেড়", "দুই": "আড়াই"}.get(whole) or f"সাড়ে {whole}"

    def _spell(self, whole: int, fraction: str) -> str:
        """Spell a number before what it counts, a half in its own word."""
        return self._say_half(self.spell_decimal(whole, fraction))

    def spell_quantity(self, whole: int, fraction: str, noun: Noun) -> str:
        """Spell a number before its unit ("পাঁচ কিলোমিটার", "আড়াই কিলোমিটার")."""
        is_half = _ascii(fraction).rstrip("0") == "5"
        return self._spell(whole, "5" if is_half else fraction)

    def say_percent(self, whole: int, fraction: str) -> str:
        """Say a percentage ("সাড়ে বারো শতাংশ")."""
        return f"{self._spell(whole, fraction)} {self.percent}"

    def spell_range_start(self, n: int, noun: Noun) -> str:
        """Spell a range's first number ("পাঁচ থেকে দশ কিলোমিটার")."""
        return self.cardinal(n)

    def say_percent_range(self, low: str, high: str, word: str) -> str:
        """Say a range of percentages, its word once ("পাঁচ থেকে দশ শতাংশ")."""
        return f"{self._say_half(low)} {word} {self._say_half(high)} {self.percent}"

    def say_amount(self, whole: int, fraction: str, currency: CurrencyName) -> str:
        """Say an amount ("বিয়াল্লিশ টাকা পঞ্চাশ পয়সা"), its paise in either kind of digits."""
        return super().say_amount(whole, _ascii(fraction), currency)

    def say_scaled_amount(
        self, whole: int, fraction: str, scale: list[str], currency: CurrencyName
    ) -> str:
        """Say an amount written with scale words ("আড়াই লাখ টাকা")."""
        number = self._spell(whole, _ascii(fraction).rstrip("0"))
        return f"{number} {' '.join(scale)} {currency.unit.other}"

    def is_sure(self, category: TransformCategory, context: Context) -> bool:
        """Whether Bengali is sure enough to say what was found.

        It isn't for a currency's name before a number, which may belong to what comes
        before it ("মোট টাকা 500"), or a code in Bengali digits ("০০৪৫১২").
        """
        written = context.written
        if category is TransformCategory.CURRENCY:
            return written[0].isascii() or not written[0].isalpha()
        if category is TransformCategory.NUMBERS and re.match(r"০\d", written):
            return False
        return super().is_sure(category, context)

    def say_date(self, date: datetime) -> str:
        """Say a date ("পাঁচ মার্চ দুই হাজার ছাব্বিশ", "পনেরো আগস্ট উনিশশো সাতচল্লিশ")."""
        century, rest = divmod(date.year, 100)
        if 11 <= century <= 19:
            # "উনিশশো সাতচল্লিশ", not "এক হাজার নয়শো সাতচল্লিশ".
            year = f"{self.cardinal(century)}শো" + (f" {self.cardinal(rest)}" if rest else "")
        else:
            year = self.cardinal(date.year)
        return f"{self.cardinal(date.day)} {_MONTH_NAMES[date.month - 1]} {year}"

    def say_ordinal(self, n: int, gender: Gender | None, before_noun: bool) -> str:
        """Say an ordinal ("তৃতীয়", "একুশতম")."""
        said = next((words for (number, _), words in _ORDINALS.items() if number == n), None)
        return said or f"{self.cardinal(n)}তম"

    async def rewrite(self, category: TransformCategory, text: str) -> str | None:
        """Rewrite here what the transforms would read wrong.

        An ordinal is said by its mark, which tells a day of the month from a place ("2রা",
        "2য়"). An ending on an amount's scale word moves to the currency ("₹5 লাখের" is
        "পাঁচ লাখ টাকার"); any amount without one is read by the transform.
        """
        if category is TransformCategory.ORDINALS:
            return _ORDINAL.sub(self._say_written_ordinal, text)
        if category is TransformCategory.CURRENCY and _AMOUNT.search(text):
            # The transform imports this package, so it can't be imported above.
            from pipecat.utils.text.transforms.currency import expand_currency

            parts, pos = [], 0
            for match in _AMOUNT.finditer(text):
                before = await expand_currency(text[pos : match.start()], "*", self.region)
                parts += [before, self._say_written_amount(match)]
                pos = match.end()
            return "".join(parts) + await expand_currency(text[pos:], "*", self.region)
        return None

    def _say_written_ordinal(self, match: re.Match) -> str:
        n, mark = int(match[1]), match[2].replace("\u09df", "য়")
        if said := _ORDINALS.get((n, mark)):
            return said
        if mark == "তম" and n > 10:
            return f"{self.cardinal(n)}তম"
        if mark == "ই" and 5 <= n <= 18:
            return f"{self.cardinal(n)}ই"
        if mark == "শে" and 19 <= n <= 31:
            return f"{_TWENTY_BD if n == 20 else self.cardinal(n)}ে"
        return match[0]

    def _say_written_amount(self, match: re.Match) -> str:
        """Say an amount or a range found by ``_AMOUNT``, or leave it all as written."""
        ending = _ENDING.fullmatch(match["ending"] or match["name_ending"] or "")
        high = self._currency_written(match["symbol"] or match["low_symbol"])
        low = self._currency_written(match["low_symbol"]) if match["low"] else high
        name = match["name"]
        if ending is None or (name and name != high.unit.one):
            return match[0]
        said = self._say_part(match["number"], match["scale"], high)
        if match["low"]:
            if low is high and (match["low_scale"] or match["scale"]):
                # The currency is said once, at the end.
                first = self._spell(*self._parse(match["low"]))
                first = " ".join([first, *self._scale_written(match["low_scale"])])
            else:
                first = self._say_part(match["low"], match["low_scale"], low)
            said = f"{first} {self.to} {said}"
        said = _inflect(said, ending)
        if match["minus"]:
            said = f"{self.minus} {said}"
        # A code this doesn't read stays apart from what is said ("AU$5 কোটি").
        is_joined = match.string[: match.start()][-1:].isalpha()
        return f" {said}" if is_joined else said

    def _currency_written(self, symbol: str) -> CurrencyName:
        currencies = {**self.currency_symbols, **self.currency_codes}
        return self.currency_names[currencies.get(symbol) or currencies[symbol.rstrip(".")]]

    def _parse(self, number: str) -> tuple[int, str]:
        """A written number's whole part and fraction, without its trailing zeros."""
        whole, _, fraction = number.partition(self.decimal)
        return int(ungroup(whole, self.group) or "0"), _ascii(fraction).rstrip("0")

    def _say_part(self, number: str, scale: str | None, currency: CurrencyName) -> str:
        whole, fraction = self._parse(number)
        if scale:
            return self.say_scaled_amount(whole, fraction, self._scale_written(scale), currency)
        return self.say_amount(whole, fraction, currency)

    def _scale_written(self, scale: str | None) -> list[str]:
        return [self.scale_words[word] for word in (scale or "").lower().split()]


def _amount() -> re.Pattern[str]:
    """An amount written symbol first that the currency transform can't read on its own.

    It has a scale word ("₹5 কোটি", "₹2-3 লাখের"), whose end the transform misses, or its
    currency's name with an ending ("₹500 টাকার"). A range of two is matched whole.
    """
    symbols = alternation(Bengali.currency_symbols)
    codes = alternation(c for c in Bengali.currency_codes if c.isascii())
    symbol = rf"(?:(?<!\w)(?:{codes})\.?|{symbols})"
    word = rf"(?:{alternation(Bengali.scale_words)})"
    scale = rf"(?i:{word}(?:\s+{word})*)"
    names = alternation(n.unit.one for n in Bengali.currency_names.values())
    # No longer than a number can be said.
    whole = rf"(?=[\d,]{{1,24}}(?![\d,]))(?:{grouped_digits(',', lakh=True)})"
    number = rf"(?:{whole}(?:\.\d{{1,9}})?|\.\d{{1,9}})(?!\d|[.,]\d)"
    return re.compile(
        rf"""
        (?:(?<![\w.,\u0980-\u09ff])(?P<minus>[-−]))?
        (?:  # The start of a range. A spaced dash makes one only before a symbol.
            (?P<low_symbol>{symbol})\s?(?P<low>{number})(?:\s+(?P<low_scale>{scale}))?
            (?:[-–]|\s[-–]\s(?={symbol}))(?={symbol}\s?[\d.]|{number}\s+(?:{scale}|{names}))
        )?
        (?P<symbol>(?(low){symbol}?|{symbol}))\s?(?P<number>{number})
        (?:\s+(?P<scale>{scale})(?P<ending>{_LETTERS}+)?(?!{_LETTERS}|\w))?
        (?(ending)|(?:\s+(?P<name>{names})(?P<name_ending>{_LETTERS}+)?(?!{_LETTERS}|\w))?)
        (?(scale)|(?(low_scale)|(?(name)|(?!))))  # At least one of the three.
        """,
        re.VERBOSE,
    )


_AMOUNT = _amount()
