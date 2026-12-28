#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Swahili, for the transforms that write words.

Swahili says a number after its noun ("kilomita tano", "shilingi mia tano"), and the
percent word before it ("asilimia kumi"). Its number words, unit names and month names
are CLDR's.
"""

import re
from datetime import datetime

from pipecat.transcriptions.language import Language
from pipecat.utils.text.transforms.languages.base import (
    Context,
    Currency,
    CurrencyName,
    Noun,
    SpokenLanguage,
    TemperatureScale,
    TransformCategory,
    Unit,
)

# Numbers, spelled by CLDR's rules for Swahili (common/rbnf/sw.xml).

_ONES = ("", "moja", "mbili", "tatu", "nne", "tano", "sita", "saba", "nane", "tisa")
_TENS = (
    "", "kumi", "ishirini", "thelathini", "arobaini", "hamsini", "sitini", "sabini", "themanini",
    "tisini",
)  # fmt: skip
_SCALES = ("", "elfu", "milioni", "bilioni", "trilioni", "kvadrilioni")


def _below_thousand(n: int) -> str:
    hundreds, rest = divmod(n, 100)
    tens, ones = divmod(rest, 10)
    words = (f"mia {_ONES[hundreds]}" if hundreds else "", _TENS[tens], _ONES[ones])
    return " na ".join(w for w in words if w)


def _noun(name: str) -> Noun:
    return Noun(name, name)


_SHILLING_CODES = {
    Language.SW_KE: ("KSh", "Ksh", "KES"),
    Language.SW_TZ: ("TSh", "Tsh", "TZS"),
    Language.SW_UG: ("USh", "Ush", "UGX"),
}
# "Sh 500", in every country that has shillings.
_SHARED_SHILLING_CODES = ("Sh", "Shs")

_MONTH_NAMES = (
    "Januari",
    "Februari",
    "Machi",
    "Aprili",
    "Mei",
    "Juni",
    "Julai",
    "Agosti",
    "Septemba",
    "Oktoba",
    "Novemba",
    "Desemba",
)

# The words between a noun and its ordinal ("siku ya 1").
_ORDINAL_LINKERS = frozenset({"wa", "ya", "la", "cha", "vya", "za"})
# "ya 1" is "ya kwanza" and "ya 2" is "ya pili"; other ordinals are said as the number.
_IRREGULAR_ORDINALS = frozenset({"1", "2"})

# How the nouns start that change the number after them: "watu watano", "miaka mitatu",
# "vitabu viwili", "magari manne".
_AGREEING_NOUN = re.compile(r"(?:wa|mi|vi|vy|ma)\w{2,}")
# The same for one of something: "mtu mmoja", "kitabu kimoja".
_AGREEING_SINGULAR = re.compile(r"(?:m[^aeiou]|ki|ch)\w+")
# The last digits that change ("watu watano", but "watu sita").
_AGREEING_DIGITS = frozenset("123458")
# Words that start like those nouns but leave the number as it is ("mara tano").
_NOT_AGREEING = frozenset(
    {"mara", "machi", "maili", "mita", "milimita", "miligramu", "mililita", "millisekunde",
     "milioni", "kilomita", "kilogramu", "kilobaiti", "kilohezi", "kilowati"}
)  # fmt: skip

# Three digits before a unit, which may be the end of a grouped number ("1,500 km").
_THREE_DIGITS = re.compile(r"\d{3}(?!\d)")
# The abbreviations such a quantity keeps, whose number is then left with them.
_UNREAD_UNITS = frozenset({"km", "cm", "mm", "kg", "mg", "ml", "mb", "gb", "kw", "kwh"})


class Swahili(SpokenLanguage):
    """Swahili, which writes every category but email addresses, times and ordinals.

    Times are left out because Swahili counts hours from sunrise: "saa 3:00" may be
    nine in the morning, and nothing in the text says which clock it was written with.
    """

    language = Language.SW
    categories = frozenset(
        {
            TransformCategory.NUMBERS,
            TransformCategory.PERCENTAGES,
            TransformCategory.CURRENCY,
            TransformCategory.UNITS,
            TransformCategory.DATES,
            TransformCategory.ABBREVIATIONS,
        }
    )

    decimal = "."
    group = ","
    point = "nukta"
    minus = "kasoro"
    to = "hadi"

    percent = "asilimia"

    currency_names = {
        Currency.SHILLING: CurrencyName(_noun("shilingi"), _noun("senti")),
        Currency.DOLLAR: CurrencyName(_noun("dola"), _noun("senti")),
        Currency.EURO: CurrencyName(_noun("yuro"), _noun("senti")),
        Currency.POUND: CurrencyName(_noun("pauni"), _noun("peni")),
        Currency.YEN: CurrencyName(_noun("yeni")),
        Currency.RUPEE: CurrencyName(_noun("rupia")),
    }
    scale_words = {
        "elfu": "elfu",
        "laki": "laki",
        "milioni": "milioni",
        "bilioni": "bilioni",
        "trilioni": "trilioni",
    }
    scale_abbreviations = {
        "k": "elfu",
        "m": "milioni",
        "mn": "milioni",
        "b": "bilioni",
        "bn": "bilioni",
    }
    cents_joiner = "na"
    symbol_after = True

    # A name of several words takes its number after the first ("mita tano za mraba"); see
    # with_noun().
    unit_names = {
        Unit.KILOMETER: _noun("kilomita"),
        Unit.METER: _noun("mita"),
        Unit.CENTIMETER: _noun("sentimita"),
        Unit.MILLIMETER: _noun("milimita"),
        Unit.MILE: _noun("maili"),
        Unit.FOOT: _noun("futi"),
        Unit.INCH: _noun("inchi"),
        Unit.YARD: _noun("yadi"),
        Unit.KILOGRAM: _noun("kilogramu"),
        Unit.GRAM: _noun("gramu"),
        Unit.MILLIGRAM: _noun("miligramu"),
        Unit.POUND: _noun("ratili"),
        Unit.OUNCE: _noun("aunsi"),
        Unit.LITER: _noun("lita"),
        Unit.MILLILITER: _noun("mililita"),
        Unit.MILES_PER_HOUR: _noun("maili kwa saa"),
        Unit.KILOMETERS_PER_HOUR: _noun("kilomita kwa saa"),
        Unit.KILOBYTE: _noun("kilobaiti"),
        Unit.MEGABYTE: _noun("megabaiti"),
        Unit.GIGABYTE: _noun("gigabaiti"),
        Unit.TERABYTE: _noun("terabaiti"),
        Unit.HERTZ: _noun("hezi"),
        Unit.KILOHERTZ: _noun("kilohezi"),
        Unit.MEGAHERTZ: _noun("megahezi"),
        Unit.GIGAHERTZ: _noun("gigahezi"),
        Unit.HOUR: _noun("saa"),
        Unit.MINUTE: _noun("dakika"),
        Unit.SECOND: _noun("sekunde"),
        Unit.MILLISECOND: _noun("millisekunde"),
        Unit.DEGREE: _noun("digrii"),
        Unit.VOLT: _noun("volti"),
        Unit.KILOWATT: _noun("kilowati"),
        Unit.SQUARE_CENTIMETER: Noun("sentimita ya mraba", "sentimita za mraba"),
        Unit.SQUARE_METER: Noun("mita ya mraba", "mita za mraba"),
        Unit.SQUARE_KILOMETER: Noun("kilomita ya mraba", "kilomita za mraba"),
        Unit.CUBIC_METER: Noun("mita ya ujazo", "mita za ujazo"),
    }
    per = "kwa"
    temperature_scales = {
        TemperatureScale.CELSIUS: "Selsiasi",
        TemperatureScale.FAHRENHEIT: "Farenheiti",
    }

    day_first = True

    abbreviations = {
        "n.k.": "na kadhalika",
        "k.m.": "kwa mfano",
        "k.v.": "kama vile",
        "Bw.": "Bwana",
        "Bi.": "Bibi",
        "Dkt.": "Daktari",
        "S.L.P.": "Sanduku la Posta",
    }

    def __init__(self, region: Language):
        """Initialize Swahili for one of its regions.

        Args:
            region: ``Language.SW`` or one of its regional variants.
        """
        super().__init__(region)
        # Each country's text reads only its own shilling, so another's keeps the code
        # that tells them apart ("TSh 500" in Kenya).
        countries = [region] if region in _SHILLING_CODES else _SHILLING_CODES
        own = [code for country in countries for code in _SHILLING_CODES[country]]
        self.currency_codes = {
            code: Currency.SHILLING for code in (*own, *_SHARED_SHILLING_CODES)
        } | {"US$": Currency.DOLLAR, "USD": Currency.DOLLAR}

    def is_sure(self, category: TransformCategory, context: Context) -> bool:
        """Whether Swahili is sure enough to say what was found.

        It isn't for a number that changes with the noun before it ("watu 5" is "watu
        watano"), for "1" and "2" where they may be ordinals ("siku ya 1" is "siku ya
        kwanza"), for a percentage that already has its word ("asilimia 5%"), or for a
        quantity that may be the end of a grouped number ("1,500 km"), since the unit
        would be said in the middle of it.
        """
        before = (context.before or "").lower()
        if category is TransformCategory.NUMBERS and not context.is_range:
            if before in _ORDINAL_LINKERS and context.written in _IRREGULAR_ORDINALS:
                return False
            if (context.after or "").lower() in _UNREAD_UNITS:
                return False
            return not self._agrees(before, context.written)
        if category is TransformCategory.PERCENTAGES:
            return before != self.percent
        if category is TransformCategory.UNITS and not context.is_range:
            return bool(before) or not _THREE_DIGITS.match(context.written)
        return super().is_sure(category, context)

    def _agrees(self, before: str, written: str) -> bool:
        """Whether the number *written* changes with the word before it."""
        if before in _NOT_AGREEING or self.decimal in written:
            return False
        if written == "1":
            return _AGREEING_SINGULAR.fullmatch(before) is not None
        return written[-1] in _AGREEING_DIGITS and _AGREEING_NOUN.fullmatch(before) is not None

    def cardinal(self, n: int) -> str:
        """Spell a whole number ("elfu moja, mia mbili na thelathini na nne")."""
        if n == 0:
            return "sifuri"
        if n >= 1000 ** len(_SCALES):
            return " ".join(_ONES[int(d)] or "sifuri" for d in str(n))
        groups: list[str] = []
        for scale in _SCALES:
            n, group = divmod(n, 1000)
            if group:
                groups.insert(0, f"{scale} {_below_thousand(group)}".strip())
        return ", ".join(groups)

    def with_noun(self, number: str, noun: str) -> str:
        """Put a number after its noun, before what describes it ("mita tano za mraba")."""
        head, *rest = noun.split(" ", 1)
        return " ".join((head, number, *rest))

    def spell_quantity(self, whole: int, fraction: str, noun: Noun) -> str:
        """Spell a number said with its unit ("kilomita mbili nukta tano")."""
        return self.spell_decimal(whole, fraction)

    def spell_range_start(self, n: int, noun: Noun) -> str:
        """Spell a range's first number, with its noun ("kilomita tano hadi kilomita kumi").

        The noun comes before both numbers, so it can't be left for the second.
        """
        return self.with_noun(self.cardinal(n), noun.form(self.plural_category(n)))

    def say_percent(self, whole: int, fraction: str) -> str:
        """Say a percentage, its word first ("asilimia kumi na mbili nukta tano")."""
        return f"{self.percent} {self.spell_decimal(whole, fraction)}"

    def say_percent_range(self, low: str, high: str, word: str) -> str:
        """Say a range of percentages, its word once ("asilimia tano hadi kumi")."""
        return f"{self.percent} {low} {word} {high}"

    def say_scaled_amount(
        self, whole: int, fraction: str, scale: list[str], currency: CurrencyName
    ) -> str:
        """Say an amount, its scale before the number ("dola milioni mbili nukta tano")."""
        number = f"{' '.join(scale)} {self.spell_decimal(whole, fraction)}"
        return self.with_noun(number, currency.unit.other)

    def say_date(self, date: datetime) -> str:
        """Say a date ("tano Oktoba elfu mbili, ishirini na tatu")."""
        return (
            f"{self.cardinal(date.day)} {_MONTH_NAMES[date.month - 1]} {self.cardinal(date.year)}"
        )
