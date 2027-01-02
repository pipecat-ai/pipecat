#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Gujarati, for the transforms that write words.

Gujarati writes a decimal point and groups numbers in lakhs and crores
("12,34,567.8"), with Western or Gujarati digits. Unit and currency names are
CLDR's. Number words are spelled as in AI4Bharat's indic-numtowords.
"""

import re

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

# Every number below a hundred has a word of its own.
_BELOW_HUNDRED = (
    "શૂન્ય", "એક", "બે", "ત્રણ", "ચાર", "પાંચ", "છ", "સાત", "આઠ", "નવ",
    "દસ", "અગિયાર", "બાર", "તેર", "ચૌદ", "પંદર", "સોળ", "સત્તર", "અઢાર", "ઓગણીસ",
    "વીસ", "એકવીસ", "બાવીસ", "ત્રેવીસ", "ચોવીસ", "પચ્ચીસ", "છવ્વીસ", "સત્તાવીસ", "અઠ્ઠાવીસ", "ઓગણત્રીસ",
    "ત્રીસ", "એકત્રીસ", "બત્રીસ", "તેત્રીસ", "ચોત્રીસ", "પાંત્રીસ", "છત્રીસ", "સાડત્રીસ", "આડત્રીસ", "ઓગણચાલીસ",
    "ચાલીસ", "એકતાલીસ", "બેંતાલીસ", "તેતાલીસ", "ચુંમાલીસ", "પિસ્તાલીસ", "છેતાલીસ", "સુડતાલીસ", "અડતાલીસ", "ઓગણપચાસ",
    "પચાસ", "એકાવન", "બાવન", "ત્રેપન", "ચોપન", "પંચાવન", "છપ્પન", "સત્તાવન", "અઠ્ઠાવન", "ઓગણસાંઠ",
    "સાંઠ", "એકસઠ", "બાંસઠ", "ત્રેસઠ", "ચોસઠ", "પાંસઠ", "છાંસઠ", "સડસઠ", "અડસઠ", "ઓગણસિત્તેર",
    "સિત્તેર", "એકોતેર", "બોંતેર", "તોંતેર", "ચુંમોતેર", "પંચોતેર", "છોતેર", "સત્યોતેર", "અઠ્યોતેર", "ઓગણએંસી",
    "એંસી", "એક્યાસી", "બ્યાંસી", "ત્યાંસી", "ચોર્યાસી", "પંચ્યાસી", "છ્યાંસી", "સત્યાસી", "અઠ્યાસી", "નેવ્યાસી",
    "નેવું", "એકાણું", "બાણું", "ત્રાણું", "ચોરાણું", "પંચાણું", "છન્નું", "સત્તાણું", "અઠ્ઠાણું", "નવ્વાણું",
)  # fmt: skip

_CRORE = 10_000_000
_SCALES = ((_CRORE, "કરોડ"), (100_000, "લાખ"), (1_000, "હજાર"))


def _same(name: str) -> Noun:
    """A noun said the same after one and after any other number."""
    return Noun(name, name)


class Gujarati(SpokenLanguage):
    """Gujarati, which writes numbers, percentages, currency and units."""

    language = Language.GU
    categories = frozenset(
        {
            TransformCategory.NUMBERS,
            TransformCategory.PERCENTAGES,
            TransformCategory.CURRENCY,
            TransformCategory.UNITS,
        }
    )

    decimal, group = ".", ","
    lakh_grouping = True
    # An ending may be joined to a grouped number ("₹10,000થી", from ten thousand
    # rupees). This leaves such a number whole rather than reading "₹10" from it.
    mixes_separators = True
    point = "પોઇન્ટ"
    minus = "માઇનસ"
    to = "થી"

    percent = "ટકા"

    # "રૂ" is read only with its dot, since words such as "દારૂ" end in it.
    currency_codes = {"રૂ.": Currency.RUPEE, "Rs": Currency.RUPEE, "INR": Currency.RUPEE}
    currency_names = {
        Currency.RUPEE: CurrencyName(Noun("રૂપિયો", "રૂપિયા"), Noun("પૈસો", "પૈસા")),
        Currency.DOLLAR: CurrencyName(_same("ડોલર"), _same("સેન્ટ")),
        Currency.EURO: CurrencyName(_same("યુરો"), _same("સેન્ટ")),
        Currency.POUND: CurrencyName(_same("પાઉન્ડ"), _same("પેન્સ")),
        Currency.YEN: CurrencyName(_same("યેન")),
    }
    scale_words = {word: word for word in ("હજાર", "લાખ", "કરોડ", "અબજ")}
    cents_joiner = "અને"

    unit_names = {
        Unit.KILOMETER: _same("કિલોમીટર"),
        Unit.METER: _same("મીટર"),
        Unit.CENTIMETER: _same("સેન્ટિમીટર"),
        Unit.MILLIMETER: _same("મિલિમીટર"),
        Unit.MILE: _same("માઇલ"),
        Unit.FOOT: _same("ફૂટ"),
        Unit.INCH: _same("ઇંચ"),
        Unit.KILOGRAM: _same("કિલોગ્રામ"),
        Unit.GRAM: _same("ગ્રામ"),
        Unit.MILLIGRAM: _same("મિલિગ્રામ"),
        Unit.POUND: _same("પાઉન્ડ"),
        Unit.OUNCE: _same("ઔંસ"),
        Unit.LITER: _same("લિટર"),
        Unit.MILLILITER: _same("મિલિલીટર"),
        Unit.MILES_PER_HOUR: _same("માઇલ પ્રતિ કલાક"),
        Unit.KILOMETERS_PER_HOUR: _same("કિલોમીટર પ્રતિ કલાક"),
        Unit.KILOBYTE: _same("કિલોબાઇટ"),
        Unit.MEGABYTE: _same("મેગાબાઇટ"),
        Unit.GIGABYTE: _same("ગીગાબાઇટ"),
        Unit.TERABYTE: _same("ટેરાબાઇટ"),
        Unit.HOUR: _same("કલાક"),
        Unit.MINUTE: _same("મિનિટ"),
        Unit.SECOND: _same("સેકંડ"),
        Unit.DEGREE: _same("ડિગ્રી"),
    }
    # The Latin letters "m", "g" and "l" aren't words of Gujarati.
    spaced_units = frozenset({Unit.METER, Unit.GRAM, Unit.LITER})
    per = "પ્રતિ"
    temperature_scales = {
        TemperatureScale.CELSIUS: "સેલ્સિયસ",
        TemperatureScale.FAHRENHEIT: "ફેરનહીટ",
    }

    # A vowel sign can start a suffix even though Python treats it as a
    # word boundary. Keep the complete price, including both ends of a range.
    _uncertain_price = re.compile(
        r"(?:(?<!\w)(?:રૂ\.|Rs|INR)|[₹$€£¥])\s*"
        r"\d+(?:[.,]\d+)*(?:[-–]\d+(?:[.,]\d+)*)?\s+"
        rf"(?:{'|'.join(scale_words)})[\u0a81-\u0ae3]+",
        re.IGNORECASE,
    )

    async def rewrite(self, category: TransformCategory, text: str) -> str | None:
        """Leave suffixed prices intact and expand the other prices normally."""
        if category is not TransformCategory.CURRENCY:
            return None
        from pipecat.utils.text.transforms.currency import expand_currency

        parts = []
        start = 0
        for match in self._uncertain_price.finditer(text):
            parts.append(await expand_currency(text[start : match.start()], "*", self.region))
            parts.append(match.group())
            start = match.end()
        if not parts:
            return None
        parts.append(await expand_currency(text[start:], "*", self.region))
        return "".join(parts)

    def is_sure(self, category: TransformCategory, context: Context) -> bool:
        """Avoid re-reading a range left intact by the currency transform."""
        if category in (TransformCategory.NUMBERS, TransformCategory.CURRENCY) and context.after:
            if (
                context.after.startswith(tuple(self.scale_words))
                and context.after not in self.scale_words
            ):
                return False
        return super().is_sure(category, context)

    def say_scaled_amount(
        self, whole: int, fraction: str, scale: list[str], currency: CurrencyName
    ) -> str:
        """Say an amount written with scale words, one and a half with its own word ("દોઢ કરોડ")."""
        if (whole, fraction) == (1, "5"):
            return f"દોઢ {' '.join(scale)} {currency.unit.other}"
        return super().say_scaled_amount(whole, fraction, scale, currency)

    def cardinal(self, n: int) -> str:
        """Spell a whole number in lakhs and crores ("એક લાખ પચ્ચીસ હજાર")."""
        # num2words has no Gujarati.
        if n < 100:
            return _BELOW_HUNDRED[n]
        if n == 100:
            return "સો"
        words = []
        for value, name in _SCALES:
            count, n = divmod(n, value)
            if count:
                words.append(f"{self.cardinal(count)} {name}")
        hundreds, n = divmod(n, 100)
        if hundreds:
            # Two hundred is one word, "બસો", rather than "બે સો".
            words.append("બસો" if hundreds == 2 else f"{_BELOW_HUNDRED[hundreds]} સો")
        if n:
            words.append(_BELOW_HUNDRED[n])
        return " ".join(words)
