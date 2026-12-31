#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Urdu, for the transforms that write words.

Urdu counts in lakhs and crores ("1,25,000", "ایک لاکھ پچیس ہزار"), has words of its own
for halves and quarters ("2.5 لاکھ", "ڈھائی لاکھ"), and says a clock time with "بجے"
("9:30 بجے", "ساڑھے نو بجے"). A number doesn't agree with its noun. Digits may be
written "123" or "۱۲۳".
"""

import re
from datetime import datetime

from pipecat.transcriptions.language import Language
from pipecat.utils.text.transforms._amount import word_after, word_before
from pipecat.utils.text.transforms.languages.base import (
    Context,
    Currency,
    CurrencyName,
    EmailWords,
    Gender,
    Noun,
    PluralCategory,
    SpokenLanguage,
    TemperatureScale,
    TransformCategory,
    Unit,
)

# Every number below a hundred has a word of its own. Spelled as CLDR spells them.
_BELOW_HUNDRED = (
    "صفر ایک دو تین چار پانچ چھ سات آٹھ نو "
    "دس گیارہ بارہ تیرہ چودہ پندرہ سولہ سترہ اٹھارہ انیس "
    "بیس اکیس بائیس تئیس چوبیس پچیس چھبیس ستائیس اٹھائیس انتیس "
    "تیس اکتیس بتیس تینتیس چونتیس پینتیس چھتیس سینتیس اڑتیس انتالیس "
    "چالیس اکتالیس بیالیس تینتالیس چوالیس پینتالیس چھیالیس سینتالیس اڑتالیس انچاس "
    "پچاس اکیاون باون تریپن چون پچپن چھپن ستاون اٹھاون انسٹھ "
    "ساٹھ اکسٹھ باسٹھ تریسٹھ چونسٹھ پینسٹھ چھیاسٹھ سڑسٹھ اڑسٹھ انہتر "
    "ستر اکہتر بہتر تہتر چوہتر پچہتر چھہتر ستہتر اٹھہتر انیاسی "
    "اسی اکیاسی بیاسی تراسی چوراسی پچاسی چھیاسی ستاسی اٹھاسی نواسی "
    "نوے اکیانوے بانوے ترانوے چورانوے پچانوے چھیانوے ستانوے اٹھانوے ننانوے"
).split()

_SCALES = (
    (10**11, "کھرب"),
    (10**9, "ارب"),
    (10**7, "کروڑ"),
    (10**5, "لاکھ"),
    (10**3, "ہزار"),
    (100, "سو"),
)

_MONTH_NAMES = (
    "جنوری",
    "فروری",
    "مارچ",
    "اپریل",
    "مئی",
    "جون",
    "جولائی",
    "اگست",
    "ستمبر",
    "اکتوبر",
    "نومبر",
    "دسمبر",
)

# The nouns a range of plain numbers is written before ("2-3 دن").
_RANGE_NOUNS = frozenset(
    {"دن", "دنوں", "گھنٹے", "گھنٹوں", "منٹ", "منٹوں", "ہفتے", "ہفتوں", "مہینے", "مہینوں"}
    | {"ماہ", "سال", "سالوں", "بار", "مرتبہ", "لوگ", "لوگوں", "افراد"}
)

# Ordinals ending in these have forms of their own, which "ویں" doesn't show ("تیسرے" or
# "تیسری").
_IRREGULAR_ORDINALS = frozenset({1, 2, 3, 4, 6})

# Numbers written with Urdu separators ("۱٬۲۵٬۰۰۰", "۲٫۵", "۱،۵۰۰"), which the transforms
# would read as several numbers.
_URDU_SEPARATORS = re.compile(r"\d[٬٫]\d|\d،\d{3}(?!\d)")

# A clock time or a range of two, with the "بجے" written after it.
_CLOCK = r"(\d{1,2}):(\d{2})"
_TIME = re.compile(
    rf"(?<![\w.,:]){_CLOCK}(?:(?:[-–]|\s(?:[-–]|سے|تا)\s){_CLOCK})?(?![\w:]|[.,]\d)(\s+بجے(?!\w))?"
)
_AM_PM = re.compile(r"\s*[ap]\.?\s?m\b", re.IGNORECASE)
_DAY_PARTS = frozenset({"صبح", "دوپہر", "سہ", "پہر", "شام", "رات"})
# The words before which "منٹ" takes no "پر" ("پانچ منٹ تک", "پانچ منٹ ہوئے ہیں").
_NOT_AFTER_PAR = _DAY_PARTS | {
    "پر", "سے", "تک", "تا", "کے", "کا", "کی", "کو", "میں", "والا", "والی", "والے",
    "ہیں", "تھے", "ہوئے",
}  # fmt: skip


def _noun(name: str, plural: str | None = None) -> Noun:
    return Noun(name, plural or name)


class Urdu(SpokenLanguage):
    """Urdu, which writes every category but abbreviations."""

    language = Language.UR
    categories = frozenset(TransformCategory) - {TransformCategory.ABBREVIATIONS}

    decimal = "."
    group = ","
    lakh_grouping = True
    point = "اعشاریہ"
    minus = "منفی"
    to = "سے"

    percent = "فیصد"

    currency_symbols = {**SpokenLanguage.currency_symbols, "₨": Currency.RUPEE}
    # The names are read as codes after an amount, so that "42.50 روپے" has paise and
    # "2.5 لاکھ روپے" its own word for the half. "پاؤنڈ" is left out: it is also the weight.
    currency_codes = {
        "Rs": Currency.RUPEE,
        "PKR": Currency.RUPEE,
        "USD": Currency.DOLLAR,
        "EUR": Currency.EURO,
        "GBP": Currency.POUND,
        "روپے": Currency.RUPEE,
        "روپیہ": Currency.RUPEE,
        "ڈالر": Currency.DOLLAR,
        "یورو": Currency.EURO,
    }
    currency_names = {
        Currency.RUPEE: CurrencyName(_noun("روپیہ", "روپے"), _noun("پیسہ", "پیسے")),
        Currency.DOLLAR: CurrencyName(_noun("ڈالر"), _noun("سینٹ")),
        Currency.EURO: CurrencyName(_noun("یورو"), _noun("سینٹ")),
        Currency.POUND: CurrencyName(_noun("پاؤنڈ"), _noun("پینس")),
        Currency.YEN: CurrencyName(_noun("ین")),
        Currency.LIRA: CurrencyName(_noun("لیرا")),
    }
    scale_words = {
        "ہزار": "ہزار",
        "لاکھ": "لاکھ",
        "کروڑ": "کروڑ",
        "ارب": "ارب",
        "کھرب": "کھرب",
        "ملین": "ملین",
        "بلین": "بلین",
        "ٹریلین": "ٹریلین",
        "lakh": "لاکھ",
        "lakhs": "لاکھ",
        "lac": "لاکھ",
        "lacs": "لاکھ",
        "crore": "کروڑ",
        "crores": "کروڑ",
        "million": "ملین",
        "billion": "بلین",
        "trillion": "ٹریلین",
    }
    # "بیالیس روپے پچاس پیسے"
    cents_joiner = ""
    symbol_after = True

    unit_names = {
        Unit.KILOMETER: _noun("کلومیٹر"),
        Unit.METER: _noun("میٹر"),
        Unit.CENTIMETER: _noun("سینٹی میٹر"),
        Unit.MILLIMETER: _noun("ملی میٹر"),
        Unit.MILE: _noun("میل"),
        Unit.FOOT: _noun("فٹ"),
        Unit.INCH: _noun("انچ"),
        Unit.YARD: _noun("گز"),
        Unit.KILOGRAM: _noun("کلوگرام"),
        Unit.GRAM: _noun("گرام"),
        Unit.MILLIGRAM: _noun("ملی گرام"),
        Unit.POUND: _noun("پاؤنڈ"),
        Unit.OUNCE: _noun("اونس"),
        Unit.LITER: _noun("لیٹر"),
        Unit.MILLILITER: _noun("ملی لیٹر"),
        Unit.MILES_PER_HOUR: _noun("میل فی گھنٹہ"),
        Unit.KILOMETERS_PER_HOUR: _noun("کلومیٹر فی گھنٹہ"),
        Unit.KILOBYTE: _noun("کلوبائٹ"),
        Unit.MEGABYTE: _noun("میگابائٹ"),
        Unit.GIGABYTE: _noun("گیگابائٹ"),
        Unit.TERABYTE: _noun("ٹیرابائٹ"),
        Unit.HERTZ: _noun("ہرٹز"),
        Unit.KILOHERTZ: _noun("کلوہرٹز"),
        Unit.MEGAHERTZ: _noun("میگاہرٹز"),
        Unit.GIGAHERTZ: _noun("گیگاہرٹز"),
        Unit.HOUR: _noun("گھنٹہ", "گھنٹے"),
        Unit.MINUTE: _noun("منٹ"),
        Unit.SECOND: _noun("سیکنڈ"),
        Unit.MILLISECOND: _noun("ملی سیکنڈ"),
        Unit.DEGREE: _noun("ڈگری"),
        Unit.VOLT: _noun("وولٹ"),
        Unit.KILOWATT: _noun("کلوواٹ"),
        Unit.KILOWATT_HOUR: _noun("کلوواٹ آور"),
        Unit.SQUARE_CENTIMETER: _noun("مربع سینٹی میٹر"),
        Unit.SQUARE_METER: _noun("مربع میٹر"),
        Unit.SQUARE_KILOMETER: _noun("مربع کلومیٹر"),
        Unit.CUBIC_METER: _noun("مکعب میٹر"),
    }
    # None of these letters is an Urdu word, so each may follow a space ("5 V").
    spaced_units = frozenset({Unit.METER, Unit.GRAM, Unit.LITER, Unit.VOLT})
    per = "فی"
    temperature_scales = {
        TemperatureScale.CELSIUS: "سینٹی گریڈ",
        TemperatureScale.FAHRENHEIT: "فارن ہائیٹ",
    }

    email_words = EmailWords(
        at="ایٹ",
        dot="ڈاٹ",
        underscore="انڈر اسکور",
        dash="ڈیش",
        plus="پلس",
        domains={"com": "کام", "pk": "پی کے"},
    )

    day_first = True

    # The mark is written with or without a space ("21ویں", "21 ویں").
    ordinal_marks = {
        "واں": Gender.MASCULINE,
        " واں": Gender.MASCULINE,
        "ویں": None,
        " ویں": None,
    }

    def cardinal(self, n: int) -> str:
        """Spell a whole number ("ایک لاکھ پچیس ہزار"), which num2words can't in Urdu."""
        if n < 100:
            return _BELOW_HUNDRED[n]
        value, scale = next((v, s) for v, s in _SCALES if n >= v)
        count, rest = divmod(n, value)
        words = f"{self.cardinal(count)} {scale}"
        return f"{words} {self.cardinal(rest)}" if rest else words

    def _spell(self, whole: int, fraction: str) -> str:
        """Spell a number before what it counts, a half or quarter in its own word."""
        # Above a hundred "ساڑھے" would be heard as half of the last scale: "ساڑھے تین سو"
        # is 350.
        quarter = "".join(str(int(digit)) for digit in fraction)  # Urdu digits too.
        if 0 < whole < 100:
            if quarter == "5":
                return {1: "ڈیڑھ", 2: "ڈھائی"}.get(whole) or f"ساڑھے {self.cardinal(whole)}"
            if quarter == "25":
                return "سوا" if whole == 1 else f"سوا {self.cardinal(whole)}"
            # "پونے سو" is 75, so 99.75 can't be "پونے ایک سو".
            if quarter == "75" and whole < 99:
                return f"پونے {self.cardinal(whole + 1)}"
        return self.spell_decimal(whole, fraction)

    def plural_category(self, n: int, fraction: str = "") -> PluralCategory:
        """The plural category: "ڈیڑھ" and "سوا" take the singular too ("ڈیڑھ گھنٹہ")."""
        if n == 1 and fraction and self._spell(n, fraction) in ("ڈیڑھ", "سوا"):
            return PluralCategory.ONE
        return super().plural_category(n, fraction)

    def spell_quantity(self, whole: int, fraction: str, noun: Noun) -> str:
        """Spell a number before its unit ("پانچ کلومیٹر", "ڈھائی کلومیٹر")."""
        return self._spell(whole, fraction)

    def spell_range_start(self, n: int, noun: Noun) -> str:
        """Spell a range's first number ("پانچ سے دس کلومیٹر")."""
        return self.cardinal(n)

    def say_percent(self, whole: int, fraction: str) -> str:
        """Say a percentage ("ساڑھے بارہ فیصد")."""
        return f"{self._spell(whole, fraction)} {self.percent}"

    def say_scaled_amount(
        self, whole: int, fraction: str, scale: list[str], currency: CurrencyName
    ) -> str:
        """Say an amount written with scale words ("ڈھائی لاکھ روپے")."""
        return f"{self._spell(whole, fraction)} {' '.join(scale)} {currency.unit.other}"

    def is_sure(self, category: TransformCategory, context: Context) -> bool:
        """Whether Urdu is sure enough to say what was found.

        It isn't for a currency's name before a number, which belongs to the amount before
        it ("سو روپے 2 بار"); "1 روپے", whose noun is in the oblique case ("ایک روپے میں");
        an ordinal with a form of its own ("3ویں"); a code in Urdu digits ("۰۳۰۰"); or a
        range of plain numbers before anything but the nouns such ranges count ("2-3 دن").
        """
        written = context.written
        if category is TransformCategory.CURRENCY:
            starts_with_name = written[0].isalpha() and not written[0].isascii()
            return (
                not starts_with_name and re.fullmatch(r"[1۱١](?:\.[0۰٠]+)?\s*روپے", written) is None
            )
        if category is TransformCategory.ORDINALS:
            digits = re.match(r"\d+", written)
            return digits is None or int(digits[0]) % 100 not in _IRREGULAR_ORDINALS
        if category is TransformCategory.NUMBERS:
            if context.is_range:
                return context.after in _RANGE_NOUNS
            return re.match(r"[۰٠]\d", written) is None
        return super().is_sure(category, context)

    def say_date(self, date: datetime) -> str:
        """Say a date ("دس مئی دو ہزار تئیس"), its first day "یکم"."""
        day = "یکم" if date.day == 1 else self.cardinal(date.day)
        century, rest = divmod(date.year, 100)
        if 11 <= century <= 19:
            # "انیس سو ننانوے", not "ایک ہزار نو سو ننانوے".
            year = f"{self.cardinal(century)} سو" + (f" {self.cardinal(rest)}" if rest else "")
        else:
            year = self.cardinal(date.year)
        return f"{day} {_MONTH_NAMES[date.month - 1]} {year}"

    def say_time(self, hour: int, minute: int) -> str:
        """Say a clock time ("ساڑھے نو بجے", "نو بج کر پانچ منٹ", "شام پانچ بجے").

        An hour written on the 24-hour clock is said on the 12-hour one, with its part of
        the day.
        """
        part = ""
        if hour == 0 or hour > 19:
            part = "رات "
        elif hour > 15:
            part = "شام "
        elif hour > 12:
            part = "دوپہر "
        hour = hour % 12 or 12
        if minute == 0:
            return f"{part}{self.cardinal(hour)} بجے"
        if minute == 15:
            return f"{part}سوا {self.cardinal(hour)} بجے"
        if minute == 30:
            return f"{part}{self._spell(hour, '5')} بجے"
        if minute == 45:
            return f"{part}پونے {self.cardinal(hour % 12 + 1)} بجے"
        return f"{part}{self.cardinal(hour)} بج کر {self.cardinal(minute)} منٹ"

    async def rewrite(self, category: TransformCategory, text: str) -> str | None:
        """Rewrite clock times here, since "بجے" moves inside what is said.

        "9:05 بجے" is "نو بج کر پانچ منٹ پر". A time is read before "بجے", after a part of
        the day ("صبح 9:30") or in a range; any other may be a verse or a score. Text with a
        number in Urdu separators is left as written in every category.
        """
        if _URDU_SEPARATORS.search(text):
            return text
        if category is not TransformCategory.TIMES:
            return None
        return _TIME.sub(self._say_written_time, text)

    def _say_written_time(self, match: re.Match) -> str:
        text, end = match.string, match.end()
        hour, minute, to_hour, to_minute, oclock = match.groups()
        before = word_before(text, match.start())
        times = [(int(hour), int(minute))]
        if to_hour:
            times.append((int(to_hour), int(to_minute)))
        is_sure = oclock or to_hour or before in _DAY_PARTS
        if not is_sure or _AM_PM.match(text, end) or any(h > 23 or m > 59 for h, m in times):
            return match.group(0)
        said = [self.say_time(h, m) for h, m in times]
        if before in _DAY_PARTS:
            # The text already says the part of the day.
            first, _, rest = said[0].partition(" ")
            said[0] = rest if first in _DAY_PARTS else said[0]
        words = f" {self.to} ".join(said)
        if oclock and words.endswith("منٹ") and word_after(text, end) not in _NOT_AFTER_PAR:
            words += " پر"
        return words

    def say_ordinal(self, n: int, gender: Gender | None, before_noun: bool) -> str:
        """Say an ordinal ("اکیسویں", "دسواں")."""
        words = self.cardinal(n)
        if n % 100 == 9:
            words = words[:-1]  # "نویں", not "نوویں".
        return words + ("واں" if gender is Gender.MASCULINE else "ویں")
