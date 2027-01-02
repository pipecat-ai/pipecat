#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Persian, for the transforms that write words.

Persian reads numbers with "و" joining groups ("2,026", "دو هزار و بیست و شش"),
keeps nouns singular after any number ("پنج کیلومتر"), writes decimals with "ممیز",
and uses Iranian or Afghan (Dari) Gregorian month names depending on region
(``fa-IR`` vs ``fa-AF``). Digits may be written "123" or "۱۲۳" with ASCII ``.``/``,``
separators and ``%``; Arabic/Persian separators (``٬``, ``٫``) and ``٪`` are left
for the TTS service until ``SpokenLanguage`` supports alternate separator sets.
"""

from datetime import datetime

from pipecat.transcriptions.language import Language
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

# Numbers

_ONES = ("صفر", "یک", "دو", "سه", "چهار", "پنج", "شش", "هفت", "هشت", "نه")
_TEENS = (
    "ده",
    "یازده",
    "دوازده",
    "سیزده",
    "چهارده",
    "پانزده",
    "شانزده",
    "هفده",
    "هجده",
    "نوزده",
)
_TENS = ("", "ده", "بیست", "سی", "چهل", "پنجاه", "شصت", "هفتاد", "هشتاد", "نود")
_HUNDREDS = (
    "",
    "صد",
    "دویست",
    "سیصد",
    "چهارصد",
    "پانصد",
    "ششصد",
    "هفتصد",
    "هشتصد",
    "نهصد",
)
_SCALES = (
    "",
    "هزار",
    "میلیون",
    "میلیارد",
    "تریلیون",
    "کوادریلیون",
    "کوینتیلیون",
    "سکستیلیون",
)

# CLDR wide Gregorian month names for Iranian Persian (fa / fa-IR) and Afghan Persian (fa-AF).
_IRAN_MONTH_NAMES = (
    "ژانویه",
    "فوریه",
    "مارس",
    "آوریل",
    "مه",
    "ژوئن",
    "ژوئیه",
    "اوت",
    "سپتامبر",
    "اکتبر",
    "نوامبر",
    "دسامبر",
)
_AFGHAN_MONTH_NAMES = (
    "جنوری",
    "فبروری",
    "مارچ",
    "اپریل",
    "می",
    "جون",
    "جولای",
    "اگست",
    "سپتمبر",
    "اکتوبر",
    "نومبر",
    "دسمبر",
)

# Cues beside a clock time ("ساعت 14:30", "9:30 صبح", "9:00 تا 17:00"). Without one,
# "3:16" may be a verse or ratio. Note that word_after() splits at ZWNJ, so "نیمه‌شب"
# arrives as "نیمه".
_BEFORE_TIME = frozenset({"ساعت", "از", "تا", "حدود", "حوالی", "راس", "رأس"})
_AFTER_TIME = frozenset({"صبح", "بامداد", "ظهر", "بعدازظهر", "عصر", "شب", "نیمه", "تا"})
_AFTER_NOT_TIME = frozenset({"دقیقه", "ثانیه", "ساعت", "نسبت"})

# Cues beside a day-first date ("تاریخ 05/03/2026").
_DATE_CUES = frozenset({"تاریخ", "روز", "تا", "از", "در"})

# Words introducing a version number ("نسخه 2.10") whose dotted digits are not a decimal.
_VERSION_CUES = frozenset({"نسخه", "ورژن"})

# Nouns that a plain number range ("2-3 روز") commonly counts.
_RANGE_NOUNS = frozenset(
    {
        "روز",
        "ساعت",
        "دقیقه",
        "ثانیه",
        "هفته",
        "ماه",
        "سال",
        "نفر",
        "بار",
        "مرتبه",
        "عدد",
        "درصد",
    }
)

# Normalize Persian (U+06F0-U+06F9) and Eastern Arabic-Indic (U+0660-U+0669) digits to ASCII
# for zero-stripping checks in shared base helpers.
_DIGIT_TO_ASCII = str.maketrans("۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩", "01234567890123456789")


def _noun(name: str) -> Noun:
    """Create an invariant Persian noun (singular after any number)."""
    return Noun(name, name)


def _below_thousand(n: int) -> str:
    """Spell an integer from 1 to 999 in Persian."""
    parts: list[str] = []
    hundreds, rest = divmod(n, 100)
    if hundreds:
        parts.append(_HUNDREDS[hundreds])
    if 10 <= rest <= 19:
        parts.append(_TEENS[rest - 10])
    else:
        tens, ones = divmod(rest, 10)
        if tens:
            parts.append(_TENS[tens])
        if ones:
            parts.append(_ONES[ones])
    return " و ".join(parts)


class Persian(SpokenLanguage):
    """Persian, which writes every category except abbreviations."""

    language = Language.FA
    categories = frozenset(TransformCategory) - {TransformCategory.ABBREVIATIONS}

    decimal = "."
    group = ","
    other_separators = "٬٫"
    point = "ممیز"
    minus = "منهای"
    to = "تا"

    percent = "درصد"

    currency_codes = {
        "USD": Currency.DOLLAR,
        "EUR": Currency.EURO,
        "GBP": Currency.POUND,
        "JPY": Currency.YEN,
        "TRY": Currency.LIRA,
        "MXN": Currency.PESO,
    }
    currency_names = {
        Currency.DOLLAR: CurrencyName(_noun("دلار"), _noun("سنت")),
        Currency.EURO: CurrencyName(_noun("یورو"), _noun("سنت")),
        Currency.POUND: CurrencyName(_noun("پوند"), _noun("پنس")),
        Currency.YEN: CurrencyName(_noun("ین")),
        Currency.RUPEE: CurrencyName(_noun("روپیه"), _noun("پیسه")),
        Currency.LIRA: CurrencyName(_noun("لیر"), _noun("قروش")),
        Currency.PESO: CurrencyName(_noun("پزو"), _noun("سنتاوو")),
    }
    scale_words = {
        "هزار": "هزار",
        "میلیون": "میلیون",
        "میلیارد": "میلیارد",
        "تریلیون": "تریلیون",
    }
    cents_joiner = "و"
    symbol_after = True

    unit_names = {
        Unit.KILOMETER: _noun("کیلومتر"),
        Unit.METER: _noun("متر"),
        Unit.CENTIMETER: _noun("سانتی‌متر"),
        Unit.MILLIMETER: _noun("میلی‌متر"),
        Unit.MILE: _noun("مایل"),
        Unit.FOOT: _noun("فوت"),
        Unit.INCH: _noun("اینچ"),
        Unit.YARD: _noun("یارد"),
        Unit.KILOGRAM: _noun("کیلوگرم"),
        Unit.GRAM: _noun("گرم"),
        Unit.MILLIGRAM: _noun("میلی‌گرم"),
        Unit.POUND: _noun("پوند"),
        Unit.OUNCE: _noun("اونس"),
        Unit.LITER: _noun("لیتر"),
        Unit.MILLILITER: _noun("میلی‌لیتر"),
        Unit.MILES_PER_HOUR: _noun("مایل در ساعت"),
        Unit.KILOMETERS_PER_HOUR: _noun("کیلومتر در ساعت"),
        Unit.KILOBYTE: _noun("کیلوبایت"),
        Unit.MEGABYTE: _noun("مگابایت"),
        Unit.GIGABYTE: _noun("گیگابایت"),
        Unit.TERABYTE: _noun("ترابایت"),
        Unit.HERTZ: _noun("هرتز"),
        Unit.KILOHERTZ: _noun("کیلوهرتز"),
        Unit.MEGAHERTZ: _noun("مگاهرتز"),
        Unit.GIGAHERTZ: _noun("گیگاهرتز"),
        Unit.HOUR: _noun("ساعت"),
        Unit.MINUTE: _noun("دقیقه"),
        Unit.SECOND: _noun("ثانیه"),
        Unit.MILLISECOND: _noun("میلی‌ثانیه"),
        Unit.DEGREE: _noun("درجه"),
        Unit.VOLT: _noun("ولت"),
        Unit.KILOWATT: _noun("کیلووات"),
        Unit.KILOWATT_HOUR: _noun("کیلووات ساعت"),
        Unit.SQUARE_CENTIMETER: _noun("سانتی‌متر مربع"),
        Unit.SQUARE_METER: _noun("متر مربع"),
        Unit.SQUARE_KILOMETER: _noun("کیلومتر مربع"),
        Unit.CUBIC_METER: _noun("متر مکعب"),
    }
    spaced_units = frozenset({Unit.METER, Unit.GRAM, Unit.LITER, Unit.VOLT})
    per = "در"
    temperature_scales = {
        TemperatureScale.CELSIUS: "سانتی‌گراد",
        TemperatureScale.FAHRENHEIT: "فارنهایت",
    }

    email_words = EmailWords(
        at="ات",
        dot="دات",
        underscore="آندرلاین",
        dash="خط تیره",
        plus="به علاوه",
        domains={"com": "کام", "ir": "آی آر", "org": "اورگ", "net": "نت"},
    )

    day_first = True
    date_separators = "/-"
    time_separators = ":"

    ordinal_marks = {"م": None, "\u200cام": None, "ام": None}

    def __init__(self, region: Language):
        """Initialize Persian for Iran (``fa`` / ``fa-IR``) or Afghanistan (``fa-AF``).

        Args:
            region: The Persian regional variant.
        """
        super().__init__(region)
        self._months = _AFGHAN_MONTH_NAMES if region is Language.FA_AF else _IRAN_MONTH_NAMES

    def cardinal(self, n: int) -> str:
        """Spell a whole number in Persian ("دو هزار و بیست و شش").

        num2words has no Persian support, so numbers are spelled here up to 10^24 - 1.

        Args:
            n: Non-negative integer to spell.

        Returns:
            The Persian number words.
        """
        if n == 0:
            return _ONES[0]
        if n >= 1000 ** len(_SCALES):
            return " ".join(_ONES[int(d)] for d in str(n))
        groups: list[str] = []
        rest = n
        for scale in _SCALES:
            rest, group = divmod(rest, 1000)
            if group:
                if scale == "هزار" and group == 1 and rest == 0:
                    groups.insert(0, scale)
                elif scale:
                    groups.insert(0, f"{_below_thousand(group)} {scale}")
                else:
                    groups.insert(0, _below_thousand(group))
            if not rest:
                break
        return " و ".join(groups)

    def spell_quantity(self, whole: int, fraction: str, noun: Noun) -> str:
        """Spell a number before its unit ("پنج کیلومتر", "دو ممیز پنج کیلومتر").

        Args:
            whole: Whole part of the number.
            fraction: Fractional digits, or empty string.
            noun: Unit noun.

        Returns:
            Spelled Persian quantity.
        """
        return self.spell_decimal(whole, fraction)

    def spell_range_start(self, n: int, noun: Noun) -> str:
        """Spell the first number of a range ("ده تا پانزده کیلومتر").

        Args:
            n: First number of the range.
            noun: Unit noun following the range.

        Returns:
            Spelled Persian cardinal.
        """
        return self.cardinal(n)

    def say_percent_range(self, low: str, high: str, word: str) -> str:
        """Say a percentage range with both endpoints spelled ("پنج تا ده درصد").

        Args:
            low: First endpoint, spelled.
            high: Second endpoint, spelled.
            word: Range word ("تا").

        Returns:
            Spoken Persian percentage range.
        """
        return f"{low} {word} {high} {self.percent}"

    def say_amount(self, whole: int, fraction: str, currency: CurrencyName) -> str:
        """Say a currency amount, normalizing Persian/Arabic-Indic fraction digits."""
        return super().say_amount(whole, fraction.translate(_DIGIT_TO_ASCII), currency)

    def say_scaled_amount(
        self, whole: int, fraction: str, scale: list[str], currency: CurrencyName
    ) -> str:
        """Say a scaled currency amount ("یک میلیون دلار", "هزار دلار").

        Args:
            whole: Whole part of the scaled number.
            fraction: Fractional digits without trailing zeros, or empty string.
            scale: Spoken scale words.
            currency: Currency name.

        Returns:
            Spoken Persian scaled currency amount.
        """
        normalized_fraction = fraction.translate(_DIGIT_TO_ASCII).rstrip("0")
        if whole == 1 and not normalized_fraction and scale and scale[0] == "هزار":
            return self.with_noun(" ".join(scale), currency.unit.other)
        return super().say_scaled_amount(whole, normalized_fraction, scale, currency)

    def is_sure(self, category: TransformCategory, context: Context) -> bool:
        """Whether Persian is sure enough of what was found to rewrite it.

        Args:
            category: The transform category.
            context: Matched text and surrounding words.

        Returns:
            ``True`` if the match should be expanded.
        """
        before = context.before or ""
        after = context.after or ""
        if category is TransformCategory.TIMES:
            if after in _AFTER_NOT_TIME:
                return False
            return context.is_range or before in _BEFORE_TIME or after in _AFTER_TIME
        if category is TransformCategory.DATES:
            # Solar/Lunar Hijri dates (e.g. "1405-01-15", "تاریخ 15/01/1405") have years
            # below 1600 and must not be spoken with Gregorian month names.
            year_part = (
                context.written[:4]
                if context.written[:4].isdigit()
                else context.written[-4:]
                if context.written[-4:].isdigit()
                else ""
            )
            if year_part and int(year_part) < 1600:
                return False
            if not context.written[:4].isdigit():
                return before in _DATE_CUES or after in _DATE_CUES
        if category is TransformCategory.ORDINALS:
            # "سال 2026م" uses "م" for میلادی (CE), not an ordinal suffix.
            if context.written.endswith("م") and not context.written.endswith(("ام", "\u200cام")):
                digits = context.written[:-1].translate(_DIGIT_TO_ASCII)
                if digits.isdigit() and (
                    before == "سال" or (len(digits) == 4 and 1200 <= int(digits) <= 2199)
                ):
                    return False
        if category is TransformCategory.NUMBERS:
            if context.is_range:
                return after in _RANGE_NOUNS
            if before in _VERSION_CUES and self.decimal in context.written:
                return False
            whole = context.written.partition(self.decimal)[0].translate(_DIGIT_TO_ASCII)
            if len(whole) > 1 and whole.startswith("0"):
                return False
            if whole == "1" and self.decimal not in context.written and after == "هزار":
                return False
        return super().is_sure(category, context)

    def say_date(self, date: datetime) -> str:
        """Say a Gregorian date in Persian ("پنج مارس دو هزار و بیست و شش").

        Args:
            date: Date to speak.

        Returns:
            Spoken Persian date.
        """
        day = "یکم" if date.day == 1 else self.cardinal(date.day)
        return f"{day} {self._months[date.month - 1]} {self.cardinal(date.year)}"

    def say_time(self, hour: int, minute: int) -> str:
        """Say a clock time in Persian ("چهارده و سی دقیقه", "نه").

        Args:
            hour: Hour from 0 to 23.
            minute: Minute from 0 to 59.

        Returns:
            Spoken Persian time.
        """
        if minute == 0:
            return self.cardinal(hour)
        return f"{self.cardinal(hour)} و {self.cardinal(minute)} دقیقه"

    def say_ordinal(self, n: int, gender: Gender | None, before_noun: bool) -> str:
        """Say a Persian ordinal ("اول", "سوم", "بیست و یکم", "سی‌ام").

        Args:
            n: Ordinal number.
            gender: Unused in Persian.
            before_noun: Unused in Persian.

        Returns:
            Spoken Persian ordinal.
        """
        if n == 1:
            return "اول"
        if n == 2:
            return "دوم"
        if n == 3:
            return "سوم"
        words = self.cardinal(n)
        if words.endswith("سه"):
            return words[:-2] + "سوم"
        if words.endswith("سی"):
            return words + "\u200cام"
        return words + "م"
