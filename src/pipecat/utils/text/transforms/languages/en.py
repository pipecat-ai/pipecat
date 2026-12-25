#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""English, for the transforms that write words."""

import copy
import re
from datetime import datetime

from num2words import num2words

from pipecat.transcriptions.language import Language
from pipecat.utils.text.transforms.languages.base import (
    Context,
    Currency,
    CurrencyName,
    EmailWords,
    Noun,
    SpokenLanguage,
    TemperatureScale,
    TransformCategory,
    Unit,
)

_ORDINAL_SUFFIXES = {1: "st", 2: "nd", 3: "rd"}

# A whole number written with lakh/crore grouping: two-digit groups before the last
# three digits ("12,50,000").
_LAKH_GROUPED = re.compile(r"\d{1,2}(?:,\d{2})+,\d{3}")

# Indexed by month - 1. Hardcoded rather than derived from strftime("%B"), which
# renders the month in the process's LC_TIME locale and would produce a
# mixed-language result alongside the English year and ordinal suffix.
_MONTH_NAMES = (
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
)


# Regions that write a numeric date day first ("05/10/2023" is 5 October), as CLDR
# has them. The others write the month first, as the United States does.
_DAY_FIRST_REGIONS = frozenset(
    {
        Language.EN_AU,
        Language.EN_GB,
        Language.EN_GH,
        Language.EN_HK,
        Language.EN_IE,
        Language.EN_IN,
        Language.EN_KE,
        Language.EN_NG,
        Language.EN_NZ,
        Language.EN_SG,
        Language.EN_TZ,
    }
)

# The words after "5m" that make it million ("5m users"), and after "5g" that make it
# the network generation. Before any other word they are meters and grams.
_NOT_A_UNIT_BEFORE = {
    "m": frozenset(
        {"users", "people", "customers", "subscribers", "followers", "downloads", "views"}
    ),
    "g": frozenset({"network", "networks", "coverage", "connection", "signal", "phone", "phones"}),
}
_METERS_OR_GRAMS = re.compile(r"\d([mg])\Z")


# The words beside "9:30" that make it a clock time. Without one it may be a verse, a
# score or a length ("John 3:16", "ran it in 9:58").
_BEFORE_TIME = frozenset(
    {"at", "by", "from", "to", "until", "till", "since", "before", "after", "around", "about"}
)
# "a" and "p" start "a.m." and "p.m.".
_AFTER_TIME = frozenset({"am", "pm", "a", "p", "to", "until", "till"})
# The words after it that make it something else whatever comes before.
_AFTER_NOT_TIME = frozenset({"ratio", "aspect", "long", "hours", "minutes", "seconds"})


class English(SpokenLanguage):
    """English, which writes every category but abbreviations."""

    language = Language.EN
    categories = frozenset(TransformCategory) - {TransformCategory.ABBREVIATIONS}

    decimal = "."
    group = ","
    lakh_grouping = True
    point = "point"
    minus = "minus"
    to = "to"

    percent = "percent"

    # Codes read as the currency they stand for, so "Rs 500" is rupees. "INR" is
    # left out: it is also the International Normalized Ratio ("Patient INR 3.1 on
    # warfarin"), and an unexpanded "INR 500" still reads fine as letters.
    currency_codes = {"Rs": Currency.RUPEE}
    currency_names = {
        Currency.DOLLAR: CurrencyName(Noun("dollar", "dollars"), Noun("cent", "cents")),
        Currency.EURO: CurrencyName(Noun("euro", "euros"), Noun("cent", "cents")),
        Currency.POUND: CurrencyName(Noun("pound", "pounds"), Noun("penny", "pence")),
        Currency.YEN: CurrencyName(Noun("yen", "yen")),
        Currency.RUPEE: CurrencyName(Noun("rupee", "rupees"), Noun("paisa", "paise")),
    }
    # Indian scales are always singular in speech, so "₹5 lakhs" reads "five lakh
    # rupees".
    scale_words = {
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
    scale_abbreviations = {
        "k": "thousand",
        "m": "million",
        "mn": "million",
        "b": "billion",
        "bn": "billion",
        "t": "trillion",
        "tn": "trillion",
        "cr": "crore",
    }
    cents_joiner = "and"

    unit_names = {
        Unit.KILOMETER: Noun("kilometer", "kilometers"),
        Unit.METER: Noun("meter", "meters"),
        Unit.CENTIMETER: Noun("centimeter", "centimeters"),
        Unit.MILLIMETER: Noun("millimeter", "millimeters"),
        Unit.MILE: Noun("mile", "miles"),
        Unit.FOOT: Noun("foot", "feet"),
        Unit.INCH: Noun("inch", "inches"),
        Unit.YARD: Noun("yard", "yards"),
        Unit.KILOGRAM: Noun("kilogram", "kilograms"),
        Unit.GRAM: Noun("gram", "grams"),
        Unit.MILLIGRAM: Noun("milligram", "milligrams"),
        Unit.POUND: Noun("pound", "pounds"),
        Unit.OUNCE: Noun("ounce", "ounces"),
        Unit.LITER: Noun("liter", "liters"),
        Unit.MILLILITER: Noun("milliliter", "milliliters"),
        Unit.MILES_PER_HOUR: Noun("mile per hour", "miles per hour"),
        Unit.KILOMETERS_PER_HOUR: Noun("kilometer per hour", "kilometers per hour"),
        Unit.KILOBYTE: Noun("kilobyte", "kilobytes"),
        Unit.MEGABYTE: Noun("megabyte", "megabytes"),
        Unit.GIGABYTE: Noun("gigabyte", "gigabytes"),
        Unit.TERABYTE: Noun("terabyte", "terabytes"),
        Unit.HERTZ: Noun("hertz", "hertz"),
        Unit.KILOHERTZ: Noun("kilohertz", "kilohertz"),
        Unit.MEGAHERTZ: Noun("megahertz", "megahertz"),
        Unit.GIGAHERTZ: Noun("gigahertz", "gigahertz"),
        Unit.HOUR: Noun("hour", "hours"),
        Unit.MINUTE: Noun("minute", "minutes"),
        Unit.SECOND: Noun("second", "seconds"),
        Unit.DEGREE: Noun("degree", "degrees"),
    }
    per = "per"
    temperature_scales = {
        TemperatureScale.CELSIUS: "Celsius",
        TemperatureScale.FAHRENHEIT: "Fahrenheit",
    }

    email_words = EmailWords(at="at", dot="dot", underscore="underscore", dash="dash", plus="plus")

    day_first = False

    ordinal_marks = {"st": None, "nd": None, "rd": None, "th": None}

    def __init__(self, region: Language):
        """Initialize English for one of its regions.

        Args:
            region: ``Language.EN`` or one of its regional variants.
        """
        super().__init__(region)
        self.day_first = region in _DAY_FIRST_REGIONS
        self._says_lakh = False

    def for_grouping(self, whole: str) -> SpokenLanguage:
        """English that says lakh and crore, for a number grouped in them ("1,00,000")."""
        if not _LAKH_GROUPED.fullmatch(whole):
            return self
        says_lakh = copy.copy(self)
        says_lakh._says_lakh = True
        return says_lakh

    def cardinal(self, n: int) -> str:
        """Spell a whole number ("forty-two"), in lakh and crore if it is grouped in them."""
        if self._says_lakh:
            try:
                return num2words(n, lang="en_IN")
            except OverflowError:
                # num2words' Indian English stops below 10^10 (a thousand crore).
                pass
        return super().cardinal(n)

    def is_sure(self, category: TransformCategory, context: Context) -> bool:
        """Whether English is sure enough to say what was found.

        It isn't for a number after "version" ("version 2.10"), a time
        without a cue such as "at" or "pm" ("John 3:16") unless it is a range, or "5m" and "5g" before a word
        that makes them million or the network generation ("5m users",
        "5g networks").
        """
        before = (context.before or "").lower()
        after = (context.after or "").lower()
        if category is TransformCategory.NUMBERS and before in {"version", "v", "ver"}:
            return False
        if category is TransformCategory.TIMES:
            is_time = context.is_range or before in _BEFORE_TIME or after in _AFTER_TIME
            return is_time and after not in _AFTER_NOT_TIME
        if category is TransformCategory.UNITS:
            unit = _METERS_OR_GRAMS.search(context.written)
            return unit is None or after not in _NOT_A_UNIT_BEFORE[unit[1]]
        return super().is_sure(category, context)

    def say_date(self, date: datetime) -> str:
        """Say a date ("May 10th, twenty twenty-three")."""
        # Read the year the way a date is said aloud ("nineteen ninety-nine"), not as
        # a cardinal quantity ("one thousand, nine hundred and ninety-nine").
        year = num2words(date.year, lang="en", to="year")
        day = date.day
        suffix = _ORDINAL_SUFFIXES.get(day % 10 if day % 100 not in (11, 12, 13) else 0, "th")
        return f"{_MONTH_NAMES[date.month - 1]} {day}{suffix}, {year}"

    def say_time(self, hour: int, minute: int) -> str:
        """Say a clock time ("nine oh five", "nine o'clock", "fourteen hundred", "midnight")."""
        if hour == 0 and minute == 0:
            return "midnight"
        if minute == 0:
            # A 24-hour time on the hour is "fourteen hundred".
            on_the_hour = "hundred" if hour > 12 else "o'clock"
            return f"{self.cardinal(hour)} {on_the_hour}"
        oh = "oh " if minute < 10 else ""
        return f"{self.cardinal(hour)} {oh}{self.cardinal(minute)}"
