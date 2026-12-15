#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""English, for the transforms that write words."""

from datetime import datetime

from num2words import num2words

from pipecat.transcriptions.language import Language
from pipecat.utils.text.transforms.languages.base import (
    Currency,
    CurrencyLanguage,
    DateLanguage,
    EmailWords,
    NumberLanguage,
    Unit,
    UnitLanguage,
)


def _cardinal(n: int) -> str:
    return num2words(n, lang="en")


def _count(n: int, feminine: bool) -> str:
    return num2words(n, lang="en")


NUMBERS = {
    Language.EN: NumberLanguage(
        cardinal=_cardinal,
        count=_count,
        decimal=".",
        group=",",
        point="point",
        minus="minus",
        to="to",
        lakh_grouping=True,
    ),
}

PERCENT = {Language.EN: "percent"}

EMAIL = {
    Language.EN: EmailWords(at="at", dot="dot", underscore="underscore", dash="dash", plus="plus"),
}

CURRENCY = {
    Language.EN: CurrencyLanguage(
        currencies={
            "$": Currency("dollar", "dollars", "cent", "cents"),
            "€": Currency("euro", "euros", "cent", "cents"),
            "£": Currency("pound", "pounds", "penny", "pence"),
            "¥": Currency("yen", "yen"),
            "₹": Currency("rupee", "rupees", "paisa", "paise"),
            # Codes read as the currency they stand for, so "Rs 500" is rupees.
            # "INR" is left out: it is also the International Normalized Ratio
            # ("Patient INR 3.1 on warfarin"), and an unexpanded "INR 500" still
            # reads fine as letters.
            "Rs": Currency("rupee", "rupees", "paisa", "paise"),
        },
        codes=frozenset({"Rs"}),
        # Indian scales are always singular in speech, so "₹5 lakhs" reads "five
        # lakh rupees".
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
    ),
}

_UNITS = {
    "km": Unit("kilometer", "kilometers"),
    "kms": Unit("kilometer", "kilometers"),
    "m": Unit("meter", "meters"),
    "cm": Unit("centimeter", "centimeters"),
    "mm": Unit("millimeter", "millimeters"),
    "mi": Unit("mile", "miles"),
    "ft": Unit("foot", "feet"),
    "in": Unit("inch", "inches"),
    "yd": Unit("yard", "yards"),
    "kg": Unit("kilogram", "kilograms"),
    "kgs": Unit("kilogram", "kilograms"),
    "g": Unit("gram", "grams"),
    "mg": Unit("milligram", "milligrams"),
    "lb": Unit("pound", "pounds"),
    "lbs": Unit("pound", "pounds"),
    "oz": Unit("ounce", "ounces"),
    "l": Unit("liter", "liters"),
    "ml": Unit("milliliter", "milliliters"),
    "mph": Unit("mile per hour", "miles per hour"),
    "kph": Unit("kilometer per hour", "kilometers per hour"),
    "kmh": Unit("kilometer per hour", "kilometers per hour"),
    "gb": Unit("gigabyte", "gigabytes"),
    "mb": Unit("megabyte", "megabytes"),
    "kb": Unit("kilobyte", "kilobytes"),
    "tb": Unit("terabyte", "terabytes"),
    "hz": Unit("hertz", "hertz"),
    "khz": Unit("kilohertz", "kilohertz"),
    "mhz": Unit("megahertz", "megahertz"),
    "ghz": Unit("gigahertz", "gigahertz"),
    "hr": Unit("hour", "hours"),
    "hrs": Unit("hour", "hours"),
    "min": Unit("minute", "minutes"),
    "mins": Unit("minute", "minutes"),
    "sec": Unit("second", "seconds"),
    "secs": Unit("second", "seconds"),
}

# A time unit written after a slash makes the unit before it a rate: "km/h", "m/s",
# "MB/s".
_PER_UNITS = {
    "h": "hour",
    "hr": "hour",
    "hour": "hour",
    "s": "second",
    "sec": "second",
    "second": "second",
    "min": "minute",
    "minute": "minute",
}

UNITS = {
    Language.EN: UnitLanguage(
        units=_UNITS,
        per_units=_PER_UNITS,
        per="per",
        degree=Unit("degree", "degrees"),
        degree_scales={"C": "Celsius", "F": "Fahrenheit"},
    ),
}

_ORDINAL_SUFFIXES = {1: "st", 2: "nd", 3: "rd"}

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


def _ordinal(n: int) -> str:
    suffix = _ORDINAL_SUFFIXES.get(n % 10 if n % 100 not in (11, 12, 13) else 0, "th")
    return f"{n}{suffix}"


def _say_date(dt: datetime) -> str:
    # Read the year the way a date is said aloud ("nineteen ninety-nine"), not as
    # a cardinal quantity ("one thousand, nine hundred and ninety-nine").
    year_words = num2words(dt.year, lang="en", to="year")
    month = _MONTH_NAMES[dt.month - 1]
    day = _ordinal(dt.day)
    return f"{month} {day}, {year_words}"


DATES = {
    Language.EN: DateLanguage(day_first=False, say=_say_date),
}
