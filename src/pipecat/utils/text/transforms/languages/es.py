#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Spanish, for the transforms that write words.

Spain and part of Latin America write a decimal comma ("1.234,5"); Mexico, Central
America, the Caribbean, Peru and the United States write a decimal point
("1,234.5"). "$" is the dollar in Spain and the United States, and the peso where
the peso is the currency.
"""

import re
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

# Numbers


def _cardinal(n: int) -> str:
    # num2words writes "veintiuno mil" and "treinta y uno millones"; before "mil"
    # and the large scales the number shortens ("veintiún mil", "treinta y un millones").
    words = num2words(n, lang="es")
    words = re.sub(r"veintiuno(?= (?:mil|millones|billones)\b)", "veintiún", words)
    return re.sub(r"uno(?= (?:mil|millones|billones)\b)", "un", words)


def _count(n: int, feminine: bool) -> str:
    """Spell *n* as it is said before a noun ("un euro", "veintiuna libras")."""
    words = _cardinal(n)
    # Only the part after the millions agrees with the noun; the millions are
    # masculine ("doscientos millones de libras", "un millón doscientas mil libras").
    millions = re.match(r"(.*\b(?:millón|millones|billón|billones))(.*)$", words)
    head, tail = millions.groups() if millions else ("", words)
    if feminine:
        tail = re.sub(r"uno\b", "una", tail).replace("ientos", "ientas")
    else:
        tail = re.sub(r"uno\b", "un", re.sub(r"veintiuno\b", "veintiún", tail))
    return head + tail


_LARGE_SCALES = frozenset({"millón", "millones", "billón", "billones"})

_DECIMAL_COMMA = NumberLanguage(
    cardinal=_cardinal,
    count=_count,
    decimal=",",
    group=".",
    point="coma",
    minus="menos",
    to="a",
    agrees_with_noun=True,
    of="de",
    large_scales=_LARGE_SCALES,
)

_DECIMAL_POINT = NumberLanguage(
    cardinal=_cardinal,
    count=_count,
    decimal=".",
    group=",",
    point="punto",
    minus="menos",
    to="a",
    agrees_with_noun=True,
    of="de",
    large_scales=_LARGE_SCALES,
)

# Regions not listed write a decimal comma, as Spain does.
_DECIMAL_POINT_REGIONS = (
    Language.ES_419,
    Language.ES_CU,
    Language.ES_DO,
    Language.ES_GT,
    Language.ES_HN,
    Language.ES_MX,
    Language.ES_NI,
    Language.ES_PA,
    Language.ES_PE,
    Language.ES_PR,
    Language.ES_SV,
    Language.ES_US,
)

NUMBERS = {
    Language.ES: _DECIMAL_COMMA,
    **dict.fromkeys(_DECIMAL_POINT_REGIONS, _DECIMAL_POINT),
}

# Percentages

PERCENT = {Language.ES: "por ciento"}

# Email addresses

EMAIL = {
    Language.ES: EmailWords(
        at="arroba", dot="punto", underscore="guion bajo", dash="guion", plus="más"
    ),
}

# Currency

_DOLLAR = Currency("dólar", "dólares", "centavo", "centavos")
_PESO = Currency("peso", "pesos", "centavo", "centavos")

_CURRENCIES = {
    "$": _DOLLAR,
    "US$": _DOLLAR,
    "MX$": _PESO,
    "€": Currency("euro", "euros", "céntimo", "céntimos"),
    "£": Currency("libra", "libras", "penique", "peniques", feminine=True),
    "¥": Currency("yen", "yenes"),
    "₹": Currency("rupia", "rupias", "paisa", "paisas", feminine=True),
}

_SCALE_WORDS = {
    "mil": "mil",
    "millón": "millón",
    "millon": "millón",
    "millones": "millones",
    "billón": "billón",
    "billon": "billón",
    "billones": "billones",
}

# The symbol is written before the amount ("$42.50") or after it ("42,50 €").
_DOLLAR_CURRENCY = CurrencyLanguage(
    currencies=_CURRENCIES,
    codes=frozenset({"US$", "MX$"}),
    scale_words=_SCALE_WORDS,
    cents_joiner="con",
    symbol_after=True,
)

# Where "$" is the peso rather than the dollar, and "US$" is the dollar.
_PESO_CURRENCY = CurrencyLanguage(
    currencies={**_CURRENCIES, "$": _PESO},
    codes=_DOLLAR_CURRENCY.codes,
    scale_words=_SCALE_WORDS,
    cents_joiner="con",
    symbol_after=True,
)

_PESO_REGIONS = (
    Language.ES_AR,
    Language.ES_CL,
    Language.ES_CO,
    Language.ES_CU,
    Language.ES_DO,
    Language.ES_MX,
    Language.ES_UY,
)

CURRENCY = {
    Language.ES: _DOLLAR_CURRENCY,
    **dict.fromkeys(_PESO_REGIONS, _PESO_CURRENCY),
}

# Units


_KILOMETER = Unit("kilómetro", "kilómetros")
_KILOGRAM = Unit("kilogramo", "kilogramos")
_POUND = Unit("libra", "libras")
_KILOMETERS_PER_HOUR = Unit("kilómetro por hora", "kilómetros por hora")
_HOUR = Unit("hora", "horas")
_MINUTE = Unit("minuto", "minutos")
_SECOND = Unit("segundo", "segundos")

UNITS = {
    Language.ES: UnitLanguage(
        units={
            "km": _KILOMETER,
            "kms": _KILOMETER,
            "m": Unit("metro", "metros"),
            "cm": Unit("centímetro", "centímetros"),
            "mm": Unit("milímetro", "milímetros"),
            "mi": Unit("milla", "millas"),
            "ft": Unit("pie", "pies"),
            "in": Unit("pulgada", "pulgadas"),
            "yd": Unit("yarda", "yardas"),
            "kg": _KILOGRAM,
            "kgs": _KILOGRAM,
            "g": Unit("gramo", "gramos"),
            "mg": Unit("miligramo", "miligramos"),
            "lb": _POUND,
            "lbs": _POUND,
            "oz": Unit("onza", "onzas"),
            "l": Unit("litro", "litros"),
            "ml": Unit("mililitro", "mililitros"),
            "mph": Unit("milla por hora", "millas por hora"),
            "kph": _KILOMETERS_PER_HOUR,
            "kmh": _KILOMETERS_PER_HOUR,
            "gb": Unit("gigabyte", "gigabytes"),
            "mb": Unit("megabyte", "megabytes"),
            "kb": Unit("kilobyte", "kilobytes"),
            "tb": Unit("terabyte", "terabytes"),
            "hz": Unit("hercio", "hercios"),
            "khz": Unit("kilohercio", "kilohercios"),
            "mhz": Unit("megahercio", "megahercios"),
            "ghz": Unit("gigahercio", "gigahercios"),
            "hr": _HOUR,
            "hrs": _HOUR,
            "min": _MINUTE,
            "mins": _MINUTE,
            "sec": _SECOND,
            "secs": _SECOND,
        },
        per_units={
            "h": "hora",
            "hr": "hora",
            "hour": "hora",
            "s": "segundo",
            "sec": "segundo",
            "second": "segundo",
            "min": "minuto",
            "minute": "minuto",
        },
        per="por",
        degree=Unit("grado", "grados"),
        degree_scales={"C": "Celsius", "F": "Fahrenheit"},
    ),
}

# Dates

_MONTH_NAMES = (
    "enero",
    "febrero",
    "marzo",
    "abril",
    "mayo",
    "junio",
    "julio",
    "agosto",
    "septiembre",
    "octubre",
    "noviembre",
    "diciembre",
)


def _date(first_day: str) -> DateLanguage:
    """Say a date in Spanish ("diez de mayo de dos mil veintitrés").

    Args:
        first_day: How the first of the month is said: "uno" in Spain, "primero" in
            Latin America.
    """

    def say(dt: datetime) -> str:
        day = first_day if dt.day == 1 else _cardinal(dt.day)
        return f"{day} de {_MONTH_NAMES[dt.month - 1]} de {_cardinal(dt.year)}"

    return DateLanguage(day_first=True, say=say)


_LATIN_AMERICA = (
    Language.ES_419,
    Language.ES_AR,
    Language.ES_BO,
    Language.ES_CL,
    Language.ES_CO,
    Language.ES_CR,
    Language.ES_CU,
    Language.ES_DO,
    Language.ES_EC,
    Language.ES_GT,
    Language.ES_HN,
    Language.ES_MX,
    Language.ES_NI,
    Language.ES_PA,
    Language.ES_PE,
    Language.ES_PR,
    Language.ES_PY,
    Language.ES_SV,
    Language.ES_US,
    Language.ES_UY,
    Language.ES_VE,
)

# Spain says the first of the month "uno"; Latin America "primero".
DATES = {
    Language.ES: _date("uno"),
    **dict.fromkeys(_LATIN_AMERICA, _date("primero")),
}
