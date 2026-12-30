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
from dataclasses import replace
from datetime import datetime

from num2words import num2words

from pipecat.transcriptions.language import Language
from pipecat.utils.text.transforms.languages.base import (
    CURRENCY_SYMBOLS,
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

# Regions not listed write a decimal comma, as Spain does.
_DECIMAL_POINT_REGIONS = frozenset(
    {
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
    }
)

# Where "$" is the peso rather than the dollar, and "US$" is the dollar.
_PESO_REGIONS = frozenset(
    {
        Language.ES_AR,
        Language.ES_CL,
        Language.ES_CO,
        Language.ES_CU,
        Language.ES_DO,
        Language.ES_MX,
        Language.ES_UY,
    }
)

# Regions that write a numeric date month first ("05/10/2023" is May 10), as CLDR has them.
_MONTH_FIRST_REGIONS = frozenset({Language.ES_PA, Language.ES_PR})

# Spain says the first of the month "uno"; Latin America "primero".
_LATIN_AMERICA = frozenset(
    {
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
    }
)

# A number that ends in one of these takes "de" before its noun ("un millón de
# euros"), and is masculine whatever the noun ("doscientos millones de libras").
_LARGE_SCALES = frozenset({"millón", "millones", "billón", "billones"})

# The singular of each plural scale, said after an amount of one ("$1 millones" is
# "un millón de dólares").
_SINGULAR_SCALES = {"millones": "millón", "billones": "billón"}

# Said without a number when the amount is one ("$1 mil" is "mil dólares").
_SCALES_WITHOUT_ONE = frozenset({"mil"})

_SPACED_MI = re.compile(r"\d\s+mi\Z", re.IGNORECASE)

# The words that often follow a number or an ordinal without being its noun ("1.º de mayo", "quedó
# 3.º y ganó"), before which it keeps its full form.
_NOT_ORDINAL_NOUNS = frozenset(
    {
        "a", "al", "ante", "con", "contra", "de", "del", "desde", "en", "entre", "hasta",
        "para", "por", "sin", "sobre", "tras", "e", "ni", "o", "u", "y", "pero", "aunque",
        "como", "cuando", "donde", "porque", "que", "si", "el", "la", "los", "las", "se",
        "es", "era", "fue", "está", "ahora", "antes", "aún", "ayer", "después", "hoy", "luego",
        "mañana", "más", "muy", "no", "también", "todavía", "ya",
    }
)  # fmt: skip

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


def _masculine(one: str, other: str) -> Noun:
    return Noun(one, other, Gender.MASCULINE)


def _feminine(one: str, other: str) -> Noun:
    return Noun(one, other, Gender.FEMININE)


# The words beside "9:30" that make it a clock time ("a las 9:30", "9:30 pm"). Without
# one it may be a verse, a score or a length ("Juan 3:16").
_ARTICLES_OF_HOURS = frozenset({"la", "las"})
_BEFORE_TIME = frozenset({"a", "de", "desde", "hasta", "sobre"})
# "a" and "p" start "a. m." and "p. m.", and "a" joins two times ("9:00 a 17:30").
_AFTER_TIME = frozenset({"am", "pm", "a", "p"})
# A length, unless an article says otherwise ("a las 9:30 horas").
_AFTER_LENGTH = frozenset({"horas", "minutos", "segundos"})


class Spanish(SpokenLanguage):
    """Spanish, which writes every category but abbreviations, by region."""

    language = Language.ES
    categories = frozenset(TransformCategory) - {TransformCategory.ABBREVIATIONS}

    # A bot may write "$1,500" or "$1.500" whatever the region.
    mixes_separators = True
    minus = "menos"
    to = "a"

    percent = "por ciento"

    currency_codes = {
        "US$": Currency.DOLLAR,
        "MX$": Currency.PESO,
        "USD": Currency.DOLLAR,
        "MXN": Currency.PESO,
    }
    currency_names = {
        Currency.DOLLAR: CurrencyName(
            _masculine("dólar", "dólares"), _masculine("centavo", "centavos")
        ),
        Currency.PESO: CurrencyName(_masculine("peso", "pesos"), _masculine("centavo", "centavos")),
        Currency.EURO: CurrencyName(_masculine("euro", "euros"), _masculine("céntimo", "céntimos")),
        Currency.POUND: CurrencyName(
            _feminine("libra", "libras"), _masculine("penique", "peniques")
        ),
        Currency.YEN: CurrencyName(_masculine("yen", "yenes")),
        Currency.RUPEE: CurrencyName(_feminine("rupia", "rupias"), _masculine("paisa", "paisas")),
    }
    scale_words = {
        "mil": "mil",
        "millón": "millón",
        "millon": "millón",
        "millones": "millones",
        "billón": "billón",
        "billon": "billón",
        "billones": "billones",
    }
    currency_linker = "de"
    cents_joiner = "con"
    symbol_after = True
    # Spanish style groups thousands with a space as well: "1 234,50 €".
    space_grouped_amounts = True

    unit_names = {
        Unit.KILOMETER: _masculine("kilómetro", "kilómetros"),
        Unit.METER: _masculine("metro", "metros"),
        Unit.CENTIMETER: _masculine("centímetro", "centímetros"),
        Unit.MILLIMETER: _masculine("milímetro", "milímetros"),
        Unit.MILE: _feminine("milla", "millas"),
        Unit.FOOT: _masculine("pie", "pies"),
        Unit.INCH: _feminine("pulgada", "pulgadas"),
        Unit.YARD: _feminine("yarda", "yardas"),
        Unit.KILOGRAM: _masculine("kilogramo", "kilogramos"),
        Unit.GRAM: _masculine("gramo", "gramos"),
        Unit.MILLIGRAM: _masculine("miligramo", "miligramos"),
        Unit.POUND: _feminine("libra", "libras"),
        Unit.OUNCE: _feminine("onza", "onzas"),
        Unit.LITER: _masculine("litro", "litros"),
        Unit.MILLILITER: _masculine("mililitro", "mililitros"),
        Unit.MILES_PER_HOUR: _feminine("milla por hora", "millas por hora"),
        Unit.KILOMETERS_PER_HOUR: _masculine("kilómetro por hora", "kilómetros por hora"),
        Unit.KILOBYTE: _masculine("kilobyte", "kilobytes"),
        Unit.MEGABYTE: _masculine("megabyte", "megabytes"),
        Unit.GIGABYTE: _masculine("gigabyte", "gigabytes"),
        Unit.TERABYTE: _masculine("terabyte", "terabytes"),
        Unit.KILOBITS_PER_SECOND: _masculine("kilobit por segundo", "kilobits por segundo"),
        Unit.MEGABITS_PER_SECOND: _masculine("megabit por segundo", "megabits por segundo"),
        Unit.GIGABITS_PER_SECOND: _masculine("gigabit por segundo", "gigabits por segundo"),
        Unit.TERABITS_PER_SECOND: _masculine("terabit por segundo", "terabits por segundo"),
        Unit.HERTZ: _masculine("hercio", "hercios"),
        Unit.KILOHERTZ: _masculine("kilohercio", "kilohercios"),
        Unit.MEGAHERTZ: _masculine("megahercio", "megahercios"),
        Unit.GIGAHERTZ: _masculine("gigahercio", "gigahercios"),
        Unit.HOUR: _feminine("hora", "horas"),
        Unit.MINUTE: _masculine("minuto", "minutos"),
        Unit.SECOND: _masculine("segundo", "segundos"),
        Unit.DEGREE: _masculine("grado", "grados"),
    }
    # Spanish writes a space before these too ("200 g", "1,75 m").
    spaced_units = frozenset({Unit.METER, Unit.GRAM, Unit.LITER})
    per = "por"
    temperature_scales = {
        TemperatureScale.CELSIUS: "Celsius",
        TemperatureScale.FAHRENHEIT: "Fahrenheit",
    }

    email_words = EmailWords(
        at="arroba", dot="punto", underscore="guion bajo", dash="guion", plus="más"
    )

    day_first = True

    ordinal_marks = {
        "º": Gender.MASCULINE,
        ".º": Gender.MASCULINE,
        "er": Gender.MASCULINE,
        ".er": Gender.MASCULINE,
        "ª": Gender.FEMININE,
        ".ª": Gender.FEMININE,
    }

    def __init__(self, region: Language):
        """Initialize Spanish for one of its regions.

        Args:
            region: ``Language.ES`` or one of its regional variants.
        """
        super().__init__(region)
        if region in _DECIMAL_POINT_REGIONS:
            self.decimal, self.group, self.point = ".", ",", "punto"
        else:
            self.decimal, self.group, self.point = ",", ".", "coma"
        if region in _PESO_REGIONS:
            self.currency_symbols = {**CURRENCY_SYMBOLS, "$": Currency.PESO}
        self.day_first = region not in _MONTH_FIRST_REGIONS
        self._first_day = "primero" if region in _LATIN_AMERICA else "uno"

    def is_sure(self, category: TransformCategory, context: Context) -> bool:
        """Whether Spanish is sure enough to say what was found.

        It isn't for "mi" after a space and before a noun, where it is "my" rather than
        miles ("En 2020 mi padre"), or for a number before a noun whose gender it would
        have to agree with ("21 personas", "200 personas"), or for a time without a cue
        such as "las" or "pm" ("Juan 3:16") unless it is a range.
        """
        if category is TransformCategory.TIMES:
            before, after = (context.before or "").lower(), (context.after or "").lower()
            is_time = context.is_range or before in _BEFORE_TIME or after in _AFTER_TIME
            return before in _ARTICLES_OF_HOURS or (is_time and after not in _AFTER_LENGTH)
        if category is TransformCategory.NUMBERS and not context.is_range:
            return not (
                self.precedes_noun(context.after) and self._agrees(context.written, context.after)
            )
        if category is TransformCategory.UNITS and _SPACED_MI.search(context.written):
            return not self.precedes_noun(context.after)
        return super().is_sure(category, context)

    def _agrees(self, written: str, noun: str | None) -> bool:
        """Whether a number, as written, may be said differently before *noun*.

        "21" and "200" may, before a noun whose gender isn't known. "200" isn't before
        "euros", which is masculine.
        """
        whole = written.replace(self.group, "")
        if not whole.isdigit():
            # A decimal doesn't agree.
            return False
        said = self.cardinal(int(whole))
        units = [currency.unit for currency in self.currency_names.values()]
        genders = {u.gender for u in units if noun in (u.one, u.other)} or set(Gender)
        return any(self.count(int(whole), gender) != said for gender in genders)

    def cardinal(self, n: int) -> str:
        """Spell a whole number ("veintiún mil")."""
        # num2words writes "veintiuno mil" and "treinta y uno millones"; before "mil"
        # and the large scales the number shortens ("veintiún mil", "treinta y un millones").
        words = num2words(n, lang="es")
        words = re.sub(r"veintiuno(?= (?:mil|millones|billones)\b)", "veintiún", words)
        return re.sub(r"uno(?= (?:mil|millones|billones)\b)", "un", words)

    def count(self, n: int, gender: Gender | None) -> str:
        """Spell a number as it is said before a noun ("un euro", "veintiuna libras")."""
        words = self.cardinal(n)
        # Only the part after the millions agrees with the noun; the millions are
        # masculine ("doscientos millones de libras", "un millón doscientas mil libras").
        millions = re.match(r"(.*\b(?:millón|millones|billón|billones))(.*)$", words)
        head, tail = millions.groups() if millions else ("", words)
        if gender is Gender.FEMININE:
            tail = re.sub(r"uno\b", "una", tail).replace("ientos", "ientas")
        else:
            tail = re.sub(r"uno\b", "un", re.sub(r"veintiuno\b", "veintiún", tail))
        return head + tail

    def with_noun(self, number: str, noun: str) -> str:
        """Put a number before its noun, with "de" after a large scale ("un millón de euros")."""
        if number.rpartition(" ")[2] in _LARGE_SCALES:
            return f"{number} de {noun}"
        return f"{number} {noun}"

    def spell_quantity(self, whole: int, fraction: str, noun: Noun) -> str | None:
        """Spell a whole number in agreement with its unit ("una milla", "doscientas millas").

        A decimal is kept for the TTS service to read.
        """
        return None if fraction else self.count(whole, noun.gender)

    def spell_range_start(self, n: int, noun: Noun) -> str:
        """Spell a range's first number in agreement with the noun after the second.

        A masculine number keeps its full form, since its noun doesn't follow it
        ("uno a dos kilómetros", "una a dos millas").
        """
        return self.count(n, noun.gender) if noun.gender is Gender.FEMININE else self.cardinal(n)

    def say_scaled_amount(
        self, whole: int, fraction: str, scale: list[str], currency: CurrencyName
    ) -> str:
        """Say an amount written with scale words ("dos coma cinco millones de dólares")."""
        if whole == 1 and not fraction:
            # A range writes its scale once and shares it ("$1-2 millones"), so an
            # amount of one may carry a plural scale.
            scale = [_SINGULAR_SCALES.get(scale[0], scale[0]), *scale[1:]]
            if scale[0] in _SCALES_WITHOUT_ONE:
                return self.with_noun(" ".join(scale), currency.unit.form(PluralCategory.OTHER))
        if scale[-1] in _LARGE_SCALES:
            # A large scale comes between the number and the noun, so the number
            # agrees with the scale ("doscientos millones de libras").
            currency = replace(currency, unit=replace(currency.unit, gender=Gender.MASCULINE))
        return super().say_scaled_amount(whole, fraction, scale, currency)

    def say_date(self, date: datetime) -> str:
        """Say a date ("diez de mayo de dos mil veintitrés")."""
        day = self._first_day if date.day == 1 else self.cardinal(date.day)
        return f"{day} de {_MONTH_NAMES[date.month - 1]} de {self.cardinal(date.year)}"

    def say_time(self, hour: int, minute: int) -> str:
        """Say a clock time ("catorce y treinta", "una en punto")."""
        # Hours are feminine, after "las horas": "la una", "las veintiuna".
        hours = self.count(hour, Gender.FEMININE)
        if minute == 0:
            return f"{hours} en punto"
        return f"{hours} y {self.cardinal(minute)}"

    def precedes_noun(self, following: str | None) -> bool:
        """Whether the word after an ordinal is its noun ("1.º piso", not "1.º de mayo")."""
        return following is not None and following.lower() not in _NOT_ORDINAL_NOUNS

    def say_ordinal(self, n: int, gender: Gender | None, before_noun: bool) -> str:
        """Say an ordinal in agreement with its mark ("tercera", "primer piso")."""
        words = num2words(n, lang="es", to="ordinal")
        # num2words misspells these two ("décimoprimero", "décimosegundo").
        words = words.replace("décimoprimero", "undécimo").replace("décimosegundo", "duodécimo")
        if gender is Gender.FEMININE:
            # Every word agrees: "vigésima primera".
            return re.sub(r"o\b", "a", words)
        if before_noun:
            # Shortened before a masculine noun: "primer piso", "tercer puesto".
            return re.sub(r"\b(prim|terc)ero$", r"\1er", words)
        return words
