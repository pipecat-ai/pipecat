#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""What a language provides to the transforms that write words.

A language is a :class:`SpokenLanguage` subclass. The transforms find what to
rewrite in the text (an amount, a quantity, a date) and ask the language how to say
it. The base class says it the way most languages do; a language sets the words
and conventions it writes with, and overrides a method only where its grammar
differs. A language that reads a category with its own code or library overrides
:meth:`SpokenLanguage.rewrite` instead.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from enum import Enum

from num2words import num2words

from pipecat.transcriptions.language import Language
from pipecat.utils.text.transforms._amount import grouped_digits


class TransformCategory(Enum):
    """What a language can write words for, one per transform.

    Each value is the name of the transform that writes the category.
    """

    NUMBERS = "expand_numbers"
    PERCENTAGES = "expand_percentages"
    CURRENCY = "expand_currency"
    UNITS = "expand_units"
    EMAIL = "email_to_speech"
    DATES = "normalize_dates"


class Gender(Enum):
    """The grammatical gender of a noun, where a number agrees with it."""

    MASCULINE = "masculine"
    FEMININE = "feminine"
    NEUTER = "neuter"


class PluralCategory(Enum):
    """A plural category, as CLDR names them.

    A language puts each number in one of these, and a noun has a form for each
    category the language uses.
    """

    ZERO = "zero"
    ONE = "one"
    TWO = "two"
    FEW = "few"
    MANY = "many"
    OTHER = "other"


class Currency(Enum):
    """A currency the currency transform reads, by its spoken name.

    Countries that share a currency's name share its member: the Mexican and the
    Argentine peso are both :attr:`PESO`.
    """

    DOLLAR = "dollar"
    PESO = "peso"
    EURO = "euro"
    POUND = "pound"
    YEN = "yen"
    RUPEE = "rupee"


class Unit(Enum):
    """A unit the units transform reads."""

    KILOMETER = "kilometer"
    METER = "meter"
    CENTIMETER = "centimeter"
    MILLIMETER = "millimeter"
    MILE = "mile"
    FOOT = "foot"
    INCH = "inch"
    YARD = "yard"
    KILOGRAM = "kilogram"
    GRAM = "gram"
    MILLIGRAM = "milligram"
    POUND = "pound"
    OUNCE = "ounce"
    LITER = "liter"
    MILLILITER = "milliliter"
    MILES_PER_HOUR = "miles_per_hour"
    KILOMETERS_PER_HOUR = "kilometers_per_hour"
    KILOBYTE = "kilobyte"
    MEGABYTE = "megabyte"
    GIGABYTE = "gigabyte"
    TERABYTE = "terabyte"
    HERTZ = "hertz"
    KILOHERTZ = "kilohertz"
    MEGAHERTZ = "megahertz"
    GIGAHERTZ = "gigahertz"
    HOUR = "hour"
    MINUTE = "minute"
    SECOND = "second"
    DEGREE = "degree"


class TemperatureScale(Enum):
    """A temperature scale, by the letter written after a degree sign."""

    CELSIUS = "C"
    FAHRENHEIT = "F"


@dataclass(frozen=True)
class Noun:
    """A noun's forms, one per plural category the language uses.

    Parameters:
        one: The form for :attr:`PluralCategory.ONE` ("dollar").
        other: The form for :attr:`PluralCategory.OTHER` ("dollars"), and for any
            category without a form of its own.
        gender: The noun's gender, where a number agrees with it, or ``None``.
        zero: The form for :attr:`PluralCategory.ZERO`.
        two: The form for :attr:`PluralCategory.TWO`.
        few: The form for :attr:`PluralCategory.FEW`.
        many: The form for :attr:`PluralCategory.MANY`.
    """

    one: str
    other: str
    gender: Gender | None = None
    zero: str | None = None
    two: str | None = None
    few: str | None = None
    many: str | None = None

    def form(self, category: PluralCategory) -> str:
        """The noun's form for a plural category."""
        return getattr(self, category.value) or self.other


@dataclass(frozen=True)
class CurrencyName:
    """How a language names a currency and its subunit.

    Parameters:
        unit: The currency ("dollar").
        subunit: The subunit ("cent"), or ``None`` when the currency has none spoken.
    """

    unit: Noun
    subunit: Noun | None = None


@dataclass(frozen=True)
class EmailWords:
    """How a language says the symbols of an email address.

    Parameters:
        at: The word for "@" ("at").
        dot: The word for "." ("dot").
        underscore: The word for "_" ("underscore").
        dash: The word for "-" ("dash").
        plus: The word for "+" ("plus").
    """

    at: str
    dot: str
    underscore: str
    dash: str
    plus: str


CURRENCY_SYMBOLS: Mapping[str, Currency] = {
    "$": Currency.DOLLAR,
    "€": Currency.EURO,
    "£": Currency.POUND,
    "¥": Currency.YEN,
    "₹": Currency.RUPEE,
}
"""The currency each symbol is read as, unless a language reads it otherwise."""


class SpokenLanguage:
    """A language the transforms that write words can write.

    A subclass sets :attr:`language`, the :attr:`categories` it writes, and the
    attributes those categories read; it is registered with
    :func:`~pipecat.utils.text.transforms.languages.register_language`. The
    transforms create one instance per region, given as *region*, so a subclass
    can set attributes in ``__init__`` that differ by region.

    Attributes a category reads:

    - Every category but email: :attr:`decimal`, :attr:`group`, :attr:`point`,
      :attr:`minus` and :attr:`to`.
    - Percentages: :attr:`percent`.
    - Currency: :attr:`currency_names`, :attr:`scale_words` and
      :attr:`cents_joiner`.
    - Units: :attr:`unit_names`, :attr:`per` and :attr:`temperature_scales`.
    - Email: :attr:`email_words`.
    - Dates: :attr:`day_first` and :meth:`say_date`.

    Example::

        class Italian(SpokenLanguage):
            language = Language.IT
            categories = frozenset({TransformCategory.PERCENTAGES})
            decimal, group = ",", "."
            point, minus, to = "virgola", "meno", "a"
            percent = "per cento"

        register_language(Italian)
    """

    language: Language
    """The language, or the region, the class writes."""

    categories: frozenset[TransformCategory] = frozenset()
    """The categories the language writes. Text in any other is left unchanged."""

    # Numbers

    decimal: str
    """The decimal separator written in a number (``"."`` or ``","``)."""

    group: str
    """The thousands separator written in a number."""

    lakh_grouping: bool = False
    """Whether a number may also be grouped in lakhs and crores ("1,00,000")."""

    point: str
    """The word read between a number's whole part and its fraction."""

    minus: str
    """The word for a minus sign."""

    to: str
    """The word a range's dash is read as."""

    # Percentages

    percent: str
    """The word for the percent sign."""

    # Currency

    currency_symbols: Mapping[str, Currency] = CURRENCY_SYMBOLS
    """The currency each symbol is read as."""

    currency_codes: Mapping[str, Currency] = {}
    """The currency each code is read as ("Rs", "US$"). A code starts at a word
    boundary, is matched case-sensitively and may end with a dot ("Rs. 500")."""

    currency_names: Mapping[Currency, CurrencyName] = {}
    """How the language names each currency it reads. A symbol or code of a
    currency without a name is left unchanged."""

    scale_words: Mapping[str, str] = {}
    """Scale words written after an amount ("$2.5 billion"), lowercase, with how
    each is said."""

    scale_abbreviations: Mapping[str, str] = {}
    """Scale abbreviations written directly after an amount ("$2.5bn"), lowercase,
    with how each is said."""

    cents_joiner: str
    """The word between an amount's units and its subunits ("and")."""

    symbol_after: bool = False
    """Whether an amount may also be written before its symbol ("42,50 €")."""

    # Units

    unit_names: Mapping[Unit, Noun] = {}
    """How the language names each unit it reads. A unit without a name is left
    unchanged."""

    per: str
    """The word that joins a rate's units ("per")."""

    temperature_scales: Mapping[TemperatureScale, str] = {}
    """How each temperature scale is said after "degrees"."""

    # Email addresses

    email_words: EmailWords

    # Dates

    day_first: bool
    """Whether a numeric date puts the day before the month ("05/10/2023" is 5
    October)."""

    def __init__(self, region: Language):
        """Initialize the language for one of its regions.

        Args:
            region: The region of the text: :attr:`language` itself, or one of its
                regional variants (``Language.ES_MX`` for ``Language.ES``).
        """
        self.region = region

    @property
    def grouped_digits(self) -> str:
        """Regex fragment for a whole number, grouped or not."""
        return grouped_digits(self.group, lakh=self.lakh_grouping)

    async def rewrite(self, category: TransformCategory, text: str) -> str | None:
        """Rewrite a category with the language's own code instead of the transform's.

        Override this to read a category with a library of the language's own. The
        base class leaves every category to the transforms. The transform's options
        don't apply to text rewritten here.

        Args:
            category: The category to rewrite.
            text: The text to rewrite.

        Returns:
            The rewritten text, or ``None`` to let the transform rewrite it.
        """
        return None

    # Numbers

    def cardinal(self, n: int) -> str:
        """Spell a whole number ("forty-two")."""
        return num2words(n, lang=self.language.value)

    def count(self, n: int, gender: Gender | None) -> str:
        """Spell a whole number said before a noun of *gender*.

        Spells it as :meth:`cardinal` does; a language where a number agrees with
        its noun overrides this ("una libra").
        """
        return self.cardinal(n)

    def plural_category(self, n: int, fraction: str = "") -> PluralCategory:
        """The plural category of a number, given its whole part and fraction digits.

        A bare one is :attr:`PluralCategory.ONE`, and any other number, a decimal
        such as "1.0" included, is :attr:`PluralCategory.OTHER`.
        """
        return PluralCategory.ONE if n == 1 and not fraction else PluralCategory.OTHER

    def spell_decimal(self, whole: int, fraction: str = "") -> str:
        """Spell a whole part and the digits of a fraction, one at a time.

        ``spell_decimal(2, "05")`` is ``"two point zero five"``. Trailing zeros of
        *fraction* are read; strip them first to leave them out.
        """
        words = self.cardinal(whole)
        if fraction:
            digits = " ".join(self.cardinal(int(d)) for d in fraction)
            words = f"{words} {self.point} {digits}"
        return words

    def with_noun(self, number: str, noun: str) -> str:
        """Put a number, spelled or as written, before its noun."""
        return f"{number} {noun}"

    def spell_quantity(self, n: int, noun: Noun) -> str | None:
        """Spell a whole number written in digits before a unit, or ``None`` to keep the digits.

        Keeps the digits for the TTS service to read; a language where a number
        agrees with its noun spells it in agreement ("doscientas millas").
        """
        return None

    def spell_range_start(self, n: int, noun: Noun) -> str | None:
        """Spell the first number of a range whose noun follows the second, or ``None``.

        The number doesn't come right before its noun ("una a dos millas"), so it
        may be said differently from :meth:`spell_quantity`. Keeps the digits.
        """
        return None

    # Percentages

    def say_percent(self, whole: int, fraction: str) -> str:
        """Say a percentage, given its whole part and the fraction digits to read."""
        return f"{self.spell_decimal(whole, fraction)} {self.percent}"

    # Currency

    def say_amount(self, whole: int, fraction: str, currency: CurrencyName) -> str:
        """Say an amount of a currency ("forty-two dollars and fifty cents").

        Args:
            whole: The whole units.
            fraction: The digits written after the decimal separator, or ``""``.
            currency: The currency's name.

        Returns:
            The spoken amount.
        """
        unit = currency.unit
        result = self.with_noun(
            self.count(whole, unit.gender), unit.form(self.plural_category(whole))
        )
        subunit = currency.subunit
        if not fraction or not subunit:
            return result
        cents = int(fraction[:2].ljust(2, "0"))
        if cents > 0:
            spoken_cents = self.count(cents, subunit.gender)
            cent = subunit.form(self.plural_category(cents))
            return f"{result} {self.cents_joiner} {spoken_cents} {cent}"
        if fraction.strip("0"):
            # No whole cents but a non-zero fraction ("$0.0085"): "zero dollars" would
            # misstate the price, so read the amount as a decimal.
            decimal = self.spell_decimal(whole, fraction.rstrip("0"))
            return self.with_noun(decimal, unit.form(PluralCategory.OTHER))
        return result

    def say_scaled_amount(
        self, whole: int, fraction: str, scale: list[str], currency: CurrencyName
    ) -> str:
        """Say an amount written with scale words ("$2.5 billion").

        The fraction belongs to the scaled number, and the currency is plural:
        "two point five billion dollars".

        Args:
            whole: The whole part of the scaled number.
            fraction: Its fraction digits, without trailing zeros, or ``""``.
            scale: The spoken scale words, in order.
            currency: The currency's name.

        Returns:
            The spoken amount.
        """
        unit = currency.unit
        number = self.spell_decimal(whole, fraction) if fraction else self.count(whole, unit.gender)
        return self.with_noun(f"{number} {' '.join(scale)}", unit.form(PluralCategory.OTHER))

    # Dates

    def say_date(self, date: datetime) -> str:
        """Say a date ("May 10th, twenty twenty-three").

        Raises:
            NotImplementedError: A language that writes dates implements it.
        """
        raise NotImplementedError(f"{type(self).__name__} doesn't say dates")
