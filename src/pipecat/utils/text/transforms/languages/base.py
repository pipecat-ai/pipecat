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

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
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
    TIMES = "normalize_times"
    ORDINALS = "expand_ordinals"
    ABBREVIATIONS = "expand_abbreviations"


class Gender(Enum):
    """The grammatical gender of a noun, where a number agrees with it."""

    MASCULINE = "masculine"
    FEMININE = "feminine"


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
    LIRA = "lira"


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
    MILLISECOND = "millisecond"
    DEGREE = "degree"
    VOLT = "volt"
    KILOWATT = "kilowatt"
    KILOWATT_HOUR = "kilowatt_hour"
    SQUARE_CENTIMETER = "square_centimeter"
    SQUARE_METER = "square_meter"
    SQUARE_KILOMETER = "square_kilometer"
    CUBIC_METER = "cubic_meter"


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
        domains: How a part of the domain is said, by the part as written in
            lowercase ("com": "kom"). A part not listed is left as written.
    """

    at: str
    dot: str
    underscore: str
    dash: str
    plus: str
    domains: Mapping[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class Context:
    """Something a transform found to read, with what surrounds it.

    Parameters:
        written: What was found, as written ("9:05", "5m", "3rd").
        before: The word right before it, or ``None``.
        after: The word right after it (and after its suffix), or ``None``.
        suffix: The suffix written right after it, without its mark ("n" in
            "EU:n"), or ``None``.
        is_range: Whether it is a range ("2-3").
        text_before: All the text before it, for a language that needs more than the
            word right before it ("am Montag, 10.05.2026").
        text_after: All the text after it, and after its suffix.
    """

    written: str
    before: str | None
    after: str | None
    suffix: str | None = None
    is_range: bool = False
    text_before: str = ""
    text_after: str = ""


CURRENCY_SYMBOLS: Mapping[str, Currency] = {
    "$": Currency.DOLLAR,
    "€": Currency.EURO,
    "£": Currency.POUND,
    "¥": Currency.YEN,
    "₹": Currency.RUPEE,
    "₺": Currency.LIRA,
}
"""The currency each symbol is read as, unless a language reads it otherwise."""


_NUMBER_WORDS = ("decimal", "group", "point", "minus", "to")

# What each category needs, beyond the names and methods problems() checks itself.
_NEEDS: Mapping[TransformCategory, tuple[str, ...]] = {
    TransformCategory.NUMBERS: _NUMBER_WORDS,
    TransformCategory.PERCENTAGES: (*_NUMBER_WORDS, "percent"),
    TransformCategory.CURRENCY: (*_NUMBER_WORDS, "cents_joiner"),
    TransformCategory.UNITS: _NUMBER_WORDS,
    TransformCategory.EMAIL: ("email_words",),
    TransformCategory.DATES: ("day_first",),
    TransformCategory.TIMES: ("to",),
    TransformCategory.ORDINALS: (),
    TransformCategory.ABBREVIATIONS: (),
}

_SPELLS_NUMBERS = frozenset(
    {TransformCategory.NUMBERS, TransformCategory.PERCENTAGES, TransformCategory.CURRENCY}
)

# What problems() calls to check a category's method works, with its name.
_TRIALS: Mapping[TransformCategory, tuple[str, Callable[["SpokenLanguage"], object]]] = {
    TransformCategory.DATES: (
        "say_date",
        lambda s: s.say_date(datetime(2023, 5, 1), Context("2023-05-01", None, None)),
    ),
    TransformCategory.TIMES: (
        "say_time",
        lambda s: s.say_time(14, 5, Context("14:05", None, None)),
    ),
    TransformCategory.ORDINALS: (
        "say_ordinal",
        lambda s: s.say_ordinal(3, None, Context("3", None, None)),
    ),
}

RATE_UNITS = frozenset({Unit.HOUR, Unit.MINUTE, Unit.SECOND})
"""The units that can end a rate ("km/h")."""

# The categories that read ranges ("5-10 km"), which call range_word().
_READS_RANGES = frozenset(
    {
        TransformCategory.PERCENTAGES,
        TransformCategory.CURRENCY,
        TransformCategory.UNITS,
        TransformCategory.TIMES,
    }
)


class SpokenLanguage:
    """A language the transforms that write words can write.

    A subclass sets :attr:`language`, the :attr:`categories` it writes, and the
    attributes those categories read; it is registered with
    :func:`~pipecat.utils.text.transforms.languages.register_language`. The
    transforms create one instance per region, given as *region*, so a subclass
    can set attributes in ``__init__`` that differ by region.

    What a category needs, which
    :func:`~pipecat.utils.text.transforms.languages.register_language` checks in
    every region (see :meth:`problems`):

    - Numbers, percentages, currency and units: :attr:`decimal`, :attr:`group`,
      :attr:`point`, :attr:`minus` and :attr:`to`, and number words from
      :meth:`cardinal`.
    - Percentages: :attr:`percent`.
    - Currency: a name in :attr:`currency_names`, and :attr:`cents_joiner`.
      :attr:`scale_words` is optional.
    - Units: a name in :attr:`unit_names`, and :attr:`per` when an hour, minute
      or second is named, for rates ("km/h"). :attr:`temperature_scales` is
      optional.
    - Email: :attr:`email_words`.
    - Dates: :attr:`day_first` and :meth:`say_date`. :attr:`date_separators` is
      optional.
    - Times: :attr:`to` and :meth:`say_time`. :attr:`time_separators` and
      :attr:`time_words` are optional.
    - Ordinals: a mark in :attr:`ordinal_marks`, and :meth:`say_ordinal`.
    - Abbreviations: an entry in :attr:`abbreviations`.

    A language that writes suffixes after a number or an abbreviation ("EU:n")
    sets :attr:`suffix_marks` and overrides :meth:`attach_suffix`; every
    transform then hands it what it said along with the suffix.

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

    mixes_separators: bool = False
    """Whether text in the language often writes numbers with the other convention's
    separators, as Spanish does across its regions. A number written that way ("3,5"
    where the decimal is a point) is then left whole, and so is an amount of money that
    may be thousands ("$1,500" where it is a comma)."""

    lakh_grouping: bool = False
    """Whether a number may also be grouped in lakhs and crores ("1,00,000")."""

    point: str
    """The word read between a number's whole part and its fraction."""

    minus: str
    """The word for a minus sign."""

    to: str
    """The word a range's dash is read as, unless :meth:`range_word` chooses another."""

    # Percentages

    percent: str
    """The word for the percent sign."""

    percent_before: bool = False
    """Whether a percentage may also be written with its sign first ("%18")."""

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

    currency_linker: str = ""
    """The word that may join an amount to its currency's name in the text ("de" in "$5
    millones de pesos"), or ``""`` for none."""

    cents_joiner: str
    """The word between an amount's units and its subunits ("and"), or ``""`` for
    none."""

    symbol_after: bool = False
    """Whether an amount may also be written before its symbol or code ("42,50 €",
    "500 US$")."""

    space_grouped_amounts: bool = False
    """Whether an amount of money may also group its thousands with spaces
    ("1 234,50 €")."""

    alternate_decimal: str | None = None
    """Another decimal separator an amount of money may be written with, where it
    can't be a thousands separator: one or two digits follow it ("2.50 €" in a
    language that writes "2,50 €")."""

    # Units

    unit_names: Mapping[Unit, Noun] = {}
    """How the language names each unit it reads. A unit without a name is left
    unchanged."""

    unit_abbreviations: Mapping[str, Unit] = {}
    """Abbreviations the language writes for units, beyond the ones every language
    shares ("km", "kg", "°C"), lowercase, such as "seg" for seconds. An
    abbreviation for an hour, minute or second also ends a rate ("m/seg")."""

    spaced_units: frozenset[Unit] = frozenset()
    """The units among meters, grams, liters, volts and inches that may be written after
    a space ("5 V"). Their abbreviations are also common words in some languages, so
    without this they are read only right after the number ("5V")."""

    per: str
    """The word that joins a rate's units ("per"), or ``""`` for none."""

    temperature_scales: Mapping[TemperatureScale, str] = {}
    """How each temperature scale is said after "degrees"."""

    # Email addresses

    email_words: EmailWords

    # Dates

    day_first: bool
    """Whether a numeric date puts the day before the month ("05/10/2023" is 5
    October)."""

    date_separators: str = "/-"
    """The characters that separate a numeric date's parts ("05/10/2023")."""

    # Times

    time_separators: str = ":"
    """The characters that separate a clock time's hours from its minutes ("9:05")."""

    time_words: frozenset[str] = frozenset()
    """The words written after a clock time that :meth:`say_time` says itself ("Uhr" in
    "14:30 Uhr", said "vierzehn Uhr dreißig"). One is replaced along with the time."""

    # Ordinals

    ordinal_marks: Mapping[str, Gender | None] = {}
    """Each mark written right after an ordinal's digits ("rd", "º"), with the gender
    it marks, or ``None``. By default, a mark that ends in a period ("3.") makes an
    ordinal only before a lowercase word ("3. kerta"), since the period may also end a
    sentence; :meth:`is_sure` can change that."""

    roman_ordinals: bool = False
    """Whether a Roman numeral with a period mark is an ordinal too ("XIV.")."""

    # Abbreviations

    abbreviations: Mapping[str, str | Noun] = {}
    """Each abbreviation, as written, with how it is said ("IVA": "impuesto sobre el
    valor añadido"). Matched case-sensitively, as a whole word. A :class:`Noun` is said in
    its :attr:`~Noun.one` form, and is what :meth:`attach_suffix` is given."""

    # Suffixes

    suffix_marks: frozenset[str] = frozenset()
    """The marks that join a suffix to a number or an abbreviation (":" in "EU:n").
    Empty when the language writes no such suffixes."""

    def __init__(self, region: Language):
        """Initialize the language for one of its regions.

        Args:
            region: The region of the text: :attr:`language` itself, or one of its
                regional variants (``Language.ES_MX`` for ``Language.ES``).
        """
        self.region = region
        """The region of the text, for a method that says something by region."""

    def problems(self) -> list[str]:
        """What the language lacks to write the categories it claims, in this region.

        Returns:
            One line per missing piece ("units needs per"), or an empty list when
            nothing is missing.
        """
        found = []
        for category in sorted(self.categories, key=lambda c: c.value):
            name = category.name.lower()
            found += [f"{name} needs {a}" for a in _NEEDS[category] if not hasattr(self, a)]
            if category is TransformCategory.CURRENCY and not self.currency_names:
                found.append(f"{name} needs a name in currency_names")
            if category is TransformCategory.UNITS:
                if not self.unit_names:
                    found.append(f"{name} needs a name in unit_names")
                elif RATE_UNITS & set(self.unit_names) and not hasattr(self, "per"):
                    found.append(f"{name} needs per, since it names a time unit")
            if category is TransformCategory.ORDINALS and not self.ordinal_marks:
                found.append(f"{name} needs a mark in ordinal_marks")
            if category is TransformCategory.ABBREVIATIONS and not self.abbreviations:
                found.append(f"{name} needs an entry in abbreviations")
            if category in _TRIALS:
                method, trial = _TRIALS[category]
                found += self._failure(name, method, trial)
        for category in self.categories:
            found += self._failure(
                category.name.lower(),
                "is_sure",
                lambda s, c=category: s.is_sure(c, Context("1", None, None)),
            )
        if self.categories & _READS_RANGES:
            found += self._failure("ranges", "range_word", lambda s: s.range_word(None))
        if self.categories & _SPELLS_NUMBERS:
            found += self._failure("numbers", "cardinal", lambda s: s.cardinal(21))
        return found

    def _failure(
        self, category: str, method: str, trial: Callable[["SpokenLanguage"], object]
    ) -> list[str]:
        """The problem a trial call of a method shows, if it fails."""
        try:
            trial(self)
        except NotImplementedError:
            return [f"{category} needs {method}, which isn't implemented"]
        except Exception as e:
            return [f"{category} needs a working {method}: {type(e).__name__}: {e}"]
        return []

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

    def is_sure(self, category: TransformCategory, context: Context) -> bool:
        """Whether the language is sure enough of what was found to say it.

        Every transform but ``email_to_speech`` asks before saying what it found, a
        range included (a minus sign before it is said either way); what the
        language isn't sure of is left as written for the TTS service to read, and the
        numbers in a date or an ordinal left that way aren't read on their own. Answer
        ``False`` only where a reading is likely wrong, since the text is then left
        unread for every bot of the language: a cue a word away ("version" before
        "2.10"), a written form with another common meaning ("5m" for million), or a
        rule the language's style guides give.

        By default the language is sure of everything but two things. An ordinal
        whose mark ends in a period, which also ends sentences, is an ordinal only
        before a lowercase word ("3. kerta", not "... number 2. Then"). A range of
        plain numbers ("2-3") is read as a range only where the language says so,
        since a dash between numbers is often not one ("pages 2-3", "1-2-3").

        Args:
            category: The category the transform reads it as.
            context: What was found, and the words around it.

        Returns:
            Whether to say it.
        """
        if category is TransformCategory.ORDINALS and context.written.endswith("."):
            return context.after is not None and context.after[:1].islower()
        if category is TransformCategory.NUMBERS and context.is_range:
            return False
        return True

    # Numbers

    def cardinal(self, n: int) -> str:
        """Spell a whole number ("forty-two").

        Args:
            n: The number, zero or more.

        Returns:
            The number in words, from num2words for the language.
        """
        return num2words(n, lang=self.language.value)

    def count(self, n: int, gender: Gender | None, context: Context) -> str:
        """Spell a whole number said before a noun of *gender*.

        Spells it as :meth:`cardinal` does; a language where a number agrees with
        its noun overrides this ("una libra").

        Args:
            n: The number, zero or more.
            gender: The noun's gender, or ``None``.
            context: The whole amount or quantity as written, and the words around it,
                for a language where they change the number ("mit einem Euro").

        Returns:
            The number in words.
        """
        return self.cardinal(n)

    def plural_category(self, n: int, fraction: str = "") -> PluralCategory:
        """The plural category of a number, given its whole part and fraction digits.

        A bare one is :attr:`PluralCategory.ONE`, and any other number, a decimal
        such as "1.0" included, is :attr:`PluralCategory.OTHER`.

        Args:
            n: The number's whole part.
            fraction: The digits written after its decimal separator, or ``""``.

        Returns:
            The category, which picks the noun's form.
        """
        return PluralCategory.ONE if n == 1 and not fraction else PluralCategory.OTHER

    def noun_form(self, noun: Noun, category: PluralCategory, context: Context) -> str:
        """The form of a currency or a unit said after a number.

        A language where the words around it change the noun overrides this ("1 zł" is
        "jeden złoty", "od 1 zł" is "od jednego złotego"); a subclass of :class:`Noun`
        can carry the forms.

        Args:
            noun: The currency, its subunit or the unit.
            category: The number's plural category.
            context: The whole amount or quantity as written, and the words around it.

        Returns:
            The noun's form for *category*.
        """
        return noun.form(category)

    def spell_decimal(self, whole: int, fraction: str = "") -> str:
        """Spell a whole part and the digits of a fraction, one at a time.

        ``spell_decimal(2, "05")`` is ``"two point zero five"``. Trailing zeros of
        *fraction* are read; strip them first to leave them out.

        Args:
            whole: The number's whole part.
            fraction: The digits written after its decimal separator, or ``""``.

        Returns:
            The number in words.
        """
        words = self.cardinal(whole)
        if fraction:
            digits = " ".join(self.cardinal(int(d)) for d in fraction)
            words = f"{words} {self.point} {digits}"
        return words

    def say_number(self, whole: int, fraction: str, context: Context) -> str:
        """Say a plain number, one with no currency, unit or percent sign.

        Says it as :meth:`spell_decimal` does; a language where the words around a
        number change it overrides this ("3 maja" is "trzeciego maja").

        Args:
            whole: The number's whole part.
            fraction: The digits written after its decimal separator, or ``""``.
            context: The number as written, and the words around it.

        Returns:
            The number in words.
        """
        return self.spell_decimal(whole, fraction)

    def with_noun(self, number: str, noun: str) -> str:
        """Put a number before its noun.

        Args:
            number: The number, spelled or as written.
            noun: The noun, in the form the number takes.

        Returns:
            The two joined, with any word the language says between them.
        """
        return f"{number} {noun}"

    def spell_quantity(self, whole: int, fraction: str, noun: Noun, context: Context) -> str | None:
        """Spell a number written before a unit, or ``None`` to keep its digits.

        Keeps the digits for the TTS service to read; a language where a number
        agrees with its noun spells it in agreement ("doscientas millas"), and one
        that spells every number before a unit spells decimals too ("two point five
        kilometers").

        Args:
            whole: The number's whole part.
            fraction: The digits written after its decimal separator, or ``""``.
            noun: The unit.
            context: The quantity as written, and the words around it.

        Returns:
            The spelled number, or ``None``.
        """
        return None

    def spell_range_start(self, n: int, noun: Noun, context: Context) -> str | None:
        """Spell the first number of a range whose noun follows the second, or ``None``.

        The number doesn't come right before its noun ("una a dos millas"), so it
        may be said differently from :meth:`spell_quantity`. Keeps the digits.

        Args:
            n: The range's first number.
            noun: The noun after the second.
            context: The range as written, and the words around it.

        Returns:
            The spelled number, or ``None`` to keep its digits.
        """
        return None

    def range_word(self, following: str | None) -> str:
        """The word a range's dash is read as ("5-10 km" is "5 to 10 km").

        Every transform that reads ranges asks for it. A language whose word depends
        on the word after the range overrides this.

        Args:
            following: The word right after the range, or ``None``.

        Returns:
            :attr:`to`.
        """
        return self.to

    # Percentages

    def say_percent(self, whole: int, fraction: str, context: Context) -> str:
        """Say a percentage ("twelve point five percent").

        Args:
            whole: The number's whole part.
            fraction: The fraction digits to read, or ``""``.
            context: The percentage as written, and the words around it.

        Returns:
            The spoken percentage.
        """
        return f"{self.spell_decimal(whole, fraction)} {self.percent}"

    def say_percent_range(self, low: str, high: str, word: str, context: Context) -> str | None:
        """Say a range of percentages ("5-10%", "%5-10") whole, or ``None``.

        With ``None``, the range is read as the transform reads any range: its dash
        as *word*, and each percentage on its own. A language that says the percent
        word once, before the numbers, overrides this.

        Args:
            low: The first number, spelled ("five").
            high: The second number, spelled ("ten").
            word: The range's word, from :meth:`range_word`.
            context: The range as written, and the words around it.

        Returns:
            The spoken range, or ``None``.
        """
        return None

    # Currency

    def say_amount(
        self, whole: int, fraction: str, currency: CurrencyName, context: Context
    ) -> str:
        """Say an amount of a currency ("forty-two dollars and fifty cents").

        Args:
            whole: The whole units.
            fraction: The digits written after the decimal separator, or ``""``.
            currency: The currency's name.
            context: The amount as written, and the words around it.

        Returns:
            The spoken amount.
        """
        unit = currency.unit
        result = self.with_noun(
            self.count(whole, unit.gender, context),
            self.noun_form(unit, self.plural_category(whole), context),
        )
        subunit = currency.subunit
        if not fraction or not subunit:
            return result
        cents = int(fraction[:2].ljust(2, "0"))
        if cents > 0:
            spoken_cents = self.count(cents, subunit.gender, context)
            cent = self.noun_form(subunit, self.plural_category(cents), context)
            return " ".join(w for w in (result, self.cents_joiner, spoken_cents, cent) if w)
        if fraction.strip("0"):
            # No whole cents but a non-zero fraction ("$0.0085"): "zero dollars" would
            # misstate the price, so read the amount as a decimal.
            decimal = self.spell_decimal(whole, fraction.rstrip("0"))
            return self.with_noun(decimal, self.noun_form(unit, PluralCategory.OTHER, context))
        return result

    def say_scaled_amount(
        self, whole: int, fraction: str, scale: list[str], currency: CurrencyName, context: Context
    ) -> str:
        """Say an amount written with scale words ("$2.5 billion").

        The fraction belongs to the scaled number, and the currency is plural:
        "two point five billion dollars".

        Args:
            whole: The whole part of the scaled number.
            fraction: Its fraction digits, without trailing zeros, or ``""``.
            scale: The spoken scale words, in order.
            currency: The currency's name.
            context: The amount as written, and the words around it.

        Returns:
            The spoken amount.
        """
        unit = currency.unit
        number = (
            self.spell_decimal(whole, fraction)
            if fraction
            else self.count(whole, unit.gender, context)
        )
        noun = self.noun_form(unit, PluralCategory.OTHER, context)
        return self.with_noun(f"{number} {' '.join(scale)}", noun)

    # Dates

    def say_date(self, date: datetime, context: Context) -> str:
        """Say a date ("May 10th, twenty twenty-three").

        Args:
            date: The date; its time is not used.
            context: The date as written, and the words around it, for a language where
                they change how it is said ("der dritte Mai", "am dritten Mai").

        Returns:
            The spoken date.

        Raises:
            NotImplementedError: A language that writes dates implements it.
        """
        raise NotImplementedError(f"{type(self).__name__} doesn't say dates")

    # Times

    def say_time(self, hour: int, minute: int, context: Context) -> str:
        """Say a clock time ("nine oh five").

        Args:
            hour: The hour, from 0 to 23.
            minute: The minute, from 0 to 59.
            context: The time as written, with any of :attr:`time_words` after it, and
                the words around it. Each time of a range is given the whole range's.

        Returns:
            The spoken time.

        Raises:
            NotImplementedError: A language that writes times implements it.
        """
        raise NotImplementedError(f"{type(self).__name__} doesn't say times")

    # Ordinals

    def say_ordinal(self, n: int, gender: Gender | None, context: Context) -> str:
        """Say an ordinal ("third").

        Args:
            n: The number.
            gender: The gender its mark shows, or ``None``.
            context: The ordinal as written, and the words around it, for a language
                that shortens it before its noun ("tercer puesto") or where it agrees
                with them ("am dritten Tag").

        Returns:
            The ordinal, from num2words for the language.
        """
        return num2words(n, lang=self.language.value, to="ordinal")

    # Suffixes

    def attach_suffix(self, words: str, suffix: str, noun: Noun | None) -> str:
        """Join a suffix written after a number or an abbreviation to what was said.

        Only called for a language with :attr:`suffix_marks`. A language whose
        suffixes change with the word they follow overrides this; a subclass of
        :class:`Noun` can carry what it needs to know about each noun.

        Args:
            words: What the transform said for the number or abbreviation.
            suffix: The suffix as written, without its mark.
            noun: The noun *words* end with (a unit, a currency or its subunit, or
                an abbreviation given as a :class:`Noun`), or ``None`` when they
                end with a number.

        Returns:
            The words with the suffix, joined to the last word.
        """
        return words + suffix
