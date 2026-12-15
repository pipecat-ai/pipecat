#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""What a language provides to the transforms that write words.

A language module (``en.py``, ``es.py``) fills these in, one table per transform,
keyed by :class:`~pipecat.transcriptions.language.Language`. A key may be a
regional variant (``Language.ES_MX``), which is used for that region; any other
region uses its base language's entry. A language may leave a table out, and the
transform then leaves its text unchanged.
"""

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import datetime

from pipecat.utils.text.transforms._amount import grouped_digits


@dataclass(frozen=True)
class NumberLanguage:
    """How a language writes numbers, and the words it says them with.

    Every transform that reads a number uses these.

    Parameters:
        cardinal: Spells a whole number ("forty-two").
        count: Spells a whole number said before a noun, which agrees with the
            noun's gender where the language makes it (``count(1, True)`` is "una"
            in Spanish).
        decimal: The decimal separator written in a number (``"."`` or ``","``).
        group: The thousands separator written in a number.
        point: The word read between a number's whole part and its fraction.
        minus: The word for a minus sign.
        to: The word a range's dash is read as.
        lakh_grouping: Whether a number may also be grouped in lakhs and crores
            ("1,00,000").
        agrees_with_noun: Whether a number before a noun agrees with it, so a
            transform that knows the noun spells the number with *count*.
        of: The word put between a number that ends in a large scale and its
            noun ("un millón de euros"), or ``""``.
        large_scales: The scale words that take *of*.
    """

    cardinal: Callable[[int], str]
    count: Callable[[int, bool], str]
    decimal: str
    group: str
    point: str
    minus: str
    to: str
    lakh_grouping: bool = False
    agrees_with_noun: bool = False
    of: str = ""
    large_scales: frozenset[str] = frozenset()

    @property
    def grouped_digits(self) -> str:
        """Regex fragment for a whole number, grouped or not."""
        return grouped_digits(self.group, lakh=self.lakh_grouping)

    def with_noun(self, number: str, noun: str) -> str:
        """Put a spelled number before its noun ("un millón" and "euros")."""
        if self.of and number.rpartition(" ")[2] in self.large_scales:
            return f"{number} {self.of} {noun}"
        return f"{number} {noun}"

    def spell_for_noun(self, number: str, feminine: bool) -> str:
        """Spell a whole number in agreement with the noun it counts ("una", "doscientas").

        A number is kept as written in a language where numbers don't agree with
        their noun, and when it isn't a run of digits.
        """
        if self.agrees_with_noun and number.isdigit():
            return self.count(int(number), feminine)
        return number

    def spell_range_start(self, number: str, feminine: bool) -> str:
        """Spell the first number of a range in agreement with the noun after the second.

        Unlike :meth:`spell_for_noun`, the number doesn't come right before its noun
        ("uno a dos kilómetros", "una a dos millas"), so a masculine number keeps
        its full form. A number is kept as written where :meth:`spell_for_noun`
        keeps it.
        """
        if self.agrees_with_noun and number.isdigit():
            n = int(number)
            return self.count(n, True) if feminine else self.cardinal(n)
        return number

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


@dataclass(frozen=True)
class Currency:
    """A currency's name and its subunit's, in one language.

    Parameters:
        singular: The name of one unit ("dollar").
        plural: The name of several units ("dollars").
        cent_singular: The name of one subunit ("cent"), or ``None`` when the
            currency has none spoken.
        cent_plural: The name of several subunits ("cents").
        feminine: Whether the name is feminine, where the language makes a number
            agree with it ("una libra").
    """

    singular: str
    plural: str
    cent_singular: str | None = None
    cent_plural: str | None = None
    feminine: bool = False


# Compared by identity, so the patterns built for each table can be cached.
@dataclass(frozen=True, eq=False)
class CurrencyLanguage:
    """How a language writes currency amounts, and the words it says them with.

    Parameters:
        currencies: Each currency, by the symbol or code it is written with.
        codes: The keys of *currencies* that are codes rather than symbols. A code
            starts at a word boundary, is matched case-sensitively and may end
            with a dot ("Rs. 500").
        scale_words: Scale words written after an amount ("$2.5 billion"), lowercase,
            with how each is said.
        scale_abbreviations: Scale abbreviations written directly after an amount
            ("$2.5bn"), lowercase, with how each is said.
        cents_joiner: The word between the units and the subunits ("and").
        symbol_after: Whether an amount may also be written before its symbol
            ("42,50 €").
        singular_scales: The singular of each plural scale, said after an amount
            of one ("$1 millones" is "un millón de dólares").
        scales_without_one: The scales said without a number when the amount is
            one ("$1 mil" is "mil dólares").
    """

    currencies: Mapping[str, Currency]
    codes: frozenset[str]
    scale_words: Mapping[str, str]
    scale_abbreviations: Mapping[str, str] = field(default_factory=dict)
    cents_joiner: str = "and"
    symbol_after: bool = False
    singular_scales: Mapping[str, str] = field(default_factory=dict)
    scales_without_one: frozenset[str] = frozenset()


@dataclass(frozen=True)
class Unit:
    """A unit's name in one language.

    Parameters:
        singular: The name of one unit ("kilometer").
        plural: The name of several units ("kilometers").
        feminine: Whether the name is feminine, where the language makes a number
            agree with it ("una milla").
    """

    singular: str
    plural: str
    feminine: bool = False


# Compared by identity, so the patterns built for each table can be cached.
@dataclass(frozen=True, eq=False)
class UnitLanguage:
    """The units a language reads, and the words it says them with.

    Parameters:
        units: Each unit, by its lowercase abbreviation ("km").
        per_units: Each time unit written after a slash ("km/h"), lowercase, with
            how it is said in a rate.
        per: The word that joins a rate's units ("per").
        degree: How a degree is named.
        degree_scales: Each temperature scale letter's spoken name.
    """

    units: Mapping[str, Unit]
    per_units: Mapping[str, str]
    per: str
    degree: Unit
    degree_scales: Mapping[str, str]


@dataclass(frozen=True)
class DateLanguage:
    """How a language writes a numeric date, and how it says a date.

    Parameters:
        day_first: Whether a numeric date puts the day before the month
            ("05/10/2023" is 5 October).
        say: Says a date ("diez de mayo de dos mil veintitrés").
    """

    day_first: bool
    say: Callable[[datetime], str]
