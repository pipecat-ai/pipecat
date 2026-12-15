#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""How each language writes numbers and says them, shared by the number-like transforms.

A transform keeps its own words (``"percent"``, the names of currencies and units)
and takes from here what every transform that reads a number needs: the separators a
number is written with, how a whole number is spelled, and the words for the decimal
point, a minus sign and a range.
"""

import re
from collections.abc import Callable
from dataclasses import dataclass

from num2words import num2words

from pipecat.transcriptions.language import Language
from pipecat.utils.text.transforms._amount import grouped_digits
from pipecat.utils.text.transforms.text_transform import language_entry


def _spanish_cardinal(n: int) -> str:
    # num2words writes "veintiuno mil" and "treinta y uno millones"; before "mil"
    # and the large scales the number shortens ("veintiún mil", "treinta y un millones").
    words = num2words(n, lang="es")
    words = re.sub(r"veintiuno(?= (?:mil|millones|billones)\b)", "veintiún", words)
    return re.sub(r"uno(?= (?:mil|millones|billones)\b)", "un", words)


@dataclass(frozen=True)
class NumberLanguage:
    """How a language writes numbers, and the words it says them with.

    Parameters:
        cardinal: Spells a whole number ("forty-two").
        decimal: The decimal separator written in a number (``"."`` or ``","``).
        group: The thousands separator written in a number.
        lakh_grouping: Whether a number may also be grouped in lakhs and crores
            ("1,00,000").
        point: The word read between a number's whole part and its fraction.
        minus: The word for a minus sign.
        to: The word a range's dash is read as.
    """

    cardinal: Callable[[int], str]
    decimal: str
    group: str
    lakh_grouping: bool
    point: str
    minus: str
    to: str

    @property
    def grouped_digits(self) -> str:
        """Regex fragment for a whole number, grouped or not."""
        return grouped_digits(self.group, lakh=self.lakh_grouping)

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


_ENGLISH = NumberLanguage(
    cardinal=lambda n: num2words(n, lang="en"),
    decimal=".",
    group=",",
    lakh_grouping=True,
    point="point",
    minus="minus",
    to="to",
)

# Spain writes a decimal comma ("12,5"); Mexico, like English, a decimal point.
# num2words reads a Spanish decimal with "punto" everywhere, so the fraction is
# spelled here, with each region's word for the separator.
_SPANISH = NumberLanguage(
    cardinal=_spanish_cardinal,
    decimal=",",
    group=".",
    lakh_grouping=False,
    point="coma",
    minus="menos",
    to="a",
)

NUMBER_LANGUAGES: dict[Language, NumberLanguage] = {
    Language.EN: _ENGLISH,
    Language.ES: _SPANISH,
    Language.ES_MX: NumberLanguage(
        cardinal=_spanish_cardinal,
        decimal=".",
        group=",",
        lakh_grouping=False,
        point="punto",
        minus="menos",
        to="a",
    ),
}


def number_language(language: Language) -> NumberLanguage:
    """The number conventions of a language, its region's if it has its own.

    Args:
        language: A language the calling transform supports.

    Returns:
        The conventions, English's for a language with no entry.
    """
    return language_entry(NUMBER_LANGUAGES, language) or _ENGLISH
