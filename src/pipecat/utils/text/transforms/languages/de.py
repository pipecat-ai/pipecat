#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""German euro amounts and percentages in text for speech."""

import re

from pipecat.transcriptions.language import Language
from pipecat.utils.text.transforms.languages.base import (
    Context,
    Currency,
    CurrencyName,
    Gender,
    Noun,
    SpokenLanguage,
    TransformCategory,
)

_CASE_CUES = frozenset({"ab", "aus", "bei", "für", "mit", "nach", "um", "von", "zu"})


def _before_noun(words: str) -> str:
    """A final 'eins' becomes 'ein' before Euro, Cent or Prozent."""
    return words[:-1] if words.endswith("eins") else words


class German(SpokenLanguage):
    """Spoken prices and percentages with a decimal comma in German.

    The default formatter reads a price and discount in the same sentence. For example::

        await VoiceFormatter()("Jetzt 5 % auf 10 €.", "*", "de-DE")
        # "Jetzt fünf Prozent auf zehn Euro."
    """

    language = Language.DE
    categories = frozenset({TransformCategory.CURRENCY, TransformCategory.PERCENTAGES})
    decimal, group = ",", "."
    point, minus, to = "Komma", "minus", "bis"
    percent = "Prozent"

    currency_codes = {"EUR": Currency.EURO}
    currency_names = {Currency.EURO: CurrencyName(Noun("Euro", "Euro"), Noun("Cent", "Cent"))}
    cents_joiner = "und"
    symbol_after = True
    space_grouped_amounts = True
    # A price such as "1,250 €" could have been written with English grouping.
    mixes_separators = True

    def __init__(self, region: Language):
        """Leave Swiss German amounts to the voice, which uses different separators."""
        super().__init__(region)
        if region is Language.DE_CH:
            self.categories = frozenset()
            self.mixes_separators = False

    def is_sure(self, category: TransformCategory, context: Context) -> bool:
        """Leave inflected forms such as 'für einen Euro' and 'mit einem Prozent' to the voice."""
        if (context.before or "").lower() in _CASE_CUES:
            # Grouping and leading zeros don't change whether the noun is singular.
            amount = re.search(r"\d+(?:,\d+)?|,\d+", re.sub(r"[.\s]", "", context.written))
            if amount:
                whole, _, fraction = amount[0].partition(",")
                one = whole.lstrip("0") == "1"
                if category is TransformCategory.CURRENCY:
                    # The cent can need a case ending even after several euros.
                    return not one and fraction.rstrip("0") != "01"
                if category is TransformCategory.PERCENTAGES:
                    return not one or bool(fraction.strip("0"))
        return super().is_sure(category, context)

    def count(self, n: int, gender: Gender | None) -> str:
        """Say a count before a noun, including compounds such as 'einhundertein Euro'."""
        return _before_noun(self.cardinal(n))

    def spell_range_start(self, n: int, noun: Noun) -> str:
        """Say the amount before the dash in 'ein bis fünf Euro'."""
        return self.count(n, noun.gender)

    def say_amount(self, whole: int, fraction: str, currency: CurrencyName) -> str:
        """Say cents alone below a euro and keep any fraction of a cent."""
        if fraction[2:].strip("0"):
            return f"{self.spell_decimal(whole, fraction.rstrip('0'))} {currency.unit.other}"
        if whole == 0 and fraction and currency.subunit:
            cents = int(fraction[:2].ljust(2, "0"))
            if cents:
                return f"{self.count(cents, currency.subunit.gender)} {currency.subunit.other}"
        return super().say_amount(whole, fraction, currency)

    def say_percent(self, whole: int, fraction: str) -> str:
        """Say 'ein Prozent' but 'eins Komma fünf Prozent'."""
        if fraction:
            return super().say_percent(whole, fraction)
        return f"{self.count(whole, None)} {self.percent}"

    def say_percent_range(self, low: str, high: str, word: str) -> str:
        """Say the percent sign once for the whole range."""
        start = low if self.point in low else _before_noun(low)
        end = high if self.point in high else _before_noun(high)
        return f"{start} {word} {end} {self.percent}"
