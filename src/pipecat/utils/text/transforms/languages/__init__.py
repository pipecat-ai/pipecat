#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""The languages the transforms that write words support.

Each language is one module here (``en.py``, ``es.py``) that fills in the tables in
:mod:`~pipecat.utils.text.transforms.languages.base`, one per transform. A transform
supports the languages that fill in its table. To add a language, write its module
and list it in ``_LANGUAGE_MODULES``.
"""

from types import ModuleType
from typing import Any

from pipecat.transcriptions.language import Language
from pipecat.utils.text.transforms.languages import en, es
from pipecat.utils.text.transforms.languages.base import (
    CurrencyLanguage,
    DateLanguage,
    EmailWords,
    NumberLanguage,
    UnitLanguage,
)
from pipecat.utils.text.transforms.text_transform import language_entry

_LANGUAGE_MODULES: tuple[ModuleType, ...] = (en, es)


def _merge(table: str) -> dict[Language, Any]:
    """Merge one table from every language module that fills it in."""
    merged: dict[Language, Any] = {}
    for module in _LANGUAGE_MODULES:
        merged.update(getattr(module, table, {}))
    return merged


NUMBERS: dict[Language, NumberLanguage] = _merge("NUMBERS")
"""How each language writes numbers and says them, for every number-like transform."""

PERCENT: dict[Language, str] = _merge("PERCENT")
"""The word for the percent sign, for ``expand_percentages``."""

EMAIL: dict[Language, EmailWords] = _merge("EMAIL")
"""The words for an email address's symbols, for ``email_to_speech``."""

CURRENCY: dict[Language, CurrencyLanguage] = _merge("CURRENCY")
"""The currencies and their names, for ``expand_currency``."""

UNITS: dict[Language, UnitLanguage] = _merge("UNITS")
"""The units and their names, for ``expand_units``."""

DATES: dict[Language, DateLanguage] = _merge("DATES")
"""How numeric dates are written and dates said, for ``normalize_dates``."""


def number_language(language: Language) -> NumberLanguage:
    """How a language writes numbers, its region's if it has its own.

    Args:
        language: A language a number-like transform supports.

    Returns:
        The language's number conventions.

    Raises:
        LookupError: If no language module fills in numbers for it. Every language
            a number-like transform supports does.
    """
    numbers = language_entry(NUMBERS, language)
    if numbers is None:
        raise LookupError(f"No number conventions for {language.value}")
    return numbers
