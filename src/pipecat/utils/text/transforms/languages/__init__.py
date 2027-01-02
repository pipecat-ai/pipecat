#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""The languages the transforms that write words support.

Each language is a :class:`SpokenLanguage` subclass, registered with
:func:`register_language`. English (``en.py``), Spanish (``es.py``), Gujarati
(``gu.py``) and Turkish (``tr.py``) are registered here; a language defined elsewhere
registers the same way, and the transforms then write it::

    from pipecat.utils.text.transforms.languages import SpokenLanguage, register_language

    class Italian(SpokenLanguage):
        ...

    register_language(Italian)
"""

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
from pipecat.utils.text.transforms.languages.en import English
from pipecat.utils.text.transforms.languages.es import Spanish
from pipecat.utils.text.transforms.languages.gu import Gujarati
from pipecat.utils.text.transforms.languages.registry import (
    register_language,
    registered_languages,
    spoken_language,
    unregister_language,
    write_in_language,
)
from pipecat.utils.text.transforms.languages.tr import Turkish

register_language(English)
register_language(Spanish)
register_language(Gujarati)
register_language(Turkish)

__all__ = [
    "CURRENCY_SYMBOLS",
    "Context",
    "Currency",
    "CurrencyName",
    "EmailWords",
    "English",
    "Gender",
    "Gujarati",
    "Noun",
    "PluralCategory",
    "Spanish",
    "SpokenLanguage",
    "TemperatureScale",
    "TransformCategory",
    "Turkish",
    "Unit",
    "register_language",
    "registered_languages",
    "spoken_language",
    "unregister_language",
    "write_in_language",
]
