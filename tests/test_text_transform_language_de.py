#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Euro prices and percentages in German speech."""

import pytest

from pipecat.transcriptions.language import Language
from pipecat.utils.text.transforms.languages import German
from tests.text_transform_language_helpers import (
    DEFAULT_FORMATTER,
    FULL_FORMATTER,
    TRANSFORMS,
    case_params,
    categories_with_cases,
)

CASES = {
    "expand_currency": [
        (Language.DE, "Es kostet 1.250 €.", "Es kostet eintausendzweihundertfünfzig Euro."),
        (Language.DE_DE, "1,01 EUR", "ein Euro und ein Cent"),
        (Language.DE, "−1 €", "minus ein Euro"),
        (Language.DE, "EUR 0,01", "ein Cent"),
        (Language.DE, "0,00 €", "null Euro"),
        (Language.DE_BE, "0,50 €", "fünfzig Cent"),
        (Language.DE, "1,1€", "ein Euro und zehn Cent"),
        (Language.DE, "101 €", "einhundertein Euro"),
        (Language.DE, "1.000.000 €", "eine Million Euro"),
        (Language.DE_AT, "€\u00a01.250,50", "eintausendzweihundertfünfzig Euro und fünfzig Cent"),
        (Language.DE, "1 250 €", "eintausendzweihundertfünfzig Euro"),
        (Language.DE, "5-10 €", "fünf bis zehn Euro"),
        (Language.DE, "0,0001 €", "null Komma null null null eins Euro"),
        (Language.DE, "1,2345 EUR", "eins Komma zwei drei vier fünf Euro"),
        (Language.DE, "Für 1,01 EUR", "Für 1,01 EUR"),
        (Language.DE, "für 2,01 €", "für 2,01 €"),
        (Language.DE, "für 002,0100 €", "für 002,0100 €"),
        (Language.DE, "für 01 €", "für 01 €"),
        (Language.DE, "für 2,10 €", "für zwei Euro und zehn Cent"),
        (Language.DE, "von 0,01 €", "von 0,01 €"),
        (Language.DE, "zu EUR 1", "zu EUR 1"),
        (Language.DE, "für 1.000 €", "für eintausend Euro"),
        (Language.DE, "für 1,5 €", "für 1,5 €"),
        (Language.DE, "1,250 €", "1,250 €"),
        (Language.DE, "€1,234.56", "€1,234.56"),
        (Language.DE, "10.00 €", "10.00 €"),
        (Language.DE, "1:30 €", "1:30 €"),
        (Language.DE, "Kurs 10 EURX", "Kurs 10 EURX"),
        (Language.DE, "5 USD und $7", "5 USD und $7"),
        (Language.DE_CH, "EUR 1’250.50", "EUR 1’250.50"),
    ],
    "expand_percentages": [
        (Language.DE, "Es sind 50 %.", "Es sind fünfzig Prozent."),
        (Language.DE_DE, "Nur 1 %", "Nur ein Prozent"),
        (Language.DE, "mit 1 %", "mit 1 %"),
        (Language.DE, "mit 01 %", "mit 01 %"),
        (Language.DE, "mit 01,5 %", "mit eins Komma fünf Prozent"),
        (Language.DE, "bei 1,1 %", "bei eins Komma eins Prozent"),
        (Language.DE, "1,05 %", "eins Komma null fünf Prozent"),
        (Language.DE_AT, "-0,5 %", "minus null Komma fünf Prozent"),
        (Language.DE_BE, "1 % – 2 %", "ein bis zwei Prozent"),
        (Language.DE, "1,5-2,1 %", "eins Komma fünf bis zwei Komma eins Prozent"),
        (Language.DE, "12.5%", "12.5%"),
        (Language.DE, "10 000 %", "10 000 %"),
        (Language.DE_CH, "12.5%", "12.5%"),
    ],
    "expand_percentages(read_trailing_zeros=True)": [
        (Language.DE, "1,10 %", "eins Komma eins null Prozent"),
    ],
}

EVERYDAY = [
    ("Preis: 1 € mit 5–10 % Rabatt.", "Preis: ein Euro mit fünf bis zehn Prozent Rabatt."),
    (
        "Sie sparen 12,5 % bei 19,99 €.",
        "Sie sparen zwölf Komma fünf Prozent bei neunzehn Euro und neunundneunzig Cent.",
    ),
    ("Termin am 05/03/2026 um 09:30.", "Termin am 05/03/2026 um 09:30."),
    ("Version 2.0.1.", "Version 2.0.1."),
    ("Jetzt 5 % auf 10 €.", "Jetzt fünf Prozent auf zehn Euro."),
]


@pytest.mark.asyncio
@pytest.mark.parametrize(("transform", "language", "written", "spoken"), case_params(CASES))
async def test_case(transform, language, written, spoken):
    assert await TRANSFORMS[transform](written, "*", language) == spoken


@pytest.mark.asyncio
@pytest.mark.parametrize(("written", "spoken"), EVERYDAY)
async def test_everyday_sentence(written, spoken):
    assert await DEFAULT_FORMATTER(written, "*", Language.DE) == spoken
    assert await FULL_FORMATTER(written, "*", Language.DE) == spoken


def test_every_category_german_writes_has_cases():
    assert German.categories <= categories_with_cases(CASES)
