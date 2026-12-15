#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Run every language's cases for the transforms that write words.

The cases live in ``tests/text_transform_cases/``, one module per language. Beyond
them, every language a transform supports must have cases, and every transform must
handle any text in every language and region it lists without failing.
"""

import importlib
import pkgutil
import random

import pytest

import tests.text_transform_cases as cases_package
from pipecat.transcriptions.language import Language
from pipecat.utils.text.transforms import (
    VoiceFormatter,
    email_to_speech,
    expand_currency,
    expand_numbers,
    expand_percentages,
    expand_units,
    normalize_dates,
)
from pipecat.utils.text.transforms.languages import (
    CURRENCY,
    DATES,
    EMAIL,
    NUMBERS,
    PERCENT,
    UNITS,
)
from pipecat.utils.text.transforms.text_transform import language_entry, to_language

# Each transform a case may name.
TRANSFORMS = {
    "expand_numbers": expand_numbers(digit_cutoff=None),
    "expand_numbers(digit_cutoff=2025)": expand_numbers(digit_cutoff=2025),
    "expand_percentages": expand_percentages(),
    "expand_percentages(read_trailing_zeros=True)": expand_percentages(read_trailing_zeros=True),
    "expand_currency": expand_currency,
    "expand_units": expand_units,
    "email_to_speech": email_to_speech,
    "normalize_dates": normalize_dates,
    "VoiceFormatter": VoiceFormatter(),
}

# The language table each transform reads: it supports the languages in it.
TABLES = {
    "expand_numbers": NUMBERS,
    "expand_percentages": PERCENT,
    "expand_currency": CURRENCY,
    "expand_units": UNITS,
    "email_to_speech": EMAIL,
    "normalize_dates": DATES,
}


def _base(language: Language) -> Language | None:
    return to_language(language.value.split("-")[0])


def _case_modules():
    for module in pkgutil.iter_modules(cases_package.__path__):
        yield module.name, importlib.import_module(f"{cases_package.__name__}.{module.name}")


def _cases():
    for module_name, module in _case_modules():
        for transform, cases in module.CASES.items():
            for language, written, spoken in cases:
                yield pytest.param(
                    transform, language, written, spoken, id=f"{module_name}-{transform}-{written}"
                )


@pytest.mark.asyncio
@pytest.mark.parametrize(("transform", "language", "written", "spoken"), list(_cases()))
async def test_case(transform, language, written, spoken):
    assert await TRANSFORMS[transform](written, "*", language) == spoken


@pytest.mark.parametrize("transform", TABLES)
def test_every_supported_language_has_cases(transform):
    covered = {
        _base(language)
        for _, module in _case_modules()
        for name, cases in module.CASES.items()
        if name.split("(")[0] == transform
        for language, _, _ in cases
    }
    supported = {_base(language) for language in TABLES[transform]}

    assert supported <= covered, f"{transform} has no cases for {supported - covered}"


@pytest.mark.parametrize("table", [PERCENT, CURRENCY, UNITS])
def test_every_number_like_language_has_number_conventions(table):
    for language in table:
        assert language_entry(NUMBERS, language) is not None, language


# Text made of the pieces the transforms read, joined at random.
_PIECES = [
    "5", "10", "21", "200", "1", "2023", "3.5", "3,5", "1,000", "1.000", ".5", ",5",
    "1,234.50", "1.234,50", "1,00,000", "-", "−", "–", " ", "%", " %", ",", ".", ":", "/",
    "x", "Q3", "$", "€", "£", "¥", "₹", "Rs ", "US$", "MX$", " €", " million", " millones",
    " mil", "k", "bn", " km", "km", " mi", " kg", "°C", " °F", "/h", " mph", "05/10/2023",
    "2023-05-10", "01/01/2000", "ana@x.es",
]  # fmt: skip


@pytest.mark.asyncio
@pytest.mark.parametrize("transform", [name for name in TRANSFORMS if name != "VoiceFormatter"])
async def test_transforms_handle_any_text_in_every_language(transform):
    table = TABLES[transform.split("(")[0]]
    rng = random.Random(0)
    texts = ["".join(rng.choices(_PIECES, k=rng.randint(1, 8))) for _ in range(300)]

    for language in [None, *table]:
        for text in texts:
            assert isinstance(await TRANSFORMS[transform](text, "*", language), str)
