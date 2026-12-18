#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Run every language's cases for the transforms that write words.

The cases live in ``tests/text_transform_cases/``, one module per language. Beyond
them, every category a registered language writes must have cases, and every
transform must handle any text in every language and region it writes without
failing.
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
    Noun,
    PluralCategory,
    SpokenLanguage,
    TransformCategory,
    Unit,
    register_language,
    registered_languages,
    spoken_language,
    unregister_language,
)
from pipecat.utils.text.transforms.text_transform import to_language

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


def _category(transform: str) -> TransformCategory | None:
    """The category a transform, named as in ``TRANSFORMS``, writes, if it writes one."""
    name = transform.split("(")[0]
    return next((c for c in TransformCategory if c.value == name), None)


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


@pytest.mark.parametrize(
    ("language_class", "category"),
    [
        pytest.param(language_class, category, id=f"{language_class.__name__}-{category.value}")
        for language_class in registered_languages()
        for category in sorted(language_class.categories, key=lambda c: c.value)
    ],
)
def test_every_category_a_language_writes_has_cases(language_class, category):
    covered = {
        _base(language)
        for _, module in _case_modules()
        for name, cases in module.CASES.items()
        if _category(name) is category
        for language, _, _ in cases
    }

    assert _base(language_class.language) in covered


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
    category = _category(transform)
    written = [
        language
        for language in Language
        if (spoken := spoken_language(language)) and category in spoken.categories
    ]
    rng = random.Random(0)
    texts = ["".join(rng.choices(_PIECES, k=rng.randint(1, 8))) for _ in range(300)]

    for language in [None, *written]:
        for text in texts:
            assert isinstance(await TRANSFORMS[transform](text, "*", language), str)


# A language defined outside Pipecat


class _Italian(SpokenLanguage):
    language = Language.IT
    categories = frozenset({TransformCategory.PERCENTAGES, TransformCategory.UNITS})
    decimal, group = ",", "."
    point, minus, to = "virgola", "meno", "a"
    percent = "per cento"
    unit_names = {Unit.KILOMETER: Noun("chilometro", "chilometri", few="chilometri pochi")}
    per = "all'"

    def plural_category(self, n: int, fraction: str = "") -> PluralCategory:
        # Not Italian's rule: one that uses a third category, to check it is read.
        if not fraction and 2 <= n <= 4:
            return PluralCategory.FEW
        return super().plural_category(n, fraction)

    async def rewrite(self, category: TransformCategory, text: str) -> str | None:
        if category is TransformCategory.PERCENTAGES and "%%" in text:
            return text.replace("%%", " per mille")
        return None


@pytest.fixture
def italian():
    register_language(_Italian)
    yield
    unregister_language(_Italian)


@pytest.mark.asyncio
async def test_a_registered_language_is_written_by_the_transforms(italian):
    assert (
        await expand_percentages()("Il 12,5%", "*", Language.IT)
        == "Il dodici virgola cinque per cento"
    )
    assert await expand_percentages()("Il 5-10%", "*", Language.IT_CH) == "Il 5 a dieci per cento"


@pytest.mark.asyncio
async def test_a_registered_language_names_a_noun_by_its_plural_category(italian):
    assert await expand_units("1 km, 3 km, 7 km", "*", Language.IT) == (
        "1 chilometro, 3 chilometri pochi, 7 chilometri"
    )


@pytest.mark.asyncio
async def test_a_unit_a_language_doesnt_name_is_left_unchanged(italian):
    assert await expand_units("5 kg, 25°C", "*", Language.IT) == "5 kg, 25°C"


@pytest.mark.asyncio
async def test_a_category_a_language_doesnt_write_is_left_unchanged(italian):
    assert await expand_currency("Costa $5", "*", Language.IT) == "Costa $5"


@pytest.mark.asyncio
async def test_a_language_may_rewrite_a_category_with_its_own_code(italian):
    assert await expand_percentages()("Il 5%%", "*", Language.IT) == "Il 5 per mille"


@pytest.mark.asyncio
async def test_an_unregistered_language_is_no_longer_written():
    register_language(_Italian)
    unregister_language(_Italian)

    assert await expand_percentages()("Il 50%", "*", Language.IT) == "Il 50%"
