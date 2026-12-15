#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for how text transforms are given the language of the text."""

import pytest

from pipecat.frames.frames import (
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
)
from pipecat.processors.aggregators.llm_text_processor import LLMTextProcessor
from pipecat.tests.utils import run_test
from pipecat.transcriptions.language import Language
from pipecat.utils.text.transforms.text_transform import apply_text_transform, to_language

# Calling a transform


@pytest.mark.asyncio
async def test_a_transform_without_a_language_argument_is_called_as_before():
    async def upper(text, text_type):
        return text.upper()

    assert await apply_text_transform(upper, "hi", "*", Language.ES) == "HI"


@pytest.mark.asyncio
@pytest.mark.parametrize("keyword_only", [False, True])
async def test_a_transform_with_a_language_argument_is_given_the_language(keyword_only):
    if keyword_only:

        async def tag(text, text_type, *, language):
            return f"{text} [{language}]"
    else:

        async def tag(text, text_type, language):
            return f"{text} [{language}]"

    assert await apply_text_transform(tag, "hi", "*", Language.ES) == "hi [es]"


@pytest.mark.asyncio
async def test_a_transform_with_an_unrelated_third_argument_is_not_given_the_language():
    async def suffix(text, text_type, suffix="!"):
        return text + suffix

    assert await apply_text_transform(suffix, "hi", "*", Language.ES) == "hi!"


def test_a_language_code_is_read_as_a_language():
    assert to_language("es-ES") == Language.ES_ES
    assert to_language(Language.EN) == Language.EN
    assert to_language("not-a-language") is None
    assert to_language(None) is None


# Where the language comes from


@pytest.mark.asyncio
async def test_llm_text_processor_transforms_are_given_its_language():
    seen: list[Language | None] = []

    async def record(text, text_type, language):
        seen.append(language)
        return text

    await run_test(
        LLMTextProcessor(text_transforms=[("*", record)], language="es"),
        frames_to_send=[
            LLMFullResponseStartFrame(),
            LLMTextFrame("Hola."),
            LLMFullResponseEndFrame(),
        ],
    )

    assert seen and set(seen) == {Language.ES}
