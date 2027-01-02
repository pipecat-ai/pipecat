#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for language settings in GeminiLiveLLMService."""

import pytest

from pipecat.frames.frames import LLMUpdateSettingsFrame
from pipecat.services.google.gemini_live.llm import GeminiLiveLLMService
from pipecat.transcriptions.language import Language
from tests.gemini_live_helpers import FakeLiveAPI, LivePipeline


def _service(**settings) -> GeminiLiveLLMService:
    return FakeLiveAPI().service(settings=GeminiLiveLLMService.Settings(**settings))


async def _updated_language(language: Language | str) -> str | None:
    """Update a running service's language and return the language it settles on."""
    service = _service()
    async with LivePipeline(service).running() as pipeline:
        await pipeline.send(
            LLMUpdateSettingsFrame(delta=GeminiLiveLLMService.Settings(language=language))
        )
    assert isinstance(service.settings, GeminiLiveLLMService.Settings)
    return service.settings.language


def test_constructor_converts_language_to_locale_code():
    service = _service(language=Language.ES)
    assert service.settings.language == "es-ES"


def test_constructor_keeps_language_string_as_given():
    service = _service(language="es-MX")
    assert service.settings.language == "es-MX"


@pytest.mark.asyncio
async def test_settings_update_converts_language_to_locale_code():
    assert await _updated_language(Language.FR) == "fr-FR"


@pytest.mark.asyncio
async def test_settings_update_keeps_language_string_as_given():
    assert await _updated_language("fr-CA") == "fr-CA"
