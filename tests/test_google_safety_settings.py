#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for safety settings support in GoogleLLMService."""

import pytest
from google.genai.types import (
    GenerateContentConfig,
    HarmBlockThreshold,
    HarmCategory,
    SafetySetting,
)

from pipecat.frames.frames import LLMContextFrame, LLMUpdateSettingsFrame
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.services.google.llm import GoogleLLMService, GoogleLLMSettings
from pipecat.tests.utils import run_test
from pipecat.utils.types import is_given
from tests.google_llm_helpers import FakeGenaiModels, google_llm_service


def _safety_setting(
    category: HarmCategory = HarmCategory.HARM_CATEGORY_HATE_SPEECH,
    threshold: HarmBlockThreshold = HarmBlockThreshold.BLOCK_LOW_AND_ABOVE,
) -> SafetySetting:
    return SafetySetting(category=category, threshold=threshold)


async def _sent_config(**kwargs) -> GenerateContentConfig:
    """The generation config a one-shot request carries."""
    models = FakeGenaiModels()
    service = google_llm_service(models, **kwargs)

    await service.run_inference(LLMContext())

    return models.requests[-1]["config"]


@pytest.mark.asyncio
async def test_safety_settings_omitted_by_default():
    """Requests carry no safety settings unless configured."""
    config = await _sent_config()

    assert config.safety_settings is None


@pytest.mark.asyncio
async def test_safety_settings_sent_with_the_request():
    """Configured safety settings reach the request's config."""
    config = await _sent_config(
        settings=GoogleLLMService.Settings(safety_settings=[_safety_setting()])
    )

    assert config.safety_settings is not None
    assert config.safety_settings[0].category == HarmCategory.HARM_CATEGORY_HATE_SPEECH
    assert config.safety_settings[0].threshold == HarmBlockThreshold.BLOCK_LOW_AND_ABOVE


@pytest.mark.asyncio
async def test_safety_settings_updated_at_runtime():
    """A settings delta replaces the safety settings on the live service."""
    models = FakeGenaiModels()
    service = google_llm_service(
        models, settings=GoogleLLMService.Settings(safety_settings=[_safety_setting()])
    )
    updated = [
        _safety_setting(
            category=HarmCategory.HARM_CATEGORY_DANGEROUS_CONTENT,
            threshold=HarmBlockThreshold.BLOCK_NONE,
        )
    ]

    await run_test(
        service,
        frames_to_send=[
            LLMUpdateSettingsFrame(delta=GoogleLLMService.Settings(safety_settings=updated)),
            LLMContextFrame(LLMContext()),
        ],
    )

    assert models.requests[-1]["config"].safety_settings == updated


def test_from_mapping_coerces_dict_entries():
    """Plain dicts from a dict-based settings update become SafetySetting objects."""
    settings = GoogleLLMSettings.from_mapping(
        {
            "safety_settings": [
                {
                    "category": "HARM_CATEGORY_HATE_SPEECH",
                    "threshold": "BLOCK_LOW_AND_ABOVE",
                }
            ]
        }
    )

    assert settings.safety_settings == [_safety_setting()]


def test_from_mapping_leaves_safety_setting_objects_untouched():
    """Already-typed entries pass through from_mapping unchanged."""
    safety = [_safety_setting()]

    settings = GoogleLLMSettings.from_mapping({"safety_settings": safety})

    assert settings.safety_settings == safety


def test_from_mapping_without_safety_settings_is_not_given():
    """Omitting safety_settings leaves the delta field unset."""
    settings = GoogleLLMSettings.from_mapping({"temperature": 0.5})

    assert not is_given(settings.safety_settings)
