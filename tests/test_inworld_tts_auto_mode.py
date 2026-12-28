#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for the Inworld WebSocket TTS auto-mode strategy."""

import pytest

from pipecat.frames.frames import TTSSpeakFrame
from pipecat.services.inworld.tts import InworldTTSService
from pipecat.services.tts_service import TextAggregationMode
from pipecat.tests.utils import run_test
from tests.inworld_tts_helpers import fake_inworld


async def _create_config(monkeypatch, **kwargs) -> dict:
    """The configuration the service creates its context with."""
    sent = fake_inworld(monkeypatch)
    model = kwargs.pop("model", "inworld-tts-2")
    service = InworldTTSService(
        api_key="test", settings=InworldTTSService.Settings(model=model), **kwargs
    )
    await run_test(service, frames_to_send=[TTSSpeakFrame("Hello there.")])
    return sent[0]["create"]


@pytest.mark.asyncio
async def test_token_mode_uses_sentence_boundary(monkeypatch):
    config = await _create_config(monkeypatch, text_aggregation_mode=TextAggregationMode.TOKEN)
    assert config["autoMode"] is True
    assert config["autoModeStrategy"] == "SENTENCE_BOUNDARY"
    assert "bufferCharThreshold" not in config


@pytest.mark.asyncio
async def test_sentence_boundary_sends_a_set_buffer_char_threshold(monkeypatch):
    config = await _create_config(
        monkeypatch, text_aggregation_mode=TextAggregationMode.TOKEN, buffer_char_threshold=400
    )
    assert config["autoModeStrategy"] == "SENTENCE_BOUNDARY"
    assert config["bufferCharThreshold"] == 400


@pytest.mark.asyncio
async def test_buffer_args_override_params(monkeypatch):
    with pytest.deprecated_call():
        params = InworldTTSService.InputParams(max_buffer_delay_ms=1000, buffer_char_threshold=400)
        config = await _create_config(
            monkeypatch, params=params, max_buffer_delay_ms=500, buffer_char_threshold=100
        )
    assert config["maxBufferDelayMs"] == 500
    assert config["bufferCharThreshold"] == 100


@pytest.mark.asyncio
async def test_buffer_params_apply_without_args(monkeypatch):
    with pytest.deprecated_call():
        params = InworldTTSService.InputParams(max_buffer_delay_ms=1000, buffer_char_threshold=400)
        config = await _create_config(monkeypatch, params=params)
    assert config["maxBufferDelayMs"] == 1000
    assert config["bufferCharThreshold"] == 400


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "kwargs",
    [
        {"text_aggregation_mode": TextAggregationMode.SENTENCE},
        {"text_aggregation_mode": TextAggregationMode.TOKEN, "model": "inworld-tts-1.5-max"},
        {"text_aggregation_mode": TextAggregationMode.TOKEN, "auto_mode": False},
    ],
)
async def test_sentence_boundary_not_requested(monkeypatch, kwargs):
    config = await _create_config(monkeypatch, **kwargs)
    assert "autoModeStrategy" not in config
    assert config["bufferCharThreshold"] == 250
