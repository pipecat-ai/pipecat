#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for Gemini TTS in expressive conversation."""

from unittest.mock import patch

import pytest

from pipecat.adapters.tts.base_expression_adapter import BaseExpressionAdapter
from pipecat.adapters.tts.services.gemini_adapter import Gemini38ExpressionAdapter
from pipecat.expressive.expression import DeliveryScope
from pipecat.services.google.gemini_live.tts import GeminiTTSService


class TestGemini38ExpressionAdapter:
    def test_performs_every_universal_delivery_between_sentences(self):
        capabilities = Gemini38ExpressionAdapter().capabilities()
        assert capabilities.allows_free_text_delivery
        assert not capabilities.allows_free_text_sounds
        assert capabilities.delivery_scope == DeliveryScope.SENTENCE
        assert capabilities.emphasis
        assert capabilities.sound_name("clear throat") == "throat-clearing"
        # Delivery is free text, so a name that isn't universal is performed as written,
        # while sounds are a fixed list.
        assert capabilities.delivery_name("british accent") == "british accent"
        assert capabilities.sound_name("beatbox") is None

    def test_delivery_is_a_request_style(self):
        adapter = Gemini38ExpressionAdapter()
        assert adapter.request_settings(["calm", "slow"]) == {"style": "calm, speaking slowly"}
        assert adapter.request_settings(["emphasis"]) == {}
        assert adapter.request_settings([]) == {}
        assert adapter.format_text("Hi.", ["calm"], None) == "Hi."

    def test_emphasis_is_written_in_capitals(self):
        assert Gemini38ExpressionAdapter().format_text("now", ["emphasis"], None) == "NOW"

    def test_sounds_and_pauses(self):
        adapter = Gemini38ExpressionAdapter()
        assert adapter.format_sound("laugh") == " <laugh> "
        assert adapter.format_pause(600) == " <short pause> "
        assert adapter.format_pause(1500) == " <long pause> "


@patch("google.genai.Client")
@pytest.mark.parametrize(
    "model, use_genai, adapter",
    [
        ("gemini-3.8-flash-lite-tts", True, Gemini38ExpressionAdapter),
        ("gemini-3.1-flash-tts-preview", True, BaseExpressionAdapter),
        ("gemini-3.8-flash-tts", False, BaseExpressionAdapter),
    ],
)
def test_expression_adapter_follows_the_model_and_backend(
    mock_genai_client_class, model, use_genai, adapter
):
    with patch("pipecat.services.google.tts.GoogleBaseTTSService._create_client"):
        service = GeminiTTSService(
            api_key="key", use_genai=use_genai, settings=GeminiTTSService.Settings(model=model)
        )
    assert type(service.get_expression_adapter()) is adapter
