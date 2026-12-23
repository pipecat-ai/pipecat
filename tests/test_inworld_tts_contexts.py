#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for InworldTTSService context lifecycle."""

import pytest

from pipecat.frames.frames import LLMFullResponseEndFrame, LLMFullResponseStartFrame, LLMTextFrame
from pipecat.services.inworld.tts import InworldTTSService
from pipecat.tests.utils import run_test
from tests.inworld_tts_helpers import fake_inworld, message_kinds


@pytest.mark.asyncio
async def test_context_is_created_with_first_text(monkeypatch):
    sent = fake_inworld(monkeypatch)

    await run_test(
        InworldTTSService(api_key="test-key"),
        frames_to_send=[
            LLMFullResponseStartFrame(),
            LLMTextFrame("Hello there. "),
            LLMTextFrame("How are you? "),
            LLMFullResponseEndFrame(),
        ],
    )

    assert message_kinds(sent)[:3] == ["create", "send_text", "send_text"]
    assert len({m["contextId"] for m in sent}) == 1


@pytest.mark.asyncio
async def test_turn_without_text_sends_nothing(monkeypatch):
    sent = fake_inworld(monkeypatch)

    await run_test(
        InworldTTSService(api_key="test-key"),
        frames_to_send=[LLMFullResponseStartFrame(), LLMFullResponseEndFrame()],
    )

    assert sent == []


@pytest.mark.asyncio
async def test_turn_with_text_is_flushed_and_closed(monkeypatch):
    sent = fake_inworld(monkeypatch)

    await run_test(
        InworldTTSService(api_key="test-key"),
        frames_to_send=[
            LLMFullResponseStartFrame(),
            LLMTextFrame("Hello there. "),
            LLMFullResponseEndFrame(),
        ],
    )

    assert message_kinds(sent) == ["create", "send_text", "flush_context", "close_context"]
