#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for InworldTTSService context lifecycle."""

import pytest

from pipecat.frames.frames import (
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
    TTSUpdateSettingsFrame,
)
from pipecat.services.inworld.tts import InworldTTSService
from pipecat.tests.utils import run_test
from pipecat.transcriptions.language import Language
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


@pytest.mark.asyncio
async def test_settings_change_mid_turn_moves_the_rest_of_the_turn_to_a_new_context(monkeypatch):
    sent = fake_inworld(monkeypatch)

    await run_test(
        InworldTTSService(
            api_key="test-key", settings=InworldTTSService.Settings(language=Language.EN)
        ),
        frames_to_send=[
            LLMFullResponseStartFrame(),
            LLMTextFrame("Hello there. "),
            LLMTextFrame("How are you? "),
            TTSUpdateSettingsFrame(delta=InworldTTSService.Settings(language=Language.ES)),
            LLMTextFrame("Hola amigo. "),
            LLMTextFrame("Buenos dias. "),
            LLMFullResponseEndFrame(),
        ],
    )

    creates = [m for m in sent if "create" in m]
    assert [m["create"]["language"] for m in creates] == ["en-US", "es-ES"]
    old, new = (m["contextId"] for m in creates)
    assert old != new

    spoken = {
        context_id: "".join(
            m["send_text"]["text"]
            for m in sent
            if "send_text" in m and m["contextId"] == context_id
        )
        for context_id in (old, new)
    }
    # The second sentence is still being aggregated when the settings change, so it
    # is spoken with the new ones.
    assert spoken[old].strip() == "Hello there."
    assert "How are you?" in spoken[new]
    assert "Hola amigo." in spoken[new]
    assert message_kinds([m for m in sent if m["contextId"] == old])[-2:] == [
        "flush_context",
        "close_context",
    ]
