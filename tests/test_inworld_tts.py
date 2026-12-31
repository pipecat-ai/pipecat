#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for runtime settings changes on the Inworld TTS services."""

import pytest

from pipecat.frames.frames import (
    AggregatedTextFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
    TTSTextFrame,
    TTSUpdateSettingsFrame,
)
from pipecat.services.inworld.tts import InworldHttpTTSService, InworldTTSService
from pipecat.services.tts_service import TextAggregationMode
from pipecat.tests.utils import SleepFrame, run_test
from pipecat.transcriptions.language import Language
from tests.inworld_tts_helpers import fake_inworld, message_kinds


class _FakeHttpResponse:
    """A rejected request, which ends the synthesis once the payload is recorded."""

    status = 400

    async def text(self):
        return "rejected"

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        return False


class _FakeHttpSession:
    """Records the JSON payload of each POST."""

    def __init__(self):
        self.payloads: list[dict] = []

    def post(self, url, json=None, headers=None):
        self.payloads.append(json)
        return _FakeHttpResponse()


def _service(**kwargs) -> InworldTTSService:
    return InworldTTSService(
        api_key="test-key",
        settings=InworldTTSService.Settings(language=Language.EN),
        **kwargs,
    )


@pytest.mark.asyncio
async def test_settings_change_mid_turn_finishes_the_context_without_reconnecting(monkeypatch):
    sent = fake_inworld(monkeypatch)
    service = _service()
    connections = []

    @service.event_handler("on_connected")
    async def on_connected(service):
        connections.append(service)

    await run_test(
        service,
        frames_to_send=[
            LLMFullResponseStartFrame(),
            LLMTextFrame("Hello there. "),
            LLMTextFrame("How are"),
            TTSUpdateSettingsFrame(delta=InworldTTSService.Settings(language=Language.ES)),
            SleepFrame(sleep=0.1),
            LLMFullResponseEndFrame(),
        ],
    )

    assert message_kinds(sent)[:4] == ["create", "send_text", "flush_context", "close_context"]
    assert len({m["contextId"] for m in sent[:4]}) == 1
    assert len(connections) == 1


@pytest.mark.asyncio
async def test_settings_change_mid_sentence_keeps_the_spoken_prefix(monkeypatch):
    fake_inworld(
        monkeypatch,
        word_alignment={
            "words": ["Hi", "there"],
            "wordStartTimeSeconds": [0.0, 0.01],
            "wordEndTimeSeconds": [0.01, 0.02],
        },
    )

    down, _ = await run_test(
        _service(text_aggregation_mode=TextAggregationMode.TOKEN),
        frames_to_send=[
            LLMFullResponseStartFrame(),
            LLMTextFrame("Hi there"),
            TTSUpdateSettingsFrame(delta=InworldTTSService.Settings(language=Language.ES)),
            SleepFrame(sleep=0.1),
            LLMFullResponseEndFrame(),
        ],
    )

    sentences = [
        f.text
        for f in down
        if isinstance(f, AggregatedTextFrame) and not isinstance(f, TTSTextFrame)
    ]
    assert sentences == ["Hi there"]
    assert [f.text for f in down if isinstance(f, TTSTextFrame)] == ["Hi", "there"]


@pytest.mark.asyncio
async def test_unchanged_settings_mid_turn_keep_the_context(monkeypatch):
    sent = fake_inworld(monkeypatch)

    await run_test(
        _service(),
        frames_to_send=[
            LLMFullResponseStartFrame(),
            LLMTextFrame("Hello there. "),
            LLMTextFrame("How are you? "),
            TTSUpdateSettingsFrame(delta=InworldTTSService.Settings()),
            LLMFullResponseEndFrame(),
        ],
    )

    assert message_kinds(sent) == [
        "create",
        "send_text",
        "send_text",
        "flush_context",
        "close_context",
    ]


@pytest.mark.asyncio
async def test_settings_change_between_turns_applies_to_the_next_context(monkeypatch):
    sent = fake_inworld(monkeypatch)

    await run_test(
        _service(),
        frames_to_send=[
            TTSUpdateSettingsFrame(delta=InworldTTSService.Settings(language=Language.ES)),
            LLMFullResponseStartFrame(),
            LLMTextFrame("Hola amigo. "),
            LLMFullResponseEndFrame(),
        ],
    )

    assert message_kinds(sent) == ["create", "send_text", "flush_context", "close_context"]
    assert sent[0]["create"]["language"] == "es-ES"


@pytest.mark.asyncio
async def test_http_settings_change_applies_to_the_next_request():
    session = _FakeHttpSession()

    await run_test(
        InworldHttpTTSService(
            api_key="test-key",
            aiohttp_session=session,
            settings=InworldHttpTTSService.Settings(language=Language.EN),
        ),
        frames_to_send=[
            LLMFullResponseStartFrame(),
            LLMTextFrame("Hello there. "),
            LLMFullResponseEndFrame(),
            TTSUpdateSettingsFrame(delta=InworldHttpTTSService.Settings(language=Language.ES)),
            LLMFullResponseStartFrame(),
            LLMTextFrame("Hola amigo. "),
            LLMFullResponseEndFrame(),
        ],
    )

    assert [p["language"] for p in session.payloads] == ["en-US", "es-ES"]
