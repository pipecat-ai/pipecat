#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for how OpenAIRealtimeTTSService maps Realtime responses to audio contexts."""

import base64
from unittest.mock import AsyncMock

import pytest

from pipecat.frames.frames import TTSAudioRawFrame, TTSStoppedFrame
from pipecat.services.openai.tts import OpenAIRealtimeTTSService


def _service(monkeypatch, **settings) -> tuple[OpenAIRealtimeTTSService, list[dict], list, set]:
    """Build a service that records what it sends and appends to audio contexts."""
    service = OpenAIRealtimeTTSService(
        api_key="test-key", settings=OpenAIRealtimeTTSService.Settings(**settings)
    )
    sent: list[dict] = []
    appended: list = []
    contexts = {"ctx-a", "ctx-b"}

    async def ws_send(message: dict):
        sent.append(message)

    async def append(context_id, item):
        appended.append((context_id, item))

    async def remove(context_id):
        appended.append((context_id, None))
        contexts.discard(context_id)

    monkeypatch.setattr(service, "_ws_send", ws_send)
    monkeypatch.setattr(service, "append_to_audio_context", append)
    monkeypatch.setattr(service, "remove_audio_context", remove)
    monkeypatch.setattr(service, "audio_context_available", lambda c: c in contexts)
    for name in ("stop_ttfb_metrics", "stop_all_metrics"):
        monkeypatch.setattr(service, name, AsyncMock())
    return service, sent, appended, contexts


def _created(context_id: str, response_id: str) -> dict:
    return {
        "type": "response.created",
        "response": {"id": response_id, "metadata": {"context_id": context_id}},
    }


def _done(response_id: str, status: str = "completed") -> dict:
    return {"type": "response.done", "response": {"id": response_id, "status": status}}


def _delta(response_id: str, audio: bytes) -> dict:
    return {
        "type": "response.output_audio.delta",
        "response_id": response_id,
        "delta": base64.b64encode(audio).decode(),
    }


def test_each_sentence_gets_its_own_audio_context():
    # Responses run in parallel, so sentences sharing a context would interleave.
    service = OpenAIRealtimeTTSService(api_key="test-key")
    assert service._reuse_context_id_within_turn is False


@pytest.mark.asyncio
async def test_response_is_out_of_band_and_names_its_context(monkeypatch):
    service, sent, _, _ = _service(monkeypatch, voice="cedar", instructions="Speak slowly.")

    await service._send_response_create("Hello.", "ctx-a")

    response = sent[-1]["response"]
    assert response["conversation"] == "none"
    assert response["metadata"] == {"context_id": "ctx-a"}
    assert response["input"][0]["content"][0]["text"] == "Hello."
    assert response["audio"]["output"]["voice"] == "cedar"
    assert "Speak slowly." in response["instructions"]


@pytest.mark.asyncio
async def test_parallel_responses_append_to_their_own_contexts(monkeypatch):
    service, _, appended, _ = _service(monkeypatch)

    await service._handle_response_created(_created("ctx-a", "resp-a"))
    await service._handle_response_created(_created("ctx-b", "resp-b"))
    await service._handle_audio_delta(_delta("resp-b", b"\x03\x04"))
    await service._handle_audio_delta(_delta("resp-a", b"\x01\x02"))
    await service._handle_audio_delta(_delta("resp-unknown", b"\x05\x06"))

    audio = [(c, f.audio) for c, f in appended if isinstance(f, TTSAudioRawFrame)]
    assert audio == [("ctx-b", b"\x03\x04"), ("ctx-a", b"\x01\x02")]


@pytest.mark.asyncio
async def test_audio_is_labelled_with_the_sessions_24khz_rate(monkeypatch):
    # The base class resamples to the pipeline's rate only when the label differs.
    service, _, appended, _ = _service(monkeypatch)
    service._sample_rate = 8000

    await service._handle_response_created(_created("ctx-a", "resp-a"))
    await service._handle_audio_delta(_delta("resp-a", b"\x01\x02"))

    _, frame = appended[0]
    assert frame.sample_rate == 24000


@pytest.mark.asyncio
async def test_response_done_closes_its_context(monkeypatch):
    service, _, appended, _ = _service(monkeypatch)

    await service._handle_response_created(_created("ctx-a", "resp-a"))
    await service._handle_response_done(_done("resp-a"))

    assert [(c, type(item)) for c, item in appended] == [
        ("ctx-a", TTSStoppedFrame),
        ("ctx-a", type(None)),
    ]


@pytest.mark.asyncio
async def test_interruption_cancels_the_contexts_response(monkeypatch):
    service, sent, appended, contexts = _service(monkeypatch)
    await service._handle_response_created(_created("ctx-a", "resp-a"))
    await service._handle_response_created(_created("ctx-b", "resp-b"))

    await service.on_audio_context_interrupted("ctx-a")
    contexts.discard("ctx-a")

    assert sent == [{"type": "response.cancel", "response_id": "resp-a"}]
    await service._handle_audio_delta(_delta("resp-a", b"\x01\x02"))
    await service._handle_audio_delta(_delta("resp-b", b"\x03\x04"))
    assert [c for c, f in appended if isinstance(f, TTSAudioRawFrame)] == ["ctx-b"]


@pytest.mark.asyncio
async def test_response_for_an_interrupted_context_is_cancelled_when_created(monkeypatch):
    service, sent, _, contexts = _service(monkeypatch)
    contexts.discard("ctx-a")

    await service._handle_response_created(_created("ctx-a", "resp-a"))

    assert sent == [{"type": "response.cancel", "response_id": "resp-a"}]


@pytest.mark.asyncio
async def test_error_events_are_reported_without_closing_the_session(monkeypatch):
    service, _, _, _ = _service(monkeypatch)
    push_error = AsyncMock()
    monkeypatch.setattr(service, "push_error", push_error)

    await service._handle_error({"type": "error", "error": {"code": "invalid_value"}})
    await service._handle_error({"type": "error", "error": {"code": "response_cancel_not_active"}})

    push_error.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "model,expected",
    [
        ("gpt-realtime-2.1-mini", {"effort": "minimal"}),
        ("gpt-realtime-2", {"effort": "minimal"}),
        ("gpt-realtime-mini", None),
        ("gpt-realtime-2025-08-28", None),
    ],
)
async def test_reasoning_is_sent_only_to_reasoning_models(monkeypatch, model, expected):
    service, sent, _, _ = _service(monkeypatch, model=model)

    await service._send_response_create("Hello.", "ctx-a")

    assert sent[-1]["response"].get("reasoning") == expected


@pytest.mark.asyncio
async def test_model_change_reconnects_and_speed_change_updates_the_session(monkeypatch):
    service, sent, _, _ = _service(monkeypatch)
    calls: list[str] = []
    monkeypatch.setattr(service, "_disconnect", AsyncMock(side_effect=lambda: calls.append("d")))
    monkeypatch.setattr(service, "_connect", AsyncMock(side_effect=lambda: calls.append("c")))

    await service._update_settings(OpenAIRealtimeTTSService.Settings(speed=1.2))
    assert calls == []
    assert sent[-1]["type"] == "session.update"
    assert sent[-1]["session"]["audio"]["output"]["speed"] == 1.2

    await service._update_settings(OpenAIRealtimeTTSService.Settings(model="gpt-realtime-2.1"))
    assert calls == ["d", "c"]


@pytest.mark.asyncio
async def test_clearing_speed_resets_the_session_to_normal_speed(monkeypatch):
    # session.update keeps fields it leaves out, so a cleared speed must be sent.
    service, sent, _, _ = _service(monkeypatch, speed=1.5)

    await service._update_settings(OpenAIRealtimeTTSService.Settings(speed=None))

    assert sent[-1]["type"] == "session.update"
    assert sent[-1]["session"]["audio"]["output"]["speed"] == 1.0
