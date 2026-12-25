#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for DeepgramSageMakerTTSService."""

import asyncio
import json
from urllib.parse import parse_qs

import pytest

pytest.importorskip("aws_sdk_sagemaker_runtime_http2")

from aws_sdk_sagemaker_runtime_http2.models import (  # noqa: E402
    ResponsePayloadPart,
    ResponseStreamEventPayloadPart,
)

import pipecat.services.deepgram.sagemaker.tts as deepgram_sagemaker_tts  # noqa: E402
from pipecat.frames.frames import (  # noqa: E402
    InterruptionFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
    MetricsFrame,
    TTSAudioRawFrame,
    TTSSpeakFrame,
    TTSStartedFrame,
    TTSStoppedFrame,
    TTSUpdateSettingsFrame,
)
from pipecat.metrics.metrics import TTSUsageMetricsData  # noqa: E402
from pipecat.pipeline.worker import PipelineParams  # noqa: E402
from pipecat.services.deepgram.sagemaker.tts import DeepgramSageMakerTTSService  # noqa: E402
from pipecat.services.tts_service import TextAggregationMode  # noqa: E402
from pipecat.tests.utils import WaitUntilFrame, run_test  # noqa: E402


class _FakeBidiClient:
    """Answers each Speak message with audio and each Flush with Flushed.

    Responses take ``response_delay`` seconds each, and closing the session
    drops the ones still to come. Starting a session takes ``start_delay``
    seconds, and the first session for a voice in ``unavailable_voices`` fails
    to start. Like the real client, it refuses to send on a session that isn't
    active.
    """

    response_delay = 0.0
    start_delay = 0.0
    unavailable_voices: set[str] = set()

    def __init__(self, *, model_query_string: str, **kwargs):
        self.voice = parse_qs(model_query_string)["model"][0]
        self.spoken: list[str] = []
        self.is_active = False
        self._responses: asyncio.Queue[ResponseStreamEventPayloadPart] = asyncio.Queue()

    async def start_session(self):
        await asyncio.sleep(self.start_delay)
        if self.voice in self.unavailable_voices:
            self.unavailable_voices.remove(self.voice)
            raise RuntimeError("endpoint unavailable")
        self.is_active = True

    async def send_json(self, data: dict):
        if not self.is_active:
            raise RuntimeError("BiDi session not active")
        if data["type"] == "Speak":
            self.spoken.append(data["text"].strip())
            self._respond(b"\x00\x01" * 1600)
        elif data["type"] == "Flush":
            self._respond(json.dumps({"type": "Flushed", "sequence_id": 0}).encode())

    async def receive_response(self) -> ResponseStreamEventPayloadPart:
        response = await self._responses.get()
        await asyncio.sleep(self.response_delay)
        return response

    async def close_session(self):
        self.is_active = False

    def _respond(self, payload: bytes):
        part = ResponseStreamEventPayloadPart(value=ResponsePayloadPart(bytes_=payload))
        self._responses.put_nowait(part)


@pytest.fixture
def connections(monkeypatch) -> list[_FakeBidiClient]:
    """Every connection the service opens, in order."""
    clients: list[_FakeBidiClient] = []

    def connect(**kwargs) -> _FakeBidiClient:
        clients.append(_FakeBidiClient(**kwargs))
        return clients[-1]

    monkeypatch.setattr(deepgram_sagemaker_tts, "SageMakerBidiClient", connect)
    return clients


@pytest.mark.asyncio
async def test_flushed_ends_the_audio_context(monkeypatch):
    """Each context ends when Deepgram reports its flush, before the stop frame timeout."""
    monkeypatch.setattr(deepgram_sagemaker_tts, "SageMakerBidiClient", _FakeBidiClient)
    service = DeepgramSageMakerTTSService(
        endpoint_name="endpoint", region="us-east-2", sample_rate=16000, stop_frame_timeout_s=10
    )

    down, _ = await asyncio.wait_for(
        run_test(service, frames_to_send=[TTSSpeakFrame("Hello."), TTSSpeakFrame("Bye.")]),
        timeout=5,
    )

    frame_types = (TTSStartedFrame, TTSAudioRawFrame, TTSStoppedFrame)
    assert [type(f) for f in down if isinstance(f, frame_types)] == [
        TTSStartedFrame,
        TTSAudioRawFrame,
        TTSStoppedFrame,
        TTSStartedFrame,
        TTSAudioRawFrame,
        TTSStoppedFrame,
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "mode, expected_usage",
    [(TextAggregationMode.SENTENCE, [7, 9]), (TextAggregationMode.TOKEN, [12])],
)
async def test_deepgram_sagemaker_reports_tts_usage(monkeypatch, mode, expected_usage):
    monkeypatch.setattr(deepgram_sagemaker_tts, "SageMakerBidiClient", _FakeBidiClient)
    service = DeepgramSageMakerTTSService(
        endpoint_name="endpoint", region="us-east-2", sample_rate=16000, text_aggregation_mode=mode
    )
    if mode == TextAggregationMode.SENTENCE:
        frames = [TTSSpeakFrame("Hello."), TTSSpeakFrame("Goodbye.")]
    else:
        frames = [
            LLMFullResponseStartFrame(),
            LLMTextFrame("Hello"),
            LLMTextFrame(" there."),
            LLMFullResponseEndFrame(),
        ]

    down, _ = await asyncio.wait_for(
        run_test(
            service,
            frames_to_send=frames,
            pipeline_params=PipelineParams(enable_usage_metrics=True),
        ),
        timeout=8,
    )

    assert any(isinstance(frame, TTSAudioRawFrame) for frame in down)
    assert [
        item.value
        for frame in down
        if isinstance(frame, MetricsFrame)
        for item in frame.data
        if isinstance(item, TTSUsageMetricsData)
    ] == expected_usage


def _service() -> DeepgramSageMakerTTSService:
    return DeepgramSageMakerTTSService(
        endpoint_name="endpoint",
        region="us-east-2",
        sample_rate=16000,
        settings=DeepgramSageMakerTTSService.Settings(voice="aura-2-helena-en"),
    )


def _update(**settings) -> TTSUpdateSettingsFrame:
    return TTSUpdateSettingsFrame(delta=DeepgramSageMakerTTSService.Settings(**settings))


@pytest.mark.asyncio
async def test_voice_update_applies_to_the_next_speech(connections):
    """The voice is part of the connection's query string, so a change reconnects."""
    await asyncio.wait_for(
        run_test(
            _service(),
            frames_to_send=[
                TTSSpeakFrame("Hello."),
                _update(voice="aura-2-orion-en"),
                TTSSpeakFrame("Goodbye."),
            ],
        ),
        timeout=5,
    )

    assert [(c.voice, c.spoken) for c in connections] == [
        ("aura-2-helena-en", ["Hello."]),
        ("aura-2-orion-en", ["Goodbye."]),
    ]


@pytest.mark.asyncio
async def test_update_of_a_setting_not_sent_to_deepgram_keeps_the_connection(connections):
    await asyncio.wait_for(
        run_test(
            _service(),
            frames_to_send=[
                TTSSpeakFrame("Hello."),
                _update(language="es"),
                TTSSpeakFrame("Goodbye."),
            ],
        ),
        timeout=5,
    )

    assert [c.spoken for c in connections] == [["Hello.", "Goodbye."]]


@pytest.mark.asyncio
async def test_voice_update_during_a_reply_keeps_its_audio(connections, monkeypatch):
    """Speech requested before the update is still heard in full."""
    monkeypatch.setattr(_FakeBidiClient, "response_delay", 0.1)

    down, _ = await asyncio.wait_for(
        run_test(
            _service(),
            frames_to_send=[
                LLMFullResponseStartFrame(),
                LLMTextFrame("One is first. "),
                LLMTextFrame("Two "),
                WaitUntilFrame(lambda: connections[0].spoken),
                _update(voice="aura-2-orion-en"),
                LLMTextFrame("is second."),
                LLMFullResponseEndFrame(),
                TTSSpeakFrame("Goodbye."),
            ],
        ),
        timeout=5,
    )

    assert sum(isinstance(frame, TTSAudioRawFrame) for frame in down) == 3
    assert connections[-1].voice == "aura-2-orion-en"
    assert connections[-1].spoken[-1] == "Goodbye."


@pytest.mark.asyncio
async def test_voice_update_applies_after_the_reply_is_interrupted(connections, monkeypatch):
    monkeypatch.setattr(_FakeBidiClient, "response_delay", 0.1)
    tts = _service()

    await asyncio.wait_for(
        run_test(
            tts,
            frames_to_send=[
                LLMFullResponseStartFrame(),
                LLMTextFrame("One is first. "),
                LLMTextFrame("Two "),
                WaitUntilFrame(lambda: connections[0].spoken),
                _update(voice="aura-2-orion-en"),
                WaitUntilFrame(lambda: tts.settings.voice == "aura-2-orion-en"),
                InterruptionFrame(),
                TTSSpeakFrame("Goodbye."),
            ],
        ),
        timeout=5,
    )

    assert [(c.voice, c.spoken) for c in connections] == [
        ("aura-2-helena-en", ["One is first."]),
        ("aura-2-orion-en", ["Goodbye."]),
    ]


@pytest.mark.asyncio
async def test_voice_updates_during_and_after_a_reply_reconnect_once(connections):
    await asyncio.wait_for(
        run_test(
            _service(),
            frames_to_send=[
                LLMFullResponseStartFrame(),
                LLMTextFrame("One is first. "),
                LLMTextFrame("Two "),
                WaitUntilFrame(lambda: connections[0].spoken),
                _update(voice="aura-2-orion-en"),
                LLMTextFrame("is second."),
                LLMFullResponseEndFrame(),
                _update(voice="aura-2-luna-en"),
                TTSSpeakFrame("Goodbye."),
            ],
        ),
        timeout=5,
    )

    assert [(c.voice, c.spoken) for c in connections] == [
        ("aura-2-helena-en", ["One is first.", "Two is second."]),
        ("aura-2-luna-en", ["Goodbye."]),
    ]


@pytest.mark.asyncio
async def test_interrupted_voice_reconnect_is_retried(connections, monkeypatch):
    """An interruption while the new session starts doesn't leave the service without one."""
    monkeypatch.setattr(_FakeBidiClient, "start_delay", 0.3)

    await asyncio.wait_for(
        run_test(
            _service(),
            frames_to_send=[
                LLMFullResponseStartFrame(),
                LLMTextFrame("One is first. "),
                LLMTextFrame("Two "),
                WaitUntilFrame(lambda: connections[0].spoken),
                _update(voice="aura-2-orion-en"),
                LLMTextFrame("is second."),
                LLMFullResponseEndFrame(),
                # The next reply starts the new session, and is interrupted meanwhile.
                LLMFullResponseStartFrame(),
                WaitUntilFrame(lambda: len(connections) == 2),
                InterruptionFrame(),
                TTSSpeakFrame("Goodbye."),
            ],
        ),
        timeout=8,
    )

    assert connections[-1].voice == "aura-2-orion-en"
    assert connections[-1].spoken == ["Goodbye."]


@pytest.mark.asyncio
async def test_failed_voice_reconnect_is_retried(connections, monkeypatch):
    """A new session that fails to start is tried again for the next speech."""
    monkeypatch.setattr(_FakeBidiClient, "unavailable_voices", {"aura-2-orion-en"})

    await asyncio.wait_for(
        run_test(
            _service(),
            frames_to_send=[
                TTSSpeakFrame("Hello."),
                _update(voice="aura-2-orion-en"),
                TTSSpeakFrame("Goodbye."),
            ],
        ),
        timeout=5,
    )

    assert [(c.voice, c.spoken) for c in connections] == [
        ("aura-2-helena-en", ["Hello."]),
        ("aura-2-orion-en", []),
        ("aura-2-orion-en", ["Goodbye."]),
    ]
