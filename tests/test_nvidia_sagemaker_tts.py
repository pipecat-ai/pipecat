#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for NvidiaSageMakerTTSService."""

import asyncio
import base64
import json

import pytest

pytest.importorskip("aws_sdk_sagemaker_runtime_http2")

from aws_sdk_sagemaker_runtime_http2.models import (  # noqa: E402
    ResponsePayloadPart,
    ResponseStreamEventPayloadPart,
)

import pipecat.services.nvidia.sagemaker.tts as nvidia_sagemaker_tts  # noqa: E402
from pipecat.frames.frames import (  # noqa: E402
    BotStartedSpeakingFrame,
    ErrorFrame,
    InterruptionFrame,
    TTSAudioRawFrame,
    TTSSpeakFrame,
    TTSStartedFrame,
    TTSStoppedFrame,
    TTSUpdateSettingsFrame,
)
from pipecat.services.nvidia.sagemaker.tts import NvidiaSageMakerTTSService  # noqa: E402
from pipecat.tests.utils import SleepFrame, run_test  # noqa: E402
from tests.websocket_service_helpers import ServiceRun, wait_until  # noqa: E402


class _FakeBidiClient:
    """Answers each committed text with half a second of 16 kHz audio."""

    def __init__(self, **kwargs):
        self.is_active = False
        self._responses: asyncio.Queue[ResponseStreamEventPayloadPart] = asyncio.Queue()

    async def start_session(self):
        self.is_active = True

    async def send_json(self, data: dict):
        if not self.is_active:
            raise RuntimeError("BiDi session not active")
        if data["type"] == "input_text.commit":
            audio = base64.b64encode(b"\x00\x01" * 8000).decode()
            self._respond({"type": "conversation.item.speech.data", "audio": audio})

    async def receive_response(self) -> ResponseStreamEventPayloadPart:
        return await self._responses.get()

    async def close_session(self):
        self.is_active = False

    def _respond(self, msg: dict):
        payload = ResponsePayloadPart(bytes_=json.dumps(msg).encode())
        self._responses.put_nowait(ResponseStreamEventPayloadPart(value=payload))


@pytest.mark.asyncio
async def test_audio_plays_in_its_audio_context(monkeypatch):
    """Each request's audio plays between its started and stopped frames, without errors."""
    monkeypatch.setattr(nvidia_sagemaker_tts, "SageMakerBidiClient", _FakeBidiClient)
    service = NvidiaSageMakerTTSService(
        endpoint_name="endpoint", region="us-west-2", sample_rate=16000, stop_frame_timeout_s=0.2
    )

    down, up = await asyncio.wait_for(
        run_test(
            service,
            frames_to_send=[
                TTSSpeakFrame("One."),
                TTSSpeakFrame("Two."),
                TTSSpeakFrame("Three."),
                SleepFrame(sleep=0.5),
            ],
            expected_up_frames=None,
        ),
        timeout=5,
    )

    frame_types = (TTSStartedFrame, TTSAudioRawFrame, TTSStoppedFrame)
    assert [type(f) for f in down if isinstance(f, frame_types)] == [
        TTSStartedFrame,
        TTSAudioRawFrame,
        TTSStoppedFrame,
    ] * 3
    assert not [f for f in up if isinstance(f, ErrorFrame)]
    assert service.is_usable


@pytest.mark.asyncio
async def test_text_is_spoken_after_an_interruption_during_a_reconnect(monkeypatch):
    """An interruption while the next session opens leaves that session to be read."""
    clients = []
    finish_reconnect = asyncio.Event()

    class SlowToReopen(_FakeBidiClient):
        """Completes the first session's speech, then opens the second when told to."""

        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            clients.append(self)

        async def start_session(self):
            if len(clients) > 1:
                await finish_reconnect.wait()
            await super().start_session()

        async def send_json(self, data: dict):
            await super().send_json(data)
            if data["type"] == "input_text.commit" and len(clients) == 1:
                self._respond({"type": "conversation.item.speech.completed"})

    monkeypatch.setattr(nvidia_sagemaker_tts, "SageMakerBidiClient", SlowToReopen)
    service = NvidiaSageMakerTTSService(
        endpoint_name="endpoint", region="us-west-2", sample_rate=16000
    )
    async with ServiceRun(service).running() as run:
        await run.worker.queue_frame(TTSSpeakFrame("One."))
        await run.worker.queue_frame(BotStartedSpeakingFrame())
        await wait_until(lambda: len(clients) == 2, "the reconnect to start")
        await run.worker.queue_frame(InterruptionFrame())
        await asyncio.sleep(0.05)
        finish_reconnect.set()

        await run.worker.queue_frame(TTSSpeakFrame("Two."))
        await wait_until(lambda: len(run.downstream.of_type(TTSAudioRawFrame)) == 2, "audio")

    assert len(clients) == 2
    assert not run.errors


@pytest.mark.asyncio
async def test_settings_queued_behind_an_interrupted_reply_reach_the_next_session(monkeypatch):
    """The voice is sent only when a session opens, so the update applies before that."""
    voices = []

    class RecordsVoice(_FakeBidiClient):
        """Records each session's voice, and takes a moment to close."""

        async def send_json(self, data: dict):
            await super().send_json(data)
            if data["type"] == "synthesize_session.update":
                voices.append(data["session"]["input_text_synthesis"]["voice_name"])
            elif data["type"] == "input_text.done":
                self._respond({"type": "conversation.item.speech.completed"})

        async def close_session(self):
            await super().close_session()
            await asyncio.sleep(0.05)

    monkeypatch.setattr(nvidia_sagemaker_tts, "SageMakerBidiClient", RecordsVoice)
    service = NvidiaSageMakerTTSService(
        endpoint_name="endpoint", region="us-west-2", sample_rate=16000
    )
    async with ServiceRun(service).running() as run:
        await run.worker.queue_frame(TTSSpeakFrame("One."))
        await wait_until(lambda: run.downstream.of_type(TTSAudioRawFrame), "audio")
        # The service holds these back until the reply has played.
        await run.worker.queue_frame(TTSSpeakFrame("Dropped."))
        await run.worker.queue_frame(
            TTSUpdateSettingsFrame(delta=NvidiaSageMakerTTSService.Settings(voice="Sofia"))
        )
        await asyncio.sleep(0.05)
        await run.worker.queue_frame(InterruptionFrame())
        await wait_until(lambda: len(voices) == 2, "the next session to open")

    assert voices[-1] == "Sofia"
