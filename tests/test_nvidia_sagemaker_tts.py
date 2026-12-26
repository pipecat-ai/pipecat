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


class _InterruptibleBidiClient(_FakeBidiClient):
    """Ends an interrupted turn with a last piece of its audio.

    Every byte of a session's audio is the session's number, from 1. The first
    session closes, and later ones open, once the test allows it.
    """

    clients: list["_InterruptibleBidiClient"]
    finish_close: asyncio.Event
    finish_open: asyncio.Event

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.clients.append(self)
        self.number = len(self.clients)
        self.sent: list[str] = []
        self.closing = False
        self.closed = False

    async def start_session(self):
        # The session counts as active before the endpoint has confirmed it.
        await super().start_session()
        if self.number > 1:
            await asyncio.wait_for(self.finish_open.wait(), 10)

    async def send_json(self, data: dict):
        self.sent.append(data["type"])
        if data["type"] == "input_text.commit":
            self._speak(8000)
        elif data["type"] == "input_text.done":
            self._speak(100)

    async def close_session(self):
        if not self.is_active:
            return
        await super().close_session()
        self.closing = True
        try:
            if self.number == 1:
                await self.finish_close.wait()
            self.closed = True
        finally:
            self.closing = False

    def _speak(self, samples: int):
        audio = base64.b64encode(bytes([self.number]) * 2 * samples).decode()
        self._respond({"type": "conversation.item.speech.data", "audio": audio})


@pytest.fixture
def bidi_client(monkeypatch):
    """The interruptible client's class, opening and closing sessions at once."""

    class Client(_InterruptibleBidiClient):
        clients = []
        finish_close = asyncio.Event()
        finish_open = asyncio.Event()

    Client.finish_close.set()
    Client.finish_open.set()
    monkeypatch.setattr(nvidia_sagemaker_tts, "SageMakerBidiClient", Client)
    return Client


async def _interrupt_speech(run: ServiceRun):
    """Interrupt a reply that is playing, and wait until the service passes that on."""
    await run.worker.queue_frame(TTSSpeakFrame("One."))
    await wait_until(lambda: run.downstream.of_type(TTSAudioRawFrame), "audio")
    await run.worker.queue_frame(InterruptionFrame())
    await wait_until(lambda: run.downstream.of_type(InterruptionFrame), "the interruption")


def _nvidia_run(
    service_class: type[NvidiaSageMakerTTSService] = NvidiaSageMakerTTSService, **worker_args
) -> ServiceRun:
    service = service_class(endpoint_name="endpoint", region="us-west-2", sample_rate=16000)
    return ServiceRun(service, **worker_args)


@pytest.mark.asyncio
async def test_reply_after_an_interruption_has_no_audio_of_the_interrupted_one(bidi_client):
    async with _nvidia_run().running() as run:
        await _interrupt_speech(run)
        heard = len(run.downstream.of_type(TTSAudioRawFrame))
        await run.worker.queue_frame(TTSSpeakFrame("Two."))
        await wait_until(lambda: len(run.downstream.of_type(TTSAudioRawFrame)) > heard, "audio")

        reply = run.downstream.of_type(TTSAudioRawFrame)[heard:]
        assert {byte for frame in reply for byte in frame.audio} == {2}


@pytest.mark.asyncio
async def test_session_end_while_an_interrupted_session_closes_lets_it_close(bidi_client):
    class FinishesCloseWhenEnded(NvidiaSageMakerTTSService):
        """Lets the first session close once the end of the session disconnects as well."""

        async def _disconnect(self):
            if bidi_client.clients[0].closing:
                bidi_client.finish_close.set()
            await super()._disconnect()

    bidi_client.finish_close.clear()
    async with _nvidia_run(FinishesCloseWhenEnded).running() as run:
        await _interrupt_speech(run)
        await wait_until(lambda: bidi_client.clients[0].closing, "the session to start closing")
        await run.end()

    assert [client.closed for client in bidi_client.clients] == [True]


@pytest.mark.asyncio
async def test_cancelling_gives_up_on_an_interrupted_session_that_never_closes(bidi_client):
    bidi_client.finish_close.clear()
    async with _nvidia_run(cancel_timeout_secs=0.2).running() as run:
        await _interrupt_speech(run)
        await wait_until(lambda: bidi_client.clients[0].closing, "the session to start closing")
        await run.worker.cancel()

    assert [client.closing for client in bidi_client.clients] == [False]


@pytest.mark.asyncio
async def test_session_end_while_the_next_session_opens_closes_it(bidi_client):
    bidi_client.finish_open.clear()
    async with _nvidia_run().running() as run:
        await _interrupt_speech(run)
        await wait_until(lambda: len(bidi_client.clients) == 2, "the next session to open")
        await run.end()

    assert [client.closed for client in bidi_client.clients] == [True, True]


@pytest.mark.asyncio
async def test_interruption_while_the_next_session_opens_leaves_it_alone(bidi_client):
    bidi_client.finish_open.clear()
    async with _nvidia_run().running() as run:
        await _interrupt_speech(run)
        await wait_until(lambda: len(bidi_client.clients) == 2, "the next session to open")
        # The transport's report of the interrupted reply can arrive this late.
        await run.worker.queue_frame(BotStartedSpeakingFrame())
        await run.worker.queue_frame(InterruptionFrame())
        await wait_until(
            lambda: len(run.downstream.of_type(InterruptionFrame)) == 2, "the interruption"
        )
        bidi_client.finish_open.set()
        heard = len(run.downstream.of_type(TTSAudioRawFrame))
        await run.worker.queue_frame(TTSSpeakFrame("Two."))
        await wait_until(lambda: len(run.downstream.of_type(TTSAudioRawFrame)) > heard, "audio")
        assert "input_text.done" not in bidi_client.clients[1].sent

    assert len(bidi_client.clients) == 2
