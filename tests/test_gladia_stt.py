#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

import asyncio
import json
from contextlib import asynccontextmanager

import aiohttp
import pytest
from websockets.protocol import State

from pipecat.frames.frames import (
    CancelFrame,
    EndFrame,
    ErrorFrame,
    StartFrame,
    TranscriptionFrame,
    TranslationFrame,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.services.gladia.stt import GladiaSTTService
from pipecat.utils.asyncio.task_manager import TaskManager
from tests.frame_processor_helpers import frame_processor_setup


class FakeWebsocket:
    """A Gladia socket that records what is sent and plays the messages it is given."""

    def __init__(self):
        self.state = State.OPEN
        self.sent = []
        self.messages = asyncio.Queue()

    async def send(self, payload):
        self.sent.append(json.loads(payload))

    async def close(self):
        self.state = State.CLOSED
        self.messages.put_nowait(None)

    def receive(self, message):
        self.messages.put_nowait(json.dumps(message))

    def __aiter__(self):
        return self

    async def __anext__(self):
        message = await self.messages.get()
        if message is None:
            raise StopAsyncIteration
        return message


class FakeSessionResponse:
    ok = True

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        pass

    async def json(self):
        return {"url": "wss://gladia.test/session", "id": "session-1"}


class FakeClientSession:
    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        pass

    def post(self, url, **kwargs):
        return FakeSessionResponse()


class Capture(FrameProcessor):
    def __init__(self):
        super().__init__(enable_direct_mode=True)
        self.frames = []

    async def process_frame(self, frame, direction):
        await super().process_frame(frame, direction)
        self.frames.append(frame)
        await self.push_frame(frame, direction)

    async def wait_for(self, cls, count=1):
        async with asyncio.timeout(2):
            while len(self.of(cls)) < count:
                await asyncio.sleep(0.01)
        return self.of(cls)

    def of(self, cls):
        return [frame for frame in self.frames if isinstance(frame, cls)]


@asynccontextmanager
async def connected_service(monkeypatch, **service_kwargs):
    """A started service connected to a fake Gladia session and socket."""
    websocket = FakeWebsocket()

    async def websocket_connect(url, **kwargs):
        return websocket

    monkeypatch.setattr(aiohttp, "ClientSession", FakeClientSession)
    monkeypatch.setattr("pipecat.services.websocket_service.websocket_connect", websocket_connect)

    service = GladiaSTTService(api_key="test-key", **service_kwargs)
    upstream, downstream = Capture(), Capture()
    upstream.link(service)
    service.link(downstream)
    manager = TaskManager()
    processors = [upstream, service, downstream]
    for processor in processors:
        await processor.setup(frame_processor_setup(manager))
    await upstream.process_frame(StartFrame(), FrameDirection.DOWNSTREAM)
    await downstream.wait_for(StartFrame)
    try:
        yield service, websocket, upstream, downstream
    finally:
        await service.cancel(CancelFrame())
        for processor in processors:
            await processor.cleanup()


def _message_types(websocket):
    return [message["type"] for message in websocket.sent]


@pytest.mark.asyncio
async def test_stop_sends_stop_recording_while_the_socket_is_open(monkeypatch):
    async with connected_service(monkeypatch) as (service, websocket, _, _):
        await service.stop(EndFrame())

        assert _message_types(websocket) == ["stop_recording"]
        assert websocket.state is State.CLOSED


@pytest.mark.asyncio
async def test_stop_disconnects_once(monkeypatch):
    async with connected_service(monkeypatch) as (service, _, _, _):
        disconnects = []

        @service.event_handler("on_disconnected")
        async def on_disconnected(service):
            disconnects.append(service)

        await service.stop(EndFrame())
        # Event handlers run in their own tasks.
        await asyncio.sleep(0.05)

        assert len(disconnects) == 1


@pytest.mark.asyncio
async def test_cancel_does_not_send_stop_recording(monkeypatch):
    async with connected_service(monkeypatch) as (service, websocket, _, _):
        await service.cancel(CancelFrame())

        assert _message_types(websocket) == []
        assert websocket.state is State.CLOSED


@pytest.mark.asyncio
async def test_audio_chunk_not_acknowledged_reports_error(monkeypatch):
    """A rejected audio_chunk carries an ``error`` and no ``acknowledged: true``.

    The rejection is reported upstream as an error.
    """
    async with connected_service(monkeypatch) as (_, websocket, upstream, _):
        websocket.receive(
            {
                "type": "audio_chunk",
                "acknowledged": False,
                "error": {"message": "quota exceeded"},
                "data": None,
            }
        )

        errors = await upstream.wait_for(ErrorFrame)

        assert len(errors) == 1
        assert "quota exceeded" in errors[0].error


@pytest.mark.asyncio
async def test_translation_addon_error_reports_error_instead_of_crashing(monkeypatch):
    """A failed translation addon call arrives with ``error`` set and ``data: null``.

    The failure is reported upstream as an error and the receive loop keeps
    running, so the connection is not torn down.
    """
    async with connected_service(monkeypatch) as (_, websocket, upstream, downstream):
        websocket.receive(
            {
                "type": "translation",
                "error": {"message": "translation addon failed"},
                "data": None,
            }
        )

        errors = await upstream.wait_for(ErrorFrame)

        assert len(errors) == 1
        assert "translation addon failed" in errors[0].error
        assert not downstream.of(TranslationFrame)

        websocket.receive(
            {
                "type": "translation",
                "error": None,
                "data": {
                    "original_language": "en",
                    "translated_utterance": {"language": "fr", "text": "Bonjour"},
                },
            }
        )

        translations = await downstream.wait_for(TranslationFrame)

        assert [frame.text for frame in translations] == ["Bonjour"]


@pytest.mark.asyncio
async def test_translation_without_error_still_pushes_translation_frame(monkeypatch):
    """A translation with ``error: null`` pushes a ``TranslationFrame``."""
    async with connected_service(monkeypatch) as (_, websocket, upstream, downstream):
        websocket.receive(
            {
                "type": "translation",
                "error": None,
                "data": {
                    "original_language": "en",
                    "translated_utterance": {"language": "fr", "text": "Bonjour"},
                },
            }
        )

        translations = await downstream.wait_for(TranslationFrame)

        assert [frame.text for frame in translations] == ["Bonjour"]
        assert not upstream.of(ErrorFrame)


def _final_transcript(words):
    return {
        "type": "transcript",
        "data": {
            "id": "00_00000000",
            "is_final": True,
            "utterance": {
                "text": "".join(word for word, _ in words).strip(),
                "language": "en",
                "words": [{"word": word, "speaker": speaker} for word, speaker in words],
            },
        },
    }


@pytest.mark.asyncio
async def test_diarized_final_transcript_is_pushed_per_speaker_run(monkeypatch):
    settings = GladiaSTTService.Settings(diarization=True, speaker_format="{speaker}: {text}")
    async with connected_service(monkeypatch, settings=settings) as (_, websocket, _, downstream):
        websocket.receive(_final_transcript([("Hello", 0), (" there.", 0), (" Hi.", 1)]))

        frames = await downstream.wait_for(TranscriptionFrame, count=2)

        assert [
            (frame.text, frame.speaker.label if frame.speaker else None) for frame in frames
        ] == [
            ("0: Hello there.", "0"),
            ("1: Hi.", "1"),
        ]


@pytest.mark.asyncio
async def test_final_transcript_without_diarization_is_one_frame(monkeypatch):
    async with connected_service(monkeypatch) as (_, websocket, _, downstream):
        websocket.receive(_final_transcript([("Hello", 0), (" there.", 0), (" Hi.", 1)]))

        frames = await downstream.wait_for(TranscriptionFrame)

        assert [(frame.text, frame.speaker) for frame in frames] == [("Hello there. Hi.", None)]
