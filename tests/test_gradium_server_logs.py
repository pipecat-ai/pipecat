#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Gradium server log messages: asked for with ``log_level``, logged at their level."""

import asyncio
import base64
import json
from collections.abc import Callable

import pytest
from loguru import logger
from websockets.protocol import State

from pipecat.frames.frames import (
    ErrorFrame,
    InputAudioRawFrame,
    TTSSpeakFrame,
    TTSStoppedFrame,
)
from pipecat.pipeline.worker import PipelineParams
from pipecat.services.gradium.stt import GradiumSTTService
from pipecat.services.gradium.tts import GradiumTTSService
from pipecat.services.gradium.utils import log_server_message
from pipecat.tests.utils import WaitUntilFrame, run_test

LOG = {"type": "log", "level": "warning", "message": "unused json_config keys: tmep"}

LOGGED = ("WARNING", "Gradium warning: unused json_config keys: tmep")

READY = {"type": "ready"}

AUDIO_80_MS = b"\x00\x01" * 1280


@pytest.fixture
def logged():
    """The (level, message) pairs logged during the test."""
    records: list[tuple[str, str]] = []
    sink = logger.add(lambda m: records.append((m.record["level"].name, m.record["message"])))
    yield records
    logger.remove(sink)


class FakeGradiumConnection:
    """A Gradium connection that records what the service sends.

    It plays the server: it starts with ``greeting`` queued, which ``recv()``
    and iteration both read, and queues ``reply(message)`` for every message
    the service sends.

    Args:
        greeting: Messages the server sends once connected.
        reply: Messages the server answers a sent message with.
    """

    def __init__(self, greeting: list[dict], reply: Callable[[dict], list[dict]]):
        self.state = State.OPEN
        self.sent: list[dict] = []
        self.reply = reply
        self.incoming: asyncio.Queue[dict | None] = asyncio.Queue()
        for message in greeting:
            self.incoming.put_nowait(message)

    def sent_of_type(self, type_: str) -> list[dict]:
        return [message for message in self.sent if message["type"] == type_]

    async def send(self, data: str):
        message = json.loads(data)
        self.sent.append(message)
        for answer in self.reply(message):
            self.incoming.put_nowait(answer)

    async def recv(self) -> str:
        message = await self.incoming.get()
        assert message is not None
        return json.dumps(message)

    async def close(self):
        self.state = State.CLOSED
        self.incoming.put_nowait(None)

    def __aiter__(self):
        return self

    async def __anext__(self) -> str:
        message = await self.incoming.get()
        if message is None:
            raise StopAsyncIteration
        return json.dumps(message)


class FakeGradiumServer:
    """Answers every connection the service opens with a ``FakeGradiumConnection``.

    Args:
        greeting: Messages each connection starts with.
        reply: Messages each connection answers a sent message with.
    """

    def __init__(self, greeting: list[dict], reply: Callable[[dict], list[dict]]):
        self.greeting = greeting
        self.reply = reply
        self.connections: list[FakeGradiumConnection] = []

    async def connect(self, url: str, **kwargs) -> FakeGradiumConnection:
        self.connections.append(FakeGradiumConnection(self.greeting, self.reply))
        return self.connections[-1]


@pytest.fixture
def gradium(monkeypatch):
    """Returns a function that makes the services connect to a new fake server."""

    def serve(greeting: list[dict], reply: Callable[[dict], list[dict]] = lambda message: []):
        server = FakeGradiumServer(greeting, reply)
        monkeypatch.setattr("pipecat.services.websocket_service.websocket_connect", server.connect)
        return server.connections

    return serve


@pytest.mark.parametrize(
    ("level", "expected"),
    [
        ("debug", "DEBUG"),
        ("info", "INFO"),
        ("warning", "WARNING"),
        ("error", "ERROR"),
        ("unheard-of", "WARNING"),
    ],
)
def test_a_server_log_is_logged_at_its_own_level(logged, level, expected):
    log_server_message({"type": "log", "level": level, "message": "m"})

    assert logged == [(expected, f"Gradium {expected.lower()}: m")]


async def _transcribe(connections: list[FakeGradiumConnection], log_level, *frames):
    """Run Gradium STT on 80 ms of audio; return the frames pushed upstream."""
    service = GradiumSTTService(api_key="test-key", sample_rate=16000, log_level=log_level)
    _, up = await run_test(
        service,
        frames_to_send=[
            InputAudioRawFrame(audio=AUDIO_80_MS, sample_rate=16000, num_channels=1),
            WaitUntilFrame(condition=lambda: connections[0].sent_of_type("audio")),
            *frames,
        ],
        pipeline_params=PipelineParams(audio_in_sample_rate=16000),
    )
    return up


@pytest.mark.parametrize(("log_level", "expected"), [(None, "absent"), ("warning", "warning")])
@pytest.mark.asyncio
async def test_stt_asks_for_server_logs_only_when_enabled(gradium, logged, log_level, expected):
    connections = gradium([LOG, READY])

    up = await _transcribe(connections, log_level)

    assert len(connections) == 1
    setup = connections[0].sent[0]
    assert setup["type"] == "setup"
    assert setup.get("log_level", "absent") == expected
    # A log that comes before ``ready`` is logged, and the connection still
    # completes: the audio goes out on it, and no error is reported.
    assert LOGGED in logged
    audio = connections[0].sent_of_type("audio")
    assert [base64.b64decode(message["audio"]) for message in audio] == [AUDIO_80_MS]
    assert not [frame for frame in up if isinstance(frame, ErrorFrame)]


@pytest.mark.asyncio
async def test_stt_logs_a_server_log_received_during_the_session(gradium, logged):
    connections = gradium([READY, LOG])

    up = await _transcribe(
        connections, "warning", WaitUntilFrame(condition=lambda: LOGGED in logged)
    )

    assert not [frame for frame in up if isinstance(frame, ErrorFrame)]


def _speaking_server(*during: dict) -> Callable[[dict], list[dict]]:
    """A TTS server that answers each text with ``during`` and one audio chunk."""

    def reply(message: dict) -> list[dict]:
        ctx = message["client_req_id"]
        if message["type"] == "text":
            audio = {"type": "audio", "audio": base64.b64encode(b"\x00" * 960).decode()}
            return [*({**m, "client_req_id": ctx} for m in during), {**audio, "client_req_id": ctx}]
        if message["type"] == "end_of_stream":
            return [{"type": "end_of_stream", "client_req_id": ctx}]
        return []

    return reply


async def _speak(connections: list[FakeGradiumConnection], log_level):
    """Speak one sentence with Gradium TTS; return the frames pushed each way."""
    service = GradiumTTSService(api_key="test-key", log_level=log_level)
    down, up = await run_test(
        service,
        frames_to_send=[
            TTSSpeakFrame("Hello."),
            WaitUntilFrame(condition=lambda: connections[0].sent_of_type("end_of_stream")),
        ],
    )
    return down, up


@pytest.mark.parametrize(("log_level", "expected"), [(None, "absent"), ("error", "error")])
@pytest.mark.asyncio
async def test_tts_asks_for_server_logs_only_when_enabled(gradium, log_level, expected):
    connections = gradium([READY], _speaking_server())

    await _speak(connections, log_level)

    [setup] = connections[0].sent_of_type("setup")
    assert setup.get("log_level", "absent") == expected


@pytest.mark.asyncio
async def test_tts_logs_a_server_log_received_during_the_session(gradium, logged):
    quiet = gradium([READY], _speaking_server())
    quiet_down, _ = await _speak(quiet, "warning")
    assert LOGGED not in logged

    connections = gradium([READY], _speaking_server(LOG))
    down, up = await _speak(connections, "warning")

    assert LOGGED in logged
    assert not [frame for frame in up if isinstance(frame, ErrorFrame)]
    # The log adds no frame to the ones the sentence is spoken with.
    assert TTSStoppedFrame in [type(frame) for frame in quiet_down]
    assert [type(frame) for frame in down] == [type(frame) for frame in quiet_down]
