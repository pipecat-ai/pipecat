#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Reconnect behavior of websocket STT services against a local fake provider.

Each service runs in a test pipeline fed with real-time 20 ms audio frames. The
fake provider answers every few audio messages with a final transcript naming
the connection that received them, so a transcript reaches downstream only when
the socket receiving audio is the socket the receive loop reads.
"""

import asyncio
import contextlib
import json
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from http import HTTPStatus

import pytest
from websockets.asyncio.client import connect as websocket_connect
from websockets.asyncio.server import serve

from pipecat.frames.frames import (
    InputAudioRawFrame,
    STTMuteFrame,
    STTUpdateSettingsFrame,
    TranscriptionFrame,
)
from pipecat.services.cartesia.stt import CartesiaSTTService
from pipecat.services.elevenlabs.stt import ElevenLabsRealtimeSTTService
from pipecat.services.settings import STTSettings
from pipecat.services.smallest.stt import SmallestSTTService
from pipecat.tests.utils import SleepFrame, run_test
from pipecat.transcriptions.language import Language
from tests.websocket_service_helpers import (
    SAMPLE_RATE,
    PeerConnection,
    Refusal,
    ServiceRun,
    WebsocketServer,
    running,
)

SERVICES = ["cartesia", "elevenlabs", "smallest"]

# Long enough that audio frames keep arriving while a handshake is in flight.
HANDSHAKE_DELAY = 0.1
SLOW_HANDSHAKE_DELAY = 0.4
TRANSCRIPT_EVERY = 5
FRAME_SECONDS = 0.02


@dataclass
class _Connection:
    id: int
    audio_messages: int = 0


@dataclass
class _FakeProvider:
    service: str
    drop_first_after: int | None = None
    reject_first_handshake: bool = False
    slow_handshake: int | None = None
    connections: list[_Connection] = field(default_factory=list)
    handshakes: int = 0

    async def process_request(self, connection, request):
        self.handshakes += 1
        await asyncio.sleep(HANDSHAKE_DELAY)
        if self.handshakes == self.slow_handshake:
            await asyncio.sleep(SLOW_HANDSHAKE_DELAY)
        if self.reject_first_handshake and self.handshakes == 1:
            return connection.respond(HTTPStatus.SERVICE_UNAVAILABLE, "unavailable\n")
        return None

    def _is_audio(self, message) -> bool:
        if self.service == "elevenlabs":
            return json.loads(message).get("message_type") == "input_audio_chunk"
        return isinstance(message, bytes)

    def _transcript(self, text: str) -> str:
        if self.service == "cartesia":
            return json.dumps({"type": "transcript", "text": text, "is_final": True})
        if self.service == "elevenlabs":
            return json.dumps({"message_type": "committed_transcript", "text": text})
        return json.dumps({"transcript": text, "is_final": True})

    async def handle(self, websocket):
        conn = _Connection(id=len(self.connections) + 1)
        self.connections.append(conn)
        if self.service == "elevenlabs":
            await websocket.send(json.dumps({"message_type": "session_started"}))
        async for message in websocket:
            if not self._is_audio(message):
                continue
            conn.audio_messages += 1
            if conn.id == 1 and conn.audio_messages == self.drop_first_after:
                websocket.transport.abort()
                return
            if conn.audio_messages % TRANSCRIPT_EVERY == 0:
                await websocket.send(self._transcript(f"c{conn.id}"))


def _make_service(name: str, port: int, monkeypatch):
    if name == "cartesia":
        return CartesiaSTTService(api_key="test-key", base_url=f"ws://127.0.0.1:{port}")
    if name == "smallest":
        return SmallestSTTService(api_key="test-key", base_url=f"ws://127.0.0.1:{port}")

    # ElevenLabs always connects over TLS; the fake provider speaks plain websockets.
    async def plain_websocket_connect(uri, **kwargs):
        return await websocket_connect(uri.replace("wss://", "ws://", 1), **kwargs)

    monkeypatch.setattr(
        "pipecat.services.websocket_service.websocket_connect", plain_websocket_connect
    )
    return ElevenLabsRealtimeSTTService(api_key="test-key", base_url=f"127.0.0.1:{port}")


async def _run(
    provider: _FakeProvider,
    seconds: float,
    monkeypatch,
    frames_before_settings: int | None = None,
) -> list[str]:
    async with serve(
        provider.handle, "127.0.0.1", 0, process_request=provider.process_request
    ) as server:
        port = server.sockets[0].getsockname()[1]
        frames = []
        for i in range(int(seconds / FRAME_SECONDS)):
            if i == frames_before_settings:
                frames.append(STTUpdateSettingsFrame(delta=STTSettings(language=Language.FR)))
            frames.append(
                InputAudioRawFrame(audio=b"\x00\x00" * 320, sample_rate=16000, num_channels=1)
            )
            frames.append(SleepFrame(sleep=FRAME_SECONDS))
        down, _ = await run_test(
            _make_service(provider.service, port, monkeypatch), frames_to_send=frames
        )
    return [f.text for f in down if isinstance(f, TranscriptionFrame)]


@pytest.mark.asyncio
@pytest.mark.parametrize("service", SERVICES)
async def test_a_dropped_connection_is_replaced_by_one_new_connection(service, monkeypatch):
    provider = _FakeProvider(service, drop_first_after=15)

    transcripts = await _run(provider, seconds=1.5, monkeypatch=monkeypatch)

    assert len(provider.connections) == 2
    second = provider.connections[1]
    assert second.audio_messages >= TRANSCRIPT_EVERY
    # Allow for a transcript still in flight when the pipeline ends.
    assert transcripts.count("c2") >= second.audio_messages // TRANSCRIPT_EVERY - 1


@pytest.mark.asyncio
@pytest.mark.parametrize("service", SERVICES)
async def test_a_failed_first_connect_is_retried(service, monkeypatch):
    provider = _FakeProvider(service, reject_first_handshake=True)

    transcripts = await _run(provider, seconds=1.0, monkeypatch=monkeypatch)

    assert provider.handshakes == 2
    assert len(provider.connections) == 1
    assert "c1" in transcripts


@pytest.mark.asyncio
@pytest.mark.parametrize("service", SERVICES)
async def test_audio_arriving_during_a_reconnect_reaches_the_new_connection(service, monkeypatch):
    provider = _FakeProvider(service, drop_first_after=15)

    await _run(provider, seconds=1.5, monkeypatch=monkeypatch)

    assert len(provider.connections) == 2
    assert sum(c.audio_messages for c in provider.connections) == int(1.5 / FRAME_SECONDS)


@pytest.mark.asyncio
async def test_audio_survives_a_settings_reconnect_during_a_reconnect(monkeypatch):
    # The settings change lands while the receive loop's handshake is in flight.
    provider = _FakeProvider("cartesia", drop_first_after=15, slow_handshake=2)

    await _run(provider, seconds=1.5, monkeypatch=monkeypatch, frames_before_settings=25)

    assert provider.handshakes == 3
    assert sum(c.audio_messages for c in provider.connections) == int(1.5 / FRAME_SECONDS)


class _PausedReplaySTTService(CartesiaSTTService):
    """Waits for ``resume`` after sending the first frame of the second connection.

    Args:
        uri: The server to connect to.
        server: The server, to tell when the second connection is up.
    """

    def __init__(self, uri: str, server: WebsocketServer):
        super().__init__(
            api_key="test-key",
            base_url=uri.removesuffix("/listen"),
            sample_rate=SAMPLE_RATE,
            reconnect_backoff_min_wait=0.5,
        )
        self.resume = asyncio.Event()
        self._server = server
        self._paused = False

    async def run_stt(self, audio: bytes):
        async for frame in super().run_stt(audio):
            yield frame
        if len(self._server.connections) == 2 and not self._paused:
            self._paused = True
            await self.resume.wait()


def _numbered_audio(number: int, seconds: float = FRAME_SECONDS) -> InputAudioRawFrame:
    """An audio frame whose every byte is ``number``."""
    return InputAudioRawFrame(
        audio=bytes([number]) * 2 * int(SAMPLE_RATE * seconds),
        sample_rate=SAMPLE_RATE,
        num_channels=1,
    )


def _audio_numbers(connection: PeerConnection) -> list[int]:
    """The numbers of the audio frames ``connection`` received, in order."""
    return [message[0] for message in connection.received if isinstance(message, bytes)]


@contextlib.asynccontextmanager
async def _reconnecting_run() -> AsyncIterator[tuple[ServiceRun, WebsocketServer]]:
    """Run the service up to the wait before its second attempt to reconnect."""
    server = WebsocketServer()
    async with running(server, lambda uri: _PausedReplaySTTService(uri, server)) as run:
        first = await server.connection(0)
        server.refuse(Refusal(503))
        first.drop()
        await server.wait_handshakes(2)
        yield run, server


@pytest.mark.asyncio
async def test_a_long_outage_replays_only_its_most_recent_audio():
    async with _reconnecting_run() as (run, server):
        run.service.resume.set()
        await run.send(*[_numbered_audio(n, seconds=1.0) for n in range(15)])

        second = await server.connection(1)
        await second.wait_received(10)
        await run.send(_numbered_audio(15))
        await second.wait_received(11)

    assert _audio_numbers(second) == list(range(5, 16))


@pytest.mark.asyncio
async def test_audio_arriving_while_muted_is_not_replayed():
    async with _reconnecting_run() as (run, server):
        run.service.resume.set()
        await run.send(_numbered_audio(1), STTMuteFrame(mute=True))
        await run.send(_numbered_audio(2), STTMuteFrame(mute=False))
        await run.send(_numbered_audio(3))

        second = await server.connection(1)
        await second.wait_received(2)

    assert _audio_numbers(second) == [1, 3]


@pytest.mark.asyncio
async def test_audio_arriving_during_the_replay_stays_behind_it():
    async with _reconnecting_run() as (run, server):
        await run.send(*[_numbered_audio(n) for n in (1, 2, 3)])

        second = await server.connection(1)
        await second.wait_received(1)
        await run.send(_numbered_audio(4))
        run.service.resume.set()
        await second.wait_received(4)

    assert _audio_numbers(second) == [1, 2, 3, 4]


@pytest.mark.asyncio
async def test_a_settings_reconnect_during_the_replay_sends_the_rest():
    async with _reconnecting_run() as (run, server):
        await run.send(*[_numbered_audio(n) for n in (1, 2, 3)])

        second = await server.connection(1)
        await second.wait_received(1)
        await run.send(STTUpdateSettingsFrame(delta=STTSettings(language=Language.FR)))
        third = await server.connection(2)
        await third.wait_received(2)

    assert _audio_numbers(second) == [1]
    assert _audio_numbers(third) == [2, 3]
