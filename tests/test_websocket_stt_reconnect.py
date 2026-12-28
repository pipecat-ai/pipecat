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
import json
from dataclasses import dataclass, field
from http import HTTPStatus

import pytest
from websockets.asyncio.client import connect as websocket_connect
from websockets.asyncio.server import serve

from pipecat.frames.frames import InputAudioRawFrame, STTUpdateSettingsFrame, TranscriptionFrame
from pipecat.services.cartesia.stt import CartesiaSTTService
from pipecat.services.elevenlabs.stt import ElevenLabsRealtimeSTTService
from pipecat.services.settings import STTSettings
from pipecat.services.smallest.stt import SmallestSTTService
from pipecat.tests.utils import SleepFrame, run_test
from pipecat.transcriptions.language import Language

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
    audio_seconds: float = FRAME_SECONDS,
    wait_after: float = 0.0,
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
                InputAudioRawFrame(
                    audio=b"\x00\x00" * int(16000 * audio_seconds),
                    sample_rate=16000,
                    num_channels=1,
                )
            )
            frames.append(SleepFrame(sleep=FRAME_SECONDS))
        frames.append(SleepFrame(sleep=wait_after))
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


@pytest.mark.asyncio
async def test_a_long_outage_replays_only_its_most_recent_audio(monkeypatch):
    provider = _FakeProvider("cartesia", drop_first_after=5, slow_handshake=2)

    # One-second frames, so 20 seconds of audio arrive while the handshake is in flight.
    await _run(provider, seconds=0.5, monkeypatch=monkeypatch, audio_seconds=1.0, wait_after=0.5)

    assert len(provider.connections) == 2
    assert provider.connections[0].audio_messages == 5
    assert provider.connections[1].audio_messages == 10
