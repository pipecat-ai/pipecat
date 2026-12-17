#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Connection handling of Deepgram Flux STT against a local fake Flux server.

Most tests run the service in a test pipeline fed with real-time 20 ms audio
frames; the disconnect tests set the service up and stop it directly. The fake
server can reject handshakes, drop a connection, close one when it receives a
Configure, never confirm one with ``Connected``, or stop reading so the
client's close goes unanswered.
"""

import asyncio
import functools
import json
import time
from dataclasses import dataclass, field
from http import HTTPStatus
from urllib.parse import parse_qs, urlsplit

import pytest
from websockets.asyncio.client import connect
from websockets.asyncio.server import serve
from websockets.protocol import State

from pipecat.frames.frames import (
    EndFrame,
    InputAudioRawFrame,
    MetricsFrame,
    ProposedUserStoppedSpeakingFrame,
    STTUpdateSettingsFrame,
    TranscriptionFrame,
)
from pipecat.metrics.metrics import STTUsageMetricsData
from pipecat.pipeline.worker import PipelineParams
from pipecat.services.deepgram.flux.stt import DeepgramFluxSTTService
from pipecat.tests.utils import SleepFrame, run_test
from pipecat.utils.asyncio.task_manager import TaskManager
from pipecat.utils.network import QuickFailureTracker
from tests.frame_processor_helpers import frame_processor_setup

FRAME_SECONDS = 0.02


@dataclass
class _FakeFlux:
    rejected_handshakes: int = 0
    reject_after: int | None = None
    drop_first_after: int | None = None
    # Open a turn on the first connection just before dropping it.
    drop_mid_turn: bool = False
    # Continue that turn on the second connection: the rest of what the user says.
    resume_turn: bool = False
    # How many connections, from the first, never get Connected; None for all.
    unconfirmed: int | None = 0
    # Stop reading once the connection is confirmed, so the client's close
    # goes unanswered until the test resumes reading.
    stop_reading: bool = False
    # Close a connection as soon as it receives a Configure.
    close_on_configure: bool = False
    handshakes: int = 0
    audio_per_connection: list[int] = field(default_factory=list)
    open_connections: int = 0
    close_codes: list[int | None] = field(default_factory=list)
    connections: list = field(default_factory=list)

    async def process_request(self, connection, request):
        self.handshakes += 1
        rejected = self.handshakes <= self.rejected_handshakes or (
            self.reject_after is not None and self.handshakes > self.reject_after
        )
        if rejected:
            return connection.respond(HTTPStatus.SERVICE_UNAVAILABLE, "unavailable\n")
        return None

    async def handle(self, websocket):
        self.open_connections += 1
        self.connections.append(websocket)
        try:
            await self._serve(websocket)
        finally:
            self.open_connections -= 1
            self.close_codes.append(websocket.close_code)

    async def _serve(self, websocket):
        index = len(self.audio_per_connection)
        self.audio_per_connection.append(0)
        if self.unconfirmed is not None and index >= self.unconfirmed:
            await websocket.send(json.dumps({"type": "Connected", "request_id": "test"}))
        if self.stop_reading:
            websocket.transport.pause_reading()
        async for message in websocket:
            if not isinstance(message, bytes):
                if self.close_on_configure and json.loads(message)["type"] == "Configure":
                    await websocket.close()
                continue
            self.audio_per_connection[index] += 1
            if index == 1 and self.resume_turn and self.audio_per_connection[1] == 3:
                for event in ("StartOfTurn", "EndOfTurn"):
                    turn_info = {"type": "TurnInfo", "event": event, "transcript": "how are you"}
                    await websocket.send(json.dumps(turn_info))
            if index == 0 and self.audio_per_connection[0] == self.drop_first_after:
                if self.drop_mid_turn:
                    for event, transcript in (("StartOfTurn", "hello"), ("Update", "hello there")):
                        turn_info = {"type": "TurnInfo", "event": event, "transcript": transcript}
                        await websocket.send(json.dumps(turn_info))
                    await asyncio.sleep(0.05)
                websocket.transport.abort()
                return


def _audio_frames(seconds: float) -> list:
    frames = []
    for _ in range(int(seconds / FRAME_SECONDS)):
        frames.append(
            InputAudioRawFrame(audio=b"\x00\x00" * 320, sample_rate=16000, num_channels=1)
        )
        frames.append(SleepFrame(sleep=FRAME_SECONDS))
    return frames


async def _run(server: _FakeFlux, seconds: float, frames=None, **service_kwargs):
    async with serve(server.handle, "127.0.0.1", 0, process_request=server.process_request) as s:
        service = DeepgramFluxSTTService(
            api_key="test-key",
            url=f"ws://127.0.0.1:{s.sockets[0].getsockname()[1]}",
            **service_kwargs,
        )
        down, _ = await run_test(
            service,
            frames_to_send=frames or _audio_frames(seconds),
            pipeline_params=PipelineParams(enable_usage_metrics=True),
        )
        # Give a connection still being served time to record what it received.
        await asyncio.sleep(0.1)
    return service, down


@pytest.mark.asyncio
async def test_a_failed_first_connect_is_retried_in_the_background():
    server = _FakeFlux(rejected_handshakes=1)

    service, _ = await _run(server, seconds=0.5)

    assert server.handshakes == 2
    assert server.audio_per_connection[0] > 0
    assert service.is_usable


@pytest.mark.asyncio
async def test_a_dropped_connection_is_replaced_by_one_new_connection():
    server = _FakeFlux(drop_first_after=10)

    await _run(server, seconds=1.0)

    assert len(server.audio_per_connection) == 2
    assert server.audio_per_connection[1] > 0


@pytest.mark.asyncio
async def test_reconnect_uses_the_updated_end_of_turn_threshold():
    server = _FakeFlux(close_on_configure=True)
    update = STTUpdateSettingsFrame(delta=DeepgramFluxSTTService.Settings(eot_threshold=0.9))

    await _run(
        server,
        seconds=0.5,
        frames=[*_audio_frames(0.2), update, *_audio_frames(0.3)],
        settings=DeepgramFluxSTTService.Settings(eot_threshold=0.7),
    )

    assert [
        parse_qs(urlsplit(connection.request.path).query)["eot_threshold"]
        for connection in server.connections
    ] == [["0.7"], ["0.9"]]


def _turn_ends(down) -> tuple[list[tuple[str, bool]], list[int]]:
    """The transcriptions pushed and the positions of proposed turn stops."""
    transcripts = [(f.text, f.finalized) for f in down if isinstance(f, TranscriptionFrame)]
    stops = [i for i, f in enumerate(down) if isinstance(f, ProposedUserStoppedSpeakingFrame)]
    return transcripts, stops


@pytest.mark.asyncio
async def test_a_turn_cut_short_by_a_drop_ends_with_its_transcript_so_far():
    server = _FakeFlux(drop_first_after=10, drop_mid_turn=True)

    _, down = await _run(server, seconds=1.0)

    transcripts, stops = _turn_ends(down)
    assert transcripts == [("hello there", False)]
    assert len(stops) == 1
    first_transcript = next(i for i, f in enumerate(down) if isinstance(f, TranscriptionFrame))
    assert first_transcript < stops[0]
    # Usage is reported ahead of the transcript, for the STT span it closes.
    assert any(
        isinstance(f, MetricsFrame) and any(isinstance(d, STTUsageMetricsData) for d in f.data)
        for f in down[:first_transcript]
    )
    assert len(server.audio_per_connection) == 2


@pytest.mark.asyncio
async def test_speech_continuing_after_a_drop_becomes_a_new_turn():
    server = _FakeFlux(drop_first_after=10, drop_mid_turn=True, resume_turn=True)

    _, down = await _run(server, seconds=1.0)

    transcripts, stops = _turn_ends(down)
    assert transcripts == [("hello there", False), ("how are you", True)]
    assert len(stops) == 2


@pytest.mark.asyncio
async def test_a_turn_ends_when_reconnecting_gives_up():
    server = _FakeFlux(drop_first_after=10, drop_mid_turn=True, reject_after=1)

    service, down = await _run(
        server, seconds=1.0, reconnect_backoff_min_wait=0.01, reconnect_backoff_max_wait=0.01
    )

    transcripts, stops = _turn_ends(down)
    assert transcripts == [("hello there", False)]
    assert len(stops) == 1
    assert not service.is_usable


@pytest.mark.asyncio
async def test_an_unconfirmed_connection_is_retried(monkeypatch):
    monkeypatch.setattr(DeepgramFluxSTTService, "_CONNECTION_TIMEOUT", 0.1)
    server = _FakeFlux(unconfirmed=1)

    service, _ = await _run(server, seconds=0.5)

    assert server.handshakes == 2
    assert server.audio_per_connection[1] > 0
    assert service.is_usable


@pytest.mark.asyncio
async def test_connections_that_never_confirm_are_given_up_after_three(monkeypatch):
    monkeypatch.setattr(DeepgramFluxSTTService, "_CONNECTION_TIMEOUT", 0.1)
    # As in production, the wait for Connected outlasts the time after which a
    # connection counts as stable rather than a quick failure.
    monkeypatch.setattr(
        "pipecat.services.websocket_service.QuickFailureTracker",
        functools.partial(QuickFailureTracker, min_stable_duration=0.05),
    )
    server = _FakeFlux(unconfirmed=None)

    service, _ = await _run(server, seconds=1.0)

    assert server.handshakes == 3
    assert not service.is_usable


@pytest.mark.asyncio
async def test_audio_keeps_flowing_while_the_provider_is_down():
    # The connection drops and every reconnect is rejected. Reconnecting
    # happens in the background, so frames pass through the service on time
    # while each attempt fails and backs off.
    server = _FakeFlux(drop_first_after=5, reject_after=1)

    start = time.monotonic()
    _, down = await asyncio.wait_for(
        _run(server, seconds=0.5, reconnect_backoff_min_wait=30, reconnect_backoff_max_wait=30),
        10,
    )

    assert time.monotonic() - start < 3
    assert sum(isinstance(f, InputAudioRawFrame) for f in down) == 25


@pytest.mark.asyncio
async def test_stopping_does_not_reconnect():
    server = _FakeFlux()

    await _run(server, seconds=0.3)
    await asyncio.sleep(0.3)

    assert server.handshakes == 1


async def _wait_for(condition, timeout: float = 2.0) -> bool:
    deadline = time.monotonic() + timeout
    while not condition() and time.monotonic() < deadline:
        await asyncio.sleep(0.01)
    return condition()


@dataclass
class _ClientConnections:
    """The connections the service opens, as the client sees them."""

    opened: list = field(default_factory=list)

    async def connect(self, *args, **kwargs):
        websocket = await connect(*args, **kwargs)
        self.opened.append(websocket)
        return websocket


async def _connected_service(server: _FakeFlux, url: str) -> DeepgramFluxSTTService:
    """Set the service up, which connects it, outside a pipeline."""
    service = DeepgramFluxSTTService(api_key="test-key", url=url)
    await service.setup(frame_processor_setup(TaskManager()))
    assert await _wait_for(lambda: server.open_connections == 1)
    return service


@pytest.fixture
def client_connections(monkeypatch) -> _ClientConnections:
    connections = _ClientConnections()
    monkeypatch.setattr("pipecat.services.websocket_service.websocket_connect", connections.connect)
    return connections


@pytest.mark.asyncio
async def test_stopping_closes_the_connection_cleanly():
    server = _FakeFlux()
    async with serve(server.handle, "127.0.0.1", 0) as s:
        service = await _connected_service(
            server, f"ws://127.0.0.1:{s.sockets[0].getsockname()[1]}"
        )

        await service.stop(EndFrame())

        assert await _wait_for(lambda: server.open_connections == 0)
        await service.cleanup()
    assert server.close_codes == [1000]


@pytest.mark.asyncio
async def test_a_stop_cancelled_before_close_stream_still_closes_the_connection(
    client_connections, monkeypatch
):
    """A cancelled teardown can't leave the session holding a Flux concurrency slot."""
    server = _FakeFlux()
    async with serve(server.handle, "127.0.0.1", 0) as s:
        service = await _connected_service(
            server, f"ws://127.0.0.1:{s.sockets[0].getsockname()[1]}"
        )
        websocket = client_connections.opened[0]
        send = websocket.send
        sending = asyncio.Event()

        async def stalled_close_stream(message):
            if "CloseStream" in message:
                # A send waiting on a full write buffer.
                sending.set()
                await asyncio.Event().wait()
            await send(message)

        monkeypatch.setattr(websocket, "send", stalled_close_stream)
        stop = asyncio.create_task(service.stop(EndFrame()))
        await sending.wait()

        stop.cancel()
        with pytest.raises(asyncio.CancelledError):
            await stop

        assert await _wait_for(lambda: websocket.state is State.CLOSED, timeout=0.2)
        assert await _wait_for(lambda: server.open_connections == 0, timeout=1.0)
        await service.cleanup()


@pytest.mark.asyncio
async def test_a_stop_cancelled_during_the_close_handshake_does_not_wait_for_flux(
    client_connections,
):
    server = _FakeFlux(stop_reading=True)
    async with serve(server.handle, "127.0.0.1", 0) as s:
        service = await _connected_service(
            server, f"ws://127.0.0.1:{s.sockets[0].getsockname()[1]}"
        )
        websocket = client_connections.opened[0]
        stop = asyncio.create_task(service.stop(EndFrame()))
        assert await _wait_for(lambda: websocket.state is State.CLOSING)

        stop.cancel()
        with pytest.raises(asyncio.CancelledError):
            await stop

        # Ended at once, without waiting on Flux to answer the close.
        assert await _wait_for(lambda: websocket.state is State.CLOSED, timeout=0.2)
        server.connections[0].transport.resume_reading()
        assert await _wait_for(lambda: server.open_connections == 0)
        await service.cleanup()
