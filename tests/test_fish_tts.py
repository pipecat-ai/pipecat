#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Unit tests for Fish Audio TTS."""

import asyncio
import contextlib

import ormsgpack
import pytest
from websockets.asyncio.client import connect as websocket_connect
from websockets.asyncio.server import serve
from websockets.exceptions import ConnectionClosedError
from websockets.protocol import State

from pipecat.adapters.tts.base_expression_adapter import BaseExpressionAdapter
from pipecat.adapters.tts.services.fish_adapter import FishAudioS2ExpressionAdapter
from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    ErrorFrame,
    InterruptionFrame,
    TTSAudioRawFrame,
    TTSSpeakFrame,
    TTSUpdateSettingsFrame,
)
from pipecat.services.fish.tts import FishAudioTTSService
from pipecat.tests.utils import run_test
from pipecat.utils.types import NOT_GIVEN
from tests.websocket_service_helpers import ServiceRun, wait_until


class FakeFishWebsocket:
    """A Fish Audio socket that records connects and sends, and answers a flush with audio."""

    def __init__(self, audio_chunks=()):
        self.state = State.OPEN
        self.connects = []
        self.sent = []
        self.audio_chunks = list(audio_chunks)
        self.incoming = asyncio.Queue()

    async def send(self, data):
        message = ormsgpack.unpackb(data)
        self.sent.append(message)
        if message["event"] == "flush":
            for chunk in self.audio_chunks:
                self.incoming.put_nowait(ormsgpack.packb({"event": "audio", "audio": chunk}))
            self.audio_chunks = []

    async def close(self):
        self.state = State.CLOSED

    async def __aiter__(self):
        while True:
            yield await self.incoming.get()


@pytest.fixture
def fish_socket(monkeypatch):
    """Route the service's connection to a fake socket and record the connect call."""
    websocket = FakeFishWebsocket()

    async def connect(uri, **kwargs):
        websocket.connects.append((uri, kwargs))
        return websocket

    monkeypatch.setattr("pipecat.services.websocket_service.websocket_connect", connect)
    return websocket


async def _speak(service, *texts):
    """Run the service with a TTSSpeakFrame per text, returning (down, up) frames."""
    return await asyncio.wait_for(
        run_test(service, frames_to_send=[TTSSpeakFrame(text=text) for text in texts]),
        timeout=5,
    )


def _errors(frames):
    return [frame.error for frame in frames if isinstance(frame, ErrorFrame)]


@pytest.mark.asyncio
async def test_one_silent_context_writes_off_the_service(fish_socket):
    service = FishAudioTTSService(
        api_key="key", max_consecutive_zero_audio_contexts=1, stop_frame_timeout_s=0.1
    )

    _, up = await _speak(service, "Hello.")

    assert _errors(up) == ["1 consecutive TTS contexts completed with no audio"]
    assert not service.is_usable


@pytest.mark.asyncio
async def test_the_silent_context_limit_can_be_raised(fish_socket):
    service = FishAudioTTSService(
        api_key="key", max_consecutive_zero_audio_contexts=4, stop_frame_timeout_s=0.1
    )

    _, up = await _speak(service, "Hello.")

    assert len(_errors(up)) == 1
    assert "completed with no audio" in _errors(up)[0]
    assert service.is_usable


async def _start_request(fish_socket, settings=None):
    """Connect to a fake socket and return the start message's request."""
    await run_test(FishAudioTTSService(api_key="key", settings=settings), frames_to_send=[])

    message = fish_socket.sent[0]
    assert message["event"] == "start"
    return message["request"]


async def _connect_kwargs(fish_socket, settings=None):
    """Connect to a fake socket and return the connect call's keyword arguments."""
    await run_test(FishAudioTTSService(api_key="key", settings=settings), frames_to_send=[])

    _, kwargs = fish_socket.connects[0]
    return kwargs


@pytest.mark.asyncio
async def test_default_model_is_s3_pro(fish_socket):
    kwargs = await _connect_kwargs(fish_socket)

    assert kwargs["additional_headers"]["model"] == "s3-pro"


@pytest.mark.asyncio
async def test_drama_3_model_is_sent_in_handshake(fish_socket):
    kwargs = await _connect_kwargs(fish_socket, FishAudioTTSService.Settings(model="drama-3"))

    assert kwargs["additional_headers"]["model"] == "drama-3"


@pytest.mark.asyncio
async def test_socket_accepts_audio_messages_over_1_mib(fish_socket):
    kwargs = await _connect_kwargs(fish_socket)

    assert kwargs["max_size"] == 16 * 1024 * 1024


@pytest.mark.asyncio
async def test_start_message_omits_unset_request_settings(fish_socket):
    request = await _start_request(fish_socket)

    for name in ("chunk_length", "min_chunk_length", "condition_on_previous_chunks"):
        assert name not in request
    assert request["prosody"] == {"speed": 1.0, "volume": 0}


@pytest.mark.asyncio
async def test_start_message_carries_set_request_settings(fish_socket):
    request = await _start_request(
        fish_socket,
        FishAudioTTSService.Settings(
            chunk_length=150,
            min_chunk_length=20,
            condition_on_previous_chunks=False,
            prosody_normalize_loudness=False,
        ),
    )

    assert request["chunk_length"] == 150
    assert request["min_chunk_length"] == 20
    assert request["condition_on_previous_chunks"] is False
    assert request["prosody"]["normalize_loudness"] is False
    assert "normalize_loudness" not in request


def test_nested_prosody_mapping_leaves_missing_keys_unset():
    delta = FishAudioTTSService.Settings.from_mapping({"prosody": {"speed": 1.2}})

    assert delta.prosody_speed == 1.2
    assert delta.prosody_volume is NOT_GIVEN
    assert delta.prosody_normalize_loudness is NOT_GIVEN


def test_nested_prosody_mapping_carries_normalize_loudness():
    delta = FishAudioTTSService.Settings.from_mapping({"prosody": {"normalize_loudness": False}})

    assert delta.prosody_normalize_loudness is False


@pytest.mark.asyncio
async def test_short_audio_chunks_are_kept(fish_socket):
    # A decoded chunk is PCM, so a short one is real audio (an utterance's tail).
    chunks = [b"\x01\x00" * 160, b"\x02\x00" * 1024]
    fish_socket.audio_chunks = list(chunks)
    service = FishAudioTTSService(api_key="key", stop_frame_timeout_s=0.1)

    down, _ = await _speak(service, "Hello.")

    assert [frame.audio for frame in down if isinstance(frame, TTSAudioRawFrame)] == chunks


@pytest.mark.asyncio
async def test_interruption_during_a_reconnect_keeps_waiting_uninterruptible_text(monkeypatch):
    """The receive loop's reconnect goes on, and the text is spoken on its connection."""
    handshakes = 0
    text_per_connection: list[list[str]] = []
    finish_reconnect = asyncio.Event()

    async def process_request(connection, request):
        nonlocal handshakes
        handshakes += 1
        if handshakes > 1:
            await finish_reconnect.wait()

    async def handle(websocket):
        received: list[str] = []
        text_per_connection.append(received)
        async for data in websocket:
            message = ormsgpack.unpackb(data)
            if message["event"] != "text":
                continue
            received.append(message["text"])
            await websocket.send(ormsgpack.packb({"event": "audio", "audio": b"\x01\x00" * 160}))
            if len(text_per_connection) == 1:
                await websocket.close(1011, "dropped")
                return

    async with serve(handle, "127.0.0.1", 0, process_request=process_request) as server:
        port = server.sockets[0].getsockname()[1]
        monkeypatch.setattr(
            "pipecat.services.websocket_service.websocket_connect",
            lambda uri, **kwargs: websocket_connect(f"ws://127.0.0.1:{port}", **kwargs),
        )
        async with ServiceRun(FishAudioTTSService(api_key="key")).running() as run:
            await run.worker.queue_frame(TTSSpeakFrame("One."))
            await run.worker.queue_frame(BotStartedSpeakingFrame())
            await wait_until(lambda: handshakes == 2, "the reconnect to start")

            speech = TTSSpeakFrame("Two.")
            speech.interruptible = False
            await run.worker.queue_frame(speech)
            # Let the text reach the service and wait there before interrupting.
            await asyncio.sleep(0.05)
            await run.worker.queue_frame(InterruptionFrame())
            await wait_until(lambda: run.downstream.of_type(InterruptionFrame), "the interruption")
            await asyncio.sleep(0.05)
            finish_reconnect.set()
            await wait_until(lambda: len(run.downstream.of_type(TTSAudioRawFrame)) == 2, "audio")

    assert handshakes == 2
    assert text_per_connection == [["One."], ["Two."]]


@contextlib.asynccontextmanager
async def _recording_server(monkeypatch):
    """A server that speaks each text, and records each connection's events and then its close code.

    Flushes are left out.
    """
    connections: list[list[str | int | None]] = []

    async def handle(websocket):
        record: list[str | int | None] = []
        connections.append(record)
        try:
            async for data in websocket:
                event = ormsgpack.unpackb(data)["event"]
                if event != "flush":
                    record.append(event)
                if event == "text":
                    audio = {"event": "audio", "audio": b"\x01\x00" * 160}
                    await websocket.send(ormsgpack.packb(audio))
        except ConnectionClosedError:
            pass
        record.append(websocket.protocol.close_code)

    async with serve(handle, "127.0.0.1", 0) as server:
        port = server.sockets[0].getsockname()[1]
        monkeypatch.setattr(
            "pipecat.services.websocket_service.websocket_connect",
            lambda uri, **kwargs: websocket_connect(f"ws://127.0.0.1:{port}", **kwargs),
        )
        yield connections
        await wait_until(
            lambda: all(record and isinstance(record[-1], int) for record in connections),
            "every connection to close",
        )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "frame, ending",
    [
        (InterruptionFrame(), [1006]),
        (
            TTSUpdateSettingsFrame(delta=FishAudioTTSService.Settings(voice="two")),
            ["stop", 1000],
        ),
    ],
)
async def test_only_an_interruption_skips_the_closing_handshake(frame, ending, monkeypatch):
    """Ending the session closes cleanly too."""
    async with _recording_server(monkeypatch) as connections:
        async with ServiceRun(FishAudioTTSService(api_key="key")).running() as run:
            await run.worker.queue_frame(TTSSpeakFrame("One."))
            await run.worker.queue_frame(BotStartedSpeakingFrame())
            await wait_until(lambda: run.downstream.of_type(TTSAudioRawFrame), "audio")

            await run.worker.queue_frame(frame)
            await wait_until(lambda: len(connections) == 2, "the next connection")
            await run.worker.queue_frame(TTSSpeakFrame("Two."))
            await wait_until(lambda: len(run.downstream.of_type(TTSAudioRawFrame)) == 2, "audio")

    said = ["start", "text"]
    assert connections == [said + ending, said + ["stop", 1000]]


@pytest.mark.asyncio
async def test_settings_change_during_an_idle_interruption_closes_cleanly(monkeypatch):
    """An interruption with nothing to cut needs no new connection, and leaves that one alone."""
    async with _recording_server(monkeypatch) as connections:
        async with ServiceRun(FishAudioTTSService(api_key="key")).running() as run:

            @run.service.event_handler("on_before_process_frame")
            async def on_before_process_frame(service, frame):
                if isinstance(frame, TTSUpdateSettingsFrame):
                    await service.queue_frame(InterruptionFrame())

            delta = FishAudioTTSService.Settings(voice="two")
            await run.worker.queue_frame(TTSUpdateSettingsFrame(delta=delta))
            await wait_until(lambda: run.downstream.of_type(InterruptionFrame), "the interruption")
            await wait_until(lambda: len(connections) == 2 and connections[1], "the new voice")

    assert connections == [["start", "stop", 1000], ["start", "stop", 1000]]


class TestS2ExpressionAdapter:
    def test_capabilities(self):
        capabilities = FishAudioS2ExpressionAdapter().capabilities()
        assert capabilities.allows_free_text_sounds
        assert capabilities.allows_free_text_delivery
        assert capabilities.emphasis
        assert "laughing" in [term.name for term in capabilities.sounds]
        # A delivery tag separates its names by spaces.
        assert all(len(term.name.split()) == 1 for term in capabilities.delivery)

    def test_slow_and_fast_are_written_as_speaking_tags(self):
        adapter = FishAudioS2ExpressionAdapter()
        assert {"slow", "fast"} <= {term.name for term in adapter.capabilities().delivery}
        assert adapter.format_text("Hi.", ["calm", "slow"], None) == "[calm][speaking slowly] Hi."
        assert adapter.format_text("Hi.", ["fast"], None) == "[speaking quickly] Hi."

    def test_a_pace_is_set_back_where_a_speed_delivery_ends(self):
        adapter = FishAudioS2ExpressionAdapter()
        # Within a request, the words after the slow ones set the pace back...
        assert adapter.format_text(", thanks.", ["calm"], ["calm", "slow"]) == (
            "[normal pace][calm] , thanks."
        )
        # ...and a request that ends slow sets it back at its end.
        assert adapter.format_end(["calm", "slow"]) == " [normal pace]"
        assert adapter.format_end(["calm"]) == ""

    def test_tags_where_delivery_changes(self):
        adapter = FishAudioS2ExpressionAdapter()
        assert adapter.format_text("Hi.", ["excited"], None) == "[excited] Hi."
        assert adapter.format_text("Hi.", ["excited"], ["excited"]) == "Hi."
        assert adapter.format_text("Hi.", ["sad", "whispering"], None) == "[sad][whispering] Hi."

    def test_return_to_baseline_writes_no_tag(self):
        # Fish reads a [neutral] tag as a delivery of its own.
        assert FishAudioS2ExpressionAdapter().format_text("Hi.", [], ["excited"]) == "Hi."

    def test_emphasis(self):
        adapter = FishAudioS2ExpressionAdapter()
        assert adapter.format_text("now", ["emphasis"], None) == "[emphasis] now"
        assert adapter.format_text("now", ["excited", "emphasis"], ["excited"]) == "[emphasis] now"

    def test_sounds_and_pauses(self):
        adapter = FishAudioS2ExpressionAdapter()
        assert adapter.format_sound("clear throat") == "[clear throat]"
        assert adapter.format_pause(600) == "[break]"
        assert adapter.format_pause(1200) == "[long-break]"


@pytest.mark.parametrize(
    "model, adapter",
    [
        ("s3-pro", FishAudioS2ExpressionAdapter),
        ("s3-pro-free", FishAudioS2ExpressionAdapter),
        ("s2.1-pro", FishAudioS2ExpressionAdapter),
        ("s2-pro", FishAudioS2ExpressionAdapter),
        ("s1", BaseExpressionAdapter),
        ("drama-3", BaseExpressionAdapter),
    ],
)
def test_expression_adapter_follows_the_model(model, adapter):
    service = FishAudioTTSService(api_key="key", settings=FishAudioTTSService.Settings(model=model))
    assert type(service.get_expression_adapter()) is adapter
