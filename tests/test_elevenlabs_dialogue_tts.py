#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for the ElevenLabs Text-to-Dialogue TTS service."""

import asyncio
import base64
import json
from collections.abc import Awaitable, Callable, Sequence
from contextlib import asynccontextmanager
from unittest.mock import patch
from urllib.parse import parse_qs, urlparse

import pytest
from loguru import logger
from websockets.protocol import State

from pipecat.adapters.tts.services.elevenlabs_adapter import ElevenLabsAudioTagExpressionAdapter
from pipecat.frames.frames import (
    AggregatedTextFrame,
    Frame,
    InterruptionFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
    TextType,
    TTSAudioRawFrame,
    TTSSpeakFrame,
    TTSStartedFrame,
    TTSStoppedFrame,
    TTSTextFrame,
    TTSUpdateSettingsFrame,
)
from pipecat.observers.base_observer import BaseObserver, FramePushed
from pipecat.pipeline.worker import PipelineParams
from pipecat.services.elevenlabs.dialogue.tts import ElevenLabsDialogueTTSService
from pipecat.services.elevenlabs.tts import calculate_word_times
from pipecat.services.tts_service import TextAggregationMode
from pipecat.tests.utils import SleepFrame, run_test
from pipecat.utils.asyncio.task_manager import TaskManager
from tests.frame_processor_helpers import frame_processor_setup
from tests.test_tts_frame_ordering import _MockWordTimestampHttpTTSService

#: The context the service registers at connect to keep the connection alive.
KEEPALIVE_CONTEXT_ID = "pipecat-keepalive"

#: One 24kHz PCM frame of silence, base64-encoded, as the server sends audio.
SILENCE_B64 = base64.b64encode(b"\x00" * 480).decode()


def _server_message(context_id: str, text: str, durations_ms: Sequence[int] | None = None) -> dict:
    """Audio and its snake_case alignment for text, one character every 10ms by default."""
    durations = list(durations_ms) if durations_ms else [10] * len(text)
    starts = [sum(durations[:i]) for i in range(len(text))]
    return {
        "context_id": context_id,
        "audio": SILENCE_B64,
        "alignment": {
            "chars": list(text),
            "char_start_times_ms": starts,
            "char_durations_ms": durations,
        },
    }


class FakeDialogueSocket:
    """One connection to the fake server, which the service reads messages from."""

    def __init__(self, server: "FakeDialogueServer"):
        self.state = State.OPEN
        self.sent: list[dict] = []
        self._server = server
        self._incoming: asyncio.Queue[str | None] = asyncio.Queue()
        self._closed = asyncio.Event()

    def feed(self, message: dict):
        """Send a server message to the service."""
        self._incoming.put_nowait(json.dumps(message))

    async def send(self, data: str):
        message = json.loads(data)
        self.sent.append(message)
        self._server.sent.append(message)
        if message.get("close_socket"):
            await self.close()
        else:
            try:
                await self._server.answer(self, message)
            except Exception as e:
                # A broken script fails the test, not only the service.
                self._server.errors.append(e)
                raise

    async def ping(self):
        pass

    async def wait_closed(self):
        await self._closed.wait()

    async def close(self):
        self.state = State.CLOSED
        self._closed.set()
        self._incoming.put_nowait(None)

    async def __aiter__(self):
        while (message := await self._incoming.get()) is not None:
            yield message


Answer = Callable[[FakeDialogueSocket, dict], Awaitable[None]]


class FakeDialogueServer:
    """Stands in for the Text-to-Dialogue endpoint and records what it's sent.

    By default it answers each input with its audio and alignment, and each
    context close with the context's ``is_final``. A test replaces ``answer``
    to script the server's side.
    """

    def __init__(self):
        self.urls: list[str] = []
        self.sockets: list[FakeDialogueSocket] = []
        self.sent: list[dict] = []
        self.errors: list[Exception] = []
        self.answer: Answer = answer_inputs_and_closes

    async def connect(self, url: str, **kwargs) -> FakeDialogueSocket:
        self.urls.append(url)
        socket = FakeDialogueSocket(self)
        self.sockets.append(socket)
        return socket

    def context_ids(self) -> list[str]:
        """The contexts registered with a voice, the keepalive context excluded."""
        return [
            m["context_id"]
            for m in self.sent
            if "voices" in m and m["context_id"] != KEEPALIVE_CONTEXT_ID
        ]

    def inputs(self) -> list[dict]:
        """The inputs sent, in order, each with its context."""
        return [
            {"context_id": m["context_id"], **m["inputs"][0]} for m in self.sent if "inputs" in m
        ]

    def closes(self, context_id: str) -> list[dict]:
        return [m for m in self.sent if m == {"context_id": context_id, "close_context": True}]


async def answer_inputs_and_closes(socket: FakeDialogueSocket, message: dict):
    await answer_inputs(socket, message)
    if message.get("close_context"):
        socket.feed({"context_id": message["context_id"], "is_final": True})


async def answer_inputs(socket: FakeDialogueSocket, message: dict):
    if "inputs" in message:
        socket.feed(_server_message(message["context_id"], message["inputs"][0]["text"]))


async def answer_nothing(socket: FakeDialogueSocket, message: dict):
    pass


@pytest.fixture
def server():
    server = FakeDialogueServer()
    with patch("pipecat.services.websocket_service.websocket_connect", server.connect):
        yield server
    assert server.errors == []


@pytest.fixture
def fast_keepalive():
    """Make the 10s keepalive interval last 10ms."""
    sleep = asyncio.sleep
    shortened = []

    async def fast_sleep(delay, *args, **kwargs):
        if delay == 10:
            shortened.append(delay)
            delay = 0.01
        return await sleep(delay, *args, **kwargs)

    with patch("asyncio.sleep", fast_sleep):
        yield
    assert shortened, "the keepalive interval is no longer 10 s"


class OnFirstPush(BaseObserver):
    """Runs a callback the first time a frame matching a predicate is pushed."""

    def __init__(self, predicate: Callable[[Frame], bool], callback: Callable[[], None]):
        super().__init__(observe_every_push=False)
        self._predicate = predicate
        self._callback = callback
        self._called = False

    async def on_push_frame(self, data: FramePushed):
        if not self._called and self._predicate(data.frame):
            self._called = True
            self._callback()


def _make_dialogue_service(**settings_kwargs) -> ElevenLabsDialogueTTSService:
    settings = ElevenLabsDialogueTTSService.Settings(voice="test-voice", **settings_kwargs)
    return ElevenLabsDialogueTTSService(api_key="test-key", settings=settings)


def _make_service(**kwargs) -> ElevenLabsDialogueTTSService:
    settings = ElevenLabsDialogueTTSService.Settings(voice="test-voice")
    return ElevenLabsDialogueTTSService(api_key="test-key", settings=settings, **kwargs)


def _turn(*text: str) -> list[Frame]:
    return [
        LLMFullResponseStartFrame(),
        *(LLMTextFrame(t) for t in text),
        LLMFullResponseEndFrame(),
    ]


def _words(frames: Sequence[Frame], context_id: str | None = None) -> list[tuple[str, int]]:
    """The words and sounds reported, with their presentation times."""
    return [
        (f.text, f.pts)
        for f in frames
        if isinstance(f, TTSTextFrame) and (context_id is None or f.context_id == context_id)
    ]


def _offsets(words: list[tuple[str, int]]) -> dict[str, float]:
    """Each word's start, in seconds after the first word's."""
    first = words[0][1]
    return {word: (pts - first) / 1e9 for word, pts in words}


@asynccontextmanager
async def _connected(service: ElevenLabsDialogueTTSService):
    """Set the service up, which connects it, outside a pipeline."""
    await service.setup(frame_processor_setup(TaskManager()))
    try:
        yield
    finally:
        await service.cleanup()


@pytest.mark.asyncio
async def test_dialogue_text_is_sent_as_inputs(server):
    """Text goes out as an inputs array tagged with the configured voice."""
    await run_test(_make_dialogue_service(), frames_to_send=[TTSSpeakFrame("Hello there.")])

    [context_id] = server.context_ids()
    assert {"context_id": context_id, "voices": ["test-voice"]} in server.sent
    assert server.inputs() == [
        {
            "context_id": context_id,
            "text": "Hello there. ",
            "voice_id": "test-voice",
            "new_turn": True,
        }
    ]


@pytest.mark.asyncio
async def test_dialogue_new_turn_only_on_first_input(server):
    """new_turn resets prosody once per context, not on every input."""
    await run_test(
        _make_dialogue_service(), frames_to_send=_turn("First sentence. Second sentence.")
    )

    assert [i["new_turn"] for i in server.inputs()] == [True, False]


@pytest.mark.asyncio
async def test_dialogue_flush_targets_registered_contexts_only(server):
    """The server rejects any message naming a context it has closed or never had."""
    service = _make_dialogue_service()

    async with _connected(service):
        async for _ in service.run_tts("Hello there.", "ctx-1"):
            pass
        await service.flush_audio("ctx-1")
        await service.flush_audio("ctx-unknown")
        await service.on_audio_context_interrupted("ctx-1")
        await service.flush_audio("ctx-1")

    assert [m for m in server.sent if m.get("flush")] == [{"context_id": "ctx-1", "flush": True}]


@pytest.mark.asyncio
async def test_dialogue_closing_context_is_not_named_again(server):
    """A voice change closes the open context; later text mustn't name it (1008)."""
    server.answer = answer_inputs

    await run_test(
        _make_service(stop_frame_timeout_s=0.2),
        frames_to_send=[
            LLMFullResponseStartFrame(),
            LLMTextFrame("First sentence. Second"),
            SleepFrame(sleep=0.1),
            TTSUpdateSettingsFrame(delta=ElevenLabsDialogueTTSService.Settings(stability=0.3)),
            LLMTextFrame(" sentence. "),
            LLMFullResponseEndFrame(),
        ],
    )

    [context_id] = server.context_ids()
    close = {"context_id": context_id, "close_context": True}
    after_close = server.sent[server.sent.index(close) + 1 :]
    assert [m for m in after_close if m.get("context_id") == context_id] == []


@pytest.mark.asyncio
async def test_dialogue_interruption_closes_context_without_reconnect(server):
    """Interruptions cancel via close_context on the open socket."""
    server.answer = answer_inputs

    await run_test(
        _make_dialogue_service(),
        frames_to_send=[
            LLMFullResponseStartFrame(),
            LLMTextFrame("Hello there. How"),
            SleepFrame(sleep=0.2),
            InterruptionFrame(),
            SleepFrame(sleep=0.1),
        ],
    )

    [context_id] = server.context_ids()
    assert server.closes(context_id) == [{"context_id": context_id, "close_context": True}]
    assert len(server.urls) == 1
    assert [m for m in server.sent if m.get("close_socket")] == [server.sent[-1]]


@pytest.mark.asyncio
async def test_dialogue_interruption_closes_without_waiting_for_audio(server):
    """Before generation starts, an immediate close is what cancels the text."""
    server.answer = answer_nothing

    await run_test(
        _make_dialogue_service(),
        frames_to_send=[
            LLMFullResponseStartFrame(),
            LLMTextFrame("Hello there. How"),
            SleepFrame(sleep=0.1),
            InterruptionFrame(),
            SleepFrame(sleep=0.1),
        ],
    )

    [context_id] = server.context_ids()
    assert server.closes(context_id) == [{"context_id": context_id, "close_context": True}]


@pytest.mark.asyncio
async def test_dialogue_close_context_is_idempotent(server):
    """A context already closed at the end of its turn isn't closed again on interruption."""
    server.answer = answer_inputs

    await run_test(
        _make_dialogue_service(),
        frames_to_send=[
            *_turn("Hello there."),
            SleepFrame(sleep=0.1),
            InterruptionFrame(),
            SleepFrame(sleep=0.1),
        ],
    )

    [context_id] = server.context_ids()
    assert len(server.closes(context_id)) == 1


@pytest.mark.asyncio
async def test_dialogue_quiet_context_is_not_registered_again(server):
    """The reported 1008: run_tts reopens the audio context, the server's stays."""
    service = _make_service(stop_frame_timeout_s=0.2)

    await run_test(
        service,
        frames_to_send=[
            LLMFullResponseStartFrame(),
            LLMTextFrame("First sentence. The"),
            # The audio context reaches its idle timeout.
            SleepFrame(sleep=0.5),
            LLMTextFrame(" rest of the turn."),
            LLMFullResponseEndFrame(),
        ],
    )

    [context_id] = server.context_ids()
    assert server.inputs() == [
        {
            "context_id": context_id,
            "text": "First sentence. ",
            "voice_id": "test-voice",
            "new_turn": True,
        },
        {
            "context_id": context_id,
            "text": "The rest of the turn. ",
            "voice_id": "test-voice",
            "new_turn": False,
        },
    ]


@pytest.mark.asyncio
async def test_dialogue_new_connection_forgets_old_contexts(server):
    """A context belongs to the connection that registered it."""

    async def drop_connection_after_first_input(socket: FakeDialogueSocket, message: dict):
        await answer_inputs_and_closes(socket, message)
        if "inputs" in message and socket is server.sockets[0]:
            await socket.close()

    server.answer = drop_connection_after_first_input

    await run_test(
        _make_service(stop_frame_timeout_s=0.2),
        frames_to_send=[
            LLMFullResponseStartFrame(),
            LLMTextFrame("First sentence. Second"),
            SleepFrame(sleep=0.1),
            LLMTextFrame(" sentence."),
            LLMFullResponseEndFrame(),
        ],
    )

    first, fresh = server.sockets
    assert first.sent[0] == {"context_id": KEEPALIVE_CONTEXT_ID, "voices": ["test-voice"]}
    assert fresh.sent[0] == {"context_id": KEEPALIVE_CONTEXT_ID, "voices": ["test-voice"]}
    # The rest of the turn is spoken in a context registered on the new connection.
    registered, spoken = fresh.sent[1:3]
    assert registered["voices"] == ["test-voice"]
    assert registered["context_id"] not in [m.get("context_id") for m in first.sent]
    assert spoken["context_id"] == registered["context_id"]
    assert spoken["inputs"][0]["text"] == "Second sentence. "


@pytest.mark.asyncio
async def test_dialogue_keepalive_context_is_registered_on_connect(server):
    """The connection idles out in 20s without a context to keep alive."""
    await run_test(_make_dialogue_service(), frames_to_send=[])

    assert server.sent == [
        {"context_id": KEEPALIVE_CONTEXT_ID, "voices": ["test-voice"]},
        {"close_socket": True},
    ]


@pytest.mark.asyncio
async def test_dialogue_keepalive_targets_its_own_context(server, fast_keepalive):
    """A keep_alive without a registered context_id is rejected with 1008."""
    await run_test(_make_dialogue_service(), frames_to_send=[SleepFrame(sleep=0.1)])

    keepalives = [m for m in server.sent if m.get("keep_alive")]
    assert keepalives
    assert all(m == {"context_id": KEEPALIVE_CONTEXT_ID, "keep_alive": True} for m in keepalives)


@pytest.mark.asyncio
async def test_dialogue_keepalive_silent_before_registration(server, fast_keepalive):
    """Without a voice there's no keepalive context, so no keepalive to send."""
    service = ElevenLabsDialogueTTSService(api_key="test-key")

    await run_test(service, frames_to_send=[SleepFrame(sleep=0.1)])

    assert server.sent == [{"close_socket": True}]


@pytest.mark.asyncio
async def test_dialogue_keepalive_context_messages_are_ignored(server, fast_keepalive):
    """Nothing the server says about the keepalive context ends it."""

    async def end_keepalive_context(socket: FakeDialogueSocket, message: dict):
        if message.get("keep_alive"):
            socket.feed({"context_id": KEEPALIVE_CONTEXT_ID, "is_final": True})

    server.answer = end_keepalive_context

    down, _ = await run_test(_make_dialogue_service(), frames_to_send=[SleepFrame(sleep=0.2)])

    assert len([m for m in server.sent if m.get("keep_alive")]) >= 3
    assert not [f for f in down if isinstance(f, (TTSStartedFrame, TTSStoppedFrame))]


@pytest.mark.asyncio
async def test_dialogue_turn_end_closes_the_context(server):
    """Ending a turn sends the close, which is what generates the turn's tail."""
    await run_test(_make_dialogue_service(), frames_to_send=_turn("Sure."))

    [context_id] = server.context_ids()
    assert server.sent[-3:-1] == [
        {"context_id": context_id, "flush": True},
        {"context_id": context_id, "close_context": True},
    ]


@pytest.mark.asyncio
async def test_dialogue_turn_end_closes_a_context_that_went_quiet(server):
    """A context still generating outlives the audio context that waits on it."""
    service = _make_service(stop_frame_timeout_s=0.2)

    await run_test(
        service,
        frames_to_send=[
            LLMFullResponseStartFrame(),
            AggregatedTextFrame("Sure.", TextType.SENTENCE),
            # The audio context reaches its idle timeout.
            SleepFrame(sleep=0.5),
            LLMFullResponseEndFrame(),
        ],
    )

    [context_id] = server.context_ids()
    assert server.closes(context_id) == [{"context_id": context_id, "close_context": True}]


@pytest.mark.asyncio
async def test_dialogue_turn_final_does_not_end_the_audio_context(server):
    """Turn finals arrive per generation batch; only is_final ends a context."""

    async def answer_with_turn_finals(socket: FakeDialogueSocket, message: dict):
        await answer_inputs_and_closes(socket, message)
        if "inputs" in message:
            socket.feed({"context_id": message["context_id"], "is_final_audio_for_turn": True})

    server.answer = answer_with_turn_finals

    down, _ = await run_test(
        _make_dialogue_service(), frames_to_send=_turn("First sentence. Second sentence.")
    )

    kinds = [
        type(f) for f in down if isinstance(f, (TTSStartedFrame, TTSAudioRawFrame, TTSStoppedFrame))
    ]
    assert kinds == [TTSStartedFrame, TTSAudioRawFrame, TTSAudioRawFrame, TTSStoppedFrame]
    assert [w for w, _ in _words(down)] == ["First", "sentence.", "Second", "sentence."]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "settings, voice_settings",
    [
        # The API validates the stability range itself; any value in it is passed through.
        *(({"stability": given}, {"stability": given}) for given in (0.0, 0.25, 0.5, 0.7, 1.0)),
        # The v4 models read clone_strength; it shapes v4 PVCs.
        ({"stability": 0.3, "clone_strength": 0.2}, {"stability": 0.3, "clone_strength": 0.2}),
        ({"clone_strength": 0.2}, {"clone_strength": 0.2}),
        # eleven_v3 reads stability alone.
        ({"model": "eleven_v3", "stability": 0.3, "clone_strength": 0.2}, {"stability": 0.3}),
        # Text-to-Dialogue ignores the other voice settings entirely.
        ({}, None),
    ],
)
async def test_dialogue_context_registration_carries_voice_settings(
    server, settings, voice_settings
):
    await run_test(_make_dialogue_service(**settings), frames_to_send=[TTSSpeakFrame("Hi.")])

    [context_id] = server.context_ids()
    [registration] = [m for m in server.sent if m.get("context_id") == context_id and "voices" in m]
    assert registration.get("voice_settings") == voice_settings


def test_dialogue_clone_strength_change_does_not_require_reconnect():
    """clone_strength rides in the per-context registration, not the URL."""
    assert "clone_strength" not in ElevenLabsDialogueTTSService.Settings.URL_FIELDS
    assert "clone_strength" in ElevenLabsDialogueTTSService.Settings.VOICE_SETTINGS_FIELDS


def test_dialogue_voice_change_does_not_require_reconnect():
    """Voices are registered per context, so a voice change just needs a new one."""
    assert "voice" not in ElevenLabsDialogueTTSService.Settings.URL_FIELDS
    assert "voice" in ElevenLabsDialogueTTSService.Settings.VOICE_SETTINGS_FIELDS


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", [None, "auto", "on", "off"])
async def test_dialogue_text_normalization_is_sent_only_when_set(server, mode):
    await run_test(_make_dialogue_service(apply_text_normalization=mode), frames_to_send=[])

    query = parse_qs(urlparse(server.urls[0]).query)
    assert query.get("apply_text_normalization") == ([mode] if mode else None)


def test_dialogue_text_normalization_change_requires_reconnect():
    """apply_text_normalization is a query parameter of the websocket URL."""
    assert "apply_text_normalization" in ElevenLabsDialogueTTSService.Settings.URL_FIELDS


@pytest.mark.asyncio
async def test_dialogue_snake_case_alignment_gives_word_timestamps(server):
    """Text-to-Dialogue sends its alignment fields in snake_case."""
    down, _ = await run_test(_make_dialogue_service(), frames_to_send=[TTSSpeakFrame("Hi there")])

    assert _offsets(_words(down)) == {"Hi": 0.0, "there": pytest.approx(0.03)}


@pytest.mark.asyncio
async def test_dialogue_wordless_alignment_still_advances_the_clock(server):
    """Trailing punctuation arrives on its own; its span must not be dropped."""

    async def answer_in_chunks(socket: FakeDialogueSocket, message: dict):
        if "inputs" in message:
            context_id = message["context_id"]
            # "Hi there": completes "Hi", carries "there".
            socket.feed(_server_message(context_id, "Hi there", [120, 120, 53, 54, 53, 53, 54, 53]))
            # "!" alone: completes no word, but occupies 320ms of audio.
            socket.feed(_server_message(context_id, "!", [320]))
            socket.feed(_server_message(context_id, " Bye. "))
        elif message.get("close_context"):
            socket.feed({"context_id": message["context_id"], "is_final": True})

    server.answer = answer_in_chunks

    down, _ = await run_test(
        _make_dialogue_service(), frames_to_send=[TTSSpeakFrame("Hi there! Bye.")]
    )

    offsets = _offsets(_words(down))
    assert offsets["there!"] == pytest.approx(0.293)
    # Later word timestamps would run early if the "!" chunk were dropped from the clock.
    assert offsets["Bye."] == pytest.approx(0.560 + 0.320 + 0.010)


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", [None, TextAggregationMode.TOKEN])
async def test_dialogue_always_aggregates_sentences(server, mode):
    """Inputs are concatenated verbatim, so each is a whole sentence with a trailing space."""
    service = _make_service(text_aggregation_mode=mode)

    await run_test(service, frames_to_send=_turn("Hi", " there", "! How", " are", " you?"))

    assert [i["text"] for i in server.inputs()] == ["Hi there! ", "How are you? "]


def test_dialogue_defaults_to_eleven_v4_turbo():
    service = _make_dialogue_service()

    assert service.settings.model == "eleven_v4_turbo"


def test_dialogue_non_dialogue_model_warns_without_raising():
    """The wrong-model warning names the service, so it needs a constructed one."""
    service = _make_dialogue_service(model="eleven_flash_v2_5")

    assert service.settings.model == "eleven_flash_v2_5"


@pytest.mark.asyncio
@pytest.mark.parametrize("pause_frame_processing", [True, False])
async def test_dialogue_pause_frame_processing_is_configurable(server, pause_frame_processing):
    """Holding frames per turn is the default; turning it off lets contexts overlap."""
    events: list[str] = []
    closed: list[str] = []
    held: list[dict] = []

    def final(socket: FakeDialogueSocket, message: dict):
        events.append("final")
        socket.feed(message)

    async def hold_the_first_final(socket: FakeDialogueSocket, message: dict):
        await answer_inputs(socket, message)
        if "voices" in message and message["context_id"] != KEEPALIVE_CONTEXT_ID:
            events.append("registered")
            if held:
                final(socket, held.pop())
        elif message.get("close_context"):
            closed.append(message["context_id"])
            message = {"context_id": message["context_id"], "is_final": True}
            if len(closed) > 1:
                final(socket, message)
            elif pause_frame_processing:
                asyncio.get_running_loop().call_later(0.1, final, socket, message)
            else:
                # Overlapping, the next context registers while this one is open.
                held.append(message)

    server.answer = hold_the_first_final
    kwargs = {} if pause_frame_processing else {"pause_frame_processing": False}
    # A service that pauses when it shouldn't waits for the first context to
    # end, which the long stop frame timeout puts past the test's own.
    service = _make_service(stop_frame_timeout_s=10, **kwargs)

    async with asyncio.timeout(5):
        await run_test(
            service,
            frames_to_send=[TTSSpeakFrame("First."), TTSSpeakFrame("Second.")],
        )

    if pause_frame_processing:
        assert events[:3] == ["registered", "final", "registered"]
    else:
        assert events[:3] == ["registered", "registered", "final"]


@pytest.mark.asyncio
async def test_dialogue_interleaved_contexts_align_words_independently(server):
    """The server generates concurrent contexts together and interleaves their
    alignment on one socket; a word split across one context's chunks must not
    pick up another context's characters or clock."""

    async def interleave(socket: FakeDialogueSocket, message: dict):
        context_ids = server.context_ids()
        if len(context_ids) == 2 and message == {
            "context_id": context_ids[1],
            "close_context": True,
        }:
            first, second = context_ids
            for context_id, chunk in (
                (first, "Hello wor"),
                (second, "Good mor"),
                (first, "ld again "),
                (second, "ning all "),
            ):
                socket.feed(_server_message(context_id, chunk))
            socket.feed({"context_id": first, "is_final": True})
            socket.feed({"context_id": second, "is_final": True})

    server.answer = interleave
    service = _make_service(pause_frame_processing=False)

    down, _ = await run_test(
        service,
        frames_to_send=[
            TTSSpeakFrame("Hello world again"),
            TTSSpeakFrame("Good morning all"),
            SleepFrame(sleep=0.2),
        ],
    )

    first, second = server.context_ids()
    # Each context's times run on its own clock: "again" starts after the first
    # context's first chunk (90ms) plus "ld " (30ms), whatever the second sent
    # in between.
    assert _offsets(_words(down, first)) == {
        "Hello": 0.0,
        "world": pytest.approx(0.06),
        "again": pytest.approx(0.09 + 0.03),
    }
    assert _offsets(_words(down, second)) == {
        "Good": 0.0,
        "morning": pytest.approx(0.05),
        "all": pytest.approx(0.08 + 0.05),
    }


@pytest.mark.asyncio
async def test_dialogue_drained_alignment_does_not_disturb_the_next_turn(server):
    """An interrupted context keeps streaming; its alignment belongs to nobody."""

    async def stream_late(socket: FakeDialogueSocket, message: dict):
        context_ids = server.context_ids()
        if "inputs" in message and message["context_id"] == context_ids[-1]:
            if len(context_ids) > 1:
                # Late alignment from the interrupted context arrives first.
                socket.feed(_server_message(context_ids[0], "stale words "))
            await answer_inputs(socket, message)
        elif message.get("close_context") and len(context_ids) > 1:
            socket.feed({"context_id": message["context_id"], "is_final": True})

    server.answer = stream_late
    service = _make_dialogue_service()

    down, _ = await run_test(
        service,
        frames_to_send=[
            LLMFullResponseStartFrame(),
            LLMTextFrame("Hello there. How"),
            SleepFrame(sleep=0.1),
            InterruptionFrame(),
            SleepFrame(sleep=0.1),
            *_turn("Next turn."),
        ],
    )

    interrupted, next_turn = server.context_ids()
    assert [w for w, _ in _words(down) if w in ("stale", "words")] == []
    assert _offsets(_words(down, next_turn)) == {"Next": 0.0, "turn.": pytest.approx(0.05)}


@pytest.mark.asyncio
async def test_dialogue_context_completion_resets_only_its_own_clock(server):
    """A context finishing while another is mid-word must not wipe that word."""

    async def split_second_word(socket: FakeDialogueSocket, message: dict):
        context_ids = server.context_ids()
        if len(context_ids) == 2 and message == {
            "context_id": context_ids[1],
            "close_context": True,
        }:
            first, second = context_ids
            socket.feed(_server_message(first, "Done "))
            socket.feed(_server_message(second, "Kail"))
            socket.feed({"context_id": first, "is_final": True})

    def finish_second_word():
        # The second context plays once the first has completed.
        second = server.context_ids()[1]
        server.sockets[-1].feed(_server_message(second, "ash "))
        server.sockets[-1].feed({"context_id": second, "is_final": True})

    server.answer = split_second_word
    service = _make_service(pause_frame_processing=False)
    second_plays = OnFirstPush(
        lambda f: isinstance(f, TTSStartedFrame) and f.context_id in server.context_ids()[1:],
        finish_second_word,
    )

    down, _ = await run_test(
        service,
        frames_to_send=[TTSSpeakFrame("Done"), TTSSpeakFrame("Kailash"), SleepFrame(sleep=0.3)],
        observers=[second_plays],
    )

    # Kailash is timed by its alignment, so it starts where Done ends.
    assert _offsets(_words(down)) == {"Done": 0.0, "Kailash": pytest.approx(0.05)}


def _alignment(text: str, start_ms: int = 0) -> dict:
    """Alignment for text, one character every 10ms."""
    return {
        "chars": list(text),
        "charStartTimesMs": [start_ms + 10 * i for i in range(len(text))],
        "charDurationsMs": [10] * len(text),
    }


def test_an_audio_tag_is_one_word():
    word_times, partial, _ = calculate_word_times(
        _alignment("10\u00a0000, [short pause] two"), 0.0, audio_tags=True
    )

    assert [word for word, _ in word_times] == ["10\u00a0000,", "[short pause]"]
    assert partial == "two"


def test_an_audio_tag_split_across_chunks_is_one_word():
    first, partial, start = calculate_word_times(_alignment("[clear th"), 0.0, audio_tags=True)
    second, partial, _ = calculate_word_times(
        _alignment("roat] It's"), 0.0, partial, start, audio_tags=True
    )

    assert first == []
    assert [word for word, _ in second] == ["[clear throat]"]
    assert partial == "It's"


@pytest.mark.asyncio
async def test_dialogue_word_timestamps_report_audio_tags_as_words(server):
    """A tag cut across alignment chunks is still one word."""

    async def answer_in_short_chunks(socket: FakeDialogueSocket, message: dict):
        if "inputs" in message:
            text = message["inputs"][0]["text"]
            for i in range(0, len(text), 7):
                socket.feed(_server_message(message["context_id"], text[i : i + 7]))
        elif message.get("close_context"):
            socket.feed({"context_id": message["context_id"], "is_final": True})

    server.answer = answer_in_short_chunks

    down, _ = await run_test(
        _make_dialogue_service(),
        frames_to_send=_turn("<<excited>> Good news [[clears throat]] it's back."),
        pipeline_params=PipelineParams(enable_expressive_conversation=True),
    )

    assert [i["text"] for i in server.inputs()] == [
        "[excited] Good news [clears throat] it's back. "
    ]
    assert _offsets(_words(down)) == {
        "Good": 0.0,
        "news": pytest.approx(0.05),
        "clears throat": pytest.approx(0.10),
        "it's": pytest.approx(0.26),
        "back.": pytest.approx(0.31),
    }


class TestAudioTagExpressionAdapter:
    def test_capabilities(self):
        capabilities = ElevenLabsAudioTagExpressionAdapter().capabilities()
        assert capabilities.allows_free_text_sounds
        assert capabilities.allows_free_text_delivery
        assert capabilities.emphasis
        assert capabilities.pause_range_ms == (100, 3000)

    def test_delivery_names_are_single_words(self):
        # A delivery tag separates its names by spaces.
        capabilities = ElevenLabsAudioTagExpressionAdapter().capabilities()
        assert all(len(term.name.split()) == 1 for term in capabilities.delivery)

    def test_tags_formatted_where_delivery_changes(self):
        adapter = ElevenLabsAudioTagExpressionAdapter()
        assert adapter.format_text("Hi.", ["excited"], None) == "[excited] Hi."
        assert adapter.format_text("Hi.", ["excited"], ["excited"]) == "Hi."
        assert adapter.format_text("Hi.", ["sad", "whispers"], None) == "[sad] [whispers] Hi."

    def test_slow_and_fast_are_written_as_pace_tags(self):
        adapter = ElevenLabsAudioTagExpressionAdapter()
        assert {"slow", "fast"} <= {term.name for term in adapter.capabilities().delivery}
        assert adapter.format_text("Hi.", ["calm", "slow"], None) == "[calm] [slowly] Hi."
        assert adapter.format_text("Hi.", ["fast"], ["calm"]) == "[quickly] Hi."

    def test_return_to_baseline_formats_nothing(self):
        adapter = ElevenLabsAudioTagExpressionAdapter()
        assert adapter.format_text("Hi.", [], ["excited"]) == "Hi."

    def test_emphasis_is_capitalized(self):
        adapter = ElevenLabsAudioTagExpressionAdapter()
        assert adapter.format_text("back up", ["emphasis"], None) == "BACK UP"
        assert adapter.format_text("back up", ["excited", "emphasis"], ["excited"]) == "BACK UP"

    def test_sounds(self):
        assert ElevenLabsAudioTagExpressionAdapter().format_sound("laughs") == " [laughs] "

    def test_pauses_are_short_or_long(self):
        adapter = ElevenLabsAudioTagExpressionAdapter()
        assert adapter.format_pause(500) == " [short pause] "
        assert adapter.format_pause(1500) == " [long pause] "


class _AlignedTTSService(_MockWordTimestampHttpTTSService):
    """Reports the words of what it's sent as ElevenLabs aligns them, audio tags whole."""

    expression_adapter_class = ElevenLabsAudioTagExpressionAdapter

    async def run_tts(self, text: str, context_id: str):
        word_times, partial, start = calculate_word_times(_alignment(text), 0.0, audio_tags=True)
        self._word_times = word_times + ([(partial, start)] if partial else [])
        async for frame in super().run_tts(text, context_id):
            yield frame


@pytest.mark.asyncio
@pytest.mark.parametrize("tag", ["[[inhales deeply]]", "[[clears throat]]", "[[pause 400]]"])
async def test_every_word_around_a_tag_of_several_words_is_reported(tag):
    warnings: list[str] = []
    handler_id = logger.add(lambda message: warnings.append(str(message)), level="WARNING")
    try:
        down, _ = await run_test(
            _AlignedTTSService(),
            frames_to_send=[
                LLMFullResponseStartFrame(),
                LLMTextFrame(f"Here's a story. {tag} Every night, a lighthouse blinked."),
                LLMFullResponseEndFrame(),
            ],
            pipeline_params=PipelineParams(enable_expressive_conversation=True),
        )
    finally:
        logger.remove(handler_id)

    words = [f.text for f in down if isinstance(f, TTSTextFrame) and f.text_type == TextType.WORD]
    assert words == ["Here's", "a", "story.", "Every", "night,", "a", "lighthouse", "blinked."]
    assert not [w for w in warnings if "Dropping word" in w]
