#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for ZoomAIRealtimeLLMService and its session models.

The service runs between two capturing processors, connected to a fake Voice
Agent: the fake records the events the service sends and feeds it server events.
"""

import asyncio
import base64
import json
import re
from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pytest

from pipecat.frames.frames import (
    ErrorFrame,
    Frame,
    FunctionCallInProgressFrame,
    InputAudioRawFrame,
    LLMContextFrame,
    LLMFullResponseEndFrame,
    LLMMessagesAppendFrame,
    LLMMessagesUpdateFrame,
    LLMUpdateSettingsFrame,
    StartFrame,
    TTSAudioRawFrame,
)
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.services.llm_service import FunctionCallParams
from pipecat.services.openai.realtime import events as openai_events
from pipecat.services.openai.realtime.llm import OpenAIRealtimeLLMService
from pipecat.services.zoom_ai.realtime import events
from pipecat.services.zoom_ai.realtime.llm import ZoomAIRealtimeLLMService
from pipecat.utils.asyncio.task_manager import TaskManager
from pipecat.utils.errors import ErrorCategory
from tests.frame_processor_helpers import frame_processor_setup

# The test's own waits keep real time while a test shortens the reconnect backoff.
_sleep = asyncio.sleep

SESSION_CREATED = {"type": "session.created", "session": {"listen": {}, "think": {}, "speak": {}}}
SESSION_UPDATED = {"type": "session.updated", "session": {}}

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


async def _wait_until(predicate, timeout: float = 3.0):
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while not predicate():
        if loop.time() > deadline:
            raise AssertionError("timed out waiting for the condition")
        await _sleep(0.005)


class FakeConnection:
    """One Voice Agent connection: records what the service sends, feeds it server events."""

    def __init__(self):
        self.sent: list[dict[str, Any]] = []
        self.closed = False
        self._incoming: asyncio.Queue[str | None] = asyncio.Queue()
        self._waiting = False

    async def send(self, message: str):
        self.sent.append(json.loads(message))

    async def close(self):
        self.closed = True
        self._incoming.put_nowait(None)

    def __aiter__(self):
        return self._messages()

    async def _messages(self):
        while True:
            self._waiting = True
            message = await self._incoming.get()
            self._waiting = False
            if message is None:
                return
            yield message

    def feed(self, *server_events: dict[str, Any]):
        for event in server_events:
            self._incoming.put_nowait(json.dumps(event))

    def hang_up(self):
        self._incoming.put_nowait(None)

    async def receive(self, *server_events: dict[str, Any]):
        """Feed server events and wait until the service has handled them all."""
        self.feed(*server_events)
        await _wait_until(lambda: self._waiting and self._incoming.empty())

    def of(self, kind: str) -> list[dict[str, Any]]:
        return [event for event in self.sent if event["type"] == kind]

    @property
    def session_updates(self) -> list[dict[str, Any]]:
        return [event["session"] for event in self.of("session.update")]

    @property
    def appended_audio(self) -> list[bytes]:
        return [base64.b64decode(e["audio"]) for e in self.of("input_audio_buffer.append")]


class FakeVoiceAgent:
    """Accepts the service's connections, or refuses them with the exceptions in ``refusals``."""

    def __init__(self):
        self.connections: list[FakeConnection] = []
        self.handshakes: list[dict[str, Any]] = []
        self.refusals: list[Exception] = []

    async def connect(self, **kwargs):
        self.handshakes.append(kwargs)
        if self.refusals:
            raise self.refusals.pop(0)
        connection = FakeConnection()
        self.connections.append(connection)
        return connection

    @property
    def connection(self) -> FakeConnection:
        return self.connections[-1]


@pytest.fixture
def voice_agent(monkeypatch) -> FakeVoiceAgent:
    agent = FakeVoiceAgent()
    monkeypatch.setattr("pipecat.services.zoom_ai.realtime.llm.websocket_connect", agent.connect)
    return agent


class _Capture(FrameProcessor):
    """Records the frames that reach it in one direction, then passes them on."""

    def __init__(self, log: list[Frame], direction: FrameDirection):
        super().__init__(enable_direct_mode=True)
        self._log = log
        self._direction = direction

    async def process_frame(self, frame, direction):
        await super().process_frame(frame, direction)
        if direction == self._direction:
            self._log.append(frame)
        await self.push_frame(frame, direction)


class _Run:
    """A running service and the frames it pushed each way."""

    def __init__(self, service: ZoomAIRealtimeLLMService):
        self.service = service
        self.down: list[Frame] = []
        self.up: list[Frame] = []

    @property
    def errors(self) -> list[ErrorFrame]:
        return [frame for frame in self.up if isinstance(frame, ErrorFrame)]

    @property
    def error_messages(self) -> list[str]:
        """The pushed errors, without the session's tracking id."""
        return [re.sub(r" \(tracking_id=[^)]*\)$", "", e.error) for e in self.errors]

    def of(self, frame_type) -> list:
        return [frame for frame in self.down if isinstance(frame, frame_type)]

    async def send(self, *frames: Frame, direction: FrameDirection = FrameDirection.DOWNSTREAM):
        for frame in frames:
            await self.service.process_frame(frame, direction)


@asynccontextmanager
async def _running(service: ZoomAIRealtimeLLMService, **setup_kwargs):
    """Set the service up (it connects) and start it between two capturing processors."""
    manager = TaskManager()
    run = _Run(service)
    before = _Capture(run.up, FrameDirection.UPSTREAM)
    after = _Capture(run.down, FrameDirection.DOWNSTREAM)
    before.link(service)
    service.link(after)
    processors = [before, service, after]
    # Function calls hand the worker's app resources to their handlers.
    worker = SimpleNamespace(app_resources=None, worker_runner=None)
    for processor in processors:
        await processor.setup(
            frame_processor_setup(manager, pipeline_worker=worker, **setup_kwargs)
        )
    await run.send(StartFrame())
    try:
        yield run
    finally:
        for processor in processors:
            await processor.cleanup()
        for task in list(manager.current_tasks()):
            await manager.cancel_task(task)


def _service(**settings) -> ZoomAIRealtimeLLMService:
    return ZoomAIRealtimeLLMService(
        api_key="test-key",
        settings=ZoomAIRealtimeLLMService.Settings(**settings) if settings else None,
    )


async def _first_session_update(voice_agent: FakeVoiceAgent, service, **setup_kwargs):
    """The session update the service sends once the session is created."""
    async with _running(service, **setup_kwargs):
        await voice_agent.connection.receive(SESSION_CREATED)
        (session,) = voice_agent.connection.session_updates
        return session


async def _later_session_update(voice_agent: FakeVoiceAgent, service, delta=None):
    """The session update a settings change sends once the session is configured."""
    delta = delta or ZoomAIRealtimeLLMService.Settings(system_instruction="Be brief.")
    async with _running(service) as run:
        await voice_agent.connection.receive(SESSION_CREATED, SESSION_UPDATED)
        await run.send(LLMUpdateSettingsFrame(delta=delta))
        first, later = voice_agent.connection.session_updates
        return later


async def _start_a_response(run: _Run, connection: FakeConnection) -> str:
    """Give the service a context and a ready session, so it asks for a reply; its event id."""
    context = LLMContext(messages=[{"role": "user", "content": "Hello."}])
    await run.send(LLMContextFrame(context=context))
    await connection.receive(SESSION_CREATED, SESSION_UPDATED)
    (create,) = connection.of("response.create")
    return create["event_id"]


def _audio_delta(pcm: bytes, item_id: str = "i1") -> dict[str, Any]:
    return {
        "type": "response.output_audio.delta",
        "response_id": "r1",
        "item_id": item_id,
        "output_index": 0,
        "content_index": 0,
        "delta": base64.b64encode(pcm).decode(),
    }


def _agent_audio(run: _Run) -> bytes:
    return b"".join(frame.audio for frame in run.of(TTSAudioRawFrame))


@asynccontextmanager
async def _recorded_backoff():
    """Shorten the reconnect backoff, recording each wait."""
    delays: list[float] = []

    async def _fast_sleep(delay, *args, **kwargs):
        delays.append(delay)
        await _sleep(0)

    with patch("asyncio.sleep", _fast_sleep):
        yield delays


# ---------------------------------------------------------------------------
# Session models
# ---------------------------------------------------------------------------


def test_unset_fields_are_omitted_and_type_is_always_sent():
    update = events.SessionUpdateEvent(
        session=events.SessionProperties(
            listen=events.Listen(transcription=events.Transcription(language="en")),
            speak=events.Speak(voice="jenna"),
        )
    )
    assert update.to_wire() == {
        "type": "session.update",
        "session": {
            "listen": {"transcription": {"language": "en"}},
            "speak": {"voice": "jenna"},
        },
    }


def test_speak_set_to_none_is_sent_as_null():
    session = events.SessionProperties(speak=None)
    assert events.SessionUpdateEvent(session=session).to_wire()["session"] == {"speak": None}


def test_provider_carries_headers_and_metadata():
    provider = events.Provider(
        type="openai",
        model="gpt-5",
        headers={"X-Api-Key": "k"},
        metadata={"context_window": 1000000},
    )
    assert provider.model_dump(exclude_unset=True) == {
        "type": "openai",
        "model": "gpt-5",
        "headers": {"X-Api-Key": "k"},
        "metadata": {"context_window": 1000000},
    }


# ---------------------------------------------------------------------------
# Service configuration and session updates
# ---------------------------------------------------------------------------


def test_defaults():
    service = _service()
    # No ?model= query: the model is in the session.
    assert service.base_url == "wss://api.zoom.us/v2/ws/aiservices/voice-agent/live"
    assert service.settings.model == "gemma-4"


@pytest.mark.asyncio
async def test_session_update_carries_listen_think_and_speak(voice_agent):
    service = _service(
        system_instruction="Be brief.",
        listen=events.Listen(
            transcription=events.Transcription(
                language="en", vocabulary=events.Vocabulary(phrases=["Pipecat"])
            )
        ),
        speak=events.Speak(voice="ariel"),
    )
    session = await _first_session_update(voice_agent, service, audio_in_sample_rate=8000)
    assert session["listen"] == {
        "format": {"type": "pcm16", "rate": 8000},
        "transcription": {"language": "en", "vocabulary": {"phrases": ["Pipecat"]}},
    }
    assert session["think"]["provider"] == {"type": "zoom", "model": "gemma-4"}
    assert session["think"]["instructions"] == "Be brief."
    assert session["speak"] == {"format": {"type": "pcm16", "rate": 16000}, "voice": "ariel"}


@pytest.mark.asyncio
async def test_listen_is_left_out_once_the_session_is_configured(voice_agent):
    service = _service(listen=events.Listen(transcription=events.Transcription(language="en")))
    session = await _later_session_update(voice_agent, service)
    assert "listen" not in session
    assert "think" in session
    assert "speak" not in session  # nothing about speaking changed


@pytest.mark.asyncio
async def test_voice_from_openai_audio_settings_is_used_when_speak_names_none(voice_agent):
    service = _service(
        session_properties=openai_events.SessionProperties(
            audio=openai_events.AudioConfiguration(
                output=openai_events.AudioOutput(voice="tony", speed=0.9)
            )
        )
    )
    session = await _first_session_update(voice_agent, service)
    assert session["speak"]["voice"] == "tony"
    assert "speed" not in session["speak"]  # not a Voice Agent setting


@pytest.mark.asyncio
async def test_text_only_sessions_send_speak_as_null(voice_agent):
    service = _service(
        session_properties=openai_events.SessionProperties(output_modalities=["text"])
    )
    session = await _first_session_update(voice_agent, service)
    assert session["speak"] is None


@pytest.mark.asyncio
async def test_think_carries_tool_choice_token_limit_and_reasoning(voice_agent):
    service = _service(
        session_properties=openai_events.SessionProperties(
            tool_choice="required",
            max_output_tokens=200,
            reasoning=openai_events.Reasoning(effort="low"),
        )
    )
    session = await _first_session_update(voice_agent, service)
    think = session["think"]
    assert think["tool_choice"] == "required"
    assert think["response_token_limit"] == 200
    assert think["reasoning"] == {"effort": "low"}


def test_turn_detection_is_always_the_servers():
    session_properties = openai_events.SessionProperties(
        audio=openai_events.AudioConfiguration(input=openai_events.AudioInput(turn_detection=False))
    )
    openai = OpenAIRealtimeLLMService(
        api_key="test-key",
        settings=OpenAIRealtimeLLMService.Settings(session_properties=session_properties),
    )
    assert openai.service_metadata_frame().user_turn_strategies is None
    # The Voice Agent detects turns whatever the settings say.
    service = _service(session_properties=session_properties)
    assert service.service_metadata_frame().user_turn_strategies is not None


@pytest.mark.asyncio
async def test_a_speak_update_sends_a_session_update(voice_agent):
    delta = ZoomAIRealtimeLLMService.Settings(speak=events.Speak(voice="alex"))
    session = await _later_session_update(voice_agent, _service(), delta)
    assert session["speak"]["voice"] == "alex"


@pytest.mark.asyncio
async def test_audio_waits_for_the_session_to_be_configured(voice_agent):
    async with _running(_service()) as run:
        connection = voice_agent.connection
        frame = InputAudioRawFrame(audio=b"\x01\x00" * 160, sample_rate=16000, num_channels=1)
        await run.send(frame)
        await connection.receive(SESSION_CREATED)
        assert connection.appended_audio == []  # held until the session is ready
        await connection.receive(SESSION_UPDATED)
        assert connection.appended_audio == [frame.audio]
        await run.send(frame)
        assert connection.appended_audio == [frame.audio, frame.audio]


@pytest.mark.asyncio
async def test_held_audio_is_sent_once_the_session_is_ready(voice_agent):
    async with _running(_service()) as run:
        connection = voice_agent.connection
        for n in range(5):  # five seconds while connecting; only the latest three are kept
            await run.send(
                InputAudioRawFrame(audio=bytes([n, 0]) * 16000, sample_rate=16000, num_channels=1)
            )
        await connection.receive(SESSION_CREATED, SESSION_UPDATED)
        held = b"".join(connection.appended_audio)
        assert held == bytes([2, 0]) * 16000 + bytes([3, 0]) * 16000 + bytes([4, 0]) * 16000


@pytest.mark.asyncio
async def test_input_audio_is_resampled_and_sent_in_small_messages(voice_agent):
    async with _running(_service()) as run:
        connection = voice_agent.connection
        await connection.receive(SESSION_CREATED, SESSION_UPDATED)
        one_second_48k = b"\x01\x00" * 48000
        await run.send(InputAudioRawFrame(audio=one_second_48k, sample_rate=48000, num_channels=1))
        appends = connection.of("input_audio_buffer.append")
        assert len(appends) > 1
        assert all(len(json.dumps(e)) < 32 * 1024 for e in appends)
        assert sum(len(c) for c in connection.appended_audio) == pytest.approx(32000, rel=0.1)


# ---------------------------------------------------------------------------
# Server events
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_item_created_is_delivered_as_item_added(voice_agent):
    service = _service()
    items: list[str] = []

    @service.event_handler("on_conversation_item_created")
    async def on_item(service, item_id, item):
        items.append(item_id)

    async with _running(service):
        await voice_agent.connection.receive(
            {
                "type": "conversation.item.created",
                "event_id": "e1",
                "item": {"id": "i1", "type": "message", "role": "user", "content": []},
            }
        )
        await _wait_until(lambda: items == ["i1"])


@pytest.mark.asyncio
async def test_response_events_get_the_fields_the_event_models_require(voice_agent):
    async with _running(_service()) as run:
        await voice_agent.connection.receive(
            {
                "type": "response.created",
                "response": {
                    "id": "r1",
                    "status": "in_progress",
                    # the Voice Agent's audio settings, not the OpenAI shape
                    "audio": {"output": {"format": {"type": "audio/pcm", "rate": 16000}}},
                },
            },
            {
                "type": "response.done",
                "response": {
                    "id": "r1",
                    "status": "cancelled",
                    "usage": {"input_tokens": 3, "output_tokens": 0, "total_tokens": 3},
                },
            },
            {"type": "response.done", "response": {"id": "r2", "status": "failed"}},
        )
        assert len(run.of(LLMFullResponseEndFrame)) == 2
        assert run.error_messages == ["Zoom Voice Agent response failed"]


@pytest.mark.asyncio
async def test_unknown_events_are_ignored(voice_agent):
    async with _running(_service()) as run:
        connection = voice_agent.connection
        await connection.receive({"type": "input_audio_buffer.timeout_triggered"}, SESSION_CREATED)
        assert len(connection.session_updates) == 1
        assert run.errors == []


@pytest.mark.asyncio
async def test_non_fatal_errors_are_reported_without_ending_the_session(voice_agent):
    async with _running(_service()) as run:
        connection = voice_agent.connection
        await connection.receive(
            SESSION_CREATED,
            SESSION_UPDATED,
            {"type": "error", "error": {"type": "invalid_request_error", "message": "bad voice"}},
        )
        assert run.error_messages == ["Zoom Voice Agent error: bad voice"]
        assert run.service.is_usable
        connection.feed(
            {"type": "error", "error": {"code": "idle_timeout", "message": "idle", "fatal": True}}
        )
        await _wait_until(lambda: len(run.errors) == 2)
        assert run.error_messages[-1] == "Zoom Voice Agent session ended: idle"
        assert not run.service.is_usable
        assert len(voice_agent.connections) == 1


@pytest.mark.asyncio
async def test_expected_errors_are_not_pushed_as_error_frames(voice_agent):
    async with _running(_service()) as run:
        await voice_agent.connection.receive(
            *(
                {"type": "error", "error": {"type": "server_error", "message": message}}
                for message in (
                    "No active response to cancel",
                    "Conversation already has an active response in progress",
                    "speech synthesis failed",
                )
            )
        )
        assert run.error_messages == ["Zoom Voice Agent error: speech synthesis failed"]


@pytest.mark.asyncio
async def test_agent_audio_at_another_rate_is_resampled_to_24khz(voice_agent):
    pcm_16k = b"\x10\x00" * 1600  # 100 ms at 16 kHz
    async with _running(_service()) as run:
        await voice_agent.connection.receive(
            {"type": "session.updated", "session": {"speak": {"format": {"rate": 16000}}}},
            *[_audio_delta(pcm_16k)] * 5,
        )
        assert {frame.sample_rate for frame in run.of(TTSAudioRawFrame)} == {24000}
        assert len(_agent_audio(run)) == pytest.approx(len(pcm_16k) * 5 * 1.5, rel=0.1)


@pytest.mark.asyncio
async def test_audio_deltas_that_end_mid_sample_are_joined(voice_agent):
    pcm = b"\x10\x00" * 8001  # 500 ms at 16 kHz, split below mid-sample
    async with _running(_service()) as run:
        await voice_agent.connection.receive(
            {"type": "session.updated", "session": {"speak": {"format": {"rate": 16000}}}},
            _audio_delta(pcm[:5001]),
            _audio_delta(pcm[5001:]),
        )
        chunks = [frame.audio for frame in run.of(TTSAudioRawFrame)]
        assert all(len(c) % 2 == 0 for c in chunks)
        assert sum(len(c) for c in chunks) == pytest.approx(len(pcm) * 1.5, rel=0.1)


@pytest.mark.asyncio
async def test_16khz_agent_audio_is_resampled_by_default(voice_agent):
    # Without a session.updated naming the rate, agent audio is taken as 16 kHz.
    pcm = b"\x01\x00" * 1600  # 100 ms at 16 kHz
    async with _running(_service()) as run:
        await voice_agent.connection.receive(
            {"type": "response.created", "response": {"id": "r1", "status": "in_progress"}},
            _audio_delta(pcm),
        )
        assert len(_agent_audio(run)) > len(pcm)  # upsampled towards 24 kHz


@pytest.mark.asyncio
async def test_bursty_16khz_audio_is_resampled_without_losing_any(voice_agent, monkeypatch):
    """Deltas arrive in bursts with gaps over 0.2 s; none of the audio may be dropped."""
    import numpy as np

    import pipecat.audio.resamplers.sinc_stream_resampler as sinc_stream
    from pipecat.audio.utils import create_stream_resampler

    clock = {"t": 0.0}
    monkeypatch.setattr(sinc_stream.time, "time", lambda: clock["t"])
    tone = (np.sin(np.arange(16000 * 2) * 2 * np.pi * 220 / 16000) * 8000).astype(np.int16)
    pcm = tone.tobytes()
    cuts = [0, *range(4001, len(pcm), 4000), len(pcm)]  # ~125 ms each, cut mid-sample
    chunks = [pcm[a:b] for a, b in zip(cuts, cuts[1:])]

    ids = {"response_id": "r", "item_id": "i", "output_index": 0, "content_index": 0}
    messages = [
        {"type": "session.updated", "session": {"speak": {"format": {"rate": 16000}}}},
        {"type": "response.created", "response": {"id": "r"}},
        *(_audio_delta(c, item_id="i") for c in chunks),
        {"type": "response.output_audio.done", **ids},
    ]
    async with _running(_service()) as run:
        for index, message in enumerate(messages):
            clock["t"] = index * 0.35  # a 350 ms gap before every message
            await voice_agent.connection.receive(message)
        audio = _agent_audio(run)

    # The whole tone resampled in one go, its tail flushed.
    resampler = create_stream_resampler(clear_after_secs=None)
    whole = await resampler.resample(pcm, 16000, 24000) + await resampler.flush()
    want = np.frombuffer(whole, dtype=np.int16)
    got = np.frombuffer(audio, dtype=np.int16)
    assert len(got) == len(want)  # nothing dropped at the gaps, the tail flushed at the end
    assert np.abs(got.astype(int) - want.astype(int)).max() <= 1


@pytest.mark.asyncio
async def test_events_reach_the_openai_realtime_handlers(voice_agent):
    service = _service()
    items: list[str] = []

    @service.event_handler("on_conversation_item_created")
    async def on_item(service, item_id, item):
        items.append(item_id)

    async with _running(service) as run:
        connection = voice_agent.connection
        await connection.receive(
            SESSION_CREATED,
            {"type": "error", "error": {"message": "rejected"}},
            {
                "type": "conversation.item.created",
                "item": {"id": "i1", "type": "message", "role": "user", "content": []},
            },
        )
        assert len(connection.session_updates) == 1
        assert run.error_messages == ["Zoom Voice Agent error: rejected"]
        await _wait_until(lambda: items == ["i1"])


@pytest.mark.asyncio
async def test_enveloped_events_are_unwrapped(voice_agent):
    async with _running(_service()):
        connection = voice_agent.connection
        await connection.receive({"type": "session.created", "payload": SESSION_CREATED})
        assert len(connection.session_updates) == 1


# ---------------------------------------------------------------------------
# Function calls
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_tool_result_is_created_right_after_its_call(voice_agent):
    service = _service()

    async def f(params: FunctionCallParams):
        await params.result_callback({"ok": True})

    service.register_function("f", f)
    async with _running(service) as run:
        connection = voice_agent.connection
        context = LLMContext()
        await run.send(LLMContextFrame(context=context))
        await connection.receive(
            SESSION_CREATED,
            SESSION_UPDATED,
            {
                "type": "conversation.item.created",
                "previous_item_id": "user_1",
                "item": {
                    "id": "fc_1",
                    "type": "function_call",
                    "call_id": "call_1",
                    "name": "f",
                    "arguments": "{}",
                },
            },
            {
                "type": "response.function_call_arguments.done",
                "response_id": "r1",
                "item_id": "fc_1",
                "output_index": 0,
                "call_id": "call_1",
                "arguments": "{}",
            },
        )
        await _wait_until(lambda: connection.of("conversation.item.create"))
        (event,) = connection.of("conversation.item.create")
        assert event["previous_item_id"] == "fc_1"
        assert event["item"]["type"] == "function_call_output"
        assert event["item"]["call_id"] == "call_1"
        assert json.loads(event["item"]["output"]) == {"ok": True}

        # The output is one of the call's items, so an edit that removes the call deletes it too.
        context.add_messages(
            [
                {
                    "role": "assistant",
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {"name": "f", "arguments": "{}"},
                        }
                    ],
                },
                {"role": "tool", "tool_call_id": "call_1", "content": '{"ok": true}'},
            ]
        )
        await run.send(LLMMessagesUpdateFrame(messages=[]))
        deleted = [e["item_id"] for e in connection.of("conversation.item.delete")]
        assert deleted == ["fc_1", event["item"]["id"]]


@pytest.mark.asyncio
async def test_a_call_with_empty_arguments_still_runs(voice_agent):
    service = _service()
    calls: list[dict[str, Any]] = []

    async def get_time(params: FunctionCallParams):
        calls.append(dict(params.arguments))
        await params.result_callback("noon")

    service.register_function("get_time", get_time)
    async with _running(service) as run:
        await run.send(LLMContextFrame(context=LLMContext()))
        await voice_agent.connection.receive(
            {
                "type": "conversation.item.created",
                "item": {
                    "id": "fc_1",
                    "type": "function_call",
                    "call_id": "call_1",
                    "name": "get_time",
                    "arguments": "",
                },
            },
            {
                "type": "response.function_call_arguments.done",
                "response_id": "r1",
                "item_id": "fc_1",
                "output_index": 0,
                "call_id": "call_1",
                "arguments": "",
            },
        )
        await _wait_until(lambda: calls == [{}])
        (in_progress,) = run.of(FunctionCallInProgressFrame)
        assert in_progress.function_name == "get_time"


# ---------------------------------------------------------------------------
# Responses and errors
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_rejected_response_create_does_not_leave_a_response_active(voice_agent):
    async with _running(_service()) as run:
        connection = voice_agent.connection
        event_id = await _start_a_response(run, connection)
        # no response object: the Voice Agent refuses one
        assert connection.of("response.create") == [
            {"type": "response.create", "event_id": event_id}
        ]
        await connection.receive(
            {
                "type": "error",
                "error": {
                    "type": "invalid_request_error",
                    "message": "bad tools",
                    "event_id": event_id,
                },
            }
        )
        assert run.error_messages == ["Zoom Voice Agent error: bad tools"]
        assert len(run.of(LLMFullResponseEndFrame)) == 1

        # No response is running, so the next one is asked for right away.
        await run.send(LLMMessagesAppendFrame(messages=[{"role": "user", "content": "Again."}]))
        await run.send(LLMContextFrame(context=LLMContext()), direction=FrameDirection.UPSTREAM)
        assert len(connection.of("response.create")) == 2


@pytest.mark.asyncio
async def test_a_response_create_refused_for_a_running_response_keeps_it_active(voice_agent):
    async with _running(_service()) as run:
        connection = voice_agent.connection
        event_id = await _start_a_response(run, connection)
        await connection.receive(
            {
                "type": "error",
                "error": {
                    "message": "Conversation already has an active response",
                    "event_id": event_id,
                },
            }
        )
        assert run.errors == []
        assert run.of(LLMFullResponseEndFrame) == []  # that response's response.done ends it

        # Something new to answer arrives; the reply is asked for again once that one is done.
        await run.send(LLMMessagesAppendFrame(messages=[{"role": "user", "content": "Again."}]))
        assert len(connection.of("response.create")) == 1
        await connection.receive(
            {"type": "response.done", "response": {"id": "r1", "status": "completed"}}
        )
        assert len(connection.of("response.create")) == 2


@pytest.mark.parametrize(
    "error_event",
    [
        lambda event_id: {"type": "error", "event_id": event_id, "error": {"message": "x"}},
        lambda event_id: {"type": "error", "error": {"message": "x", "event_id": event_id}},
    ],
    ids=["in-the-event", "in-the-error"],
)
@pytest.mark.asyncio
async def test_an_error_names_its_client_event_in_the_error_or_the_event(voice_agent, error_event):
    async with _running(_service()) as run:
        connection = voice_agent.connection
        event_id = await _start_a_response(run, connection)
        await connection.receive(error_event(event_id))
        # Taken as the refusal of that response.create: the response is over.
        assert len(run.of(LLMFullResponseEndFrame)) == 1
        assert run.error_messages == ["Zoom Voice Agent error: x"]


@pytest.mark.asyncio
async def test_an_uncorrelated_refusal_of_a_response_is_recognized(voice_agent):
    # The dev server's errors don't name the client event they answer.
    async with _running(_service()) as run:
        connection = voice_agent.connection
        await _start_a_response(run, connection)
        await connection.receive(
            {
                "type": "error",
                "error": {
                    "message": "invalid client event: response.output_modalities.0: bad",
                    "event_id": "event_x",
                },
            }
        )
        assert len(run.of(LLMFullResponseEndFrame)) == 1


@pytest.mark.asyncio
async def test_a_failed_item_retrieve_is_passed_on(voice_agent):
    async with _running(_service()) as run:
        connection = voice_agent.connection
        retrieve = asyncio.create_task(run.service.retrieve_conversation_item("item_1"))
        await _wait_until(lambda: connection.of("conversation.item.retrieve"))
        await connection.receive(
            {"type": "error", "error": {"message": "no such item", "event_id": "rci_item_1"}}
        )
        with pytest.raises(Exception, match="no such item"):
            await asyncio.wait_for(retrieve, timeout=3.0)
        assert run.errors == []


@pytest.mark.asyncio
async def test_rejected_session_settings_are_a_permanent_invalid_request(voice_agent):
    message = "invalid client event: session.audio.output.voice: Input should be 'alex'"
    service = _service(speak=events.Speak(voice="nosuchvoice"))
    async with _recorded_backoff() as delays, _running(service) as run:
        connection = voice_agent.connection
        connection.feed(
            SESSION_CREATED,  # the first update of the connection
            {"type": "error", "error": {"type": "invalid_request_error", "message": message}},
        )
        await _wait_until(lambda: connection.closed)
        assert run.error_messages == [f"Zoom Voice Agent rejected the session settings: {message}"]
        assert run.errors[-1].category == ErrorCategory.INVALID_REQUEST
        assert not run.service.is_usable

    # The same settings would be refused again: no wait to reconnect, and no
    # new session, by the time the service has stopped.
    assert delays == []
    assert len(voice_agent.handshakes) == 1


@pytest.mark.asyncio
async def test_a_rejected_update_leaves_a_configured_session_running(voice_agent):
    message = "invalid client event: session.audio.output.voice: Input should be 'alex'"
    async with _running(_service()) as run:
        connection = voice_agent.connection
        await connection.receive(
            SESSION_CREATED,
            SESSION_UPDATED,
            {"type": "error", "error": {"type": "invalid_request_error", "message": message}},
        )
        assert run.error_messages == [f"Zoom Voice Agent error: {message}"]
        assert run.errors[-1].category == ErrorCategory.UNKNOWN
        assert run.service.is_usable
        assert not connection.closed


@pytest.mark.asyncio
async def test_later_updates_leave_out_the_model_and_audio_formats(voice_agent):
    # Only think and speak's voice and speed may change once the session is configured.
    session = await _later_session_update(voice_agent, _service(speak=events.Speak(voice="jenna")))
    assert "provider" not in session["think"]
    assert session["speak"] == {"voice": "jenna"}


def test_listen_and_speak_settings_can_be_dicts():
    service = _service(
        listen={"transcription": {"language": "en", "vocabulary": {"phrases": ["Zoom"]}}},
        speak={"voice": "jenna"},
    )
    settings = service.settings
    assert isinstance(settings, ZoomAIRealtimeLLMService.Settings)
    assert isinstance(settings.listen, events.Listen)
    assert settings.listen.transcription
    assert settings.listen.transcription.vocabulary
    assert settings.listen.transcription.vocabulary.phrases == ["Zoom"]
    assert isinstance(settings.speak, events.Speak)


@pytest.mark.asyncio
async def test_later_updates_leave_out_a_speak_format_and_text_only_speak(voice_agent):
    service = _service(speak=events.Speak(voice="jenna", format=events.AudioFormat(rate=16000)))
    session = await _later_session_update(voice_agent, service)
    assert session["speak"] == {"voice": "jenna"}
    text_only = _service(
        session_properties=openai_events.SessionProperties(output_modalities=["text"])
    )
    session = await _later_session_update(voice_agent, text_only)
    assert "speak" not in session


# ---------------------------------------------------------------------------
# Session ends and reconnects
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_terminal_error_ends_the_session_with_one_error(voice_agent):
    async with _running(_service()) as run:
        voice_agent.connection.feed(
            {"type": "error", "error": {"code": "session_expired", "fatal": True}}
        )
        await _wait_until(lambda: run.errors)
        assert run.error_messages == ["Zoom Voice Agent session ended: session_expired"]
        assert voice_agent.connection.closed
        assert len(voice_agent.handshakes) == 1


@pytest.mark.asyncio
async def test_a_retryable_end_reconnects_and_restores_the_conversation(voice_agent):
    async with _recorded_backoff(), _running(_service()) as run:
        first = voice_agent.connection
        context = LLMContext(messages=[{"role": "user", "content": "My mug broke."}])
        await run.send(LLMContextFrame(context=context))
        await first.receive(SESSION_CREATED, SESSION_UPDATED)
        assert len(first.of("response.create")) == 1
        first.feed(
            {"type": "error", "error": {"code": "idle_timeout", "fatal": True, "retryable": True}}
        )
        await _wait_until(lambda: len(voice_agent.connections) == 2)
        assert run.errors == []
        # The reply the session ended in is over.
        assert len(run.of(LLMFullResponseEndFrame)) == 1

        # In the new session, the conversation so far is created again, and the
        # reply the session ended in is asked for again.
        second = voice_agent.connection
        await second.receive(SESSION_CREATED, SESSION_UPDATED)
        items = [e["item"] for e in second.of("conversation.item.create")]
        assert [(i["role"], i["content"][0]["text"]) for i in items] == [("user", "My mug broke.")]
        assert "listen" in second.session_updates[0]
        assert len(second.of("response.create")) == 1


@pytest.mark.asyncio
async def test_a_session_ending_between_replies_restores_the_conversation_only(voice_agent):
    async with _recorded_backoff(), _running(_service()) as run:
        first = voice_agent.connection
        context = LLMContext(messages=[{"role": "user", "content": "My mug broke."}])
        await run.send(LLMContextFrame(context=context))
        await first.receive(
            SESSION_CREATED,
            SESSION_UPDATED,
            {"type": "response.done", "response": {"id": "r1", "status": "completed"}},
        )
        first.hang_up()
        await _wait_until(lambda: len(voice_agent.connections) == 2)

        second = voice_agent.connection
        await second.receive(SESSION_CREATED, SESSION_UPDATED)
        items = [e["item"] for e in second.of("conversation.item.create")]
        assert [(i["role"], i["content"][0]["text"]) for i in items] == [("user", "My mug broke.")]
        assert second.of("response.create") == []  # no reply was cut short
        assert run.errors == []


@pytest.mark.asyncio
async def test_a_restored_conversation_has_a_message_the_context_has_yet_to_record(voice_agent):
    async with _recorded_backoff(), _running(_service()) as run:
        first = voice_agent.connection
        context = LLMContext(messages=[{"role": "user", "content": "My mug broke."}])
        await run.send(LLMContextFrame(context=context))
        await first.receive(
            SESSION_CREATED,
            SESSION_UPDATED,
            {"type": "response.done", "response": {"id": "r1", "status": "completed"}},
        )
        # The session ends before the assistant aggregator records the appended message.
        await run.send(
            LLMMessagesAppendFrame(
                messages=[{"role": "developer", "content": "The order has shipped."}]
            )
        )
        first.hang_up()
        await _wait_until(lambda: len(voice_agent.connections) == 2)

        second = voice_agent.connection
        await second.receive(SESSION_CREATED, SESSION_UPDATED)
        items = [e["item"] for e in second.of("conversation.item.create")]
        assert [i["content"][0]["text"] for i in items] == [
            "My mug broke.",
            "The order has shipped.",
        ]


@pytest.mark.asyncio
async def test_an_update_deletes_the_item_of_a_restored_message_it_removes(voice_agent):
    async with _recorded_backoff(), _running(_service()) as run:
        first = voice_agent.connection
        context = LLMContext(messages=[{"role": "user", "content": "My mug broke."}])
        await run.send(LLMContextFrame(context=context))
        await first.receive(
            SESSION_CREATED,
            SESSION_UPDATED,
            {"type": "response.done", "response": {"id": "r1", "status": "completed"}},
        )
        first.hang_up()
        await _wait_until(lambda: len(voice_agent.connections) == 2)

        second = voice_agent.connection
        await second.receive(SESSION_CREATED, SESSION_UPDATED)
        (restored,) = second.of("conversation.item.create")

        await run.send(LLMMessagesUpdateFrame(messages=[]))

        (deleted,) = second.of("conversation.item.delete")
        assert deleted["item_id"] == restored["item"]["id"]


@pytest.mark.asyncio
async def test_reconnecting_gives_up_with_a_permanent_error(voice_agent):
    async with _recorded_backoff() as delays, _running(_service()) as run:
        voice_agent.refusals = [ConnectionRefusedError("refused") for _ in range(3)]
        voice_agent.connection.hang_up()
        await _wait_until(lambda: any("session ended" in m for m in run.error_messages))
        assert len(voice_agent.handshakes) == 4
        assert run.error_messages[-1] == (
            "Zoom Voice Agent session ended: connection closed; reconnecting failed"
        )
        assert not run.service.is_usable
        assert delays == [0.5, 1.0, 2.0]


@pytest.mark.asyncio
async def test_a_completed_reply_restarts_the_reconnect_count(voice_agent):
    async with _recorded_backoff() as delays, _running(_service()) as run:
        # The first session ends; the first reconnect attempt fails and the second works.
        voice_agent.refusals = [ConnectionRefusedError("refused")]
        voice_agent.connection.hang_up()
        await _wait_until(lambda: len(voice_agent.connections) == 2)

        # A reply completes in the new session, which then ends too: all three
        # attempts are available again, and the third works.
        await voice_agent.connection.receive(
            {"type": "response.done", "response": {"id": "r", "status": "completed"}}
        )
        voice_agent.refusals = [ConnectionRefusedError("refused") for _ in range(2)]
        voice_agent.connection.hang_up()
        await _wait_until(lambda: len(voice_agent.connections) == 3)
        assert not any("session ended" in m for m in run.error_messages)
        assert delays == [0.5, 1.0, 0.5, 1.0, 2.0]


@pytest.mark.asyncio
async def test_a_rejected_provider_key_ends_the_session_without_reconnecting(voice_agent):
    async with _running(_service()) as run:
        voice_agent.connection.feed(
            {
                "type": "error",
                "error": {
                    "type": "invalid_connection_credentials",
                    "message": "Provider rejected the BYOK credentials at setup",
                },
            }
        )
        await _wait_until(lambda: run.errors)
        assert run.error_messages == [
            "Zoom Voice Agent session ended: Provider rejected the BYOK credentials at setup"
        ]
        assert run.errors[-1].category == ErrorCategory.AUTHENTICATION
        assert len(voice_agent.handshakes) == 1


# ---------------------------------------------------------------------------
# Pass-through settings and the connection
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_extra_is_merged_into_the_session_update(voice_agent):
    service = _service(
        extra={
            "think": {
                "provider": {"type": "openai", "model": "gpt-5", "headers": {"X-Api-Key": "k"}}
            },
            "listen": {"transcription": {"language": "en"}},
        }
    )
    session = await _first_session_update(voice_agent, service)
    assert session["think"]["provider"] == {
        "type": "openai",
        "model": "gpt-5",
        "headers": {"X-Api-Key": "k"},
    }
    assert session["listen"]["transcription"] == {"language": "en"}
    assert session["listen"]["format"] == {"type": "pcm16", "rate": 16000}


@pytest.mark.asyncio
async def test_extra_listen_fields_are_left_out_once_the_session_is_configured(voice_agent):
    service = _service(extra={"listen": {"transcription": {"language": "en"}}})
    session = await _later_session_update(voice_agent, service)
    assert "listen" not in session


@pytest.mark.asyncio
async def test_your_own_provider_is_sent_with_the_model_in_the_first_update_only(voice_agent):
    service = _service(
        model="gpt-4.1-mini",
        provider=events.Provider(type="openai", headers={"X-Api-Key": "k"}),
    )
    async with _running(service) as run:
        connection = voice_agent.connection
        await connection.receive(SESSION_CREATED, SESSION_UPDATED)
        await run.send(
            LLMUpdateSettingsFrame(
                delta=ZoomAIRealtimeLLMService.Settings(system_instruction="Be brief.")
            )
        )
        first, later = connection.session_updates
    assert first["think"]["provider"] == {
        "type": "openai",
        "model": "gpt-4.1-mini",
        "headers": {"X-Api-Key": "k"},
    }
    assert "provider" not in later["think"]


@pytest.mark.asyncio
async def test_a_providers_own_model_is_kept_and_a_dict_is_accepted(voice_agent):
    service = _service(
        provider={"type": "anthropic", "model": "claude-x", "headers": {"X-Api-Key": "k"}}
    )
    session = await _first_session_update(voice_agent, service)
    assert session["think"]["provider"] == {
        "type": "anthropic",
        "model": "claude-x",
        "headers": {"X-Api-Key": "k"},
    }


def test_provider_keys_are_left_out_of_reprs():
    provider = events.Provider(type="openai", headers={"X-Api-Key": "secret-key"})
    assert "secret-key" not in repr(provider)
    assert "secret-key" not in repr(ZoomAIRealtimeLLMService.Settings(provider=provider))


@pytest.mark.asyncio
async def test_connect_sends_auth_tracking_id_and_subprotocol(voice_agent):
    async with _running(_service()):
        (handshake,) = voice_agent.handshakes
    assert handshake["uri"] == "wss://api.zoom.us/v2/ws/aiservices/voice-agent/live"
    assert handshake["subprotocols"] == ["voice-agent.zoom.v2"]
    headers = handshake["additional_headers"]
    assert headers["Authorization"] == "Bearer test-key"
    assert headers["x-zm-trackingid"].startswith("zoom_ai_community_pipecat_")
    assert headers["User-Agent"].startswith("pipecat/")


@pytest.mark.asyncio
async def test_a_refused_handshake_reports_zooms_reason(voice_agent):
    from websockets.datastructures import Headers
    from websockets.exceptions import InvalidStatus
    from websockets.http11 import Response

    voice_agent.refusals = [
        InvalidStatus(Response(401, "Unauthorized", Headers(), b'{"message":"Invalid key"}'))
    ]
    async with _running(_service()) as run:
        assert run.error_messages == ["Zoom refused the connection (HTTP 401): Invalid key"]
        assert re.fullmatch(
            r".* \(tracking_id=zoom_ai_community_pipecat_[0-9a-f-]{36}\)", run.errors[0].error
        )
        assert voice_agent.connections == []
