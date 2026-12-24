#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Unit tests for OpenAILiveLLMService: session configuration, event → frame
mapping, and the delegation paths.

The service runs against a fake Live API WebSocket: the tests feed it server
events and check the client events it sends back and the frames it pushes to
the processors on either side of it. Client delegation runs against a fake
backend worker under a real ``WorkerRunner``.
"""

import asyncio
import base64
import json
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pytest

from pipecat.adapters.llm.schemas.function_schema import FunctionSchema
from pipecat.adapters.llm.schemas.tools_schema import ToolsSchema
from pipecat.bus.messages import BusJobRequestMessage
from pipecat.frames.frames import (
    EndFrame,
    ErrorFrame,
    ExternalFunctionCallInProgressFrame,
    Frame,
    FunctionCallCancelFrame,
    FunctionCallResultFrame,
    FunctionCallResultProperties,
    InputAudioRawFrame,
    InterimTranscriptionFrame,
    LLMContextFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMServiceKind,
    LLMSetToolsFrame,
    LLMTextFrame,
    LLMUpdateSettingsFrame,
    MetricsFrame,
    ProposedUserStartedSpeakingFrame,
    ProposedUserStoppedSpeakingFrame,
    SpeechOutputAudioRawFrame,
    StartFrame,
    TranscriptionFrame,
    TTSStartedFrame,
    TTSStoppedFrame,
    TTSTextFrame,
    UserMuteStartedFrame,
    UserMuteStoppedFrame,
)
from pipecat.metrics.metrics import LLMUsageMetricsData
from pipecat.pipeline.job_context import JobStatus
from pipecat.pipeline.job_decorator import job
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.frame_processor import FrameCallback, FrameDirection, FrameProcessor
from pipecat.services.llm_service import FunctionCallParams
from pipecat.services.openai.live import events
from pipecat.services.openai.live import llm as live_llm
from pipecat.services.openai.live.llm import OpenAILiveLLMService
from pipecat.services.openai.responses.llm import OpenAIResponsesLLMService
from pipecat.utils.asyncio.task_manager import TaskManager
from pipecat.workers.base_worker import BaseWorker
from pipecat.workers.llm import BackendOutput
from pipecat.workers.llm.backend_llm_worker import (
    ATTACH_JOB_NAME,
    ERROR_UPDATE_TYPE,
    IDLE_UPDATE_TYPE,
    MESSAGE_JOB_NAME,
    BackendError,
    BackendIdle,
    BackendToolCall,
)
from pipecat.workers.runner import WorkerRunner
from tests.frame_processor_helpers import frame_processor_setup

#: Turn gap short enough to keep tests quick, long enough to survive scheduling.
TEST_TURN_GAP_SECS = 0.05


@pytest.fixture(autouse=True)
def short_turn_gap(monkeypatch):
    """Services built in these tests close a quiet turn after ``TEST_TURN_GAP_SECS``."""
    monkeypatch.setattr(live_llm, "TURN_GAP_SECS", TEST_TURN_GAP_SECS)


# ---------------------------------------------------------------------------
# Fixtures / helpers
# ---------------------------------------------------------------------------


def _weather_tool() -> FunctionSchema:
    return FunctionSchema(
        name="get_weather",
        description="Get the weather.",
        properties={"location": {"type": "string"}},
        required=["location"],
    )


def _responses_delegation(**settings) -> live_llm.ResponsesDelegation:
    return OpenAILiveLLMService.ResponsesDelegation(
        settings=OpenAIResponsesLLMService.Settings(model="gpt-5.4-mini", **settings)
    )


def _make_service(*, delegation=None, settings=None, **kwargs) -> OpenAILiveLLMService:
    return OpenAILiveLLMService(
        api_key="test-key", settings=settings, delegation=delegation, **kwargs
    )


async def _let_turns_close() -> None:
    """Wait out the turn gap, so any open turn is closed by its timer."""
    await asyncio.sleep(TEST_TURN_GAP_SECS * 3)


async def _until(condition: Callable[[], Any], timeout: float = 5.0) -> None:
    """Wait until ``condition()`` holds."""
    async with asyncio.timeout(timeout):
        while not condition():
            await asyncio.sleep(0.005)


class FakeLiveSocket:
    """Stands in for the Live API WebSocket and records what is sent on it.

    ``feed()`` returns once the service has handled the events and is waiting
    for the next one.
    """

    def __init__(self, *, close_error: Exception | None = None):
        self.sent: list[dict[str, Any]] = []
        self.closed = False
        self._close_error = close_error
        self._messages: asyncio.Queue[str | None] = asyncio.Queue()
        self._idle = asyncio.Event()

    def of_type(self, event_type: str) -> list[dict[str, Any]]:
        return [e for e in self.sent if e["type"] == event_type]

    def put(self, event: dict[str, Any] | str):
        """Hand the service an event without waiting for it to be handled."""
        self._idle.clear()
        self._messages.put_nowait(event if isinstance(event, str) else json.dumps(event))

    async def feed(self, *events: dict[str, Any] | str):
        """Hand the service each event and wait until it has handled it."""
        for event in events:
            self.put(event)
            await self.wait_idle()

    async def wait_idle(self):
        """Wait until the service is waiting for an event."""
        await asyncio.wait_for(self._idle.wait(), timeout=5)

    async def send(self, message: str):
        self.sent.append(json.loads(message))

    async def close(self):
        if self._close_error is not None:
            error, self._close_error = self._close_error, None
            raise error
        self.closed = True
        self._messages.put_nowait(None)

    def __aiter__(self):
        return self

    async def __anext__(self) -> str:
        if self._messages.empty():
            self._idle.set()
        message = await self._messages.get()
        if message is None:
            raise StopAsyncIteration
        return message


class FrameRecorder(FrameProcessor):
    """Sits next to the service and records the frames it pushes this way.

    ``hold`` names a frame type whose first arrival is held until ``release``
    is set, with ``held`` set meanwhile.
    """

    def __init__(self, frames: list[tuple[Frame, FrameDirection]]):
        super().__init__()
        self.frames = frames
        self.hold: type[Frame] | None = None
        self.held = asyncio.Event()
        self.release = asyncio.Event()

    async def queue_frame(
        self,
        frame: Frame,
        direction: FrameDirection = FrameDirection.DOWNSTREAM,
        callback: FrameCallback | None = None,
    ):
        self.frames.append((frame, direction))
        if self.hold is not None and isinstance(frame, self.hold):
            self.hold = None
            self.held.set()
            await self.release.wait()


class LiveHarness:
    """A service connected to fake sockets, with recorders on either side of it."""

    def __init__(self, service: OpenAILiveLLMService, *, close_error: Exception | None = None):
        self.service = service
        self.sockets: list[FakeLiveSocket] = []
        self.frames: list[tuple[Frame, FrameDirection]] = []
        self.context: LLMContext | None = None
        self.upstream = FrameRecorder(self.frames)
        self.downstream = FrameRecorder(self.frames)
        self._close_error = close_error

    @property
    def socket(self) -> FakeLiveSocket:
        """The socket of the current connection."""
        return self.sockets[-1]

    async def connect(self, **kwargs) -> FakeLiveSocket:
        socket = FakeLiveSocket(close_error=self._close_error)
        self._close_error = None
        self.sockets.append(socket)
        return socket

    def sent(self, event_type: str) -> list[dict[str, Any]]:
        """Every event of a type sent, on any connection."""
        return [e for socket in self.sockets for e in socket.of_type(event_type)]

    def of_types(self, *types) -> list[Any]:
        return [f for f, _ in self.frames if isinstance(f, types)]

    def errors(self) -> list[ErrorFrame]:
        return self.of_types(ErrorFrame)

    async def feed(self, *events: dict[str, Any] | str):
        await self.socket.feed(*events)

    async def send_context(self, context: LLMContext):
        await self.service.process_frame(LLMContextFrame(context), FrameDirection.DOWNSTREAM)

    async def process(self, frame: Frame):
        await self.service.process_frame(frame, FrameDirection.DOWNSTREAM)


@asynccontextmanager
async def _live(
    service: OpenAILiveLLMService,
    *,
    pipeline_worker: Any = None,
    enable_usage_metrics: bool = False,
    close_error: Exception | None = None,
) -> AsyncIterator[LiveHarness]:
    """Set the service up against fake sockets and start it."""
    harness = LiveHarness(service, close_error=close_error)
    harness.upstream.link(service)
    service.link(harness.downstream)
    if pipeline_worker is None:
        # The worker a function call reads its resources from.
        pipeline_worker = SimpleNamespace(app_resources=None, worker_runner=None)
    with patch("pipecat.services.openai.live.llm.websocket_connect", new=harness.connect):
        await service.setup(
            frame_processor_setup(
                TaskManager(),
                pipeline_worker=pipeline_worker,
                enable_usage_metrics=enable_usage_metrics,
            )
        )
        try:
            await harness.process(StartFrame())
            harness.frames.clear()
            yield harness
        finally:
            await service.cleanup()


def _transcript_delta(role: str, delta: str, *, start_ms: int = 0) -> dict[str, Any]:
    kind = "input" if role == "user" else "output"
    return {
        "type": f"session.{kind}_transcript.delta",
        "delta": delta,
        "start_ms": start_ms,
        "end_ms": start_ms + 200,
    }


def _delegation_created(delegation_id: str, target: str = "client") -> dict[str, Any]:
    delegation: dict[str, Any] = {"id": delegation_id, "type": "delegation", "target": target}
    if target == "responses":
        delegation["response_id"] = "resp_1"
    return {"type": "session.delegation.created", "offset_ms": 1000, "delegation": delegation}


def _response_event(inner: dict[str, Any], delegation_id: str | None = "item_d1") -> dict[str, Any]:
    envelope: dict[str, Any] = {"type": "response.event", "event": inner}
    if delegation_id is not None:
        envelope["delegation_id"] = delegation_id
    return envelope


def _session_started() -> dict[str, Any]:
    return {
        "type": "session.started",
        "session": {"id": "live_123", "model": "gpt-live-1.1"},
    }


def _error(message: str = "boom") -> dict[str, Any]:
    return {"type": "error", "error": {"type": "invalid_request", "message": message}}


def _estimated_tokens(text: str) -> int:
    """The service's token estimate: four ASCII characters, or one other character, per token."""
    return (sum(1 if char.isascii() else 4 for char in text) + 3) // 4


# ---------------------------------------------------------------------------
# Session configuration
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_initial_session_update_client_mode():
    """The first context configures instructions, voice, client delegation and initial items."""
    service = _make_service(settings=OpenAILiveLLMService.Settings(voice="cedar"))

    context = LLMContext(
        [
            {"role": "system", "content": "Be brief."},
            {"role": "developer", "content": "Greet the user."},
            {"role": "user", "content": [{"type": "text", "text": "hi there"}]},
            {"role": "assistant", "content": "Hello!"},
            {
                "role": "assistant",
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "get_weather", "arguments": "{}"},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "call_1", "content": '{"temp": 62}'},
        ]
    )
    async with _live(service) as live:
        await live.send_context(context)

    (start,) = live.sent("session.start")
    session = start["session"]
    assert session["model"] == live_llm.DEFAULT_MODEL
    assert session["instructions"] == "Be brief."
    assert session["audio"] == {"output": {"voice": "cedar"}}
    assert session["delegation"] == {"type": "client"}
    assert session["input"] == [
        {
            "type": "message",
            "role": "developer",
            "content": [{"type": "input_text", "text": "Greet the user."}],
        },
        {
            "type": "message",
            "role": "user",
            "content": [{"type": "input_text", "text": "hi there"}],
        },
        {
            "type": "message",
            "role": "assistant",
            "content": [{"type": "output_text", "text": "Hello!"}],
        },
    ]


@pytest.mark.asyncio
async def test_no_voice_setting_leaves_the_choice_to_the_api():
    """Without a voice, no audio config is sent and the API picks its default."""
    async with _live(_make_service()) as live:
        await live.send_context(LLMContext([{"role": "system", "content": "Be brief."}]))

    (start,) = live.sent("session.start")
    assert "audio" not in start["session"]


@pytest.mark.asyncio
async def test_store_and_safety_identifier_are_sent_with_session_start():
    """``store`` and the safety identifier given to the service go with ``session.start``."""
    service = _make_service(store=True, safety_identifier="user-123")

    async with _live(service) as live:
        await live.send_context(LLMContext([{"role": "system", "content": "Be brief."}]))

    (start,) = live.sent("session.start")
    assert start["session"]["store"] is True
    assert start["session"]["safety_identifier"] == "user-123"


@pytest.mark.asyncio
async def test_deprecated_store_setting_warns_and_is_still_sent():
    """``Settings.store``, given at construction or updated later, still reaches the API."""
    match = "`OpenAILiveLLMService.Settings.store` is deprecated"
    with pytest.warns(DeprecationWarning, match=match):
        service = _make_service(settings=OpenAILiveLLMService.Settings(store=True))

    async with _live(service) as live:
        await live.send_context(LLMContext([{"role": "system", "content": "Be brief."}]))
        with pytest.warns(DeprecationWarning, match=match):
            await live.process(
                LLMUpdateSettingsFrame(delta=OpenAILiveLLMService.Settings(store=False))
            )
        # A settings change reaches the API with the next session.
        await service.reset_conversation()

    first, second = live.sent("session.start")
    assert first["session"]["store"] is True
    assert second["session"]["store"] is False


@pytest.mark.asyncio
async def test_initial_session_update_responses_mode():
    """Responses settings map onto delegation.responses; tools/tool_choice come from the context."""
    delegation = OpenAILiveLLMService.ResponsesDelegation(
        settings=OpenAIResponsesLLMService.Settings(
            model="gpt-5.4-mini",
            system_instruction="You are the backend.",
            reasoning=OpenAIResponsesLLMService.ReasoningConfig(effort="low"),
            max_completion_tokens=256,
            temperature=0.5,
            extra={"text": {"verbosity": "low"}},
        ),
        service_tier="priority",
    )
    context = LLMContext(
        [{"role": "system", "content": "Be brief."}],
        tools=[_weather_tool()],
        tool_choice={"type": "function", "function": {"name": "get_weather"}},
    )
    async with _live(_make_service(delegation=delegation)) as live:
        await live.send_context(context)

    (start,) = live.sent("session.start")
    session = start["session"]
    assert "input" not in session
    responses = session["delegation"]["responses"]
    assert session["delegation"]["type"] == "responses"
    assert responses["model"] == "gpt-5.4-mini"
    assert responses["instructions"] == "You are the backend."
    assert responses["reasoning"] == {"effort": "low"}
    assert responses["max_output_tokens"] == 256
    assert responses["service_tier"] == "priority"
    assert responses["text"] == {"verbosity": "low"}
    assert "temperature" not in responses
    assert responses["tool_choice"] == {"type": "function", "name": "get_weather"}
    (tool,) = responses["tools"]
    assert tool["type"] == "function"
    assert tool["name"] == "get_weather"
    assert "strict" not in tool


def test_responses_delegation_requires_model():
    with pytest.raises(ValueError, match="model is required"):
        _make_service(
            delegation=OpenAILiveLLMService.ResponsesDelegation(
                settings=OpenAIResponsesLLMService.Settings()
            )
        )


@pytest.mark.asyncio
async def test_system_instruction_setting_wins_over_context_system_message():
    service = _make_service(
        settings=OpenAILiveLLMService.Settings(system_instruction="From settings.")
    )

    async with _live(service) as live:
        await live.send_context(LLMContext([{"role": "system", "content": "From context."}]))

    (start,) = live.sent("session.start")
    assert start["session"]["instructions"] == "From settings."


@pytest.mark.asyncio
async def test_startup_history_keeps_the_most_recent_128():
    messages = [{"role": "user", "content": f"message {i}"} for i in range(200)]

    async with _live(_make_service()) as live:
        await live.send_context(LLMContext(messages))

    (start,) = live.sent("session.start")
    items = start["session"]["input"]
    assert len(items) == events.MAX_INPUT_ITEMS
    assert items[0]["content"][0]["text"] == "message 72"
    assert items[-1]["content"][0]["text"] == "message 199"


@pytest.mark.asyncio
async def test_later_context_frames_send_nothing_in_client_mode():
    context = LLMContext([{"role": "user", "content": "hi"}])

    async with _live(_make_service()) as live:
        await live.send_context(context)
        await live.feed(_session_started())
        context.add_message({"role": "developer", "content": "Appended by the app."})
        await live.send_context(context)

    assert [e["type"] for e in live.socket.sent] == ["session.start"]


@pytest.mark.asyncio
async def test_a_set_tools_frame_sends_a_sparse_update_in_responses_mode():
    """The frame is what says the tools changed; a context frame carries no such news."""
    context = LLMContext([{"role": "user", "content": "hi"}], tools=[_weather_tool()])

    async with _live(_make_service(delegation=_responses_delegation())) as live:
        await live.send_context(context)
        await live.feed(_session_started())

        # Same tools: nothing to send.
        await live.process(LLMSetToolsFrame(tools=context.tools))
        assert live.sent("session.update") == []

        # New tool set: sparse delegation update carrying only the tools. The user
        # aggregator sets them on the shared context and forwards the frame.
        new_tools = ToolsSchema(standard_tools=[])
        context.set_tools(new_tools)
        await live.process(LLMSetToolsFrame(tools=new_tools))

    (update,) = live.sent("session.update")
    assert update["session"] == {"delegation": {"type": "responses", "responses": {"tools": []}}}


@pytest.mark.asyncio
async def test_tools_that_change_while_the_session_starts_are_sent_once_it_has():
    """A session update has nowhere to land until the session has started."""
    context = LLMContext([{"role": "user", "content": "hi"}], tools=[_weather_tool()])

    async with _live(_make_service(delegation=_responses_delegation())) as live:
        await live.send_context(context)

        new_tools = ToolsSchema(standard_tools=[])
        context.set_tools(new_tools)
        await live.process(LLMSetToolsFrame(tools=new_tools))
        assert live.sent("session.update") == []

        await live.feed(_session_started())

    (update,) = live.sent("session.update")
    assert update["session"] == {"delegation": {"type": "responses", "responses": {"tools": []}}}


@pytest.mark.asyncio
async def test_a_failed_disconnect_still_allows_the_next_session_to_send():
    """Outgoing events are held back while disconnecting, even when teardown fails."""
    service = _make_service()

    async with _live(service, close_error=RuntimeError("close failed")) as live:
        await live.send_context(LLMContext([{"role": "user", "content": "hi"}]))
        await service.reset_conversation()

    (error,) = live.errors()
    assert "close failed" in error.error
    assert len(live.sent("session.start")) == 2


@pytest.mark.asyncio
async def test_a_startup_error_is_permanent_for_every_session_not_just_the_first():
    """A reset asks for a new session, so its startup can fail in turn."""
    service = _make_service()

    async with _live(service) as live:
        await live.send_context(LLMContext([{"role": "user", "content": "hi"}]))

        # First session: an error before it starts is a startup failure.
        await live.feed(_error())
        assert service.is_usable is False
        await service.set_usable(True)

        # It starts, and a later error is just an error.
        await live.feed(_session_started(), _error())
        assert service.is_usable is True

        # An error while it shuts down is not a startup failure either.
        await live.feed({"type": "session.closed", "reason": "done"}, _error())
        assert service.is_usable is True

        # A reset asks for a second session; its startup can fail the same way.
        await service.reset_conversation()
        await live.feed(_error())
        assert service.is_usable is False

    assert len(live.errors()) == 4


@pytest.mark.asyncio
async def test_the_opening_nudge_carries_a_null_delegation_id():
    """The append is session-wide, and the API requires the field even so."""
    async with _live(_make_service()) as live:
        await live.send_context(LLMContext([{"role": "developer", "content": "Greet the user."}]))
        await live.feed(_session_started())

    (append,) = live.sent("session.commentary.append")
    assert append["delegation_id"] is None
    assert append["content"] == "Greet the user."


# ---------------------------------------------------------------------------
# Audio
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_output_audio_delta_pushes_24khz_speech_audio_frame():
    audio = b"\x01\x02" * 240

    async with _live(_make_service()) as live:
        await live.feed(
            {
                "type": "session.output_audio.delta",
                "delta": base64.b64encode(audio).decode("ascii"),
            }
        )

    (frame,) = live.of_types(SpeechOutputAudioRawFrame)
    assert frame.audio == audio
    assert frame.sample_rate == 24000
    assert frame.num_channels == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("mute_first", [True, False])
async def test_user_mute_streams_silence_until_unmuted(mute_first):
    service = await _make_service_with_tasks()
    service.push_frame = _FrameRecorder()
    sent = asyncio.Queue()
    service.send_client_event = sent.put
    started = events.parse_server_event(json.dumps(_session_started()))
    audio = InputAudioRawFrame(b"\x01\x02" * 480, 24000, 1)

    if mute_first:
        await service.process_frame(UserMuteStartedFrame(), FrameDirection.DOWNSTREAM)
        assert sent.empty()
    await service._handle_server_event(started)
    if not mute_first:
        await service.process_frame(UserMuteStartedFrame(), FrameDirection.DOWNSTREAM)
    task = service._silence_task
    await service.process_frame(UserMuteStartedFrame(), FrameDirection.DOWNSTREAM)
    assert service._silence_task is task
    await service.process_frame(audio, FrameDirection.DOWNSTREAM)
    for _ in range(2):
        event = await asyncio.wait_for(sent.get(), timeout=1)
        assert isinstance(event, events.InputAudioAppendEvent)
        assert base64.b64decode(event.audio) == bytes(960)

    await service.process_frame(UserMuteStoppedFrame(), FrameDirection.DOWNSTREAM)
    await service.process_frame(audio, FrameDirection.DOWNSTREAM)
    assert task.done()
    while sent.qsize() > 1:
        assert base64.b64decode(sent.get_nowait().audio) == bytes(960)
    assert base64.b64decode(sent.get_nowait().audio) == audio.audio


@pytest.mark.asyncio
async def test_muted_session_stops_silence_on_close_and_resumes_after_reset():
    service = await _make_service_with_tasks()
    service.push_frame = _FrameRecorder()
    service._connect = AsyncMock()
    service.send_client_event = AsyncMock()
    started = events.parse_server_event(json.dumps(_session_started()))
    await service._handle_server_event(started)
    await service.process_frame(UserMuteStartedFrame(), FrameDirection.DOWNSTREAM)
    task = service._silence_task
    await service.reset_conversation()
    assert task.done()
    assert service._silence_task is None

    await service._handle_server_event(started)
    task = service._silence_task
    await service._handle_server_event(
        events.SessionClosedEvent(type="session.closed", reason="client_request")
    )
    assert task.done()


@pytest.mark.asyncio
async def test_input_audio_is_dropped_until_session_started_and_resampled_to_24khz():
    audio_24k = b"\x00\x01" * 480

    async with _live(_make_service()) as live:
        await live.send_context(LLMContext([{"role": "user", "content": "hi"}]))
        await live.process(InputAudioRawFrame(audio_24k, 24000, 1))
        assert live.sent("session.input_audio.append") == []

        await live.feed(_session_started())
        await live.process(InputAudioRawFrame(audio_24k, 24000, 1))
        (append,) = live.sent("session.input_audio.append")
        assert base64.b64decode(append["audio"]) == audio_24k

        # 16 kHz input is resampled to 24 kHz. The stream resampler emits in its
        # own chunk sizes with some latency, so feed 200 ms and check the total.
        for _ in range(10):
            await live.process(InputAudioRawFrame(b"\x00\x01" * 320, 16000, 1))

    resampled = b"".join(
        base64.b64decode(e["audio"]) for e in live.sent("session.input_audio.append")[1:]
    )
    assert 0 < len(resampled) <= 1.5 * 6400
    assert len(resampled) % 2 == 0


# ---------------------------------------------------------------------------
# Transcript fragments → turn frames
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_assistant_turn_brackets_text_with_one_response_and_tts_pair():
    async with _live(_make_service()) as live:
        await live.feed(
            _transcript_delta("assistant", "Hi"),
            _transcript_delta("assistant", " there", start_ms=200),
        )
        await _let_turns_close()

    assert [type(f) for f, _ in live.frames] == [
        LLMFullResponseStartFrame,
        TTSStartedFrame,
        LLMTextFrame,
        TTSTextFrame,
        LLMTextFrame,
        TTSTextFrame,
        TTSStoppedFrame,
        LLMFullResponseEndFrame,
    ]
    llm_text = live.of_types(LLMTextFrame)
    assert [f.text for f in llm_text] == ["Hi", " there"]
    assert all(f.append_to_context is False for f in llm_text)
    tts_text = live.of_types(TTSTextFrame)
    assert [f.text for f in tts_text] == ["Hi", " there"]
    assert all(f.includes_inter_frame_spaces for f in tts_text)


@pytest.mark.asyncio
async def test_user_turn_emits_proposed_speaking_frames_and_transcriptions():
    async with _live(_make_service()) as live:
        await live.feed(
            _transcript_delta("user", "what's"),
            _transcript_delta("user", " the weather", start_ms=200),
        )
        await _let_turns_close()

    started = live.of_types(ProposedUserStartedSpeakingFrame)
    stopped = live.of_types(ProposedUserStoppedSpeakingFrame)
    assert len(started) == 2 and len(stopped) == 2  # broadcast: one copy each direction

    interim = [(f, d) for f, d in live.frames if isinstance(f, InterimTranscriptionFrame)]
    assert [f.text for f, _ in interim] == ["what's", "what's the weather"]
    assert all(d == FrameDirection.UPSTREAM for _, d in interim)

    ((final, direction),) = [(f, d) for f, d in live.frames if isinstance(f, TranscriptionFrame)]
    assert final.text == "what's the weather"
    assert direction == FrameDirection.UPSTREAM

    # Transcription precedes the stop proposal.
    types = [type(f) for f, _ in live.frames]
    assert types.index(TranscriptionFrame) < types.index(ProposedUserStoppedSpeakingFrame)


@pytest.mark.asyncio
async def test_a_gap_ends_a_turn_and_the_next_fragment_starts_another():
    async with _live(_make_service()) as live:
        await live.feed(_transcript_delta("assistant", "First."))
        await _let_turns_close()
        await live.feed(_transcript_delta("assistant", "Second.", start_ms=5000))
        await _let_turns_close()

    assert len(live.of_types(LLMFullResponseStartFrame)) == 2
    assert len(live.of_types(LLMFullResponseEndFrame)) == 2
    assert [f.text for f in live.of_types(TTSTextFrame)] == ["First.", "Second."]


@pytest.mark.asyncio
async def test_a_turn_closing_as_the_next_one_opens_keeps_its_frames_together():
    """The gap timer closes a turn from its own task, alongside the receive loop."""
    async with _live(_make_service()) as live:
        # The timer is held part-way through closing the first turn.
        live.downstream.hold = TTSStoppedFrame
        await live.feed(_transcript_delta("assistant", "First."))
        await asyncio.wait_for(live.downstream.held.wait(), timeout=5)

        # The next fragment arrives meanwhile.
        live.socket.put(_transcript_delta("assistant", "Second.", start_ms=5000))
        await asyncio.sleep(TEST_TURN_GAP_SECS)
        live.downstream.release.set()
        await live.socket.wait_idle()
        await _let_turns_close()

    brackets = live.of_types(LLMFullResponseStartFrame, LLMFullResponseEndFrame)
    assert [type(f) for f in brackets] == [
        LLMFullResponseStartFrame,
        LLMFullResponseEndFrame,
        LLMFullResponseStartFrame,
        LLMFullResponseEndFrame,
    ]


@pytest.mark.asyncio
async def test_both_speakers_can_hold_a_turn_at_once():
    """Full duplex: the two directions are grouped independently."""
    async with _live(_make_service()) as live:
        await live.feed(
            _transcript_delta("assistant", "Let me check"),
            _transcript_delta("user", "actually wait"),
        )
        await _let_turns_close()

    assert [f.text for f in live.of_types(TTSTextFrame)] == ["Let me check"]
    (final,) = live.of_types(TranscriptionFrame)
    assert final.text == "actually wait"


def test_metadata_frame_recommends_external_turns_without_interruptions():
    service = _make_service()
    frame = service.service_metadata_frame()
    assert frame.kind is LLMServiceKind.CASCADE
    assert frame.user_turn_strategies is not None
    assert frame.user_turn_strategies.enable_interruptions is False


# ---------------------------------------------------------------------------
# Responses delegation: function calls
# ---------------------------------------------------------------------------


def _function_call_item(call_id: str, status: str = "completed") -> dict[str, Any]:
    return {
        "type": "response.output_item.done",
        "output_index": 0,
        "item": {
            "id": f"fc_{call_id}",
            "type": "function_call",
            "status": status,
            "call_id": call_id,
            "name": "get_weather",
            "arguments": '{"location": "Seattle"}',
        },
    }


def _response_created(response_id: str = "resp_1") -> dict[str, Any]:
    return {"type": "response.created", "response": {"id": response_id}}


def _response_completed(response_id: str = "resp_1", **response) -> dict[str, Any]:
    return {
        "type": "response.completed",
        "response": {"id": response_id, "output": [], **response},
    }


class _WeatherTool:
    """A ``get_weather`` handler that records each call; the test reports its results."""

    def __init__(self):
        self.calls: list[FunctionCallParams] = []

    async def __call__(self, params: FunctionCallParams):
        self.calls.append(params)

    def call(self, tool_call_id: str) -> FunctionCallParams:
        (params,) = [p for p in self.calls if p.tool_call_id == tool_call_id]
        return params


@asynccontextmanager
async def _responses_live(**kwargs) -> AsyncIterator[tuple[LiveHarness, _WeatherTool]]:
    """A Responses-delegation service with ``get_weather`` registered and a context sent."""
    service = _make_service(delegation=_responses_delegation())
    tool = _WeatherTool()
    service.register_function("get_weather", tool, cancel_on_interruption=False)
    async with _live(service, **kwargs) as live:
        live.context = LLMContext([], tools=[_weather_tool()])
        await live.send_context(live.context)
        await live.feed(_session_started())
        yield live, tool


@pytest.mark.asyncio
async def test_completed_function_call_item_runs_the_function():
    async with _responses_live() as (live, tool):
        await live.feed(
            _response_event(_response_created()),
            _response_event(_function_call_item("call_1", status="in_progress")),
        )
        await asyncio.sleep(0.05)
        assert tool.calls == []

        await live.feed(_response_event(_function_call_item("call_1")))
        await _until(lambda: tool.calls)

    (call,) = tool.calls
    assert call.tool_call_id == "call_1"
    assert call.function_name == "get_weather"
    assert call.arguments == {"location": "Seattle"}
    assert call.context is live.context


@pytest.mark.asyncio
async def test_function_result_is_queued_and_the_response_continued_once_all_are_in():
    async with _responses_live() as (live, tool):
        await live.feed(
            _response_event(_response_created()),
            _response_event(_function_call_item("call_1")),
            _response_event(_function_call_item("call_2")),
            _response_event(_response_completed()),
        )
        await _until(lambda: len(tool.calls) == 2)

        await tool.call("call_1").result_callback({"temp": 62})
        (item,) = live.sent("response.item.create")
        assert item["item"] == {
            "type": "function_call_output",
            "call_id": "call_1",
            "output": '{"temp": 62}',
        }
        # The other call is still outstanding, so the response is not continued yet.
        assert live.sent("response.create") == []

        await tool.call("call_2").result_callback({"temp": 51})

    assert len(live.sent("response.item.create")) == 2
    assert len(live.sent("response.create")) == 1


@pytest.mark.asyncio
async def test_an_envelope_without_a_delegation_id_still_correlates_its_events():
    """The wrapped Responses events do not all name their response."""
    async with _responses_live() as (live, tool):
        await live.feed(
            _response_event(_response_created(), delegation_id=None),
            _response_event(_function_call_item("call_1"), delegation_id=None),
            _response_event(_response_completed(), delegation_id=None),
        )
        await _until(lambda: tool.calls)
        await tool.call("call_1").result_callback({"temp": 62})

    assert len(live.sent("response.create")) == 1


@pytest.mark.asyncio
async def test_a_response_that_asked_for_nothing_is_not_continued():
    """An empty terminal output list is not a reason to continue a response."""
    async with _responses_live() as (live, _):
        await live.feed(
            _response_event(_response_created()), _response_event(_response_completed())
        )

    assert live.sent("response.create") == []


@pytest.mark.asyncio
async def test_backend_token_usage_is_reported_from_the_completed_response():
    async with _responses_live(enable_usage_metrics=True) as (live, _):
        await live.feed(
            _response_event(_response_created()),
            _response_event(
                _response_completed(
                    usage={
                        "input_tokens": 120,
                        "output_tokens": 30,
                        "total_tokens": 150,
                        "input_tokens_details": {"cached_tokens": 100},
                        "output_tokens_details": {"reasoning_tokens": 12},
                    }
                )
            ),
        )

    (usage,) = [d for f in live.of_types(MetricsFrame) for d in f.data]
    assert isinstance(usage, LLMUsageMetricsData)
    tokens = usage.value
    assert tokens.prompt_tokens == 120
    assert tokens.completion_tokens == 30
    assert tokens.total_tokens == 150
    assert tokens.cache_read_input_tokens == 100
    assert tokens.reasoning_tokens == 12


@pytest.mark.asyncio
async def test_intermediate_function_call_result_is_dropped():
    async with _responses_live() as (live, tool):
        await live.feed(_response_event(_function_call_item("call_1")))
        await _until(lambda: tool.calls)

        await tool.call("call_1").result_callback(
            {"progress": "50%"}, properties=FunctionCallResultProperties(is_final=False)
        )
        assert live.sent("response.item.create") == []

        # The call is still waiting for its output.
        await tool.call("call_1").result_callback({"temp": 62})

    (item,) = live.sent("response.item.create")
    assert item["item"]["output"] == '{"temp": 62}'


@pytest.mark.asyncio
async def test_cancelled_function_call_reports_cancellation_to_the_backend():
    async with _responses_live() as (live, tool):
        await live.feed(_response_event(_function_call_item("call_1")))
        await _until(lambda: tool.calls)

        await live.service.push_frame(
            FunctionCallCancelFrame(function_name="get_weather", tool_call_id="call_1")
        )

    (item,) = live.sent("response.item.create")
    assert item["item"]["call_id"] == "call_1"
    assert "cancelled" in json.loads(item["item"]["output"])["error"]


@pytest.mark.asyncio
async def test_results_for_unknown_calls_are_ignored():
    async with _responses_live() as (live, _):
        await live.service.push_frame(
            FunctionCallResultFrame(
                function_name="other", tool_call_id="call_x", arguments={}, result="ok"
            )
        )

    assert live.sent("response.item.create") == []


# ---------------------------------------------------------------------------
# Client delegation without a backend, errors, usage, close
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_client_delegation_without_backend_is_declined():
    async with _live(_make_service()) as live:
        await live.feed(_delegation_created("item_d1"))

    (append,) = live.sent("session.commentary.append")
    assert append["delegation_id"] == "item_d1"
    assert "No backend" in append["content"]


@pytest.mark.asyncio
async def test_error_before_session_start_is_permanent_and_after_is_not():
    service = _make_service()
    error = {
        "type": "error",
        "error": {"type": "invalid_request_error", "code": "bad", "message": "nope"},
    }

    async with _live(service) as live:
        await live.feed(error)
        assert service.is_usable is False
        await service.set_usable(True)

        await live.feed(_session_started(), error)
        assert service.is_usable is True

    startup, later = live.errors()
    assert startup.error.startswith("Session startup failed")
    assert "invalid_request_error/bad: nope" in later.error


@pytest.mark.asyncio
async def test_unknown_and_response_events_do_not_break_the_receive_loop():
    async with _live(_make_service()) as live:
        await live.send_context(LLMContext([{"role": "user", "content": "hi"}]))
        await live.feed(
            {"type": "some.future.event", "payload": 1},
            _response_event({"type": "response.output_text.delta", "delta": "hi"}),
            "not json",
            _session_started(),
        )
        # The session started, so input audio goes out.
        await live.process(InputAudioRawFrame(b"\x00\x01" * 480, 24000, 1))

    assert len(live.sent("session.input_audio.append")) == 1


def test_parse_server_event_unwraps_response_envelopes_and_tolerates_unknown_types():
    envelope = events.parse_server_event(
        json.dumps(_response_event({"type": "response.completed", "response": {"id": "resp_1"}}))
    )
    assert isinstance(envelope, events.ResponseEventEnvelope)
    assert envelope.delegation_id == "item_d1"
    assert envelope.inner_type == "response.completed"

    unknown = events.parse_server_event(json.dumps({"type": "brand.new", "x": 1}))
    assert isinstance(unknown, events.UnknownServerEvent)
    with pytest.raises(ValueError):
        events.parse_server_event("[]")


def test_errors_correlate_to_the_command_that_caused_them():
    error = events.parse_server_event(
        json.dumps(
            {
                "type": "error",
                "event_id": "event_error",
                "error": {
                    "type": "invalid_request_error",
                    "code": "immutable_field_update",
                    "message": "nope",
                    "client_event_id": "event_update",
                },
            }
        )
    )
    assert isinstance(error, events.ErrorEvent)
    assert error.error.client_event_id == "event_update"


@pytest.mark.asyncio
async def test_live_usage_is_reported_as_cumulative_seconds():
    """The live model bills duration, not tokens; backend tokens arrive separately."""
    async with _live(_make_service(), enable_usage_metrics=True) as live:
        await live.feed(
            {"type": "session.usage.updated", "usage": {"seconds": 12.4}},
            {
                "type": "session.usage.updated",
                "usage": {"seconds": 30.1},
                "context_window": {"usage_ratio": 0.42},
            },
        )

    assert live.of_types(MetricsFrame) == []


@pytest.mark.asyncio
async def test_ending_waits_for_session_closed():
    service = _make_service()

    async with _live(service) as live:
        await live.send_context(LLMContext([{"role": "user", "content": "hi"}]))
        await live.feed(_session_started())
        socket = live.socket

        ending = asyncio.create_task(live.process(EndFrame()))
        await _until(lambda: socket.of_type("session.close"))
        assert not ending.done()

        await socket.feed({"type": "session.closed", "reason": "client_request"})
        await asyncio.wait_for(ending, timeout=1)

    assert socket.closed


@pytest.mark.asyncio
async def test_ending_without_session_closed_times_out(monkeypatch):
    monkeypatch.setattr(live_llm, "SESSION_CLOSE_TIMEOUT_SECS", 0.01)

    async with _live(_make_service()) as live:
        await live.send_context(LLMContext([{"role": "user", "content": "hi"}]))
        await live.feed(_session_started())
        await asyncio.wait_for(live.process(EndFrame()), timeout=1)

    assert len(live.sent("session.close")) == 1
    assert live.socket.closed


@pytest.mark.asyncio
async def test_reset_conversation_starts_a_new_session_from_the_current_context(monkeypatch):
    # A turn that stays open until the reset closes it.
    monkeypatch.setattr(live_llm, "TURN_GAP_SECS", 5.0)
    service = _make_service()
    context = LLMContext([{"role": "user", "content": "hi"}])

    async with _live(service) as live:
        await live.send_context(context)
        await live.feed(_session_started())
        old_socket = live.socket

        context.set_messages([{"role": "assistant", "content": "Restored history."}])
        await live.feed(_transcript_delta("assistant", "Hello"))
        live.frames.clear()
        await service.reset_conversation()
        closing = [type(f) for f, _ in live.frames]

        # A later context does not configure the new session again.
        await live.send_context(context)

    # The old session is dropped, not drained, and its open assistant turn is closed.
    assert old_socket.closed
    assert old_socket.of_type("session.close") == []
    assert closing == [TTSStoppedFrame, LLMFullResponseEndFrame]
    assert len(live.sockets) == 2
    (start,) = live.socket.of_type("session.start")
    assert start["session"]["input"] == [
        {
            "type": "message",
            "role": "assistant",
            "content": [{"type": "output_text", "text": "Restored history."}],
        }
    ]


# ---------------------------------------------------------------------------
# Client delegation
# ---------------------------------------------------------------------------


class _Attachment:
    """One ``attach`` job: a frontend's session with the backend."""

    def __init__(self, job_id: str):
        self.job_id = job_id
        self.detached = False


class _FakeBackend(BaseWorker):
    """Stands in for the backend worker.

    It records each attachment and the requests put to it, and sends the
    events a test hands to ``send()`` to the latest attachment. A message is
    refused with ``refusal`` when one is set.
    """

    def __init__(self):
        super().__init__("backend")
        self.attachments: list[_Attachment] = []
        self.requests: list[str] = []
        self.refusal: str | None = None

    @job(name=ATTACH_JOB_NAME)
    async def on_attach(self, message: BusJobRequestMessage):
        attachment = _Attachment(message.job_id)
        self.attachments.append(attachment)
        try:
            # The attachment lasts until the frontend cancels it.
            await asyncio.Event().wait()
        finally:
            attachment.detached = True

    @job(name=MESSAGE_JOB_NAME)
    async def on_message(self, message: BusJobRequestMessage):
        if self.refusal is not None:
            await self.send_job_response(
                message.job_id, {"error": self.refusal}, status=JobStatus.ERROR
            )
            return
        self.requests.append(message.payload["request"])
        await self.send_job_response(message.job_id, {"backend": "idle"})

    async def send(
        self, *backend_events: BackendOutput | BackendToolCall | BackendIdle | BackendError
    ):
        for event in backend_events:
            if isinstance(event, BackendIdle):
                payload = {"type": IDLE_UPDATE_TYPE}
            elif isinstance(event, BackendError):
                payload = {"type": ERROR_UPDATE_TYPE, "error": event.error}
            else:
                payload = event.to_payload()
            await self.send_job_update(self.attachments[-1].job_id, payload)


@asynccontextmanager
async def _client_delegation_live(
    *, timeout_secs: float = 5
) -> AsyncIterator[tuple[LiveHarness, _FakeBackend]]:
    """A client-delegation service attached to a fake backend under a runner."""
    frontend = BaseWorker("frontend")
    backend = _FakeBackend()
    runner = WorkerRunner(handle_sigint=False)
    await runner.add_workers(frontend, backend)
    running = asyncio.create_task(runner.run())
    service = _make_service(
        delegation=OpenAILiveLLMService.ClientDelegation(
            backend="backend", timeout_secs=timeout_secs
        )
    )
    try:
        async with _live(service, pipeline_worker=frontend) as live:
            await _until(lambda: backend.attachments)
            yield live, backend
    finally:
        await runner.cancel()
        await running


def _commentary(live: LiveHarness) -> list[tuple[str | None, str]]:
    return [(e["delegation_id"], e["content"]) for e in live.sent("session.commentary.append")]


_REPORT_LINE = (
    "Act on the user's most recent request in the conversation above. If it asks for "
    "something, tell the user the result as soon as you have it, before going on with other "
    "work, in a message that begins with >>. If it only stops or changes work already under "
    "way, tell them nothing: the assistant already has."
)


@pytest.mark.asyncio
async def test_client_delegation_sends_the_fragments_since_the_last_one():
    async with _client_delegation_live() as (live, backend):
        await live.feed(
            _transcript_delta("user", "what's the weather in seattle"),
            _transcript_delta("assistant", "Let me check.", start_ms=200),
            _delegation_created("item_d1"),
        )

        # No task text: the delegation names none, so the backend is handed the
        # conversation rendered as a transcript and works the request out from it.
        assert backend.requests == [
            "Voice conversation so far:\n"
            "USER: what's the weather in seattle\n"
            "ASSISTANT: Let me check.\n"
            "\n" + _REPORT_LINE
        ]

        await backend.send(
            BackendOutput(text="Checking the weather.", prefers_spoken=True),
            BackendOutput(text="Still looking.", is_thought=True, prefers_spoken=False),
            BackendOutput(text="It's 62 and raining in Seattle.", prefers_spoken=True),
            BackendIdle(),
        )
        await _until(lambda: len(_commentary(live)) == 2)

        # The delegation is over, so the next one goes out at once.
        await live.feed(_delegation_created("item_d2"))

    thinking = [(e["delegation_id"], e["content"]) for e in live.sent("session.thinking.append")]
    assert thinking == [("item_d1", "Still looking.")]
    assert _commentary(live) == [
        ("item_d1", "Checking the weather."),
        ("item_d1", "It's 62 and raining in Seattle."),
    ]
    assert len(backend.requests) == 2


@pytest.mark.asyncio
async def test_the_backend_reads_whole_utterances_not_fragments():
    """Frame-boundary fragments are joined back up, spacing and all."""
    async with _client_delegation_live() as (live, backend):
        await live.feed(
            _transcript_delta("assistant", "Hey there"),
            _transcript_delta("assistant", "!", start_ms=200),
            _transcript_delta("user", "Get", start_ms=400),
            _transcript_delta("user", " me the", start_ms=600),
            _transcript_delta("user", " weather in", start_ms=800),
            _transcript_delta("user", " Washington", start_ms=1000),
            _transcript_delta("user", ", DC", start_ms=1200),
            _delegation_created("item_d1"),
        )

    assert backend.requests == [
        "Voice conversation so far:\n"
        "ASSISTANT: Hey there!\n"
        "USER: Get me the weather in Washington, DC\n"
        "\n" + _REPORT_LINE
    ]


@pytest.mark.asyncio
async def test_delegations_take_the_backend_one_at_a_time():
    """A second delegation waits until the backend has nothing left to do."""
    async with _client_delegation_live() as (live, backend):
        await live.feed(
            _transcript_delta("user", "what's the weather in seattle"),
            _delegation_created("item_d1"),
            _transcript_delta("user", "and in boston", start_ms=2000),
            _delegation_created("item_d2"),
        )

        # Only the first has been sent; the second holds the transcript it was raised on.
        assert len(backend.requests) == 1

        await backend.send(BackendOutput(text="62 and raining."), BackendIdle())
        await _until(lambda: len(backend.requests) == 2)
        assert backend.requests[1].startswith(
            "Voice conversation since the previous delegation:\nUSER: and in boston\n"
        )

        # Outputs from here on belong to the second delegation.
        await backend.send(BackendOutput(text="Boston is 55."), BackendIdle())
        await _until(lambda: len(_commentary(live)) == 2)

    assert _commentary(live) == [("item_d1", "62 and raining."), ("item_d2", "Boston is 55.")]


@pytest.mark.asyncio
async def test_a_reset_starts_the_next_delegation_transcript_afresh():
    """A new session has no previous delegation for a transcript to run from."""
    async with _client_delegation_live() as (live, backend):
        await live.feed(
            _transcript_delta("user", "what's the weather in seattle"),
            _delegation_created("item_d1"),
        )
        await backend.send(BackendIdle())
        await live.feed(
            _transcript_delta("user", "and in boston", start_ms=2000),
            _delegation_created("item_d2"),
        )
        await _until(lambda: len(backend.requests) == 2)

        # The reset drops the delegation in progress: the backend is detached,
        # which stops its work, and the new connection attaches again.
        await live.service.reset_conversation()
        await _until(lambda: backend.attachments[0].detached and len(backend.attachments) == 2)

        await live.feed(
            _transcript_delta("user", "let's start over", start_ms=4000),
            _delegation_created("item_d3"),
        )

    assert backend.requests[0].startswith("Voice conversation so far:")
    assert backend.requests[1].startswith("Voice conversation since the previous delegation:")
    assert backend.requests[2].startswith("Voice conversation so far:\nUSER: let's start over\n")


@pytest.mark.asyncio
async def test_client_delegation_failure_is_reported_to_the_model():
    async with _client_delegation_live() as (live, backend):
        backend.refusal = "timed out"
        await live.feed(_delegation_created("item_d1"))

        # The model is told the work failed; the detail goes to the error instead.
        (delegation_id, content) = _commentary(live)[0]
        assert delegation_id == "item_d1"
        assert "timed out" not in content
        (error,) = live.errors()
        assert "timed out" in error.error

        # The failed delegation is over, so the next one goes out at once.
        backend.refusal = None
        await live.feed(_delegation_created("item_d2"))

    assert len(backend.requests) == 1


@pytest.mark.asyncio
async def test_a_backend_error_ends_the_delegation_and_starts_the_next():
    async with _client_delegation_live() as (live, backend):
        await live.feed(_delegation_created("item_d1"), _delegation_created("item_d2"))
        await backend.send(BackendError(error="the provider is down"))
        await _until(lambda: len(backend.requests) == 2)

        # Outputs from here on belong to the second delegation.
        await backend.send(BackendOutput(text="Done."))
        await _until(lambda: len(_commentary(live)) == 2)

    (failure, answer) = _commentary(live)
    assert failure[0] == "item_d1"
    assert "could not be completed" in failure[1]
    assert answer == ("item_d2", "Done.")
    (error,) = live.errors()
    assert "the provider is down" in error.error
    # Nothing was said, so each request is the instruction alone.
    assert backend.requests == [_REPORT_LINE, _REPORT_LINE]


@pytest.mark.asyncio
async def test_a_delegation_the_backend_takes_too_long_on_is_abandoned():
    async with _client_delegation_live(timeout_secs=0.2) as (live, backend):
        await live.feed(_delegation_created("item_d1"), _delegation_created("item_d2"))
        await _until(lambda: len(backend.requests) == 2)
        await _until(lambda: backend.attachments[0].detached)

    # The session the work was sent on is closed, which stops the backend,
    # and the delegation that was waiting goes out on a new one.
    assert len(backend.attachments) == 2
    appends = live.sent("session.commentary.append")
    assert appends[0]["delegation_id"] == "item_d1"
    assert "could not be completed" in appends[0]["content"]


@pytest.mark.asyncio
async def test_the_backends_calls_are_reported_without_a_parent():
    async with _client_delegation_live() as (live, backend):
        await live.feed(_delegation_created("item_d1"))
        await backend.send(
            BackendToolCall("in_progress", "get_weather", "toolu_1", arguments={"location": "DC"})
        )
        await _until(lambda: live.of_types(ExternalFunctionCallInProgressFrame))

    (pushed,) = live.of_types(ExternalFunctionCallInProgressFrame)
    assert (pushed.function_name, pushed.tool_call_id) == ("get_weather", "toolu_1")


@pytest.mark.asyncio
async def test_a_delegation_that_produced_nothing_spoken_still_answers_the_model():
    """A note is not an answer: the live model holds the conversation until it hears something."""
    async with _client_delegation_live() as (live, backend):
        await live.feed(_delegation_created("item_d1"))
        await backend.send(BackendOutput(text="Looking into it.", prefers_spoken=False))
        await backend.send(BackendIdle())
        await _until(lambda: live.sent("session.commentary.append"))

    (note,) = live.sent("session.thinking.append")
    assert note["content"] == "Looking into it."
    (answer,) = live.sent("session.commentary.append")
    assert answer["delegation_id"] == "item_d1"
    assert "without an answer" in answer["content"]


@pytest.mark.asyncio
async def test_long_delegation_results_are_chunked_at_sentence_boundaries():
    text = " ".join(f"Sentence number {i} is here." for i in range(120))

    async with _client_delegation_live() as (live, backend):
        await live.feed(_delegation_created("item_d1"))
        await backend.send(BackendOutput(text=text, prefers_spoken=True))
        await _until(
            lambda: " ".join(c for _, c in _commentary(live)).count("Sentence number") == 120
        )

    appends = _commentary(live)
    assert len(appends) > 1
    for _, content in appends:
        assert _estimated_tokens(content) <= live_llm.MAX_CONTEXT_APPEND_TOKENS
        assert content.endswith(".")


# ---------------------------------------------------------------------------
# Context appends are split to fit the API's token budget
# ---------------------------------------------------------------------------


async def _opening_appends(text: str, token_limit: int) -> list[str]:
    """The commentary appends an opening instruction of ``text`` is sent as."""
    with patch.object(live_llm, "MAX_CONTEXT_APPEND_TOKENS", token_limit):
        async with _live(_make_service()) as live:
            await live.send_context(LLMContext([{"role": "developer", "content": text}]))
            await live.feed(_session_started())
    return [content for _, content in _commentary(live)]


@pytest.mark.asyncio
async def test_chunks_split_overlong_sentences_on_whitespace():
    # Seven characters a word, so the budget runs out part-way through one.
    words = " ".join(["cloudy"] * 400)
    chunks = await _opening_appends(words, 100)
    assert all(_estimated_tokens(c) <= 100 for c in chunks)
    assert " ".join(chunks) == words


@pytest.mark.asyncio
async def test_chunks_keep_cjk_within_the_token_budget():
    # CJK costs about a token per character, so the same character count buys
    # far fewer of them than Latin script does.
    text = "".join("天気はどうですか。" for _ in range(200))
    chunks = await _opening_appends(text, 100)
    assert all(_estimated_tokens(c) <= 100 for c in chunks)
    assert "".join(chunks).count("天気") == 200


@pytest.mark.asyncio
async def test_chunks_break_cjk_at_full_width_sentence_endings():
    # Chinese and Japanese put no space after 。！？, so those are boundaries on their own.
    sentences = ["天気はどうですか。", "今日は晴れです！", "明日は雨ですか？", "这是一个测试句子。"]
    text = "".join(sentences * 50)
    chunks = await _opening_appends(text, 100)
    assert len(chunks) > 1
    assert all(_estimated_tokens(c) <= 100 for c in chunks)
    assert all(c.endswith(("。", "！", "？")) for c in chunks)
    assert "".join(chunks) == text


@pytest.mark.asyncio
async def test_chunks_keep_spaces_between_latin_sentences_next_to_cjk():
    text = "First sentence. 第二句话。Third sentence."
    assert await _opening_appends(text, 100) == [text]
    assert await _opening_appends(text, 6) == ["First sentence.", "第二句话。", "Third sentence."]
