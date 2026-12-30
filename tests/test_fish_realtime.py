#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for FishAudioRealtimeLLMService.

The service runs in a pipeline against a fake server that sends events shaped
like the Realtime API's, and the tests check the frames that come out and the
client events the server got.
"""

import asyncio
import base64
from typing import Any
from unittest.mock import patch

import pytest
from loguru import logger
from websockets.datastructures import Headers
from websockets.exceptions import ConnectionClosedError, InvalidStatus
from websockets.frames import Close
from websockets.http11 import Response

from pipecat import version as pipecat_version
from pipecat.adapters.llm.schemas.function_schema import FunctionSchema
from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    ErrorFrame,
    Frame,
    FunctionCallResultProperties,
    InputAudioRawFrame,
    InputImageRawFrame,
    InterruptionFrame,
    LLMCancelFunctionCallsFrame,
    LLMContextFrame,
    LLMFullResponseEndFrame,
    LLMMessagesAppendFrame,
    LLMMessagesTransformFrame,
    LLMMessagesUpdateFrame,
    LLMTextFrame,
    LLMUpdateSettingsFrame,
    MetricsFrame,
    STTMetadataFrame,
    TranscriptionFrame,
    TTSAudioRawFrame,
    TTSStartedFrame,
    TTSStoppedFrame,
    TTSTextFrame,
)
from pipecat.metrics.metrics import LLMUsageMetricsData
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineParams
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import LLMContextAggregatorPair
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.services.fish.realtime.llm import FishAudioRealtimeLLMService
from pipecat.services.llm_service import FunctionCallParams
from pipecat.services.openai.realtime import events
from pipecat.tests.utils import SleepFrame, run_test
from pipecat.transcriptions.language import Language
from pipecat.utils.errors import ErrorCategory
from tests.openai_realtime_helpers import (
    SESSION_CREATED,
    SESSION_UPDATED,
    FakeRealtimeServer,
    ServerEventFrame,
    ServerEventSender,
    run_realtime,
)

SAMPLE_RATE = 24000
RESPONSE = "resp_255e4dcf73034835911e"
REPLY = "item_12e814b9e81345ec9f66"
CALL = "call_5cc59898d305431cb562f895421bc76b"
OTHER_CALL = "call_cf84ea47c5e44d9ca7f4b3fd0a3ac1c1"

# How many letters the service takes a second of audio to speak.
CHARS_PER_SEC = 16

_sleep = asyncio.sleep

# ---------------------------------------------------------------------------
# Fake server
# ---------------------------------------------------------------------------


class FakeFishServer(FakeRealtimeServer):
    """A fake server that configures a session, and can refuse or close connections.

    ``refusals`` are the errors the next connections fail with, one each, with
    None for a connection that is accepted.
    """

    def __init__(self, refusals: list[Exception | None] | None = None):
        super().__init__(greeting=[SESSION_CREATED], answers={"session.update": [SESSION_UPDATED]})
        self.refusals = refusals or []
        self.connects = 0

    async def connect(self, uri: str, additional_headers=None, **kwargs):
        self.connects += 1
        refusal = self.refusals.pop(0) if self.refusals else None
        if refusal:
            raise refusal
        return await super().connect(uri, additional_headers, **kwargs)

    def receive(self, event: dict[str, Any]):
        if event == CLOSE:
            self.connections[-1].messages.put_nowait(None)
            return
        if event == DROP:
            restarting = ConnectionClosedError(Close(1012, "service restart"), None)
            self.connections[-1].messages.put_nowait(restarting)
            return
        if event == ITEM_ACCEPTED:
            item = self.events("conversation.item.create")[-1]["item"]
            event = {"type": "conversation.item.added", "previous_item_id": None, "item": item}
        if event["type"] == "error":
            # The API names the client event an error answers.
            error = {**event["error"], "event_id": self.sent[-1]["event_id"]}
            event = {**event, "error": error}
        super().receive(event)


# Stand for the server closing the connection, normally and with an error.
CLOSE = {"type": "close"}
DROP = {"type": "drop"}
# Stands for the server reporting that it added the latest item it was sent.
ITEM_ACCEPTED = {"type": "item_accepted"}


class Output(FrameProcessor):
    """Passes on the end of a reply a moment later, as an output transport does.

    An interruption drops the frames that wait here.
    """

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        if isinstance(frame, LLMFullResponseEndFrame):
            await asyncio.sleep(0.02)
        await self.push_frame(frame, direction)


def _refusal(status: int, code: str) -> InvalidStatus:
    headers = Headers({"X-Fish-Error-Code": code})
    return InvalidStatus(Response(status, "Refused", headers, b'{"message":"Refused"}'))


def _response_created(response_id: str = RESPONSE) -> dict[str, Any]:
    return {
        "type": "response.created",
        "response": {
            "id": response_id,
            "object": "realtime.response",
            "status": "in_progress",
            "output": [],
            "output_modalities": ["audio"],
        },
    }


def _item_added(item_id: str = REPLY, **fields) -> dict[str, Any]:
    item = {"id": item_id, "object": "realtime.item", "status": "in_progress"}
    if not fields:
        fields = {"type": "message", "role": "assistant", "content": []}
    return {
        "type": "conversation.item.added",
        "previous_item_id": None,
        "item": {**item, **fields},
    }


def _user_spoke() -> dict[str, Any]:
    """The end of a user turn, which the server replies to."""
    return _item_added("item_d0bbd24bc4a14ea6b9a6", type="message", role="user", content=[])


def _heard(text: str) -> dict[str, Any]:
    """The transcript of what the user said."""
    return {
        "type": "conversation.item.input_audio_transcription.completed",
        "item_id": "item_d0bbd24bc4a14ea6b9a6",
        "content_index": 0,
        "transcript": text,
        "usage": {"type": "duration", "seconds": 3.04},
    }


def _user_interrupts() -> list[dict[str, Any]]:
    """The user speaks over the agent, and the server cancels its reply."""
    speech_started = {
        "type": "input_audio_buffer.speech_started",
        "audio_start_ms": 988,
        "item_id": "item_user",
    }
    return [speech_started, _cancelled()]


def _transcript(text: str, item_id: str = REPLY) -> dict[str, Any]:
    return {
        "type": "response.output_audio_transcript.delta",
        "response_id": RESPONSE,
        "item_id": item_id,
        "output_index": 0,
        "content_index": 0,
        "delta": text,
    }


def _audio(secs: float, item_id: str = REPLY) -> dict[str, Any]:
    pcm = bytes(int(secs * SAMPLE_RATE) * 2)
    return {
        "type": "response.output_audio.delta",
        "response_id": RESPONSE,
        "item_id": item_id,
        "output_index": 0,
        "content_index": 0,
        "delta": base64.b64encode(pcm).decode(),
    }


def _response_done(status: str = "completed", **details) -> dict[str, Any]:
    return {
        "type": "response.done",
        "response": {
            "id": RESPONSE,
            "object": "realtime.response",
            "status": status,
            "output": [],
            "output_modalities": ["audio"],
            "usage": {"total_tokens": 86, "input_tokens": 63, "output_tokens": 23},
            **details,
        },
    }


def _cancelled() -> dict[str, Any]:
    details = {"type": "cancelled", "reason": "turn_detected"}
    return _response_done("cancelled", status_details=details)


def _call(name: str, call_id: str = CALL, response_id: str = RESPONSE) -> list[dict[str, Any]]:
    item_id = f"item_{call_id}"
    call = {"type": "function_call", "call_id": call_id, "name": name, "arguments": ""}
    done = {
        "type": "response.function_call_arguments.done",
        "response_id": response_id,
        "item_id": item_id,
        "output_index": 0,
        "call_id": call_id,
        "name": name,
        "arguments": "{}",
    }
    return [_item_added(item_id, **call), done]


def _function_call(name: str, call_id: str = CALL) -> list[dict[str, Any]]:
    """A response that only calls a function."""
    return [_response_created(), *_call(name, call_id), _response_done()]


def _speech(text: str, secs: float, item_id: str = REPLY) -> list[dict[str, Any]]:
    """The start of a spoken reply: its text and the first of its audio."""
    return [
        _response_created(),
        _item_added(item_id),
        _transcript(text, item_id),
        _audio(secs, item_id),
    ]


def _reply(text: str = "It has shipped. ") -> list[dict[str, Any]]:
    """A whole spoken reply."""
    return [*_speech(text, 0.1), _response_done()]


def _error(code: str, message: str = "Refused.") -> dict[str, Any]:
    error = {"type": "invalid_request_error", "code": code, "message": message}
    return {"type": "error", "error": error}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _service(**settings) -> FishAudioRealtimeLLMService:
    return FishAudioRealtimeLLMService(
        api_key="test-key", settings=FishAudioRealtimeLLMService.Settings(**settings)
    )


def _audio_input(**fields) -> events.SessionProperties:
    audio_input = events.AudioInput(**fields)
    return events.SessionProperties(audio=events.AudioConfiguration(input=audio_input))


async def _run(
    frames: list[Frame],
    service: FishAudioRealtimeLLMService | None = None,
    server: FakeFishServer | None = None,
) -> tuple[list[Frame], list[Frame], FakeFishServer]:
    """Run frames through a service whose session is ready.

    Server events are given as dicts. Returns the frames that came out
    downstream and upstream, and the server.
    """
    server = server or FakeFishServer()
    to_send: list[Frame] = [SleepFrame(sleep=0.05)]
    for frame in frames:
        if isinstance(frame, dict):
            to_send.append(ServerEventFrame(frame))
        else:
            # What the server sent before a frame has been handled by then.
            to_send += [SleepFrame(sleep=0.05), frame]
    to_send.append(SleepFrame(sleep=0.1))
    params = PipelineParams(enable_metrics=True, enable_usage_metrics=True)
    down, up = await run_realtime(service or _service(), server, to_send, pipeline_params=params)
    return down, up, server


async def _run_with_context(
    context: LLMContext,
    frames: list[Frame],
    service: FishAudioRealtimeLLMService | None = None,
    agent_first: bool = True,
) -> FakeFishServer:
    """Like `_run`, with the aggregators that record the conversation in a context.

    The app asks the agent to speak first, unless ``agent_first`` is False.
    """
    server = FakeFishServer()
    user, assistant = LLMContextAggregatorPair(context)
    service = service or _service()
    pipeline = Pipeline([user, service, ServerEventSender(server), Output(), assistant])
    to_send: list[Frame] = []
    if agent_first:
        frames = [LLMContextFrame(context), *frames]
    for frame in frames:
        if isinstance(frame, dict):
            frame = ServerEventFrame(frame)
        to_send += [SleepFrame(sleep=0.05), frame]
    to_send.append(SleepFrame(sleep=0.1))
    with server.serving():
        await run_test(pipeline, frames_to_send=to_send)
    return server


def _mark() -> InputAudioRawFrame:
    """User audio, whose client event marks a moment among the others the service sends."""
    return InputAudioRawFrame(audio=b"\0" * 960, sample_rate=SAMPLE_RATE, num_channels=1)


async def _send_later(server: FakeFishServer, *server_events: dict[str, Any], secs: float = 1):
    """Send server events after `_run` has sent its EndFrame."""
    await _sleep(secs)
    for event in server_events:
        server.receive(event)


def _of_type(frames: list[Frame], *types) -> list[Any]:
    return [frame for frame in frames if isinstance(frame, types)]


def _spoken(frames: list[Frame]) -> str:
    return "".join(frame.text for frame in _of_type(frames, TTSTextFrame))


def _items(server: FakeRealtimeServer) -> list[dict[str, Any]]:
    """The items the server was sent."""
    return [event["item"] for event in server.events("conversation.item.create")]


def _texts(server: FakeRealtimeServer) -> list[str]:
    """The text of the messages the server was sent."""
    messages = [item for item in _items(server) if item["type"] == "message"]
    return [message["content"][0]["text"] for message in messages]


def _sent(server: FakeRealtimeServer) -> list[str]:
    """The marks, items, cancels and requests for a response that the server was sent."""
    names = {
        "input_audio_buffer.append": "mark",
        "conversation.item.create": "item",
        "response.cancel": "cancel",
        "response.create": "create",
    }
    return [names[event_type] for event_type in server.sent_types(*names)]


def _session(server: FakeRealtimeServer) -> dict[str, Any]:
    """The session of the latest session update."""
    return server.events("session.update")[-1]["session"]


@pytest.fixture
def fast_backoff():
    """Have every sleep, the reconnect backoff's included, take a tenth of its time."""

    async def fast_sleep(delay, *args, **kwargs):
        await _sleep(delay / 10)

    with patch("asyncio.sleep", fast_sleep):
        yield


# ---------------------------------------------------------------------------
# Session settings
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_connects_with_the_api_key_and_the_default_settings():
    _, _, server = await _run([])

    connection = server.connections[0]
    assert connection.uri == "wss://api.fish.audio/v1/realtime?model=realtime-1-mini"
    assert connection.headers == {
        "Authorization": "Bearer test-key",
        "User-Agent": f"pipecat/{pipecat_version()}",
    }
    session = _session(server)
    assert session["fish"] == {"language": "auto", "thinking": True, "clock": "wall"}
    assert session["audio"] == {"input": {"transcription": {}}}


@pytest.mark.asyncio
async def test_sends_the_settings():
    service = _service(
        system_instruction="Be brief.",
        voice="2321552f1b0d4120b89e59a108bfa9d7",
        language=Language.ES_MX,
        thinking=False,
        clock="input",
        session_properties=_audio_input(
            transcription=events.InputAudioTranscription(language="es"),
            turn_detection=events.SemanticTurnDetection(eagerness="low"),
        ),
    )
    _, _, server = await _run([], service)

    session = _session(server)
    assert session["instructions"] == "Be brief."
    assert session["fish"] == {"language": "es-MX", "thinking": False, "clock": "input"}
    assert session["audio"] == {
        "input": {
            "transcription": {"language": "es"},
            "turn_detection": {"type": "semantic_vad", "eagerness": "low"},
        },
        "output": {"voice": "2321552f1b0d4120b89e59a108bfa9d7"},
    }


@pytest.mark.asyncio
async def test_transcription_stays_on_unless_it_is_turned_off():
    detection = events.SemanticTurnDetection(eagerness="high")
    _, _, server = await _run(
        [], _service(session_properties=_audio_input(turn_detection=detection))
    )
    assert _session(server)["audio"]["input"]["transcription"] == {}

    _, _, server = await _run([], _service(session_properties=_audio_input(transcription=None)))
    assert _session(server)["audio"]["input"]["transcription"] is None


@pytest.mark.asyncio
async def test_settings_change_during_a_session():
    Settings = FishAudioRealtimeLLMService.Settings
    changes = [
        Settings(voice="new-voice", language="fr"),
        Settings(voice="other-voice", system_instruction="Be brief."),
        # The clock is fixed once a session has started, so it sends no update.
        Settings(clock="input"),
    ]
    warnings: list[str] = []
    sink_id = logger.add(lambda m: warnings.append(m.record["message"]), level="WARNING")
    try:
        _, _, server = await _run([LLMUpdateSettingsFrame(delta=change) for change in changes])
    finally:
        logger.remove(sink_id)

    first, second, third = server.events("session.update")
    assert "output" not in first["session"]["audio"]
    assert second["session"]["audio"]["output"] == {"voice": "new-voice"}
    assert second["session"]["fish"]["language"] == "fr"
    assert third["session"]["audio"]["output"] == {"voice": "other-voice"}
    unsupported = [warning for warning in warnings if "runtime update of" in warning]
    assert len(unsupported) == 1
    assert "[clock]" in unsupported[0]


# ---------------------------------------------------------------------------
# Input
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_audio_waits_for_the_session_and_images_are_not_sent():
    audio = InputAudioRawFrame(audio=b"\x01\x02" * 480, sample_rate=SAMPLE_RATE, num_channels=1)
    image = InputImageRawFrame(image=b"\0" * 12, size=(2, 2), format="RGB")

    server = FakeFishServer()
    server.answers = {}  # the session never becomes ready
    await _run([audio], server=server)
    assert server.events("input_audio_buffer.append") == []

    _, _, server = await _run([audio, image])
    assert len(server.events("input_audio_buffer.append")) == 1
    assert _items(server) == []


# ---------------------------------------------------------------------------
# Replies
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_reply_reaches_the_pipeline_with_its_usage():
    text = "The capital of France is Paris. "
    down, _, _ = await _run(
        [_response_created(), _item_added(), _transcript(text), _audio(0.5), _response_done()]
    )

    assert _spoken(down) == text
    text_frames = _of_type(down, LLMTextFrame)
    assert [(frame.text, frame.llm_provider_item_id) for frame in text_frames] == [(text, REPLY)]
    assert len(_of_type(down, TTSStartedFrame, TTSStoppedFrame)) == 2
    metrics = [data for frame in _of_type(down, MetricsFrame) for data in frame.data]
    usage = [data.value for data in metrics if isinstance(data, LLMUsageMetricsData)]
    assert [(u.prompt_tokens, u.completion_tokens, u.total_tokens) for u in usage] == [(63, 23, 86)]


@pytest.mark.asyncio
async def test_text_follows_the_audio_that_speaks_it():
    down, _, _ = await _run(
        [
            _response_created(),
            _item_added(),
            _transcript("one two three four five six. "),
            _audio(8 / CHARS_PER_SEC),
            _audio(6 / CHARS_PER_SEC),
            _cancelled(),
        ]
    )

    speech = [
        frame.text if isinstance(frame, TTSTextFrame) else "audio"
        for frame in _of_type(down, TTSAudioRawFrame, TTSTextFrame)
    ]
    assert speech == ["audio", "one ", "two ", "audio", "three "]
    assert {f.llm_provider_item_id for f in _of_type(down, TTSTextFrame)} == {REPLY}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "text, letters, spoken",
    [
        # Each of these characters counts as three letters.
        ("今天天气很好。", 7, "今天"),
        # A letter of any alphabet counts as one.
        ("раз два три четыре. ", 9, "раз два "),
        ("एक दो तीन चार। ", 7, "एक दो "),
        # Thai has no spaces between words.
        ("สวัสดีครับ", 6, "สวัสดี"),
    ],
)
async def test_text_in_any_script_follows_the_audio(text, letters, spoken):
    down, _, _ = await _run([*_speech(text, letters / CHARS_PER_SEC), _cancelled()])
    assert _spoken(down) == spoken


@pytest.mark.asyncio
@pytest.mark.parametrize("ending", [_cancelled(), InterruptionFrame()])
async def test_an_interrupted_reply_ends_at_what_was_spoken(ending):
    down, _, _ = await _run(
        [
            _response_created(),
            _item_added(),
            _transcript("one two three four five six. "),
            _audio(8 / CHARS_PER_SEC),
            ending,
            _audio(1),
            _response_done("cancelled"),
        ]
    )
    assert _spoken(down) == "one two "


@pytest.mark.asyncio
@pytest.mark.parametrize("status", ["cancelled", "completed"])
async def test_a_cancelled_reply_is_not_heard_again(status):
    down, _, _ = await _run(
        [
            *_speech("one two three four five six. ", 8 / CHARS_PER_SEC),
            InterruptionFrame(),
            _transcript("seven eight. "),
            _audio(8 / CHARS_PER_SEC),
            _response_done(status),
            *_speech("Still here. ", 0.25),
            _response_done(),
        ]
    )
    audio = _of_type(down, TTSAudioRawFrame)
    assert [len(frame.audio) / (2 * SAMPLE_RATE) for frame in audio] == [0.5, 0.25]
    assert len(_of_type(down, TTSStartedFrame)) == 2
    assert _spoken(down) == "one two Still here. "


@pytest.mark.asyncio
async def test_the_context_keeps_what_was_spoken_of_an_interrupted_reply():
    context = LLMContext([{"role": "user", "content": "Count."}])
    speech = _speech("one two three four five six. ", 8 / CHARS_PER_SEC)
    await _run_with_context(context, [*speech, *_user_interrupts()])

    assert context.get_messages() == [
        {"role": "user", "content": "Count."},
        {"role": "assistant", "content": "one two"},
    ]


@pytest.mark.asyncio
async def test_the_context_has_an_interrupted_reply_after_the_message_it_answers():
    context = LLMContext()
    reply = _speech("Yes, until six today. ", 8 / CHARS_PER_SEC)
    heard = _heard("Are you open?")
    pause = SleepFrame(sleep=0.4)
    await _run_with_context(context, [_user_spoke(), *reply, heard, pause, *_user_interrupts()])

    assert context.get_messages() == [
        {"role": "user", "content": "Are you open?"},
        {"role": "assistant", "content": "Yes,"},
    ]


@pytest.mark.asyncio
async def test_each_of_two_replies_in_a_row_has_its_own_start_and_stop():
    second = "item_f5458dbedf984c64a8a2"
    down, _, _ = await _run(
        [
            _response_created(),
            _item_added(),
            _transcript("One moment. "),
            _audio(0.5),
            _response_done(),
            _response_created(),
            _item_added(second),
            _transcript("It has shipped. ", second),
            _audio(0.5, second),
            _response_done(),
        ]
    )

    kinds = [type(frame) for frame in _of_type(down, TTSStartedFrame, TTSStoppedFrame)]
    assert kinds == [TTSStartedFrame, TTSStoppedFrame] * 2
    assert _spoken(down) == "One moment. It has shipped. "


@pytest.mark.asyncio
async def test_a_reply_goes_on_when_the_one_before_it_has_played():
    down, _, _ = await _run(
        [
            _response_created(),
            _item_added(),
            _transcript("one two three "),
            _audio(4 / CHARS_PER_SEC),
            BotStoppedSpeakingFrame(),
            _audio(4 / CHARS_PER_SEC),
            _cancelled(),
        ]
    )
    assert len(_of_type(down, TTSStartedFrame)) == 1
    assert _spoken(down) == "one two "


@pytest.mark.asyncio
async def test_an_interruption_cancels_the_reply():
    _, _, server = await _run(
        [_response_created(), _item_added(), InterruptionFrame(), _cancelled()]
    )
    assert len(server.events("response.cancel")) == 1
    assert server.events("input_audio_buffer.clear") == []


@pytest.mark.asyncio
async def test_a_reply_that_the_user_interrupts_is_not_cancelled_a_second_time():
    context = LLMContext([{"role": "user", "content": "Count."}])
    interrupted = [*_speech("one two three. ", 0.5), *_user_interrupts()]
    server = await _run_with_context(context, interrupted)
    # The server can have begun the next reply by the time a cancel arrives.
    assert server.events("response.cancel") == []

    # The app then interrupts the agent before it has spoken again.
    server = await _run_with_context(context, [*interrupted, InterruptionFrame()])
    assert len(server.events("response.cancel")) == 1

    # Without the aggregators, the user's speech doesn't interrupt the pipeline.
    next_reply = _speech("Still here. ", 0.5)
    _, _, server = await _run([*interrupted, *next_reply, InterruptionFrame(), _cancelled()])
    assert len(server.events("response.cancel")) == 1


@pytest.mark.asyncio
async def test_an_interruption_cancels_the_reply_when_the_pipeline_decides_on_turns():
    service = _service(session_properties=_audio_input(turn_detection=False))
    frames = [*_speech("one two three. ", 0.5), InterruptionFrame(), _cancelled()]
    _, _, server = await _run(frames, service)
    assert len(server.events("response.cancel")) == 1


@pytest.mark.asyncio
async def test_an_interruption_as_the_rest_of_a_reply_is_pushed():
    service = _service()

    @service.event_handler("on_after_push_frame")
    async def interrupt_at_the_first_word(service, frame):
        if isinstance(frame, TTSTextFrame) and frame.text == "one ":
            await service.queue_frame(InterruptionFrame())
            await asyncio.sleep(0.05)

    down, up, server = await _run(
        [
            *_speech("one two three. ", 0),
            _response_done(),
            SleepFrame(sleep=0.1),
            *_speech("Still here. ", 0),
            _response_done(),
        ],
        service,
    )

    assert _spoken(down) == "one Still here. "
    assert _of_type(up, ErrorFrame) == []


@pytest.mark.asyncio
async def test_a_reset_forgets_the_rest_of_the_reply():
    async def start_over(params: FunctionCallParams):
        await params.llm.reset_conversation()
        no_reply = FunctionCallResultProperties(run_llm=False)
        await params.result_callback("done", properties=no_reply)

    service = _service()
    service.register_function("start_over", start_over)
    down, _, server = await _run(
        [
            LLMContextFrame(LLMContext([{"role": "user", "content": "Start over."}])),
            *_speech("one two three. ", 8 / CHARS_PER_SEC),
            *_call("start_over"),
            SleepFrame(sleep=0.1),
            *_speech("Hello there. ", 0.5),
            _response_done(),
        ],
        service,
    )

    assert _spoken(down) == "one two Hello there. "
    # The new session's reply isn't one to the old session's call.
    assert server.events("response.cancel") == []


# ---------------------------------------------------------------------------
# The end of the pipeline
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_the_agent_finishes_speaking_before_the_session_closes():
    server = FakeFishServer()
    rest = asyncio.create_task(_send_later(server, _audio(1), _response_done()))
    frames = _speech("Thank you for calling. Goodbye! ", 0.5)
    down, _, _ = await asyncio.wait_for(_run(frames, server=server), timeout=5)
    await rest

    assert _spoken(down) == "Thank you for calling. Goodbye! "
    assert len(_of_type(down, TTSAudioRawFrame)) == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("other_call", [[], _call("log", OTHER_CALL)])
async def test_the_agent_replies_to_a_result_before_the_session_closes(other_call):
    server = FakeFishServer()
    goodbye = asyncio.create_task(_send_later(server, *_reply("Goodbye! ")))
    calls = [_response_created(), *_call("look_up"), *other_call, _response_done()]
    frames = [_request(), *calls, SleepFrame(sleep=0.05)]
    run = _run(frames, _service_with_functions(log_secs=0.5), server)
    down, _, _ = await asyncio.wait_for(run, timeout=5)
    await goodbye

    assert _spoken(down) == "Goodbye! "


@pytest.mark.asyncio
async def test_the_session_closes_after_one_goodbye():
    # The agent can call the function that ends the call with each goodbye.
    server = FakeFishServer()
    goodbye = [*_speech("Goodbye! ", 0.5), *_call("look_up", OTHER_CALL)]
    speaks = asyncio.create_task(_send_later(server, *goodbye))
    stops = asyncio.create_task(_send_later(server, _response_done(), secs=1.5))
    service = _service_with_functions()
    frames = [_request(), *_function_call("look_up"), SleepFrame(sleep=0.05)]
    down, _, _ = await asyncio.wait_for(_run(frames, service, server), timeout=5)
    await asyncio.gather(speaks, stops)

    assert _spoken(down) == "Goodbye! "
    assert _sent(server) == ["item", "create", "item", "item", "cancel"]


@pytest.mark.asyncio
async def test_the_session_closes_when_the_last_reply_is_cut_off():
    server = FakeFishServer()
    drop = asyncio.create_task(_send_later(server, DROP))
    frames = _speech("Thank you for calling. Goodbye! ", 0.5)
    down, _, _ = await asyncio.wait_for(_run(frames, server=server), timeout=5)
    await drop

    assert _of_type(down, LLMFullResponseEndFrame) != []
    assert server.connects == 1


@pytest.mark.asyncio
async def test_the_session_closes_when_the_last_reply_never_ends():
    timeout = asyncio.timeout

    def fast_timeout(delay):
        return timeout(0.2 if delay == 30 else delay)

    with patch("asyncio.timeout", fast_timeout):
        await asyncio.wait_for(_run(_speech("Thank you for calling. ", 0.5)), timeout=5)


@pytest.mark.asyncio
async def test_a_user_transcript_goes_upstream():
    _, up, _ = await _run([_heard("What is the capital of France?")])
    (frame,) = _of_type(up, TranscriptionFrame)
    assert frame.text == "What is the capital of France?"
    assert frame.llm_provider_item_id == "item_d0bbd24bc4a14ea6b9a6"


@pytest.mark.asyncio
@pytest.mark.parametrize("transcription", [events.InputAudioTranscription(), None])
async def test_says_how_long_a_transcript_takes_only_when_there_are_any(transcription):
    service = _service(session_properties=_audio_input(transcription=transcription))
    _, up, _ = await _run([], service)
    # The aggregators size their wait for the user's transcript by it.
    assert len(_of_type(up, STTMetadataFrame)) == (1 if transcription else 0)


# ---------------------------------------------------------------------------
# Function calls
# ---------------------------------------------------------------------------


async def _run_function(
    *after: dict[str, Any] | Frame, properties: FunctionCallResultProperties | None = None
) -> FakeFishServer:
    """Have the model call a function whose handler gives a result with the given properties."""

    async def get_status(params: FunctionCallParams):
        await params.result_callback({"status": "shipped"}, properties=properties)

    service = _service()
    service.register_function("get_status", get_status)
    context = LLMContext([{"role": "user", "content": "Where is my order?"}])
    _, _, server = await _run(
        [LLMContextFrame(context), *_function_call("get_status"), *after], service
    )
    return server


@pytest.mark.asyncio
async def test_a_function_result_answers_the_call():
    server = await _run_function(SleepFrame(sleep=0.05), *_reply())
    output = _items(server)[-1]
    assert output["type"] == "function_call_output"
    assert output["call_id"] == CALL
    assert output["output"] == '{"status": "shipped"}'
    # The agent goes on with its reply by itself.
    assert server.events("response.cancel") == []


@pytest.mark.asyncio
async def test_a_result_that_asks_for_no_reply_cancels_the_agents_own():
    server = await _run_function(properties=FunctionCallResultProperties(run_llm=False))
    assert _sent(server) == ["item", "create", "item", "cancel"]


def _service_with_functions(log_secs: float = 0, look_up_secs: float = 0):
    """A service with a `log` function that asks for no reply, and a `look_up` one that does."""

    async def log(params: FunctionCallParams):
        await _sleep(log_secs)
        no_reply = FunctionCallResultProperties(run_llm=False)
        await params.result_callback("logged", properties=no_reply)

    async def look_up(params: FunctionCallParams):
        await _sleep(look_up_secs)
        await params.result_callback("found")

    service = _service()
    service.register_function("log", log)
    service.register_function("look_up", look_up)
    return service


def _request() -> LLMContextFrame:
    return LLMContextFrame(LLMContext([{"role": "user", "content": "Where is my order?"}]))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "log_secs, outcome, output",
    [
        (0, [], '"logged"'),
        (10, [LLMCancelFunctionCallsFrame(tool_call_ids=[CALL])], "CANCELLED"),
    ],
)
async def test_the_agent_finishes_speaking_before_its_reply_to_a_call_is_cancelled(
    log_secs, outcome, output
):
    down, _, server = await _run(
        [
            _request(),
            *_speech("I will note that down. ", 0.5),
            *_call("log"),
            *outcome,
            _mark(),
            _audio(1),
            _response_done(),
        ],
        _service_with_functions(log_secs=log_secs),
    )

    assert _sent(server) == ["item", "create", "mark", "item", "cancel"]
    assert _items(server)[-1]["output"] == output
    assert _spoken(down) == "I will note that down. "


@pytest.mark.asyncio
@pytest.mark.parametrize("log_secs, look_up_secs", [(0, 0.1), (0.1, 0)])
@pytest.mark.parametrize("speech", [[], [_item_added(), _transcript("One moment. ")]])
async def test_a_reply_that_another_call_asks_for_is_not_cancelled(log_secs, look_up_secs, speech):
    _, _, server = await _run(
        [
            _request(),
            _response_created(),
            *speech,
            *_call("log"),
            *_call("look_up", OTHER_CALL),
            _response_done(),
            SleepFrame(sleep=0.2),
            *_reply(),
        ],
        _service_with_functions(log_secs, look_up_secs),
    )

    outputs = {item["output"] for item in _items(server)[1:]}
    assert outputs == {'"logged"', '"found"'}
    assert "cancel" not in _sent(server)


@pytest.mark.asyncio
async def test_the_last_of_two_results_that_ask_for_no_reply_cancels_it():
    _, _, server = await _run(
        [
            _request(),
            _response_created(),
            *_call("log"),
            *_call("log", OTHER_CALL),
            _response_done(),
        ],
        _service_with_functions(),
    )
    assert _sent(server) == ["item", "create", "item", "item", "cancel"]


@pytest.mark.asyncio
@pytest.mark.parametrize("filler", [[], [_item_added(), _transcript("One more second. ")]])
async def test_a_reply_owed_to_an_earlier_call_is_not_cancelled(filler):
    second = "resp_d686b10e64c744d49232"
    _, _, server = await _run(
        [
            _request(),
            *_function_call("look_up"),
            SleepFrame(sleep=0.05),
            _response_created(second),
            *filler,
            *_call("log", OTHER_CALL, second),
            _response_done(),
            SleepFrame(sleep=0.05),
            *_reply(),
        ],
        _service_with_functions(),
    )
    assert _sent(server) == ["item", "create", "item", "item"]


@pytest.mark.asyncio
async def test_a_reply_that_was_given_is_owed_no_more():
    _, _, server = await _run(
        [
            _request(),
            *_function_call("look_up"),
            SleepFrame(sleep=0.05),
            *_reply(),
            *_function_call("log", OTHER_CALL),
        ],
        _service_with_functions(),
    )
    assert _sent(server) == ["item", "create", "item", "item", "cancel"]


@pytest.mark.asyncio
async def test_what_the_agent_says_while_it_waits_is_not_the_reply_it_owes():
    _, _, server = await _run(
        [
            _request(),
            _response_created(),
            *_call("look_up"),
            *_call("log", OTHER_CALL),
            _response_done(),
            SleepFrame(sleep=0.05),
            *_reply("One moment. "),
            SleepFrame(sleep=0.4),
            *_reply(),
        ],
        _service_with_functions(log_secs=0.3),
    )
    assert _sent(server) == ["item", "create", "item", "item"]


@pytest.mark.asyncio
async def test_a_reply_owed_before_an_interruption_is_owed_no_more():
    _, _, server = await _run(
        [
            _request(),
            *_function_call("look_up"),
            SleepFrame(sleep=0.05),
            _response_created(),
            _cancelled(),
            _response_created(),
            *_call("log", OTHER_CALL),
            _response_done(),
        ],
        _service_with_functions(),
    )
    assert _sent(server) == ["item", "create", "item", "item", "cancel"]


@pytest.mark.asyncio
@pytest.mark.parametrize("speech", [[], [_item_added(), _transcript("Give me a second. ")]])
async def test_a_reply_the_app_asks_for_while_a_function_runs_is_not_cancelled(speech):
    next_task = [{"role": "developer", "content": "Ask for the number of guests."}]
    server = await _run_with_context(
        LLMContext([{"role": "user", "content": "Book a table."}]),
        [
            _response_created(),
            *speech,
            *_call("log"),
            _response_done(),
            LLMMessagesAppendFrame(next_task, run_llm=True),
            SleepFrame(sleep=0.5),
            *_reply("How many guests? "),
        ],
        _service_with_functions(log_secs=0.4),
    )
    # The server ignores the second request, and replies once it has the result.
    assert _sent(server) == ["item", "create", "item", "create", "item"]


@pytest.mark.asyncio
async def test_a_result_that_asks_for_a_reply_is_sent_while_the_agent_speaks():
    _, _, server = await _run(
        [
            _request(),
            *_function_call("look_up"),
            *_speech("One moment. ", 0.1),
            SleepFrame(sleep=0.3),
            _mark(),
            _response_done(),
            *_reply(),
        ],
        _service_with_functions(look_up_secs=0.2),
    )
    assert _sent(server) == ["item", "create", "item", "mark"]


@pytest.mark.asyncio
async def test_a_message_added_while_the_agent_speaks_gets_a_reply_after_a_cancelled_one():
    next_task = [{"role": "developer", "content": "Ask for the number of guests."}]
    server = await _run_with_context(
        LLMContext([{"role": "user", "content": "Book a table."}]),
        [
            BotStartedSpeakingFrame(),
            *_function_call("log"),
            LLMMessagesAppendFrame(next_task, run_llm=True),
            # The server starts a reply to the result, and cancels it.
            _response_created(),
            _cancelled(),
            SleepFrame(sleep=0.05),
            BotStoppedSpeakingFrame(),
        ],
        _service_with_functions(),
    )
    assert _sent(server) == ["item", "create", "item", "cancel", "item", "create"]


@pytest.mark.asyncio
async def test_a_message_that_asks_for_a_reply_gets_one_after_a_cancelled_reply():
    next_task = [{"role": "developer", "content": "Ask for the number of guests."}]
    server = await _run_with_context(
        LLMContext([{"role": "user", "content": "Book a table."}]),
        [
            *_function_call("log"),
            # The server starts a reply to the result, and cancels it.
            _response_created(),
            LLMMessagesAppendFrame(next_task, run_llm=True),
            SleepFrame(sleep=0.05),
            _response_done("cancelled"),
        ],
        _service_with_functions(),
    )
    assert _sent(server) == ["item", "create", "item", "cancel", "item", "create"]


@pytest.mark.asyncio
async def test_a_result_is_sent_at_once_when_the_agent_is_not_speaking():
    server = await _run_with_context(
        LLMContext([{"role": "user", "content": "Where is my order?"}]),
        [
            _response_created(),
            *_call("look_up"),
            *_call("log", OTHER_CALL),
            _response_done(),
            # The server ignores the request for a reply that the first result brings.
            SleepFrame(sleep=0.5),
            _mark(),
            *_reply(),
        ],
        _service_with_functions(log_secs=0.4),
    )
    assert _sent(server) == ["item", "create", "item", "create", "item", "mark"]


@pytest.mark.asyncio
async def test_an_interruption_leaves_no_reply_to_a_call_to_cancel():
    _, _, server = await _run(
        [
            _request(),
            *_speech("I will note that down. ", 0.5),
            *_call("log"),
            InterruptionFrame(),
            _cancelled(),
        ],
        _service_with_functions(),
    )
    # The interruption cancels the response, and the result none.
    assert _sent(server) == ["item", "create", "cancel", "item"]


@pytest.mark.asyncio
async def test_a_reply_after_an_interruption_is_recorded_to_its_end():
    down, _, _ = await _run(
        [
            _request(),
            *_function_call("log"),
            # The user speaks before the server has started the reply to cancel.
            InterruptionFrame(),
            *_speech("All done. ", 0.1),
            _response_done(),
        ],
        _service_with_functions(),
    )
    assert _spoken(down) == "All done. "


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "added", [[], [LLMMessagesAppendFrame([{"role": "user", "content": "Hi."}]), ITEM_ACCEPTED]]
)
async def test_a_filler_that_starts_before_its_cancel_arrives_ends_at_what_was_spoken(added):
    down, _, _ = await _run(
        [
            _request(),
            *_function_call("log"),
            SleepFrame(sleep=0.05),
            *added,
            *_speech("One moment here. ", 4 / CHARS_PER_SEC),
            _response_done("completed"),
            _response_created(),
            _response_done("cancelled"),
            *_speech("All done. ", 0.1),
            _response_done("completed"),
        ],
        _service_with_functions(),
    )
    assert _spoken(down) == "One All done. "


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "log_secs, interruption",
    [
        (0, []),
        # The result comes after the server has ended the agent's turn.
        (0.2, [_response_created(), _cancelled()]),
    ],
)
async def test_replies_to_the_users_next_turns_are_recorded_to_their_end(log_secs, interruption):
    down, _, _ = await _run(
        [
            _request(),
            *_function_call("log"),
            SleepFrame(sleep=0.05),
            # The user speaks, which interrupts the server but not the pipeline.
            *interruption,
            SleepFrame(sleep=0.3),
            _user_spoke(),
            *_speech("We open at nine. ", 0.1),
            _response_done(),
            _user_spoke(),
            *_speech("Goodbye now. ", 0.1),
            _response_done(),
        ],
        _service_with_functions(log_secs),
    )

    assert _spoken(down) == "We open at nine. Goodbye now. "


@pytest.mark.asyncio
@pytest.mark.parametrize("turn_end", [InterruptionFrame(), _cancelled(), _response_done("failed")])
async def test_a_result_after_the_agents_turn_ended_leaves_the_current_reply_alone(turn_end):
    async def get_status(params: FunctionCallParams):
        await asyncio.sleep(0.3)
        no_reply = FunctionCallResultProperties(run_llm=False)
        await params.result_callback({"status": "shipped"}, properties=no_reply)

    service = _service()
    service.register_function("get_status", get_status, cancel_on_interruption=False)
    context = LLMContext([{"role": "user", "content": "Where is my order?"}])
    _, _, server = await _run(
        [
            LLMContextFrame(context),
            *_function_call("get_status"),
            turn_end,
            _response_created(),
            _mark(),
            SleepFrame(sleep=0.4),
            _mark(),
            _response_done(),
        ],
        service,
    )

    # An interruption cancels a response. The result, between the marks, cancels none.
    sent = _sent(server)
    assert sent[sent.index("mark") :] == ["mark", "item", "mark"]


@pytest.mark.asyncio
async def test_a_result_that_asks_for_no_reply_cancels_it_after_the_user_spoke_over_the_agent():
    _, _, server = await _run(
        [
            _request(),
            *_function_call("log"),
            # With `interrupt_response=False` the server still waits for the result.
            _user_spoke(),
            SleepFrame(sleep=0.4),
        ],
        _service_with_functions(log_secs=0.3),
    )

    assert _sent(server) == ["item", "create", "item", "cancel"]


@pytest.mark.asyncio
async def test_a_cancelled_call_is_answered_without_a_reply():
    async def get_status(params: FunctionCallParams):
        await asyncio.sleep(10)

    service = _service()
    service.register_function("get_status", get_status)
    context = LLMContext([{"role": "user", "content": "Where is my order?"}])
    _, _, server = await _run(
        [
            LLMContextFrame(context),
            *_function_call("get_status"),
            LLMCancelFunctionCallsFrame(tool_call_ids=[CALL]),
        ],
        service,
    )

    assert _items(server)[-1]["output"] == "CANCELLED"
    assert len(server.events("response.cancel")) == 1


# ---------------------------------------------------------------------------
# Starting the conversation
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_an_empty_context_starts_the_conversation():
    _, _, server = await _run([LLMContextFrame(LLMContext())])
    assert _sent(server) == ["create"]


@pytest.mark.asyncio
async def test_messages_added_before_the_conversation_starts_are_sent_with_the_context():
    context = LLMContext([{"role": "developer", "content": "The user is a member."}])
    greet = LLMMessagesAppendFrame([{"role": "developer", "content": "Greet the user."}])
    frames = [greet, LLMContextFrame(context)]
    server = await _run_with_context(context, frames, agent_first=False)

    assert _texts(server) == ["The user is a member.", "Greet the user."]
    assert _sent(server) == ["item", "item", "create"]


@pytest.mark.asyncio
async def test_a_user_who_speaks_first_is_answered_with_the_tools_of_the_context():
    async def get_status(params: FunctionCallParams):
        """Look up an order."""
        await params.result_callback("shipped")

    context = LLMContext([{"role": "developer", "content": "Be kind."}], tools=[get_status])
    server = await _run_with_context(
        context, [_user_spoke(), *_function_call("get_status"), *_reply()], agent_first=False
    )

    assert _session(server)["tools"][0]["name"] == "get_status"
    assert [item.get("output") for item in _items(server)] == ['"shipped"']


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "function, sent",
    [
        (None, []),
        # The request after a result is ignored: the server goes on by itself.
        ("look_up", ["item", "create"]),
        # This result asks for no reply.
        ("log", ["item", "cancel"]),
    ],
)
async def test_a_user_who_speaks_first_is_answered_once(function, sent):
    context = LLMContext()
    call = _call(function) if function else []
    reply = _reply() if function == "look_up" else []
    frames = [
        _user_spoke(),
        *_speech("Yes. ", 0.5),
        *call,
        _heard("Are you open?"),
        SleepFrame(sleep=0.5),
        _response_done(),
        SleepFrame(sleep=0.1),
        *reply,
        LLMUpdateSettingsFrame(delta=FishAudioRealtimeLLMService.Settings(voice="new-voice")),
    ]
    server = await _run_with_context(context, frames, _service_with_functions(), agent_first=False)

    # The server has the conversation, which the context has too by now.
    assert {"role": "user", "content": "Are you open?"} in context.get_messages()
    assert _sent(server) == sent


@pytest.mark.asyncio
async def test_a_message_added_after_a_first_reply_is_answered():
    offer = LLMMessagesAppendFrame([{"role": "developer", "content": "Offer a table."}], True)
    frames = [_user_spoke(), *_reply("Yes. "), offer]
    server = await _run_with_context(LLMContext(), frames, agent_first=False)
    assert _sent(server) == ["item", "create"]


# ---------------------------------------------------------------------------
# Context edits
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_an_edit_adds_at_the_end_only():
    first = {"role": "user", "content": "My name is Otto."}
    last = {"role": "user", "content": "I live in Lima."}
    middle = {"role": "user", "content": "I am 88."}
    context = LLMContext([first])
    _, _, server = await _run(
        [
            LLMContextFrame(context),
            LLMMessagesTransformFrame(lambda messages: [*messages, last]),
            LLMMessagesAppendFrame([{"role": "assistant", "content": "Noted."}]),
            LLMMessagesTransformFrame(lambda messages: [middle, *messages]),
        ]
    )

    assert _texts(server) == ["My name is Otto.", "I live in Lima.", "Noted."]
    events_sent = server.events("conversation.item.create")
    assert all("previous_item_id" not in event for event in events_sent)


@pytest.mark.asyncio
async def test_an_item_in_use_is_deleted_once_the_response_is_done():
    first = {"role": "user", "content": "My name is Otto."}
    context = LLMContext([first, {"role": "user", "content": "I am 88."}])
    _, up, server = await _run(
        [
            LLMContextFrame(context),
            _response_created(),
            LLMMessagesUpdateFrame([first]),
            SleepFrame(sleep=0.05),
            _error("item_delete_in_progress"),
            _response_done(),
            _response_done(),
        ]
    )

    item_id = _items(server)[1]["id"]
    deleted = [event["item_id"] for event in server.events("conversation.item.delete")]
    assert deleted == [item_id, item_id]
    assert _of_type(up, ErrorFrame) == []


@pytest.mark.asyncio
async def test_reading_an_item_back_is_refused():
    with pytest.raises(NotImplementedError):
        await _service().retrieve_conversation_item("item")


# ---------------------------------------------------------------------------
# Errors and connections
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_an_error_event_leaves_the_session_running():
    down, up, server = await _run(
        [
            _error("item_too_large", "The item is too large."),
            _response_created(),
            _item_added(),
            _transcript("Still here. "),
            _response_done(),
        ]
    )

    (error,) = _of_type(up, ErrorFrame)
    assert error.error == "Fish Audio error (item_too_large): The item is too large."
    assert not error.category.is_permanent
    assert _spoken(down) == "Still here. "
    assert server.connects == 1


@pytest.mark.asyncio
async def test_an_event_it_cannot_read_leaves_the_session_running():
    unreadable = {"type": "response.done", "response": "not a response"}
    reply = [_response_created(), _item_added(), _transcript("Still here. "), _response_done()]
    down, up, server = await _run([unreadable, *reply])

    assert _spoken(down) == "Still here. "
    assert _of_type(up, ErrorFrame) == []
    assert server.connects == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "status, code, category, reason",
    [
        (401, "invalid_api_key", ErrorCategory.AUTHENTICATION, "key is missing or invalid"),
        (402, "insufficient_credit", ErrorCategory.QUOTA, "out of API credit"),
        (403, "forbidden", ErrorCategory.AUTHORIZATION, "key does not have access"),
        (429, "concurrency_limit", ErrorCategory.RATE_LIMIT, "limit of concurrent requests"),
        (503, "unavailable", ErrorCategory.SERVER, "Refused"),
    ],
)
async def test_a_refused_connection_says_why(status, code, category, reason):
    server = FakeFishServer(refusals=[_refusal(status, code)])
    errors = []
    service = _service()

    @service.event_handler("on_error")
    async def on_error(service, error):
        errors.append(error)

    await _run([], service, server)

    (error,) = errors
    assert f"HTTP {status}" in error.error
    assert reason in error.error
    assert code in error.error
    assert error.category == category


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "code, during_setup, usable",
    [
        ("session_too_large", True, False),
        ("session_too_large", False, True),
        # The server closes the connection, and the service tries again.
        ("no_free_session", True, True),
    ],
)
async def test_a_session_whose_settings_are_refused_is_unusable(code, during_setup, usable):
    service = _service()
    server = FakeFishServer()
    frames = []
    if during_setup:
        server.answers = {"session.update": [_error(code)]}
    else:
        frames.append(_error(code))
    await _run(frames, service, server)
    assert service.is_usable == usable


@pytest.mark.asyncio
@pytest.mark.parametrize("status, connects", [(503, 2), (401, 1)])
async def test_retries_the_first_connection(fast_backoff, status, connects):
    service = _service()
    server = FakeFishServer(refusals=[_refusal(status, "refused")])
    await _run([_request(), SleepFrame(sleep=2)], service, server)

    assert server.connects == connects
    assert service.is_usable == (connects == 2)
    assert len(server.events("response.create")) == connects - 1


@pytest.mark.asyncio
async def test_retries_the_connection_after_a_reset(fast_backoff):
    async def start_over(params: FunctionCallParams):
        await params.llm.reset_conversation()
        await params.result_callback("done")

    service = _service()
    service.register_function("start_over", start_over)
    server = FakeFishServer(refusals=[None, _refusal(503, "unavailable")])
    await _run([_request(), *_function_call("start_over"), SleepFrame(sleep=2)], service, server)

    assert server.connects == 3
    assert _texts(server)[-1] == "Where is my order?"


@pytest.mark.asyncio
@pytest.mark.parametrize("ending", [CLOSE, DROP])
async def test_reconnects_with_the_conversation(fast_backoff, ending):
    context = LLMContext([{"role": "user", "content": "My name is Otto."}])
    _, up, server = await _run(
        [
            LLMContextFrame(context),
            _response_created(),
            _response_done(),
            ending,
            SleepFrame(sleep=2),
        ]
    )

    assert server.connects == 2
    assert _texts(server) == ["My name is Otto."] * 2
    # No reply was cut off, so the new session isn't asked for one.
    assert len(server.events("response.create")) == 1
    assert _of_type(up, ErrorFrame) == []


@pytest.mark.asyncio
async def test_asks_again_for_a_reply_the_connection_cut_off(fast_backoff):
    context = LLMContext([{"role": "user", "content": "Count."}])
    down, _, server = await _run(
        [
            LLMContextFrame(context),
            _response_created(),
            _item_added(),
            _transcript("one two three. "),
            _audio(4 / CHARS_PER_SEC),
            CLOSE,
            SleepFrame(sleep=2),
        ]
    )

    assert server.connects == 2
    assert _spoken(down) == "one "
    assert len(_of_type(down, TTSStoppedFrame)) == 1
    assert (
        server.sent_types("conversation.item.create", "response.create")
        == [
            "conversation.item.create",
            "response.create",
        ]
        * 2
    )


@pytest.mark.asyncio
async def test_a_reply_after_a_cancelled_one_was_cut_off_is_recorded_to_its_end(fast_backoff):
    frames = [*_speech("one two three. ", 0), InterruptionFrame(), CLOSE, SleepFrame(sleep=2)]
    down, _, _ = await _run([*frames, *_reply("Still here. ")])
    assert _spoken(down) == "Still here. "


@pytest.mark.asyncio
async def test_a_reply_owed_when_the_connection_dropped_is_asked_for_once(fast_backoff):
    next_task = [{"role": "developer", "content": "Ask for the number of guests."}]
    note = [{"role": "developer", "content": "The terrace is closed."}]
    server = await _run_with_context(
        LLMContext([{"role": "user", "content": "Book a table."}]),
        [
            *_speech("Give me a second. ", 0.5),
            *_call("log"),
            # The reply to this waits for the end of the current one.
            LLMMessagesAppendFrame(next_task, run_llm=True),
            CLOSE,
            SleepFrame(sleep=2),
            _response_created(),
            LLMMessagesAppendFrame(note, run_llm=False),
            _response_done(),
        ],
        _service_with_functions(),
    )
    assert server.connects == 2
    assert len(server.events("response.create")) == 2


@pytest.mark.asyncio
async def test_a_new_session_is_told_of_its_own_items_only(fast_backoff):
    first = {"role": "user", "content": "My name is Otto."}
    context = LLMContext([first, {"role": "user", "content": "I am 88."}])
    _, _, server = await _run(
        [
            LLMContextFrame(context),
            _response_created(),
            _response_done(),
            CLOSE,
            SleepFrame(sleep=2),
            LLMMessagesUpdateFrame([first]),
        ]
    )

    item_id = _items(server)[-1]["id"]
    deleted = [event["item_id"] for event in server.events("conversation.item.delete")]
    assert deleted == [item_id]


@pytest.mark.asyncio
async def test_the_first_reply_can_be_cut_off_before_there_is_a_context(fast_backoff):
    down, _, server = await _run(
        [
            *_speech("Yes. ", 0),
            CLOSE,
            SleepFrame(sleep=2),
            *_speech("Hello? ", 0.5),
            _response_done(),
        ]
    )
    assert server.connects == 2
    assert _spoken(down) == "Hello? "


@pytest.mark.asyncio
async def test_a_session_started_after_a_first_reply_was_cut_off_gets_the_context(fast_backoff):
    context = LLMContext([{"role": "developer", "content": "Be kind."}])
    frames = [_user_spoke(), *_speech("Yes. ", 0), CLOSE, SleepFrame(sleep=2)]
    server = await _run_with_context(context, frames, agent_first=False)
    # The reply is asked for again.
    assert _sent(server) == ["item", "create"]


@pytest.mark.asyncio
async def test_asks_again_for_a_reply_cut_off_with_a_result_to_send(fast_backoff):
    _, _, server = await _run(
        [
            _request(),
            *_speech("I will note that down. ", 0.5),
            *_call("log"),
            SleepFrame(sleep=0.5),
            CLOSE,
            SleepFrame(sleep=2),
            *_reply("I noted that down. "),
        ],
        _service_with_functions(),
    )
    # The result that was held back is in the context the new session got.
    assert _sent(server) == ["item", "create"] * 2


@pytest.mark.asyncio
async def test_a_new_session_gets_what_was_said_before_a_result_ahead_of_the_call(fast_backoff):
    greeting = {"role": "assistant", "content": "Hi."}
    function = {"name": "pay", "arguments": "{}"}
    calls = [{"id": CALL, "type": "function", "function": function}]
    call = {"role": "assistant", "tool_calls": calls}
    result = {"role": "tool", "tool_call_id": CALL, "content": "paid"}
    request = {"role": "user", "content": "Pay my bill."}
    follow_up = {"role": "user", "content": "And the next one."}

    # The function call arrives before the transcript of the request.
    context = LLMContext([greeting, call, result, request])
    _, _, server = await _run([LLMContextFrame(context), _response_created(), CLOSE, SleepFrame(2)])
    kinds = [item.get("role") or item["type"] for item in _items(server)]
    assert kinds == ["assistant", "user", "function_call", "function_call_output"] * 2
    assert context.get_messages() == [greeting, call, result, request]

    # So does the end of what the agent said while the function ran, but not its reply.
    filler = {"role": "assistant", "content": "One moment."}
    reply = {"role": "assistant", "content": "It is paid."}
    context = LLMContext([call, result, request, filler, reply, call, result, follow_up, reply])
    _, _, server = await _run([LLMContextFrame(context)])
    kinds = [item.get("role") or item["type"] for item in _items(server)]
    results = ["function_call", "function_call_output"]
    assert kinds == ["user", "assistant", *results, "assistant", "user", *results, "assistant"]

    # What the user says after a request that comes first stays where it is.
    context = LLMContext([request, call, result, follow_up])
    _, _, server = await _run([LLMContextFrame(context)])
    kinds = [item.get("role") or item["type"] for item in _items(server)]
    assert kinds == ["user", "function_call", "function_call_output", "user"]


@pytest.mark.asyncio
async def test_a_function_that_runs_across_a_reconnect_is_not_called_again(fast_backoff):
    async def get_status(params: FunctionCallParams):
        await asyncio.sleep(3)
        await params.result_callback({"status": "shipped"})

    service = _service()
    service.register_function("get_status", get_status)
    context = LLMContext([{"role": "user", "content": "Where is my order?"}])
    _, _, server = await _run(
        [
            LLMContextFrame(context),
            *_function_call("get_status"),
            # The agent says that it is still working on it.
            _response_created(),
            CLOSE,
            SleepFrame(sleep=5),
        ],
        service,
    )

    assert server.connects == 2
    assert len(server.events("response.create")) == 1
    assert "shipped" in _texts(server)[-1]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "refusals, connects",
    [
        # Three reconnects, each refused for a reason that may pass.
        ([None] + [_refusal(503, "unavailable")] * 3, 4),
        # A key that no longer works isn't tried again.
        ([None, _refusal(401, "invalid_api_key")], 2),
    ],
)
async def test_reconnecting_ends_with_a_permanent_error(fast_backoff, refusals, connects):
    service = _service()
    server = FakeFishServer(refusals=refusals)
    await _run([CLOSE, SleepFrame(sleep=6)], service, server)

    assert server.connects == connects
    assert not service.is_usable


@pytest.mark.asyncio
async def test_a_completed_reply_renews_the_reconnects(fast_backoff):
    service = _service()
    session = [_response_created(), _response_done(), CLOSE, SleepFrame(sleep=1)]
    _, _, server = await _run(session * 5, service)

    assert server.connects == 6
    assert service.is_usable
