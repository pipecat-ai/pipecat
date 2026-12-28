#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for SonioxOmnioLLMService against a fake Omnio server."""

import asyncio
import base64
import json
import time

import pytest
import websockets
from loguru import logger
from websockets.asyncio.server import serve

from pipecat.adapters.llm.schemas.function_schema import FunctionSchema
from pipecat.adapters.llm.schemas.tools_schema import ToolsSchema
from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    CancelFrame,
    ErrorFrame,
    FunctionCallResultFrame,
    InputAudioRawFrame,
    InputTextRawFrame,
    InterimTranscriptionFrame,
    InterruptionFrame,
    LLMContextFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMMessagesAppendFrame,
    LLMMessagesTransformFrame,
    LLMMessagesUpdateFrame,
    LLMServiceKind,
    LLMServiceMetadataFrame,
    LLMSetToolsFrame,
    LLMTextFrame,
    LLMUpdateSettingsFrame,
    ProposedUserStartedSpeakingFrame,
    ProposedUserStoppedSpeakingFrame,
    TextType,
    TranscriptionFrame,
    TTSAudioRawFrame,
    TTSStartedFrame,
    TTSStoppedFrame,
    TTSTextFrame,
)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineParams
from pipecat.processors.aggregators.llm_context import LLMContext, LLMSpecificMessage
from pipecat.processors.aggregators.llm_response_universal import LLMContextAggregatorPair
from pipecat.processors.frame_processor import FrameDirection
from pipecat.services.llm_service import FunctionCallParams
from pipecat.services.soniox.omnio import llm as omnio_llm
from pipecat.services.soniox.omnio import playback
from pipecat.services.soniox.omnio.frames import (
    SonioxOmnioEventFrame,
    SonioxOmnioPlaybackFrame,
    SonioxOmnioStateFrame,
)
from pipecat.services.soniox.omnio.llm import SonioxOmnioLLMService
from pipecat.tests.utils import SleepFrame, run_test
from pipecat.transcriptions.language import Language
from pipecat.turns.user_start import ExternalUserTurnStartStrategy
from pipecat.turns.user_stop import ExternalUserTurnStopStrategy
from pipecat.utils.errors import ErrorCategory

READY = {"type": "interaction_ready", "interaction_id": "int_1", "output_sample_rate": 24000}


def _server(
    captured: dict,
    *,
    after_create: list[dict | float] | None = None,
    ready_delay: float = 0.0,
    ready: dict = READY,
    answer_stop: bool = True,
    before_ended: list[dict] | None = None,
    echo_user_text: bool = False,
):
    """Build a fake Omnio server.

    ``create`` is answered with ``ready`` (after ``ready_delay``),
    then ``after_create``, where a number is a pause in seconds. ``stop`` is
    answered with ``before_ended``, then ``interaction_ended`` (unless
    ``answer_stop`` is False). Like the real server, it never closes the socket
    itself, so the client has to. With ``echo_user_text``, ``user_text`` is
    answered as Omnio does: heard, then its typed ``user_input``.
    """
    captured.update(messages=[], received_at=[], audio=[], connections=0, auth=None, closed_at=None)

    async def handler(ws):
        captured["connections"] += 1
        captured["auth"] = ws.request.headers.get("Authorization")
        try:
            async for message in ws:
                if isinstance(message, bytes):
                    captured["audio"].append(message)
                    continue
                msg = json.loads(message)
                captured["messages"].append(msg)
                captured["received_at"].append(time.monotonic())
                if msg["type"] == "create":
                    await asyncio.sleep(ready_delay)
                    for reply in [ready, *(after_create or [])]:
                        if isinstance(reply, float):
                            await asyncio.sleep(reply)
                        else:
                            await ws.send(json.dumps(reply))
                elif msg["type"] == "user_text" and echo_user_text:
                    for reply in [_hearing(msg["text"]), _input(msg["text"], typed=True)]:
                        await ws.send(json.dumps(reply))
                elif msg["type"] == "stop" and answer_stop:
                    for reply in before_ended or []:
                        await ws.send(json.dumps(reply))
                    await ws.send(
                        json.dumps({"type": "interaction_ended", "reason": "client_stop"})
                    )
        except websockets.ConnectionClosed:
            pass
        captured["closed_at"] = time.monotonic()

    return handler


def _service(server, **kwargs) -> SonioxOmnioLLMService:
    port = next(iter(server.sockets)).getsockname()[1]
    return SonioxOmnioLLMService(api_key="test-key", base_url=f"ws://127.0.0.1:{port}", **kwargs)


SYSTEM = {"role": "system", "content": "Be brief."}


def _context(**kwargs) -> LLMContext:
    return LLMContext([SYSTEM], **kwargs)


def _sent_types(captured: dict) -> list[str]:
    return [m["type"] for m in captured["messages"]]


def _errors(up_frames) -> list[ErrorFrame]:
    return [f for f in up_frames if isinstance(f, ErrorFrame)]


@pytest.fixture
def warnings():
    messages: list[str] = []
    sink_id = logger.add(lambda m: messages.append(m.record["message"]), level="WARNING")
    yield messages
    logger.remove(sink_id)


@pytest.mark.asyncio
async def test_first_context_connects_and_sends_create():
    """The create comes from the context, the default model and voice, and the pipeline rates."""
    weather = FunctionSchema(
        name="get_weather",
        description="Get the weather.",
        properties={"city": {"type": "string"}},
        required=["city"],
    )
    context = LLMContext(
        [
            {"role": "system", "content": "Be brief."},
            {"role": "user", "content": "Hi."},
            {"role": "assistant", "content": "Hello!"},
        ],
        tools=ToolsSchema(standard_tools=[weather]),
    )
    captured: dict = {}
    async with serve(_server(captured), "127.0.0.1", 0) as server:
        service = _service(server, settings=SonioxOmnioLLMService.Settings(tool_timeout_secs=30))
        await run_test(
            service,
            frames_to_send=[LLMContextFrame(context=context), SleepFrame(sleep=0.2)],
            pipeline_params=PipelineParams(audio_in_sample_rate=8000, audio_out_sample_rate=48000),
        )

    assert captured["connections"] == 1
    assert captured["auth"] == "Bearer test-key"
    create = captured["messages"][0]
    assert create == {
        "type": "create",
        "model": "omnio-v1",
        "voice": "Emma",
        "instructions": "Be brief.",
        "tools": [
            {
                "type": "function",
                "name": "get_weather",
                "description": "Get the weather.",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"],
                },
                "timeout_seconds": 30,
            }
        ],
        "input_audio_format": "pcm_s16le",
        "input_sample_rate": 8000,
        "output_audio_format": "pcm_s16le",
        "output_sample_rate": 48000,
        "return_timestamps": True,
        "history": [
            {"type": "user_input", "text": "Hi."},
            {"type": "agent_output", "text": "Hello!"},
        ],
    }


@pytest.mark.asyncio
async def test_create_carries_the_settings_and_the_settings_instruction_wins():
    """Given settings go into create; system_instruction replaces the context's system message."""
    settings = SonioxOmnioLLMService.Settings(
        system_instruction="From settings.",
        voice="Daniel",
        speed=1.1,
        opening={"mode": "agent", "text": "Hello."},
        typing_enabled=True,
        initial_state={"cart": None},
    )
    captured: dict = {}
    async with serve(_server(captured), "127.0.0.1", 0) as server:
        await run_test(
            _service(server, settings=settings),
            frames_to_send=[LLMContextFrame(context=_context()), SleepFrame(sleep=0.2)],
        )

    create = captured["messages"][0]
    assert create["instructions"] == "From settings."
    assert create["voice"] == "Daniel"
    assert create["speed"] == 1.1
    assert create["opening"] == {"mode": "agent", "text": "Hello."}
    assert create["typing_enabled"] is True
    assert create["initial_state"] == {"cart": None}
    assert "tools" not in create and "history" not in create and "timezone" not in create


@pytest.mark.asyncio
async def test_no_instructions_is_an_error_and_nothing_connects():
    captured: dict = {}
    async with serve(_server(captured), "127.0.0.1", 0) as server:
        _, up_frames = await run_test(
            _service(server),
            frames_to_send=[LLMContextFrame(context=LLMContext()), SleepFrame(sleep=0.1)],
        )

    assert captured["connections"] == 0
    assert "instructions" in _errors(up_frames)[0].error


@pytest.mark.asyncio
async def test_nothing_connects_before_the_first_context():
    captured: dict = {}
    async with serve(_server(captured), "127.0.0.1", 0) as server:
        await run_test(
            _service(server),
            frames_to_send=[
                InputAudioRawFrame(audio=b"\x00" * 320, sample_rate=16000, num_channels=1),
                SleepFrame(sleep=0.1),
            ],
        )

    assert captured["connections"] == 0


@pytest.mark.asyncio
async def test_an_interruption_during_the_connect_does_not_stop_it(monkeypatch):
    real_connect = omnio_llm.websocket_connect

    async def slow_connect(**kwargs):
        await asyncio.sleep(0.2)
        return await real_connect(**kwargs)

    monkeypatch.setattr(omnio_llm, "websocket_connect", slow_connect)
    captured: dict = {}
    async with serve(_server(captured), "127.0.0.1", 0) as server:
        await run_test(
            _service(server),
            frames_to_send=[
                LLMContextFrame(context=_context()),
                SleepFrame(sleep=0.05),
                InterruptionFrame(),
                SleepFrame(sleep=0.5),
            ],
        )

    assert _sent_types(captured)[0] == "create"


@pytest.mark.asyncio
async def test_typed_text_and_events_before_ready_are_sent_once_ready_in_order():
    captured: dict = {}
    async with serve(_server(captured, ready_delay=0.3), "127.0.0.1", 0) as server:
        await run_test(
            _service(server),
            frames_to_send=[
                LLMContextFrame(context=_context()),
                SleepFrame(sleep=0.05),
                InputTextRawFrame(text="hello"),
                SonioxOmnioEventFrame(content="Clicked.", source="user"),
                SleepFrame(sleep=0.5),
            ],
        )

    assert _sent_types(captured) == ["create", "user_text", "event", "stop"]


@pytest.mark.asyncio
async def test_audio_is_dropped_until_ready_then_sent_binary_in_64k_chunks():
    early = b"\x01\x00" * 160
    late = bytes(range(256)) * 400  # 102,400 bytes
    captured: dict = {}
    async with serve(_server(captured, ready_delay=0.3), "127.0.0.1", 0) as server:
        await run_test(
            _service(server),
            frames_to_send=[
                LLMContextFrame(context=_context()),
                # Connected, with create sent, but not ready yet.
                SleepFrame(sleep=0.1),
                InputAudioRawFrame(audio=early, sample_rate=16000, num_channels=1),
                SleepFrame(sleep=0.4),
                InputAudioRawFrame(audio=late, sample_rate=16000, num_channels=1),
                SleepFrame(sleep=0.1),
            ],
        )

    assert [len(chunk) for chunk in captured["audio"]] == [65536, 102400 - 65536]
    assert b"".join(captured["audio"]) == late
    create = captured["messages"][0]
    assert create["input_sample_rate"] == 16000


async def _create_for(context: LLMContext, **kwargs) -> dict:
    captured: dict = {}
    async with serve(_server(captured), "127.0.0.1", 0) as server:
        await run_test(
            _service(server, **kwargs),
            frames_to_send=[LLMContextFrame(context=context), SleepFrame(sleep=0.1)],
        )
    return captured["messages"][0]


@pytest.mark.asyncio
async def test_trailing_developer_message_makes_omnio_speak_first_following_it():
    greet = {"role": "developer", "content": "Greet the user."}
    create = await _create_for(LLMContext([SYSTEM, greet]))

    assert create["opening"] == {"mode": "agent"}
    assert create["history"] == [
        {"type": "event", "source": "system", "content": "Greet the user."}
    ]


@pytest.mark.asyncio
async def test_opening_setting_wins_over_a_trailing_developer_message():
    greet = {"role": "developer", "content": "Greet the user."}
    settings = SonioxOmnioLLMService.Settings(opening={"mode": "user"})
    create = await _create_for(LLMContext([SYSTEM, greet]), settings=settings)

    assert create["opening"] == {"mode": "user"}


@pytest.mark.asyncio
async def test_a_trailing_specific_message_is_not_an_opening_request():
    user_event = {"type": "event", "source": "user", "content": "Clicked Pay."}
    messages = [SYSTEM, LLMSpecificMessage(llm="soniox-omnio", message=user_event)]
    create = await _create_for(LLMContext(messages))

    assert "opening" not in create
    assert create["history"] == [user_event]


@pytest.mark.asyncio
async def test_no_opening_without_a_trailing_developer_message():
    messages = [
        SYSTEM,
        {"role": "developer", "content": "Be kind."},
        {"role": "user", "content": "Hi."},
    ]
    create = await _create_for(LLMContext(messages))

    assert "opening" not in create


@pytest.mark.asyncio
async def test_unknown_and_unhandled_server_messages_are_ignored():
    after_create = [
        {"type": "event_recorded", "content": "Clicked.", "source": "user"},
        {"type": "tool_start", "call_id": "c1"},
        {"type": "something_new", "field": 1},
    ]
    captured: dict = {}
    async with serve(_server(captured, after_create=after_create), "127.0.0.1", 0) as server:
        _, up_frames = await run_test(
            _service(server),
            frames_to_send=[LLMContextFrame(context=_context()), SleepFrame(sleep=0.2)],
        )

    assert not _errors(up_frames)
    assert _sent_types(captured) == ["create", "stop"]


@pytest.mark.asyncio
async def test_on_agent_output_start_is_called_with_each_output_index():
    captured: dict = {}
    indexes: list[int] = []
    after_create = [_start(0), _start(1)]
    async with serve(_server(captured, after_create=after_create), "127.0.0.1", 0) as server:
        service = _service(server)

        @service.event_handler("on_agent_output_start")
        async def on_agent_output_start(service, output_index):
            indexes.append(output_index)

        await run_test(
            service, frames_to_send=[LLMContextFrame(context=_context()), SleepFrame(sleep=0.2)]
        )

    assert indexes == [0, 1]


@pytest.mark.asyncio
async def test_languages_are_sent_as_soniox_codes_each_once():
    create = await _create_for(
        _context(),
        settings=SonioxOmnioLLMService.Settings(
            language_hints=[Language.EN_US, Language.SL, Language.EN_GB],
            initial_language=Language.SL_SI,
        ),
    )

    assert create["language_hints"] == ["en", "sl"]
    assert create["initial_language"] == "sl"


@pytest.mark.asyncio
async def test_interaction_ready_calls_the_handler_with_the_interaction_id():
    captured: dict = {}
    ready: list[str] = []
    async with serve(_server(captured), "127.0.0.1", 0) as server:
        service = _service(server)

        @service.event_handler("on_interaction_ready")
        async def on_interaction_ready(service, interaction_id):
            ready.append(interaction_id)

        await run_test(
            service, frames_to_send=[LLMContextFrame(context=_context()), SleepFrame(sleep=0.2)]
        )

    assert ready == ["int_1"]


@pytest.mark.asyncio
async def test_interaction_ended_calls_the_handler_and_the_client_closes():
    """An interaction the server ends is reported, and the client closes the socket itself."""
    ended = {"type": "interaction_ended", "reason": "max_duration", "message": "Too long."}
    captured: dict = {}
    calls: list[tuple] = []
    async with serve(_server(captured, after_create=[ended]), "127.0.0.1", 0) as server:
        service = _service(server)

        @service.event_handler("on_interaction_ended")
        async def on_interaction_ended(service, reason, message):
            calls.append((reason, message))

        t0 = time.monotonic()
        _, up_frames = await run_test(
            service, frames_to_send=[LLMContextFrame(context=_context()), SleepFrame(sleep=0.3)]
        )

    assert calls == [("max_duration", "Too long.")]
    assert captured["closed_at"] - t0 < 0.3
    assert _sent_types(captured) == ["create"]
    [error] = _errors(up_frames)
    assert "max_duration" in error.error


@pytest.mark.asyncio
async def test_interaction_ended_while_an_output_plays_stops_the_reports():
    ended = {"type": "interaction_ended", "reason": "max_duration"}
    captured: dict = {}
    after_create = [*_output(0, "One.", 2.0), 0.6, ended]
    async with serve(_server(captured, after_create=after_create), "127.0.0.1", 0) as server:
        service = _service(server, playout_delay_secs=0.05)

        @service.event_handler("on_interaction_ready")
        async def on_interaction_ready(service, interaction_id):
            await service.queue_frame(BotStartedSpeakingFrame(), FrameDirection.UPSTREAM)

        _, up_frames = await run_test(
            service,
            frames_to_send=[LLMContextFrame(context=_context()), SleepFrame(sleep=1.2)],
        )

    assert _positions(captured)
    [error] = _errors(up_frames)
    assert "max_duration" in error.error


@pytest.mark.asyncio
async def test_error_pushes_one_error_frame():
    error = {
        "type": "error",
        "error_code": 500,
        "error_type": "internal_error",
        "error_message": "Something broke.",
        "request_id": "int_1",
    }
    ended = {"type": "interaction_ended", "reason": "server_error"}
    captured: dict = {}
    async with serve(_server(captured, after_create=[error, ended]), "127.0.0.1", 0) as server:
        _, up_frames = await run_test(
            _service(server),
            frames_to_send=[LLMContextFrame(context=_context()), SleepFrame(sleep=0.2)],
        )

    [frame] = _errors(up_frames)
    assert "internal_error" in frame.error and "int_1" in frame.error
    assert frame.category == ErrorCategory.SERVER
    assert captured["closed_at"] is not None


@pytest.mark.asyncio
async def test_rejected_message_warns_and_the_interaction_continues(warnings):
    rejected = {"type": "user_text_rejected", "reason": "typing_disabled", "message": "No."}
    captured: dict = {}
    async with serve(_server(captured, after_create=[rejected]), "127.0.0.1", 0) as server:
        _, up_frames = await run_test(
            _service(server),
            frames_to_send=[
                LLMContextFrame(context=_context()),
                SleepFrame(sleep=0.2),
                InputAudioRawFrame(audio=b"\x00" * 320, sample_rate=16000, num_channels=1),
                SleepFrame(sleep=0.1),
            ],
        )

    assert not _errors(up_frames)
    assert any("user_text_rejected" in w and "typing_disabled" in w for w in warnings)
    assert len(captured["audio"]) == 1
    assert _sent_types(captured) == ["create", "stop"]


@pytest.mark.asyncio
async def test_later_context_tools_and_settings_send_nothing(warnings):
    captured: dict = {}
    async with serve(_server(captured), "127.0.0.1", 0) as server:
        await run_test(
            _service(server),
            frames_to_send=[
                LLMContextFrame(context=_context()),
                SleepFrame(sleep=0.2),
                LLMContextFrame(context=LLMContext([{"role": "system", "content": "Other."}])),
                LLMSetToolsFrame(tools=ToolsSchema(standard_tools=[])),
                LLMUpdateSettingsFrame(delta=SonioxOmnioLLMService.Settings(voice="Daniel")),
                SleepFrame(sleep=0.1),
            ],
        )

    assert captured["connections"] == 1
    assert _sent_types(captured) == ["create", "stop"]
    assert any("tools" in w for w in warnings)
    assert any("voice" in w for w in warnings)


@pytest.mark.asyncio
async def test_stop_sends_stop_and_closes_after_interaction_ended():
    captured: dict = {}
    async with serve(_server(captured), "127.0.0.1", 0) as server:
        await run_test(
            _service(server),
            frames_to_send=[LLMContextFrame(context=_context()), SleepFrame(sleep=0.2)],
        )
        # run_test returns once the EndFrame is through, so stop has closed the socket.
        assert captured["closed_at"] is not None

    assert _sent_types(captured) == ["create", "stop"]


@pytest.mark.asyncio
async def test_stop_gives_up_waiting_for_interaction_ended(monkeypatch):
    monkeypatch.setattr(omnio_llm, "STOP_TIMEOUT_SECS", 0.2)
    captured: dict = {}
    async with serve(_server(captured, answer_stop=False), "127.0.0.1", 0) as server:
        await run_test(
            _service(server),
            frames_to_send=[LLMContextFrame(context=_context()), SleepFrame(sleep=0.2)],
        )
        assert captured["closed_at"] is not None

    assert _sent_types(captured) == ["create", "stop"]


@pytest.mark.asyncio
@pytest.mark.parametrize("code", [1001, 1011])
async def test_stop_does_not_wait_on_a_connection_the_server_dropped(code):
    async def handler(ws):
        await ws.recv()
        await ws.send(json.dumps(READY))
        await ws.close(code)

    async with serve(handler, "127.0.0.1", 0) as server:
        service = _service(server)
        start = time.monotonic()
        await run_test(
            service,
            frames_to_send=[LLMContextFrame(context=_context()), SleepFrame(sleep=0.2)],
        )

    assert time.monotonic() - start < omnio_llm.STOP_TIMEOUT_SECS


@pytest.mark.asyncio
@pytest.mark.parametrize("code", [1000, 1001, 1011])
async def test_a_connection_the_server_dropped_is_one_error(code):
    async def handler(ws):
        await ws.recv()
        await ws.send(json.dumps(READY))
        await ws.close(code)

    audio = InputAudioRawFrame(audio=b"\x00" * 320, sample_rate=16000, num_channels=1)
    async with serve(handler, "127.0.0.1", 0) as server:
        _, up_frames = await run_test(
            _service(server),
            frames_to_send=[
                LLMContextFrame(context=_context()),
                SleepFrame(sleep=0.2),
                audio,
                audio,
                InputTextRawFrame(text="hello"),
                SleepFrame(sleep=0.1),
            ],
        )

    [error] = _errors(up_frames)
    assert "Connection closed" in error.error


@pytest.mark.asyncio
async def test_cancel_closes_at_once_without_stop():
    captured: dict = {}
    async with serve(_server(captured), "127.0.0.1", 0) as server:
        await run_test(
            _service(server),
            frames_to_send=[
                LLMContextFrame(context=_context()),
                SleepFrame(sleep=0.2),
                CancelFrame(),
            ],
            send_end_frame=False,
        )
        await asyncio.sleep(0.1)
        assert captured["closed_at"] is not None

    assert _sent_types(captured) == ["create"]


#
# outputs and playback reports
#

OUTPUT_FRAMES = (
    LLMFullResponseStartFrame,
    TTSStartedFrame,
    LLMTextFrame,
    TTSTextFrame,
    TTSAudioRawFrame,
    TTSStoppedFrame,
    LLMFullResponseEndFrame,
)
ONE_OUTPUT = [
    "LLMFullResponseStartFrame",
    "TTSStartedFrame",
    "LLMTextFrame",
    "TTSAudioRawFrame",
    "TTSTextFrame",
    "TTSStoppedFrame",
    "LLMFullResponseEndFrame",
]


def _start(i: int) -> dict:
    return {"type": "agent_output_start", "output_index": i}


def _text(i: int, text: str) -> dict:
    return {"type": "agent_output_text", "output_index": i, "text": text}


def _audio(i: int, secs: float, text: str = "") -> dict:
    """An audio chunk, with timestamps for the characters of ``text`` spoken in it."""
    audio = bytes(round(secs * 24000) * 2)
    msg = {
        "type": "agent_output_audio",
        "output_index": i,
        "audio": base64.b64encode(audio).decode(),
    }
    if text:
        times = [secs * n / len(text) for n in range(len(text) + 1)]
        msg["timestamps"] = {
            "characters": list(text),
            "character_start_times_seconds": times[:-1],
            "character_end_times_seconds": times[1:],
        }
    return msg


def _text_end(i: int, text: str) -> dict:
    return {"type": "agent_output_text_end", "output_index": i, "text": text}


def _end(i: int) -> dict:
    return {"type": "agent_output_end", "output_index": i}


def _cancel(i: int, cause: str = "user") -> dict:
    return {"type": "agent_output_cancel", "output_index": i, "cause": cause}


def _heard(i: int, text: str) -> dict:
    return {"type": "agent_output_heard", "output_index": i, "text": text}


def _output(i: int, text: str, secs: float) -> list[dict]:
    """A whole output as the server sends it: text chunk, timed audio, complete text, end."""
    return [_start(i), _text(i, text), _audio(i, secs, text), _text_end(i, text), _end(i)]


def _output_frames(down_frames) -> list:
    return [f for f in down_frames if isinstance(f, OUTPUT_FRAMES)]


def _names(frames) -> list[str]:
    return [type(f).__name__ for f in frames]


def _shown_text(down_frames) -> list[str]:
    """The text pushed for display, as it arrives."""
    return [f.text for f in down_frames if isinstance(f, LLMTextFrame)]


def _positions(captured: dict) -> list[tuple[int, float, bool]]:
    return [
        (m["output_index"], m["played_s"], m["done"])
        for m in captured["messages"]
        if m["type"] == "position"
    ]


def _position_times(captured: dict) -> list[float]:
    return [
        t for m, t in zip(captured["messages"], captured["received_at"]) if m["type"] == "position"
    ]


@pytest.mark.asyncio
async def test_audio_is_stamped_with_the_sample_rate_omnio_reports():
    captured: dict = {}
    ready = {**READY, "output_sample_rate": 16000}
    after_create = _output(0, "Hi.", 0.1)
    async with serve(
        _server(captured, ready=ready, after_create=after_create), "127.0.0.1", 0
    ) as server:
        down_frames, _ = await run_test(
            _service(server),
            frames_to_send=[LLMContextFrame(context=_context()), SleepFrame(sleep=0.3)],
        )

    [audio] = [f for f in down_frames if isinstance(f, TTSAudioRawFrame)]
    assert audio.sample_rate == 16000


@pytest.mark.asyncio
async def test_spoken_text_goes_out_in_whole_words_across_audio_chunks():
    captured: dict = {}
    after_create = [
        _start(0),
        _text(0, "Hello there."),
        _audio(0, 0.1, "Hel"),
        _audio(0, 0.1, "lo the"),
        _audio(0, 0.1, "re."),
        _end(0),
    ]
    async with serve(_server(captured, after_create=after_create), "127.0.0.1", 0) as server:
        down_frames, _ = await run_test(
            _service(server),
            frames_to_send=[LLMContextFrame(context=_context()), SleepFrame(sleep=0.5)],
        )

    assert [f.text for f in down_frames if isinstance(f, TTSTextFrame)] == ["Hello ", "there."]


@pytest.mark.asyncio
async def test_spoken_text_without_spaces_goes_out_with_its_audio_and_survives_a_cancel():
    context = _context()
    aggregators = LLMContextAggregatorPair(context)
    captured: dict = {}
    after_create = [_start(0), _audio(0, 0.1, "你好我是"), _audio(0, 0.1, "助手"), 0.2, _cancel(0)]
    async with serve(_server(captured, after_create=after_create), "127.0.0.1", 0) as server:
        pipeline = Pipeline([aggregators.user(), _service(server), aggregators.assistant()])
        await run_test(
            pipeline,
            frames_to_send=[LLMContextFrame(context=context), SleepFrame(sleep=0.5)],
        )

    assert context.messages == [SYSTEM, {"role": "assistant", "content": "你好我是助手"}]


@pytest.mark.asyncio
async def test_output_frames_are_pushed_in_order():
    captured: dict = {}
    after_create = _output(0, "Hi there.", 0.1)
    async with serve(_server(captured, after_create=after_create), "127.0.0.1", 0) as server:
        down_frames, _ = await run_test(
            _service(server),
            frames_to_send=[LLMContextFrame(context=_context()), SleepFrame(sleep=0.3)],
        )

    frames = _output_frames(down_frames)
    assert _names(frames) == [*ONE_OUTPUT[:5], "TTSTextFrame", *ONE_OUTPUT[5:]]
    llm_text, audio, tts_texts = frames[2], frames[3], frames[4:6]
    assert llm_text.text == "Hi there." and llm_text.append_to_context is False
    assert [f.text for f in tts_texts] == ["Hi ", "there."]
    assert all(f.includes_inter_frame_spaces for f in tts_texts)
    assert all(f.text_type == TextType.SENTENCE for f in tts_texts)
    assert audio.sample_rate == 24000 and len(audio.audio) == 4800


@pytest.mark.asyncio
async def test_fixed_text_opening_is_shown_once():
    """A verbatim opening's text comes as one chunk and again as the complete text."""
    captured: dict = {}
    after_create = _output(0, "Hello, this is a test.", 0.1)
    async with serve(_server(captured, after_create=after_create), "127.0.0.1", 0) as server:
        down_frames, _ = await run_test(
            _service(server),
            frames_to_send=[LLMContextFrame(context=_context()), SleepFrame(sleep=0.3)],
        )

    assert _shown_text(down_frames) == ["Hello, this is a test."]


@pytest.mark.asyncio
async def test_complete_text_without_chunks_is_shown():
    captured: dict = {}
    after_create = [_start(0), _audio(0, 0.1), _text_end(0, "Hello."), _end(0)]
    async with serve(_server(captured, after_create=after_create), "127.0.0.1", 0) as server:
        down_frames, _ = await run_test(
            _service(server),
            frames_to_send=[LLMContextFrame(context=_context()), SleepFrame(sleep=0.3)],
        )

    assert _shown_text(down_frames) == ["Hello."]


@pytest.mark.asyncio
async def test_audio_and_text_before_start_wait_for_start():
    captured: dict = {}
    after_create = [_audio(0, 0.1), _text(0, "Hi."), 0.2, _start(0), _end(0)]
    async with serve(_server(captured, after_create=after_create), "127.0.0.1", 0) as server:
        down_frames, _ = await run_test(
            _service(server),
            frames_to_send=[LLMContextFrame(context=_context()), SleepFrame(sleep=0.5)],
        )

    assert _names(_output_frames(down_frames)) == [
        "LLMFullResponseStartFrame",
        "TTSStartedFrame",
        "TTSAudioRawFrame",
        "LLMTextFrame",
        "TTSStoppedFrame",
        "LLMFullResponseEndFrame",
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("report_done", [False, True])
async def test_next_output_waits_for_the_previous_done(report_done):
    captured: dict = {}
    after_create = [*_output(0, "One.", 0.2), *_output(1, "Two.", 0.2)]
    reports = [SonioxOmnioPlaybackFrame(output_index=0, played_secs=0.2, done=True)]
    async with serve(_server(captured, after_create=after_create), "127.0.0.1", 0) as server:
        down_frames, _ = await run_test(
            _service(server, auto_playback_reports=False),
            frames_to_send=[
                LLMContextFrame(context=_context()),
                SleepFrame(sleep=0.3),
                *(reports if report_done else []),
                SleepFrame(sleep=0.2),
            ],
        )

    if report_done:
        assert _names(_output_frames(down_frames)) == ONE_OUTPUT + ONE_OUTPUT
        assert _shown_text(down_frames) == ["One.", "Two."]
    else:
        assert _names(_output_frames(down_frames)) == ONE_OUTPUT
        assert _shown_text(down_frames) == ["One."]


@pytest.mark.asyncio
async def test_messages_about_finished_outputs_are_dropped():
    """Indexes may skip; anything about an index at or below a finished one is late."""
    captured: dict = {}
    after_create = [
        *_output(2, "Two.", 0.1),
        0.5,
        _text(2, "Late."),
        _start(1),
        _text(1, "Old."),
        _audio(1, 0.1),
    ]
    async with serve(_server(captured, after_create=after_create), "127.0.0.1", 0) as server:
        down_frames, _ = await run_test(
            _service(server, auto_playback_reports=False),
            frames_to_send=[
                LLMContextFrame(context=_context()),
                SleepFrame(sleep=0.2),
                SonioxOmnioPlaybackFrame(output_index=2, played_secs=0.1, done=True),
                SleepFrame(sleep=0.6),
            ],
        )

    assert _names(_output_frames(down_frames)) == ONE_OUTPUT
    assert _shown_text(down_frames) == ["Two."]
    assert _positions(captured) == [(2, 0.1, True)]


@pytest.mark.asyncio
async def test_auto_reports_grow_and_end_with_one_done(monkeypatch):
    """With no transport to start the clock, it starts after the timeout (here at once)."""
    monkeypatch.setattr(playback, "CLOCK_START_TIMEOUT_SECS", 0.0)
    captured: dict = {}
    async with serve(
        _server(captured, after_create=_output(0, "Hi.", 0.6)), "127.0.0.1", 0
    ) as server:
        await run_test(
            _service(server, playout_delay_secs=0.05),
            frames_to_send=[LLMContextFrame(context=_context()), SleepFrame(sleep=1.0)],
        )

    positions = _positions(captured)
    assert [p for p in positions if p[2]] == [(0, 0.6, True)]
    assert positions[-1] == (0, 0.6, True)
    progress = [p[1] for p in positions[:-1]]
    assert progress and progress == sorted(set(progress)) and progress[-1] < 0.6
    done_after = _position_times(captured)[-1] - captured["received_at"][0]
    assert 0.6 + 0.05 <= done_after < 0.6 + 0.05 + 0.3


@pytest.mark.asyncio
async def test_bot_started_speaking_starts_the_clock():
    captured: dict = {}
    bot_started_at: list[float] = []
    after_create = _output(0, "Hi.", 1.0)
    async with serve(_server(captured, after_create=after_create), "127.0.0.1", 0) as server:
        service = _service(server, playout_delay_secs=0.05)

        @service.event_handler("on_interaction_ready")
        async def on_interaction_ready(service, interaction_id):
            await asyncio.sleep(0.3)
            bot_started_at.append(time.monotonic())
            await service.queue_frame(BotStartedSpeakingFrame(), FrameDirection.UPSTREAM)

        await run_test(
            service,
            frames_to_send=[LLMContextFrame(context=_context()), SleepFrame(sleep=1.6)],
        )

    times = _position_times(captured)
    # Without the frame, the clock would start CLOCK_START_TIMEOUT_SECS after the audio.
    assert 0.25 + 0.05 <= times[0] - bot_started_at[0] < 0.25 + 0.05 + 0.2
    assert 1.0 + 0.05 <= times[-1] - bot_started_at[0] < 1.0 + 0.05 + 0.2
    assert _positions(captured)[-1] == (0, 1.0, True)


@pytest.mark.asyncio
async def test_app_reports_are_sent_and_checked():
    """Reports go back, past the audio, after done, or on an unknown or held output are dropped."""
    captured: dict = {}
    after_create = [*_output(0, "One.", 0.5), _start(1), _text(1, "Two."), _audio(1, 0.5)]

    def report(i, played_s, done=False):
        return SonioxOmnioPlaybackFrame(output_index=i, played_secs=played_s, done=done)

    async with serve(_server(captured, after_create=after_create), "127.0.0.1", 0) as server:
        down_frames, _ = await run_test(
            _service(server, auto_playback_reports=False),
            frames_to_send=[
                LLMContextFrame(context=_context()),
                SleepFrame(sleep=0.3),
                report(0, 0.2),
                report(0, 0.1),
                report(0, 0.9),
                report(0, 0.5),
                report(7, 0.1),
                report(1, 0.1),
                report(0, 0.5, done=True),
                report(0, 0.5, done=True),
                SleepFrame(sleep=0.1),
                report(1, 0.2),
                SleepFrame(sleep=0.1),
            ],
        )

    assert _positions(captured) == [
        (0, 0.2, False),
        (0, 0.5, False),
        (0, 0.5, True),
        (1, 0.2, False),
    ]
    assert _shown_text(down_frames) == ["One.", "Two."]
    assert not any(isinstance(f, SonioxOmnioPlaybackFrame) for f in down_frames)


@pytest.mark.asyncio
async def test_app_done_before_the_output_ends_counts_as_progress():
    captured: dict = {}
    after_create = [_start(0), _text(0, "One."), _audio(0, 0.5), 0.4, _text_end(0, "One."), _end(0)]

    def report(played_s, done):
        return SonioxOmnioPlaybackFrame(output_index=0, played_secs=played_s, done=done)

    async with serve(_server(captured, after_create=after_create), "127.0.0.1", 0) as server:
        down_frames, _ = await run_test(
            _service(server, auto_playback_reports=False),
            frames_to_send=[
                LLMContextFrame(context=_context()),
                SleepFrame(sleep=0.2),
                report(0.3, done=True),
                SleepFrame(sleep=0.5),
                report(0.5, done=True),
                SleepFrame(sleep=0.1),
            ],
        )

    assert _positions(captured) == [(0, 0.3, False), (0, 0.5, True)]
    assert any(isinstance(f, TTSStoppedFrame) for f in down_frames)


@pytest.mark.asyncio
async def test_app_reports_are_ignored_with_a_warning_in_auto_mode(warnings):
    captured: dict = {}
    after_create = _output(0, "One.", 0.2)
    async with serve(_server(captured, after_create=after_create), "127.0.0.1", 0) as server:
        await run_test(
            _service(server),
            frames_to_send=[
                LLMContextFrame(context=_context()),
                SleepFrame(sleep=0.2),
                SonioxOmnioPlaybackFrame(output_index=0, played_secs=0.2, done=True),
                SleepFrame(sleep=0.1),
            ],
        )

    assert _positions(captured) == []
    assert any("SonioxOmnioPlaybackFrame" in w for w in warnings)


@pytest.mark.asyncio
async def test_cancel_sends_the_last_app_report_as_done_and_releases_the_next_output():
    captured: dict = {}
    after_create = [
        _start(0),
        _text(0, "One."),
        _audio(0, 1.0, "One."),
        _start(1),
        _text(1, "Two."),
        0.4,
        _cancel(0),
    ]
    async with serve(_server(captured, after_create=after_create), "127.0.0.1", 0) as server:
        down_frames, _ = await run_test(
            _service(server, auto_playback_reports=False),
            frames_to_send=[
                LLMContextFrame(context=_context()),
                SleepFrame(sleep=0.2),
                SonioxOmnioPlaybackFrame(output_index=0, played_secs=0.3),
                SleepFrame(sleep=0.5),
            ],
        )

    assert _positions(captured) == [(0, 0.3, False), (0, 0.3, True)]
    assert _names(_output_frames(down_frames)) == [
        "LLMFullResponseStartFrame",
        "TTSStartedFrame",
        "LLMTextFrame",
        "TTSAudioRawFrame",
        "TTSStoppedFrame",
        "LLMFullResponseEndFrame",
        "LLMFullResponseStartFrame",
        "TTSStartedFrame",
        "LLMTextFrame",
    ]


@pytest.mark.asyncio
async def test_cancel_sends_the_played_position_as_done_and_releases_the_next_output(monkeypatch):
    monkeypatch.setattr(playback, "CLOCK_START_TIMEOUT_SECS", 0.0)
    captured: dict = {}
    after_create = [_start(0), _audio(0, 2.0), _start(1), _text(1, "Two."), 0.7, _cancel(0)]
    async with serve(_server(captured, after_create=after_create), "127.0.0.1", 0) as server:
        down_frames, _ = await run_test(
            _service(server, playout_delay_secs=0.05),
            frames_to_send=[LLMContextFrame(context=_context()), SleepFrame(sleep=1.0)],
        )

    positions = _positions(captured)
    done = [p for p in positions if p[2]]
    assert len(done) == 1 and done[0][0] == 0
    assert positions[-1] == done[0]
    assert positions[-2][1] <= done[0][1] == pytest.approx(0.7 - 0.05, abs=0.1)
    assert _shown_text(down_frames) == ["Two."]


@pytest.mark.asyncio
async def test_cancel_of_a_held_output_drops_its_frames_and_reports_zero():
    captured: dict = {}
    after_create = [*_output(0, "One.", 0.2), _start(1), _text(1, "Two."), _cancel(1)]
    async with serve(_server(captured, after_create=after_create), "127.0.0.1", 0) as server:
        down_frames, up_frames = await run_test(
            _service(server, auto_playback_reports=False),
            frames_to_send=[
                LLMContextFrame(context=_context()),
                SleepFrame(sleep=0.2),
                SonioxOmnioPlaybackFrame(output_index=0, played_secs=0.2, done=True),
                SleepFrame(sleep=0.1),
            ],
        )

    assert _positions(captured) == [(1, 0.0, True), (0, 0.2, True)]
    assert _shown_text(down_frames) == ["One."]
    assert not any(isinstance(f, InterruptionFrame) for f in [*down_frames, *up_frames])


@pytest.mark.asyncio
async def test_cancel_of_an_unseen_output_reports_it_done():
    captured: dict = {}
    async with serve(_server(captured, after_create=[_cancel(3)]), "127.0.0.1", 0) as server:
        down_frames, up_frames = await run_test(
            _service(server),
            frames_to_send=[LLMContextFrame(context=_context()), SleepFrame(sleep=0.2)],
        )

    assert _positions(captured) == [(3, 0.0, True)]
    assert not any(isinstance(f, InterruptionFrame) for f in [*down_frames, *up_frames])


#
# interruptions and the heard text
#


def _interrupted_names(frames) -> list[str]:
    return _names(f for f in frames if isinstance(f, (*OUTPUT_FRAMES, InterruptionFrame)))


@pytest.mark.asyncio
async def test_cancel_of_a_playing_output_interrupts_before_ending_it():
    """The interruption flushes the output's audio, then it ends and the next is released."""
    captured: dict = {}
    after_create = [
        _start(0),
        _text(0, "One two three."),
        _audio(0, 1.0, "One two three."),
        *_output(1, "Next.", 0.1),
        0.3,
        _cancel(0),
        _heard(0, "One two"),
    ]
    async with serve(_server(captured, after_create=after_create), "127.0.0.1", 0) as server:
        down_frames, up_frames = await run_test(
            _service(server, auto_playback_reports=False),
            frames_to_send=[
                LLMContextFrame(context=_context()),
                SleepFrame(sleep=0.2),
                SonioxOmnioPlaybackFrame(output_index=0, played_secs=0.2),
                SleepFrame(sleep=0.5),
            ],
        )

    assert _interrupted_names(down_frames) == [
        *ONE_OUTPUT[:5],
        "InterruptionFrame",
        "TTSStoppedFrame",
        "LLMFullResponseEndFrame",
        *ONE_OUTPUT,
    ]
    assert any(isinstance(f, InterruptionFrame) for f in up_frames)
    assert _positions(captured) == [(0, 0.2, False), (0, 0.2, True)]
    assert _shown_text(down_frames) == ["One two three.", "Next."]


@pytest.mark.asyncio
@pytest.mark.parametrize("auto_playback_reports", [True, False])
async def test_outputs_cancelled_together_are_one_interruption(auto_playback_reports):
    """The queued output is never released, and the one after the cancels is."""
    captured: dict = {}
    after_create = [
        *_output(0, "One.", 1.0),
        *_output(1, "Two.", 1.0),
        0.2,
        _cancel(0),
        0.05,
        _cancel(1),
        *_output(2, "Three.", 0.1),
    ]
    async with serve(_server(captured, after_create=after_create), "127.0.0.1", 0) as server:
        down_frames, _ = await run_test(
            _service(server, auto_playback_reports=auto_playback_reports),
            frames_to_send=[LLMContextFrame(context=_context()), SleepFrame(sleep=0.6)],
        )

    assert _shown_text(down_frames) == ["One.", "Three."]
    assert _names(down_frames).count("InterruptionFrame") == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("direction", [FrameDirection.DOWNSTREAM, FrameDirection.UPSTREAM])
async def test_app_interruption_stops_omnio_and_its_cancels_are_ignored(direction):
    """Every output gets its done at once; Omnio's cancels that follow send nothing more."""
    captured: dict = {}
    after_create = [
        _start(0),
        _text(0, "One two three."),
        _audio(0, 1.0, "One two three."),
        _start(1),
        _text(1, "Two."),
        _audio(1, 0.5),
        0.5,
        _cancel(0, "app"),
        _heard(0, "One"),
        _cancel(1, "app"),
        _heard(1, ""),
    ]
    async with serve(_server(captured, after_create=after_create), "127.0.0.1", 0) as server:
        service = _service(server, auto_playback_reports=False)

        @service.event_handler("on_interaction_ready")
        async def on_interaction_ready(service, interaction_id):
            await asyncio.sleep(0.3)
            await service.queue_frame(InterruptionFrame(), direction)

        down_frames, _ = await run_test(
            service,
            frames_to_send=[
                LLMContextFrame(context=_context()),
                SleepFrame(sleep=0.2),
                SonioxOmnioPlaybackFrame(output_index=0, played_secs=0.2),
                SleepFrame(sleep=0.5),
            ],
        )

    assert _sent_types(captured) == [
        "create",
        "position",
        "stop_agent_output",
        "position",
        "position",
        "stop",
    ]
    assert _positions(captured) == [(0, 0.2, False), (0, 0.2, True), (1, 0.0, True)]
    assert _names(_output_frames(down_frames)) == ONE_OUTPUT


@pytest.mark.asyncio
async def test_cancel_while_stopping_lets_the_output_play_out():
    """No interruption or report for the cancel of a stop."""
    captured: dict = {}
    after_create = [_start(0), _text(0, "One two three."), _audio(0, 2.0, "One two three.")]
    before_ended = [_cancel(0, "shutdown"), _heard(0, "One")]
    async with serve(
        _server(captured, after_create=after_create, before_ended=before_ended), "127.0.0.1", 0
    ) as server:
        down_frames, up_frames = await run_test(
            _service(server, auto_playback_reports=False),
            frames_to_send=[LLMContextFrame(context=_context()), SleepFrame(sleep=0.2)],
        )

    assert _sent_types(captured) == ["create", "stop"]
    assert not any(isinstance(f, InterruptionFrame) for f in [*down_frames, *up_frames])
    assert _names(_output_frames(down_frames)) == ONE_OUTPUT


#
# user side
#


def _hearing(final: str, nonfinal: str = "") -> dict:
    return {"type": "user_hearing", "final": final, "nonfinal": nonfinal}


def _input(text: str, typed: bool = False) -> dict:
    return {"type": "user_input", "text": text, "typed": typed}


USER_FRAMES = (
    ProposedUserStartedSpeakingFrame,
    InterimTranscriptionFrame,
    TranscriptionFrame,
    ProposedUserStoppedSpeakingFrame,
)


def _user_frames(up_frames) -> list[str]:
    return _names(f for f in up_frames if isinstance(f, USER_FRAMES))


async def _run_user(after_create: list[dict | float]):
    captured: dict = {}
    async with serve(_server(captured, after_create=after_create), "127.0.0.1", 0) as server:
        return await run_test(
            _service(server),
            frames_to_send=[LLMContextFrame(context=_context()), SleepFrame(sleep=0.3)],
        )


@pytest.mark.asyncio
async def test_first_words_heard_open_a_turn_and_go_up_as_interim_transcripts():
    down_frames, up_frames = await _run_user(
        [_hearing(""), _hearing("What", "'s"), _hearing("What's", " the time")]
    )

    interims = [f for f in up_frames if isinstance(f, InterimTranscriptionFrame)]
    assert _user_frames(up_frames) == [
        "ProposedUserStartedSpeakingFrame",
        "InterimTranscriptionFrame",
        "InterimTranscriptionFrame",
    ]
    assert [f.text for f in interims] == ["What's", "What's the time"]
    assert interims[0].result.final == "What"
    assert _user_frames(down_frames) == ["ProposedUserStartedSpeakingFrame"]


@pytest.mark.asyncio
async def test_user_input_closes_the_turn_hearing_opened():
    _, up_frames = await _run_user([_hearing("Book"), _input("Book."), _hearing("")])

    assert _user_frames(up_frames) == [
        "ProposedUserStartedSpeakingFrame",
        "InterimTranscriptionFrame",
        "TranscriptionFrame",
        "ProposedUserStoppedSpeakingFrame",
    ]


@pytest.mark.asyncio
async def test_a_turn_heard_without_input_closes_when_omnio_clears_it_or_its_output_starts():
    _, up_frames = await _run_user([_hearing("Mm-hm."), _hearing(""), _hearing("Uh"), _start(0)])

    turn = ["ProposedUserStartedSpeakingFrame", "InterimTranscriptionFrame"]
    assert _user_frames(up_frames) == [
        *turn,
        "ProposedUserStoppedSpeakingFrame",
        *turn,
        "ProposedUserStoppedSpeakingFrame",
    ]


@pytest.mark.asyncio
async def test_each_user_input_without_hearing_is_one_proposed_turn_with_its_transcript():
    down_frames, up_frames = await _run_user([_input("Book."), _input("A table.", True)])

    one_turn = [
        "ProposedUserStartedSpeakingFrame",
        "TranscriptionFrame",
        "ProposedUserStoppedSpeakingFrame",
    ]
    assert _user_frames(up_frames) == one_turn * 2
    transcripts = [f for f in up_frames if isinstance(f, TranscriptionFrame)]
    assert [(f.text, f.result.typed) for f in transcripts] == [("Book.", False), ("A table.", True)]
    # Broadcast: the proposals also go downstream, the transcripts don't.
    assert _user_frames(down_frames) == [one_turn[0], one_turn[2]] * 2


@pytest.mark.asyncio
async def test_empty_user_input_without_a_turn_proposes_nothing():
    _, up_frames = await _run_user([_input(" ")])

    assert _user_frames(up_frames) == []


def test_metadata_recommends_external_turns_without_interruptions_or_transcript_waits():
    service = SonioxOmnioLLMService(api_key="test-key")
    frame = service.service_metadata_frame()

    assert isinstance(frame, LLMServiceMetadataFrame)
    assert frame.service_name == service.name
    assert frame.kind is LLMServiceKind.CASCADE
    [start] = frame.user_turn_strategies.start
    [stop] = frame.user_turn_strategies.stop
    assert isinstance(start, ExternalUserTurnStartStrategy)
    assert isinstance(stop, ExternalUserTurnStopStrategy)
    assert stop.wait_for_transcript is False


@pytest.mark.asyncio
async def test_one_exchange_writes_user_then_assistant_to_the_context():
    """The aggregators adopt the recommended strategies; no interruption is broadcast."""
    context = _context()
    aggregators = LLMContextAggregatorPair(context)
    captured: dict = {}
    after_create = [
        _hearing("What's", " up"),
        _hearing("What's up"),
        _input("What's up?"),
        0.2,
        *_output(0, "Not much.", 0.1),
    ]
    async with serve(_server(captured, after_create=after_create), "127.0.0.1", 0) as server:
        pipeline = Pipeline([aggregators.user(), _service(server), aggregators.assistant()])
        down_frames, up_frames = await run_test(
            pipeline,
            frames_to_send=[LLMContextFrame(context=context), SleepFrame(sleep=0.5)],
        )

    assert context.messages == [
        SYSTEM,
        {"role": "user", "content": "What's up?"},
        {"role": "assistant", "content": "Not much."},
    ]
    assert not any(isinstance(f, InterruptionFrame) for f in [*down_frames, *up_frames])
    assert "user_text" not in _sent_types(captured)


@pytest.mark.asyncio
async def test_text_typed_behind_the_aggregators_goes_to_omnio_and_into_the_context_once():
    context = _context()
    aggregators = LLMContextAggregatorPair(context)
    turns_started = []

    @aggregators.user().event_handler("on_user_turn_started")
    async def on_user_turn_started(aggregator, strategy):
        turns_started.append(strategy)

    captured: dict = {}
    async with serve(_server(captured, echo_user_text=True), "127.0.0.1", 0) as server:
        pipeline = Pipeline([aggregators.user(), _service(server), aggregators.assistant()])
        await run_test(
            pipeline,
            frames_to_send=[
                LLMContextFrame(context=context),
                SleepFrame(sleep=0.2),
                LLMMessagesAppendFrame(
                    messages=[{"role": "user", "content": "Hello"}], run_llm=True
                ),
                SleepFrame(sleep=0.3),
            ],
        )

    assert [m["text"] for m in captured["messages"] if m["type"] == "user_text"] == ["Hello"]
    assert context.messages == [SYSTEM, {"role": "user", "content": "Hello"}]
    assert turns_started == []


async def _run_typed(appends: list, after_create: list):
    """Run appends behind the aggregators; return the context, server capture and turn events."""
    context = _context()
    aggregators = LLMContextAggregatorPair(context)
    turns: list[str] = []

    @aggregators.user().event_handler("on_user_turn_started")
    async def on_user_turn_started(aggregator, strategy):
        turns.append("started")

    @aggregators.user().event_handler("on_user_turn_stopped")
    async def on_user_turn_stopped(aggregator, strategy, message):
        turns.append("stopped")

    captured: dict = {}
    async with serve(_server(captured, after_create=after_create), "127.0.0.1", 0) as server:
        pipeline = Pipeline([aggregators.user(), _service(server), aggregators.assistant()])
        await run_test(
            pipeline,
            frames_to_send=[
                LLMContextFrame(context=context),
                SleepFrame(sleep=0.2),
                *appends,
                SleepFrame(sleep=0.8),
            ],
        )
    return context, captured, turns


def _append(text: str, role: str = "user", run_llm: bool = True) -> LLMMessagesAppendFrame:
    return LLMMessagesAppendFrame(messages=[{"role": role, "content": text}], run_llm=run_llm)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "reply",
    [
        {"type": "user_text_rejected", "reason": "typing_disabled", "message": "No."},
        _input("Order 12.", typed=True),
    ],
)
async def test_speech_opens_a_turn_after_typed_text_was_rejected_or_taken(reply):
    _, _, turns = await _run_typed(
        [_append("Order 12.")], after_create=[0.4, reply, 0.1, _hearing("Order 12.")]
    )

    assert turns == ["started"]


@pytest.mark.asyncio
async def test_a_rejected_typed_text_keeps_a_context_text_out_of_the_transcripts():
    context, _, _ = await _run_typed(
        [_append("Order 12."), SleepFrame(sleep=0.1), InputTextRawFrame(text="Too long.")],
        after_create=[
            0.5,
            {"type": "user_text_rejected", "reason": "too_long", "message": "No."},
            _input("Order 12.", typed=True),
        ],
    )

    assert [m["content"] for m in context.messages[1:]] == ["Order 12."]


@pytest.mark.asyncio
async def test_one_typed_input_can_join_several_texts():
    context, captured, turns = await _run_typed(
        [_append("Order 12."), _append("Ship it.")],
        after_create=[
            0.4,
            _hearing("Order 12. Ship it."),
            _input("Order 12. Ship it.", typed=True),
            0.1,
            _hearing("Hello"),
        ],
    )

    texts = [m["text"] for m in captured["messages"] if m["type"] == "user_text"]
    assert texts == ["Order 12.", "Ship it."]
    assert [m["content"] for m in context.messages[1:]] == ["Order 12.", "Ship it."]
    assert turns == ["started"]


@pytest.mark.asyncio
async def test_speech_joined_with_typed_text_goes_into_the_context():
    context, captured, turns = await _run_typed(
        [_append("Two tickets.")],
        after_create=[
            _hearing("", "For"),
            0.4,
            _hearing("Two tickets.", "For Friday"),
            _input("Two tickets.For Friday.", typed=True),
        ],
    )

    assert [m["content"] for m in context.messages[1:]] == ["Two tickets.", "For Friday."]
    assert turns == ["started", "stopped"]
    assert _sent_types(captured).count("user_text") == 1


@pytest.mark.asyncio
async def test_every_message_added_to_the_context_is_sent_but_transcripts():
    _, captured, _ = await _run_typed(
        [
            _append("Order 12.", run_llm=False),
            SleepFrame(sleep=0.5),
            _append("The user is idle.", role="developer"),
            _append("Hello. Ship it."),
        ],
        after_create=[0.4, _input("Hello.")],
    )

    assert captured["messages"][1:4] == [
        {"type": "user_text", "text": "Order 12."},
        {"type": "event", "content": "The user is idle.", "source": "system"},
        {"type": "user_text", "text": "Hello. Ship it."},
    ]
    assert _sent_types(captured)[4:] == ["stop"]


@pytest.mark.asyncio
@pytest.mark.parametrize("trim", [lambda m: [m[0], m[-1]], lambda m: m[:1], lambda m: []])
async def test_typed_text_is_sent_after_the_context_was_trimmed(trim):
    _, captured, _ = await _run_typed(
        [
            _append("One."),
            _append("Two."),
            SleepFrame(sleep=0.2),
            LLMMessagesTransformFrame(transform=trim, run_llm=False),
            _append("Three."),
        ],
        after_create=[],
    )

    texts = [m["text"] for m in captured["messages"] if m["type"] == "user_text"]
    assert texts == ["One.", "Two.", "Three."]


@pytest.mark.asyncio
async def test_the_history_of_a_replaced_context_is_not_sent(warnings):
    history = [
        SYSTEM,
        {"role": "user", "content": "Old question."},
        {"role": "assistant", "content": "Old answer."},
    ]
    _, captured, _ = await _run_typed(
        [
            _append("First question."),
            SleepFrame(sleep=0.2),
            LLMMessagesUpdateFrame(messages=history, run_llm=True),
            SleepFrame(sleep=0.2),
            _append("New question."),
        ],
        after_create=[],
    )

    texts = [m["text"] for m in captured["messages"] if m["type"] == "user_text"]
    assert texts == ["First question.", "New question."]
    assert any("removed or replaced" in w for w in warnings)


@pytest.mark.asyncio
async def test_messages_appended_past_the_user_aggregator_are_sent_once():
    context = _context()
    captured: dict = {}
    async with serve(_server(captured, echo_user_text=True), "127.0.0.1", 0) as server:
        pipeline = Pipeline([_service(server), LLMContextAggregatorPair(context).assistant()])
        _, up_frames = await run_test(
            pipeline,
            frames_to_send=[
                LLMContextFrame(context=context),
                SleepFrame(sleep=0.2),
                _append("The user is idle.", role="developer"),
                _append("Ship it."),
                SleepFrame(sleep=0.3),
            ],
        )

    assert len(context.messages) == 3
    assert _sent_types(captured) == ["create", "event", "user_text", "stop"]
    # The user aggregator would record a transcript as a second message.
    assert not any(isinstance(f, TranscriptionFrame) for f in up_frames)


#
# tools
#


def _tool_call(call_id: str, arguments: str = '{"city": "Paris"}') -> dict:
    return {"type": "tool_call", "call_id": call_id, "name": "get_weather", "arguments": arguments}


def _tool_results(captured: dict) -> list[dict]:
    return [m for m in captured["messages"] if m["type"] == "tool_result"]


@pytest.mark.asyncio
async def test_tool_call_runs_the_function_and_sends_its_result_once():
    calls = []

    async def get_weather(params: FunctionCallParams):
        calls.append((params.tool_call_id, params.arguments))
        await params.result_callback({"temp": 21})

    captured: dict = {}
    async with serve(
        _server(captured, after_create=[_tool_call("call_1")]), "127.0.0.1", 0
    ) as server:
        service = _service(server)
        service.register_function("get_weather", get_weather)
        await run_test(
            service, frames_to_send=[LLMContextFrame(context=_context()), SleepFrame(sleep=0.3)]
        )

    assert calls == [("call_1", {"city": "Paris"})]
    assert _tool_results(captured) == [
        {"type": "tool_result", "call_id": "call_1", "result": '{"temp": 21}'}
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "value, sent", [(0, "0"), (False, "false"), ([], "[]"), (None, "COMPLETED")]
)
async def test_an_empty_function_result_is_sent_as_it_is(value, sent):
    async def get_weather(params: FunctionCallParams):
        await params.result_callback(value)

    captured: dict = {}
    async with serve(
        _server(captured, after_create=[_tool_call("call_1")]), "127.0.0.1", 0
    ) as server:
        service = _service(server)
        service.register_function("get_weather", get_weather)
        await run_test(
            service, frames_to_send=[LLMContextFrame(context=_context()), SleepFrame(sleep=0.3)]
        )

    [result] = _tool_results(captured)
    assert result["result"] == sent


@pytest.mark.asyncio
async def test_a_function_that_raises_is_answered_with_an_error():
    async def get_weather(params: FunctionCallParams):
        raise RuntimeError("boom")

    captured: dict = {}
    async with serve(
        _server(captured, after_create=[_tool_call("call_1")]), "127.0.0.1", 0
    ) as server:
        service = _service(server)
        service.register_function("get_weather", get_weather)
        await run_test(
            service, frames_to_send=[LLMContextFrame(context=_context()), SleepFrame(sleep=0.3)]
        )

    [result] = _tool_results(captured)
    assert "failed" in result["error"]
    assert "result" not in result


@pytest.mark.asyncio
async def test_the_first_tools_stay_callable_after_the_context_tools_change():
    async def get_weather(params: FunctionCallParams, city: str):
        """Get the weather.

        Args:
            city: The city.
        """
        await params.result_callback({"city": city})

    context = _context(tools=[get_weather])
    captured: dict = {}
    after_create = [0.4, _tool_call("call_1")]
    async with serve(_server(captured, after_create=after_create), "127.0.0.1", 0) as server:
        await run_test(
            _service(server),
            frames_to_send=[
                LLMContextFrame(context=context),
                SleepFrame(sleep=0.2),
                LLMContextFrame(context=_context()),
                SleepFrame(sleep=0.5),
            ],
        )

    [result] = _tool_results(captured)
    assert json.loads(result["result"]) == {"city": "Paris"}


@pytest.mark.asyncio
async def test_results_for_answered_or_unknown_calls_are_ignored():
    async def get_weather(params: FunctionCallParams):
        await params.result_callback({"temp": 21})

    def result(call_id: str) -> FunctionCallResultFrame:
        return FunctionCallResultFrame(
            function_name="get_weather", tool_call_id=call_id, arguments={}, result={"temp": 0}
        )

    captured: dict = {}
    async with serve(
        _server(captured, after_create=[_tool_call("call_1")]), "127.0.0.1", 0
    ) as server:
        service = _service(server)
        service.register_function("get_weather", get_weather)
        await run_test(
            service,
            frames_to_send=[
                LLMContextFrame(context=_context()),
                SleepFrame(sleep=0.3),
                result("call_1"),
                result("call_unknown"),
                SleepFrame(sleep=0.1),
            ],
        )

    assert [m["call_id"] for m in _tool_results(captured)] == ["call_1"]


@pytest.mark.asyncio
async def test_a_call_cancelled_in_the_pipeline_is_answered_with_an_error():
    async def get_weather(params: FunctionCallParams):
        await asyncio.sleep(10)

    captured: dict = {}
    async with serve(
        _server(captured, after_create=[_tool_call("call_1")]), "127.0.0.1", 0
    ) as server:
        service = _service(server)
        service.register_function("get_weather", get_weather, cancel_on_interruption=True)
        await run_test(
            service,
            frames_to_send=[
                LLMContextFrame(context=_context()),
                SleepFrame(sleep=0.3),
                InterruptionFrame(),
                SleepFrame(sleep=0.1),
            ],
        )

    assert _tool_results(captured) == [
        {
            "type": "tool_result",
            "call_id": "call_1",
            "error": "The function call was cancelled before it produced a result.",
        }
    ]


@pytest.mark.asyncio
async def test_a_cancelled_call_is_answered_with_what_its_handler_reported():
    async def get_weather(params: FunctionCallParams):
        try:
            await asyncio.sleep(10)
        except asyncio.CancelledError:
            await params.result_callback({"status": "submitted"})
            raise

    captured: dict = {}
    async with serve(
        _server(captured, after_create=[_tool_call("call_1")]), "127.0.0.1", 0
    ) as server:
        service = _service(server)
        service.register_function("get_weather", get_weather, cancel_on_interruption=True)
        await run_test(
            service,
            frames_to_send=[
                LLMContextFrame(context=_context()),
                SleepFrame(sleep=0.3),
                InterruptionFrame(),
                SleepFrame(sleep=0.1),
            ],
        )

    assert _tool_results(captured) == [
        {"type": "tool_result", "call_id": "call_1", "result": '{"status": "submitted"}'}
    ]


@pytest.mark.asyncio
async def test_server_tool_cancel_cancels_the_call_and_nothing_more_is_sent():
    cancelled = asyncio.Event()

    async def get_weather(params: FunctionCallParams):
        try:
            await asyncio.sleep(10)
        except asyncio.CancelledError:
            cancelled.set()
            raise

    after_create = [
        _tool_call("call_1"),
        0.1,
        {"type": "tool_cancel", "call_id": "call_1"},
        _start(0),
        _text(0, "Never mind."),
    ]
    captured: dict = {}
    async with serve(_server(captured, after_create=after_create), "127.0.0.1", 0) as server:
        service = _service(server)
        service.register_function("get_weather", get_weather)
        down_frames, _ = await run_test(
            service, frames_to_send=[LLMContextFrame(context=_context()), SleepFrame(sleep=0.4)]
        )

    assert cancelled.is_set()
    assert _sent_types(captured) == ["create", "stop"]
    # The pipeline's end cancels the call too; only a live connection brings the next output.
    assert _shown_text(down_frames) == ["Never mind."]


@pytest.mark.asyncio
async def test_bad_json_arguments_are_answered_with_an_error_and_run_nothing():
    calls = []

    async def get_weather(params: FunctionCallParams):
        calls.append(params.tool_call_id)

    captured: dict = {}
    after_create = [_tool_call("call_1", arguments="{city")]
    async with serve(_server(captured, after_create=after_create), "127.0.0.1", 0) as server:
        service = _service(server)
        service.register_function("get_weather", get_weather)
        _, up_frames = await run_test(
            service, frames_to_send=[LLMContextFrame(context=_context()), SleepFrame(sleep=0.3)]
        )

    assert calls == []
    [result] = _tool_results(captured)
    assert result["call_id"] == "call_1"
    assert result["error"].startswith("Invalid JSON arguments")
    assert "result" not in result
    [error] = _errors(up_frames)
    assert "get_weather" in error.error


def test_service_declines_both_llm_with_backend_roles():
    service = SonioxOmnioLLMService(api_key="test-key")

    assert "only when the interaction starts" in (
        service.llm_with_backend_role_objection("frontend") or ""
    )
    assert service.llm_with_backend_role_objection("backend")


#
# app messages
#


@pytest.mark.asyncio
async def test_event_and_state_frames_are_sent_in_frame_order():
    captured: dict = {}
    async with serve(_server(captured), "127.0.0.1", 0) as server:
        await run_test(
            _service(server),
            frames_to_send=[
                LLMContextFrame(context=_context()),
                SleepFrame(sleep=0.2),
                SonioxOmnioStateFrame(state_name="cart", content='{"items": 2}'),
                SonioxOmnioEventFrame(content="The user clicked Checkout.", source="user"),
                SonioxOmnioStateFrame(state_name="cart", content=None),
                SleepFrame(sleep=0.1),
            ],
        )

    assert captured["messages"][1:-1] == [
        {"type": "state", "name": "cart", "content": '{"items": 2}'},
        {
            "type": "event",
            "content": "The user clicked Checkout.",
            "source": "user",
            "allow_interrupting_user": False,
        },
        {"type": "state", "name": "cart", "content": None},
    ]


@pytest.mark.asyncio
async def test_event_and_state_frames_before_ready_are_sent_once_ready():
    captured: dict = {}
    async with serve(_server(captured, ready_delay=0.3), "127.0.0.1", 0) as server:
        await run_test(
            _service(server),
            frames_to_send=[
                LLMContextFrame(context=_context()),
                # Connected, with create sent, but not ready yet.
                SleepFrame(sleep=0.1),
                SonioxOmnioEventFrame(content="The app opened."),
                SonioxOmnioStateFrame(state_name="page", content="home"),
                SleepFrame(sleep=0.4),
            ],
        )

    assert _sent_types(captured) == ["create", "event", "state", "stop"]


def test_event_and_state_frames_are_uninterruptible():
    assert not SonioxOmnioEventFrame(content="The app opened.").interruptible
    assert not SonioxOmnioStateFrame(state_name="page", content="home").interruptible


#
# typed input
#


@pytest.mark.asyncio
async def test_typed_text_is_sent_as_user_text_and_not_pushed_on():
    captured: dict = {}
    async with serve(_server(captured), "127.0.0.1", 0) as server:
        service = _service(server)
        down_frames, _ = await run_test(
            service,
            frames_to_send=[
                LLMContextFrame(context=_context()),
                SleepFrame(sleep=0.2),
                InputTextRawFrame(text="dana.ross@example.com"),
                SleepFrame(sleep=0.1),
            ],
        )

    assert captured["messages"][1] == {"type": "user_text", "text": "dana.ross@example.com"}
    assert not any(isinstance(f, InputTextRawFrame) for f in down_frames)


@pytest.mark.asyncio
async def test_appended_user_messages_go_as_user_text_and_the_rest_as_system_events():
    captured: dict = {}
    async with serve(_server(captured), "127.0.0.1", 0) as server:
        await run_test(
            _service(server),
            frames_to_send=[
                LLMContextFrame(context=_context()),
                SleepFrame(sleep=0.2),
                LLMMessagesAppendFrame(
                    [
                        {"role": "user", "content": "Is it open?"},
                        {"role": "developer", "content": "The user has been idle."},
                        {"role": "user", "content": ""},
                    ]
                ),
                SleepFrame(sleep=0.1),
            ],
        )

    assert captured["messages"][1:3] == [
        {"type": "user_text", "text": "Is it open?"},
        {"type": "event", "content": "The user has been idle.", "source": "system"},
    ]
    assert _sent_types(captured)[3:] == ["stop"]
