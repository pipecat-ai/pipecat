#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for user-audio and interruption handling in GrokRealtimeLLMService."""

import base64
from collections.abc import Awaitable, Callable
from typing import Any
from unittest.mock import patch

import pytest

from pipecat.frames.frames import (
    Frame,
    InputAudioRawFrame,
    InterruptionFrame,
    UserStoppedSpeakingFrame,
)
from pipecat.services.xai.realtime.events import (
    AudioConfiguration,
    AudioOutput,
    PCMAudioFormat,
    SessionProperties,
    TurnDetection,
)
from pipecat.services.xai.realtime.llm import GrokRealtimeLLMService
from pipecat.tests.utils import SleepFrame
from pipecat.utils.asyncio.task_manager import TaskManager
from tests.frame_processor_helpers import frame_processor_setup
from tests.openai_realtime_helpers import (
    SESSION_CREATED,
    SESSION_UPDATED,
    XAI_REALTIME,
    FakeRealtimeServer,
    ServerEventFrame,
    run_realtime,
)

CONVERSATION_CREATED = {
    "type": "conversation.created",
    "conversation": {"id": "conv-1", "object": "realtime.conversation"},
}

APPEND = "input_audio_buffer.append"
CLEAR = "input_audio_buffer.clear"
CANCEL = "response.cancel"
TRUNCATE = "conversation.item.truncate"


def _make_service(*, server_vad: bool, **session_kwargs) -> GrokRealtimeLLMService:
    turn_detection = TurnDetection(type="server_vad") if server_vad else None
    return GrokRealtimeLLMService(
        api_key="test-key",
        settings=GrokRealtimeLLMService.Settings(
            session_properties=SessionProperties(turn_detection=turn_detection, **session_kwargs),
        ),
    )


def _server(*, ready: bool = True) -> FakeRealtimeServer:
    """A server that, when ready, sets the session up as soon as the service connects."""
    if not ready:
        return FakeRealtimeServer(XAI_REALTIME)
    return FakeRealtimeServer(
        XAI_REALTIME,
        greeting=[SESSION_CREATED, CONVERSATION_CREATED],
        answers={"session.update": [SESSION_UPDATED]},
    )


async def _run(service: GrokRealtimeLLMService, server: FakeRealtimeServer, *frames: Frame):
    # Give the session time to be set up before the frames.
    await run_realtime(service, server, [SleepFrame(sleep=0.05), *frames, SleepFrame(sleep=0.05)])


async def _while_connected(
    service: GrokRealtimeLLMService, action: Callable[[], Awaitable[Any]]
) -> FakeRealtimeServer:
    """Set the service up against a fake server, run an action, and clean it up."""
    server = FakeRealtimeServer(XAI_REALTIME)
    with server.serving():
        await service.setup(
            frame_processor_setup(
                TaskManager(), audio_in_sample_rate=24000, audio_out_sample_rate=24000
            )
        )
        await action()
        await service.cleanup()
    return server


def _audio_frame(data: bytes = b"\xaa\xbb") -> InputAudioRawFrame:
    return InputAudioRawFrame(audio=data, sample_rate=24000, num_channels=1)


def test_default_model_is_grok_voice_latest():
    service = GrokRealtimeLLMService(api_key="test-key")
    assert service.settings.model == "grok-voice-latest"


@pytest.mark.asyncio
async def test_user_audio_dropped_until_session_ready():
    service = _make_service(server_vad=True)
    server = _server(ready=False)

    with patch("pipecat.services.xai.realtime.llm.logger.debug") as mock_debug:
        await _run(service, server, _audio_frame(), _audio_frame())

    assert server.sent_types(APPEND) == []
    drop_calls = [c for c in mock_debug.call_args_list if "Dropping user audio" in str(c)]
    assert len(drop_calls) == 1


@pytest.mark.asyncio
async def test_user_audio_flows_after_session_ready_without_conversation_setup():
    """Audio-only pipelines never create a response; audio must still flow."""
    service = _make_service(server_vad=True)
    server = _server()

    await _run(service, server, _audio_frame(b"\x11\x22"))

    # No conversation was set up, so the session update is all that precedes the audio.
    assert server.sent_types() == ["session.update", APPEND]
    assert server.events(APPEND)[0]["audio"] == base64.b64encode(b"\x11\x22").decode()


@pytest.mark.asyncio
async def test_server_vad_interruption_cancels_without_clearing_input():
    service = _make_service(server_vad=True)
    server = _server()

    await _run(service, server, _audio_frame(), InterruptionFrame())

    assert server.sent_types(APPEND, CLEAR, CANCEL) == [APPEND, CANCEL]


@pytest.mark.asyncio
async def test_manual_turn_interruption_clears_and_cancels():
    service = _make_service(server_vad=False)
    server = _server(ready=False)

    await _run(service, server, InterruptionFrame())

    assert server.sent_types(APPEND, CLEAR, CANCEL) == [CLEAR, CANCEL]


@pytest.mark.asyncio
async def test_interruption_truncates_in_flight_audio_on_the_wire():
    service = _make_service(
        server_vad=True,
        audio=AudioConfiguration(output=AudioOutput(format=PCMAudioFormat(rate=24000))),
    )
    server = _server()
    audio_delta = {
        "type": "response.output_audio.delta",
        "response_id": "resp-1",
        "item_id": "item-audio",
        "output_index": 0,
        "content_index": 0,
        # 1s at 24kHz mono 16-bit.
        "delta": base64.b64encode(bytes(48000)).decode(),
    }

    await _run(
        service,
        server,
        ServerEventFrame(audio_delta),
        SleepFrame(sleep=0.1),
        InterruptionFrame(),
        # The truncated response is no longer tracked, so this one truncates nothing.
        InterruptionFrame(),
    )

    assert server.sent_types(CANCEL, TRUNCATE) == [CANCEL, TRUNCATE, CANCEL]
    [truncate] = server.events(TRUNCATE)
    assert truncate["item_id"] == "item-audio"
    assert truncate["content_index"] == 0
    assert 0 < truncate["audio_end_ms"] <= 1000


@pytest.mark.asyncio
async def test_delete_conversation_item_sends_client_event():
    service = _make_service(server_vad=True)
    server = await _while_connected(service, lambda: service.delete_conversation_item("item-1"))
    assert server.sent_types() == ["conversation.item.delete"]
    assert server.sent[0]["item_id"] == "item-1"


@pytest.mark.asyncio
async def test_force_message_sends_force_message_item():
    service = _make_service(server_vad=True)
    server = await _while_connected(
        service, lambda: service.force_message("This call is being recorded.")
    )
    assert server.sent_types() == ["conversation.item.create"]
    item = server.sent[0]["item"]
    assert item["type"] == "force_message"
    assert item["content"][0]["text"] == "This call is being recorded."


@pytest.mark.asyncio
async def test_client_controlled_stop_speaking_skips_duplicate_response_create():
    service = _make_service(server_vad=False)
    server = FakeRealtimeServer(
        XAI_REALTIME,
        greeting=[SESSION_CREATED, CONVERSATION_CREATED],
        answers={
            "session.update": [
                {
                    "type": "session.updated",
                    "session": {"turn_detection": {"type": "client_controlled"}},
                }
            ]
        },
    )

    await _run(service, server, _audio_frame(), UserStoppedSpeakingFrame())

    # Audio flows (session became ready) and stop-speaking commits without duplicate response.create.
    assert server.sent_types() == ["session.update", APPEND, "input_audio_buffer.commit"]

    # After disconnect/reconnect without client_controlled, response.create is sent again.
    reconnected_server = _server(ready=False)
    await _run(service, reconnected_server, UserStoppedSpeakingFrame())

    assert reconnected_server.sent_types("input_audio_buffer.commit", "response.create") == [
        "input_audio_buffer.commit",
        "response.create",
    ]


@pytest.mark.asyncio
async def test_manual_turn_without_client_controlled_still_sends_response_create():
    service = _make_service(server_vad=False)
    server = _server()

    await _run(service, server, UserStoppedSpeakingFrame())

    assert server.sent_types("input_audio_buffer.commit", "response.create") == [
        "input_audio_buffer.commit",
        "response.create",
    ]
