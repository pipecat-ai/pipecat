#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for text-injected user turns in AzureVoiceLiveLLMService.

These tests push append and context frames to a service on a fake connection
and assert on the client events it sends. An audio turn reaches Voice Live as
audio and gets a response for it. A text turn arrives as an
``LLMMessagesAppendFrame``, which the service sends, and is answered when the
assistant aggregator asks.
"""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

import pytest

from pipecat.frames.frames import (
    FunctionCallResultFrame,
    LLMContextFrame,
    LLMMessagesAppendFrame,
    UserStoppedSpeakingFrame,
)
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.frame_processor import FrameDirection
from pipecat.services.azure.voice_live import events
from tests.azure_voice_live_helpers import (
    VoiceLive,
    connected,
    response_created,
    response_done,
    transcription_completed,
    voice_live_service,
)


@asynccontextmanager
async def _started(
    context: LLMContext, session: events.SessionProperties | None = None
) -> AsyncIterator[VoiceLive]:
    """A service that has had its first context and finished the response it asked for."""
    async with connected(voice_live_service(session)) as live:
        await live.start_conversation(context)
        yield live


async def _push(
    live: VoiceLive, context: LLMContext, direction: FrameDirection = FrameDirection.DOWNSTREAM
):
    await live.send(LLMContextFrame(context=context), direction)


async def _append_text_turn(
    live: VoiceLive, context: LLMContext, content: Any, *, run_llm: bool = True
):
    """Append a user message, as typed input does, and have the assistant aggregator record it."""
    frame = LLMMessagesAppendFrame(messages=[{"role": "user", "content": content}], run_llm=run_llm)
    await live.send(frame)
    assert frame.realtime_patch is not None
    context.apply_realtime_patch(frame.realtime_patch)
    if run_llm:
        # The assistant aggregator asks for a response.
        await _push(live, context, FrameDirection.UPSTREAM)


async def _transcription_completed(live: VoiceLive, transcript: str):
    await live.socket.feed(transcription_completed(transcript))


def _context() -> LLMContext:
    return LLMContext([{"role": "developer", "content": "Be brief."}])


@pytest.mark.asyncio
async def test_a_text_user_turn_is_sent_and_answered():
    """Nothing else carries the turn to the service when there is no audio."""
    context = _context()
    async with _started(context) as live:
        await _append_text_turn(live, context, "What is the capital of France?")

        assert live.socket.user_texts() == ["What is the capital of France?"]
        assert live.socket.kinds() == ["conversation.item.create", "response.create"]


@pytest.mark.asyncio
async def test_an_appended_message_that_does_not_ask_to_run_gets_no_response():
    context = _context()
    async with _started(context) as live:
        await _append_text_turn(live, context, "The caller is in Lisbon.", run_llm=False)

        assert live.socket.user_texts() == ["The caller is in Lisbon."]
        assert "response.create" not in live.socket.kinds()


@pytest.mark.asyncio
async def test_a_text_turn_during_a_response_is_answered_when_it_finishes():
    """Voice Live rejects a second response while one is running."""
    context = _context()
    async with _started(context) as live:
        await live.socket.feed(response_created())

        await _append_text_turn(live, context, "What is the capital of Japan?")

        assert live.socket.user_texts() == ["What is the capital of Japan?"]
        assert "response.create" not in live.socket.kinds()

        await live.socket.feed(response_done())
        assert "response.create" in live.socket.kinds()


@pytest.mark.asyncio
async def test_a_server_vad_turn_is_not_sent_again():
    """Server VAD already has the audio and created its own response."""
    context = _context()
    async with _started(context) as live:
        # The service pushes the transcript; it lands in the context after.
        await _transcription_completed(live, "What is the capital of France?")
        context.add_message({"role": "user", "content": "What is the capital of France?"})
        await _push(live, context)

        assert live.socket.user_texts() == []
        assert "response.create" not in live.socket.kinds()


@pytest.mark.asyncio
async def test_a_tool_result_landing_first_leaves_the_server_vad_turn_unsent():
    """The transcript is written after the response starts, so a tool result can land first."""
    context = _context()
    async with _started(context) as live:
        await _transcription_completed(live, "What's the weather?")

        # The spoken turn's tool call completes before its transcript is written.
        await live.service.push_frame(
            FunctionCallResultFrame(
                function_name="get_current_weather",
                tool_call_id="call_1",
                arguments={},
                result={"temp": 75},
            )
        )
        context.add_message(
            {
                "role": "assistant",
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "get_current_weather", "arguments": "{}"},
                    }
                ],
            }
        )
        context.add_message({"role": "tool", "tool_call_id": "call_1", "content": '{"temp": 75}'})
        await _push(live, context, FrameDirection.UPSTREAM)
        await live.socket.feed(response_created(), response_done())

        live.socket.sent.clear()
        context.add_message({"role": "user", "content": "What's the weather?"})
        await _push(live, context, FrameDirection.UPSTREAM)

        assert live.socket.kinds() == []

        await _append_text_turn(live, context, "typed turn")

        assert live.socket.user_texts() == ["typed turn"]


@pytest.mark.asyncio
async def test_a_manual_turn_is_not_sent_again_when_its_transcript_lands():
    """A manual turn commits the caller's audio, so Voice Live already has the turn."""
    session = events.SessionProperties(
        turn_detection=None,
        input_audio_transcription=events.InputAudioTranscription(model="azure-speech"),
    )
    context = _context()
    async with _started(context, session) as live:
        await live.send(UserStoppedSpeakingFrame())
        await _transcription_completed(live, "What is the capital of France?")
        await live.socket.feed(response_created(), response_done())
        live.socket.sent.clear()

        context.add_message({"role": "user", "content": "What is the capital of France?"})
        await _push(live, context)

        assert live.socket.user_texts() == []
        assert "response.create" not in live.socket.kinds()


@pytest.mark.asyncio
async def test_an_assistant_message_does_not_create_a_turn():
    context = _context()
    async with _started(context) as live:
        context.add_message({"role": "assistant", "content": "Paris."})
        await _push(live, context)

        assert live.socket.user_texts() == []
        assert "response.create" not in live.socket.kinds()


@pytest.mark.asyncio
async def test_list_content_is_flattened_to_text():
    context = _context()
    async with _started(context) as live:
        await _append_text_turn(
            live,
            context,
            [{"type": "text", "text": "What is"}, {"type": "text", "text": "the time?"}],
        )

        assert live.socket.user_texts() == ["What is the time?"]
