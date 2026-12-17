#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for text-injected user turns in AzureVoiceLiveLLMService.

These tests push context frames to a service on a fake connection and assert
on the client events it sends. An audio turn reaches Voice Live as audio and
gets a response for it; a turn that only appears in the context has to be sent.
"""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import pytest

from pipecat.frames.frames import LLMContextFrame, UserStoppedSpeakingFrame
from pipecat.processors.aggregators.llm_context import LLMContext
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


async def _push(live: VoiceLive, context: LLMContext):
    await live.send(LLMContextFrame(context=context))


async def _transcription_completed(live: VoiceLive, transcript: str):
    await live.socket.feed(transcription_completed(transcript))


def _context() -> LLMContext:
    return LLMContext([{"role": "developer", "content": "Be brief."}])


@pytest.mark.asyncio
async def test_a_text_user_turn_is_sent_and_answered():
    """Nothing else carries the turn to the service when there is no audio."""
    context = _context()
    async with _started(context) as live:
        context.add_message({"role": "user", "content": "What is the capital of France?"})
        await _push(live, context)

        assert live.socket.user_texts() == ["What is the capital of France?"]
        assert "response.create" in live.socket.kinds()


@pytest.mark.asyncio
async def test_a_text_turn_during_a_response_is_answered_when_it_finishes():
    """Voice Live rejects a second response while one is running."""
    context = _context()
    async with _started(context) as live:
        await live.socket.feed(response_created())

        context.add_message({"role": "user", "content": "What is the capital of Japan?"})
        await _push(live, context)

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
async def test_a_tool_result_landing_first_does_not_release_the_server_vad_turn():
    """The transcript is written after the response starts, so a tool result can land first."""
    context = _context()
    async with _started(context) as live:
        await _transcription_completed(live, "What's the weather?")

        # The spoken turn's tool call completes before its transcript is written.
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
        await _push(live, context)
        await live.socket.feed(response_created(), response_done())

        live.socket.sent.clear()
        context.add_message({"role": "user", "content": "What's the weather?"})
        await _push(live, context)

        assert live.socket.user_texts() == []
        assert "response.create" not in live.socket.kinds()

        context.add_message({"role": "user", "content": "typed turn"})
        await _push(live, context)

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
async def test_an_empty_repeat_transcription_does_not_release_the_claim():
    """Voice Live reports an empty transcript for an item again once the next audio commits."""
    context = _context()
    async with _started(context) as live:
        await _transcription_completed(live, "What is the capital of France?")
        await _transcription_completed(live, "")

        context.add_message({"role": "user", "content": "What is the capital of France?"})
        await _push(live, context)

        assert live.socket.user_texts() == []
        assert "response.create" not in live.socket.kinds()


def _shorten(context: LLMContext, replace_object: bool) -> LLMContext:
    """Replace a long history with a short one, in place or with a new context."""
    short = [{"role": "developer", "content": "Be brief."}]
    if replace_object:
        return LLMContext(short)
    context.set_messages(short)
    return context


@pytest.mark.parametrize("replace_object", [False, True], ids=["set-messages", "new-context"])
@pytest.mark.asyncio
async def test_a_text_turn_after_the_context_shrinks_is_sent(replace_object):
    """New messages are counted from a shorter context's length, not the old one's."""
    context = _context()
    async with _started(context) as live:
        for i in range(5):
            context.add_message({"role": "user", "content": f"Question {i}"})
            context.add_message({"role": "assistant", "content": f"Answer {i}"})
        await _push(live, context)

        context = _shorten(context, replace_object)
        await _push(live, context)
        live.socket.sent.clear()

        context.add_message({"role": "user", "content": "What is the capital of Spain?"})
        await _push(live, context)

        assert live.socket.user_texts() == ["What is the capital of Spain?"]
        assert "response.create" in live.socket.kinds()


@pytest.mark.asyncio
async def test_a_transcript_awaited_across_a_shrink_does_not_swallow_a_text_turn():
    context = _context()
    async with _started(context) as live:
        # The caller's transcript is pushed, but the context is replaced before it lands.
        await _transcription_completed(live, "What is the capital of France?")
        context.set_messages([])
        await _push(live, context)

        context.add_message({"role": "user", "content": "What is the capital of Spain?"})
        await _push(live, context)

        assert live.socket.user_texts() == ["What is the capital of Spain?"]


@pytest.mark.asyncio
async def test_list_content_is_flattened_to_text():
    context = _context()
    async with _started(context) as live:
        context.add_message(
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "What is"},
                    {"type": "text", "text": "the time?"},
                ],
            }
        )
        await _push(live, context)

        assert live.socket.user_texts() == ["What is the time?"]
