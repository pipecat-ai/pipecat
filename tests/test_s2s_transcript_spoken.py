#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Spoken reply transcripts follow the same segment lifecycle across realtime services."""

import asyncio
from unittest.mock import AsyncMock

import pytest

from pipecat.frames.frames import (
    AggregatedTextFrame,
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    InterruptionFrame,
    LLMTextFrame,
    TextType,
    TTSTextFrame,
)
from pipecat.observers.base_observer import FramePushed
from pipecat.processors.frame_processor import FrameDirection
from pipecat.processors.frameworks.rtvi.observer import RTVIObserver, RTVIObserverParams
from pipecat.services.azure.voice_live.llm import AzureVoiceLiveLLMService
from pipecat.services.inworld.realtime.llm import InworldRealtimeLLMService
from pipecat.services.openai.realtime.llm import OpenAIRealtimeLLMService
from pipecat.services.xai.realtime.llm import GrokRealtimeLLMService
from pipecat.tests.utils import WaitUntilFrame
from pipecat.transports.base_output import BaseOutputTransport
from pipecat.transports.base_transport import TransportParams
from tests.openai_realtime_helpers import FakeRealtimeServer, ServerEventFrame, run_realtime


async def _spoken_reply(service_class, item_id):
    azure = service_class is AzureVoiceLiveLLMService
    kwargs = {"endpoint": "https://my-resource.services.ai.azure.com"} if azure else {}
    service = service_class(api_key="test", **kwargs)
    delta = {
        "type": "response.audio_transcript.delta"
        if azure
        else "response.output_audio_transcript.delta",
        "response_id": "response-1",
        "output_index": 0,
        "content_index": 0,
        "delta": "Hello there.",
    }
    if item_id is not None:
        delta["item_id"] = item_id

    # Keep the pipeline open until the receive task pushes the final transcript frame.
    transcript_pushed = asyncio.Event()

    @service.event_handler("on_after_push_frame")
    async def on_after_push_frame(processor, frame):
        if isinstance(frame, TTSTextFrame):
            transcript_pushed.set()

    frames, _ = await run_realtime(
        service,
        FakeRealtimeServer(service_class.__module__),
        [ServerEventFrame(delta), WaitUntilFrame(condition=transcript_pushed.is_set)],
    )
    return [f for f in frames if isinstance(f, (LLMTextFrame, AggregatedTextFrame))]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("service_class", "item_id"),
    [
        (OpenAIRealtimeLLMService, "item-1"),
        (InworldRealtimeLLMService, "item-1"),
        (GrokRealtimeLLMService, "item-1"),
        (AzureVoiceLiveLLMService, "item-1"),
        (AzureVoiceLiveLLMService, None),
    ],
)
async def test_spoken_reply_announces_each_segment_once(service_class, item_id):
    frames = await _spoken_reply(service_class, item_id)
    llm_text, announcement, spoken = frames
    assert isinstance(llm_text, LLMTextFrame)
    assert type(announcement) is AggregatedTextFrame
    assert isinstance(spoken, TTSTextFrame)
    assert all(f.text == "Hello there." and f.llm_provider_item_id == item_id for f in frames)
    assert [f.append_to_context for f in frames] == [False, False, True]
    assert announcement.text_type == spoken.text_type == TextType.SENTENCE
    assert announcement.includes_inter_frame_spaces and spoken.includes_inter_frame_spaces
    assert announcement.will_be_spoken and spoken.will_be_spoken
    assert spoken.segment_id == announcement.id


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("end_frame", "end_message"),
    [
        (BotStoppedSpeakingFrame, "bot-stopped-speaking"),
        (InterruptionFrame, "bot-interrupted"),
    ],
)
async def test_rtvi_reports_the_transcript_as_new_then_completed(end_frame, end_message):
    llm_text, announcement, spoken = await _spoken_reply(OpenAIRealtimeLLMService, "item-1")
    observer = RTVIObserver(params=RTVIObserverParams(tts_raw_text_enabled=True))
    sent = []
    observer.send_rtvi_message = AsyncMock(side_effect=sent.append)
    transport = BaseOutputTransport(TransportParams())

    async def push(frame):
        await observer.on_push_frame(
            FramePushed(
                source=transport,
                destination=transport,
                frame=frame,
                direction=FrameDirection.DOWNSTREAM,
                timestamp=0,
                first_push=True,
            )
        )

    def raw_text():
        return [m.data.text for m in sent if m.type == "tts-raw-text"]

    for frame in [BotStartedSpeakingFrame(), llm_text, announcement]:
        await push(frame)

    # Raw text streams as spoken, even when bot-output waits for a sentence boundary.
    assert raw_text() == []
    await push(spoken)
    assert raw_text() == ["Hello there."]

    await push(end_frame())
    assert raw_text() == ["Hello there."]
    events = ("bot-output", "bot-stopped-speaking", "bot-interrupted")
    assert [m.type for m in sent if m.type in events] == ["bot-output", "bot-output", end_message]
    outputs = [m.data for m in sent if m.type == "bot-output"]
    assert [(d.text, d.will_be_spoken, d.spoken_status) for d in outputs] == [
        ("Hello there.", True, "new"),
        ("Hello there.", True, "completed"),
    ]
    assert outputs[0].segment_id == outputs[1].segment_id == announcement.id
