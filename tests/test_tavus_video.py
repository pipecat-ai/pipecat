#
# Copyright (c) 2024–2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for the Tavus video service."""

import time
from unittest.mock import MagicMock

import pytest

from pipecat.expressive.expression import ExpressionDelivery
from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    InterruptionFrame,
    SpeechOutputAudioRawFrame,
    TextType,
    TTSAudioRawFrame,
    TTSStoppedFrame,
    TTSTextFrame,
)
from pipecat.processors.frame_processor import FrameDirection
from pipecat.services.tavus.video import TavusVideoService
from pipecat.tests.utils import run_test
from pipecat.transports.tavus.transport import TavusEmotion
from pipecat.utils.time import seconds_to_nanoseconds
from tests.tavus_helpers import PipelineRun, tavus_fakes, wait_until


def _make_service() -> TavusVideoService:
    return TavusVideoService(api_key="test-key", replica_id="replica", session=MagicMock())


def _word(text: str, delivery: list[str], delay_secs: float | None, service: TavusVideoService):
    frame = TTSTextFrame(text, text_type=TextType.WORD, delivery=delivery)
    if delay_secs is not None:
        frame.pts = service.get_clock().get_time() + seconds_to_nanoseconds(delay_secs)
    return frame


@pytest.mark.asyncio
async def test_the_emotion_changes_when_the_word_is_heard():
    with tavus_fakes() as fakes:
        service = _make_service()
        run = PipelineRun(service)
        async with run.running():
            queued_at = time.monotonic()
            await run.send(_word("Wow", [ExpressionDelivery.SURPRISED], 0.2, service))
            await wait_until(fakes.daily.emotions, "the emotion")

    assert fakes.daily.emotions() == [TavusEmotion.SURPRISE]
    (sent,) = fakes.daily.messages("conversation.set_emotion")
    assert sent.sent_at - queued_at >= 0.15, "the emotion changed before the word was heard"


@pytest.mark.asyncio
async def test_an_interruption_drops_the_emotion_of_words_not_yet_heard():
    with tavus_fakes() as fakes:
        service = _make_service()
        run = PipelineRun(service)
        async with run.running():
            # Far enough out that a slow runner can't make the word heard before the
            # interruption; one left waiting would hold back the word after it.
            await run.send(_word("Wow", [ExpressionDelivery.SURPRISED], 60, service))
            await run.send(InterruptionFrame())
            await run.send(_word("Yes", [ExpressionDelivery.HAPPY], None, service))
            await wait_until(fakes.daily.emotions, "the emotion")

    assert fakes.daily.emotions() == [TavusEmotion.HAPPINESS]
    assert len(fakes.daily.messages("conversation.interrupt")) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("frame_type", [TTSAudioRawFrame, SpeechOutputAudioRawFrame])
async def test_the_bot_voice_goes_to_the_replica_instead_of_downstream(frame_type):
    with tavus_fakes() as fakes:
        service = _make_service()
        run = PipelineRun(service)
        frame = frame_type(audio=b"\x00\x01" * 2400, sample_rate=24000, num_channels=1)
        async with run.running():
            await run.send(frame, TTSStoppedFrame())
            await wait_until(
                lambda: any(echo["done"] for echo in fakes.daily.echoes()), "the utterance's end"
            )

    echoes = fakes.daily.echoes()
    assert {echo["inference_id"] for echo in echoes} == {str(frame.id)}
    assert b"".join(echo["audio"] for echo in echoes if not echo["done"]) == frame.audio
    assert not run.downstream.of_type(frame_type)


@pytest.mark.asyncio
async def test_bot_speaking_frames_pass_upstream():
    with tavus_fakes():
        service = _make_service()
        await run_test(
            service,
            frames_to_send=[BotStartedSpeakingFrame(), BotStoppedSpeakingFrame()],
            frames_to_send_direction=FrameDirection.UPSTREAM,
            expected_up_frames=[BotStartedSpeakingFrame, BotStoppedSpeakingFrame],
        )
