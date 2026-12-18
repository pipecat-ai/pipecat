#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Unit tests for LLMServiceMetadataFrame."""

import pytest

from pipecat.frames.frames import Frame, LLMServiceKind, LLMServiceMetadataFrame, TextFrame
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.tests.utils import run_test


@pytest.mark.parametrize(
    "kind, answers_user_turns_on_its_own, user_transcript_can_trail_turn, "
    "keeps_own_conversation_history, answers_in_audio",
    [
        (LLMServiceKind.CASCADE, False, False, False, False),
        (LLMServiceKind.AUDIO_INPUT, True, True, False, False),
        (LLMServiceKind.REALTIME, True, True, True, True),
    ],
)
def test_a_kind_of_llm_service_implies_its_characteristics(
    kind,
    answers_user_turns_on_its_own,
    user_transcript_can_trail_turn,
    keeps_own_conversation_history,
    answers_in_audio,
):
    assert kind.answers_user_turns_on_its_own is answers_user_turns_on_its_own
    assert kind.user_transcript_can_trail_turn is user_transcript_can_trail_turn
    assert kind.keeps_own_conversation_history is keeps_own_conversation_history
    assert kind.answers_in_audio is answers_in_audio


@pytest.mark.parametrize("kind", list(LLMServiceKind))
def test_a_metadata_frame_says_what_its_kind_implies(kind):
    frame = LLMServiceMetadataFrame(service_name="llm", kind=kind)

    assert frame.answers_user_turns_on_its_own is kind.answers_user_turns_on_its_own
    assert frame.user_transcript_can_trail_turn is kind.user_transcript_can_trail_turn
    assert frame.keeps_own_conversation_history is kind.keeps_own_conversation_history
    assert frame.answers_in_audio is kind.answers_in_audio


def test_an_llm_service_is_a_cascade_llm_unless_it_says_otherwise():
    assert LLMServiceMetadataFrame(service_name="llm").kind is LLMServiceKind.CASCADE


def test_the_deprecated_realtime_flag_still_announces_a_realtime_service():
    with pytest.warns(DeprecationWarning, match=r"Use `kind=LLMServiceKind.REALTIME` instead"):
        frame = LLMServiceMetadataFrame(service_name="llm", is_realtime_service=True)

    assert frame.kind is LLMServiceKind.REALTIME
    assert frame.keeps_own_conversation_history


@pytest.mark.parametrize(
    "kind, is_realtime_service",
    [
        (LLMServiceKind.CASCADE, False),
        (LLMServiceKind.AUDIO_INPUT, False),
        (LLMServiceKind.REALTIME, True),
    ],
)
def test_reading_the_deprecated_realtime_flag_follows_the_kind_and_warns(kind, is_realtime_service):
    frame = LLMServiceMetadataFrame(service_name="llm", kind=kind)

    with pytest.warns(DeprecationWarning, match=r"Use `LLMServiceMetadataFrame.kind` instead"):
        assert frame.is_realtime_service is is_realtime_service


def test_the_deprecated_realtime_flag_contradicting_the_kind_is_rejected():
    with pytest.raises(ValueError, match="one kind"):
        LLMServiceMetadataFrame(
            service_name="llm", is_realtime_service=True, kind=LLMServiceKind.AUDIO_INPUT
        )


class _AnnouncesARealtimeService(FrameProcessor):
    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        if isinstance(frame, TextFrame):
            await self.broadcast_frame_instance(
                LLMServiceMetadataFrame(service_name="llm", kind=LLMServiceKind.REALTIME)
            )
        else:
            await self.push_frame(frame, direction)


@pytest.mark.asyncio
async def test_broadcasting_a_frame_copies_its_kind_without_the_deprecated_flag(recwarn):
    down_frames, up_frames = await run_test(
        _AnnouncesARealtimeService(),
        frames_to_send=[TextFrame(text="announce")],
        expected_down_frames=[LLMServiceMetadataFrame],
        expected_up_frames=[LLMServiceMetadataFrame],
    )

    for frame in (*down_frames, *up_frames):
        assert isinstance(frame, LLMServiceMetadataFrame)
        assert frame.kind is LLMServiceKind.REALTIME
    assert not [w for w in recwarn if "is_realtime_service" in str(w.message)]
