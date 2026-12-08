#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Unit tests for LLMServiceMetadataFrame."""

import pytest

from pipecat.frames.frames import LLMServiceMetadataFrame


@pytest.mark.parametrize(
    "kind, hears_user_audio, keeps_own_conversation_history, answers_in_audio",
    [
        ({}, False, False, False),
        ({"is_audio_input_service": True}, True, False, False),
        ({"is_realtime_service": True}, True, True, True),
    ],
)
def test_a_kind_of_llm_service_implies_its_characteristics(
    kind, hears_user_audio, keeps_own_conversation_history, answers_in_audio
):
    frame = LLMServiceMetadataFrame(service_name="llm", **kind)

    assert frame.hears_user_audio is hears_user_audio
    assert frame.keeps_own_conversation_history is keeps_own_conversation_history
    assert frame.answers_in_audio is answers_in_audio


def test_an_llm_service_is_one_kind_only():
    with pytest.raises(ValueError, match="not both"):
        LLMServiceMetadataFrame(
            service_name="llm", is_realtime_service=True, is_audio_input_service=True
        )
