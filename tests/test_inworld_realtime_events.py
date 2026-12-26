#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for provider metadata carried by Inworld transcription events."""

import json

import pytest

from pipecat.services.inworld.realtime import events


@pytest.mark.parametrize(
    "event_type, payload",
    [
        (
            "conversation.item.input_audio_transcription.delta",
            {"item_id": "item-1", "content_index": 0, "delta": "hello"},
        ),
        (
            "conversation.item.input_audio_transcription.completed",
            {"item_id": "item-1", "transcript": "hello"},
        ),
    ],
)
def test_transcription_events_preserve_provider_data(event_type, payload):
    provider_data = {"voiceProfile": {"accent": [{"label": "en-US", "confidence": 0.9}]}}
    raw = json.dumps(
        {"event_id": "evt-1", "type": event_type, **payload, "providerData": provider_data}
    )

    event = events.parse_server_event(raw)

    assert event.provider_data == provider_data
