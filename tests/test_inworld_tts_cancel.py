#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for how InworldTTSService ends its server-side contexts."""

import pytest

from pipecat.frames.frames import (
    CancelFrame,
    InterruptionFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
)
from pipecat.services.inworld.tts import InworldTTSService
from pipecat.tests.utils import SleepFrame, run_test
from tests.inworld_tts_helpers import fake_inworld, message_kinds


@pytest.mark.asyncio
async def test_completed_turn_closes_context(monkeypatch):
    sent = fake_inworld(monkeypatch)

    await run_test(
        InworldTTSService(api_key="test-key"),
        frames_to_send=[
            LLMFullResponseStartFrame(),
            LLMTextFrame("Hello there. "),
            LLMFullResponseEndFrame(),
        ],
    )

    assert message_kinds(sent)[-1] == "close_context"
    assert "cancel_context" not in message_kinds(sent)


@pytest.mark.asyncio
async def test_interruption_cancels_context(monkeypatch):
    sent = fake_inworld(monkeypatch, answer=False)

    await run_test(
        InworldTTSService(api_key="test-key"),
        frames_to_send=[
            LLMFullResponseStartFrame(),
            LLMTextFrame("Hello there. "),
            LLMTextFrame("How are"),
            SleepFrame(sleep=0.1),
            InterruptionFrame(),
        ],
    )

    assert message_kinds(sent) == ["create", "send_text", "cancel_context"]
    assert len({m["contextId"] for m in sent}) == 1


@pytest.mark.asyncio
async def test_interruption_after_turn_completed_cancels_context(monkeypatch):
    sent = fake_inworld(monkeypatch, answer=False)

    await run_test(
        InworldTTSService(api_key="test-key"),
        frames_to_send=[
            LLMFullResponseStartFrame(),
            LLMTextFrame("Hello there. How are you? "),
            LLMFullResponseEndFrame(),
            SleepFrame(sleep=0.1),
            InterruptionFrame(),
        ],
    )

    assert message_kinds(sent)[-2:] == ["close_context", "cancel_context"]
    assert len({m["contextId"] for m in sent}) == 1


@pytest.mark.asyncio
async def test_disconnect_cancels_open_contexts(monkeypatch):
    sent = fake_inworld(monkeypatch, answer=False)

    await run_test(
        InworldTTSService(api_key="test-key"),
        frames_to_send=[
            LLMFullResponseStartFrame(),
            LLMTextFrame("Hello there. "),
            LLMTextFrame("How are"),
            SleepFrame(sleep=0.1),
            CancelFrame(),
        ],
        send_end_frame=False,
    )

    assert sent[-1] == {"cancel_context": {}, "contextId": sent[0]["contextId"]}
