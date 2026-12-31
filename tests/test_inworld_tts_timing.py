#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for InworldTTSService word timing when contexts overlap.

Every text is the same two-word sentence, synthesized as a generation of its own
that lasts two seconds and whose timestamps start at zero.
"""

import pytest

from pipecat.frames.frames import (
    InterruptionFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
    TTSTextFrame,
    TTSUpdateSettingsFrame,
)
from pipecat.services.inworld.tts import InworldTTSService
from pipecat.tests.utils import SleepFrame, run_test
from pipecat.transcriptions.language import Language
from tests.inworld_tts_helpers import fake_inworld

LATENCY = 0.2

ALIGNMENT = {
    "words": ["Hi", "there."],
    "wordStartTimeSeconds": [0.0, 1.0],
    "wordEndTimeSeconds": [1.0, 2.0],
}


def _change_language():
    return TTSUpdateSettingsFrame(delta=InworldTTSService.Settings(language=Language.ES))


async def _word_times(monkeypatch, frames_to_send) -> list[list[float]]:
    """Run the frames and return each context's word times, in seconds."""
    fake_inworld(monkeypatch, word_alignment=ALIGNMENT, latency=LATENCY, complete_each_text=True)

    down, _ = await run_test(
        InworldTTSService(
            api_key="test-key", settings=InworldTTSService.Settings(language=Language.EN)
        ),
        frames_to_send=frames_to_send,
    )

    times: dict[str | None, list[float]] = {}
    for frame in down:
        if isinstance(frame, TTSTextFrame):
            assert frame.pts is not None
            times.setdefault(frame.context_id, []).append(frame.pts / 1e9)
    return list(times.values())


@pytest.mark.asyncio
async def test_late_generation_of_the_old_context_does_not_delay_the_new_one(monkeypatch):
    old, new = await _word_times(
        monkeypatch,
        [
            LLMFullResponseStartFrame(),
            LLMTextFrame("Hi there. "),
            LLMTextFrame("Hi"),
            _change_language(),
            LLMTextFrame(" there. "),
            LLMFullResponseEndFrame(),
            SleepFrame(sleep=2 * LATENCY),
        ],
    )

    assert old[1] - old[0] == pytest.approx(1.0)
    assert new[1] - new[0] == pytest.approx(1.0)
    # The new context starts no later than the old one's last word ends.
    assert new[0] - old[-1] <= 1.0


@pytest.mark.asyncio
async def test_settings_change_keeps_the_offset_of_the_old_context(monkeypatch):
    old, _ = await _word_times(
        monkeypatch,
        [
            LLMFullResponseStartFrame(),
            LLMTextFrame("Hi there. "),
            LLMTextFrame("Hi"),
            SleepFrame(sleep=2 * LATENCY),
            # Sends the second sentence, whose audio arrives after the change.
            LLMTextFrame(" there. "),
            LLMTextFrame("Hi"),
            _change_language(),
            LLMTextFrame(" there. "),
            LLMFullResponseEndFrame(),
            SleepFrame(sleep=2 * LATENCY),
        ],
    )

    assert [t - old[0] for t in old] == pytest.approx([0.0, 1.0, 2.0, 3.0])


@pytest.mark.asyncio
async def test_words_arriving_after_an_interruption_are_dropped(monkeypatch):
    interrupted, following = await _word_times(
        monkeypatch,
        [
            LLMFullResponseStartFrame(),
            LLMTextFrame("Hi there. "),
            LLMTextFrame("Hi"),
            SleepFrame(sleep=2 * LATENCY),
            # Sends the second sentence, whose audio arrives after the interruption.
            LLMTextFrame(" there. "),
            LLMTextFrame("Hi"),
            SleepFrame(sleep=LATENCY / 4),
            InterruptionFrame(),
            SleepFrame(sleep=2 * LATENCY),
            LLMFullResponseStartFrame(),
            LLMTextFrame("Hi there. "),
            LLMFullResponseEndFrame(),
            SleepFrame(sleep=2 * LATENCY),
        ],
    )

    assert len(interrupted) == 2
    assert len(following) == 2
