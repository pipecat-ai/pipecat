#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

import unittest

from pipecat.frames.frames import (
    ImageRawFrame,
    InterruptionFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    OutputAudioRawFrame,
    OutputImageRawFrame,
    StopFrame,
    TextFrame,
)
from pipecat.processors.aggregators.gated import GatedAggregator
from pipecat.processors.aggregators.sentence import SentenceAggregator
from pipecat.tests.utils import SleepFrame, run_test


class TestSentenceAggregator(unittest.IsolatedAsyncioTestCase):
    async def test_sentence_aggregator(self):
        aggregator = SentenceAggregator()

        sentence = "Hello, world. How are you? I am fine!"

        frames_to_send = []
        for word in sentence.split(" "):
            frames_to_send.append(TextFrame(text=word + " "))

        expected_down_frames = [TextFrame, TextFrame, TextFrame]

        (received_down, _) = await run_test(
            aggregator,
            frames_to_send=frames_to_send,
            expected_down_frames=expected_down_frames,
        )
        assert received_down[-3].text == "Hello, world. "
        assert received_down[-2].text == "How are you? "
        assert received_down[-1].text == "I am fine! "

    async def test_interruption_drops_partial_sentence(self):
        aggregator = SentenceAggregator()

        (received_down, _) = await run_test(
            aggregator,
            frames_to_send=[
                TextFrame(text="Let me check the"),
                SleepFrame(sleep=0.1),
                InterruptionFrame(),
                SleepFrame(sleep=0.1),
                TextFrame(text="Okay."),
            ],
            expected_down_frames=[InterruptionFrame, TextFrame],
        )
        assert received_down[-1].text == "Okay."

    async def test_text_after_a_boundary_stays_with_the_next_sentence(self):
        aggregator = SentenceAggregator()

        (received_down, _) = await run_test(
            aggregator,
            frames_to_send=[
                TextFrame(text="Hello, world. How"),
                TextFrame(text=" are you?"),
            ],
            expected_down_frames=[TextFrame, TextFrame],
        )
        assert received_down[0].text == "Hello, world."
        assert received_down[1].text == " How are you?"

    async def test_several_sentences_in_one_frame_are_emitted_separately(self):
        aggregator = SentenceAggregator()

        (received_down, _) = await run_test(
            aggregator,
            frames_to_send=[TextFrame(text="Hello, world. How are you?")],
            expected_down_frames=[TextFrame, TextFrame],
        )
        assert received_down[0].text == "Hello, world."
        assert received_down[1].text == " How are you?"

    async def test_abbreviation_before_a_boundary_stays_in_its_sentence(self):
        aggregator = SentenceAggregator()

        (received_down, _) = await run_test(
            aggregator,
            frames_to_send=[TextFrame(text="We met at 5 p.m. Then we left.")],
            expected_down_frames=[TextFrame, TextFrame],
        )
        assert received_down[0].text == "We met at 5 p.m."
        assert received_down[1].text == " Then we left."

    async def test_partial_sentence_after_a_boundary_is_flushed_at_end(self):
        aggregator = SentenceAggregator()

        (received_down, _) = await run_test(
            aggregator,
            frames_to_send=[TextFrame(text="Hello, world. How")],
            expected_down_frames=[TextFrame, TextFrame],
        )
        assert received_down[0].text == "Hello, world."
        assert received_down[1].text == " How"


class TestGatedAggregator(unittest.IsolatedAsyncioTestCase):
    async def test_gated_aggregator(self):
        gated_aggregator = GatedAggregator(
            gate_open_fn=lambda frame: isinstance(frame, ImageRawFrame),
            gate_close_fn=lambda frame: isinstance(frame, LLMFullResponseStartFrame),
            start_open=False,
        )

        frames_to_send = [
            LLMFullResponseStartFrame(),
            TextFrame("Hello, "),
            TextFrame("world."),
            OutputAudioRawFrame(audio=b"hello", sample_rate=16000, num_channels=1),
            OutputImageRawFrame(image=b"image", size=(0, 0), format="RGB"),
            OutputAudioRawFrame(audio=b"world", sample_rate=16000, num_channels=1),
            LLMFullResponseEndFrame(),
        ]

        expected_down_frames = [
            OutputImageRawFrame,
            LLMFullResponseStartFrame,
            TextFrame,
            TextFrame,
            OutputAudioRawFrame,
            OutputAudioRawFrame,
            LLMFullResponseEndFrame,
        ]

        (received_down, _) = await run_test(
            gated_aggregator,
            frames_to_send=frames_to_send,
            expected_down_frames=expected_down_frames,
        )

    async def test_closed_gate_drops_held_frames_on_end(self):
        gated_aggregator = GatedAggregator(
            gate_open_fn=lambda frame: isinstance(frame, ImageRawFrame),
            gate_close_fn=lambda frame: isinstance(frame, LLMFullResponseStartFrame),
            start_open=False,
        )

        # run_test ends with an EndFrame, which has to get through the closed gate.
        await run_test(
            gated_aggregator,
            frames_to_send=[TextFrame("Hello, "), TextFrame("world.")],
            expected_down_frames=[],
        )

    async def test_closed_gate_passes_stop_frame(self):
        gated_aggregator = GatedAggregator(
            gate_open_fn=lambda frame: isinstance(frame, ImageRawFrame),
            gate_close_fn=lambda frame: isinstance(frame, LLMFullResponseStartFrame),
            start_open=False,
        )

        await run_test(
            gated_aggregator,
            frames_to_send=[TextFrame("Hello, "), TextFrame("world."), StopFrame()],
            expected_down_frames=[StopFrame],
            send_end_frame=False,
        )

        (received_down, _) = await run_test(
            gated_aggregator,
            frames_to_send=[OutputImageRawFrame(image=b"image", size=(0, 0), format="RGB")],
            expected_down_frames=[OutputImageRawFrame, TextFrame, TextFrame],
        )
        assert received_down[1].text == "Hello, "
        assert received_down[2].text == "world."


if __name__ == "__main__":
    unittest.main()
