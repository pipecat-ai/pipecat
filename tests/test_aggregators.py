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

    async def test_sentence_boundary_inside_a_frame_starts_the_next_sentence(self):
        aggregator = SentenceAggregator()

        (received_down, _) = await run_test(
            aggregator,
            frames_to_send=[TextFrame(text="Hello. How are"), TextFrame(text=" you?")],
            expected_down_frames=None,
        )
        assert [frame.text for frame in received_down] == ["Hello. ", "How are you?"]

    async def test_sentence_boundary_inside_a_frame_keeps_an_abbreviation(self):
        aggregator = SentenceAggregator()

        (received_down, _) = await run_test(
            aggregator,
            frames_to_send=[
                TextFrame(text="Hi there. I"),
                TextFrame(text=" am Dr"),
                TextFrame(text=". Smith."),
            ],
            expected_down_frames=None,
        )
        assert [frame.text for frame in received_down] == ["Hi there. ", "I am Dr. Smith."]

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


if __name__ == "__main__":
    unittest.main()
