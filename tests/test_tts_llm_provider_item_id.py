#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests that a TTS service keeps ``llm_provider_item_id`` on the text it pushes.

An LLM service whose provider keeps the conversation as items with ids names,
on the text it pushes, the item the text is from. A TTS service speaks that
text and pushes text frames of its own for it, and those name the same item.
"""

import asyncio
import unittest
from collections.abc import AsyncGenerator

from pipecat.frames.frames import (
    AggregatedTextFrame,
    Frame,
    LLMContextRealtimeMessageWrittenFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
    TTSAudioRawFrame,
    TTSStoppedFrame,
    TTSTextFrame,
)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import LLMContextAggregatorPair
from pipecat.services.tts_service import TTSService
from pipecat.tests.utils import SleepFrame, run_test

_AUDIO = b"\x00\x01" * 320
_SAMPLE_RATE = 16000


class _SentenceTTSService(TTSService):
    """A TTS service that pushes a text frame for each sentence it speaks."""

    def __init__(self, **kwargs):
        super().__init__(
            push_start_frame=True,
            push_stop_frames=True,
            push_text_frames=True,
            sample_rate=_SAMPLE_RATE,
            **kwargs,
        )

    def can_generate_metrics(self) -> bool:
        return False

    async def run_tts(self, text: str, context_id: str) -> AsyncGenerator[Frame, None]:
        yield TTSAudioRawFrame(
            audio=_AUDIO, sample_rate=_SAMPLE_RATE, num_channels=1, context_id=context_id
        )


class _WordTTSService(TTSService):
    """A TTS service that pushes a text frame for each word, timed, some time after the request."""

    def __init__(self, **kwargs):
        super().__init__(
            push_start_frame=True,
            push_text_frames=False,
            pause_frame_processing=False,
            sample_rate=_SAMPLE_RATE,
            **kwargs,
        )

    def can_generate_metrics(self) -> bool:
        return False

    async def run_tts(self, text: str, context_id: str) -> AsyncGenerator[Frame, None]:
        async def deliver():
            await asyncio.sleep(0.05)
            await self.add_word_timestamps(
                [(word, i * 0.1) for i, word in enumerate(text.split())], context_id=context_id
            )
            await self.append_to_audio_context(
                context_id,
                TTSAudioRawFrame(
                    audio=_AUDIO, sample_rate=_SAMPLE_RATE, num_channels=1, context_id=context_id
                ),
            )
            await self.append_to_audio_context(context_id, TTSStoppedFrame(context_id=context_id))
            await self.remove_audio_context(context_id)

        self.create_task(deliver(), name=f"deliver_{context_id}")
        if False:
            yield


def _response(*chunks: str, item_id: str | None, skip_tts: bool = False) -> list[Frame]:
    """An LLM response as it streams, its text naming the provider item it is from."""
    frames: list[Frame] = [
        LLMFullResponseStartFrame(),
        *(LLMTextFrame(chunk) for chunk in chunks),
        LLMFullResponseEndFrame(),
    ]
    for frame in frames:
        if isinstance(frame, LLMTextFrame):
            frame.llm_provider_item_id = item_id
        if skip_tts:
            frame.skip_tts = True
    return frames


def _context_text(down_frames) -> list[tuple[str, str | None]]:
    """The text frames bound for the context, each with the provider item it names."""
    return [
        (frame.text.strip(), frame.llm_provider_item_id)
        for frame in down_frames
        if isinstance(frame, AggregatedTextFrame) and frame.append_to_context
    ]


class TestTTSLLMProviderItemId(unittest.IsolatedAsyncioTestCase):
    async def test_a_sentence_the_tts_speaks_names_the_item_of_its_llm_text(self):
        down_frames, _ = await run_test(
            _SentenceTTSService(),
            frames_to_send=[
                *_response("Hello ", "there. ", "How are you?", item_id="item_1"),
                SleepFrame(sleep=0.2),
            ],
            expected_down_frames=None,
        )

        self.assertEqual(
            [(f.text, f.llm_provider_item_id) for f in down_frames if isinstance(f, TTSTextFrame)],
            [("Hello there.", "item_1"), ("How are you?", "item_1")],
        )

    async def test_a_word_the_tts_speaks_names_the_item_of_its_llm_text(self):
        down_frames, _ = await run_test(
            _WordTTSService(),
            frames_to_send=[
                *_response("Hello ", "there.", item_id="item_1"),
                SleepFrame(sleep=0.3),
            ],
            expected_down_frames=None,
        )

        self.assertEqual(
            [(f.text, f.llm_provider_item_id) for f in down_frames if isinstance(f, TTSTextFrame)],
            [("Hello", "item_1"), ("there.", "item_1")],
        )

    async def test_each_response_keeps_its_own_item_when_the_next_arrives_before_it_is_spoken(self):
        # The service is given the second response's text before it has pushed
        # the first's words, which still name the first response's item.
        down_frames, _ = await run_test(
            _WordTTSService(),
            frames_to_send=[
                *_response("Hello there.", item_id="item_1"),
                *_response("Goodbye now.", item_id="item_2"),
                SleepFrame(sleep=0.4),
            ],
            expected_down_frames=None,
        )

        self.assertEqual(
            [(f.text, f.llm_provider_item_id) for f in down_frames if isinstance(f, TTSTextFrame)],
            [("Hello", "item_1"), ("there.", "item_1"), ("Goodbye", "item_2"), ("now.", "item_2")],
        )

    async def test_text_the_tts_leaves_unspoken_names_the_item_of_its_llm_text(self):
        down_frames, _ = await run_test(
            _SentenceTTSService(),
            frames_to_send=[
                *_response("Hello ", "there.", item_id="item_1", skip_tts=True),
                SleepFrame(sleep=0.1),
            ],
            expected_down_frames=None,
        )

        self.assertEqual(_context_text(down_frames), [("Hello there.", "item_1")])

    async def test_text_that_names_no_item_is_pushed_naming_none(self):
        for service in (_SentenceTTSService(), _WordTTSService()):
            with self.subTest(service=type(service).__name__):
                down_frames, _ = await run_test(
                    service,
                    frames_to_send=[
                        *_response("Hello there.", item_id="item_1"),
                        *_response("Goodbye now.", item_id=None),
                        SleepFrame(sleep=0.4),
                    ],
                    expected_down_frames=None,
                )

                self.assertEqual(
                    [
                        (f.text, f.llm_provider_item_id)
                        for f in down_frames
                        if isinstance(f, TTSTextFrame)
                    ][-1],
                    ("Goodbye now." if isinstance(service, _SentenceTTSService) else "now.", None),
                )

    async def test_the_assistant_aggregator_names_the_item_of_a_reply_a_tts_spoke(self):
        # A realtime service that outputs text only, with a TTS service to speak
        # it: the reply's message is written from the TTS service's text frames.
        for service in (_SentenceTTSService(), _WordTTSService()):
            with self.subTest(service=type(service).__name__):
                context = LLMContext()
                pair = LLMContextAggregatorPair(context, realtime_service_mode=True)

                _, up_frames = await run_test(
                    Pipeline([pair.user(), service, pair.assistant()]),
                    frames_to_send=[
                        *_response("Hello there.", item_id="item_1"),
                        SleepFrame(sleep=0.4),
                    ],
                    expected_down_frames=None,
                    expected_up_frames=None,
                )

                (reply,) = context.get_messages()
                self.assertEqual(reply, {"role": "assistant", "content": "Hello there."})
                (written,) = [
                    f for f in up_frames if isinstance(f, LLMContextRealtimeMessageWrittenFrame)
                ]
                self.assertIs(written.message, reply)
                self.assertEqual(written.provider_item_ids, ["item_1"])


if __name__ == "__main__":
    unittest.main()
