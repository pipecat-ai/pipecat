#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for the bot output RTVIObserver sends for a speech-to-speech transcript."""

import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pipecat.processors.frameworks.rtvi.models as RTVI
from pipecat.frames.frames import (
    AggregatedTextFrame,
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    InterruptionFrame,
    TTSTextFrame,
)
from pipecat.observers.base_observer import FramePushed
from pipecat.processors.frame_processor import FrameDirection
from pipecat.processors.frameworks.rtvi.observer import RTVIObserver, RTVIObserverParams
from pipecat.services.openai.realtime.llm import OpenAIRealtimeLLMService
from pipecat.transports.base_output import BaseOutputTransport
from pipecat.transports.base_transport import TransportParams
from pipecat.utils.text.base_text_aggregator import TextType

DELTAS = ["Sure", ",", " let", "'s", " talk", " about", " Kal", "di", ".", " It", " began", " in"]


def _delta(text):
    # What a speech-to-speech service pushes for each piece of its transcript.
    frame = TTSTextFrame(text, text_type=TextType.SENTENCE)
    frame.includes_inter_frame_spaces = True
    return frame


def _announced_delta(text):
    # A piece of a transcript that the service announces before it is spoken.
    announcement = AggregatedTextFrame(text, TextType.SENTENCE)
    announcement.will_be_spoken = True
    announcement.includes_inter_frame_spaces = True
    spoken = TTSTextFrame(text, TextType.SENTENCE, segment_id=announcement.id)
    spoken.will_be_spoken = True
    spoken.includes_inter_frame_spaces = True
    return [announcement, spoken]


def _client(version):
    # An RTVI processor whose client has said which protocol it speaks.
    return SimpleNamespace(
        client_version=version, client_ready=True, push_transport_message=AsyncMock()
    )


class TestRTVIObserverTranscript(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.observer = self._observer()
        self.transport = BaseOutputTransport(TransportParams())

    def _observer(self, rtvi=None, **params):
        observer = RTVIObserver(
            rtvi=rtvi,
            params=RTVIObserverParams(bot_tts_enabled=True, tts_raw_text_enabled=True, **params),
        )
        observer.send_rtvi_message = AsyncMock()
        return observer

    async def _push(self, frame):
        await self.observer.on_push_frame(
            FramePushed(
                source=self.transport,
                destination=self.transport,
                frame=frame,
                direction=FrameDirection.DOWNSTREAM,
                timestamp=0,
                first_push=True,
            )
        )

    async def _push_deltas(self, deltas=DELTAS):
        await self._push(BotStartedSpeakingFrame())
        for text in deltas:
            await self._push(_delta(text))

    def _outputs(self):
        return [
            call.args[0].data
            for call in self.observer.send_rtvi_message.await_args_list
            if isinstance(call.args[0], RTVI.BotOutputMessage)
        ]

    def _output_texts(self):
        return [data.text for data in self._outputs()]

    async def test_deltas_are_sent_as_whole_sentences(self):
        await self._push_deltas()

        self.assertEqual(self._output_texts(), ["Sure, let's talk about Kaldi."])

    async def test_the_sentence_that_never_ends_is_sent_when_the_bot_stops(self):
        await self._push_deltas()
        await self._push(BotStoppedSpeakingFrame())

        self.assertEqual(self._output_texts(), ["Sure, let's talk about Kaldi.", "It began in"])

    async def test_the_sentence_cut_off_is_sent_on_an_interruption(self):
        await self._push_deltas()
        await self._push(InterruptionFrame())

        self.assertEqual(self._output_texts(), ["Sure, let's talk about Kaldi.", "It began in"])

    async def test_each_sentence_is_a_segment_of_its_own(self):
        await self._push_deltas()
        await self._push(BotStoppedSpeakingFrame())

        first, second = self._outputs()
        self.assertNotEqual(first.segment_id, second.segment_id)
        self.assertEqual(first.output_type, TextType.SENTENCE)

    async def test_text_waits_for_the_bot_to_speak(self):
        for text in DELTAS:
            await self._push(_delta(text))
        self.assertEqual(self._outputs(), [])

        await self._push(BotStartedSpeakingFrame())

        self.assertEqual(self._output_texts(), ["Sure, let's talk about Kaldi."])

    async def test_the_tts_text_messages_still_carry_each_delta(self):
        await self._push_deltas(["Sure", ",", " ok."])

        tts_texts = [
            call.args[0].data.text
            for call in self.observer.send_rtvi_message.await_args_list
            if isinstance(call.args[0], RTVI.BotTTSTextMessage)
        ]
        raw_texts = [
            call.args[0].data.text
            for call in self.observer.send_rtvi_message.await_args_list
            if isinstance(call.args[0], RTVI.TTSRawTextMessage)
        ]
        self.assertEqual(tts_texts, ["Sure", ",", " ok."])
        self.assertEqual(raw_texts, ["Sure", ",", " ok."])

    async def test_a_transcript_of_a_skipped_text_type_is_not_sent(self):
        self.observer = self._observer(skip_text_types=[TextType.SENTENCE])
        await self._push_deltas()
        await self._push(BotStoppedSpeakingFrame())

        self.assertEqual(self._outputs(), [])

    async def test_a_sentence_spoken_by_a_tts_is_sent_as_it_is(self):
        await self._push(BotStartedSpeakingFrame())
        sentence = TTSTextFrame("Hi there.", TextType.SENTENCE, segment_id=7)
        sentence.includes_inter_frame_spaces = True
        await self._push(sentence)

        self.assertEqual(self._output_texts(), ["Hi there."])
        self.assertEqual(self._outputs()[0].segment_id, 7)

    async def test_a_legacy_client_gets_each_delta(self):
        self.observer = self._observer(rtvi=_client([1, 4, 0]))
        await self._push_deltas(["Sure", ",", " ok."])

        self.assertEqual(self._output_texts(), ["Sure", ",", " ok."])


class TestRTVIObserverAnnouncedTranscript(TestRTVIObserverTranscript):
    """The same transcript, with each delta announced before it is spoken."""

    async def _push_deltas(self, deltas=DELTAS):
        await self._push(BotStartedSpeakingFrame())
        for text in deltas:
            for frame in _announced_delta(text):
                await self._push(frame)

    def _new_outputs(self):
        return [data for data in self._outputs() if data.spoken_status == "new"]

    async def test_deltas_are_sent_as_whole_sentences(self):
        await self._push_deltas()

        self.assertEqual(
            [data.text for data in self._new_outputs()], ["Sure, let's talk about Kaldi."]
        )

    async def test_each_sentence_is_announced_and_then_spoken(self):
        await self._push_deltas()
        await self._push(BotStoppedSpeakingFrame())

        outputs = self._outputs()
        self.assertEqual(
            [(data.text, data.spoken_status) for data in outputs],
            [
                ("Sure, let's talk about Kaldi.", "new"),
                ("Sure, let's talk about Kaldi.", "completed"),
                ("It began in", "new"),
                ("It began in", "completed"),
            ],
        )
        self.assertEqual(outputs[0].segment_id, outputs[1].segment_id)
        self.assertEqual(outputs[2].segment_id, outputs[3].segment_id)
        self.assertNotEqual(outputs[0].segment_id, outputs[2].segment_id)
        self.assertTrue(all(data.will_be_spoken for data in outputs))

    async def test_a_sentence_keeps_the_id_of_the_announcement_that_started_it(self):
        await self._push(BotStartedSpeakingFrame())
        first = _announced_delta("Hi")
        for frame in first + _announced_delta(" there."):
            await self._push(frame)
        await self._push(BotStoppedSpeakingFrame())

        self.assertEqual([data.segment_id for data in self._outputs()], [first[0].id] * 2)

    async def test_the_sentence_that_never_ends_is_sent_when_the_bot_stops(self):
        await self._push_deltas()
        await self._push(BotStoppedSpeakingFrame())

        self.assertEqual(
            [data.text for data in self._new_outputs()],
            ["Sure, let's talk about Kaldi.", "It began in"],
        )

    async def test_the_sentence_cut_off_is_sent_on_an_interruption(self):
        await self._push_deltas()
        await self._push(InterruptionFrame())

        self.assertEqual(
            [data.text for data in self._new_outputs()],
            ["Sure, let's talk about Kaldi.", "It began in"],
        )

    async def test_each_sentence_is_a_segment_of_its_own(self):
        await self._push_deltas()
        await self._push(BotStoppedSpeakingFrame())

        first, second = self._new_outputs()
        self.assertNotEqual(first.segment_id, second.segment_id)
        self.assertEqual(first.output_type, TextType.SENTENCE)

    async def test_text_waits_for_the_bot_to_speak(self):
        for text in DELTAS:
            for frame in _announced_delta(text):
                await self._push(frame)
        self.assertEqual(self._outputs(), [])

        await self._push(BotStartedSpeakingFrame())

        self.assertEqual(
            [data.text for data in self._new_outputs()], ["Sure, let's talk about Kaldi."]
        )

    async def test_a_legacy_client_gets_each_delta(self):
        self.observer = self._observer(rtvi=_client([1, 4, 0]))
        await self._push_deltas(["Sure", ",", " ok."])

        self.assertEqual(
            [data.text for data in self._outputs() if data.spoken], ["Sure", ",", " ok."]
        )


class TestRTVIObserverServiceTranscript(unittest.IsolatedAsyncioTestCase):
    """The transcript frames OpenAI Realtime pushes, whichever shape they have."""

    async def test_openai_realtime_transcript_is_sent_as_whole_sentences(self):
        service = OpenAIRealtimeLLMService(api_key="test-key")
        pushed = []

        async def push_frame(frame, direction=FrameDirection.DOWNSTREAM):
            pushed.append(frame)

        service.push_frame = push_frame
        for text in DELTAS:
            await service._push_output_transcript_text_frames(text, "item_1")

        observer = RTVIObserver(params=RTVIObserverParams())
        observer.send_rtvi_message = AsyncMock()
        transport = BaseOutputTransport(TransportParams())
        frames = [BotStartedSpeakingFrame()]
        frames += [frame for frame in pushed if isinstance(frame, AggregatedTextFrame)]
        frames += [BotStoppedSpeakingFrame()]
        for frame in frames:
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

        segments = [
            call.args[0].data.text
            for call in observer.send_rtvi_message.await_args_list
            if isinstance(call.args[0], RTVI.BotOutputMessage)
            and call.args[0].data.spoken_status == "new"
        ]
        self.assertEqual(segments, ["Sure, let's talk about Kaldi.", "It began in"])


if __name__ == "__main__":
    unittest.main()
