#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for which pushes RTVIObserver handles."""

import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pipecat.processors.frameworks.rtvi.models as RTVI
from pipecat.frames.frames import (
    AggregatedTextFrame,
    AggregatedTextProgressFrame,
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    InputAudioRawFrame,
    InterimTranscriptionFrame,
    InterruptionFrame,
    TranscriptionFrame,
    TranscriptionSpeaker,
    TTSAudioRawFrame,
    TTSTextFrame,
    UserBackchannelFrame,
    UserStartedSpeakingFrame,
    VADUserStartedSpeakingFrame,
)
from pipecat.observers.base_observer import FramePushed
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.processors.frameworks.rtvi.frames import (
    RTVIConfigureObserverFrame,
    RTVISendTextFrame,
)
from pipecat.processors.frameworks.rtvi.observer import RTVIObserver, RTVIObserverParams
from pipecat.transports.base_output import BaseOutputTransport
from pipecat.transports.base_transport import TransportParams
from pipecat.utils.text.base_text_aggregator import TextType


class TestRTVIObserverPushes(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.observer = RTVIObserver(params=RTVIObserverParams())
        self.observer.send_rtvi_message = AsyncMock()
        self.source = FrameProcessor()

    async def _push(self, frame, *, first_push=True, source=None):
        source = source or self.source
        await self.observer.on_push_frame(
            FramePushed(
                source=source,
                destination=source,
                frame=frame,
                direction=FrameDirection.DOWNSTREAM,
                timestamp=0,
                first_push=first_push,
            )
        )

    async def test_audio_is_skipped_unless_audio_levels_are_reported(self):
        for frame_type in (InputAudioRawFrame, TTSAudioRawFrame):
            await self._push(frame_type(audio=b"\0" * 320, sample_rate=16000, num_channels=1))
        self.observer.send_rtvi_message.assert_not_awaited()

        observer = RTVIObserver(
            params=RTVIObserverParams(user_audio_level_enabled=True, audio_level_period_secs=0)
        )
        observer.send_rtvi_message = AsyncMock()
        self.observer = observer
        await self._push(InputAudioRawFrame(audio=b"\0" * 320, sample_rate=16000, num_channels=1))
        observer.send_rtvi_message.assert_awaited_once()

    async def test_a_frame_is_handled_on_its_first_push_only(self):
        frame = UserStartedSpeakingFrame()

        await self._push(frame)
        await self._push(frame, first_push=False)

        self.observer.send_rtvi_message.assert_awaited_once()

    async def test_a_frame_disabled_on_its_first_push_is_never_handled(self):
        frame = VADUserStartedSpeakingFrame()

        await self._push(frame)
        await self._push(RTVIConfigureObserverFrame(vad_user_speaking_enabled=True))
        await self._push(frame, first_push=False)

        self.observer.send_rtvi_message.assert_not_awaited()

    async def test_aggregated_text_is_handled_once_it_has_gone_through_the_transport(self):
        frame = AggregatedTextFrame(text="hello", text_type="sentence")
        frame.will_be_spoken = True
        transport = BaseOutputTransport(TransportParams())

        await self._push(frame)
        await self._push(frame, first_push=False, source=transport)
        await self._push(BotStartedSpeakingFrame())

        self.assertEqual(self._sent_outputs(), ["hello"])

    @staticmethod
    def _left_out(text, text_type="sentence"):
        """Text the TTS left out of speech, marked as it marks it."""
        frame = AggregatedTextFrame(text, text_type)
        frame.skip_tts = True
        return frame

    async def test_text_the_tts_left_out_is_sent_without_waiting_for_the_bot_to_speak(self):
        transport = BaseOutputTransport(TransportParams())

        await self._push(self._left_out("Hello there."), source=transport)

        self.assertEqual(self._sent_outputs(), ["Hello there."])

    async def test_text_the_tts_left_out_waits_behind_text_queued_before_it(self):
        transport = BaseOutputTransport(TransportParams())
        spoken = AggregatedTextFrame("Here it is.", "sentence")
        spoken.will_be_spoken = True

        await self._push(spoken, source=transport)
        await self._push(self._left_out("print(1)", "code"), source=transport)
        self.assertEqual(self._sent_outputs(), [])

        await self._push(BotStartedSpeakingFrame())
        self.assertEqual(self._sent_outputs(), ["Here it is.", "print(1)"])

    async def test_a_transcript_spoken_without_a_tts_service_waits_for_the_bot_to_speak(self):
        transport = BaseOutputTransport(TransportParams())
        cut_off = TTSTextFrame("Let me check.", TextType.SENTENCE)
        transcript = TTSTextFrame("Here it is.", TextType.SENTENCE)

        await self._push(cut_off, source=transport)
        await self._push(InterruptionFrame())
        await self._push(transcript, source=transport)
        self.assertEqual(self._sent_outputs(), [])

        await self._push(BotStartedSpeakingFrame())
        self.assertEqual(self._sent_outputs(), ["Here it is."])

    async def test_an_interruption_drops_queued_text_whose_speech_it_cut_off(self):
        transport = BaseOutputTransport(TransportParams())
        spoken = AggregatedTextFrame("Let me check.", "sentence")
        spoken.will_be_spoken = True

        await self._push(spoken, source=transport)
        await self._push(InterruptionFrame())
        await self._push(self._left_out("Here it is."), source=transport)
        await self._push(BotStartedSpeakingFrame())

        self.assertEqual(self._sent_outputs(), ["Here it is."])

    async def test_an_interruption_keeps_queued_text_whose_speech_it_cant_cut_off(self):
        transport = BaseOutputTransport(TransportParams())
        spoken = AggregatedTextFrame("Please hold.", "sentence")
        spoken.will_be_spoken = True
        spoken.interruptible = False

        await self._push(spoken, source=transport)
        await self._push(InterruptionFrame())
        self.assertEqual(self._sent_outputs(), [])

        await self._push(BotStartedSpeakingFrame())
        self.assertEqual(self._sent_outputs(), ["Please hold."])

    async def test_bot_output_follows_the_speech_without_speaking_messages(self):
        self.observer = RTVIObserver(params=RTVIObserverParams(bot_speaking_enabled=False))
        self.observer.send_rtvi_message = AsyncMock()
        transport = BaseOutputTransport(TransportParams())
        cut_off = AggregatedTextFrame("Let me check.", "sentence")
        cut_off.will_be_spoken = True
        spoken = AggregatedTextFrame("Here it is.", "sentence")
        spoken.will_be_spoken = True

        await self._push(cut_off, source=transport)
        await self._push(InterruptionFrame())
        await self._push(spoken, source=transport)
        self.assertEqual(self._sent_outputs(), [])

        await self._push(BotStartedSpeakingFrame())
        await self._push(BotStoppedSpeakingFrame())
        self.assertEqual(self._sent_outputs(), ["Here it is."])
        self.assertEqual([type(m) for m in self._sent_messages()], [RTVI.BotOutputMessage])

    async def test_text_that_isnt_spoken_starts_a_segment(self):
        transport = BaseOutputTransport(TransportParams())
        sentence = AggregatedTextFrame("Hello there.", "sentence")
        sentence.skip_tts = True
        code = AggregatedTextFrame("print(1)", "code")
        transcript = TTSTextFrame("Here it is.", TextType.SENTENCE)

        await self._push(BotStartedSpeakingFrame())
        for frame in (sentence, code, transcript):
            await self._push(frame, source=transport)

        self.assertEqual(
            [(d.text, d.spoken_status, d.spoken_progress) for d in self._sent_output_data()],
            [
                ("Hello there.", "new", None),
                ("print(1)", "new", None),
                ("Here it is.", "new", None),
            ],
        )

    def _sent_messages(self):
        return [call.args[0] for call in self.observer.send_rtvi_message.await_args_list]

    def _sent_output_data(self):
        return [m.data for m in self._sent_messages() if isinstance(m, RTVI.BotOutputMessage)]

    def _sent_outputs(self):
        return [data.text for data in self._sent_output_data()]

    async def test_a_user_backchannel_is_sent_as_user_input(self):
        await self._push(UserBackchannelFrame(text="mhm", user_id="user", timestamp="now"))

        message = self.observer.send_rtvi_message.await_args.args[0]
        self.assertIsInstance(message, RTVI.UserInputMessage)
        self.assertEqual(
            message.data,
            RTVI.UserInputMessageData(
                text="mhm", input_type="backchannel", user_id="user", timestamp="now", final=True
            ),
        )

    async def test_a_transcription_is_sent_as_user_input_then_user_transcription(self):
        await self._push(InterimTranscriptionFrame(text="Hel", user_id="user", timestamp="t1"))
        await self._push(TranscriptionFrame(text="Hello.", user_id="user", timestamp="t2"))

        messages = self._sent_messages()
        self.assertEqual(
            [type(m) for m in messages],
            [
                RTVI.UserInputMessage,
                RTVI.UserTranscriptionMessage,
                RTVI.UserInputMessage,
                RTVI.UserTranscriptionMessage,
            ],
        )
        self.assertEqual(
            [messages[0].data, messages[2].data],
            [
                RTVI.UserInputMessageData(
                    text="Hel",
                    input_type="transcription",
                    user_id="user",
                    timestamp="t1",
                    final=False,
                ),
                RTVI.UserInputMessageData(
                    text="Hello.",
                    input_type="transcription",
                    user_id="user",
                    timestamp="t2",
                    final=True,
                ),
            ],
        )

    async def test_a_transcription_is_only_sent_as_user_input_without_user_transcription(self):
        with self.assertWarns(DeprecationWarning):
            params = RTVIObserverParams(user_transcription_enabled=False)
        self.observer = RTVIObserver(params=params)
        self.observer.send_rtvi_message = AsyncMock()
        await self._push(TranscriptionFrame(text="Hello.", user_id="user", timestamp="now"))

        self.assertEqual([type(m) for m in self._sent_messages()], [RTVI.UserInputMessage])

    async def test_text_from_the_client_is_acknowledged_as_user_input(self):
        await self._push(RTVISendTextFrame(msg_id="msg-1", text="Hello."))

        message = self.observer.send_rtvi_message.await_args.args[0]
        self.assertIsInstance(message, RTVI.UserInputMessage)
        self.assertEqual(
            (message.data.text, message.data.input_type, message.data.final),
            ("Hello.", "chat", True),
        )
        self.assertEqual((message.data.msg_id, message.data.user_id), ("msg-1", None))
        self.assertNotIn("user_id", message.model_dump(exclude_none=True)["data"])

    async def test_text_from_a_known_sender_is_acknowledged_with_their_id(self):
        await self._push(RTVISendTextFrame(msg_id="msg-1", text="Hello.", user_id="user"))

        message = self.observer.send_rtvi_message.await_args.args[0]
        self.assertEqual((message.data.msg_id, message.data.user_id), ("msg-1", "user"))

    async def test_user_input_is_kept_from_the_client_when_disabled(self):
        self.observer = RTVIObserver(params=RTVIObserverParams(user_input_enabled=False))
        self.observer.send_rtvi_message = AsyncMock()
        await self._push(TranscriptionFrame(text="Hello.", user_id="user", timestamp="now"))
        await self._push(UserBackchannelFrame(text="mhm", user_id="user", timestamp="now"))
        await self._push(RTVISendTextFrame(msg_id="msg-1", text="Hello."))

        self.assertEqual([type(m) for m in self._sent_messages()], [RTVI.UserTranscriptionMessage])


class TestRTVIObserverSegments(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.transport = BaseOutputTransport(TransportParams())
        await self._use_observer()

    async def _use_observer(self, *, client_version=None, **params):
        """Observe with a new observer, the bot speaking so text is sent right away.

        Args:
            client_version: The protocol version of the connected client, or
                None for no client.
            **params: The observer's params, on top of skipping status text.
        """
        rtvi = None
        if client_version:
            rtvi = SimpleNamespace(client_version=client_version, client_ready=True)
        params.setdefault("skip_text_types", ["status"])
        self.observer = RTVIObserver(rtvi, params=RTVIObserverParams(**params))
        self.observer.send_rtvi_message = AsyncMock()
        await self._push(BotStartedSpeakingFrame())
        self.observer.send_rtvi_message.reset_mock()

    async def _assert_forgotten(self, segment):
        """Check a word of ``segment`` is sent: the segment isn't skipped anymore.

        The word skips text-to-speech, so it is sent whether or not the bot is speaking.
        """
        self.observer.send_rtvi_message.reset_mock()
        word = self._word("late", segment)
        word.skip_tts = True
        await self._push(word)
        self.assertIn("late", self._sent_texts())

    async def _assert_remembered(self, segment):
        """Check a word of ``segment`` is not sent: the segment is still skipped."""
        self.observer.send_rtvi_message.reset_mock()
        word = self._word("late", segment)
        word.skip_tts = True
        await self._push(word)
        self.assertNotIn("late", self._sent_texts())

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

    def _segment(self, text, text_type):
        # All the segments of one LLM response share a TTS context.
        segment = AggregatedTextFrame(text, text_type, context_id="turn")
        segment.will_be_spoken = True
        return segment

    def _word(self, text, segment):
        return TTSTextFrame(text, TextType.WORD, context_id="turn", segment_id=segment.id)

    def _progress(self, segment, accumulated_text, remaining_text):
        return AggregatedTextProgressFrame(
            segment_id=segment.id,
            context_id="turn",
            text=segment.text,
            text_type=segment.text_type,
            accumulated_text=accumulated_text,
            remaining_text=remaining_text,
        )

    def _sent_texts(self):
        messages = [call.args[0] for call in self.observer.send_rtvi_message.await_args_list]
        return [m.data.text for m in messages if hasattr(getattr(m, "data", None), "text")]

    def _sent_messages(self):
        return [call.args[0] for call in self.observer.send_rtvi_message.await_args_list]

    def _sent_outputs(self):
        return [
            call.args[0].data
            for call in self.observer.send_rtvi_message.await_args_list
            if isinstance(call.args[0], RTVI.BotOutputMessage)
        ]

    async def test_a_segment_spoken_in_one_piece_completes_as_that_segment(self):
        sentence = self._segment("That sounds fun.", TextType.SENTENCE)
        spoken = TTSTextFrame(sentence.text, TextType.SENTENCE, segment_id=sentence.id)
        spoken.will_be_spoken = True
        await self._push(sentence)
        await self._push(spoken)

        self.assertEqual(
            [(data.spoken_status, data.segment_id) for data in self._sent_outputs()],
            [("new", sentence.id), ("completed", sentence.id)],
        )

    async def test_a_segment_reports_the_modes_of_each_word_as_it_is_spoken(self):
        segment = self._segment("I'm back", TextType.SENTENCE)
        first = self._progress(segment, "I'm", " back")
        first.delivery = ["calm"]
        second = self._progress(segment, "I'm back", "")
        second.delivery = ["excited", "emphasis"]
        await self._push(segment)
        await self._push(self._word("I'm", segment))
        await self._push(first)
        await self._push(self._word("back", segment))
        await self._push(second)

        self.assertEqual(
            [(data.spoken_status, data.delivery) for data in self._sent_outputs()],
            [("new", None), ("in-progress", ["calm"]), ("completed", ["excited", "emphasis"])],
        )

    async def _speak_as_nolan(self):
        nolan = TranscriptionSpeaker(label="Nolan", number=2)
        segment = self._segment("I did.", TextType.SENTENCE)
        segment.speaker = nolan
        progress = self._progress(segment, "I did.", "")
        progress.speaker = nolan
        await self._push(segment)
        await self._push(self._word("I did.", segment))
        await self._push(progress)
        return nolan

    async def test_every_message_of_a_segment_carries_its_speaker(self):
        nolan = await self._speak_as_nolan()

        self.assertEqual(
            [(data.spoken_status, data.speaker) for data in self._sent_outputs()],
            [("new", nolan), ("completed", nolan)],
        )

    async def test_the_speaker_is_kept_from_older_clients(self):
        await self._use_observer(client_version=[2, 4, 0])
        await self._speak_as_nolan()

        outputs = [
            call.args[0].model_dump(exclude_none=True)["data"]
            for call in self.observer.send_rtvi_message.await_args_list
            if isinstance(call.args[0], RTVI.BotOutputMessage)
        ]
        self.assertEqual(len(outputs), 2)
        for data in outputs:
            self.assertNotIn("speaker", data)

    async def test_an_expression_sound_is_a_segment_of_its_own_once_performed(self):
        laugh = TTSTextFrame("laugh", TextType.EXPRESSION_SOUND, context_id="turn")
        laugh.will_be_spoken = True
        await self._push(laugh)

        self.assertEqual(
            [
                (d.text, d.text_type, d.spoken_status, d.segment_id, d.delivery)
                for d in self._sent_outputs()
            ],
            [("laugh", TextType.EXPRESSION_SOUND, "completed", laugh.id, None)],
        )

    async def test_progress_uses_the_text_a_progress_aware_transform_returns(self):
        async def strip_laughs(text, text_type, accumulated_text=None, remaining_text=None):
            strip = lambda t: None if t is None else t.replace("[laughs]", "").strip()
            return RTVI.BotOutputTransformResult(
                text=strip(text),
                accumulated_text=strip(accumulated_text),
                remaining_text=strip(remaining_text),
            )

        self.observer.add_bot_output_transformer(strip_laughs)
        segment = self._segment("[laughs] Sure.", TextType.SENTENCE)
        await self._push(segment)
        await self._push(self._progress(segment, "[laughs]", " Sure."))
        await self._push(self._progress(segment, "[laughs] Sure.", ""))

        self.assertEqual(
            [(d.spoken_status, d.text) for d in self._sent_outputs()],
            [("new", "Sure."), ("in-progress", "Sure."), ("completed", "Sure.")],
        )
        self.assertNotIn("[laughs]", str(self._sent_messages()))

    async def test_text_with_no_words_to_show_is_not_sent(self):
        # A unit that is only tags, announced and then spoken.
        segment = self._segment("", TextType.SENTENCE)
        await self._push(segment)
        spoken = TTSTextFrame("", TextType.SENTENCE, context_id="turn", raw_text="<<calm>>")
        spoken.will_be_spoken = True
        await self._push(spoken)

        self.observer.send_rtvi_message.assert_not_awaited()

    async def test_a_skipped_segment_keeps_its_progress_and_words_from_the_client(self):
        status = self._segment("One moment, please.", "status")
        await self._push(status)
        await self._push(self._word("One", status))
        await self._push(self._progress(status, "One", " moment, please."))

        self.observer.send_rtvi_message.assert_not_awaited()

    async def test_a_segment_after_a_skipped_one_is_sent(self):
        status = self._segment("One moment, please.", "status")
        sentence = self._segment("That sounds fun.", TextType.SENTENCE)
        await self._push(status)
        await self._push(self._word("One", status))
        await self._push(sentence)
        await self._push(self._word("That", sentence))

        self.assertEqual(self._sent_texts(), ["That sounds fun.", "That"])

    async def test_words_follow_their_segment_when_the_segments_come_first(self):
        # A turn's segments can all arrive before the first one is spoken.
        status = self._segment("One moment, please.", "status")
        sentence = self._segment("That sounds fun.", TextType.SENTENCE)
        await self._push(status)
        await self._push(sentence)
        await self._push(self._word("One", status))
        await self._push(self._word("That", sentence))

        self.assertEqual(self._sent_texts(), ["That sounds fun.", "That"])

    async def test_a_skipped_segment_is_forgotten_once_spoken(self):
        status = self._segment("One moment, please.", "status")
        await self._push(status)
        await self._push(self._progress(status, "One moment, please.", ""))

        await self._assert_forgotten(status)

    async def test_a_skipped_segment_cut_off_is_forgotten_when_the_bot_stops(self):
        status = self._segment("One moment, please.", "status")
        await self._push(status)
        await self._push(InterruptionFrame())
        # A word the output transport pushed before it handled the interruption.
        await self._push(self._word("One", status))
        await self._push(BotStoppedSpeakingFrame())

        self.assertNotIn("One", self._sent_texts())
        await self._assert_forgotten(status)

    async def test_a_skipped_segment_cut_off_in_a_pause_is_forgotten_when_the_bot_speaks(self):
        status = self._segment("One moment, please.", "status")
        await self._push(status)
        await self._push(BotStoppedSpeakingFrame())
        await self._assert_remembered(status)

        await self._push(InterruptionFrame())
        await self._push(BotStartedSpeakingFrame())
        await self._assert_forgotten(status)

    async def test_a_skipped_segment_spoken_in_one_piece_is_forgotten(self):
        status = self._segment("One moment, please.", "status")
        await self._push(status)
        await self._push(TTSTextFrame(status.text, "status", segment_id=status.id))

        self.observer.send_rtvi_message.assert_not_awaited()
        await self._assert_forgotten(status)

    async def test_a_backchannel_is_sent_as_output_and_tts_text(self):
        backchannel = self._segment("Mm-hmm, go on.", TextType.BACKCHANNEL)
        await self._push(backchannel)
        await self._push(self._word("Mm-hmm,", backchannel))
        await self._push(self._progress(backchannel, "Mm-hmm,", " go on."))

        messages = self._sent_messages()
        self.assertEqual(
            [type(m) for m in messages],
            [RTVI.BotOutputMessage, RTVI.BotTTSTextMessage, RTVI.BotOutputMessage],
        )
        self.assertEqual(
            [(data.output_type, data.spoken_status) for data in self._sent_outputs()],
            [(TextType.BACKCHANNEL, "new"), (TextType.BACKCHANNEL, "in-progress")],
        )
        self.assertEqual(messages[1].data.text, "Mm-hmm,")

    async def test_a_backchannel_spoken_in_one_piece_is_sent_as_output_and_tts_text(self):
        backchannel = self._segment("Mm-hmm.", TextType.BACKCHANNEL)
        spoken = TTSTextFrame(backchannel.text, TextType.BACKCHANNEL, segment_id=backchannel.id)
        spoken.will_be_spoken = True
        await self._push(backchannel)
        await self._push(spoken)

        self.assertEqual(
            [type(m) for m in self._sent_messages()],
            [RTVI.BotOutputMessage, RTVI.BotOutputMessage, RTVI.BotTTSTextMessage],
        )
        self.assertEqual(
            [data.spoken_status for data in self._sent_outputs()], ["new", "completed"]
        )

    async def test_a_backchannel_is_kept_from_older_clients(self):
        for version in ([2, 1, 0], [1, 4, 0]):
            with self.subTest(version=version):
                await self._use_observer(client_version=version)
                backchannel = self._segment("Mm-hmm, go on.", TextType.BACKCHANNEL)
                await self._push(backchannel)
                await self._push(self._word("Mm-hmm,", backchannel))
                await self._push(self._progress(backchannel, "Mm-hmm,", " go on."))
                await self._push(self._progress(backchannel, "Mm-hmm, go on.", ""))

                self.observer.send_rtvi_message.assert_not_awaited()
                await self._assert_forgotten(backchannel)

    async def test_a_backchannel_spoken_in_one_piece_is_kept_from_older_clients(self):
        await self._use_observer(client_version=[2, 1, 0])
        backchannel = self._segment("Mm-hmm.", TextType.BACKCHANNEL)
        spoken = TTSTextFrame(backchannel.text, TextType.BACKCHANNEL, segment_id=backchannel.id)
        spoken.will_be_spoken = True
        await self._push(backchannel)
        await self._push(spoken)

        self.observer.send_rtvi_message.assert_not_awaited()
        await self._assert_forgotten(backchannel)

    async def test_an_expression_sound_is_sent_as_output_alone(self):
        # Not as TTS text, which a client takes for words the bot spoke.
        await self._use_observer(client_version=[2, 3, 0], tts_raw_text_enabled=True)
        for text, text_type in (
            ("laugh", TextType.EXPRESSION_SOUND),
            ("400", TextType.EXPRESSION_PAUSE),
        ):
            sound = TTSTextFrame(text, text_type, context_id="turn")
            sound.will_be_spoken = True
            await self._push(sound)

        self.assertEqual(
            [(type(m), m.data.text) for m in self._sent_messages()],
            [(RTVI.BotOutputMessage, "laugh"), (RTVI.BotOutputMessage, "400")],
        )

    async def test_an_expression_sound_is_kept_from_older_clients(self):
        for version in ([2, 2, 0], [1, 4, 0]):
            with self.subTest(version=version):
                await self._use_observer(client_version=version)
                for text_type in (TextType.EXPRESSION_SOUND, TextType.EXPRESSION_PAUSE):
                    sound = TTSTextFrame("laugh", text_type, context_id="turn")
                    sound.will_be_spoken = True
                    await self._push(sound)

                self.observer.send_rtvi_message.assert_not_awaited()

    async def test_a_segment_after_a_backchannel_is_sent_to_older_clients(self):
        await self._use_observer(client_version=[2, 1, 0])
        backchannel = self._segment("Mm-hmm.", TextType.BACKCHANNEL)
        sentence = self._segment("That sounds fun.", TextType.SENTENCE)
        await self._push(backchannel)
        await self._push(self._word("Mm-hmm.", backchannel))
        await self._push(sentence)
        await self._push(self._word("That", sentence))

        self.assertEqual(self._sent_texts(), ["That sounds fun.", "That"])

    async def test_a_backchannel_is_kept_from_the_client_when_skipped(self):
        await self._use_observer(skip_text_types=["status", TextType.BACKCHANNEL])
        backchannel = self._segment("Mm-hmm.", TextType.BACKCHANNEL)
        await self._push(backchannel)
        await self._push(self._word("Mm-hmm.", backchannel))

        self.observer.send_rtvi_message.assert_not_awaited()


if __name__ == "__main__":
    unittest.main()
