#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Resuming a reply after an application rejects an off-topic interruption."""

import unittest

from pipecat.frames.frames import (
    InterruptionFrame,
    LLMContextUserTurnFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMMarkerFrame,
    LLMTextFrame,
    TTSTextFrame,
    UserFileRawFrame,
)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import LLMAssistantAggregator
from pipecat.processors.frame_processor import FrameProcessor
from pipecat.tests.utils import WaitUntilFrame, run_test
from pipecat.utils.text.base_text_aggregator import TextType


class Playback(FrameProcessor):
    """Play the supplied prefixes, then let the last response finish."""

    def __init__(self, heard, *, queue_next=False):
        super().__init__()
        self.heard = heard
        self.queue_next = queue_next
        self.held_end = None
        self.requests = []
        self.waiting = 0
        self.interruptions = len(heard)

    async def process_frame(self, frame, direction):
        await super().process_frame(frame, direction)
        if isinstance(frame, LLMTextFrame):
            self.requests.append(frame.text)
            text = self.heard.pop(0) if self.heard else frame.text
            if text:
                await self.push_frame(TTSTextFrame(text, text_type=TextType.SENTENCE))
        elif (
            isinstance(frame, LLMFullResponseEndFrame)
            and 0 < len(self.requests) <= self.interruptions
        ):
            self.waiting += 1
        elif isinstance(frame, LLMFullResponseEndFrame) and self.queue_next:
            self.held_end = frame
            self.queue_next = False
        else:
            if isinstance(frame, LLMFullResponseStartFrame) and self.held_end:
                await self.push_frame(self.held_end)
                self.held_end = None
            await self.push_frame(frame, direction)


class TestAssistantReplyBuffer(unittest.IsolatedAsyncioTestCase):
    async def play(
        self,
        heard="We open",
        *,
        extra=None,
        enable=True,
        second=None,
        prior=False,
        marker=False,
        flush=False,
        early=False,
        queue_next=False,
    ):
        context = LLMContext([{"role": "user", "content": "Hours?"}])
        assistant = LLMAssistantAggregator(context)
        prefixes = [heard] if second is None else [heard, second]
        playback = Playback(prefixes, queue_next=queue_next or prior)
        buffer = assistant.reply_buffer() if enable else None
        self.stops = []
        self.results = []

        @assistant.event_handler("on_assistant_turn_stopped")
        async def stopped(_, message):
            self.stops.append(message)
            if message.interrupted and not early:
                context.add_message({"role": "user", "content": "Pass the salt"})

        class Decide(FrameProcessor):
            async def process_frame(inner, frame, direction):
                await super().process_frame(frame, direction)
                if isinstance(frame, LLMContextUserTurnFrame) and buffer:
                    if extra:
                        context.add_message(extra)
                    self.results.append(await buffer.resume(self.stops[-1]))
                    self.results.append(await buffer.resume(self.stops[-1]))
                await inner.push_frame(frame, direction)

        def awaiting_playback(n):
            if playback.waiting != n:
                return False
            if early:
                context.add_message({"role": "user", "content": "Pass the salt"})
            return True

        def interrupt(n):
            return [
                WaitUntilFrame(condition=lambda: awaiting_playback(n)),
                InterruptionFrame(),
                WaitUntilFrame(condition=lambda: len(self.stops) == n + int(prior)),
                LLMContextUserTurnFrame(text="Pass the salt", timestamp="now"),
                WaitUntilFrame(condition=lambda: not buffer or len(self.results) == n * 2),
            ]

        next_reply = [
            LLMFullResponseStartFrame(),
            LLMTextFrame("Next reply."),
            LLMFullResponseEndFrame(),
        ]
        previous = [
            LLMFullResponseStartFrame(),
            TTSTextFrame("Earlier.", text_type=TextType.SENTENCE),
            LLMFullResponseEndFrame(),
        ]
        after_resume = (
            [
                WaitUntilFrame(condition=lambda: assistant.aggregation_string() == "at"),
                UserFileRawFrame(
                    file="data:application/pdf;base64,abc123",
                    type="bytes",
                    filename="doc.pdf",
                    format="application/pdf",
                    append_to_context=True,
                    run_llm=False,
                ),
                WaitUntilFrame(condition=lambda: context.messages[-1]["role"] == "user"),
                TTSTextFrame("six.", text_type=TextType.SENTENCE),
                LLMFullResponseEndFrame(),
            ]
            if flush
            else []
        )
        if second is not None and not flush:
            after_resume = interrupt(2)
        await run_test(
            Pipeline([*([buffer] if buffer else []), Decide(), playback, assistant]),
            frames_to_send=[
                *(previous if prior else []),
                LLMFullResponseStartFrame(),
                *(
                    [LLMMarkerFrame(marker="●", append_to_context_immediately=False)]
                    if marker
                    else []
                ),
                LLMTextFrame("We open  at six."),
                LLMFullResponseEndFrame(),
                *interrupt(1),
                *after_resume,
                *(next_reply if queue_next else []),
            ],
        )
        self.requests = playback.requests
        self.history = [m["content"] for m in context.messages]

    async def test_default_commits_only_the_heard_prefix(self):
        await self.play(enable=False)
        self.assertEqual(self.history, ["Hours?", "We open", "Pass the salt"])
        self.assertEqual(self.requests, ["We open  at six."])

    async def test_resume_once_without_repeating_the_prefix(self):
        await self.play()
        self.assertEqual(self.stops[0].unspoken, "at six.")
        self.assertEqual(self.results, [True, False])
        self.assertEqual(self.requests, ["We open  at six.", "at six."])
        self.assertEqual(self.history, ["Hours?", "We open  at six."])
        self.assertEqual([m.content for m in self.stops], ["We open", "at six."])

    async def test_decline_when_context_has_advanced(self):
        await self.play(extra={"role": "user", "content": "What about Sunday?"})
        self.assertEqual(self.results, [False, False])
        self.assertEqual(self.history, ["Hours?", "We open", "Pass the salt", "What about Sunday?"])

    async def test_decline_when_the_transcript_does_not_match(self):
        await self.play("The shop opens")
        self.assertEqual(self.results, [False, False])
        self.assertEqual(self.history, ["Hours?", "The shop opens", "Pass the salt"])

    async def test_resume_after_a_second_interruption(self):
        await self.play(second="at")
        self.assertEqual(self.results, [True, False, True, False])
        self.assertEqual(self.requests, ["We open  at six.", "at six.", "six."])
        self.assertEqual([m.content for m in self.stops], ["We open", "at", "six."])
        self.assertEqual(self.history, ["Hours?", "We open  at six."])

    async def test_do_not_resume_in_the_middle_of_a_word(self):
        await self.play("We op")
        self.assertEqual(self.stops[0].unspoken, "")
        self.assertEqual(self.history, ["Hours?", "We op", "Pass the salt"])

    async def test_nothing_to_resume_after_the_last_word(self):
        await self.play("We open at six.")
        self.assertEqual(self.results, [False, False])
        self.assertEqual(self.stops[0].unspoken, "")

    async def test_user_transcript_written_before_assistant_commit(self):
        await self.play(early=True)
        self.assertEqual(self.results, [True, False])
        self.assertEqual(self.history, ["Hours?", "We open  at six."])

    async def test_next_response_queued_before_resume_finishes_playing(self):
        await self.play(queue_next=True)
        self.assertEqual(self.history, ["Hours?", "We open  at six.", "Next reply."])

    async def test_previous_reply_committed_after_generation_started(self):
        await self.play(prior=True)
        self.assertEqual(self.results, [True, False])
        self.assertEqual(self.history, ["Hours?", "Earlier.", "We open  at six."])

    async def test_interrupted_before_resume_plays_a_word(self):
        await self.play(second="")
        self.assertEqual(self.results, [True, False, True, False])
        self.assertEqual(self.requests, ["We open  at six.", "at six.", "at six."])
        self.assertEqual(self.history, ["Hours?", "We open  at six."])

    async def test_marker_is_kept_only_in_context(self):
        await self.play(marker=True)
        self.assertEqual(self.stops[0].content, "We open")
        self.assertEqual(self.requests, ["We open  at six.", "at six."])
        self.assertEqual(self.history, ["Hours?", "● We open  at six."])

    async def test_file_flush_during_resume_keeps_one_assistant_message(self):
        await self.play(second="at", flush=True)
        self.assertEqual(self.history[:2], ["Hours?", "We open  at six."])
        self.assertEqual(self.history[2][0]["type"], "file_base64")
        self.assertEqual(len(self.history), 3)

    async def test_mismatched_resume_cannot_replay_an_already_heard_word(self):
        await self.play(second="at seven")
        self.assertEqual(self.results, [True, False, False, False])
        self.assertEqual(self.history, ["Hours?", "We open  at seven", "Pass the salt"])
