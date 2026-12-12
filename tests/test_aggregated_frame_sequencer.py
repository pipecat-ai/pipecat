#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for AggregatedFrameSequencer.

register_spoken is async (it may drive an async text aggregator when the
sequencer streams tokens), so most test classes here use
unittest.IsolatedAsyncioTestCase. Every other method remains synchronous.

Test groups:
- register_skipped: immediate flush vs. blocked by a preceding spoken slot
- register_spoken / complete_spoken_slot: push_text_frames=True path (build_tracker=False)
- flush: pts propagation, transport_destination, stops at incomplete spoken slot
- process_word: normal, completing, dropped, raw_text propagation
- process_word overflow: single token spanning two slot boundaries
- process_word force-complete via belongs_here failure
- force_complete: remaining text emission, raw_text, corrupt raw discard, slot ordering
- clear: resets all state
- register_spoken streaming: token-by-token sentence accumulation and promotion
- register_spoken buffered words: words arriving before a pending sentence promotes
- register_skipped forces finalize: streamed pending sentence forced by a skipped frame
- finalize: end-of-turn forced promotion
- clear resets streaming state: pending accumulation and buffered words
"""

import unittest

from pipecat.frames.frames import (
    AggregatedTextFrame,
    AggregatedTextProgressFrame,
    TextType,
    TTSTextFrame,
)
from pipecat.utils.context.aggregated_frame_sequencer import (
    AggregatedFrameSequencer,
    _ParallelSentenceAggregator,
)
from pipecat.utils.string import TextPartForConcatenation, concatenate_aggregated_text
from pipecat.utils.text.word_timestamp_utils import merge_punct_tokens

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _seq(streaming: bool = False) -> AggregatedFrameSequencer:
    return AggregatedFrameSequencer(name="test", streaming=streaming)


def _spoken_frame(text: str, raw_text: str | None = None) -> AggregatedTextFrame:
    return AggregatedTextFrame(text, TextType.SENTENCE, raw_text=raw_text)


def _skipped_frame(text: str) -> AggregatedTextFrame:
    return AggregatedTextFrame(text, "code")


# ---------------------------------------------------------------------------
# register_skipped
# ---------------------------------------------------------------------------


class TestRegisterSkipped(unittest.IsolatedAsyncioTestCase):
    async def test_emits_immediately_with_empty_queue(self):
        seq = _seq()
        frame = _skipped_frame("code block")
        result = await seq.register_skipped(frame, "ctx1", None)
        self.assertEqual(len(result), 1)
        self.assertIs(result[0], frame)

    async def test_sets_append_to_context_true(self):
        seq = _seq()
        frame = _skipped_frame("code")
        await seq.register_skipped(frame, "ctx1", None)
        self.assertTrue(frame.append_to_context)

    async def test_sets_context_id_on_frame(self):
        seq = _seq()
        frame = _skipped_frame("code")
        await seq.register_skipped(frame, "ctx42", None)
        self.assertEqual(frame.context_id, "ctx42")

    async def test_sets_transport_destination(self):
        seq = _seq()
        frame = _skipped_frame("code")
        result = await seq.register_skipped(frame, "ctx1", "dest-A")
        self.assertEqual(result[0].transport_destination, "dest-A")

    async def test_blocked_by_incomplete_spoken_slot(self):
        seq = _seq()
        await seq.register_spoken(_spoken_frame("hello world"), "ctx1", "hello world", True)
        result = await seq.register_skipped(_skipped_frame("code"), "ctx2", None)
        self.assertEqual(result, [])

    async def test_emits_immediately_after_already_complete_spoken_slot(self):
        seq = _seq()
        await seq.register_spoken(
            _spoken_frame("hi"), "ctx1", "hi", append_to_context=True, build_tracker=False
        )
        seq.complete_spoken_slot()
        result = await seq.register_skipped(_skipped_frame("code"), "ctx2", None)
        self.assertEqual(len(result), 1)

    async def test_multiple_skipped_before_any_spoken_all_emit(self):
        seq = _seq()
        r1 = await seq.register_skipped(_skipped_frame("code1"), "ctx1", None)
        r2 = await seq.register_skipped(_skipped_frame("code2"), "ctx2", None)
        self.assertEqual(len(r1), 1)
        self.assertEqual(len(r2), 1)


# ---------------------------------------------------------------------------
# register_spoken / complete_spoken_slot  (push_text_frames=True path)
# ---------------------------------------------------------------------------


class TestCompleteSpokenSlot(unittest.IsolatedAsyncioTestCase):
    def test_noop_with_empty_queue(self):
        seq = _seq()
        self.assertEqual(seq.complete_spoken_slot(), [])

    async def test_marks_slot_complete_and_flushes_skipped(self):
        seq = _seq()
        await seq.register_spoken(
            _spoken_frame("hello"), "ctx1", "hello", append_to_context=True, build_tracker=False
        )
        skipped = _skipped_frame("code")
        await seq.register_skipped(skipped, "ctx2", None)  # blocked

        result = seq.complete_spoken_slot()
        self.assertEqual(len(result), 1)
        self.assertIs(result[0], skipped)
        self.assertTrue(skipped.append_to_context)

    async def test_only_first_pending_slot_is_marked(self):
        seq = _seq()
        await seq.register_spoken(
            _spoken_frame("one"), "ctx1", "one", append_to_context=True, build_tracker=False
        )
        await seq.register_spoken(
            _spoken_frame("two"), "ctx2", "two", append_to_context=True, build_tracker=False
        )
        skipped = _skipped_frame("code")
        await seq.register_skipped(skipped, "ctx3", None)

        # ctx2 still blocks the skipped frame
        result = seq.complete_spoken_slot()
        self.assertEqual(result, [])

    async def test_skipped_flushes_after_all_preceding_spoken_complete(self):
        seq = _seq()
        await seq.register_spoken(
            _spoken_frame("one"), "ctx1", "one", append_to_context=True, build_tracker=False
        )
        await seq.register_spoken(
            _spoken_frame("two"), "ctx2", "two", append_to_context=True, build_tracker=False
        )
        skipped = _skipped_frame("code")
        await seq.register_skipped(skipped, "ctx3", None)

        seq.complete_spoken_slot()  # completes ctx1
        result = seq.complete_spoken_slot()  # completes ctx2 → flush skipped
        self.assertEqual(len(result), 1)
        self.assertIs(result[0], skipped)


# ---------------------------------------------------------------------------
# flush
# ---------------------------------------------------------------------------


class TestFlush(unittest.IsolatedAsyncioTestCase):
    def test_empty_queue_returns_empty(self):
        self.assertEqual(_seq().flush(), [])

    async def test_stops_at_incomplete_spoken_slot(self):
        seq = _seq()
        await seq.register_spoken(
            _spoken_frame("hello"), "ctx1", "hello", append_to_context=True, build_tracker=False
        )
        await seq.register_skipped(_skipped_frame("code"), "ctx2", None)
        self.assertEqual(seq.flush(), [])

    async def test_last_word_pts_assigned_to_skipped_frame(self):
        seq = _seq()
        await seq.register_spoken(_spoken_frame("hello"), "ctx1", "hello", True)
        skipped = _skipped_frame("code")
        await seq.register_skipped(skipped, "ctx2", None)

        # process_word("hello") completes the spoken slot and calls flush(last_word_pts=77)
        result = seq.process_word("hello", pts=77, context_id="ctx1")
        flushed = [f for f in result if isinstance(f, AggregatedTextFrame) and f.text == "code"]
        self.assertEqual(len(flushed), 1)
        self.assertEqual(flushed[0].pts, 77)

    async def test_complete_spoken_slots_are_swept(self):
        seq = _seq()
        await seq.register_spoken(
            _spoken_frame("hello"), "ctx1", "hello", append_to_context=True, build_tracker=False
        )
        seq.complete_spoken_slot()
        # Queue should be empty after sweeping the complete spoken slot
        self.assertEqual(seq._slots, [])


# ---------------------------------------------------------------------------
# process_word — basic
# ---------------------------------------------------------------------------


class TestProcessWordBasic(unittest.IsolatedAsyncioTestCase):
    async def _seq_with_spoken(self, text: str, ctx: str = "ctx1", append: bool = True):
        seq = _seq()
        await seq.register_spoken(_spoken_frame(text), ctx, text, append)
        return seq

    async def test_returns_tts_text_frame(self):
        seq = await self._seq_with_spoken("hello")
        result = seq.process_word("hello", pts=100, context_id="ctx1")
        self.assertEqual(len(result), 2)
        self.assertIsInstance(result[0], TTSTextFrame)
        self.assertIsInstance(result[1], AggregatedTextProgressFrame)

    async def test_frame_text_and_pts(self):
        seq = await self._seq_with_spoken("hello")
        result = seq.process_word("hello", pts=100, context_id="ctx1")
        self.assertEqual(result[0].text, "hello")
        self.assertEqual(result[0].pts, 100)

    async def test_frame_segment_id(self):
        seq = _seq()
        segment = _spoken_frame("hello")
        await seq.register_spoken(segment, "ctx1", "hello", True)
        result = seq.process_word("hello", pts=1, context_id="ctx1")
        self.assertEqual(result[0].segment_id, segment.id)

    async def test_frame_context_id(self):
        seq = await self._seq_with_spoken("hello", ctx="ctx99")
        result = seq.process_word("hello", pts=1, context_id="ctx99")
        self.assertEqual(result[0].context_id, "ctx99")

    async def test_append_to_context_true(self):
        seq = await self._seq_with_spoken("hello", append=True)
        result = seq.process_word("hello", pts=1, context_id="ctx1")
        self.assertTrue(result[0].append_to_context)

    async def test_append_to_context_false(self):
        seq = await self._seq_with_spoken("hello", append=False)
        result = seq.process_word("hello", pts=1, context_id="ctx1")
        self.assertFalse(result[0].append_to_context)

    async def test_non_completing_word_does_not_flush_skipped(self):
        seq = await self._seq_with_spoken("hello world")
        await seq.register_skipped(_skipped_frame("code"), "ctx2", None)
        result = seq.process_word("hello", pts=10, context_id="ctx1")
        self.assertEqual(len(result), 2)
        self.assertIsInstance(result[0], TTSTextFrame)
        self.assertIsInstance(result[1], AggregatedTextProgressFrame)

    async def test_completing_word_flushes_blocked_skipped_frame(self):
        seq = await self._seq_with_spoken("hello")
        skipped = _skipped_frame("code")
        await seq.register_skipped(skipped, "ctx2", None)
        result = seq.process_word("hello", pts=50, context_id="ctx1")
        self.assertEqual(len(result), 3)
        self.assertIsInstance(result[0], TTSTextFrame)
        self.assertIsInstance(result[1], AggregatedTextProgressFrame)
        self.assertIs(result[2], skipped)

    async def test_last_of_multiple_words_flushes_skipped(self):
        seq = await self._seq_with_spoken("hello world")
        skipped = _skipped_frame("code")
        await seq.register_skipped(skipped, "ctx2", None)
        seq.process_word("hello", pts=10, context_id="ctx1")
        result = seq.process_word("world", pts=20, context_id="ctx1")
        self.assertTrue(any(f is skipped for f in result))

    def test_none_context_emits_passthrough(self):
        # Services without audio contexts pass context_id=None and rely on the
        # passthrough path even when no slot is registered.
        seq = _seq()
        result = seq.process_word("hello", pts=1, context_id=None)
        self.assertEqual(len(result), 1)
        self.assertIsInstance(result[0], TTSTextFrame)
        self.assertEqual(result[0].text, "hello")
        self.assertIsNone(result[0].context_id)

    def test_none_context_passthrough_appends_to_context(self):
        seq = _seq()
        result = seq.process_word("hello", pts=1, context_id=None)
        self.assertTrue(result[0].append_to_context)

    def test_unknown_context_is_dropped(self):
        # A real (non-None) context_id that was never registered is stale and must
        # be dropped rather than emitted into the current turn's transcript.
        seq = _seq()
        result = seq.process_word("hello", pts=1, context_id="ctx-unknown")
        self.assertEqual(result, [])

    async def test_unrecognised_word_is_dropped(self):
        # "zzz" is nowhere in "hello world", there is no next slot, and no resync
        # can place it -- so it is not this turn's text and must not be emitted.
        seq = _seq()
        await seq.register_spoken(_spoken_frame("hello world"), "ctx1", "hello world", True)
        self.assertEqual(seq.process_word("zzz", pts=5, context_id="ctx1"), [])

    async def test_none_context_word_completes_registered_slot(self):
        # Legacy providers register slots under real context IDs but emit word
        # events with context_id=None; an untagged word must still land on (and
        # complete) the active slot rather than passing through beside it.
        seq = _seq()
        await seq.register_spoken(_spoken_frame("hello"), "ctx1", "hello", True)
        result = seq.process_word("hello", pts=1, context_id=None)
        word_frames = [f for f in result if isinstance(f, TTSTextFrame)]
        self.assertEqual([f.text for f in word_frames], ["hello"])
        self.assertEqual(word_frames[0].context_id, "ctx1")
        # The completed slot flushed out; nothing is left pending.
        self.assertEqual(seq._slots, [])


# ---------------------------------------------------------------------------
# process_word — raw_text propagation
# ---------------------------------------------------------------------------


class TestProcessWordRawText(unittest.IsolatedAsyncioTestCase):
    async def test_raw_text_split_across_word_frames(self):
        seq = _seq()
        await seq.register_spoken(
            _spoken_frame("4111 1111", raw_text="<card>4111 1111</card>"),
            "ctx1",
            "4111 1111",
            append_to_context=True,
        )
        r1 = seq.process_word("4111", pts=10, context_id="ctx1")
        r2 = seq.process_word("1111", pts=20, context_id="ctx1")
        self.assertEqual(r1[0].raw_text, "<card>4111")
        last_word_frames = [f for f in r2 if isinstance(f, TTSTextFrame)]
        self.assertEqual(last_word_frames[0].raw_text, "1111</card>")

    async def test_raw_text_defaults_to_frame_text_when_no_raw_text(self):
        """llm_text is always derived from frame.raw_text or frame.text — never None."""
        seq = _seq()
        await seq.register_spoken(_spoken_frame("hello"), "ctx1", "hello", True)
        result = seq.process_word("hello", pts=1, context_id="ctx1")
        self.assertEqual(result[0].raw_text, "hello")


# ---------------------------------------------------------------------------
# process_word — overflow (single token spanning two slots)
# ---------------------------------------------------------------------------


class TestProcessWordOverflow(unittest.IsolatedAsyncioTestCase):
    # A single word-timestamp token spanning two slots only happens within one
    # context: sentences in a turn share a context ID (reuse_context_id_within_turn),
    # so overflow crosses between that context's own slots, never across contexts.
    async def test_overflow_produces_two_tts_text_frames(self):
        seq = _seq()
        await seq.register_spoken(_spoken_frame("abc"), "ctx1", "abc", True)
        await seq.register_spoken(_spoken_frame("def"), "ctx1", "def", True)

        result = seq.process_word("abcdef", pts=100, context_id="ctx1")
        word_frames = [f for f in result if isinstance(f, TTSTextFrame)]
        self.assertEqual(len(word_frames), 2)
        self.assertEqual(word_frames[0].text, "abc")
        self.assertEqual(word_frames[1].text, "def")

    async def test_overflow_words_carry_their_own_segment_id(self):
        seq = _seq()
        first, second = _spoken_frame("abc"), _spoken_frame("def")
        await seq.register_spoken(first, "ctx1", "abc", True)
        await seq.register_spoken(second, "ctx1", "def", True)

        result = seq.process_word("abcdef", pts=100, context_id="ctx1")
        word_frames = [f for f in result if isinstance(f, TTSTextFrame)]
        self.assertEqual([f.segment_id for f in word_frames], [first.id, second.id])

    async def test_overflow_stays_within_context(self):
        seq = _seq()
        await seq.register_spoken(_spoken_frame("abc"), "ctx1", "abc", True)
        await seq.register_spoken(_spoken_frame("def"), "ctx1", "def", True)

        result = seq.process_word("abcdef", pts=100, context_id="ctx1")
        word_frames = [f for f in result if isinstance(f, TTSTextFrame)]
        self.assertEqual(word_frames[0].context_id, "ctx1")
        self.assertEqual(word_frames[1].context_id, "ctx1")

    async def test_overflow_completing_next_slot_flushes_skipped(self):
        seq = _seq()
        await seq.register_spoken(_spoken_frame("abc"), "ctx1", "abc", True)
        await seq.register_spoken(_spoken_frame("def"), "ctx1", "def", True)
        skipped = _skipped_frame("code")
        await seq.register_skipped(skipped, "ctx2", None)  # blocked behind ctx1's slots

        result = seq.process_word("abcdef", pts=100, context_id="ctx1")
        self.assertTrue(any(f is skipped for f in result))

    async def test_overflow_not_completing_next_slot_does_not_flush_skipped(self):
        seq = _seq()
        await seq.register_spoken(_spoken_frame("abc"), "ctx1", "abc", True)
        await seq.register_spoken(_spoken_frame("def ghi"), "ctx1", "def ghi", True)
        skipped = _skipped_frame("code")
        await seq.register_skipped(skipped, "ctx2", None)

        # "abcdef" overflows: "def" goes to the next slot, which still expects " ghi"
        result = seq.process_word("abcdef", pts=100, context_id="ctx1")
        self.assertFalse(any(f is skipped for f in result))


# ---------------------------------------------------------------------------
# process_word — force-complete via word_belongs_here failure
# ---------------------------------------------------------------------------


class TestProcessWordForcesComplete(unittest.IsolatedAsyncioTestCase):
    # These exercise a dropped word-timestamp within one context (its sentence slots
    # share a context ID), so a word for a later slot force-completes the earlier one.
    async def test_word_for_next_slot_force_completes_current(self):
        """When a word belongs to the next slot but not the current, the current
        slot is force-completed and the word is routed to the next slot."""
        seq = _seq()
        await seq.register_spoken(_spoken_frame("hello"), "ctx1", "hello", True)
        await seq.register_spoken(_spoken_frame("world"), "ctx1", "world", True)

        # "world" doesn't belong to the first slot but belongs to the second
        result = seq.process_word("world", pts=50, context_id="ctx1")
        word_frames = [f for f in result if isinstance(f, TTSTextFrame)]
        texts = {f.text for f in word_frames}
        self.assertIn("world", texts)

    async def test_force_complete_then_overflow_flushes_skipped(self):
        seq = _seq()
        await seq.register_spoken(_spoken_frame("hello"), "ctx1", "hello", True)
        await seq.register_spoken(_spoken_frame("world"), "ctx1", "world", True)
        skipped = _skipped_frame("code")
        await seq.register_skipped(skipped, "ctx2", None)

        # "world" force-completes the first slot and completes the second via overflow
        result = seq.process_word("world", pts=50, context_id="ctx1")
        self.assertTrue(any(f is skipped for f in result))

    async def test_whitespace_slot_force_complete_skips_emission(self):
        """When a whitespace-only slot is force-completed, get_word_for_frame()
        returns an empty string for it, so no frame should be emitted for that
        slot."""
        seq = _seq()
        await seq.register_spoken(_spoken_frame(" "), "ctx1", " ", True)
        await seq.register_spoken(_spoken_frame("World"), "ctx1", "World", True)

        # Word for the second slot arrives, forcing the first (whitespace) to complete
        result = seq.process_word("World", pts=10, context_id="ctx1")
        word_frames = [f for f in result if isinstance(f, TTSTextFrame)]

        # Should only emit ONE frame, not a duplicate for the whitespace slot
        self.assertEqual(len(word_frames), 1)
        self.assertEqual(word_frames[0].text, "World")
        self.assertEqual(word_frames[0].context_id, "ctx1")


# ---------------------------------------------------------------------------
# force_complete
# ---------------------------------------------------------------------------


class TestForceComplete(unittest.IsolatedAsyncioTestCase):
    async def test_emits_remaining_text_when_word_dropped(self):
        seq = _seq()
        await seq.register_spoken(_spoken_frame("hello world"), "ctx1", "hello world", True)
        seq.process_word("hello", pts=10, context_id="ctx1")  # "world" never arrives

        result = seq.force_complete("ctx1", last_word_pts=50)
        tts_frames = [f for f in result if isinstance(f, TTSTextFrame)]
        self.assertEqual(len(tts_frames), 1)
        self.assertEqual(tts_frames[0].text, "world")
        self.assertEqual(tts_frames[0].pts, 50)

    async def test_remaining_text_carries_the_segment_id(self):
        seq = _seq()
        segment = _spoken_frame("hello world")
        await seq.register_spoken(segment, "ctx1", "hello world", True)
        seq.process_word("hello", pts=10, context_id="ctx1")

        result = seq.force_complete("ctx1", last_word_pts=50)
        tts_frames = [f for f in result if isinstance(f, TTSTextFrame)]
        self.assertEqual(tts_frames[0].segment_id, segment.id)

    async def test_remaining_text_keeps_its_space_when_words_carry_spacing(self):
        seq = _seq()
        sentence = "สวัสดีค่ะ คุณต้องการอะไรคะ"
        await seq.register_spoken(
            _spoken_frame(sentence), "ctx1", sentence, True, includes_inter_frame_spaces=True
        )
        frames = seq.process_word(
            "สวัสดีค่ะ", pts=10, context_id="ctx1", includes_inter_frame_spaces=True
        )
        frames += seq.force_complete("ctx1", last_word_pts=50)  # the rest never arrives

        words = [f for f in frames if isinstance(f, TTSTextFrame)]
        self.assertEqual([f.text for f in words], ["สวัสดีค่ะ", " คุณต้องการอะไรคะ"])
        context = concatenate_aggregated_text(
            [
                TextPartForConcatenation(
                    f.raw_text or f.text, includes_inter_part_spaces=f.includes_inter_frame_spaces
                )
                for f in words
            ]
        )
        self.assertEqual(context, sentence)

    async def test_emits_full_text_when_no_words_arrived(self):
        seq = _seq()
        await seq.register_spoken(_spoken_frame("hello world"), "ctx1", "hello world", True)

        result = seq.force_complete("ctx1", last_word_pts=0)
        tts_frames = [f for f in result if isinstance(f, TTSTextFrame)]
        self.assertEqual(len(tts_frames), 1)
        self.assertEqual(tts_frames[0].text, "hello world")

    async def test_drops_remaining_text_without_audio(self):
        seq = _seq()
        await seq.register_spoken(_spoken_frame("hello world"), "ctx1", "hello world", True)

        result = seq.force_complete("ctx1", last_word_pts=0, emit_remaining=False)
        self.assertEqual(result, [])
        # The slot is complete, so a word arriving afterwards emits nothing.
        self.assertEqual(seq.process_word("hello", pts=10, context_id="ctx1"), [])

    async def test_flushes_skipped_frames_without_audio(self):
        seq = _seq()
        await seq.register_spoken(_spoken_frame("hello"), "ctx1", "hello", True)
        skipped = _skipped_frame("code")
        await seq.register_skipped(skipped, "ctx2", None)

        result = seq.force_complete("ctx1", last_word_pts=20, emit_remaining=False)
        self.assertEqual(result, [skipped])
        self.assertTrue(skipped.append_to_context)

    async def test_already_complete_slot_emits_nothing(self):
        seq = _seq()
        await seq.register_spoken(_spoken_frame("hi"), "ctx1", "hi", True)
        seq.process_word("hi", pts=5, context_id="ctx1")  # completes normally

        result = seq.force_complete("ctx1", last_word_pts=10)
        self.assertEqual(result, [])

    async def test_flushes_skipped_frames_after_completing(self):
        seq = _seq()
        await seq.register_spoken(_spoken_frame("hello"), "ctx1", "hello", True)
        skipped = _skipped_frame("code")
        await seq.register_skipped(skipped, "ctx2", None)

        result = seq.force_complete("ctx1", last_word_pts=20)
        self.assertTrue(any(f is skipped for f in result))
        self.assertTrue(skipped.append_to_context)

    async def test_propagates_raw_text(self):
        seq = _seq()
        await seq.register_spoken(
            _spoken_frame("4111 1111", raw_text="<card>4111 1111</card>"),
            "ctx1",
            "4111 1111",
            append_to_context=True,
        )
        seq.process_word("4111", pts=10, context_id="ctx1")  # "1111" never arrives

        result = seq.force_complete("ctx1", last_word_pts=20)
        tts_frames = [f for f in result if isinstance(f, TTSTextFrame)]
        self.assertEqual(tts_frames[0].text, "1111")
        self.assertEqual(tts_frames[0].raw_text, "1111</card>")

    async def test_discards_corrupt_raw_remaining(self):
        """raw_remaining is discarded when it does not contain remaining_text."""
        seq = _seq()
        # "abc" normalized ≠ "xyz" normalized — any remaining won't be in raw_remaining
        await seq.register_spoken(
            _spoken_frame("abc", raw_text="xyz"),
            "ctx1",
            "abc",
            append_to_context=True,
        )
        result = seq.force_complete("ctx1", last_word_pts=0)
        tts_frames = [f for f in result if isinstance(f, TTSTextFrame)]
        self.assertEqual(len(tts_frames), 1)
        self.assertEqual(tts_frames[0].text, "abc")
        self.assertIsNone(tts_frames[0].raw_text)  # discarded due to corruption

    async def test_slot_without_tracker_just_marks_complete_and_flushes(self):
        seq = _seq()
        await seq.register_spoken(
            _spoken_frame("hello"), "ctx1", "hello", append_to_context=True, build_tracker=False
        )
        skipped = _skipped_frame("code")
        await seq.register_skipped(skipped, "ctx2", None)

        result = seq.force_complete("ctx1", last_word_pts=0)
        tts_frames = [f for f in result if isinstance(f, TTSTextFrame)]
        self.assertEqual(tts_frames, [])  # no tracker → no word frame
        self.assertTrue(any(f is skipped for f in result))

    async def test_scoped_to_context_id_leaves_other_contexts_incomplete(self):
        """force_complete only closes the named context; other in-flight contexts stay.

        Two contexts are registered concurrently (e.g. two back-to-back TTSSpeakFrame
        utterances). Completing the first must not force-close the second's slot — that
        slot completes later via its own words or its own force_complete.
        """
        seq = _seq()
        await seq.register_spoken(_spoken_frame("hello"), "ctx1", "hello", True)
        await seq.register_spoken(_spoken_frame("world"), "ctx2", "world", True)

        result = seq.force_complete("ctx1", last_word_pts=0)
        texts = {f.text for f in result if isinstance(f, TTSTextFrame)}
        self.assertEqual(texts, {"hello"})  # ctx2's "world" is untouched

        # ctx2 still completes on its own afterwards.
        result2 = seq.force_complete("ctx2", last_word_pts=10)
        texts2 = {f.text for f in result2 if isinstance(f, TTSTextFrame)}
        self.assertEqual(texts2, {"world"})

    async def test_late_word_after_force_complete_is_dropped(self):
        """A word arriving after its context is force-completed is dropped as stale.

        force_complete removes the context's live-context entry, so delayed
        word-timestamps (delivered by some providers seconds later) no longer leak
        into the transcript.
        """
        seq = _seq()
        await seq.register_spoken(_spoken_frame("hello"), "ctx1", "hello", True)
        seq.force_complete("ctx1", last_word_pts=0)

        result = seq.process_word("hello", pts=5, context_id="ctx1")
        self.assertEqual(result, [])

    async def test_second_force_complete_for_same_context_is_a_noop(self):
        """A repeated force_complete for an already-completed context emits nothing.

        The service force-completes a context both when handling ``TTSStoppedFrame``
        and again after the audio-context loop ends, so the second call must find
        no matching slots and no live context state.
        """
        seq = _seq()
        await seq.register_spoken(_spoken_frame("hello"), "ctx1", "hello", True)
        first = seq.force_complete("ctx1", last_word_pts=0)
        self.assertEqual({f.text for f in first if isinstance(f, TTSTextFrame)}, {"hello"})

        self.assertEqual(seq.force_complete("ctx1", last_word_pts=10), [])


# ---------------------------------------------------------------------------
# clear
# ---------------------------------------------------------------------------


class TestWordsAfterUnrepeatedPunctuation(unittest.IsolatedAsyncioTestCase):
    """End-to-end: a provider whose word-timestamp events don't repeat punctuation
    attached to the previous word (e.g. Inworld reporting "Yeah" then "I" for
    "Yeah, I can do that.").

    Every word after the comma must be attributed to the slot, carrying its
    raw_text into the conversation context. A word the slot turns down is dropped
    and the slot is left stranded at the cursor, so the rest of the sentence
    arrives in one lump from force_complete instead of word by word.
    """

    SENTENCE = "Yeah, I can do that. "
    WORDS = ["Yeah", "I", "can", "do", "that"]

    async def test_every_word_is_attributed_to_the_slot(self):
        seq = _seq()
        await seq.register_spoken(
            _spoken_frame(self.SENTENCE, raw_text=self.SENTENCE),
            "ctx1",
            self.SENTENCE,
            append_to_context=True,
        )

        emitted = []
        for word in self.WORDS:
            frames = seq.process_word(word, pts=10, context_id="ctx1")
            emitted.extend(f for f in frames if isinstance(f, TTSTextFrame))

        self.assertEqual([f.text for f in emitted], self.WORDS)
        # Only a word attributed to the slot carries raw_text.
        for frame in emitted:
            self.assertIsNotNone(frame.raw_text, f"'{frame.text}' was not attributed to the slot")

    async def test_force_complete_has_nothing_left_to_emit(self):
        seq = _seq()
        await seq.register_spoken(
            _spoken_frame(self.SENTENCE, raw_text=self.SENTENCE),
            "ctx1",
            self.SENTENCE,
            append_to_context=True,
        )
        for word in self.WORDS:
            seq.process_word(word, pts=10, context_id="ctx1")

        # The slot completed through the words themselves, so the end of the audio
        # context has no remaining text to re-emit or discard.
        self.assertEqual(seq.force_complete("ctx1", last_word_pts=20), [])


class TestTokenizationShapeResilience(unittest.IsolatedAsyncioTestCase):
    """One sentence, tokenized the many ways real providers report it.

    Providers differ in where punctuation, spacing and casing land in the
    word-timestamp stream. Whatever the shape, the text reassembled for the
    conversation context must come back as the original sentence.

    Raw provider tokens are passed through :func:`merge_punct_tokens` first,
    mirroring the service layer: punctuation-only tokens are collapsed into the
    preceding word before the sequencer ever sees them.
    """

    SENTENCE = "Yeah, I can do that. "

    SHAPES = {
        "punctuation omitted entirely": ["Yeah", "I", "can", "do", "that"],
        "punctuation attached to word": ["Yeah,", "I", "can", "do", "that."],
        "tokens carry leading spaces": ["Yeah,", " I", " can", " do", " that."],
        "tokens carry trailing spaces": ["Yeah, ", "I ", "can ", "do ", "that. "],
        "punctuation as its own token": ["Yeah", ",", "I", "can", "do", "that", "."],
        "punctuation leads next token": ["Yeah", ", I", "can", "do", "that", "."],
        "lowercased by provider": ["yeah", "i", "can", "do", "that"],
        "uppercased by provider": ["YEAH", "I", "CAN", "DO", "THAT"],
        "trailing period only": ["Yeah", "I", "can", "do", "that."],
    }

    @staticmethod
    def _assemble_context(frames) -> str:
        """Reassemble what the context aggregator would write for these frames.

        A word frame contributes its ``raw_text`` (the span of original text it
        was attributed to) when it has one, falling back to the spoken text.
        """
        parts = [
            TextPartForConcatenation(
                f.raw_text if f.raw_text else f.text,
                includes_inter_part_spaces=f.includes_inter_frame_spaces,
            )
            for f in frames
            if isinstance(f, TTSTextFrame)
        ]
        return concatenate_aggregated_text(parts)

    async def _run_shape(self, words: list[str]) -> str:
        seq = _seq()
        await seq.register_spoken(
            _spoken_frame(self.SENTENCE, raw_text=self.SENTENCE),
            "ctx1",
            self.SENTENCE,
            append_to_context=True,
        )
        merged = [w for w, _ in merge_punct_tokens([(w, 0.0) for w in words])]
        frames = []
        for word in merged:
            frames.extend(seq.process_word(word, pts=10, context_id="ctx1"))
        # End of the audio context: emit anything the provider never reported
        # (e.g. a trailing period that never arrives as its own token).
        frames.extend(seq.force_complete("ctx1", last_word_pts=20))
        return self._assemble_context(frames)

    async def test_context_reconstructs_for_every_shape(self):
        for name, words in self.SHAPES.items():
            with self.subTest(shape=name):
                self.assertEqual(await self._run_shape(words), self.SENTENCE.strip())


class TestTagOrComparison(unittest.IsolatedAsyncioTestCase):
    """Where a ``<...>`` is a tag and where it is content (issue #6928).

    A tag starts with a letter, ``/``, ``!``, ``?`` or ``#``, or with a number
    that no space breaks. A comparison does not: its ``'<'`` is followed by a
    space, by ``'='``, or by a number that a space breaks. The words between a
    comparison's signs used to be taken for one tag, which left a ``'>'``
    arriving on its own dropped as recognised by nothing, held ``<``, ``5``,
    ``and`` and ``7`` back from the context until ``2?`` let them all in at
    once, and kept progress standing on ``Is 3`` before it jumped to the end.
    """

    SENTENCE = "Is 3 < 5 and 7 > 2?"

    SHAPES = [
        {
            "name": "signs on their own",
            "tokens": ["Is", "3", "<", "5", "and", "7", ">", "2?"],
            "merge": False,
            "context": ["Is", "3", "<", "5", "and", "7", ">", "2?"],
            "progress": [
                "Is",
                "Is 3",
                "Is 3 <",
                "Is 3 < 5",
                "Is 3 < 5 and",
                "Is 3 < 5 and 7",
                "Is 3 < 5 and 7 >",
                "Is 3 < 5 and 7 > 2?",
            ],
        },
        {
            "name": "signs merged into the word before them",
            "tokens": ["Is", "3", " ", "<", " ", "5", "and", "7", " ", ">", " ", "2?"],
            "merge": True,
            "context": ["Is", "3 <", "5", "and", "7 >", "2?"],
            "progress": [
                "Is",
                "Is 3",
                "Is 3 < 5",
                "Is 3 < 5 and",
                "Is 3 < 5 and 7",
                "Is 3 < 5 and 7 > 2?",
            ],
        },
    ]
    """Provider tokens, and what each word must give the client.

    ``context`` is the LLM's text a word adds to the conversation context as it
    is spoken -- and, the sentence being plain, the word frame it gets too.
    ``progress`` is what the progress frame after it shows. A sign set off by a
    space joins the progress display only with the word after it.
    """

    @staticmethod
    def _read(frames) -> tuple[list[str], list[str], list[str]]:
        """Sort frames into the word frames' text, the context added, the progress shown."""
        return (
            [f.text for f in frames if isinstance(f, TTSTextFrame)],
            [f.raw_text for f in frames if isinstance(f, TTSTextFrame) and f.append_to_context],
            [f.accumulated_text for f in frames if isinstance(f, AggregatedTextProgressFrame)],
        )

    async def _speak(
        self, tokens: list[str], merge: bool
    ) -> list[tuple[list[str], list[str], list[str]]]:
        """Speak the sentence a token at a time, as the service layer feeds it.

        Returns one triple per word (see :meth:`_read`), then one for the end
        of the audio context, where anything the provider never reported would
        be emitted.
        """
        seq = _seq()
        await seq.register_spoken(
            _spoken_frame(self.SENTENCE, raw_text=self.SENTENCE),
            "ctx1",
            self.SENTENCE,
            append_to_context=True,
        )
        words = tokens
        if merge:
            words = [w for w, *_ in merge_punct_tokens([(w, 0.0) for w in tokens])]
        turns = [self._read(seq.process_word(word, pts=10, context_id="ctx1")) for word in words]
        return turns + [self._read(seq.force_complete("ctx1", last_word_pts=20))]

    async def test_every_word_gets_its_own_frame(self):
        for shape in self.SHAPES:
            with self.subTest(shape=shape["name"]):
                turns = await self._speak(shape["tokens"], shape["merge"])
                self.assertEqual([t[0] for t in turns], [[w] for w in shape["context"]] + [[]])

    async def test_each_word_reaches_the_context_as_it_is_spoken(self):
        for shape in self.SHAPES:
            with self.subTest(shape=shape["name"]):
                turns = await self._speak(shape["tokens"], shape["merge"])
                self.assertEqual([t[1] for t in turns], [[w] for w in shape["context"]] + [[]])
                self.assertEqual(
                    concatenate_aggregated_text(
                        [
                            TextPartForConcatenation(part, includes_inter_part_spaces=False)
                            for turn in turns
                            for part in turn[1]
                        ]
                    ),
                    self.SENTENCE,
                )

    async def test_progress_follows_the_words(self):
        for shape in self.SHAPES:
            with self.subTest(shape=shape["name"]):
                turns = await self._speak(shape["tokens"], shape["merge"])
                self.assertEqual([t[2] for t in turns], [[p] for p in shape["progress"]] + [[]])

    async def test_a_pause_tag_is_still_a_tag(self):
        # MiniMax asks for a pause with <#0.5#>. Its '#' is nothing a comparison
        # puts after a '<', so it is crossed without being shown or spoken.
        seq = _seq()
        user_facing = "Sure one moment"
        await seq.register_spoken(
            _spoken_frame(user_facing), "ctx1", "Sure <#0.5#> one moment", append_to_context=True
        )
        words = ["Sure", "one", "moment"]
        turns = [self._read(seq.process_word(w, pts=10, context_id="ctx1")) for w in words]

        self.assertEqual([t[0] for t in turns], [[w] for w in words])
        self.assertEqual([t[1] for t in turns], [[w] for w in words])
        self.assertEqual([t[2] for t in turns], [["Sure"], ["Sure one"], ["Sure one moment"]])
        self.assertEqual(seq.force_complete("ctx1", last_word_pts=20), [])


class TestPunctuationTokensWithoutPreMerge(unittest.IsolatedAsyncioTestCase):
    """A service forwarding raw tokens, so a mark reaches the sequencer on its own.

    ``merge_punct_tokens`` folds a punctuation-only token into the word before it,
    but only where the service asks for it (``pre_merge_tokens=True``). Without it
    the mark arrives as its own event, after the word it trails already carried it
    into the context.
    """

    @staticmethod
    def _context(frames) -> str:
        return concatenate_aggregated_text(
            [
                TextPartForConcatenation(
                    f.raw_text if f.raw_text else f.text,
                    includes_inter_part_spaces=f.includes_inter_frame_spaces,
                )
                for f in frames
                if isinstance(f, TTSTextFrame) and f.append_to_context
            ]
        )

    async def _run(self, text: str, tokens: list[str]):
        seq = _seq()
        await seq.register_spoken(
            _spoken_frame(text, raw_text=text), "ctx1", text, append_to_context=True
        )
        frames = []
        for word in tokens:
            frames.extend(seq.process_word(word, pts=10, context_id="ctx1"))
        return frames

    async def test_the_mark_reaches_the_context_once(self):
        frames = await self._run("Yeah, I can help", ["Yeah", ",", "I", "can", "help"])
        self.assertEqual(self._context(frames), "Yeah, I can help")

    async def test_the_mark_is_still_emitted_on_the_word_channel(self):
        """It is what the provider reported speaking, so a word consumer sees it."""
        frames = await self._run("Yeah, I can help", ["Yeah", ",", "I", "can", "help"])
        spoken = [f.text for f in frames if isinstance(f, TTSTextFrame)]
        self.assertEqual(spoken, ["Yeah", ",", "I", "can", "help"])

    async def test_a_mark_carrying_its_own_spacing(self):
        """The token shape Inworld reports: the mark arrives with a trailing space."""
        text = "hello world! How are you"
        frames = await self._run(text, ["hello", " world", "! ", "How", " are", " you"])
        self.assertEqual(self._context(frames), text)

    async def test_a_symbol_the_source_spells_differently(self):
        """ElevenLabs reports an arrow as a dash; the arrow still reaches the context."""
        text = "Step one → step two"
        frames = await self._run(text, ["Step", "one", "-", "step", "two"])
        self.assertEqual(self._context(frames), text)


class TestClear(unittest.IsolatedAsyncioTestCase):
    async def test_clears_slots(self):
        seq = _seq()
        await seq.register_spoken(_spoken_frame("hello"), "ctx1", "hello", True)
        await seq.register_skipped(_skipped_frame("code"), "ctx2", None)
        seq.clear()
        self.assertEqual(seq._slots, [])

    async def test_clears_context_map(self):
        seq = _seq()
        await seq.register_spoken(_spoken_frame("hello"), "ctx1", "hello", True)
        seq.clear()
        self.assertEqual(seq._context_append_to_context, {})

    async def test_after_clear_skipped_emits_immediately(self):
        seq = _seq()
        await seq.register_spoken(_spoken_frame("hello"), "ctx1", "hello", True)
        seq.clear()
        frame = _skipped_frame("code")
        result = await seq.register_skipped(frame, "ctx2", None)
        self.assertEqual(len(result), 1)

    async def test_after_clear_process_word_drops_stale_word(self):
        seq = _seq()
        await seq.register_spoken(_spoken_frame("hello"), "ctx1", "hello", True)
        seq.clear()
        # ctx1 was wiped by clear(); a delayed word for it is stale and dropped.
        result = seq.process_word("hello", pts=1, context_id="ctx1")
        self.assertEqual(result, [])

    async def test_stale_words_do_not_corrupt_next_turn_transcript(self):
        # Regression for #4750: after an interruption clears context A and a new
        # context B is registered, delayed word-timestamps for A must not interleave
        # into B's transcript.
        seq = _seq()
        # Turn A starts, then is interrupted (clear wipes its slot + context map).
        await seq.register_spoken(
            _spoken_frame("I just wanted to follow up"), "ctxA", "I just wanted to follow up", True
        )
        seq.clear()
        # Turn B (the voicemail message) is registered.
        await seq.register_spoken(_spoken_frame("Hello"), "ctxB", "Hello", True)
        # Delayed words for the dead context A arrive — every one must be dropped.
        for stale in ("I", "just", "wanted", "to", "follow", "up"):
            self.assertEqual(seq.process_word(stale, pts=1, context_id="ctxA"), [])
        # Context B's own word still flows normally and appends to the transcript.
        result = seq.process_word("Hello", pts=2, context_id="ctxB")
        self.assertEqual(len(result), 2)
        self.assertEqual(result[0].text, "Hello")
        self.assertEqual(result[0].context_id, "ctxB")
        self.assertTrue(result[0].append_to_context)


# ---------------------------------------------------------------------------
# CJK languages — Korean, Japanese, Chinese
# ---------------------------------------------------------------------------


class TestCJKLanguages(unittest.IsolatedAsyncioTestCase):
    """Sequencer behaviour for CJK language scenarios.

    Korean: Cartesia returns each word as a separate timestamp event (one word
    per process_word call).  Japanese/Chinese: Cartesia merges all characters
    in one timestamp message into a single combined token before calling
    process_word.
    """

    # --- Korean ---

    async def test_korean_word_by_word_completes_slot_and_flushes_skipped(self):
        """Korean words fed one at a time complete the spoken slot and unblock a skipped frame."""
        seq = _seq()
        sentence = "저는 여러분의 AI 어시스턴트입니다."
        words = ["저는", "여러분의", "AI", "어시스턴트입니다."]
        await seq.register_spoken(_spoken_frame(sentence), "ctx1", sentence, True)
        skipped = _skipped_frame("[code]")
        await seq.register_skipped(skipped, "ctx2", None)

        # Skipped stays blocked until the last word arrives
        for word in words[:-1]:
            partial = seq.process_word(word, pts=100, context_id="ctx1")
            self.assertFalse(any(f is skipped for f in partial))

        result = seq.process_word(words[-1], pts=200, context_id="ctx1")
        self.assertTrue(any(f is skipped for f in result))

    async def test_korean_force_complete_emits_correct_remaining_text(self):
        """After one Korean word, force_complete emits the correct unspoken suffix."""
        seq = _seq()
        sentence = "저는 여러분의 AI 어시스턴트입니다."
        await seq.register_spoken(_spoken_frame(sentence), "ctx1", sentence, True)
        seq.process_word("저는", pts=10, context_id="ctx1")

        result = seq.force_complete("ctx1", last_word_pts=50)
        tts_frames = [f for f in result if isinstance(f, TTSTextFrame)]
        self.assertEqual(len(tts_frames), 1)
        self.assertEqual(tts_frames[0].text, "여러분의 AI 어시스턴트입니다.")
        self.assertEqual(tts_frames[0].pts, 50)

    # --- Japanese ---

    async def test_japanese_combined_groups_complete_spoken_slot(self):
        """Two Cartesia-style combined Japanese groups complete the slot and flush skipped."""
        seq = _seq()
        sentence = "こんにちは、私はあなたの"
        await seq.register_spoken(_spoken_frame(sentence), "ctx1", sentence, True)
        skipped = _skipped_frame("[skipped]")
        await seq.register_skipped(skipped, "ctx2", None)

        r1 = seq.process_word("こんにちは、私", pts=100, context_id="ctx1")
        self.assertFalse(any(f is skipped for f in r1))

        r2 = seq.process_word("はあなたの", pts=200, context_id="ctx1")
        self.assertTrue(any(f is skipped for f in r2))

    async def test_japanese_force_complete_emits_remaining_chars(self):
        """After the first Japanese combined group, force_complete emits the rest."""
        seq = _seq()
        sentence = "こんにちは、私はあなたの"
        await seq.register_spoken(_spoken_frame(sentence), "ctx1", sentence, True)
        seq.process_word("こんにちは、私", pts=10, context_id="ctx1")

        result = seq.force_complete("ctx1", last_word_pts=50)
        tts_frames = [f for f in result if isinstance(f, TTSTextFrame)]
        self.assertEqual(len(tts_frames), 1)
        self.assertEqual(tts_frames[0].text, "はあなたの")

    # --- Chinese ---

    async def test_chinese_combined_groups_complete_spoken_slot(self):
        """Two Cartesia-style combined Chinese groups complete the slot and flush skipped."""
        seq = _seq()
        sentence = "你好，我是你的智能"
        await seq.register_spoken(_spoken_frame(sentence), "ctx1", sentence, True)
        skipped = _skipped_frame("[skipped]")
        await seq.register_skipped(skipped, "ctx2", None)

        r1 = seq.process_word("你好，我是", pts=100, context_id="ctx1")
        self.assertFalse(any(f is skipped for f in r1))

        r2 = seq.process_word("你的智能", pts=200, context_id="ctx1")
        self.assertTrue(any(f is skipped for f in r2))

    async def test_chinese_force_complete_emits_remaining_chars(self):
        """After the first Chinese combined group, force_complete emits the rest."""
        seq = _seq()
        sentence = "你好，我是你的智能"
        await seq.register_spoken(_spoken_frame(sentence), "ctx1", sentence, True)
        seq.process_word("你好，我是", pts=10, context_id="ctx1")

        result = seq.force_complete("ctx1", last_word_pts=50)
        tts_frames = [f for f in result if isinstance(f, TTSTextFrame)]
        self.assertEqual(len(tts_frames), 1)
        self.assertEqual(tts_frames[0].text, "你的智能")


# ---------------------------------------------------------------------------
# CJK context assembly — includes_inter_frame_spaces propagation
# ---------------------------------------------------------------------------


class TestCJKContextAssembly(unittest.IsolatedAsyncioTestCase):
    """CJK word-timestamp chunks assembled into assistant context must not include extra spaces.

    Regression: _build_word_frame always created TTSTextFrame(includes_inter_frame_spaces=False).
    The context aggregator then injected a space between every consecutive word frame,
    producing "です。 何か" instead of "です。何か" for Japanese/Chinese.

    The fix adds set_includes_inter_frame_spaces(context_id, True) so _build_word_frame
    stamps the correct flag on each frame and the context aggregator skips the space.
    """

    @staticmethod
    def _assemble_context(frames) -> str:
        """Reassemble TTSTextFrames the same way the context aggregator does."""
        parts = [
            TextPartForConcatenation(
                f.text,
                includes_inter_part_spaces=f.includes_inter_frame_spaces,
            )
            for f in frames
            if isinstance(f, TTSTextFrame)
        ]
        return concatenate_aggregated_text(parts)

    async def test_japanese_chunks_no_space_in_context(self):
        """Japanese ElevenLabs-style word chunks must concatenate without an extra space."""
        seq = _seq()
        sentence = "どんなことでも気軽に相談してくださいね。"
        await seq.register_spoken(
            _spoken_frame(sentence),
            "ctx1",
            sentence,
            True,
            includes_inter_frame_spaces=True,
        )

        r1 = seq.process_word("どんなことでも気", pts=100, context_id="ctx1")
        r2 = seq.process_word("軽に相談してくださいね。", pts=200, context_id="ctx1")

        context_text = self._assemble_context(r1 + r2)
        self.assertEqual(
            context_text,
            "どんなことでも気軽に相談してくださいね。",
            "Japanese CJK chunks must not be separated by a space in context",
        )

    async def test_chinese_chunks_no_space_in_context(self):
        """Chinese ElevenLabs-style word chunks must concatenate without an extra space."""
        seq = _seq()
        sentence = "你好，我是你的智能助手。"
        await seq.register_spoken(
            _spoken_frame(sentence),
            "ctx1",
            sentence,
            True,
            includes_inter_frame_spaces=True,
        )

        r1 = seq.process_word("你好，我是", pts=100, context_id="ctx1")
        r2 = seq.process_word("你的智能助手。", pts=200, context_id="ctx1")

        context_text = self._assemble_context(r1 + r2)
        self.assertEqual(
            context_text,
            "你好，我是你的智能助手。",
            "Chinese CJK chunks must not be separated by a space in context",
        )

    async def test_english_words_still_have_spaces_in_context(self):
        """Non-CJK (English) word tokens must still be joined with spaces."""
        seq = _seq()
        sentence = "Hello world."
        await seq.register_spoken(_spoken_frame(sentence), "ctx1", sentence, True)

        r1 = seq.process_word("Hello", pts=100, context_id="ctx1")
        r2 = seq.process_word("world.", pts=200, context_id="ctx1")

        context_text = self._assemble_context(r1 + r2)
        self.assertEqual(context_text, "Hello world.")

    async def test_force_complete_cjk_frame_has_flag(self):
        """force_complete for a CJK slot must also produce a frame with the flag set."""
        seq = _seq()
        sentence = "こんにちは、私はあなたの"
        await seq.register_spoken(
            _spoken_frame(sentence),
            "ctx1",
            sentence,
            True,
            includes_inter_frame_spaces=True,
        )
        seq.process_word("こんにちは、私", pts=10, context_id="ctx1")

        result = seq.force_complete("ctx1", last_word_pts=50)
        tts_frames = [f for f in result if isinstance(f, TTSTextFrame)]
        self.assertEqual(len(tts_frames), 1)
        self.assertTrue(
            tts_frames[0].includes_inter_frame_spaces,
            "force_complete must propagate includes_inter_frame_spaces for CJK slots",
        )


# ---------------------------------------------------------------------------
# AggregatedTextProgressFrame emission
# ---------------------------------------------------------------------------


class TestAggregatedTextProgressFrame(unittest.IsolatedAsyncioTestCase):
    async def _seq_with_spoken(self, text: str, ctx: str = "ctx1") -> AggregatedFrameSequencer:
        seq = _seq()
        frame = _spoken_frame(text)
        await seq.register_spoken(frame, ctx, text, append_to_context=True)
        return seq, frame

    async def test_progress_frame_emitted_alongside_word_frame(self):
        seq, source = await self._seq_with_spoken("hello")
        result = seq.process_word("hello", pts=100, context_id="ctx1")
        progress = [f for f in result if isinstance(f, AggregatedTextProgressFrame)]
        self.assertEqual(len(progress), 1)
        p = progress[0]
        self.assertEqual(p.text, "hello")
        self.assertEqual(p.text_type, TextType.SENTENCE)
        self.assertEqual(p.accumulated_text, "hello")
        self.assertEqual(p.remaining_text, "")
        self.assertEqual(p.context_id, "ctx1")
        self.assertEqual(p.segment_id, source.id)
        self.assertEqual(p.pts, 100)

    async def test_progress_accumulated_and_remaining_mid_slot(self):
        seq, _ = await self._seq_with_spoken("hello world")
        result = seq.process_word("hello", pts=10, context_id="ctx1")
        progress = [f for f in result if isinstance(f, AggregatedTextProgressFrame)]
        self.assertEqual(len(progress), 1)
        self.assertEqual(progress[0].accumulated_text, "hello")
        self.assertEqual(progress[0].remaining_text, " world")

    def test_no_progress_frame_for_passthrough(self):
        # A word emitted beside the queue rather than against a slot has no slot to
        # report progress for.
        seq = _seq()
        result = seq.process_word("hello", pts=1, context_id=None)
        progress = [f for f in result if isinstance(f, AggregatedTextProgressFrame)]
        self.assertEqual(progress, [])

    async def test_progress_uses_user_facing_text_not_tts_text(self):
        """accumulated/remaining in the progress frame come from user_facing_text, not tts_text."""
        seq = _seq()
        frame = _spoken_frame("4111 1111 1111 1111", raw_text="<card>4111 1111 1111 1111</card>")
        await seq.register_spoken(
            frame, "ctx1", "<spell>4111 1111 1111 1111</spell>", append_to_context=True
        )
        result = seq.process_word("4111", pts=10, context_id="ctx1")
        progress = [f for f in result if isinstance(f, AggregatedTextProgressFrame)]
        self.assertEqual(len(progress), 1)
        p = progress[0]
        # user_facing_text has no SSML tags
        self.assertEqual(p.accumulated_text, "4111")
        self.assertEqual(p.remaining_text, " 1111 1111 1111")

    async def test_french_space_before_question_mark_word_by_word(self):
        """Trailing space-separated punctuation ("Comment ça va ?") completes the slot.

        French typography sets terminal ``?`` off from its word with a space, and
        the TTS emits that ``?`` as its own word-timestamp event. The slot must
        stay open until the ``?`` arrives, and the final progress frame must carry
        the full sentence as ``accumulated_text`` with an empty ``remaining_text``
        -- otherwise RTVI clients committing captions on the completed sentence
        would drop the ``?``.
        """
        seq = _seq()
        frame = _spoken_frame("Comment ça va ?")
        await seq.register_spoken(frame, "ctx1", "Comment ça va ?", append_to_context=True)

        steps = [
            ("Comment", "Comment", " ça va ?"),
            ("ça", "Comment ça", " va ?"),
            ("va", "Comment ça va", " ?"),
            ("?", "Comment ça va ?", ""),
        ]
        for word, exp_acc, exp_rem in steps:
            result = seq.process_word(word, pts=10, context_id="ctx1")
            word_frames = [f for f in result if isinstance(f, TTSTextFrame)]
            self.assertEqual([f.text for f in word_frames], [word])
            progress = [f for f in result if isinstance(f, AggregatedTextProgressFrame)]
            self.assertEqual(len(progress), 1, f"expected 1 progress frame after '{word}'")
            self.assertEqual(progress[0].accumulated_text, exp_acc)
            self.assertEqual(progress[0].remaining_text, exp_rem)

        # The "va" (last alnum) word must NOT complete the slot; only "?" does.
        self.assertEqual(seq._slots, [])

    async def test_french_same_sentence_twice_word_by_word(self):
        """Two consecutive identical French sentences each complete on their own ``?``.

        Reproduces the double ``TTSSpeakFrame("Comment ça va ?")`` scenario: both
        sentences occupy their own slot/context and stream in word by word. Each
        must complete only when its trailing ``?`` arrives, and every progress
        frame must be attributed to the sentence's own context -- the second
        sentence's words must not leak into the first slot or vice versa.
        """
        seq = _seq()
        sentence = "Comment ça va ?"
        await seq.register_spoken(_spoken_frame(sentence), "ctx1", sentence, True)
        await seq.register_spoken(_spoken_frame(sentence), "ctx2", sentence, True)

        steps = [
            ("Comment", "Comment", " ça va ?"),
            ("ça", "Comment ça", " va ?"),
            ("va", "Comment ça va", " ?"),
            ("?", "Comment ça va ?", ""),
        ]

        # First sentence: consumes ctx1, ctx2 stays queued behind it.
        for word, exp_acc, exp_rem in steps:
            result = seq.process_word(word, pts=10, context_id="ctx1")
            word_frames = [f for f in result if isinstance(f, TTSTextFrame)]
            self.assertEqual([f.text for f in word_frames], [word])
            self.assertTrue(all(f.context_id == "ctx1" for f in word_frames))
            progress = [f for f in result if isinstance(f, AggregatedTextProgressFrame)]
            self.assertEqual(len(progress), 1)
            self.assertEqual(progress[0].context_id, "ctx1")
            self.assertEqual(progress[0].accumulated_text, exp_acc)
            self.assertEqual(progress[0].remaining_text, exp_rem)

        # ctx1 is complete and swept; ctx2 is now the active slot.
        self.assertEqual(len(seq._slots), 1)

        # Second sentence: consumes ctx2 and empties the queue.
        for word, exp_acc, exp_rem in steps:
            result = seq.process_word(word, pts=20, context_id="ctx2")
            word_frames = [f for f in result if isinstance(f, TTSTextFrame)]
            self.assertEqual([f.text for f in word_frames], [word])
            self.assertTrue(all(f.context_id == "ctx2" for f in word_frames))
            progress = [f for f in result if isinstance(f, AggregatedTextProgressFrame)]
            self.assertEqual(len(progress), 1)
            self.assertEqual(progress[0].context_id, "ctx2")
            self.assertEqual(progress[0].accumulated_text, exp_acc)
            self.assertEqual(progress[0].remaining_text, exp_rem)

        self.assertEqual(seq._slots, [])

    async def test_card_scenario_word_by_word(self):
        """Progress accumulated/remaining track user_facing_text through all four digit groups."""
        seq = _seq()
        frame = _spoken_frame("4111 1111 1111 1111", raw_text="<card>4111 1111 1111 1111</card>")
        await seq.register_spoken(
            frame, "ctx1", "<spell>4111 1111 1111 1111</spell>", append_to_context=True
        )

        steps = [
            ("4111", "4111", " 1111 1111 1111"),
            ("1111", "4111 1111", " 1111 1111"),
            ("1111", "4111 1111 1111", " 1111"),
            ("1111", "4111 1111 1111 1111", ""),
        ]
        for word, exp_acc, exp_rem in steps:
            result = seq.process_word(word, pts=10, context_id="ctx1")
            progress = [f for f in result if isinstance(f, AggregatedTextProgressFrame)]
            self.assertEqual(len(progress), 1, f"expected 1 progress frame after '{word}'")
            self.assertEqual(progress[0].accumulated_text, exp_acc)
            self.assertEqual(progress[0].remaining_text, exp_rem)


# ---------------------------------------------------------------------------
# CJK includes_inter_frame_spaces: per-call arg must reach the emitted frame
# even when register_spoken did not set the flag on the slot.
#
# Regression: process_word used slot.includes_inter_frame_spaces exclusively
# when an active slot existed, ignoring the per-call includes_inter_frame_spaces
# argument.  tts_service.py calls register_spoken() without setting this flag,
# so it always defaulted to False even when add_word_timestamps was called
# with includes_inter_frame_spaces=True (as ElevenLabsTTSService does for CJK).
# ---------------------------------------------------------------------------


class TestCJKProcessWordFlagPropagation(unittest.IsolatedAsyncioTestCase):
    """process_word must propagate includes_inter_frame_spaces to TTSTextFrame.

    These tests simulate the tts_service.py code path: register_spoken is called
    without includes_inter_frame_spaces (the default False), and then process_word
    is called with includes_inter_frame_spaces=True (as add_word_timestamps does
    for ElevenLabs CJK languages).

    The flag must reach the emitted TTSTextFrame so the context aggregator knows
    not to inject spaces between consecutive CJK word tokens.
    """

    @staticmethod
    def _assemble_context(frames) -> str:
        parts = [
            TextPartForConcatenation(
                f.text,
                includes_inter_part_spaces=f.includes_inter_frame_spaces,
            )
            for f in frames
            if isinstance(f, TTSTextFrame)
        ]
        return concatenate_aggregated_text(parts)

    async def test_process_word_flag_reaches_frame_when_slot_has_no_flag(self):
        """includes_inter_frame_spaces=True on process_word must stamp the emitted frame.

        register_spoken is called without includes_inter_frame_spaces (simulating
        tts_service.py), then process_word is called with includes_inter_frame_spaces=True
        (simulating add_word_timestamps for ElevenLabs CJK).  The frame must carry
        includes_inter_frame_spaces=True.
        """
        seq = _seq()
        sentence = "どんなことでも気軽に話しかけてくださいね。"
        # tts_service.py does NOT pass includes_inter_frame_spaces to register_spoken
        await seq.register_spoken(_spoken_frame(sentence), "ctx1", sentence, True)

        # add_word_timestamps passes includes_inter_frame_spaces=True for CJK
        result = seq.process_word(
            "どんなことでも気", pts=100, context_id="ctx1", includes_inter_frame_spaces=True
        )

        tts_frames = [f for f in result if isinstance(f, TTSTextFrame)]
        self.assertEqual(len(tts_frames), 1)
        self.assertTrue(
            tts_frames[0].includes_inter_frame_spaces,
            "TTSTextFrame must carry includes_inter_frame_spaces=True when process_word "
            "is called with that flag, even if register_spoken did not set it on the slot",
        )

    async def test_cjk_two_chunks_no_space_when_slot_has_no_flag(self):
        """Two CJK chunks must concatenate without a space when process_word carries the flag.

        Matches the ElevenLabs runtime: register_spoken gets no flag; both
        process_word calls get includes_inter_frame_spaces=True.  Context assembly
        must produce '気軽に' not '気 軽に'.
        """
        seq = _seq()
        sentence = "どんなことでも気軽に話しかけてくださいね。"
        await seq.register_spoken(_spoken_frame(sentence), "ctx1", sentence, True)

        r1 = seq.process_word(
            "どんなことでも気", pts=100, context_id="ctx1", includes_inter_frame_spaces=True
        )
        r2 = seq.process_word(
            "軽に話しかけてくださいね。",
            pts=200,
            context_id="ctx1",
            includes_inter_frame_spaces=True,
        )

        assembled = self._assemble_context(r1 + r2)
        self.assertEqual(
            assembled,
            "どんなことでも気軽に話しかけてくださいね。",
            "CJK word chunks must concatenate without spaces when process_word "
            "carries includes_inter_frame_spaces=True",
        )

    async def test_force_complete_cjk_flag_when_slot_has_no_flag(self):
        """force_complete must also carry the flag for CJK slots registered without it.

        When TTS drops the final token, force_complete emits the remainder.  The
        flag must still reach that frame so the context assembler doesn't add a space.
        """
        seq = _seq()
        sentence = "どんなことでも気軽に話しかけてくださいね。"
        await seq.register_spoken(_spoken_frame(sentence), "ctx1", sentence, True)

        # First chunk arrives with the flag via process_word
        seq.process_word(
            "どんなことでも気", pts=100, context_id="ctx1", includes_inter_frame_spaces=True
        )
        # Second chunk is dropped by TTS — force_complete emits the remainder
        result = seq.force_complete("ctx1", last_word_pts=200)
        tts_frames = [f for f in result if isinstance(f, TTSTextFrame)]

        self.assertEqual(len(tts_frames), 1)
        self.assertTrue(
            tts_frames[0].includes_inter_frame_spaces,
            "force_complete must propagate includes_inter_frame_spaces for CJK slots "
            "even when register_spoken did not set the flag",
        )


# ---------------------------------------------------------------------------
# Voice-formatting: sequencer behaviour when transforms change alnum content
#
# Simulates the billing message scenario:
#   user_facing: "Your balance is $5, due on 3/15. Call us at 555-1234."
#   tts (post-transform): "Your balance is five dollars, due on 3/15. Call us at 555-1234."
#
# Expected sequencer behaviour:
#   - "five"    → append_to_context=False (mid transformed segment, suppress)
#   - "dollars," → append_to_context=True (segment completes, raw_text="$5,")
#   - All other words → append_to_context=True (unchanged segments)
# ---------------------------------------------------------------------------

_BILL_UF = "Your balance is $5, due on 3/15. Call us at 555-1234."
_BILL_TTS = "Your balance is five dollars, due on 3/15. Call us at 555-1234."
_BILL_WORDS = [
    "Your",
    "balance",
    "is",
    "five",
    "dollars,",
    "due",
    "on",
    "3/15.",
    "Call",
    "us",
    "at",
    "555-1234.",
]


class TestVoiceFormattingTransforms(unittest.IsolatedAsyncioTestCase):
    """Sequencer correctly handles transform-aware trackers for billing messages."""

    async def _setup(self):
        seq = AggregatedFrameSequencer(name="test-billing")
        source = AggregatedTextFrame(_BILL_UF, TextType.SENTENCE, raw_text=_BILL_UF)
        await seq.register_spoken(source, "ctx1", _BILL_TTS, append_to_context=True)
        return seq, source

    def _advance(self, seq, *words):
        for word in words:
            seq.process_word(word, pts=10, context_id="ctx1")

    def _word_frames(self, frames):
        return [f for f in frames if isinstance(f, TTSTextFrame)]

    def _progress_frames(self, frames):
        return [f for f in frames if isinstance(f, AggregatedTextProgressFrame)]

    # --- append_to_context ---

    async def test_pre_transform_words_append_to_context(self):
        seq, _ = await self._setup()
        for word in ("Your", "balance", "is"):
            result = seq.process_word(word, pts=10, context_id="ctx1")
            wf = self._word_frames(result)
            self.assertTrue(wf[0].append_to_context, f"word '{word}' should append to context")

    async def test_mid_transform_word_suppressed(self):
        """`five` is mid-segment: append_to_context must be False."""
        seq, _ = await self._setup()
        self._advance(seq, "Your", "balance", "is")
        result = seq.process_word("five", pts=20, context_id="ctx1")
        wf = self._word_frames(result)
        self.assertEqual(len(wf), 1)
        self.assertFalse(wf[0].append_to_context)

    async def test_completing_transform_word_appends_to_context(self):
        """`dollars,` completes the segment: append_to_context must be True."""
        seq, _ = await self._setup()
        self._advance(seq, "Your", "balance", "is", "five")
        result = seq.process_word("dollars,", pts=30, context_id="ctx1")
        wf = self._word_frames(result)
        self.assertEqual(len(wf), 1)
        self.assertTrue(wf[0].append_to_context)

    async def test_post_transform_words_append_to_context(self):
        seq, _ = await self._setup()
        self._advance(seq, "Your", "balance", "is", "five", "dollars,")
        result = seq.process_word("due", pts=40, context_id="ctx1")
        wf = self._word_frames(result)
        self.assertTrue(wf[0].append_to_context)

    # --- raw_text / llm_consumed ---

    async def test_mid_transform_word_raw_text_none(self):
        """`five` is mid-segment: raw_text must be None so it is not written to context."""
        seq, _ = await self._setup()
        self._advance(seq, "Your", "balance", "is")
        result = seq.process_word("five", pts=20, context_id="ctx1")
        wf = self._word_frames(result)
        self.assertIsNone(wf[0].raw_text)

    async def test_completing_transform_word_raw_text_is_original(self):
        """`dollars,` completing the segment must carry `$5,` as raw_text."""
        seq, _ = await self._setup()
        self._advance(seq, "Your", "balance", "is", "five")
        result = seq.process_word("dollars,", pts=30, context_id="ctx1")
        wf = self._word_frames(result)
        self.assertEqual(wf[0].raw_text, "$5,")

    # --- AggregatedTextProgressFrame ---

    async def test_no_progress_frame_emitted_mid_transform(self):
        """No AggregatedTextProgressFrame is emitted for mid-segment words ('five').

        The user_facing_pos is held during a transformed segment, so emitting a
        progress frame with identical accumulated/remaining text would be redundant.
        """
        seq, _ = await self._setup()
        self._advance(seq, "Your", "balance", "is")
        result = seq.process_word("five", pts=20, context_id="ctx1")
        self.assertEqual(self._progress_frames(result), [])

    async def test_progress_accumulated_jumps_after_transform_completes(self):
        """After 'dollars,' completes, accumulated_text must include 'Your balance is $5,'."""
        seq, _ = await self._setup()
        self._advance(seq, "Your", "balance", "is", "five")
        result = seq.process_word("dollars,", pts=30, context_id="ctx1")
        pf = self._progress_frames(result)
        self.assertEqual(len(pf), 1)
        self.assertEqual(pf[0].accumulated_text, "Your balance is $5,")

    async def test_progress_remaining_after_transform_completes(self):
        """After 'dollars,', remaining_text starts with 'due on 3/15.'"""
        seq, _ = await self._setup()
        self._advance(seq, "Your", "balance", "is", "five")
        result = seq.process_word("dollars,", pts=30, context_id="ctx1")
        pf = self._progress_frames(result)
        self.assertTrue(pf[0].remaining_text.startswith(" due on 3/15."), pf[0].remaining_text)

    async def test_progress_full_sentence_completion(self):
        """After all words the slot is complete and the queue is empty."""
        seq, _ = await self._setup()
        for word in _BILL_WORDS:
            seq.process_word(word, pts=10, context_id="ctx1")
        self.assertEqual(seq._slots, [])

    # --- force_complete during transform ---

    async def test_force_complete_mid_transform_emits_remaining_tts_text(self):
        """force_complete when mid-segment emits remaining tts_text (not user_facing_text)."""
        seq, _ = await self._setup()
        self._advance(seq, "Your", "balance", "is", "five")
        # "dollars," never arrives — force complete
        result = seq.force_complete("ctx1", last_word_pts=99)
        wf = self._word_frames(result)
        self.assertEqual(len(wf), 1)
        # Remaining tts_text starts with "dollars," (the unexpanded portion)
        self.assertIn("dollars,", wf[0].text)

    async def test_force_complete_after_transform_emits_remaining_unchanged_text(self):
        """force_complete after the transform emits remaining tts_text correctly."""
        seq, _ = await self._setup()
        self._advance(seq, "Your", "balance", "is", "five", "dollars,", "due", "on")
        result = seq.force_complete("ctx1", last_word_pts=99)
        wf = self._word_frames(result)
        self.assertEqual(len(wf), 1)
        self.assertIn("3/15.", wf[0].text)
        self.assertIn("555-1234.", wf[0].text)


# ---------------------------------------------------------------------------
# register_spoken — streaming (TOKEN mode): token-by-token sentence accumulation
#
# In streaming mode the sequencer owns a _ParallelSentenceAggregator;
# register_spoken is called once per token and only registers a real slot once a
# sentence boundary is confirmed (which happens when the NEXT sentence's first
# token arrives, or via finalize() at end of turn).
# ---------------------------------------------------------------------------


async def _stream(seq, ctx, *tokens):
    """Feed same-text tokens through streaming register_spoken; return pushed frames."""
    frames = []
    for t in tokens:
        frames += await seq.register_spoken(_spoken_frame(t), ctx, t, append_to_context=True)
    return frames


class TestRegisterSpokenStreaming(unittest.IsolatedAsyncioTestCase):
    async def test_promoted_sentence_keeps_the_type_its_text_was_given_with(self):
        seq = _seq(streaming=True)
        frame = AggregatedTextFrame("One moment, please.", "status")
        await seq.register_spoken(frame, "ctx1", "One moment, please.", append_to_context=False)
        await seq.finalize("ctx1")
        self.assertEqual(seq._slots[0].frame.text_type, "status")

    async def test_sentence_spoken_in_one_piece_carries_its_segment_id(self):
        seq = _seq(streaming=True)
        frame = AggregatedTextFrame("Hi there.", TextType.TOKEN)
        result = await seq.register_spoken(
            frame, "ctx1", "Hi there.", append_to_context=True, build_tracker=False
        )
        result += await seq.finalize("ctx1")
        sentence = next(f for f in result if type(f) is AggregatedTextFrame)
        spoken = next(f for f in result if isinstance(f, TTSTextFrame))
        self.assertEqual(spoken.segment_id, sentence.id)

    async def test_streamed_tokens_promote_as_a_sentence(self):
        seq = _seq(streaming=True)
        for token in ("Hi", " there", "!"):
            frame = AggregatedTextFrame(token, TextType.TOKEN)
            await seq.register_spoken(frame, "ctx1", token, append_to_context=True)
        await seq.finalize("ctx1")
        self.assertEqual(seq._slots[0].frame.text_type, TextType.SENTENCE)

    async def test_non_terminal_tokens_do_not_promote(self):
        seq = _seq(streaming=True)
        await _stream(seq, "ctx1", "Hi", " there")
        self.assertEqual(seq._slots, [])

    async def test_terminal_token_alone_does_not_promote(self):
        # Needs the next sentence's lookahead token before the boundary confirms.
        seq = _seq(streaming=True)
        await _stream(seq, "ctx1", "Hi", " there", "!")
        self.assertEqual(seq._slots, [])

    async def test_next_sentence_token_promotes_clean_first_sentence(self):
        seq = _seq(streaming=True)
        # The lookahead token " How" confirms "Hi there!" but is NOT folded in.
        await _stream(seq, "ctx1", "Hi", " there", "!", " How")
        self.assertEqual(len(seq._slots), 1)
        slot = seq._slots[0]
        self.assertIsNotNone(slot.tracker)
        self.assertEqual(slot.frame.text_type, TextType.SENTENCE)
        self.assertEqual(slot.frame.text, "Hi there!")

    async def test_promoted_slot_processes_words_normally(self):
        seq = _seq(streaming=True)
        await _stream(seq, "ctx1", "Hi", " there", "!", " How")  # promotes "Hi there!"
        result = seq.process_word("Hi", pts=10, context_id="ctx1")
        result += seq.process_word("there!", pts=20, context_id="ctx1")
        word_frames = [f for f in result if isinstance(f, TTSTextFrame)]
        progress = [f for f in result if isinstance(f, AggregatedTextProgressFrame)]
        self.assertEqual([f.text for f in word_frames], ["Hi", "there!"])
        self.assertEqual(progress[-1].accumulated_text, "Hi there!")
        self.assertEqual(progress[-1].remaining_text, "")

    async def test_slot_ifs_not_set_from_streaming_path(self):
        # The spacing bug: LLM tokens carry includes_inter_frame_spaces=True, but
        # that must NOT propagate to the promoted slot / word frames — English
        # word timestamps must still be joined with spaces in the context.
        seq = _seq(streaming=True)
        await _stream(seq, "ctx1", "Hi", " there", "!", " How")
        self.assertFalse(seq._slots[0].includes_inter_frame_spaces)
        r1 = seq.process_word("Hi", pts=10, context_id="ctx1")
        r2 = seq.process_word("there!", pts=20, context_id="ctx1")
        parts = [
            TextPartForConcatenation(
                f.text, includes_inter_part_spaces=f.includes_inter_frame_spaces
            )
            for f in r1 + r2
            if isinstance(f, TTSTextFrame)
        ]
        self.assertEqual(concatenate_aggregated_text(parts), "Hi there!")

    async def test_multi_sentence_promotes_each_cleanly(self):
        seq = _seq(streaming=True)
        # Two sentences streamed; the first promotes when the second starts.
        await _stream(seq, "ctx1", "Hi", " there", "!", " How", " are", " you", "?")
        self.assertEqual([s.frame.text for s in seq._slots], ["Hi there!"])
        # The trailing sentence promotes on finalize.
        await seq.finalize("ctx1")
        self.assertEqual([s.frame.text for s in seq._slots], ["Hi there!", " How are you?"])

    async def test_transformed_tts_text_preserved_through_promotion(self):
        seq = _seq(streaming=True)
        # tts differs from user-facing (a simulated transform): "$5" -> "five dollars".
        for tts, txt in [("five dollars", "$5"), (".", "."), (" Ok", " Ok")]:
            await seq.register_spoken(_spoken_frame(txt), "ctx1", tts, append_to_context=True)
        self.assertEqual(len(seq._slots), 1)
        slot = seq._slots[0]
        self.assertEqual(slot.frame.text, "$5.")  # user-facing unaffected
        result = seq.process_word("five", pts=10, context_id="ctx1")
        word_frames = [f for f in result if isinstance(f, TTSTextFrame)]
        self.assertEqual(word_frames[0].text, "five")

    async def test_no_tracker_still_groups_into_sentences(self):
        # streaming + build_tracker=False (push_text_frames=True): tokens are still
        # grouped into sentences, not registered as one slot per token. The promoted
        # slot completes immediately (no tracker to progress it), so it's swept from
        # _slots as soon as it promotes.
        seq = _seq(streaming=True)
        await seq.register_spoken(
            _spoken_frame("Hi"), "ctx1", "Hi", append_to_context=True, build_tracker=False
        )
        self.assertEqual(seq._slots, [])  # nothing promoted yet
        result = []
        for t in (" there", "!", " How"):
            result += await seq.register_spoken(
                _spoken_frame(t), "ctx1", t, append_to_context=True, build_tracker=False
            )
        self.assertEqual(seq._slots, [])  # promoted and immediately completed
        agg_frames = [f for f in result if type(f) is AggregatedTextFrame]
        word_frames = [f for f in result if isinstance(f, TTSTextFrame)]
        self.assertEqual([f.text for f in agg_frames], ["Hi there!"])
        self.assertTrue(agg_frames[0].will_be_spoken)
        self.assertFalse(agg_frames[0].append_to_context)
        self.assertEqual([f.text for f in word_frames], ["Hi there!"])
        self.assertTrue(word_frames[0].will_be_spoken)
        self.assertTrue(word_frames[0].append_to_context)

    async def test_no_tracker_sentence_text_is_trimmed_for_the_context(self):
        # The context joins its parts with a space, so a second sentence that
        # keeps its token's leading space would be joined with two.
        seq = _seq(streaming=True)
        result = []
        for t in ("Hi.", " Bye", " now", ".", " Ok"):
            result += await seq.register_spoken(
                _spoken_frame(t), "ctx1", t, append_to_context=True, build_tracker=False
            )
        word_frames = [f for f in result if isinstance(f, TTSTextFrame)]
        self.assertEqual([(f.text, f.raw_text) for f in word_frames][-1], ("Bye now.", "Bye now."))


# ---------------------------------------------------------------------------
# register_spoken — streaming: words buffered until a pending sentence promotes
# ---------------------------------------------------------------------------


class TestRegisterSpokenBufferedWords(unittest.IsolatedAsyncioTestCase):
    async def test_word_for_pending_sentence_is_buffered(self):
        seq = _seq(streaming=True)
        await _stream(seq, "ctx1", "Hi", " there")  # nothing promoted yet
        result = seq.process_word("Hi", pts=10, context_id="ctx1")
        self.assertEqual(result, [])
        self.assertEqual(len(seq._buffered_words), 1)

    async def test_buffered_word_replayed_once_boundary_confirmed(self):
        seq = _seq(streaming=True)
        await _stream(seq, "ctx1", "Hi", " there", "!")  # pending, not promoted
        # Word arrives before promotion -> buffered.
        self.assertEqual(seq.process_word("Hi", pts=10, context_id="ctx1"), [])
        # The next sentence's token promotes "Hi there!"; buffered word replays.
        result = await _stream(seq, "ctx1", " How")
        word_frames = [f for f in result if isinstance(f, TTSTextFrame)]
        self.assertEqual([f.text for f in word_frames], ["Hi"])

    async def test_word_still_unmatched_after_one_promotion_is_rebuffered(self):
        seq = _seq(streaming=True)
        await _stream(seq, "ctx1", "Hi", " there", "!", " How")  # promotes "Hi there!"
        self.assertEqual(len(seq._slots), 1)
        # A word for the second (not-yet-promoted) sentence is buffered.
        self.assertEqual(seq.process_word("How", pts=5, context_id="ctx1"), [])
        self.assertEqual(len(seq._buffered_words), 1)
        # First sentence completes via its own words.
        seq.process_word("Hi", pts=10, context_id="ctx1")
        seq.process_word("there!", pts=20, context_id="ctx1")
        self.assertEqual(seq._slots, [])
        # Second sentence promotes; the buffered "How" now matches.
        result = await seq.finalize("ctx1")
        word_frames = [f for f in result if isinstance(f, TTSTextFrame)]
        self.assertTrue(any(f.text == "How" for f in word_frames))

    async def test_non_streaming_sequencer_drops_instead_of_buffering(self):
        # Buffering only makes sense while a sentence may still be promoted. With
        # every slot already registered, an unplaceable word is simply dropped.
        seq = _seq(streaming=False)
        await seq.register_spoken(_spoken_frame("hello world"), "ctx1", "hello world", True)
        self.assertEqual(seq.process_word("zzz", pts=5, context_id="ctx1"), [])
        self.assertEqual(seq._buffered_words, [])


# ---------------------------------------------------------------------------
# register_skipped — finalizes a pending streamed sentence first
# ---------------------------------------------------------------------------


class TestRegisterSkippedForcesFinalize(unittest.IsolatedAsyncioTestCase):
    async def test_pending_sentence_promoted_before_skipped_slot(self):
        seq = _seq(streaming=True)
        await _stream(seq, "ctx1", "Hi", " there")  # pending, no boundary
        skipped = _skipped_frame("code")
        # A turn's skipped frame shares the turn context ID, so register_skipped
        # finalizes this same context's pending sentence first.
        await seq.register_skipped(skipped, "ctx1", None)
        self.assertEqual(len(seq._slots), 2)
        self.assertTrue(seq._slots[0].spoken)
        self.assertEqual(seq._slots[0].frame.text, "Hi there")
        self.assertFalse(seq._slots[1].spoken)
        self.assertIs(seq._slots[1].frame, skipped)

    async def test_register_skipped_with_nothing_pending_behaves_as_today(self):
        seq = _seq(streaming=True)
        frame = _skipped_frame("code")
        result = await seq.register_skipped(frame, "ctx1", None)
        self.assertEqual(len(result), 1)
        self.assertIs(result[0], frame)

    async def test_skipped_frame_stays_blocked_until_finalized_sentence_completes(self):
        seq = _seq(streaming=True)
        await _stream(seq, "ctx1", "Hi", " there")
        skipped = _skipped_frame("code")
        result = await seq.register_skipped(skipped, "ctx1", None)
        # The forced finalize emits the sentence frame, but the skipped frame
        # stays blocked behind the not-yet-spoken sentence slot.
        self.assertFalse(any(f is skipped for f in result))
        result = seq.process_word("Hi", pts=10, context_id="ctx1")
        result += seq.process_word("there", pts=20, context_id="ctx1")
        self.assertTrue(any(f is skipped for f in result))


# ---------------------------------------------------------------------------
# finalize — end-of-turn forced promotion
# ---------------------------------------------------------------------------


class TestFinalizeEndOfTurn(unittest.IsolatedAsyncioTestCase):
    async def test_finalize_promotes_pending_sentence_with_no_terminal_punctuation(self):
        seq = _seq(streaming=True)
        await _stream(seq, "ctx1", "Hi", " there")
        self.assertEqual(seq._slots, [])
        result = await seq.finalize("ctx1")
        # The promoted sentence frame is emitted (the "new" announcement).
        self.assertEqual(len(result), 1)
        self.assertIsInstance(result[0], AggregatedTextFrame)
        self.assertEqual(result[0].text, "Hi there")
        self.assertTrue(result[0].will_be_spoken)
        self.assertEqual(len(seq._slots), 1)
        self.assertEqual(seq._slots[0].frame.text, "Hi there")

    async def test_finalize_with_nothing_pending_is_a_noop(self):
        seq = _seq(streaming=True)
        self.assertEqual(await seq.finalize("ctx1"), [])
        self.assertEqual(seq._slots, [])

    async def test_finalize_on_non_streaming_is_a_noop(self):
        seq = _seq(streaming=False)
        self.assertEqual(await seq.finalize("ctx1"), [])

    async def test_finalize_does_not_create_slot_for_whitespace_only_pending(self):
        seq = _seq(streaming=True)
        await _stream(seq, "ctx1", "   ")
        result = await seq.finalize("ctx1")
        self.assertEqual(result, [])
        self.assertEqual(seq._slots, [])

    async def test_finalize_then_processing_words_drains_the_slot(self):
        seq = _seq(streaming=True)
        await _stream(seq, "ctx1", "Hi", " there")
        await seq.finalize("ctx1")
        seq.process_word("Hi", pts=10, context_id="ctx1")
        seq.process_word("there", pts=20, context_id="ctx1")
        self.assertEqual(seq._slots, [])

    async def test_finalize_keeps_context_live_for_later_words(self):
        # finalize releases the pending-sentence aggregator but must keep the context
        # live, since its word-timestamp events still arrive afterwards (during audio
        # playback) and must not be dropped as stale.
        seq = _seq(streaming=True)
        await _stream(seq, "ctx1", "Hi", " there")
        await seq.finalize("ctx1")
        result = seq.process_word("Hi", pts=10, context_id="ctx1")
        self.assertTrue(any(isinstance(f, TTSTextFrame) and f.text == "Hi" for f in result))

    async def test_finalize_is_per_context(self):
        # Two contexts pending at once: finalizing one must not promote the other.
        seq = _seq(streaming=True)
        await _stream(seq, "ctx1", "Hello")
        await _stream(seq, "ctx2", "World")
        await seq.finalize("ctx1")
        self.assertEqual([s.frame.text for s in seq._slots], ["Hello"])
        await seq.finalize("ctx2")
        self.assertEqual([s.frame.text for s in seq._slots], ["Hello", "World"])


# ---------------------------------------------------------------------------
# finalize rescues a mid-sentence prefix when a context is closed early
# ---------------------------------------------------------------------------


class TestFinalizeRescuesMidSentencePrefix(unittest.IsolatedAsyncioTestCase):
    """A context closed mid-sentence (e.g. a TTS settings change re-mints the
    turn context) must finalize its pending sentence, or the already-heard
    prefix's word-timestamps land on no slot and are dropped from the transcript.
    """

    async def test_word_after_finalize_emits_progress_for_heard_prefix(self):
        seq = _seq(streaming=True)
        # A sentence is mid-stream: two tokens, no terminal boundary yet.
        await _stream(seq, "ctx1", "Hi", " there")
        self.assertEqual(seq._slots, [])
        # The context is closed early — finalize force-promotes the prefix.
        await seq.finalize("ctx1")
        # A word-timestamp for the flushed prefix now lands on the promoted slot
        # and emits both the word frame and a progress frame.
        result = seq.process_word("Hi", pts=10, context_id="ctx1")
        self.assertTrue(any(isinstance(f, TTSTextFrame) and f.text == "Hi" for f in result))
        progress = [f for f in result if isinstance(f, AggregatedTextProgressFrame)]
        self.assertEqual(len(progress), 1)
        self.assertEqual(progress[0].accumulated_text, "Hi")

    async def test_word_without_finalize_emits_no_progress(self):
        # Same setup, but the prefix is never finalized (the pre-fix bug): the
        # word for the still-pending sentence is buffered and no progress frame
        # is emitted for the heard prefix.
        seq = _seq(streaming=True)
        await _stream(seq, "ctx1", "Hi", " there")
        self.assertEqual(seq._slots, [])
        result = seq.process_word("Hi", pts=10, context_id="ctx1")
        self.assertEqual(result, [])
        self.assertFalse(any(isinstance(f, AggregatedTextProgressFrame) for f in result))
        self.assertEqual(len(seq._buffered_words), 1)


# ---------------------------------------------------------------------------
# Concurrent contexts — two audio contexts in flight at once must not bleed
# ---------------------------------------------------------------------------


class TestConcurrentContexts(unittest.IsolatedAsyncioTestCase):
    async def test_concurrent_pending_sentences_dont_bleed_across_contexts(self):
        """Each context keeps its own pending-sentence buffer.

        Tokens for two contexts are interleaved before either confirms a boundary.
        When one finalizes, its promoted sentence must contain only that context's
        text and carry its own context ID.
        """
        seq = _seq(streaming=True)
        await _stream(seq, "ctx1", "Comment", " ça")
        await _stream(seq, "ctx2", "Bom", " jour")

        r1 = await seq.finalize("ctx1")
        promoted1 = [f for f in r1 if isinstance(f, AggregatedTextFrame)]
        self.assertEqual(len(promoted1), 1)
        self.assertEqual(promoted1[0].text, "Comment ça")
        self.assertEqual(promoted1[0].context_id, "ctx1")

        r2 = await seq.finalize("ctx2")
        promoted2 = [f for f in r2 if isinstance(f, AggregatedTextFrame)]
        self.assertEqual(promoted2[0].text, "Bom jour")
        self.assertEqual(promoted2[0].context_id, "ctx2")

    async def test_process_word_routes_by_context_id_when_concurrent(self):
        """A word advances only its own context's slot, even when it isn't first."""
        seq = _seq()  # non-streaming: two concurrently-live spoken slots
        await seq.register_spoken(_spoken_frame("hello"), "ctx1", "hello", True)
        await seq.register_spoken(_spoken_frame("world"), "ctx2", "world", True)

        # A word tagged ctx2 must land on ctx2's slot, not the earlier ctx1 slot.
        result = seq.process_word("world", pts=10, context_id="ctx2")
        word_frames = [f for f in result if isinstance(f, TTSTextFrame)]
        self.assertEqual([f.text for f in word_frames], ["world"])
        self.assertEqual(word_frames[0].context_id, "ctx2")
        # ctx1's slot is untouched (still the first, still incomplete).
        self.assertEqual(seq._slots[0].context_id, "ctx1")
        self.assertFalse(seq._slots[0].complete)

    async def test_force_complete_scoped_to_context_id_streaming(self):
        """force_complete on a streamed context leaves a concurrent context intact."""
        seq = _seq(streaming=True)
        await _stream(seq, "ctx1", "Hello")
        await _stream(seq, "ctx2", "World")
        await seq.finalize("ctx1")
        await seq.finalize("ctx2")  # both promoted, both incomplete

        result = seq.force_complete("ctx1", last_word_pts=0)
        texts = {f.text for f in result if isinstance(f, TTSTextFrame)}
        self.assertEqual(texts, {"Hello"})
        # ctx2's slot survives.
        self.assertEqual([s.frame.text for s in seq._slots], ["World"])

    async def test_stale_gate_recognizes_non_latest_pending_context(self):
        """A word for an earlier-registered pending context is not dropped as stale."""
        seq = _seq(streaming=True)
        await _stream(seq, "ctx1", "Comment", " ça")  # pending, not promoted
        await _stream(seq, "ctx2", "Bom", " jour")  # a more recent pending context
        # The word for ctx1 (registered first) must be buffered, not dropped.
        result = seq.process_word("Comment", pts=10, context_id="ctx1")
        self.assertEqual(result, [])
        self.assertEqual(len(seq._buffered_words), 1)
        self.assertEqual(seq._buffered_words[0].context_id, "ctx1")


# ---------------------------------------------------------------------------
# clear — resets streaming-specific state
# ---------------------------------------------------------------------------


class TestClearResetsStreamingState(unittest.IsolatedAsyncioTestCase):
    async def test_clear_empties_pending_aggregator(self):
        seq = _seq(streaming=True)
        await _stream(seq, "ctx1", "Hi", " there")
        seq.clear()
        # No streaming contexts remain: finalize now yields nothing.
        self.assertEqual(await seq.finalize("ctx1"), [])
        self.assertEqual(seq._streaming_contexts, {})

    async def test_clear_empties_buffered_words(self):
        seq = _seq(streaming=True)
        await _stream(seq, "ctx1", "Hi", " there")
        seq.process_word("Hi", pts=10, context_id="ctx1")  # buffered
        self.assertEqual(len(seq._buffered_words), 1)
        seq.clear()
        self.assertEqual(seq._buffered_words, [])

    async def test_sequencer_behaves_fresh_after_clear(self):
        seq = _seq(streaming=True)
        await _stream(seq, "ctx1", "Hi")
        seq.clear()
        await _stream(seq, "ctx1", "Bye", "!", " Ok")
        self.assertEqual(len(seq._slots), 1)
        self.assertEqual(seq._slots[0].frame.text, "Bye!")

    async def test_clear_wipes_all_concurrent_contexts(self):
        """An interruption with two contexts in flight wipes every context's state.

        ctx1 has a promoted slot and remains live for later word timestamps; ctx2
        still has a pending sentence and a buffered word. clear() must reset all of
        it at once, and a late word from either context is then dropped as stale.
        """
        seq = _seq(streaming=True)
        await _stream(seq, "ctx1", "Hello")
        await _stream(seq, "ctx2", "World")
        await seq.finalize("ctx1")  # promoted slot; ctx1 stays live for later words
        seq.process_word("World", pts=1, context_id="ctx2")  # buffered: ctx2 still pending
        self.assertEqual(len(seq._buffered_words), 1)

        seq.clear()

        self.assertEqual(seq._slots, [])
        self.assertEqual(seq._streaming_contexts, {})
        self.assertEqual(seq._context_append_to_context, {})
        self.assertEqual(seq._buffered_words, [])
        # Delayed words from both wiped contexts are stale and dropped.
        self.assertEqual(seq.process_word("Hello", pts=2, context_id="ctx1"), [])
        self.assertEqual(seq.process_word("World", pts=2, context_id="ctx2"), [])
        self.assertEqual(await seq.finalize("ctx2"), [])


# ---------------------------------------------------------------------------
# _ParallelSentenceAggregator — the sequencer's internal token→sentence grouper
#
# Emits a sentence only once the NEXT sentence's first token supplies the
# lookahead (no over-grouping), and keeps the three channels token-aligned.
# ---------------------------------------------------------------------------


async def _agg_feed(agg, *tokens):
    """Feed same-text tokens through the aggregator, collecting emitted sentences.

    Each token is used for all three channels. Returns the list of
    (tts, llm, user) tuples emitted across the whole run.
    """
    out = []
    for t in tokens:
        async for s in agg.aggregate(t, t, t):
            out.append((s.tts_text, s.llm_text, s.user_facing_text))
    return out


class TestParallelSentenceAggregator(unittest.IsolatedAsyncioTestCase):
    async def test_no_boundary_yields_nothing(self):
        agg = _ParallelSentenceAggregator()
        self.assertEqual(await _agg_feed(agg, "Hi", " there"), [])

    async def test_terminal_token_alone_does_not_emit(self):
        # A sentence-ending token needs lookahead (the next sentence's first
        # token) before it is confirmed, so "!" alone emits nothing.
        agg = _ParallelSentenceAggregator()
        self.assertEqual(await _agg_feed(agg, "Hi", " there", "!"), [])

    async def test_next_sentence_token_confirms_first_sentence_only(self):
        # The lookahead token (" How") confirms "Hi there!" — but must NOT be
        # folded into it (that was the over-grouping bug that broke progress).
        agg = _ParallelSentenceAggregator()
        out = await _agg_feed(agg, "Hi", " there", "!", " How")
        self.assertEqual([e[0] for e in out], ["Hi there!"])

    async def test_multi_sentence_stream_yields_each_cleanly(self):
        agg = _ParallelSentenceAggregator()
        emitted = await _agg_feed(agg, "Hi", " there", "!", " How", " are", " you", "?")
        # Only the first sentence is confirmed mid-stream; the second waits.
        self.assertEqual([e[0] for e in emitted], ["Hi there!"])
        # The trailing sentence comes out on flush.
        f = await agg.flush()
        self.assertIsNotNone(f)
        self.assertEqual(f.tts_text, " How are you?")

    async def test_numbered_list_marker_stays_with_item(self):
        agg = _ParallelSentenceAggregator()
        out = await _agg_feed(agg, "1", ".", " Take", " a", " walk", ".", "\n", "2", ".", " Read")
        self.assertEqual([e[0] for e in out], ["1. Take a walk."])
        f = await agg.flush()
        self.assertEqual(f.tts_text, "\n2. Read")

    async def test_flush_emits_trailing_partial_sentence(self):
        agg = _ParallelSentenceAggregator()
        await _agg_feed(agg, "Just", " a", " fragment")
        f = await agg.flush()
        self.assertIsNotNone(f)
        self.assertEqual(f.user_facing_text, "Just a fragment")

    async def test_flush_returns_none_when_empty(self):
        self.assertIsNone(await _ParallelSentenceAggregator().flush())

    async def test_flush_returns_none_for_whitespace_only(self):
        agg = _ParallelSentenceAggregator()
        await _agg_feed(agg, "   ")
        self.assertIsNone(await agg.flush())

    async def test_handle_interruption_resets(self):
        agg = _ParallelSentenceAggregator()
        await _agg_feed(agg, "Hi", " there")
        await agg.handle_interruption()
        self.assertIsNone(await agg.flush())
        # Behaves fresh afterwards.
        out = await _agg_feed(agg, "Bye", "!", " Next")
        self.assertEqual([e[0] for e in out], ["Bye!"])

    async def test_channels_stay_token_aligned_under_transform(self):
        # tts_text differs from user-facing/llm (a simulated transform), but
        # because emission is token-aligned (whole tokens only), the three
        # channels correspond to the same sentence span.
        agg = _ParallelSentenceAggregator()
        out = []
        # (tts, llm, user) per token: "$5" is spoken as "five dollars".
        triples = [
            ("five dollars", "$5", "$5"),
            (".", ".", "."),
            (" Thanks", " Thanks", " Thanks"),
        ]
        for tts, llm, user in triples:
            async for s in agg.aggregate(tts, llm, user):
                out.append((s.tts_text, s.llm_text, s.user_facing_text))
        self.assertEqual(out, [("five dollars.", "$5.", "$5.")])

    async def test_coarse_chunk_straddling_boundary_splits_inside_token(self):
        # A coarse chunk carries the tail of one sentence and the head of the
        # next ("Hey" then " there! I'm ..."). The boundary must be sliced
        # inside the chunk so "Hey there!" is emitted whole — not split into a
        # bare "Hey" with " there!" wrongly carried into the next sentence.
        agg = _ParallelSentenceAggregator()
        out = await _agg_feed(agg, "Hey", " there! I'm your friendly assistant, here to")
        self.assertEqual([e[0] for e in out], ["Hey there!"])
        # The remainder (post-boundary head of the chunk) stays buffered.
        f = await agg.flush()
        self.assertIsNotNone(f)
        self.assertEqual(f.tts_text, " I'm your friendly assistant, here to")

    async def test_single_chunk_with_two_boundaries_splits_both(self):
        # One chunk containing two full sentence endings plus the lookahead of a
        # third confirms both completed sentences at once, sliced cleanly.
        agg = _ParallelSentenceAggregator()
        out = await _agg_feed(agg, "One. Two. Three")
        self.assertEqual([e[0] for e in out], ["One.", " Two."])
        f = await agg.flush()
        self.assertIsNotNone(f)
        self.assertEqual(f.tts_text, " Three")

    async def test_straddling_split_keeps_all_three_channels_equal(self):
        # On the identical-channel path the sliced sentence is reported the same
        # in every channel, so downstream user/llm/tts stay in agreement.
        agg = _ParallelSentenceAggregator()
        out = []
        async for s in agg.aggregate("Hi", "Hi", "Hi"):
            out.append(s)
        async for s in agg.aggregate(" there! Next", " there! Next", " there! Next"):
            out.append(s)
        self.assertEqual(len(out), 1)
        self.assertEqual(
            (out[0].tts_text, out[0].llm_text, out[0].user_facing_text),
            ("Hi there!", "Hi there!", "Hi there!"),
        )

    async def test_divergent_channel_straddle_falls_back_to_token_boundary(self):
        # When a transform has diverged the channels, a straddling chunk cannot be
        # split at a shared offset, so emission falls back to the token boundary:
        # the text accumulated before the chunk is emitted whole.
        agg = _ParallelSentenceAggregator()
        out = []
        triples = [
            ("five dollars", "$5", "$5"),
            (" spent! More", " spent! More", " spent! More"),
        ]
        for tts, llm, user in triples:
            async for s in agg.aggregate(tts, llm, user):
                out.append((s.tts_text, s.llm_text, s.user_facing_text))
        self.assertEqual(out, [("five dollars", "$5", "$5")])

    async def test_divergent_cut_does_not_poison_later_sentences(self):
        # After a divergent-channel token-boundary cut whose triggering token
        # straddled a boundary, the inner aggregator has consumed past that boundary
        # while the whole token stays buffered here. Alignment must NOT be falsely
        # restored: a later identical-channel chunk must still be grouped correctly
        # instead of being sliced against a stale buffer (which used to emit a
        # spurious partial-sentence anchor and drop a real sentence).
        agg = _ParallelSentenceAggregator()
        out = []
        # "$5" is spoken as "five dollars" (length-changing transform diverges the
        # channels); " spent! More" then straddles a sentence boundary.
        triples = [
            ("five dollars", "$5", "$5"),
            (" spent! More", " spent! More", " spent! More"),
            (" stuff.", " stuff.", " stuff."),
            (" X", " X", " X"),
        ]
        for tts, llm, user in triples:
            async for s in agg.aggregate(tts, llm, user):
                out.append((s.tts_text, s.llm_text, s.user_facing_text))
        # Token-boundary cuts only — no spurious " spent!" anchor, and " More stuff."
        # is not lost (it rides out with the second emitted unit).
        self.assertEqual(
            [e[0] for e in out],
            ["five dollars", " spent! More stuff."],
        )

    async def test_alignment_recovers_after_divergent_cut(self):
        # Once a divergent run resolves back to identical channels at a token edge,
        # the fast path must re-engage so a later straddling chunk is again sliced
        # inside the token rather than cut coarsely at the token boundary.
        agg = _ParallelSentenceAggregator()
        out = []
        triples = [
            ("five dollars", "$5", "$5"),  # diverge the channels
            (" spent!", " spent!", " spent!"),  # completes the diverged sentence
            (" Buy", " Buy", " Buy"),  # confirms the cut; buffer realigns to " Buy"
            (" more! Now", " more! Now", " more! Now"),  # fast path slices inside token
        ]
        for tts, llm, user in triples:
            async for s in agg.aggregate(tts, llm, user):
                out.append((s.tts_text, s.llm_text, s.user_facing_text))
        self.assertEqual(
            [e[0] for e in out],
            ["five dollars spent!", " Buy more!"],
        )


# ---------------------------------------------------------------------------
# process_word — a garbled word-timestamp event, then a resync
# ---------------------------------------------------------------------------


class TestProcessWordResync(unittest.IsolatedAsyncioTestCase):
    """A word no slot recognises is dropped, and the next good one resyncs.

    Emitting such a word verbatim would put text the LLM never wrote into the
    conversation context and leave the slot stranded at the cursor, so every word
    after it is unrecognised too. Dropping it costs nothing: the text it should
    have covered still reaches the context, carried either by the word that
    resyncs or -- if none does -- by force_complete.
    """

    SENTENCE = "This is how it is supposed to work"

    async def _seq_three_words_in(self):
        seq = _seq()
        await seq.register_spoken(
            _spoken_frame(self.SENTENCE, raw_text=self.SENTENCE),
            "ctx1",
            self.SENTENCE,
            append_to_context=True,
        )
        for word in ("This", "is", "how"):
            seq.process_word(word, pts=10, context_id="ctx1")
        return seq

    @staticmethod
    def _words(frames):
        return [f for f in frames if isinstance(f, TTSTextFrame)]

    async def test_garbled_word_emits_nothing(self):
        seq = await self._seq_three_words_in()
        self.assertEqual(seq.process_word("ity", pts=20, context_id="ctx1"), [])

    async def test_next_word_resyncs_and_carries_the_skipped_text(self):
        seq = await self._seq_three_words_in()
        seq.process_word("ity", pts=20, context_id="ctx1")
        words = self._words(seq.process_word("ís", pts=30, context_id="ctx1"))
        self.assertEqual([f.text for f in words], ["it is"])
        self.assertEqual(words[0].raw_text, "it is")

    async def test_progress_follows_the_resync(self):
        seq = await self._seq_three_words_in()
        seq.process_word("ity", pts=20, context_id="ctx1")
        frames = seq.process_word("ís", pts=30, context_id="ctx1")
        progress = [f for f in frames if isinstance(f, AggregatedTextProgressFrame)]
        self.assertEqual(len(progress), 1)
        self.assertEqual(progress[0].accumulated_text, "This is how it is")
        self.assertEqual(progress[0].remaining_text, " supposed to work")

    async def test_slot_completes_and_leaves_force_complete_nothing_to_do(self):
        seq = await self._seq_three_words_in()
        seq.process_word("ity", pts=20, context_id="ctx1")
        for word in ("ís", "supposed", "to", "work"):
            seq.process_word(word, pts=30, context_id="ctx1")
        self.assertEqual(seq.force_complete("ctx1", last_word_pts=40), [])

    async def test_context_reassembles_the_whole_sentence(self):
        seq = await self._seq_three_words_in()
        frames = []
        for word in ("ity", "ís", "supposed", "to", "work"):
            frames.extend(seq.process_word(word, pts=30, context_id="ctx1"))
        spoken = ["This", "is", "how"] + [f.raw_text for f in self._words(frames)]
        self.assertEqual(" ".join(spoken), self.SENTENCE)

    async def test_word_no_resync_can_place_is_dropped(self):
        seq = await self._seq_three_words_in()
        self.assertEqual(seq.process_word("banana", pts=20, context_id="ctx1"), [])

    async def test_force_complete_recovers_what_no_word_resynced(self):
        seq = await self._seq_three_words_in()
        seq.process_word("banana", pts=20, context_id="ctx1")
        words = self._words(seq.force_complete("ctx1", last_word_pts=30))
        self.assertEqual([f.text for f in words], ["it is supposed to work"])

    async def test_a_word_both_slots_could_take_still_reconstructs_both(self):
        """ "Is" opens the second sentence, but "is" is also still unspoken in the
        first, so the first slot takes it along with the words before it. The word
        after it matches nothing there, which force-completes the first slot and
        hands that word to the second, where looking ahead recovers "Is" too. The
        word boundaries shift; the text of both sentences does not.
        """
        seq = _seq()
        for text in (self.SENTENCE, "Is that clear?"):
            await seq.register_spoken(
                _spoken_frame(text, raw_text=text), "ctx1", text, append_to_context=True
            )
        for word in ("This", "is", "how"):
            seq.process_word(word, pts=10, context_id="ctx1")

        frames = []
        for word in ("Is", "that", "clear?"):
            frames.extend(seq.process_word(word, pts=20, context_id="ctx1"))
        frames.extend(seq.force_complete("ctx1", last_word_pts=30))

        spoken = ["This", "is", "how"] + [f.raw_text for f in self._words(frames)]
        self.assertEqual(" ".join(spoken), f"{self.SENTENCE} Is that clear?")


class TestProcessWordResyncWithMarkup(unittest.IsolatedAsyncioTestCase):
    """Resync in a slot whose TTS text carries synthesis tags and whose LLM text
    carries delimiters of its own."""

    TTS = "Call <spell>4111</spell> when it is ready"
    LLM = "Call <card>4111</card> when it is ready"
    USER_FACING = "Call 4111 when it is ready"

    async def _seq_past_the_tag(self):
        seq = _seq()
        frame = _spoken_frame(self.USER_FACING, raw_text=self.LLM)
        await seq.register_spoken(frame, "ctx1", self.TTS, append_to_context=True)
        for word in ("Call", "4111"):
            seq.process_word(word, pts=10, context_id="ctx1")
        return seq

    async def test_garbled_word_after_the_tag_emits_nothing(self):
        seq = await self._seq_past_the_tag()
        self.assertEqual(seq.process_word("whenx", pts=20, context_id="ctx1"), [])

    async def test_the_closing_delimiter_goes_into_context_with_the_word_it_touches(self):
        seq = _seq()
        frame = _spoken_frame(self.USER_FACING, raw_text=self.LLM)
        await seq.register_spoken(frame, "ctx1", self.TTS, append_to_context=True)
        seq.process_word("Call", pts=10, context_id="ctx1")
        words = [
            f
            for f in seq.process_word("4111", pts=20, context_id="ctx1")
            if isinstance(f, TTSTextFrame)
        ]
        self.assertEqual(words[0].raw_text, "<card>4111</card>")

    async def test_resync_carries_the_skipped_words_into_context(self):
        seq = await self._seq_past_the_tag()
        seq.process_word("whenx", pts=20, context_id="ctx1")
        words = [
            f
            for f in seq.process_word("ís", pts=30, context_id="ctx1")
            if isinstance(f, TTSTextFrame)
        ]
        self.assertEqual([f.text for f in words], ["when it is"])
        self.assertEqual(words[0].raw_text, "when it is")

    async def test_slot_completes_after_the_resync(self):
        seq = await self._seq_past_the_tag()
        seq.process_word("whenx", pts=20, context_id="ctx1")
        seq.process_word("ís", pts=30, context_id="ctx1")
        seq.process_word("ready", pts=40, context_id="ctx1")
        self.assertEqual(seq._slots, [])


class TestForceCompleteWordStream(unittest.IsolatedAsyncioTestCase):
    """What a context ending has to account for: text no word arrived for, which the
    progress view has to reach, and a buffered word no slot ever matched, which is
    dropped where sentence mode would have dropped it on arrival.
    """

    async def _streamed_slot(self, *tokens: str) -> AggregatedFrameSequencer:
        seq = _seq(streaming=True)
        for t in tokens:
            await seq.register_spoken(_spoken_frame(t, raw_text=t), "ctx1", t, True)
        return seq

    async def test_buffered_word_is_dropped_at_context_end(self):
        # "。" is taken by "好" as trailing punctuation, so the slot is already
        # complete when the provider reports the mark on its own, so it is buffered.
        seq = await self._streamed_slot("您好", "。", "谢谢")
        for i, ch in enumerate(["您", "好", "。"]):
            seq.process_word(ch, pts=(i + 1) * 10, context_id="ctx1")
        self.assertEqual([w.word for w in seq._buffered_words], ["。"])

        words = [f for f in seq.force_complete("ctx1", 30) if isinstance(f, TTSTextFrame)]
        self.assertEqual(words, [])
        self.assertEqual(seq._buffered_words, [])

    async def test_buffered_word_for_another_context_is_left_alone(self):
        seq = await self._streamed_slot("您好", "。", "谢谢")
        for i, ch in enumerate(["您", "好", "。"]):
            seq.process_word(ch, pts=(i + 1) * 10, context_id="ctx1")
        seq._buffered_words[0].context_id = "ctx2"
        seq.force_complete("ctx1", 30)
        self.assertEqual([w.word for w in seq._buffered_words], ["。"])

    async def test_forced_tail_reports_progress_to_the_end(self):
        seq = _seq()
        text = "Hello there friend"
        await seq.register_spoken(_spoken_frame(text, raw_text=text), "ctx1", text, True)
        seq.process_word("Hello", pts=10, context_id="ctx1")

        frames = seq.force_complete("ctx1", 20)
        words = [f for f in frames if isinstance(f, TTSTextFrame)]
        progress = [f for f in frames if isinstance(f, AggregatedTextProgressFrame)]
        self.assertEqual([f.text for f in words], ["there friend"])
        self.assertEqual(progress[-1].accumulated_text, text)
        self.assertEqual(progress[-1].remaining_text, "")


class TestMarkdownResponseStaysInSync(unittest.IsolatedAsyncioTestCase):
    """A markdown-heavy LLM response spoken by Cartesia, several sentences queued.

    Cartesia keeps the markdown on each token and appends a period to the last
    token of every line. One misplaced token force-completes its slot, and every
    later word of the turn is then dropped as unrecognised. So every word must
    produce a TTSTextFrame, and the context must receive every sentence in full.
    """

    SENTENCES = [
        "Each menu lists food items under categories such as **ENTREE**, **SIDES**, "
        "and **SELECTIONS**.",
        "Below is a detailed description of the content across the images:\n\n---\n\n"
        "### **General Overview**\n"
        "- **Purpose**: These menus are designed for students, offering meals each day.",
        "- **Structure**: Each day has a designated **ENTREE** (main course).",
    ]

    WORDS = [
        ["Each", "menu", "lists", "food", "items", "under", "categories", "such", "as",
         "**ENTREE**,", "**SIDES**,", "and", "**SELECTIONS**."],
        ["Below", "is", "a", "detailed", "description", "of", "the", "content", "across",
         "the", "images:.", "---.", "###", "**General", "Overview**.", "-", "**Purpose**:",
         "These", "menus", "are", "designed", "for", "students,", "offering", "meals",
         "each", "day."],
        ["-", "**Structure**:", "Each", "day", "has", "a", "designated", "**ENTREE**",
         "(main", "course)."],
    ]  # fmt: skip

    async def test_every_word_is_emitted_and_every_sentence_reaches_the_context(self):
        seq = _seq()
        for text in self.SENTENCES:
            await seq.register_spoken(_spoken_frame(text, raw_text=text), "ctx1", text, True)

        context_spans: list[str] = []
        dropped: list[str] = []
        pts = 0
        for words in self.WORDS:
            for word in words:
                pts += 10
                frames = [
                    f
                    for f in seq.process_word(word, pts=pts, context_id="ctx1")
                    if isinstance(f, TTSTextFrame)
                ]
                if not frames:
                    dropped.append(word)
                context_spans += [f.raw_text for f in frames if f.append_to_context and f.raw_text]

        self.assertEqual(dropped, [])
        self.assertEqual(
            " ".join(" ".join(context_spans).split()),
            " ".join(" ".join(self.SENTENCES).split()),
        )


class TestUnmatchedSymbolDoesNotDesyncTheTurn(unittest.IsolatedAsyncioTestCase):
    """A swapped symbol followed by more symbol tokens, across two queued sentences.

    ElevenLabs reports ``→`` as ``-``. If the cursor steps past the symbol tokens
    after it, the next one is rejected, the slot is force-completed, and the
    following words are dropped as unrecognised.
    """

    SENTENCES = [
        "Step one →\n\n### **Step two**\nDone.",
        "Then we finish.",
    ]

    WORDS = [
        ["Step", "one", "-", "###", "**Step", "two**", "Done."],
        ["Then", "we", "finish."],
    ]

    async def test_every_word_is_emitted_and_every_sentence_reaches_the_context(self):
        seq = _seq()
        for text in self.SENTENCES:
            await seq.register_spoken(_spoken_frame(text, raw_text=text), "ctx1", text, True)

        context_spans: list[str] = []
        dropped: list[str] = []
        pts = 0
        for words in self.WORDS:
            for word in words:
                pts += 10
                frames = [
                    f
                    for f in seq.process_word(word, pts=pts, context_id="ctx1")
                    if isinstance(f, TTSTextFrame)
                ]
                if not frames:
                    dropped.append(word)
                context_spans += [f.raw_text for f in frames if f.append_to_context and f.raw_text]

        self.assertEqual(dropped, [])
        self.assertEqual(
            " ".join(" ".join(context_spans).split()),
            " ".join(" ".join(self.SENTENCES).split()),
        )


if __name__ == "__main__":
    unittest.main()
