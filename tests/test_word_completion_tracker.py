#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

import re
import unittest

from pipecat.utils.context.word_completion_tracker import WordCompletionTracker
from pipecat.utils.text.alnum_utils import alnum_only


class TestWordCompletionTrackerBasic(unittest.TestCase):
    def test_not_complete_before_any_words(self):
        tracker = WordCompletionTracker("Hello world")
        self.assertFalse(tracker.is_complete)

    def test_complete_after_all_words(self):
        tracker = WordCompletionTracker("Hello world")
        tracker.add_word_and_check_complete("Hello")
        self.assertFalse(tracker.is_complete)
        tracker.add_word_and_check_complete("world")
        self.assertTrue(tracker.is_complete)

    def test_add_word_and_check_complete_return_value(self):
        """add_word_and_check_complete returns True exactly when the tracker becomes complete."""
        tracker = WordCompletionTracker("Hi there")
        self.assertFalse(tracker.add_word_and_check_complete("Hi"))
        self.assertTrue(tracker.add_word_and_check_complete("there"))

    def test_single_word(self):
        tracker = WordCompletionTracker("Hello")
        self.assertTrue(tracker.add_word_and_check_complete("Hello"))

    def test_complete_stays_true_after_extra_words(self):
        """Extra words after completion force-complete (no-op remaining) and stay complete."""
        tracker = WordCompletionTracker("Hi")
        tracker.add_word_and_check_complete("Hi")
        result = tracker.add_word_and_check_complete("extra")
        self.assertTrue(result)
        self.assertTrue(tracker.is_complete)

    def test_late_word_after_completion_does_not_overflow_to_next_slot(self):
        """A duplicate or late word-timestamp event arriving once the frame's TTS
        text is fully consumed must be dropped outright.

        Routing it as overflow instead would hand it to the next slot, duplicating
        the word into the following sentence's transcript. The return value alone
        does not distinguish the two paths -- both report complete -- so the
        overflow and frame-word outputs are what pin this.
        """
        tracker = WordCompletionTracker("Hello world")
        tracker.add_word_and_check_complete("Hello")
        tracker.add_word_and_check_complete("world")

        self.assertTrue(tracker.add_word_and_check_complete("extra"))
        self.assertIsNone(tracker.get_overflow_word(), "late word must not leak to the next slot")
        self.assertIsNone(tracker.get_word_for_frame())


class TestWordCompletionTrackerNormalization(unittest.TestCase):
    def test_punctuation_ignored_in_expected(self):
        """Punctuation in the source text is stripped before comparison.

        Also asserts each word actually belonged and was consumed normally
        (rather than the second word silently force-completing the tracker) --
        force-complete also leaves ``is_complete`` True, so it alone would not
        catch a regression here.
        """
        tracker = WordCompletionTracker("Hello, world!")
        self.assertTrue(tracker.word_belongs_here("Hello"))
        tracker.add_word_and_check_complete("Hello")
        self.assertEqual(tracker.get_word_for_frame(), "Hello")
        self.assertTrue(tracker.word_belongs_here("world"))
        tracker.add_word_and_check_complete("world")
        self.assertEqual(tracker.get_word_for_frame(), "world")
        self.assertTrue(tracker.is_complete)

    def test_word_after_unrepeated_comma_belongs_and_is_consumed(self):
        """A word immediately following punctuation the TTS provider didn't
        repeat as its own token (e.g. Inworld reporting "Yeah" then "I" for
        "Yeah, I can do that.") must be recognised and consumed normally, not
        dropped via force-complete.
        """
        tracker = WordCompletionTracker("Yeah, I can do that.")
        for word in ("Yeah", "I", "can", "do"):
            self.assertTrue(tracker.word_belongs_here(word), f"'{word}' should belong here")
            self.assertFalse(tracker.add_word_and_check_complete(word))
            self.assertEqual(tracker.get_word_for_frame(), word)
        self.assertTrue(tracker.word_belongs_here("that"))
        self.assertTrue(tracker.add_word_and_check_complete("that"))
        self.assertEqual(tracker.get_word_for_frame(), "that")
        self.assertTrue(tracker.is_complete)

    def test_repeated_mark_is_kept_without_an_llm_text(self):
        """The mark is this frame's text when no span is recorded to carry it.

        A provider may report the comma of "Yeah," with the *following* word
        instead. With an ``llm_text`` that repeat is trimmed, because the span
        attributed to "Yeah" already ends in it. Without one nothing records
        spans, and the frame word is the provider's own token -- which never
        carried the comma -- so trimming here would delete it outright.
        """
        tracker = WordCompletionTracker("Yeah, I can")
        words = []
        for word in ("Yeah", ", I", " can"):
            tracker.add_word_and_check_complete(word)
            words.append(tracker.get_word_for_frame())
        self.assertEqual(words, ["Yeah", ", I", "can"])

    def test_repeated_mark_is_trimmed_with_an_llm_text(self):
        """The same stream, where the recorded span does carry the mark."""
        text = "Yeah, I can"
        tracker = WordCompletionTracker(text, llm_text=text, user_facing_text=text)
        spans = []
        for word in ("Yeah", ", I", " can"):
            tracker.add_word_and_check_complete(word)
            spans.append(tracker.get_llm_consumed())
        self.assertEqual(spans, ["Yeah,", "I", "can"], "the comma is recorded once")

    def test_punctuation_ignored_in_words(self):
        """Punctuation attached to TTS word tokens is also stripped."""
        tracker = WordCompletionTracker("Hello world")
        tracker.add_word_and_check_complete("Hello,")
        tracker.add_word_and_check_complete("world!")
        self.assertTrue(tracker.is_complete)

    def test_case_insensitive(self):
        tracker = WordCompletionTracker("HELLO WORLD")
        tracker.add_word_and_check_complete("hello")
        tracker.add_word_and_check_complete("world")
        self.assertTrue(tracker.is_complete)

    def test_spaces_ignored(self):
        """Spaces in expected or received text do not count towards char totals."""
        tracker = WordCompletionTracker("a b c")
        # Normalized expected: "abc" (3 chars)
        tracker.add_word_and_check_complete("a")
        tracker.add_word_and_check_complete("b")
        self.assertFalse(tracker.is_complete)
        tracker.add_word_and_check_complete("c")
        self.assertTrue(tracker.is_complete)

    def test_numbers_kept(self):
        """Digits are treated as regular alphanumeric characters."""
        tracker = WordCompletionTracker("Room 42")
        tracker.add_word_and_check_complete("Room")
        self.assertFalse(tracker.is_complete)
        tracker.add_word_and_check_complete("42")
        self.assertTrue(tracker.is_complete)

    def test_mixed_punctuation_and_numbers(self):
        tracker = WordCompletionTracker("It costs $9.99!")
        # Normalized expected: "itcosts999"
        tracker.add_word_and_check_complete("It")
        tracker.add_word_and_check_complete("costs")
        self.assertFalse(tracker.is_complete)
        tracker.add_word_and_check_complete("$9.99!")
        self.assertTrue(tracker.is_complete)

    def test_special_characters_only_in_expected(self):
        """If the expected text normalizes to empty, the tracker is immediately complete."""
        tracker = WordCompletionTracker("...")
        self.assertTrue(tracker.is_complete)

    def test_emoji_only_expected_accepts_emoji_word_without_warning(self):
        """Emoji-only frame is already complete (normalizes to ''), but a TTS word event
        for the emoji must still be accepted gracefully and return True without a warning."""
        tracker = WordCompletionTracker("😊")
        self.assertTrue(tracker.is_complete)
        result = tracker.add_word_and_check_complete("😊")
        self.assertTrue(result)
        self.assertTrue(tracker.is_complete)

    def test_special_characters_only_in_word(self):
        """A word token that normalizes to empty and is absent from the expected text
        triggers force-complete; one that is present in the expected text is consumed
        normally and contributes nothing to the alnum count."""
        # "---" is not in "hello" → force-complete
        tracker = WordCompletionTracker("hello")
        tracker.add_word_and_check_complete("---")
        self.assertTrue(tracker.is_complete)
        self.assertEqual(tracker.get_overflow_word(), "---")

        # "..." IS in "hello..." so it belongs here and contributes 0 alnum chars
        tracker2 = WordCompletionTracker("hello...")
        tracker2.add_word_and_check_complete("...")  # belongs, but no alnum chars → incomplete
        self.assertFalse(tracker2.is_complete)
        tracker2.add_word_and_check_complete("hello")
        self.assertTrue(tracker2.is_complete)

    def test_ssml_tags_stripped_in_word(self):
        """SSML tags like <spell>...</spell> in TTS word tokens are stripped before comparison."""
        tracker = WordCompletionTracker("1234-5678")
        # Cartesia returns something like "<spell>1234-5678</spell>" as a word token
        self.assertTrue(tracker.add_word_and_check_complete("<spell>1234-5678</spell>"))

    def test_ssml_tags_do_not_inflate_char_count(self):
        """Tag names must not count as alphanumeric chars, preventing premature completion."""
        tracker = WordCompletionTracker("ab")
        # Without tag stripping "spell" (5 chars) would push received count over threshold.
        tracker.add_word_and_check_complete("<spell>a</spell>")
        self.assertFalse(tracker.is_complete)
        tracker.add_word_and_check_complete("b")
        self.assertTrue(tracker.is_complete)

    def test_ssml_tags_in_expected_text(self):
        """Tags in the expected text are also stripped."""
        tracker = WordCompletionTracker("<speak>hello</speak>")
        self.assertTrue(tracker.add_word_and_check_complete("hello"))

    def test_curly_apostrophe_in_llm_text_matches_straight_apostrophe_in_tts_word(self):
        """LLM curly apostrophe must still match when the TTS reports a straight one."""
        llm = "you’re welcome"  # U+2019 RIGHT SINGLE QUOTATION MARK
        tracker = WordCompletionTracker(llm, llm_text=llm)
        self.assertTrue(tracker.word_belongs_here("you're"))  # ASCII apostrophe
        tracker.add_word_and_check_complete("you're")
        # The frame word is the token the provider reported; the LLM span keeps the
        # original typography, which is what reaches the conversation context.
        self.assertEqual(tracker.get_word_for_frame(), "you're")
        self.assertEqual(tracker.get_llm_consumed(), "you’re")
        tracker.add_word_and_check_complete("welcome")
        self.assertTrue(tracker.is_complete)

    def test_curly_apostrophe_in_tts_word_matches_straight_apostrophe_in_llm_text(self):
        """LLM straight apostrophe must still match when the TTS reports a curly one."""
        llm = "you're welcome"  # ASCII apostrophe
        tracker = WordCompletionTracker(llm, llm_text=llm)
        self.assertTrue(tracker.word_belongs_here("you’re"))  # U+2019
        tracker.add_word_and_check_complete("you’re")
        self.assertEqual(tracker.get_word_for_frame(), "you’re")
        self.assertEqual(tracker.get_llm_consumed(), "you're")
        tracker.add_word_and_check_complete("welcome")
        self.assertTrue(tracker.is_complete)

    def test_typographic_mismatch_does_not_collapse_the_rest_of_the_sentence(self):
        """A normalized apostrophe must not force-complete the slot mid-sentence."""
        text = "I don’t think so"
        tracker = WordCompletionTracker(text, user_facing_text=text)
        for word in ["I", "don't", "think"]:
            self.assertFalse(tracker.add_word_and_check_complete(word))
        self.assertTrue(tracker.add_word_and_check_complete("so"))
        self.assertEqual(tracker.get_word_for_frame(), "so")

    def test_en_dash_reported_as_hyphen(self):
        """A provider reporting an ASCII hyphen matches an en dash in the source."""
        text = "the 2020–2021 report"
        tracker = WordCompletionTracker(text, user_facing_text=text)
        tracker.add_word_and_check_complete("the")
        self.assertTrue(tracker.word_belongs_here("2020-2021"))


class TestWordCompletionTrackerReset(unittest.TestCase):
    def test_reset_clears_progress(self):
        tracker = WordCompletionTracker("Hello world")
        tracker.add_word_and_check_complete("Hello")
        tracker.add_word_and_check_complete("world")
        self.assertTrue(tracker.is_complete)
        tracker.reset()
        self.assertFalse(tracker.is_complete)

    def test_reset_allows_reuse(self):
        tracker = WordCompletionTracker("Hello world")
        tracker.add_word_and_check_complete("Hello")
        tracker.add_word_and_check_complete("world")
        tracker.reset()
        tracker.add_word_and_check_complete("Hello")
        self.assertFalse(tracker.is_complete)
        tracker.add_word_and_check_complete("world")
        self.assertTrue(tracker.is_complete)

    def test_reset_preserves_expected_text(self):
        """reset() only clears received chars; the expected text is unchanged."""
        tracker = WordCompletionTracker("Hi")
        tracker.add_word_and_check_complete("Hi")
        tracker.reset()
        # Re-adding the same word should complete again
        self.assertTrue(tracker.add_word_and_check_complete("Hi"))

    def test_reset_clears_raw_pos_cursor(self):
        """reset() resets the llm_text cursor so raw_consumed is correct after replay."""
        raw = "<card>4111</card>"
        tracker = WordCompletionTracker("4111", llm_text=raw)
        self.assertTrue(tracker.add_word_and_check_complete("4111"))
        self.assertEqual(tracker.get_llm_consumed(), "<card>4111</card>")
        tracker.reset()
        # Cursor restarts from position 0 after reset.
        self.assertTrue(tracker.add_word_and_check_complete("4111"))
        self.assertEqual(tracker.get_llm_consumed(), "<card>4111</card>")

    def test_reset_clears_expected_raw_pos_cursor(self):
        """reset() resets the expected_raw cursor so force-complete uses full text again."""
        tracker = WordCompletionTracker("number is")
        tracker.add_word_and_check_complete("number")
        # Partially advanced: remaining = " is"
        tracker.add_word_and_check_complete("4111")  # force-complete
        self.assertEqual(tracker.get_word_for_frame(), "is")

        tracker.reset()
        # After reset the cursor is back at 0, so force-complete sees the full text.
        tracker.add_word_and_check_complete("4111")
        self.assertEqual(tracker.get_word_for_frame(), "number is")


class TestWordCompletionTrackerEdgeCases(unittest.TestCase):
    def test_empty_expected_text(self):
        """An empty expected string is complete from the start."""
        tracker = WordCompletionTracker("")
        self.assertTrue(tracker.is_complete)

    def test_empty_word_adds_nothing(self):
        tracker = WordCompletionTracker("hello")
        tracker.add_word_and_check_complete("")
        self.assertFalse(tracker.is_complete)

    def test_partial_word_completion(self):
        """Chars accumulate; completion happens mid-add_word_and_check_complete if count is reached."""
        tracker = WordCompletionTracker("ab")
        # "ab" normalizes to 2 chars; one word covering both at once
        self.assertTrue(tracker.add_word_and_check_complete("ab"))

    def test_word_with_extra_chars_completes(self):
        """A single verbose token can satisfy a longer expected text."""
        tracker = WordCompletionTracker("Hi")
        self.assertTrue(tracker.add_word_and_check_complete("Hieveryone"))


class TestWordCompletionTrackerRealisticSentences(unittest.TestCase):
    # Sentence as it would appear in an AggregatedTextFrame from the LLM.
    SENTENCE = "You're welcome! If you have any more questions or need further examples, feel free to ask. Have a great day! 😊"

    # Words as a TTS word-timestamp service typically returns them:
    # punctuation attached to the adjacent word, emoji absent (unspeakable).
    TTS_WORDS = [
        "You're",
        "welcome!",
        "If",
        "you",
        "have",
        "any",
        "more",
        "questions",
        "or",
        "need",
        "further",
        "examples,",
        "feel",
        "free",
        "to",
        "ask.",
        "Have",
        "a",
        "great",
        "day!",
    ]

    def test_completes_after_all_tts_words(self):
        """Feeding every TTS word in order must complete the tracker."""
        tracker = WordCompletionTracker(self.SENTENCE)
        results = [tracker.add_word_and_check_complete(w) for w in self.TTS_WORDS]
        self.assertTrue(results[-1], "tracker should be complete after the last word")

    def test_not_complete_before_last_word(self):
        """Tracker must not report complete before the final word is added."""
        tracker = WordCompletionTracker(self.SENTENCE)
        for word in self.TTS_WORDS[:-1]:
            self.assertFalse(tracker.is_complete, f"should not be complete after '{word}'")

    def test_last_word_triggers_completion(self):
        """Only the last add_word_and_check_complete call should return True."""
        tracker = WordCompletionTracker(self.SENTENCE)
        intermediate = [tracker.add_word_and_check_complete(w) for w in self.TTS_WORDS[:-1]]
        self.assertFalse(any(intermediate))
        self.assertTrue(tracker.add_word_and_check_complete(self.TTS_WORDS[-1]))

    def test_emoji_in_expected_does_not_block_completion(self):
        """The 😊 at the end normalizes to '' so it adds no required chars."""
        tracker = WordCompletionTracker(self.SENTENCE)
        for word in self.TTS_WORDS:
            tracker.add_word_and_check_complete(word)
        self.assertTrue(tracker.is_complete)

    def test_chunked_delivery_two_words_per_call(self):
        """Some TTS providers return multiple words in one timestamp event."""
        tracker = WordCompletionTracker(self.SENTENCE)
        pairs = [
            self.TTS_WORDS[i] + " " + self.TTS_WORDS[i + 1]
            for i in range(0, len(self.TTS_WORDS) - 1, 2)
        ]
        # If word count is odd the last word is left alone.
        if len(self.TTS_WORDS) % 2:
            pairs.append(self.TTS_WORDS[-1])
        for chunk in pairs:
            tracker.add_word_and_check_complete(chunk)
        self.assertTrue(tracker.is_complete)

    def test_reset_and_replay(self):
        """After reset the same tracker can complete the same sentence again."""
        tracker = WordCompletionTracker(self.SENTENCE)
        for word in self.TTS_WORDS:
            tracker.add_word_and_check_complete(word)
        self.assertTrue(tracker.is_complete)

        tracker.reset()
        self.assertFalse(tracker.is_complete)

        for word in self.TTS_WORDS:
            tracker.add_word_and_check_complete(word)
        self.assertTrue(tracker.is_complete)

    def test_mid_sentence_is_not_complete(self):
        """Spot-check several points through the sentence."""
        tracker = WordCompletionTracker(self.SENTENCE)
        checkpoints = {4, 9, 14}  # after 5th, 10th, 15th word (0-indexed)
        for i, word in enumerate(self.TTS_WORDS[:-1]):
            tracker.add_word_and_check_complete(word)
            if i in checkpoints:
                self.assertFalse(
                    tracker.is_complete,
                    f"should not be complete after {i + 1} words",
                )

    def test_short_sentence_word_by_word(self):
        """Smaller realistic sentence: each word added individually."""
        sentence = "Of course! Here's a simple Python example."
        words = ["Of", "course!", "Here's", "a", "simple", "Python", "example."]
        tracker = WordCompletionTracker(sentence)
        for word in words[:-1]:
            self.assertFalse(tracker.add_word_and_check_complete(word))
        self.assertTrue(tracker.add_word_and_check_complete(words[-1]))

    def test_sentence_with_numbers(self):
        """Numbers are alphanumeric and must be counted in both directions."""
        sentence = "There are 3 options available for you."
        words = ["There", "are", "3", "options", "available", "for", "you."]
        tracker = WordCompletionTracker(sentence)
        for word in words[:-1]:
            self.assertFalse(tracker.add_word_and_check_complete(word))
        self.assertTrue(tracker.add_word_and_check_complete(words[-1]))

    def test_credit_card_sentence_with_raw_consumed(self):
        """Test that get_raw_consumed returns 'code:' after completing the sentence and all words."""
        sentence = "Here is a sample credit card number and a simple Python code:"
        words = [
            "Here",
            "is",
            "a",
            "sample",
            "credit",
            "card",
            "number",
            "and",
            "a",
            "simple",
            "Python",
            "code:",
        ]

        # Provide llm_text parameter so get_llm_consumed() works
        tracker = WordCompletionTracker(sentence, llm_text=sentence)

        # Add all words except the last one
        for word in words[:-1]:
            result = tracker.add_word_and_check_complete(word)
            self.assertFalse(result, f"Should not be complete after adding '{word}'")

        # Add the final word - should complete the tracker
        result = tracker.add_word_and_check_complete(words[-1])
        self.assertTrue(result, "Should be complete after adding the last word")
        self.assertTrue(tracker.is_complete)

        # get_raw_consumed should return "code:" for the last word
        self.assertEqual(tracker.get_llm_consumed(), "code:")

    def test_maori_culture_sentence(self):
        """Test completion with Māori culture sentence - last word should be 'culture.'"""
        sentence = (
            "The indigenous Māori people are a significant part of the population and culture."
        )
        words = [
            "The",
            "indigenous",
            "Māori",
            "people",
            "are",
            "a",
            "significant",
            "part",
            "of",
            "the",
            "population",
            "and",
            "culture.",
        ]
        tracker = WordCompletionTracker(sentence, llm_text=sentence)

        # Add all words except the last one - should not complete
        for word in words[:-1]:
            result = tracker.add_word_and_check_complete(word)
            self.assertFalse(result, f"Should not be complete after adding '{word}'")

        # Add the final word "culture." - should complete the tracker
        result = tracker.add_word_and_check_complete(words[-1])
        self.assertTrue(result, "Should be complete after adding 'culture.'")
        self.assertTrue(tracker.is_complete)

        # get_raw_consumed should return "culture." for the last word
        self.assertEqual(tracker.get_word_for_frame(), "culture.")
        self.assertEqual(tracker.get_llm_consumed(), "culture.")

    def test_geography_sentence_frame_word_and_raw_consumed_validation(self):
        """Test geography sentence word by word, validating _frame_word and _raw_consumed match expected values.

        Sentence: 'Here are some key facts: **Geography:** - It consists mainly of two large islands:
        the North Island and the South Island, as well as many smaller islands.'

        This test validates that the received word, _frame_word, and _raw_consumed are exactly
        what we expect for each word addition, especially in special cases with punctuation.
        """
        sentence = "Here are some key facts: **Geography:** - It consists mainly of two large islands: the North Island and the South Island, as well as many smaller islands."
        llm_text = f"<geography>{sentence}</geography>"

        words = [
            "Here",
            "are",
            "some",
            "key",
            "facts:",
            "**Geography:**",
            "-",
            "It",
            "consists",
            "mainly",
            "of",
            "two",
            "large",
            "islands:",
            "the",
            "North",
            "Island",
            "and",
            "the",
            "South",
            "Island,",
            "as",
            "well",
            "as",
            "many",
            "smaller",
            "islands.",
        ]

        # Expected _frame_word for each word (should match the input word exactly)
        expected_frame_words = [
            "Here",
            "are",
            "some",
            "key",
            "facts:",
            "**Geography:**",
            "-",
            "It",
            "consists",
            "mainly",
            "of",
            "two",
            "large",
            "islands:",
            "the",
            "North",
            "Island",
            "and",
            "the",
            "South",
            "Island,",
            "as",
            "well",
            "as",
            "many",
            "smaller",
            "islands.",
        ]

        # Expected _llm_consumed for each word (spans from llm_text)
        expected_raw_consumed = [
            "<geography>Here",
            "are",
            "some",
            "key",
            "facts:",
            "**Geography:**",
            "-",
            "It",
            "consists",
            "mainly",
            "of",
            "two",
            "large",
            "islands:",
            "the",
            "North",
            "Island",
            "and",
            "the",
            "South",
            "Island,",
            "as",
            "well",
            "as",
            "many",
            "smaller",
            "islands.</geography>",
        ]

        tracker = WordCompletionTracker(sentence, llm_text=llm_text)

        for i, word in enumerate(words):
            is_complete = tracker.add_word_and_check_complete(word)

            # Test 1: Validate _frame_word matches expected
            actual_frame_word = tracker.get_word_for_frame()
            expected_frame_word = expected_frame_words[i]
            self.assertEqual(
                actual_frame_word,
                expected_frame_word,
                f"Word {i + 1} '{word}': expected _frame_word '{expected_frame_word}', got '{actual_frame_word}'",
            )

            # Test 2: Validate _raw_consumed matches expected
            actual_raw_consumed = tracker.get_llm_consumed()
            expected_raw = expected_raw_consumed[i]
            self.assertEqual(
                actual_raw_consumed,
                expected_raw,
                f"Word {i + 1} '{word}': expected _raw_consumed '{expected_raw}', got '{actual_raw_consumed}'",
            )

            # Test 3: Validate completion status
            if i == len(words) - 1:
                self.assertTrue(is_complete, f"Should be complete after final word '{word}'")
            else:
                self.assertFalse(
                    is_complete, f"Should not be complete after word '{word}' (position {i + 1})"
                )

        # Test special punctuation cases individually
        special_cases = [
            ("**Geography:**", "**Geography:**"),
            ("facts:", "facts:"),
            ("islands:", "islands:"),
            ("Island,", "Island,"),
            ("islands.", "islands."),
        ]

        for word, expected_frame in special_cases:
            tracker_special = WordCompletionTracker(word, llm_text=f"<test>{word}</test>")
            self.assertTrue(
                tracker_special.add_word_and_check_complete(word),
                f"Special case '{word}': should complete on its only/last word",
            )

            actual_frame = tracker_special.get_word_for_frame()
            self.assertEqual(
                actual_frame,
                expected_frame,
                f"Special case '{word}': expected _frame_word '{expected_frame}', got '{actual_frame}'",
            )

            actual_raw = tracker_special.get_llm_consumed()
            expected_raw_special = f"<test>{word}</test>"
            self.assertEqual(
                actual_raw,
                expected_raw_special,
                f"Special case '{word}': expected _raw_consumed '{expected_raw_special}', got '{actual_raw}'",
            )


class TestWordCompletionTrackerWordBelongsHere(unittest.TestCase):
    def test_belongs_when_word_is_prefix_of_remaining(self):
        """word_belongs_here returns True when word alnum chars match the start of remaining."""
        tracker = WordCompletionTracker("4111 1111 1111 1111")
        self.assertTrue(tracker.word_belongs_here("4111"))

    def test_does_not_belong_when_word_mismatches_remaining(self):
        """word_belongs_here returns False when the word is clearly from a different slot."""
        tracker = WordCompletionTracker("number is")
        # '4' does not match 'n' (start of "numberis")
        self.assertFalse(tracker.word_belongs_here("4111"))

    def test_punctuation_present_in_expected_belongs(self):
        """Punctuation that appears in the remaining expected text belongs here."""
        tracker = WordCompletionTracker("hello, world")
        tracker.add_word_and_check_complete("hello")
        # remaining expected = ", world" — comma is present, so it belongs
        self.assertTrue(tracker.word_belongs_here(","))

    def test_punctuation_absent_from_expected_does_not_belong(self):
        """Punctuation absent from the remaining expected text does not belong here."""
        tracker = WordCompletionTracker("hello")
        # "..." and "," are not in "hello", so they don't belong
        self.assertFalse(tracker.word_belongs_here("..."))
        self.assertFalse(tracker.word_belongs_here(","))

    def test_empty_word_always_belongs(self):
        """An empty word token always belongs (empty string is a substring of any text)."""
        tracker = WordCompletionTracker("hello")
        self.assertTrue(tracker.word_belongs_here(""))

    def test_emoji_in_expected_belongs(self):
        """An emoji present in the remaining expected text belongs to this frame."""
        tracker = WordCompletionTracker("Hello 😊")
        tracker.add_word_and_check_complete("Hello")
        self.assertTrue(tracker.word_belongs_here("😊"))

    def test_emoji_absent_from_expected_does_not_belong(self):
        """An emoji not in the remaining expected text is routed to the next frame."""
        tracker = WordCompletionTracker("Hello world")
        tracker.add_word_and_check_complete("Hello")
        # 😊 is not in "Hello world", so it doesn't belong here
        self.assertFalse(tracker.word_belongs_here("😊"))

    def test_belongs_when_partial_prefix_matches(self):
        """Partial token (fewer chars than remaining) still passes if it is a prefix."""
        tracker = WordCompletionTracker("hello world")
        # remaining = "helloworld", word = "hel" — prefix matches
        self.assertTrue(tracker.word_belongs_here("hel"))

    def test_does_not_belong_when_no_remaining(self):
        """word_belongs_here returns False when the tracker is already complete."""
        tracker = WordCompletionTracker("hi")
        tracker.add_word_and_check_complete("hi")
        self.assertFalse(tracker.word_belongs_here("extra"))

    def test_belongs_advances_correctly_after_partial_consumption(self):
        """Remaining expected text shifts as words are consumed."""
        tracker = WordCompletionTracker("hello world")
        tracker.add_word_and_check_complete("hello")
        # remaining is now "world"
        self.assertTrue(tracker.word_belongs_here("world"))
        self.assertFalse(tracker.word_belongs_here("hello"))


class TestWordCompletionTrackerOverflow(unittest.TestCase):
    """Words that span the boundary of two AggregatedTextFrames."""

    def test_word_straddles_frame_boundary(self):
        """A word token that spans two frames splits at the alnum boundary."""
        tracker = WordCompletionTracker("hello")
        result = tracker.add_word_and_check_complete("helloworld")
        self.assertTrue(result)
        self.assertEqual(tracker.get_word_for_frame(), "hello")
        self.assertEqual(tracker.get_overflow_word(), "world")

    def test_no_overflow_when_word_fits_exactly(self):
        """A word that exactly fills remaining slots produces no overflow."""
        tracker = WordCompletionTracker("hello")
        self.assertTrue(tracker.add_word_and_check_complete("hello"))
        self.assertIsNone(tracker.get_overflow_word())
        self.assertEqual(tracker.get_word_for_frame(), "hello")

    def test_overflow_split_preserves_non_alnum_suffix(self):
        """The raw overflow word retains non-alnum chars after the split point."""
        tracker = WordCompletionTracker("1111")
        # "1111And" — 4 alnum chars for this frame, "And" as raw overflow
        result = tracker.add_word_and_check_complete("1111And")
        self.assertTrue(result)
        self.assertEqual(tracker.get_word_for_frame(), "1111")
        self.assertEqual(tracker.get_overflow_word(), "And")

    def test_overflow_with_digits_splits_at_correct_position(self):
        """Split position is computed by alnum count, not byte offset."""
        tracker = WordCompletionTracker("4111")  # 4 alnum chars
        self.assertTrue(tracker.add_word_and_check_complete("41111111"))
        self.assertEqual(tracker.get_word_for_frame(), "4111")
        self.assertEqual(tracker.get_overflow_word(), "1111")

    def test_overflow_flows_into_next_tracker(self):
        """Overflow word fed into the next tracker completes it correctly."""
        tracker1 = WordCompletionTracker("hello")
        tracker2 = WordCompletionTracker("world")

        self.assertTrue(tracker1.add_word_and_check_complete("helloworld"))
        overflow = tracker1.get_overflow_word()
        self.assertEqual(overflow, "world")

        result = tracker2.add_word_and_check_complete(overflow)
        self.assertTrue(result)
        self.assertEqual(tracker2.get_word_for_frame(), "world")
        self.assertIsNone(tracker2.get_overflow_word())

    def test_overflow_with_digits_flows_into_next_tracker(self):
        """Realistic card-number overflow: last token spans two frame slots."""
        tracker1 = WordCompletionTracker("4111 1111 1111 1111")
        tracker2 = WordCompletionTracker("And your")

        for word in ["4111", "1111", "1111"]:
            tracker1.add_word_and_check_complete(word)

        # "1111And" straddles the frame boundary
        result = tracker1.add_word_and_check_complete("1111And")
        self.assertTrue(result)
        self.assertEqual(tracker1.get_word_for_frame(), "1111")
        self.assertEqual(tracker1.get_overflow_word(), "And")

        # Feed overflow into tracker2
        result = tracker2.add_word_and_check_complete(tracker1.get_overflow_word())
        self.assertFalse(result)
        self.assertEqual(tracker2.get_word_for_frame(), "And")

        result = tracker2.add_word_and_check_complete("your")
        self.assertTrue(result)

    def test_no_overflow_state_on_normal_word(self):
        """After a normal (non-straddling) word, overflow getters return None."""
        tracker = WordCompletionTracker("hello world")
        tracker.add_word_and_check_complete("hello")
        self.assertIsNone(tracker.get_overflow_word())


class TestWordCompletionTrackerMissingWord(unittest.TestCase):
    """Force-complete: TTS provider drops a word-timestamp event."""

    def test_force_complete_when_word_does_not_belong(self):
        """When word doesn't belong, the slot is force-completed and word becomes overflow."""
        tracker = WordCompletionTracker("number is")
        result = tracker.add_word_and_check_complete("4111")
        self.assertTrue(result)
        self.assertEqual(tracker.get_overflow_word(), "4111")

    def test_force_complete_frame_word_is_full_remaining_expected(self):
        """Force-complete with no prior progress: frame_word is the entire expected text."""
        tracker = WordCompletionTracker("number is")
        self.assertTrue(tracker.add_word_and_check_complete("4111"))
        self.assertEqual(tracker.get_word_for_frame(), "number is")

    def test_force_complete_frame_word_is_partial_remaining_expected(self):
        """Force-complete after partial progress: frame_word is only the unspoken suffix."""
        tracker = WordCompletionTracker("number is")
        tracker.add_word_and_check_complete("number")  # consumes "number" (6 chars)
        # Now remaining = " is"; "4111" doesn't belong
        result = tracker.add_word_and_check_complete("4111")
        self.assertTrue(result)
        self.assertEqual(tracker.get_word_for_frame(), "is")
        self.assertEqual(tracker.get_overflow_word(), "4111")

    def test_force_complete_overflow_routes_to_next_tracker(self):
        """Overflow from a force-completed slot feeds the next tracker correctly."""
        tracker1 = WordCompletionTracker("number is")
        tracker2 = WordCompletionTracker("4111 1111")

        # force-completes tracker1
        self.assertTrue(tracker1.add_word_and_check_complete("4111"))
        overflow = tracker1.get_overflow_word()
        self.assertEqual(overflow, "4111")

        self.assertFalse(tracker2.add_word_and_check_complete(overflow))
        self.assertTrue(tracker2.add_word_and_check_complete("1111"))

    def test_force_complete_after_several_normal_words(self):
        """Partial consumption followed by a mismatched word force-completes correctly."""
        tracker = WordCompletionTracker("Your credit card number is")
        for word in ["Your", "credit", "card"]:
            tracker.add_word_and_check_complete(word)
        # "4111" doesn't belong (remaining starts with "number...")
        result = tracker.add_word_and_check_complete("4111")
        self.assertTrue(result)
        # frame_word should be the unspoken suffix including leading space
        self.assertEqual(tracker.get_word_for_frame(), "number is")
        self.assertEqual(tracker.get_overflow_word(), "4111")

    def test_force_complete_marks_tracker_complete(self):
        """After force-complete, is_complete is True regardless of how many chars were spoken."""
        tracker = WordCompletionTracker("hello world")
        tracker.add_word_and_check_complete("hello")
        self.assertFalse(tracker.is_complete)
        tracker.add_word_and_check_complete("4111")  # force-complete
        self.assertTrue(tracker.is_complete)

    def test_force_complete_does_not_affect_overflow_getters_on_normal_words(self):
        """overflow state is fresh per call; a normal word clears any prior force-complete state."""
        tracker1 = WordCompletionTracker("ab")
        tracker2 = WordCompletionTracker("cd")

        # Force-complete tracker1 with a wrong word
        self.assertTrue(tracker1.add_word_and_check_complete("xyz"))
        self.assertIsNotNone(tracker1.get_overflow_word())

        # tracker2 receives "cd" normally — no overflow
        self.assertTrue(tracker2.add_word_and_check_complete("cd"))
        self.assertIsNone(tracker2.get_overflow_word())


class TestPunctuationLeadingTheNextToken(unittest.TestCase):
    """A provider that reports punctuation with the *following* word (", I") rather
    than the preceding one ("Yeah,").

    Punctuation trailing a word is swept into that word's attributed span, so a
    token leading with it presents the same punctuation a second time. The
    duplicate is dropped from the frame word; the attribution is kept.
    """

    SENTENCE = "Yeah, I can do that. "

    def test_duplicate_punctuation_is_dropped_from_the_frame_word(self):
        tracker = WordCompletionTracker(
            self.SENTENCE, llm_text=self.SENTENCE, user_facing_text=self.SENTENCE
        )
        tracker.add_word_and_check_complete("Yeah")
        # The comma is attributed here, with the word it trails.
        self.assertEqual(tracker.get_llm_consumed(), "Yeah,")

        tracker.add_word_and_check_complete(", I")
        self.assertEqual(tracker.get_word_for_frame(), "I", "comma must not be emitted twice")
        self.assertEqual(tracker.get_llm_consumed(), "I")

    def test_remaining_words_still_track(self):
        tracker = WordCompletionTracker(
            self.SENTENCE, llm_text=self.SENTENCE, user_facing_text=self.SENTENCE
        )
        for word in ("Yeah", ", I", "can", "do"):
            self.assertTrue(tracker.word_belongs_here(word), f"{word!r} should belong")
            tracker.add_word_and_check_complete(word)
        self.assertTrue(tracker.add_word_and_check_complete("that"))


class TestTransformFollowedByUnrepeatedPunctuation(unittest.TestCase):
    """A text transform and punctuation the provider doesn't repeat, back to back.

    The comma sits at the end of the transformed span's original text ("$42.50,"),
    so the word after it has to be placed by skipping punctuation that the segment
    map reached via the transform's atomic cursor jump rather than a normal word
    advance.
    """

    TTS_TEXT = "Your balance is forty two dollars and fifty cents, and it is ready"
    ORIGINAL = "Your balance is $42.50, and it is ready"

    def test_words_after_the_transform_are_attributed(self):
        tracker = WordCompletionTracker(
            self.TTS_TEXT, llm_text=self.ORIGINAL, user_facing_text=self.ORIGINAL
        )
        words = [
            "Your",
            "balance",
            "is",
            "forty",
            "two",
            "dollars",
            "and",
            "fifty",
            "cents",
            "and",
            "it",
            "is",
            "ready",
        ]
        for word in words:
            self.assertTrue(tracker.word_belongs_here(word), f"{word!r} should belong")
            tracker.add_word_and_check_complete(word)
        self.assertTrue(tracker.is_complete)

    def test_transformed_span_is_attributed_atomically(self):
        """The expansion's original text is attributed once, on the word that
        completes it -- and the word right after the comma resumes normally.
        """
        tracker = WordCompletionTracker(
            self.TTS_TEXT, llm_text=self.ORIGINAL, user_facing_text=self.ORIGINAL
        )
        for word in ("Your", "balance", "is", "forty", "two", "dollars", "and", "fifty"):
            tracker.add_word_and_check_complete(word)
        # Mid-expansion words carry no attribution of their own.
        self.assertIsNone(tracker.get_llm_consumed())

        tracker.add_word_and_check_complete("cents")
        self.assertEqual(tracker.get_llm_consumed(), "$42.50,")

        tracker.add_word_and_check_complete("and")
        self.assertEqual(tracker.get_llm_consumed(), "and")


class TestWordCompletionTrackerLLMText(unittest.TestCase):
    """llm_text cursor tracking: each word maps back to its span in the original LLM text."""

    def test_llm_text_none_when_no_llm_text_provided(self):
        """get_raw_consumed returns None when llm_text was not given."""
        tracker = WordCompletionTracker("hello world")
        tracker.add_word_and_check_complete("hello")
        self.assertIsNone(tracker.get_llm_consumed())

    def test_llm_text_single_word_no_tags(self):
        """Simple case: llm_text matches tts_text, no tags."""
        tracker = WordCompletionTracker("hello world", llm_text="hello world")
        tracker.add_word_and_check_complete("hello")
        self.assertEqual(tracker.get_llm_consumed(), "hello")
        self.assertFalse(tracker.is_complete)
        tracker.add_word_and_check_complete("world")
        self.assertEqual(tracker.get_llm_consumed(), "world")
        self.assertTrue(tracker.is_complete)

    def test_llm_text_opening_tag_included_in_first_word(self):
        """The opening tag preceding content is consumed with the first word."""
        raw = "<card>4111 1111 1111 1111</card>"
        tracker = WordCompletionTracker("4111 1111 1111 1111", llm_text=raw)
        tracker.add_word_and_check_complete("4111")
        self.assertEqual(tracker.get_llm_consumed(), "<card>4111")
        # Confirms this is exercising the mid-frame span (prev_llm_pos : llm_pos)
        # branch, not the last-word sweep-to-end-of-llm_text branch.
        self.assertFalse(tracker.is_complete)

    def test_llm_text_tag_chars_not_counted_as_alnum(self):
        """Tag chars (c,a,r,d) inside <card> must not burn the alnum budget."""
        # If tag chars were counted, "4111" would only consume "<card" (4 alnum budget
        # spent on c,a,r,d) and the result would be wrong.
        raw = "<card>4111</card>"
        tracker = WordCompletionTracker("4111", llm_text=raw)
        tracker.add_word_and_check_complete("4111")
        # The full "<card>4111</card>" should be consumed (last word → consume all).
        self.assertEqual(tracker.get_llm_consumed(), "<card>4111</card>")
        self.assertTrue(tracker.is_complete)

    def test_llm_text_four_words_with_card_tags(self):
        """Full card-number scenario: each word maps to its correct raw span."""
        raw = "<card>4111 1111 1111 1111</card>"
        tracker = WordCompletionTracker("4111 1111 1111 1111", llm_text=raw)

        tracker.add_word_and_check_complete("4111")
        self.assertEqual(tracker.get_llm_consumed(), "<card>4111")

        tracker.add_word_and_check_complete("1111")
        self.assertEqual(tracker.get_llm_consumed(), "1111")

        tracker.add_word_and_check_complete("1111")
        self.assertEqual(tracker.get_llm_consumed(), "1111")

        tracker.add_word_and_check_complete("1111")
        # Last word: consume all remaining raw text including closing tag.
        self.assertEqual(tracker.get_llm_consumed(), "1111</card>")
        self.assertTrue(tracker.is_complete)

    def test_llm_text_closing_tag_consumed_with_last_word(self):
        """Closing tag is swept into the last word's raw_consumed, not lost."""
        raw = "<card>hello</card>"
        tracker = WordCompletionTracker("hello", llm_text=raw)
        tracker.add_word_and_check_complete("hello")
        self.assertEqual(tracker.get_llm_consumed(), "<card>hello</card>")
        self.assertTrue(tracker.is_complete)

    def test_llm_text_mid_frame_word_does_not_consume_closing_tag(self):
        """Non-final words stop before the closing tag; only the last sweeps it up."""
        raw = "<card>hello world</card>"
        tracker = WordCompletionTracker("hello world", llm_text=raw)
        tracker.add_word_and_check_complete("hello")
        self.assertEqual(tracker.get_llm_consumed(), "<card>hello")
        self.assertFalse(tracker.is_complete)
        tracker.add_word_and_check_complete("world")
        self.assertEqual(tracker.get_llm_consumed(), "world</card>")
        self.assertTrue(tracker.is_complete)

    def test_llm_text_force_complete_consumes_all_remaining(self):
        """When force-complete fires, all remaining llm_text is consumed at once."""
        raw = "<card>4111 1111 1111 1111</card>"
        tracker = WordCompletionTracker("4111 1111 1111 1111", llm_text=raw)
        tracker.add_word_and_check_complete("4111")  # advances cursor to pos 10
        # "WRONG" doesn't belong → force-complete
        tracker.add_word_and_check_complete("WRONG")
        self.assertEqual(tracker.get_llm_consumed(), "1111 1111 1111</card>")
        self.assertTrue(tracker.is_complete)

    def test_llm_text_overflow_word_last_raw_consumed_sweeps_tag(self):
        """When a straddling word completes the frame, closing tag is consumed with it."""
        raw = "<card>4111 1111</card>"
        tracker = WordCompletionTracker("4111 1111", llm_text=raw)
        tracker.add_word_and_check_complete("4111")
        self.assertEqual(tracker.get_llm_consumed(), "<card>4111")

        # "1111And" straddles into the next frame
        result = tracker.add_word_and_check_complete("1111And")
        self.assertTrue(result)
        self.assertEqual(tracker.get_word_for_frame(), "1111")
        self.assertEqual(tracker.get_overflow_word(), "And")
        # is_complete → consume all remaining raw including </card>
        self.assertEqual(tracker.get_llm_consumed(), "1111</card>")

    def test_llm_text_with_ssml_tags_in_expected(self):
        """expected_text with SSML tags: raw cursor still advances by content alnum count."""
        # Cartesia might receive "<spell>4111 1111</spell>" as expected_text
        # while <llm_text is "<card>4111 1111</card>"
        raw = "<card>4111 1111</card>"
        tracker = WordCompletionTracker("<spell>4111 1111</spell>", llm_text=raw)
        # normalized expected = "41111111" (8 chars); both texts share the same alnum count.
        tracker.add_word_and_check_complete("4111")
        self.assertEqual(tracker.get_llm_consumed(), "<card>4111")
        tracker.add_word_and_check_complete("1111")
        self.assertEqual(tracker.get_llm_consumed(), "1111</card>")
        self.assertTrue(tracker.is_complete)


class TestWordCompletionTrackerMultiFrameSimulation(unittest.TestCase):
    """End-to-end simulations of multiple AggregatedTextFrame slots."""

    def test_two_plain_frames_sequential_words(self):
        """Normal two-frame flow: all words arrive in order with no drops or overflow."""
        tracker1 = WordCompletionTracker("Your credit card")
        tracker2 = WordCompletionTracker("number is 42")

        for word in ["Your", "credit", "card"]:
            tracker1.add_word_and_check_complete(word)
        self.assertTrue(tracker1.is_complete)

        for word in ["number", "is"]:
            self.assertFalse(tracker2.add_word_and_check_complete(word))
        self.assertTrue(tracker2.add_word_and_check_complete("42"))

    def test_credit_card_full_flow_with_llm_text(self):
        """Full card-number scenario with llm_text tracking across two frames."""
        tracker1 = WordCompletionTracker("Your credit card number is")
        tracker2 = WordCompletionTracker(
            "4111 1111 1111 1111",
            llm_text="<card>4111 1111 1111 1111</card>",
        )

        for word in ["Your", "credit", "card", "number", "is"]:
            tracker1.add_word_and_check_complete(word)
        self.assertTrue(tracker1.is_complete)

        tracker2.add_word_and_check_complete("4111")
        self.assertEqual(tracker2.get_llm_consumed(), "<card>4111")

        tracker2.add_word_and_check_complete("1111")
        self.assertEqual(tracker2.get_llm_consumed(), "1111")

        tracker2.add_word_and_check_complete("1111")
        self.assertEqual(tracker2.get_llm_consumed(), "1111")

        result = tracker2.add_word_and_check_complete("1111")
        self.assertTrue(result)
        self.assertEqual(tracker2.get_llm_consumed(), "1111</card>")

    def test_missing_word_force_complete_then_next_frame(self):
        """Dropped word-timestamp: force-complete slot 1, route word to slot 2."""
        tracker1 = WordCompletionTracker("Your credit card number is")
        tracker2 = WordCompletionTracker(
            "4111 1111 1111 1111",
            llm_text="<card>4111 1111 1111 1111</card>",
        )

        # "Your", "credit", "card" arrive; then "number" and "is" are dropped.
        for word in ["Your", "credit", "card"]:
            tracker1.add_word_and_check_complete(word)

        # "4111" arrives but belongs to tracker2 — force-completes tracker1.
        result = tracker1.add_word_and_check_complete("4111")
        self.assertTrue(result)
        # frame_word carries the unspoken remainder so a TTSTextFrame can be emitted.
        self.assertEqual(tracker1.get_word_for_frame(), "number is")
        overflow = tracker1.get_overflow_word()
        self.assertEqual(overflow, "4111")

        # Route overflow into tracker2.
        tracker2.add_word_and_check_complete(overflow)
        self.assertEqual(tracker2.get_llm_consumed(), "<card>4111")

        tracker2.add_word_and_check_complete("1111")
        tracker2.add_word_and_check_complete("1111")
        result = tracker2.add_word_and_check_complete("1111")
        self.assertTrue(result)
        self.assertEqual(tracker2.get_llm_consumed(), "1111</card>")

    def test_overflow_word_spans_two_frames(self):
        """A word token that straddles two frame boundaries splits and routes correctly."""
        tracker1 = WordCompletionTracker("4111 1111 1111 1111")
        tracker2 = WordCompletionTracker("And your")

        for word in ["4111", "1111", "1111"]:
            tracker1.add_word_and_check_complete(word)

        # "1111And" spans the frame boundary.
        result = tracker1.add_word_and_check_complete("1111And")
        self.assertTrue(result)
        self.assertEqual(tracker1.get_word_for_frame(), "1111")
        self.assertEqual(tracker1.get_overflow_word(), "And")

        # Feed overflow into tracker2.
        result = tracker2.add_word_and_check_complete(tracker1.get_overflow_word())
        self.assertFalse(result)
        self.assertEqual(tracker2.get_word_for_frame(), "And")

        self.assertTrue(tracker2.add_word_and_check_complete("your"))

    def test_overflow_with_llm_text_across_frames(self):
        """Raw text cursor is correct when the last straddling word completes the frame."""
        tracker1 = WordCompletionTracker(
            "4111 1111",
            llm_text="<card>4111 1111</card>",
        )
        tracker2 = WordCompletionTracker("And")

        tracker1.add_word_and_check_complete("4111")
        self.assertEqual(tracker1.get_llm_consumed(), "<card>4111")

        # "1111And" completes tracker1; "And" overflows to tracker2.
        result = tracker1.add_word_and_check_complete("1111And")
        self.assertTrue(result)
        self.assertEqual(tracker1.get_llm_consumed(), "1111</card>")
        self.assertEqual(tracker1.get_overflow_word(), "And")

        result = tracker2.add_word_and_check_complete(tracker1.get_overflow_word())
        self.assertTrue(result)
        self.assertEqual(tracker2.get_word_for_frame(), "And")

    def test_multiple_missing_words_single_force_complete(self):
        """Even if several consecutive words are dropped, one force-complete handles them all."""
        # Frame expects "one two three"; TTS skips straight to "four" (next frame's word).
        tracker1 = WordCompletionTracker("one two three")
        tracker2 = WordCompletionTracker("four five")

        # No words from tracker1 ever arrive; "four" is the first word seen.
        result = tracker1.add_word_and_check_complete("four")
        self.assertTrue(result)
        self.assertEqual(tracker1.get_word_for_frame(), "one two three")
        self.assertEqual(tracker1.get_overflow_word(), "four")

        self.assertFalse(tracker2.add_word_and_check_complete("four"))
        self.assertTrue(tracker2.add_word_and_check_complete("five"))


class TestWordCompletionTrackerEmojiInSentence(unittest.TestCase):
    """Word-by-word validation of frame_word and raw_consumed for sentences
    containing emojis and special characters.

    Covers:
    - Emoji in the middle of a sentence whose llm_text has surrounding XML tags.
    - Emoji adjacent to currency symbols and punctuation.
    - Multiple emojis scattered through a sentence with no XML tags.
    - Emoji that does NOT appear in llm_text (safeguard must return None).
    """

    def _assert_word(self, tracker, word, expected_frame_word, expected_raw_consumed, idx):
        msg = f"word {idx + 1} {repr(word)}"
        self.assertEqual(tracker.get_word_for_frame(), expected_frame_word, f"{msg}: frame_word")
        self.assertEqual(tracker.get_llm_consumed(), expected_raw_consumed, f"{msg}: raw_consumed")

    def test_emoji_in_middle_with_raw_tags(self):
        """Sentence: 'Great job! 🎉 Well done.' wrapped in <praise> tags.

        The emoji word gets its own raw_consumed span ('🎉') because the
        chars_for_frame==0 branch finds it at the correct offset in llm_text.
        Words that follow the emoji pick up immediately after it.
        """
        sentence = "Great job! 🎉 Well done."
        llm_text = f"<praise>{sentence}</praise>"
        words = ["Great", "job!", "🎉", "Well", "done."]

        expected_frame_words = ["Great", "job!", "🎉", "Well", "done."]
        expected_raw_consumed = [
            "<praise>Great",  # opening tag consumed with first alnum word
            "job!",  # " job!" stripped
            "🎉",  # emoji found directly in llm_text
            "Well",  # " Well" stripped; emoji already consumed
            "done.</praise>",  # last word sweeps closing tag
        ]

        tracker = WordCompletionTracker(sentence, llm_text=llm_text)
        for i, word in enumerate(words):
            is_complete = tracker.add_word_and_check_complete(word)
            self._assert_word(tracker, word, expected_frame_words[i], expected_raw_consumed[i], i)
            if i == len(words) - 1:
                self.assertTrue(is_complete, f"should be complete after final word {repr(word)}")
            else:
                self.assertFalse(is_complete, f"should not be complete after {repr(word)}")

    def test_emoji_with_currency_and_raw_tags(self):
        """Sentence: 'Pay $50 😊 today!' wrapped in <promo> tags.

        Validates that currency symbols ($) are treated as non-alnum punctuation
        and that the emoji token is correctly assigned its own raw span.
        """
        sentence = "Pay $50 😊 today!"
        llm_text = f"<promo>{sentence}</promo>"
        words = ["Pay", "$50", "😊", "today!"]

        expected_frame_words = ["Pay", "$50", "😊", "today!"]
        expected_raw_consumed = [
            "<promo>Pay",  # opening tag consumed with first word
            "$50",  # " $50" stripped
            "😊",  # emoji found directly in llm_text
            "today!</promo>",  # last word sweeps closing tag
        ]

        tracker = WordCompletionTracker(sentence, llm_text=llm_text)
        for i, word in enumerate(words):
            is_complete = tracker.add_word_and_check_complete(word)
            self._assert_word(tracker, word, expected_frame_words[i], expected_raw_consumed[i], i)
            if i == len(words) - 1:
                self.assertTrue(is_complete, f"should be complete after final word {repr(word)}")
            else:
                self.assertFalse(is_complete, f"should not be complete after {repr(word)}")

    def test_multiple_emojis_no_tags(self):
        """Sentence: 'Hello 😊 world 🎉 there!' with llm_text equal to the sentence.

        Two emojis at different positions in the sentence; each gets its own
        raw_consumed span and neither disrupts the alnum cursor for the words
        that follow.
        """
        sentence = "Hello 😊 world 🎉 there!"
        words = ["Hello", "😊", "world", "🎉", "there!"]

        expected_frame_words = ["Hello", "😊", "world", "🎉", "there!"]
        expected_raw_consumed = [
            "Hello",  # no leading tag
            "😊",  # emoji found directly
            "world",  # " world" stripped
            "🎉",  # second emoji found directly
            "there!",  # " there!" stripped; last word
        ]

        tracker = WordCompletionTracker(sentence, llm_text=sentence)
        for i, word in enumerate(words):
            is_complete = tracker.add_word_and_check_complete(word)
            self._assert_word(tracker, word, expected_frame_words[i], expected_raw_consumed[i], i)
            if i == len(words) - 1:
                self.assertTrue(is_complete, f"should be complete after final word {repr(word)}")
            else:
                self.assertFalse(is_complete, f"should not be complete after {repr(word)}")

    def test_emoji_absent_from_llm_text_returns_none(self):
        """Sentence: 'See you soon 😊' but llm_text omits the emoji.

        The emoji is the last token the TTS returns for this frame. The alnum
        content ('seeyousoon') is already complete after 'soon', so llm_text is
        exhausted. The safeguard must set raw_consumed to None because the swept
        span is empty and does not contain '😊'.
        """
        sentence = "See you soon 😊"
        llm_text = "<note>See you soon</note>"
        words = ["See", "you", "soon", "😊"]

        expected_frame_words = ["See", "you", "soon", "😊"]
        expected_raw_consumed = [
            "<note>See",  # opening tag consumed with first word
            "you",  # " you" stripped
            "soon</note>",  # last alnum word sweeps closing tag
            None,  # safeguard: emoji not in exhausted llm_text
        ]

        tracker = WordCompletionTracker(sentence, llm_text=llm_text)
        for i, word in enumerate(words):
            tracker.add_word_and_check_complete(word)
            self._assert_word(tracker, word, expected_frame_words[i], expected_raw_consumed[i], i)

        self.assertTrue(tracker.is_complete)


class TestWordCompletionTrackerMultiAttributeSsmlTag(unittest.TestCase):
    """SSML tags whose opening tag contains internal whitespace (e.g. multiple
    attributes) can arrive split across several TTS word-timestamp events, since
    some providers tokenize on whitespace without tag awareness. ElevenLabs'
    phoneme tag (``<phoneme alphabet="ipa" ph="...">word</phoneme>``, see
    https://elevenlabs.io/docs/overview/capabilities/text-to-speech/best-practices)
    is a real-world example: the opening tag alone is reported as three separate
    words (``<phoneme``, ``alphabet="ipa"``, then the closing ``ph="...">word...``).
    """

    TTS_TEXT = 'My name is <phoneme alphabet="ipa" ph="ʃəˈvɔːn">Siobhan</phoneme>.'
    # Fragments exactly as ElevenLabs reports them: the multi-attribute opening
    # tag is split at each internal space into its own "word".
    WORDS = [
        "My",
        "name",
        "is",
        "<phoneme",
        'alphabet="ipa"',
        'ph="ʃəˈvɔːn">Siobhan</phoneme>.',
    ]

    def test_tag_fragments_belong_to_the_frame(self):
        """Each fragment of the still-open tag must be recognised as belonging
        to this frame rather than routed elsewhere as passthrough."""
        tracker = WordCompletionTracker(self.TTS_TEXT)
        for word in self.WORDS[:3]:
            tracker.add_word_and_check_complete(word)
        for i, word in enumerate(self.WORDS[3:]):
            self.assertTrue(
                tracker.word_belongs_here(word),
                f"{word!r} is part of the open <phoneme> tag and must belong here",
            )
            is_complete = tracker.add_word_and_check_complete(word)
            if i == len(self.WORDS[3:]) - 1:
                self.assertTrue(is_complete, "closing fragment should complete the frame")
            else:
                self.assertFalse(is_complete)

    def test_does_not_force_complete_on_tag_open_fragment(self):
        """The opening '<phoneme' fragment must not force-complete the slot —
        the tag isn't closed yet, so 'Siobhan' hasn't been spoken."""
        tracker = WordCompletionTracker(self.TTS_TEXT)
        for word in self.WORDS[:3]:
            tracker.add_word_and_check_complete(word)
        result = tracker.add_word_and_check_complete("<phoneme")
        self.assertFalse(result, "tag isn't closed yet; frame must not be complete")

    def test_completes_only_after_closing_fragment(self):
        """Only the final fragment (which closes the tag) should complete the slot."""
        tracker = WordCompletionTracker(self.TTS_TEXT)
        results = [tracker.add_word_and_check_complete(w) for w in self.WORDS]
        self.assertEqual(results, [False, False, False, False, False, True])

    def test_llm_consumed_maps_tag_fragments_to_original_word(self):
        """With llm_text tracking, the tag fragments must all map back to the
        single original word 'Siobhan.' rather than losing the span."""
        llm_text = "My name is Siobhan."
        tracker = WordCompletionTracker(self.TTS_TEXT, llm_text=llm_text)
        for word in self.WORDS[:-1]:
            tracker.add_word_and_check_complete(word)
        self.assertTrue(tracker.add_word_and_check_complete(self.WORDS[-1]))
        self.assertEqual(tracker.get_llm_consumed(), "Siobhan.")


class TestWordCompletionTrackerRemainingText(unittest.TestCase):
    """Tests for get_remaining_tts_text() and get_remaining_llm_text().

    These methods expose the unspoken suffix of tts_text / llm_text so that
    _force_complete_spoken_slots() can emit a TTSTextFrame for any words that the
    TTS provider dropped without sending a word-timestamp event.
    """

    # ------------------------------------------------------------------ #
    # get_remaining_text                                                    #
    # ------------------------------------------------------------------ #

    def test_remaining_text_before_any_words(self):
        """Before any words arrive, the full expected text is remaining."""
        tracker = WordCompletionTracker("hello world")
        self.assertEqual(tracker.get_remaining_tts_text(), "hello world")

    def test_remaining_text_after_partial_consumption(self):
        """After one word is consumed, only the unspoken suffix is returned."""
        tracker = WordCompletionTracker("hello world")
        tracker.add_word_and_check_complete("hello")
        self.assertEqual(tracker.get_remaining_tts_text(), "world")

    def test_remaining_text_after_completion(self):
        """After full completion get_remaining_text returns an empty string."""
        tracker = WordCompletionTracker("hello world")
        tracker.add_word_and_check_complete("hello")
        tracker.add_word_and_check_complete("world")
        self.assertEqual(tracker.get_remaining_tts_text(), "")

    def test_remaining_text_strips_whitespace(self):
        """Leading/trailing whitespace in the remaining portion is stripped."""
        tracker = WordCompletionTracker("hello world")
        tracker.add_word_and_check_complete("hello")
        # The tts_text suffix before stripping is " world".
        result = tracker.get_remaining_tts_text()
        self.assertEqual(result, "world")
        self.assertFalse(result.startswith(" "))

    def test_remaining_text_preserves_punctuation(self):
        """Punctuation inside the remaining text is not removed."""
        tracker = WordCompletionTracker("Hello, world!")
        tracker.add_word_and_check_complete("Hello,")
        self.assertEqual(tracker.get_remaining_tts_text(), "world!")

    def test_remaining_text_after_force_complete(self):
        """Force-completing the slot exhausts expected_raw_pos; remaining becomes empty."""
        tracker = WordCompletionTracker("number is")
        tracker.add_word_and_check_complete("4111")  # force-complete
        self.assertTrue(tracker.is_complete)
        self.assertEqual(tracker.get_remaining_tts_text(), "number is")

    def test_remaining_text_resets_after_reset(self):
        """reset() resets expected_raw_pos; get_remaining_text returns the full text again."""
        tracker = WordCompletionTracker("hello world")
        tracker.add_word_and_check_complete("hello")
        tracker.add_word_and_check_complete("world")
        self.assertEqual(tracker.get_remaining_tts_text(), "")
        tracker.reset()
        self.assertEqual(tracker.get_remaining_tts_text(), "hello world")

    # ------------------------------------------------------------------ #
    # get_remaining_llm_text                                                #
    # ------------------------------------------------------------------ #

    def test_remaining_llm_text_none_when_no_llm_text(self):
        """Without llm_text, get_remaining_llm_text always returns None."""
        tracker = WordCompletionTracker("hello world")
        self.assertIsNone(tracker.get_remaining_llm_text())
        tracker.add_word_and_check_complete("hello")
        self.assertIsNone(tracker.get_remaining_llm_text())

    def test_remaining_llm_text_before_any_words(self):
        """Before any words, the entire llm_text is remaining."""
        raw = "<card>4111 1111</card>"
        tracker = WordCompletionTracker("4111 1111", llm_text=raw)
        self.assertEqual(tracker.get_remaining_llm_text(), raw)

    def test_remaining_llm_text_after_partial_consumption(self):
        """After one word, the raw cursor is past its span; only the tail is remaining."""
        raw = "<card>4111 1111</card>"
        tracker = WordCompletionTracker("4111 1111", llm_text=raw)
        tracker.add_word_and_check_complete("4111")
        # raw_pos moves past "<card>4111" (10 chars); remaining = " 1111</card>" → strip → "1111</card>"
        self.assertEqual(tracker.get_remaining_llm_text(), "1111</card>")

    def test_remaining_llm_text_none_after_completion(self):
        """After full completion all llm_text is consumed; remaining is None."""
        raw = "<card>4111 1111</card>"
        tracker = WordCompletionTracker("4111 1111", llm_text=raw)
        tracker.add_word_and_check_complete("4111")
        tracker.add_word_and_check_complete("1111")
        self.assertIsNone(tracker.get_remaining_llm_text())

    def test_remaining_llm_text_resets_after_reset(self):
        """reset() resets the raw cursor; get_remaining_llm_text returns the full llm_text again."""
        raw = "<card>hello world</card>"
        tracker = WordCompletionTracker("hello world", llm_text=raw)
        tracker.add_word_and_check_complete("hello")
        tracker.add_word_and_check_complete("world")
        self.assertIsNone(tracker.get_remaining_llm_text())
        tracker.reset()
        self.assertEqual(tracker.get_remaining_llm_text(), raw)

    def test_remaining_llm_text_strips_whitespace(self):
        """Leading/trailing whitespace in the remaining raw portion is stripped."""
        raw = "<card>hello world</card>"
        tracker = WordCompletionTracker("hello world", llm_text=raw)
        tracker.add_word_and_check_complete("hello")
        # raw_pos is past "<card>hello" (11 chars); raw suffix = " world</card>" → strip
        result = tracker.get_remaining_llm_text()
        self.assertIsNotNone(result)
        self.assertFalse(result.startswith(" "))
        self.assertEqual(result, "world</card>")

    def test_remaining_llm_text_after_force_complete(self):
        """Force-complete sweeps all llm_text; remaining is None afterwards."""
        raw = "<card>4111 1111 1111 1111</card>"
        tracker = WordCompletionTracker("4111 1111 1111 1111", llm_text=raw)
        tracker.add_word_and_check_complete("4111")
        tracker.add_word_and_check_complete("WRONG")  # force-complete
        self.assertTrue(tracker.is_complete)
        self.assertIsNone(tracker.get_remaining_llm_text())


class TestWordCompletionTrackerAccumulatedText(unittest.TestCase):
    """Tests for get_accumulated_tts_text() and get_accumulated_llm_text().

    These methods return the prefix of tts_text / llm_text that has already been
    consumed by word-timestamp events — the complement of get_remaining_tts_text()
    and get_remaining_llm_text() which return the unspoken suffix.
    """

    # ------------------------------------------------------------------ #
    # get_accumulated_tts_text                                              #
    # ------------------------------------------------------------------ #

    def test_accumulated_tts_text_before_any_words(self):
        """Before any words arrive, nothing has been consumed."""
        tracker = WordCompletionTracker("hello world")
        self.assertEqual(tracker.get_accumulated_tts_text(), "")

    def test_accumulated_tts_text_after_partial_consumption(self):
        """After one word the accumulated prefix covers exactly that word."""
        tracker = WordCompletionTracker("hello world")
        tracker.add_word_and_check_complete("hello")
        self.assertEqual(tracker.get_accumulated_tts_text(), "hello")

    def test_accumulated_tts_text_after_completion(self):
        """After all words, the entire tts_text is accumulated."""
        tracker = WordCompletionTracker("hello world")
        tracker.add_word_and_check_complete("hello")
        tracker.add_word_and_check_complete("world")
        self.assertEqual(tracker.get_accumulated_tts_text(), "hello world")

    def test_accumulated_tts_text_includes_trailing_punctuation(self):
        """The TTS cursor consumes trailing punctuation, so it appears in the accumulated span."""
        tracker = WordCompletionTracker("Hello, world!")
        tracker.add_word_and_check_complete("Hello,")
        self.assertEqual(tracker.get_accumulated_tts_text(), "Hello,")

    def test_accumulated_tts_text_complements_remaining(self):
        """accumulated + stripped-whitespace + remaining reconstructs tts_text."""
        tts_text = "hello world"
        tracker = WordCompletionTracker(tts_text)
        tracker.add_word_and_check_complete("hello")
        accumulated = tracker.get_accumulated_tts_text()
        remaining = tracker.get_remaining_tts_text()
        # The space between tokens is stripped from remaining, so re-join with one.
        self.assertEqual(accumulated + " " + remaining, tts_text)

    def test_accumulated_tts_text_after_force_complete(self):
        """Force-complete does not advance the TTS cursor; accumulated stays at the
        point reached before the mismatched word arrived."""
        tracker = WordCompletionTracker("number is")
        tracker.add_word_and_check_complete("number")
        tracker.add_word_and_check_complete("4111")  # force-complete
        self.assertEqual(tracker.get_accumulated_tts_text(), "number")

    def test_accumulated_tts_text_resets_after_reset(self):
        """reset() resets the TTS cursor; accumulated returns empty string again."""
        tracker = WordCompletionTracker("hello world")
        tracker.add_word_and_check_complete("hello")
        tracker.add_word_and_check_complete("world")
        self.assertEqual(tracker.get_accumulated_tts_text(), "hello world")
        tracker.reset()
        self.assertEqual(tracker.get_accumulated_tts_text(), "")

    # ------------------------------------------------------------------ #
    # get_accumulated_llm_text                                              #
    # ------------------------------------------------------------------ #

    def test_accumulated_llm_text_none_when_no_llm_text(self):
        """Without llm_text, get_accumulated_llm_text always returns None."""
        tracker = WordCompletionTracker("hello world")
        self.assertIsNone(tracker.get_accumulated_llm_text())
        tracker.add_word_and_check_complete("hello")
        self.assertIsNone(tracker.get_accumulated_llm_text())

    def test_accumulated_llm_text_before_any_words(self):
        """Before any words, nothing has been consumed from llm_text."""
        tracker = WordCompletionTracker("4111 1111", llm_text="<card>4111 1111</card>")
        self.assertEqual(tracker.get_accumulated_llm_text(), "")

    def test_accumulated_llm_text_after_partial_consumption(self):
        """After one word, the consumed prefix includes the opening tag and first word."""
        tracker = WordCompletionTracker("4111 1111", llm_text="<card>4111 1111</card>")
        tracker.add_word_and_check_complete("4111")
        self.assertEqual(tracker.get_accumulated_llm_text(), "<card>4111")

    def test_accumulated_llm_text_after_completion(self):
        """After all words, the entire llm_text is accumulated (closing tag included)."""
        tracker = WordCompletionTracker("4111 1111", llm_text="<card>4111 1111</card>")
        tracker.add_word_and_check_complete("4111")
        tracker.add_word_and_check_complete("1111")
        self.assertEqual(tracker.get_accumulated_llm_text(), "<card>4111 1111</card>")

    def test_accumulated_llm_text_complements_remaining(self):
        """accumulated + stripped-whitespace + remaining reconstructs llm_text."""
        llm = "<card>4111 1111</card>"
        tracker = WordCompletionTracker("4111 1111", llm_text=llm)
        tracker.add_word_and_check_complete("4111")
        accumulated = tracker.get_accumulated_llm_text()
        remaining = tracker.get_remaining_llm_text()
        self.assertEqual(accumulated.rstrip() + " " + remaining, llm)

    def test_accumulated_llm_text_after_force_complete(self):
        """Force-complete sweeps all remaining llm_text; accumulated covers the full string."""
        llm = "<card>4111 1111 1111 1111</card>"
        tracker = WordCompletionTracker("4111 1111 1111 1111", llm_text=llm)
        tracker.add_word_and_check_complete("4111")
        tracker.add_word_and_check_complete("WRONG")  # force-complete sweeps remaining llm_text
        self.assertEqual(tracker.get_accumulated_llm_text(), llm)

    def test_accumulated_llm_text_resets_after_reset(self):
        """reset() resets the LLM cursor; accumulated returns empty string again."""
        tracker = WordCompletionTracker("hello world", llm_text="<card>hello world</card>")
        tracker.add_word_and_check_complete("hello")
        tracker.add_word_and_check_complete("world")
        self.assertEqual(tracker.get_accumulated_llm_text(), "<card>hello world</card>")
        tracker.reset()
        self.assertEqual(tracker.get_accumulated_llm_text(), "")


class TestUserFacingText(unittest.TestCase):
    """Tests for get_accumulated_user_facing_text() and get_remaining_user_facing_text().

    Uses a credit-card number scenario where tts_text has SSML tags, llm_text has
    pattern delimiters, and user_facing_text is the plain user-visible string.
    """

    TTS_TEXT = "<spell>4111 1111 1111 1111</spell>"
    LLM_TEXT = "<card>4111 1111 1111 1111</card>"
    USER_FACING_TEXT = "4111 1111 1111 1111"
    WORDS = ["4111", "1111", "1111", "1111"]

    def _tracker(self) -> WordCompletionTracker:
        return WordCompletionTracker(
            self.TTS_TEXT,
            llm_text=self.LLM_TEXT,
            user_facing_text=self.USER_FACING_TEXT,
        )

    def test_defaults_to_tts_text_when_not_provided(self):
        """When user_facing_text is omitted, the cursor tracks tts_text instead."""
        tracker = WordCompletionTracker("hello world")
        tracker.add_word_and_check_complete("hello")
        self.assertEqual(
            tracker.get_accumulated_user_facing_text(),
            tracker.get_accumulated_tts_text(),
        )

    def test_before_any_words_accumulated_is_empty(self):
        tracker = self._tracker()
        self.assertEqual(tracker.get_accumulated_user_facing_text(), "")

    def test_before_any_words_remaining_is_full_text(self):
        tracker = self._tracker()
        self.assertEqual(tracker.get_remaining_user_facing_text(), self.USER_FACING_TEXT)

    def test_user_facing_differs_from_tts_after_first_word(self):
        """The SSML opening tag means tts_text accumulated != user_facing accumulated."""
        tracker = self._tracker()
        tracker.add_word_and_check_complete("4111")
        self.assertEqual(tracker.get_accumulated_user_facing_text(), "4111")
        self.assertEqual(tracker.get_accumulated_tts_text(), "<spell>4111")

    def test_word_by_word_accumulated_and_remaining(self):
        """Check accumulated and remaining at each step through the card number."""
        tracker = self._tracker()
        expected = [
            ("4111", " 1111 1111 1111"),
            ("4111 1111", " 1111 1111"),
            ("4111 1111 1111", " 1111"),
            ("4111 1111 1111 1111", ""),
        ]
        for word, (exp_acc, exp_rem) in zip(self.WORDS, expected):
            tracker.add_word_and_check_complete(word)
            self.assertEqual(tracker.get_accumulated_user_facing_text(), exp_acc)
            self.assertEqual(tracker.get_remaining_user_facing_text(strip=False), exp_rem)

    def test_accumulated_plus_remaining_reconstructs_user_facing_text(self):
        """accumulated + remaining(strip=False) == user_facing_text at every step."""
        tracker = self._tracker()
        for word in self.WORDS:
            tracker.add_word_and_check_complete(word)
            acc = tracker.get_accumulated_user_facing_text()
            rem = tracker.get_remaining_user_facing_text(strip=False)
            self.assertEqual(acc + rem, self.USER_FACING_TEXT)

    def test_force_complete_sets_accumulated_to_full_text(self):
        """Force-completing the slot (mismatched word) sweeps user_facing fully accumulated."""
        tracker = self._tracker()
        tracker.add_word_and_check_complete("4111")
        tracker.add_word_and_check_complete("WRONG")  # force-complete
        self.assertTrue(tracker.is_complete)
        self.assertEqual(tracker.get_accumulated_user_facing_text(), self.USER_FACING_TEXT)
        self.assertEqual(tracker.get_remaining_user_facing_text(), "")

    def test_reset_clears_user_facing_pos(self):
        """reset() resets the user_facing cursor; accumulated returns empty string again."""
        tracker = self._tracker()
        for word in self.WORDS:
            tracker.add_word_and_check_complete(word)
        self.assertEqual(tracker.get_accumulated_user_facing_text(), self.USER_FACING_TEXT)
        tracker.reset()
        self.assertEqual(tracker.get_accumulated_user_facing_text(), "")
        self.assertEqual(tracker.get_remaining_user_facing_text(), self.USER_FACING_TEXT)


class TestUserFacingTextStrayAngleBracket(unittest.TestCase):
    """A literal '<' with no matching '>' in tts_text (e.g. an emoticon like "<3")
    is real content, not a truncated SSML tag. When user_facing_text is omitted,
    the default derived from tts_text must not silently drop everything after it."""

    def test_default_user_facing_text_keeps_text_after_stray_bracket(self):
        text = "I love you <3 always"
        tracker = WordCompletionTracker(text)
        for word in text.split():
            tracker.add_word_and_check_complete(word)
        self.assertTrue(tracker.is_complete)
        self.assertEqual(tracker.get_accumulated_user_facing_text(), text)


class TestWordBelongsHereLiteralAngleBracketWord(unittest.TestCase):
    """End-to-end companion to
    TestClassifyHopLiteralMatchHandlesStrayAngleBracket (test_text_segment_map.py):
    a literal '<3' arriving as its own word-timestamp token, mid-stream, is
    recognized by literal matching and consumed normally -- not rejected as
    an unrecognized word, and not force-completing the frame.
    """

    def test_literal_angle_bracket_word_belongs_and_does_not_force_complete(self):
        text = "I love you <3 always"
        tracker = WordCompletionTracker(text)
        for word in ["I", "love", "you"]:
            tracker.add_word_and_check_complete(word)

        self.assertTrue(tracker.word_belongs_here("<3"))
        complete = tracker.add_word_and_check_complete("<3")
        self.assertFalse(complete)
        self.assertIsNone(tracker.get_overflow_word())

        complete = tracker.add_word_and_check_complete("always")
        self.assertTrue(complete)
        self.assertEqual(tracker.get_accumulated_user_facing_text(), text)


class TestComparisonSignsAreContent(unittest.TestCase):
    """A '<' and a later '>' used to compare are content, all the way through.

    Issue #6928. The words between the two were read as one tag: the stripper
    removed them and the cursors crossed them for free, so the conversation
    context ran ahead of the audio, progress stood still until the sentence
    ended, and a '>' arriving on its own was dropped. Now each word stands for
    its own text, whichever way the provider groups the signs with the words
    next to them.
    """

    SENTENCE = "Is 3 < 5 and 7 > 2?"

    def _assert_tracks_word_by_word(self, text, steps, user_facing_text=None):
        """Feed one token per *steps* and check what the tracker answers for it.

        Each step is a token and the text spoken once it has arrived. A step may
        give the context's answer and the progress display's separately, as
        ``(token, context, progress)``: a sign set off by a space joins the
        display only with the word after it.
        """
        tracker = WordCompletionTracker(text, llm_text=text, user_facing_text=user_facing_text)
        displayed = user_facing_text if user_facing_text is not None else text
        for i, step in enumerate(steps):
            token, *spoken = step
            context, progress = spoken * 2 if len(spoken) == 1 else spoken
            with self.subTest(token=token):
                complete = tracker.add_word_and_check_complete(token)

                self.assertEqual(tracker.get_word_for_frame(), token)
                self.assertEqual(tracker.get_llm_consumed(), token)
                self.assertEqual(tracker.get_accumulated_llm_text(), context)
                self.assertEqual(tracker.get_accumulated_user_facing_text(), progress)
                self.assertEqual(
                    tracker.get_remaining_user_facing_text(strip=False), displayed[len(progress) :]
                )
                self.assertIsNone(tracker.get_overflow_word())
                self.assertEqual(complete, i == len(steps) - 1)

    def test_signs_reported_on_their_own(self):
        # The token shape the issue was reported with.
        self._assert_tracks_word_by_word(
            self.SENTENCE,
            [
                ("Is", "Is"),
                ("3", "Is 3"),
                ("<", "Is 3 <"),
                ("5", "Is 3 < 5"),
                ("and", "Is 3 < 5 and"),
                ("7", "Is 3 < 5 and 7"),
                (">", "Is 3 < 5 and 7 >"),
                ("2?", self.SENTENCE),
            ],
        )

    def test_signs_reported_with_the_word_before(self):
        # What merge_punct_tokens makes of signs that arrive on their own.
        self._assert_tracks_word_by_word(
            self.SENTENCE,
            [
                ("Is", "Is"),
                ("3 <", "Is 3 <", "Is 3"),
                ("5", "Is 3 < 5"),
                ("and", "Is 3 < 5 and"),
                ("7 >", "Is 3 < 5 and 7 >", "Is 3 < 5 and 7"),
                ("2?", self.SENTENCE),
            ],
        )

    def test_signs_reported_with_the_word_after(self):
        self._assert_tracks_word_by_word(
            self.SENTENCE,
            [
                ("Is", "Is"),
                ("3", "Is 3"),
                ("< 5", "Is 3 < 5"),
                ("and", "Is 3 < 5 and"),
                ("7 >", "Is 3 < 5 and 7 >", "Is 3 < 5 and 7"),
                ("2?", self.SENTENCE),
            ],
        )

    def test_signs_reported_without_spaces(self):
        text = "Is 3<5 and 7>2?"
        self._assert_tracks_word_by_word(
            text,
            [
                ("Is", "Is"),
                ("3<5", "Is 3<5"),
                ("and", "Is 3<5 and"),
                ("7>2?", text),
            ],
        )

    def test_two_character_signs(self):
        self._assert_tracks_word_by_word(
            "Is a <= b and c >= d?",
            [
                ("Is", "Is"),
                ("a", "Is a"),
                ("<=", "Is a <="),
                ("b", "Is a <= b"),
                ("and", "Is a <= b and"),
                ("c", "Is a <= b and c"),
                (">=", "Is a <= b and c >="),
                ("d?", "Is a <= b and c >= d?"),
            ],
        )

    def test_emoticon_then_a_comparison(self):
        self._assert_tracks_word_by_word(
            "I love you <3 and you > me",
            [
                ("I", "I"),
                ("love", "I love"),
                ("you", "I love you"),
                ("<3", "I love you <3"),
                ("and", "I love you <3 and"),
                ("you", "I love you <3 and you"),
                (">", "I love you <3 and you >"),
                ("me", "I love you <3 and you > me"),
            ],
        )

    def test_tag_in_the_same_sentence(self):
        # The break is a tag, so the words cannot be placed inside it and the
        # '<' before it is walked through to reach it. The word that finishes
        # the sentence takes the tag into the LLM-text span; the user-facing
        # text never carries it.
        tracker = WordCompletionTracker(
            "x < y <break/> z", llm_text="x < y <break/> z", user_facing_text="x < y  z"
        )
        steps = [
            ("x", "x", "x", "x"),
            ("<", "x <", "<", "x <"),
            ("y", "x < y", "y", "x < y"),
            ("z", "x < y <break/> z", "<break/> z", "x < y  z"),
        ]
        for i, (token, llm_acc, llm_cons, progress) in enumerate(steps):
            complete = tracker.add_word_and_check_complete(token)
            self.assertEqual(tracker.get_word_for_frame(), token)
            self.assertEqual(tracker.get_llm_consumed(), llm_cons)
            self.assertEqual(tracker.get_accumulated_llm_text(), llm_acc)
            self.assertEqual(tracker.get_accumulated_user_facing_text(), progress)
            self.assertEqual(complete, i == len(steps) - 1)

    def test_interrupted_at_a_sign(self):
        # Barge-in ends the frame where it stands, and the words so far stand
        # for what goes into the context. That has to stop at the sign, not run
        # on through the rest of the comparison.
        tracker = WordCompletionTracker(self.SENTENCE, llm_text=self.SENTENCE)
        for token in ["Is", "3", "<"]:
            tracker.add_word_and_check_complete(token)

        self.assertFalse(tracker.is_complete)
        self.assertEqual(tracker.get_accumulated_llm_text(), "Is 3 <")
        self.assertEqual(tracker.get_remaining_llm_text(), "5 and 7 > 2?")
        self.assertEqual(tracker.get_remaining_tts_text(), "5 and 7 > 2?")

    def test_expression_markup_before_the_comparison(self):
        # Expressive conversation leaves tags only the LLM's text carries. The
        # first word takes the leading one; from there on this is any other
        # sentence.
        tracker = WordCompletionTracker(
            f'<emotion value="calm"/> {self.SENTENCE}',
            llm_text=f"<<calm>> {self.SENTENCE}",
            user_facing_text=self.SENTENCE,
            llm_markup=re.compile(r"<<[^<>]*>>|\[\[[^\[\]]*\]\]"),
        )
        steps = [
            ("Is", "Is"),
            ("3", "Is 3"),
            ("<", "Is 3 <"),
            ("5", "Is 3 < 5"),
            ("and", "Is 3 < 5 and"),
            ("7", "Is 3 < 5 and 7"),
            (">", "Is 3 < 5 and 7 >"),
            ("2?", self.SENTENCE),
        ]
        for i, (token, progress) in enumerate(steps):
            with self.subTest(token=token):
                complete = tracker.add_word_and_check_complete(token)

                self.assertEqual(tracker.get_word_for_frame(), token)
                self.assertEqual(
                    tracker.get_llm_consumed(), "<<calm>> Is" if token == "Is" else token
                )
                self.assertEqual(tracker.get_accumulated_llm_text(), f"<<calm>> {progress}")
                self.assertEqual(tracker.get_accumulated_user_facing_text(), progress)
                self.assertEqual(complete, i == len(steps) - 1)


class TestPauseTags(unittest.TestCase):
    """The tags services write to ask for a pause are tags still.

    A tag is told apart from a comparison by what follows its '<'
    (``markup_utils._COMPLETE_MARKUP_RE``), and each of these forms starts with
    a character no comparison puts there: MiniMax writes ``<#0.5#>``, Rime
    ``<500.0>``, the expression adapters ``<400ms>``, SSML a ``<break>``, and
    Gemini a tag spelled as words. No word is ever reported for one, so the
    words around it are tracked as if it were not there.
    """

    USER_FACING = "Sure one moment"

    def test_the_words_around_it_are_tracked(self):
        for tag in ["<#0.5#>", "<500.0>", "<400ms>", '<break time="500ms"/>', "<short pause>"]:
            with self.subTest(tag=tag):
                tracker = WordCompletionTracker(
                    f"Sure {tag} one moment",
                    llm_text=self.USER_FACING,
                    user_facing_text=self.USER_FACING,
                )
                for i, (word, spoken) in enumerate(
                    [("Sure", "Sure"), ("one", "Sure one"), ("moment", self.USER_FACING)]
                ):
                    complete = tracker.add_word_and_check_complete(word)

                    self.assertEqual(tracker.get_word_for_frame(), word)
                    self.assertEqual(tracker.get_llm_consumed(), word)
                    self.assertEqual(tracker.get_accumulated_llm_text(), spoken)
                    self.assertEqual(tracker.get_accumulated_user_facing_text(), spoken)
                    self.assertEqual(complete, i == 2)


class TestWordCompletionTrackerUnicodeSymbolSubstitution(unittest.TestCase):
    """Guards against the regression where ElevenLabs maps Unicode symbols such
    as '→' to ASCII punctuation like '-' in word-timestamp events.

    The literal-substring check in TextSegmentMap._symbol_belongs_here failed to find '-'
    inside '→ Santiago…', which caused premature force-completion of the whole
    frame after 'Paulo' was consumed.  The symbol-substitution fallback (check
    whether the next non-space char in the TTS text is itself a non-alnum symbol)
    must accept the substituted '-' and keep the tracker running normally.
    """

    # The exact sentence that revealed the bug.
    SENTENCE = "- Example route: São Paulo → Santiago (Chile) → Auckland (New Zealand)."

    # Words as ElevenLabs emits them: both '→' chars are reported as '-'.
    ELEVENLABS_WORDS = [
        "-",
        "Example",
        "route:",
        "São",
        "Paulo",
        "-",  # ElevenLabs substitution for first →
        "Santiago",
        "(Chile)",
        "-",  # ElevenLabs substitution for second →
        "Auckland",
        "(New",
        "Zealand).",
    ]

    def test_arrow_as_dash_belongs_here_before_first_arrow(self):
        """After consuming up to 'Paulo', word_belongs_here('-') must return True.

        The next character in the TTS text is '→'.  ElevenLabs sends '-' instead;
        the symbol-substitution fallback must accept it without force-completing.
        """
        tracker = WordCompletionTracker(self.SENTENCE)
        for word in ["-", "Example", "route:", "São", "Paulo"]:
            tracker.add_word_and_check_complete(word)
        self.assertTrue(tracker.word_belongs_here("-"))

    def test_first_arrow_substitution_does_not_force_complete(self):
        """Processing '-' in place of the first '→' must not complete the tracker.

        Without the fix, word_belongs_here('-') returned False here and the
        force-complete path fired, marking the entire frame done prematurely.
        """
        tracker = WordCompletionTracker(self.SENTENCE)
        for word in ["-", "Example", "route:", "São", "Paulo"]:
            tracker.add_word_and_check_complete(word)
        result = tracker.add_word_and_check_complete("-")
        self.assertFalse(result, "tracker must not be complete after the first → substitution")
        self.assertFalse(tracker.is_complete)

    def test_arrow_as_dash_belongs_here_before_second_arrow(self):
        """After consuming through '(Chile)', word_belongs_here('-') must return True again."""
        tracker = WordCompletionTracker(self.SENTENCE)
        for word in ["-", "Example", "route:", "São", "Paulo", "-", "Santiago", "(Chile)"]:
            tracker.add_word_and_check_complete(word)
        self.assertTrue(tracker.word_belongs_here("-"))

    def test_completes_after_all_elevenlabs_words(self):
        """Feeding the full ElevenLabs word-timestamp stream must complete the tracker."""
        tracker = WordCompletionTracker(self.SENTENCE)
        results = [tracker.add_word_and_check_complete(w) for w in self.ELEVENLABS_WORDS]
        self.assertTrue(results[-1], "tracker should be complete after the last word")
        self.assertTrue(tracker.is_complete)

    def test_only_last_word_triggers_completion(self):
        """No intermediate word should complete the tracker."""
        tracker = WordCompletionTracker(self.SENTENCE)
        for word in self.ELEVENLABS_WORDS[:-1]:
            result = tracker.add_word_and_check_complete(word)
            self.assertFalse(result, f"should not be complete after '{word}'")
        self.assertTrue(tracker.add_word_and_check_complete(self.ELEVENLABS_WORDS[-1]))


class TestWordCompletionTrackerCJK(unittest.TestCase):
    """Completion tracking for CJK scripts: Korean, Japanese, and Chinese.

    Korean words are fed one at a time (Cartesia returns each Hangul word as a
    separate timestamp event). Japanese and Chinese characters are fed as
    combined groups (Cartesia merges all chars in one timestamp message into a
    single token before calling add_word_timestamps).
    """

    # --- Korean ---

    def test_korean_word_by_word_completion(self):
        """Korean words fed one at a time complete the tracker correctly."""
        sentence = "저는 여러분의 AI 어시스턴트입니다."
        words = ["저는", "여러분의", "AI", "어시스턴트입니다."]
        tracker = WordCompletionTracker(sentence)
        for word in words[:-1]:
            self.assertFalse(tracker.add_word_and_check_complete(word))
        self.assertTrue(tracker.add_word_and_check_complete(words[-1]))

    def test_korean_normalized_char_count_matches_raw_alnum(self):
        """Each Hangul syllable must alnum_only to exactly one char.

        The NFKD decomposition would expand each syllable into 2-3 conjoining
        jamo, making the normalized length much larger than the raw alnum count
        and breaking the _advance_by_alnums cursor.  NFD-per-char normalization
        must keep each syllable as a single character.
        """
        samples = ["저는여러분의", "안녕하세요", "어시스턴트"]
        for text in samples:
            raw_count = sum(1 for c in text if c.isalnum())
            norm_count = len(alnum_only(text))
            self.assertEqual(
                norm_count,
                raw_count,
                f"alnum_only({text!r}): got {norm_count} chars, want {raw_count}",
            )

    def test_korean_force_complete_remaining_text_is_correct(self):
        """After the first Korean word the TTS cursor is at the right position.

        get_remaining_tts_text() must return the unspoken suffix verbatim so
        force_complete can emit a correct TTSTextFrame for it.
        """
        sentence = "저는 여러분의 AI 어시스턴트입니다."
        tracker = WordCompletionTracker(sentence)
        tracker.add_word_and_check_complete("저는")
        self.assertEqual(tracker.get_remaining_tts_text(), "여러분의 AI 어시스턴트입니다.")

    def test_korean_mixed_with_latin(self):
        """Latin tokens (e.g. 'AI') embedded in Korean text are handled correctly."""
        sentence = "AI 어시스턴트입니다."
        tracker = WordCompletionTracker(sentence)
        self.assertFalse(tracker.add_word_and_check_complete("AI"))
        self.assertTrue(tracker.add_word_and_check_complete("어시스턴트입니다."))

    def test_korean_word_belongs_here(self):
        """word_belongs_here distinguishes Korean words based on remaining content."""
        tracker = WordCompletionTracker("저는 여러분의")
        self.assertTrue(tracker.word_belongs_here("저는"))
        # A word further into the frame belongs here too: its event arriving means
        # the ones before it were dropped, not that the frame has moved on.
        self.assertTrue(tracker.word_belongs_here("여러분의"))
        self.assertFalse(tracker.word_belongs_here("안녕하세요"))

        tracker.add_word_and_check_complete("저는")
        self.assertTrue(tracker.word_belongs_here("여러분의"))

    def test_korean_word_after_a_dropped_event_takes_the_text_before_it(self):
        """The event for "저는" never arrives, so the next word carries it."""
        tracker = WordCompletionTracker("저는 여러분의")
        self.assertTrue(tracker.add_word_and_check_complete("여러분의"))
        self.assertEqual(tracker.get_word_for_frame(), "저는 여러분의")

    # --- Japanese ---

    def test_japanese_single_combined_group_completes(self):
        """A single Cartesia-style combined group (all chars merged) completes the frame."""
        # Cartesia merges ["こ","ん","に","ち","は","。"] into "こんにちは。"
        tracker = WordCompletionTracker("こんにちは。")
        self.assertTrue(tracker.add_word_and_check_complete("こんにちは。"))

    def test_japanese_multiple_groups_for_one_frame(self):
        """Two Cartesia timestamp groups for one Japanese frame complete in sequence."""
        sentence = "こんにちは、私はあなたの"
        tracker = WordCompletionTracker(sentence)
        self.assertFalse(tracker.add_word_and_check_complete("こんにちは、私"))
        self.assertTrue(tracker.add_word_and_check_complete("はあなたの"))

    def test_japanese_force_complete_remaining_text(self):
        """After the first Japanese group the cursor sits at the right position."""
        sentence = "こんにちは、私はあなたの"
        tracker = WordCompletionTracker(sentence)
        tracker.add_word_and_check_complete("こんにちは、私")
        self.assertEqual(tracker.get_remaining_tts_text(), "はあなたの")

    def test_japanese_punctuation_not_counted_toward_completion(self):
        """Japanese punctuation (。、) is not alphanumeric and must not block completion."""
        tracker = WordCompletionTracker("こんにちは。")
        # "こんにちは" covers all 5 alnum chars; "。" adds 0.
        self.assertTrue(tracker.add_word_and_check_complete("こんにちは。"))

    # --- Chinese ---

    def test_chinese_single_combined_group_completes(self):
        """A single Cartesia-style combined Chinese group completes the frame."""
        # Cartesia merges ["你","好","，","我","是"] into "你好，我是"
        tracker = WordCompletionTracker("你好，我是")
        self.assertTrue(tracker.add_word_and_check_complete("你好，我是"))

    def test_chinese_multiple_groups_for_one_frame(self):
        """Two Cartesia timestamp groups for one Chinese frame complete in sequence."""
        sentence = "你好，我是你的智能"
        tracker = WordCompletionTracker(sentence)
        self.assertFalse(tracker.add_word_and_check_complete("你好，我是"))
        self.assertTrue(tracker.add_word_and_check_complete("你的智能"))

    def test_chinese_force_complete_remaining_text(self):
        """After the first Chinese group the cursor sits at the right position."""
        sentence = "你好，我是你的智能"
        tracker = WordCompletionTracker(sentence)
        tracker.add_word_and_check_complete("你好，我是")
        self.assertEqual(tracker.get_remaining_tts_text(), "你的智能")


# ---------------------------------------------------------------------------
# Voice-formatting transforms: segment-map cursor alignment
#
# Simulates the billing message scenario where currency expansion changes the
# alnum content:
#   user_facing / llm: "Your balance is $5, due on 3/15. Call us at 555-1234."
#   tts (post-transform): "Your balance is five dollars, due on 3/15. Call us at 555-1234."
#
# Segment map produced by SequenceMatcher:
#   Seg 1 (unchanged): "Your balance is "  →  "Your balance is "
#   Seg 2 (transformed): "$5,"  →  "five dollars,"
#   Seg 3 (unchanged): " due on 3/15. Call us at 555-1234."  →  same
# ---------------------------------------------------------------------------

_BILLING_UF = "Your balance is $5, due on 3/15. Call us at 555-1234."
_BILLING_TTS = "Your balance is five dollars, due on 3/15. Call us at 555-1234."
_BILLING_WORDS = [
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


class TestWordCompletionTrackerWithTransforms(unittest.TestCase):
    """Tracker behaviour when text transforms expand alnum content."""

    def _tracker(self, llm_text=None):
        return WordCompletionTracker(
            _BILLING_TTS,
            llm_text=llm_text,
            user_facing_text=_BILLING_UF,
        )

    def _advance(self, tracker, *words):
        for word in words:
            tracker.add_word_and_check_complete(word)

    # --- segment map construction ---

    def test_segment_map_built_when_alnum_differs(self):
        """Segment map is created when tts_text and user_facing_text differ in alnum content."""
        self.assertIsNotNone(self._tracker()._segment_map)

    def test_segment_map_always_built(self):
        """A segment map is always built, regardless of whether alnum sequences differ."""
        from pipecat.utils.context.text_segment_map import TextSegmentMap

        tracker = WordCompletionTracker("hello world")
        self.assertIsInstance(tracker._segment_map, TextSegmentMap)

    # --- suppress_in_context ---

    def test_suppress_false_before_transformed_segment(self):
        """Words before the transformed segment are not suppressed."""
        tracker = self._tracker()
        self._advance(tracker, "Your", "balance", "is")
        self.assertFalse(tracker.suppress_in_context())

    def test_suppress_true_mid_transformed_segment(self):
        """'five' is mid-flight inside the '$5,' segment — must be suppressed."""
        tracker = self._tracker()
        self._advance(tracker, "Your", "balance", "is", "five")
        self.assertTrue(tracker.suppress_in_context())

    def test_suppress_false_when_transformed_segment_completes(self):
        """'dollars,' completes the segment — must not be suppressed."""
        tracker = self._tracker()
        self._advance(tracker, "Your", "balance", "is", "five", "dollars,")
        self.assertFalse(tracker.suppress_in_context())

    def test_suppress_false_for_words_after_transform(self):
        """Words after the transformed segment are not suppressed."""
        tracker = self._tracker()
        self._advance(tracker, "Your", "balance", "is", "five", "dollars,", "due")
        self.assertFalse(tracker.suppress_in_context())

    def test_suppress_false_after_reset(self):
        """reset() clears segment map state so suppress_in_context returns False."""
        tracker = self._tracker()
        self._advance(tracker, "Your", "balance", "is", "five")
        tracker.reset()
        self.assertFalse(tracker.suppress_in_context())

    # --- user-facing cursor alignment ---

    def test_user_facing_pos_held_during_transformed_segment(self):
        """user_facing_pos must not advance while 'five' is in the transformed segment."""
        tracker = self._tracker()
        self._advance(tracker, "Your", "balance", "is")
        pos_after_seg1 = tracker._user_facing_pos
        tracker.add_word_and_check_complete("five")
        self.assertEqual(tracker._user_facing_pos, pos_after_seg1)

    def test_user_facing_pos_jumps_when_segment_completes(self):
        """user_facing_pos jumps to end of '$5,' after 'dollars,' is processed."""
        tracker = self._tracker()
        self._advance(tracker, "Your", "balance", "is", "five")
        pos_before = tracker._user_facing_pos
        tracker.add_word_and_check_complete("dollars,")
        expected = _BILLING_UF.index("$5,") + len("$5,")  # 16 + 3 = 19
        self.assertEqual(tracker._user_facing_pos, expected)
        self.assertGreater(tracker._user_facing_pos, pos_before)

    def test_accumulated_user_facing_after_transform_segment(self):
        """get_accumulated_user_facing_text() equals 'Your balance is $5,' after 'dollars,'."""
        tracker = self._tracker()
        self._advance(tracker, "Your", "balance", "is", "five", "dollars,")
        self.assertEqual(tracker.get_accumulated_user_facing_text(), "Your balance is $5,")

    def test_remaining_user_facing_after_transform_segment(self):
        """get_remaining_user_facing_text() starts with 'due on 3/15.' after 'dollars,'."""
        tracker = self._tracker()
        self._advance(tracker, "Your", "balance", "is", "five", "dollars,")
        remaining = tracker.get_remaining_user_facing_text(strip=True)
        self.assertTrue(remaining.startswith("due on 3/15."), remaining)
        self.assertIn("555-1234.", remaining)

    def test_accumulated_plus_remaining_reconstructs_user_facing(self):
        """Accumulated + remaining (strip=False) reconstructs the full user_facing_text."""
        tracker = self._tracker()
        self._advance(tracker, "Your", "balance", "is", "five", "dollars,")
        acc = tracker.get_accumulated_user_facing_text()
        rem = tracker.get_remaining_user_facing_text(strip=False)
        self.assertEqual(acc + rem, _BILLING_UF)

    # --- completion ---

    def test_non_completing_words_return_false(self):
        """All words except the last return False from add_word_and_check_complete."""
        tracker = self._tracker()
        for word in _BILLING_WORDS[:-1]:
            self.assertFalse(
                tracker.add_word_and_check_complete(word), f"word '{word}' should not complete"
            )

    def test_last_word_completes(self):
        """The final word '555-1234.' completes the tracker."""
        tracker = self._tracker()
        for word in _BILLING_WORDS[:-1]:
            tracker.add_word_and_check_complete(word)
        self.assertTrue(tracker.add_word_and_check_complete(_BILLING_WORDS[-1]))

    def test_full_sentence_accumulated_user_facing_equals_original(self):
        """After all words, accumulated user_facing_text equals the original string."""
        tracker = self._tracker()
        for word in _BILLING_WORDS:
            tracker.add_word_and_check_complete(word)
        self.assertEqual(tracker.get_accumulated_user_facing_text(), _BILLING_UF)

    # --- llm_text attribution ---

    def test_mid_segment_llm_consumed_is_none(self):
        """'five' is in a transformed segment — llm_consumed must be None (suppressed)."""
        tracker = self._tracker(llm_text=_BILLING_UF)
        self._advance(tracker, "Your", "balance", "is")
        tracker.add_word_and_check_complete("five")
        self.assertIsNone(tracker.get_llm_consumed())

    def test_completing_word_llm_consumed_is_original_segment(self):
        """'dollars,' completing the segment carries '$5,' as llm_consumed."""
        tracker = self._tracker(llm_text=_BILLING_UF)
        self._advance(tracker, "Your", "balance", "is", "five")
        tracker.add_word_and_check_complete("dollars,")
        self.assertEqual(tracker.get_llm_consumed(), "$5,")

    def test_unchanged_word_llm_consumed_matches_word(self):
        """An unchanged word's llm_consumed contains that word."""
        tracker = self._tracker(llm_text=_BILLING_UF)
        tracker.add_word_and_check_complete("Your")
        llm = tracker.get_llm_consumed()
        self.assertIsNotNone(llm)
        self.assertIn("Your", llm)

    def test_post_transform_word_llm_consumed_matches_word(self):
        """A word after the transformed segment has a valid llm_consumed."""
        tracker = self._tracker(llm_text=_BILLING_UF)
        self._advance(tracker, "Your", "balance", "is", "five", "dollars,")
        tracker.add_word_and_check_complete("due")
        llm = tracker.get_llm_consumed()
        self.assertIsNotNone(llm)
        self.assertIn("due", llm)


class TestWordCompletionTrackerTransformAtEndOfUtterance(unittest.TestCase):
    """Context attribution when a transformed segment falls at the end of an utterance.

    When a text transform expands a token (e.g. "$5" → "five dollars") and the
    transformed span is the last thing spoken, the final TTS word ("dollars")
    triggers the is_complete branch. That branch sweeps the remaining llm_text
    ("$5") but then validates that the spoken word ("dollars") appears in the
    sweep — which it doesn't. The sweep must be kept because "dollars" is the
    expanded form of "$5", not a word that needs to appear verbatim in the
    original.
    """

    def test_llm_consumed_preserved_when_final_word_completes_transformed_segment(self):
        """llm_consumed must be the original token, not None, when the utterance ends on a transform."""
        tracker = WordCompletionTracker(
            "Your total is five dollars",  # post-transform TTS text
            llm_text="Your total is $5",  # original LLM text
            user_facing_text="Your total is $5",
        )
        tracker.add_word_and_check_complete("Your")
        tracker.add_word_and_check_complete("total")
        tracker.add_word_and_check_complete("is")
        tracker.add_word_and_check_complete("five")  # mid-transform, suppressed
        result = tracker.add_word_and_check_complete("dollars")  # completes transform + utterance

        self.assertTrue(result, "tracker should be complete after 'dollars'")
        self.assertIsNotNone(
            tracker.get_llm_consumed(),
            "llm_consumed must not be None when the final word completes a transformed segment",
        )
        self.assertEqual(tracker.get_llm_consumed(), "$5")

    def test_llm_consumed_correct_for_single_word_transform_at_end(self):
        """Single-word transform ending the utterance: llm_consumed is the original token."""
        tracker = WordCompletionTracker(
            "Price is five dollars",
            llm_text="Price is $5",
            user_facing_text="Price is $5",
        )
        tracker.add_word_and_check_complete("Price")
        tracker.add_word_and_check_complete("is")
        tracker.add_word_and_check_complete("five")
        result = tracker.add_word_and_check_complete("dollars")

        self.assertTrue(result)
        self.assertIsNotNone(tracker.get_llm_consumed())
        self.assertEqual(tracker.get_llm_consumed(), "$5")

    def test_transform_at_end_with_llm_tags_sweeps_closing_tag(self):
        """Transform at end with surrounding XML tags: closing tag must be swept into llm_consumed."""
        tracker = WordCompletionTracker(
            "Total is fifty percent",  # "50%" → "fifty percent"
            llm_text="<price>Total is 50%</price>",
            user_facing_text="Total is 50%",
        )
        tracker.add_word_and_check_complete("Total")
        tracker.add_word_and_check_complete("is")
        tracker.add_word_and_check_complete("fifty")
        result = tracker.add_word_and_check_complete("percent")

        self.assertTrue(result)
        self.assertIsNotNone(tracker.get_llm_consumed())
        self.assertIn("50%", tracker.get_llm_consumed())

    def test_mid_sentence_transform_llm_consumed_is_unaffected(self):
        """Mid-sentence transform behaviour must be preserved alongside the end-of-utterance fix."""
        tracker = WordCompletionTracker(
            "Your balance is five dollars due now",
            llm_text="Your balance is $5 due now",
            user_facing_text="Your balance is $5 due now",
        )
        tracker.add_word_and_check_complete("Your")
        tracker.add_word_and_check_complete("balance")
        tracker.add_word_and_check_complete("is")
        tracker.add_word_and_check_complete("five")
        self.assertIsNone(tracker.get_llm_consumed())  # suppressed mid-transform
        tracker.add_word_and_check_complete("dollars")
        self.assertEqual(tracker.get_llm_consumed(), "$5")  # segment completes
        tracker.add_word_and_check_complete("due")
        self.assertIsNotNone(tracker.get_llm_consumed())
        tracker.add_word_and_check_complete("now")
        self.assertTrue(tracker.is_complete)


class TestWordCompletionTrackerTokenChangingReplacements(unittest.TestCase):
    """Whether get_llm_consumed() preserves the original text when a replacement
    changes tokenization or case instead of falling back to the spoken word.

    A replacement that splits one word into several (e.g. ``"BODYPUMP"`` ->
    ``"body pump"``) is tracked as a transformed segment: intermediate words
    are suppressed (``get_llm_consumed()`` returns None, mirroring how
    currency expansion already behaves) and the word that completes the
    segment carries the full original text. A replacement that only changes
    case or the connector between words (e.g. ``"SQL"`` -> ``"sql"``, or
    ``"BODYPUMP"`` -> ``"body-pump"``) keeps proportional, per-word tracking,
    but is validated case- and connector-insensitively so it isn't discarded.
    Single-word-to-single-word replacements that change the normalized alnum
    length (e.g. "leisure" -> "lezher") are unaffected and are included here as
    passing control cases.
    """

    def test_word_splitting_replacement_commits_original_on_completion(self):
        # "BODYPUMP" -> "body pump": audio is correct; the segment is tracked
        # atomically, so "body" is suppressed and "pump" carries the full
        # original word, matching how currency expansion already behaves.
        sentence = "Try BODYPUMP on Monday morning."
        tts_text = "Try body pump on Monday morning."
        tracker = WordCompletionTracker(tts_text, llm_text=sentence, user_facing_text=sentence)

        tracker.add_word_and_check_complete("Try")
        tracker.add_word_and_check_complete("body")
        self.assertIsNone(tracker.get_llm_consumed())  # suppressed mid-transform
        self.assertTrue(tracker.suppress_in_context())

        tracker.add_word_and_check_complete("pump")
        self.assertEqual(tracker.get_llm_consumed(), "BODYPUMP")
        self.assertFalse(tracker.suppress_in_context())

        for word in ["on", "Monday", "morning."]:
            tracker.add_word_and_check_complete(word)
        self.assertTrue(tracker.is_complete)

    def test_case_only_replacement_is_not_discarded(self):
        # "SQL" -> "sql": same single-token structure, only case differs. The
        # span-containment check is case-insensitive, so it validates.
        sentence = "Contact SQL support today."
        tts_text = "Contact sql support today."
        tracker = WordCompletionTracker(tts_text, llm_text=sentence, user_facing_text=sentence)

        tracker.add_word_and_check_complete("Contact")
        tracker.add_word_and_check_complete("sql")
        self.assertEqual(tracker.get_llm_consumed(), "SQL")
        tracker.add_word_and_check_complete("support")
        tracker.add_word_and_check_complete("today.")
        self.assertTrue(tracker.is_complete)

    def test_hyphenated_single_token_replacement_is_not_discarded(self):
        # "BODYPUMP" -> "body-pump": single token on both sides, only case+shape differ.
        sentence = "Try BODYPUMP on Monday morning."
        tts_text = "Try body-pump on Monday morning."
        tracker = WordCompletionTracker(tts_text, llm_text=sentence, user_facing_text=sentence)

        tracker.add_word_and_check_complete("Try")
        tracker.add_word_and_check_complete("body-pump")
        self.assertEqual(tracker.get_llm_consumed(), "BODYPUMP")

    def test_accumulated_llm_text_matches_original_despite_split(self):
        """The cursor ends up past the full original sentence once the frame
        completes, even though the replacement split one word into two."""
        sentence = "Try BODYPUMP on Monday morning."
        tts_text = "Try body pump on Monday morning."
        tracker = WordCompletionTracker(tts_text, llm_text=sentence, user_facing_text=sentence)
        for word in tts_text.split():
            tracker.add_word_and_check_complete(word)
        self.assertEqual(tracker.get_accumulated_llm_text(), sentence)

    def test_single_word_case_change_with_different_length_still_works(self):
        """Control case: "HIIT" -> "hit" differs in alnum length, so it takes
        the atomic transformed-segment path regardless of case."""
        sentence = "We run HIIT classes on Tuesday."
        tts_text = "We run hit classes on Tuesday."
        tracker = WordCompletionTracker(tts_text, llm_text=sentence, user_facing_text=sentence)
        for word in ["We", "run", "hit"]:
            tracker.add_word_and_check_complete(word)
        self.assertIn("HIIT", tracker.get_llm_consumed())
        for word in ["classes", "on", "Tuesday."]:
            tracker.add_word_and_check_complete(word)
        self.assertTrue(tracker.is_complete)

    def test_single_word_pronunciation_replacement_still_works(self):
        """Control case: a 1-to-1 respelling ("leisure" -> "lezher") that
        differs in alnum length maps back to the original word correctly."""
        sentence = "The leisure centre opens at six."
        tts_text = "The lezher centre opens at six."
        tracker = WordCompletionTracker(tts_text, llm_text=sentence, user_facing_text=sentence)
        for word in ["The", "lezher"]:
            tracker.add_word_and_check_complete(word)
        self.assertIn("leisure", tracker.get_llm_consumed())

    def test_inline_ipa_tag_does_not_shift_next_word_boundary(self):
        """An inline IPA substitution ("leisure" -> "<<l|ɛ|ʒ|ə|r>>") normalizes
        to no alnum content on the TTS side, since alnum_only()'s tag-stripping
        regex treats the double angle brackets as a single (malformed) tag.
        That must not corrupt the word boundary of the following word."""
        sentence = "The leisure centre opens at six."
        tts_text = "The <<l|ɛ|ʒ|ə|r>> centre opens at six."
        tracker = WordCompletionTracker(tts_text, llm_text=sentence, user_facing_text=sentence)

        tracker.add_word_and_check_complete("The")
        tracker.add_word_and_check_complete("<<l|ɛ|ʒ|ə|r>>")
        tracker.add_word_and_check_complete("centre")
        self.assertEqual(
            tracker.get_llm_consumed(),
            "centre",
            "the word following an inline IPA substitution must keep its own span, "
            "not have letters stolen from it",
        )


class TestWordCompletionTrackerSpaceBeforePunctuation(unittest.TestCase):
    """Typography that separates a word from its terminal punctuation by a space.

    French (and other locales) put a space before ``?`` ``!`` ``:`` ``;`` --
    e.g. "Comment ça va ?". advance_by_alnums stops at that space, so once the
    final alnum word is spoken the cursor must still be snapped to end-of-text:
    otherwise the remaining text never empties, the segment stays "in-progress"
    forever, and RTVI clients that commit captions on the "completed" status
    drop the sentence when the next one begins.
    """

    def test_question_mark_completes_and_empties_remaining(self):
        tracker = WordCompletionTracker("Comment ça va ?")
        tracker.add_word_and_check_complete("Comment")
        tracker.add_word_and_check_complete("ça")
        self.assertFalse(tracker.add_word_and_check_complete("va"))
        self.assertEqual(tracker.get_remaining_user_facing_text(strip=False), " ?")
        self.assertEqual(tracker.get_accumulated_user_facing_text(), "Comment ça va")
        self.assertTrue(tracker.add_word_and_check_complete("?"))

    def test_exclamation_mark_completes_and_empties_remaining(self):
        tracker = WordCompletionTracker("Bonjour !")
        self.assertFalse(tracker.add_word_and_check_complete("Bonjour"))
        self.assertEqual(tracker.get_remaining_user_facing_text(strip=False), " !")
        self.assertEqual(tracker.get_accumulated_user_facing_text(), "Bonjour")
        self.assertTrue(tracker.add_word_and_check_complete("!"))

    def test_no_break_space_before_question_mark(self):
        tracker = WordCompletionTracker("Ça va ?")
        tracker.add_word_and_check_complete("Ça")
        self.assertFalse(tracker.add_word_and_check_complete("va"))
        self.assertEqual(tracker.get_remaining_user_facing_text(strip=False), " ?")
        self.assertEqual(tracker.get_accumulated_user_facing_text(), "Ça va")
        self.assertTrue(tracker.add_word_and_check_complete(" ?"))

    def test_user_facing_text_carries_trailing_mark(self):
        tracker = WordCompletionTracker(
            "Comment ça va ?",
            user_facing_text="Comment ça va ?",
        )
        tracker.add_word_and_check_complete("Comment")
        tracker.add_word_and_check_complete("ça")
        self.assertFalse(tracker.add_word_and_check_complete("va"))
        self.assertEqual(tracker.get_accumulated_user_facing_text(), "Comment ça va")
        self.assertTrue(tracker.add_word_and_check_complete("?"))

    def test_english_trailing_punctuation_unchanged(self):
        """The no-space English case still completes exactly as before."""
        tracker = WordCompletionTracker("How are you?")
        tracker.add_word_and_check_complete("How")
        tracker.add_word_and_check_complete("are")
        self.assertTrue(tracker.add_word_and_check_complete("you"))
        self.assertEqual(tracker.get_remaining_user_facing_text(strip=False), "")
        self.assertEqual(tracker.get_accumulated_user_facing_text(), "How are you?")

    def test_mid_sentence_colon_drains_immediately(self):
        """A separated ``:`` mid-sentence appears in the caption as soon as it is spoken.

        Unlike a terminal mark, a mid-sentence ``:`` (or ``;``) is followed by
        more content in the same segment, so the cursor must advance past it on
        its own word rather than lagging until the next alnum word sweeps by.
        """
        tracker = WordCompletionTracker("Attention : ceci est un test")
        tracker.add_word_and_check_complete("Attention")
        self.assertEqual(tracker.get_accumulated_user_facing_text(), "Attention")
        tracker.add_word_and_check_complete(":")
        self.assertEqual(tracker.get_accumulated_user_facing_text(), "Attention :")
        tracker.add_word_and_check_complete("ceci")
        self.assertEqual(tracker.get_accumulated_user_facing_text(), "Attention : ceci")

    def test_multi_sentence_question_mark_drains_immediately(self):
        """A separated ``?`` between two sentences in one chunk drains on its own word."""
        tracker = WordCompletionTracker("Comment ça va ? Bien merci.")
        for word in ("Comment", "ça", "va"):
            tracker.add_word_and_check_complete(word)
        self.assertEqual(tracker.get_accumulated_user_facing_text(), "Comment ça va")
        self.assertFalse(tracker.add_word_and_check_complete("?"))
        self.assertEqual(tracker.get_accumulated_user_facing_text(), "Comment ça va ?")
        tracker.add_word_and_check_complete("Bien")
        self.assertEqual(tracker.get_accumulated_user_facing_text(), "Comment ça va ? Bien")


class TestWordCompletionTrackerAddedTerminalPunctuation(unittest.TestCase):
    """Some TTS providers append terminal punctuation absent from the source text.

    e.g. reading a multi-line list of options, a provider may speak each line as
    its own sentence and report a word-timestamp word like "account." even though
    the source text has "account" followed by a newline, not a period. Without
    tolerating this, the tracker permanently desyncs on the first such word and
    every later word is rejected too.
    """

    SENTENCE = (
        "To better assist you, please choose one of the following options:\n\n"
        "        A. I need help with my account\n"
        "        B. I have a question about billing\n"
        "        C. I need technical support\n\n"
        "        Which option fits your needs best?"
    )

    # Words as Cartesia (and similar providers) report them: a period appended
    # to the last word of each list line, which the source text does not have.
    TTS_WORDS = [
        "To",
        "better",
        "assist",
        "you,",
        "please",
        "choose",
        "one",
        "of",
        "the",
        "following",
        "options:",
        "A.",
        "I",
        "need",
        "help",
        "with",
        "my",
        "account.",
        "B.",
        "I",
        "have",
        "a",
        "question",
        "about",
        "billing.",
        "C.",
        "I",
        "need",
        "technical",
        "support.",
        "Which",
        "option",
        "fits",
        "your",
        "needs",
        "best?",
    ]

    def test_all_words_recognised_despite_added_period(self):
        """No word should be rejected just because the TTS added a period."""
        tracker = WordCompletionTracker(
            self.SENTENCE, llm_text=self.SENTENCE, user_facing_text=self.SENTENCE
        )
        for word in self.TTS_WORDS:
            self.assertTrue(
                tracker.word_belongs_here(word),
                f"word {word!r} should be recognised despite the added period",
            )
            tracker.add_word_and_check_complete(word)

    def test_completes_after_last_word(self):
        """The tracker must reach completion once the final word arrives."""
        tracker = WordCompletionTracker(
            self.SENTENCE, llm_text=self.SENTENCE, user_facing_text=self.SENTENCE
        )
        for word in self.TTS_WORDS[:-1]:
            self.assertFalse(tracker.add_word_and_check_complete(word))
        self.assertTrue(tracker.add_word_and_check_complete(self.TTS_WORDS[-1]))

    def test_no_force_complete_desync(self):
        """Once desynced, every later word used to fail too -- verify recovery.

        The bug produced a permanent desync: the first mismatched word forced
        the segment map's cursor to stall, so every subsequent word was also
        rejected as not belonging. Asserting on the middle-of-list words (not
        just the last) guards against a fix that only patches the first hop.
        """
        tracker = WordCompletionTracker(
            self.SENTENCE, llm_text=self.SENTENCE, user_facing_text=self.SENTENCE
        )
        for word in self.TTS_WORDS[:17]:  # up to "my", just before "account."
            tracker.add_word_and_check_complete(word)
        for word in self.TTS_WORDS[17:]:  # "account." onward
            self.assertTrue(
                tracker.word_belongs_here(word),
                f"word {word!r} incorrectly rejected after the 'account.' hop",
            )
            tracker.add_word_and_check_complete(word)


class TestWordCompletionTrackerCaseFolding(unittest.TestCase):
    """Some TTS providers lowercase a word in word-timestamp events.

    e.g. an acronym like "SQL" in the source text may be reported back as
    "sql". Without tolerating this, the tracker desyncs the same way it did
    for added terminal punctuation.
    """

    SENTENCE = "Please open the SQL database now."
    TTS_WORDS = ["Please", "open", "the", "sql", "database", "now."]

    def test_all_words_recognised_despite_case_difference(self):
        tracker = WordCompletionTracker(self.SENTENCE)
        for word in self.TTS_WORDS:
            self.assertTrue(
                tracker.word_belongs_here(word),
                f"word {word!r} should be recognised despite the case difference",
            )
            tracker.add_word_and_check_complete(word)

    def test_completes_after_last_word(self):
        tracker = WordCompletionTracker(self.SENTENCE)
        for word in self.TTS_WORDS[:-1]:
            self.assertFalse(tracker.add_word_and_check_complete(word))
        self.assertTrue(tracker.add_word_and_check_complete(self.TTS_WORDS[-1]))


class TestWordCompletionTrackerAccentFolding(unittest.TestCase):
    """Some TTS providers strip diacritics from a word in word-timestamp events.

    e.g. "café" in the source text may be reported back as "cafe". Without
    tolerating this, the tracker desyncs the same way it did for added
    terminal punctuation.
    """

    SENTENCE = "Bienvenue au café parisien."
    TTS_WORDS = ["Bienvenue", "au", "cafe", "parisien."]

    def test_all_words_recognised_despite_accent_difference(self):
        tracker = WordCompletionTracker(self.SENTENCE)
        for word in self.TTS_WORDS:
            self.assertTrue(
                tracker.word_belongs_here(word),
                f"word {word!r} should be recognised despite the accent difference",
            )
            tracker.add_word_and_check_complete(word)

    def test_completes_after_last_word(self):
        tracker = WordCompletionTracker(self.SENTENCE)
        for word in self.TTS_WORDS[:-1]:
            self.assertFalse(tracker.add_word_and_check_complete(word))
        self.assertTrue(tracker.add_word_and_check_complete(self.TTS_WORDS[-1]))

    def test_accented_word_keeps_its_accent_in_the_attributed_span(self):
        """The span carries the LLM's spelling, not the provider's folded one."""
        tracker = WordCompletionTracker(
            self.SENTENCE, llm_text=self.SENTENCE, user_facing_text=self.SENTENCE
        )
        for word in self.TTS_WORDS[:2]:
            tracker.add_word_and_check_complete(word)
        tracker.add_word_and_check_complete("cafe")
        self.assertEqual(tracker.get_llm_consumed(), "café")


class TestForceCompleteAttributesTaggedRemainder(unittest.TestCase):
    """A force-completed slot keeps the LLM tags on its unspoken remainder.

    The remaining TTS text carries synthesis tags (``<spell>``) and the remaining
    LLM text carries pattern delimiters (``<card>``). They differ by construction,
    so the remainder must be attributed on position alone.
    """

    TTS_TEXT = "<spell>4111 1111 1111 1111</spell>"
    LLM_TEXT = "<card>4111 1111 1111 1111</card>"
    USER_FACING = "4111 1111 1111 1111"

    def test_remainder_carries_the_llm_delimiters(self):
        tracker = WordCompletionTracker(
            self.TTS_TEXT, llm_text=self.LLM_TEXT, user_facing_text=self.USER_FACING
        )
        tracker.add_word_and_check_complete("4111")
        self.assertTrue(tracker.add_word_and_check_complete("WRONG"))
        self.assertEqual(tracker.get_llm_consumed(), "1111 1111 1111</card>")


class TestTextNoWordArrivesFor(unittest.TestCase):
    """Markup occupies a segment of its own and no word-timestamp event names one,
    so once everything speakable has been spoken the frame takes what is left --
    otherwise a tag ending a frame is missing from the turn for good.
    """

    def test_tag_closing_the_frame_is_included(self):
        text = 'Hello there <break time="1s"/>'
        tracker = WordCompletionTracker(text, llm_text=text, user_facing_text=text)
        for word in ["Hello", "there"]:
            tracker.add_word_and_check_complete(word)
        self.assertEqual(tracker.get_accumulated_user_facing_text(), text)
        self.assertEqual(tracker.get_remaining_user_facing_text(), "")

    def test_tag_between_the_last_word_and_its_period_is_included(self):
        text = 'Hello there <break time="1s"/>.'
        tracker = WordCompletionTracker(text, llm_text=text, user_facing_text=text)
        for word in ["Hello", "there."]:
            tracker.add_word_and_check_complete(word)
        self.assertEqual(tracker.get_accumulated_user_facing_text(), text)

    def test_tag_mid_frame_is_included(self):
        text = "Hello <break/> there"
        tracker = WordCompletionTracker(text, llm_text=text, user_facing_text=text)
        for word in ["Hello", "there"]:
            tracker.add_word_and_check_complete(word)
        self.assertEqual(tracker.get_accumulated_user_facing_text(), text)

    def test_a_word_still_to_come_holds_the_cursor(self):
        """The frame only takes the rest once it is genuinely finished."""
        text = 'Hello <break time="1s"/> there'
        tracker = WordCompletionTracker(text, llm_text=text, user_facing_text=text)
        self.assertFalse(tracker.add_word_and_check_complete("Hello"))
        self.assertNotEqual(tracker.get_accumulated_user_facing_text(), text)

    def test_a_token_running_into_the_next_frame_still_splits(self):
        """Taking the rest of the frame happens on completion, which is also when a
        straddling token is split, so the two must not interfere: the frame keeps
        its own part and the next frame still receives the remainder.
        """
        text = "Say <break/> ABC"
        tracker = WordCompletionTracker(text, llm_text=text, user_facing_text=text)
        tracker.add_word_and_check_complete("Say")
        self.assertTrue(tracker.add_word_and_check_complete("ABCNext"))
        self.assertEqual(tracker.get_word_for_frame(), "ABC")
        self.assertEqual(tracker.get_overflow_word(), "Next")
        self.assertEqual(tracker.get_accumulated_user_facing_text(), text)

    def test_punctuation_the_text_sets_off_still_waits_for_its_token(self):
        """French "va ?" is reported as its own token, so the frame is not finished
        until it lands and must not sweep the mark up early.
        """
        text = "Comment ça va ?"
        tracker = WordCompletionTracker(text, llm_text=text, user_facing_text=text)
        for word in ["Comment", "ça", "va"]:
            self.assertFalse(tracker.add_word_and_check_complete(word))
        self.assertNotIn("?", tracker.get_accumulated_user_facing_text())
        self.assertTrue(tracker.add_word_and_check_complete("?"))
        self.assertEqual(tracker.get_accumulated_user_facing_text(), text)


# ---------------------------------------------------------------------------
# Resync: a provider garbles one token, then carries on correctly
# ---------------------------------------------------------------------------


class TestWordCompletionTrackerResync(unittest.TestCase):
    """A token matching nothing at the cursor, followed by one that matches ahead.

    A garbled token is not this frame's text and must not be attributed to it. The
    frame recovers on a later token, found a short way past the cursor -- the text
    skipped in between never gets an event of its own, so the word that resyncs
    carries it.

    Neither the caller nor the frame has to know which case it is in.
    :meth:`word_belongs_here` accepts a word anywhere within reach of the cursor,
    and consuming it takes everything up to it, so a garbled token costs the frame
    nothing but its own event.
    """

    SENTENCE = "This is how it is supposed to work"

    def _tracker(self, llm_text=None):
        """A tracker three words in, with " it is supposed to work" left to speak."""
        tracker = WordCompletionTracker(self.SENTENCE, llm_text=llm_text)
        for word in ("This", "is", "how"):
            tracker.add_word_and_check_complete(word)
        return tracker

    def test_garbled_token_belongs_nowhere(self):
        tracker = self._tracker()
        self.assertFalse(tracker.word_belongs_here("ity"))

    def test_rejected_token_leaves_the_cursor_untouched(self):
        tracker = self._tracker()
        tracker.word_belongs_here("ity")
        self.assertEqual(tracker.get_remaining_tts_text(), "it is supposed to work")
        self.assertEqual(tracker.get_accumulated_user_facing_text(), "This is how")

    def test_resyncing_word_belongs_here(self):
        tracker = self._tracker()
        self.assertTrue(tracker.word_belongs_here("ís"))

    def test_resyncing_word_carries_the_text_it_skipped(self):
        tracker = self._tracker()
        tracker.add_word_and_check_complete("ís")
        self.assertEqual(tracker.get_word_for_frame(), "it is")

    def test_resync_attributes_the_skipped_llm_text(self):
        tracker = self._tracker(llm_text=self.SENTENCE)
        tracker.add_word_and_check_complete("ís")
        self.assertEqual(tracker.get_llm_consumed(), "it is")

    def test_progress_covers_the_skipped_text(self):
        tracker = self._tracker()
        tracker.add_word_and_check_complete("ís")
        self.assertEqual(tracker.get_accumulated_user_facing_text(), "This is how it is")
        self.assertEqual(tracker.get_remaining_user_facing_text(), "supposed to work")

    def test_frame_completes_normally_after_a_resync(self):
        tracker = self._tracker()
        tracker.add_word_and_check_complete("ís")
        for word in ("supposed", "to"):
            self.assertTrue(tracker.word_belongs_here(word), f"{word!r} should belong")
            self.assertFalse(tracker.add_word_and_check_complete(word))
        self.assertTrue(tracker.add_word_and_check_complete("work"))
        self.assertEqual(tracker.get_remaining_tts_text(), "")

    def test_lookahead_places_only_whole_words(self):
        """Resyncing is error recovery, so a partial prefix is not enough to
        anchor on -- only a token covering a whole word may skip text.
        """
        tracker = self._tracker()
        self.assertFalse(tracker.word_belongs_here("supp"))
        self.assertTrue(tracker.word_belongs_here("supposed"))

    def test_word_further_ahead_sweeps_everything_before_it(self):
        tracker = self._tracker()
        tracker.add_word_and_check_complete("supposed")
        self.assertEqual(tracker.get_word_for_frame(), "it is supposed")

    def test_foreign_word_is_never_placed(self):
        tracker = self._tracker()
        self.assertFalse(tracker.word_belongs_here("banana"))

    def test_lookahead_reach_is_bounded(self):
        """Recovery spans a garbled token or two, not an arbitrary jump: a word
        matching far down the sentence is a coincidence, not a resync.
        """
        tracker = WordCompletionTracker(self.SENTENCE)
        tracker.add_word_and_check_complete("This")
        self.assertFalse(tracker.word_belongs_here("work"))

    def test_a_word_at_the_cursor_is_placed_without_sweeping(self):
        tracker = self._tracker()
        tracker.add_word_and_check_complete("it")
        self.assertEqual(tracker.get_word_for_frame(), "it")


class TestWordCompletionTrackerResyncWithSymbols(unittest.TestCase):
    """Symbols inside the span a resync sweeps up.

    Brackets and arrows never arrive as word events of their own here, so they
    reach the frame only by riding along with the word that resyncs.
    """

    def test_brackets_around_the_skipped_word_are_swept_up(self):
        text = "This is how (it) is supposed to work"
        tracker = WordCompletionTracker(text, llm_text=text)
        for word in ("This", "is", "how"):
            tracker.add_word_and_check_complete(word)

        self.assertFalse(tracker.word_belongs_here("ity"))
        tracker.add_word_and_check_complete("ís")
        self.assertEqual(tracker.get_word_for_frame(), "(it) is")
        self.assertEqual(tracker.get_llm_consumed(), "(it) is")

    def test_arrow_between_the_skipped_word_and_the_match_is_swept_up(self):
        text = "This is how it → is supposed to work"
        tracker = WordCompletionTracker(text, llm_text=text)
        for word in ("This", "is", "how"):
            tracker.add_word_and_check_complete(word)

        tracker.add_word_and_check_complete("ís")
        self.assertEqual(tracker.get_word_for_frame(), "it → is")
        self.assertEqual(tracker.get_accumulated_user_facing_text(), "This is how it → is")

    def test_a_symbol_token_still_takes_the_symbol_path(self):
        """A token with nothing to match on is judged by the symbol rule, which
        lookahead must leave alone.
        """
        text = "This is how it → is supposed to work"
        tracker = WordCompletionTracker(text, llm_text=text)
        for word in ("This", "is", "how", "it"):
            tracker.add_word_and_check_complete(word)
        self.assertTrue(tracker.word_belongs_here("-"))


class TestWordCompletionTrackerResyncWithTags(unittest.TestCase):
    """Resyncing in a frame that also carries synthesis and LLM markup.

    The tags are their own segment, so a resync in the text after them has to keep
    the LLM cursor -- already past the ``</card>`` written against ``4111`` -- in
    step.
    """

    TTS = "Call <spell>4111</spell> when it is ready"
    LLM = "Call <card>4111</card> when it is ready"
    USER_FACING = "Call 4111 when it is ready"

    def _tracker(self):
        tracker = WordCompletionTracker(
            self.TTS, llm_text=self.LLM, user_facing_text=self.USER_FACING
        )
        for word in ("Call", "4111"):
            tracker.add_word_and_check_complete(word)
        return tracker

    def test_garbled_token_after_the_tag_belongs_nowhere(self):
        tracker = self._tracker()
        self.assertFalse(tracker.word_belongs_here("whenx"))

    def test_resync_after_the_tag_sweeps_the_skipped_words(self):
        tracker = self._tracker()
        tracker.add_word_and_check_complete("ís")
        self.assertEqual(tracker.get_word_for_frame(), "when it is")

    def test_the_closing_tag_goes_into_context_with_the_word_it_touches(self):
        tracker = WordCompletionTracker(
            self.TTS, llm_text=self.LLM, user_facing_text=self.USER_FACING
        )
        tracker.add_word_and_check_complete("Call")
        tracker.add_word_and_check_complete("4111")
        self.assertEqual(tracker.get_llm_consumed(), "<card>4111</card>")

    def test_resync_after_the_tag_carries_the_skipped_words_into_context(self):
        tracker = self._tracker()
        tracker.add_word_and_check_complete("ís")
        self.assertEqual(tracker.get_llm_consumed(), "when it is")

    def test_progress_skips_the_tag_it_never_shows(self):
        tracker = self._tracker()
        tracker.add_word_and_check_complete("ís")
        self.assertEqual(tracker.get_accumulated_user_facing_text(), "Call 4111 when it is")

    def test_frame_completes_normally_after_the_resync(self):
        tracker = self._tracker()
        tracker.add_word_and_check_complete("ís")
        self.assertTrue(tracker.add_word_and_check_complete("ready"))

    def test_lookahead_does_not_reach_past_a_transformed_span(self):
        """A rewritten span lands all at once, so there is no honest position on
        its far side to resync to. Whatever follows it waits for force-complete.
        """
        tracker = WordCompletionTracker(
            self.TTS, llm_text=self.LLM, user_facing_text=self.USER_FACING
        )
        tracker.add_word_and_check_complete("Call")
        self.assertFalse(tracker.word_belongs_here("ís"))


class TestWordCompletionTrackerResyncInsideTransform(unittest.TestCase):
    """Resyncing within a rewritten span, which lands all at once.

    The span's spoken words are what the resync steps over, so the word that
    finishes it still attributes the whole span to the text the LLM wrote.
    """

    TTS = "Your balance is five dollars, due on 3/15."
    ORIGINAL = "Your balance is $5, due on 3/15."

    def _tracker(self):
        tracker = WordCompletionTracker(
            self.TTS, llm_text=self.ORIGINAL, user_facing_text=self.ORIGINAL
        )
        for word in ("Your", "balance", "is"):
            tracker.add_word_and_check_complete(word)
        return tracker

    def test_garbled_word_inside_the_span_belongs_nowhere(self):
        tracker = self._tracker()
        self.assertFalse(tracker.word_belongs_here("fivex"))

    def test_resync_emits_the_spoken_form_it_stepped_over(self):
        tracker = self._tracker()
        tracker.add_word_and_check_complete("dollars,")
        self.assertEqual(tracker.get_word_for_frame(), "five dollars,")

    def test_resync_completing_the_span_attributes_the_original(self):
        tracker = self._tracker()
        tracker.add_word_and_check_complete("dollars,")
        self.assertEqual(tracker.get_llm_consumed(), "$5,")
        self.assertEqual(tracker.get_accumulated_user_facing_text(), "Your balance is $5,")

    def test_frame_completes_normally_after_the_resync(self):
        tracker = self._tracker()
        tracker.add_word_and_check_complete("dollars,")
        for word in ("due", "on"):
            self.assertFalse(tracker.add_word_and_check_complete(word))
        self.assertTrue(tracker.add_word_and_check_complete("3/15."))


class TestWordsWithNoLlmSpanOfTheirOwn(unittest.TestCase):
    """A word the LLM text has nothing left to attribute to.

    The conversation context falls back to a word's spoken text when it carries no
    span, so a word that stands for nothing must say so, or the fallback records
    text the LLM never wrote -- or records it twice.
    """

    def test_a_mark_an_earlier_word_carried_is_suppressed(self):
        text = "Yeah, I can help"
        tracker = WordCompletionTracker(text, llm_text=text, user_facing_text=text)
        tracker.add_word_and_check_complete("Yeah")
        self.assertFalse(tracker.suppress_in_context())
        tracker.add_word_and_check_complete(",")
        self.assertIsNone(tracker.get_llm_consumed(), "the comma went with 'Yeah'")
        self.assertTrue(tracker.suppress_in_context())
        tracker.add_word_and_check_complete("I")
        self.assertFalse(tracker.suppress_in_context())

    def test_text_the_llm_never_wrote_is_suppressed(self):
        """Spoken text absent from ``llm_text`` has no span, so it is not recorded."""
        tracker = WordCompletionTracker("Hello 😊", llm_text="Hello", user_facing_text="Hello 😊")
        tracker.add_word_and_check_complete("Hello")
        self.assertFalse(tracker.suppress_in_context())
        tracker.add_word_and_check_complete("😊")
        self.assertIsNone(tracker.get_llm_consumed())
        self.assertTrue(tracker.suppress_in_context())

    def test_without_an_llm_text_nothing_is_suppressed(self):
        """No spans exist at all, so every word is recorded from its spoken text."""
        tracker = WordCompletionTracker("Hello world")
        for word in ("Hello", "world"):
            tracker.add_word_and_check_complete(word)
            self.assertFalse(tracker.suppress_in_context())


class TestPunctuationReportedOnItsOwn(unittest.TestCase):
    """A provider that reports a punctuation mark as its own word-timestamp entry.

    ``advance_by_alnums`` pulls trailing punctuation along with the word before it,
    so by the time the mark's own event arrives the llm cursor is already past it.
    Both cursors have to stay in step, and the unspoken tail has to keep the mark.
    """

    def test_mark_alone_leaves_the_two_remainders_in_step(self):
        """'Yeah' then ',' then 'I': the comma travelled with 'Yeah'."""
        text = "Yeah, I can help"
        tracker = WordCompletionTracker(text, llm_text=text, user_facing_text=text)
        for word in ("Yeah", ",", "I"):
            tracker.add_word_and_check_complete(word)
        self.assertEqual(tracker.get_remaining_tts_text(), "can help")
        self.assertEqual(tracker.get_remaining_llm_text(), "can help")

    def test_mark_between_two_words_leaves_the_remainders_in_step(self):
        """'1' then '-' then '2': the hyphen travelled with '1'."""
        text = "1-2 and more text"
        tracker = WordCompletionTracker(text, llm_text=text, user_facing_text=text)
        for word in ("1", "-", "2"):
            tracker.add_word_and_check_complete(word)
        self.assertEqual(tracker.get_remaining_tts_text(), "and more text")
        self.assertEqual(tracker.get_remaining_llm_text(), "and more text")

    def test_a_mark_not_yet_reported_stays_in_the_remainder(self):
        """Ending the frame before the mark arrives: it is still unspoken.

        Nothing has reported the mark, so it belongs to the text left to say. This
        is the case a caller ending a frame early emits, and dropping it there
        loses the tail from the conversation context.
        """
        text = "It is done. Next sentence here."
        tracker = WordCompletionTracker(text, llm_text=text, user_facing_text=text)
        for word in ("It", "is", "done"):
            tracker.add_word_and_check_complete(word)
        self.assertEqual(tracker.get_remaining_tts_text(), ". Next sentence here.")
        self.assertEqual(tracker.get_remaining_llm_text(), ". Next sentence here.")

    def test_a_mark_the_provider_spoke_is_not_owed_back(self):
        """The usual case: the mark arrives inside its word, so nothing is outstanding.

        The counterpart of the test above -- treating this period as unspoken would
        drop it from the accumulated text and repeat it in the remainder.
        """
        text = "It is done. Next sentence here."
        tracker = WordCompletionTracker(text, llm_text=text, user_facing_text=text)
        for word in ("It", "is", "done."):
            tracker.add_word_and_check_complete(word)
        self.assertEqual(tracker.get_accumulated_llm_text(), "It is done.")
        self.assertEqual(tracker.get_remaining_llm_text(), "Next sentence here.")

    def test_cjk_marks_reported_alone_keep_the_remainders_in_step(self):
        """The token shape Cartesia reports for Japanese.

        One entry per character, so every mark arrives on its own, and the service
        merges the entries of a single message into one token ("きゅ" here).
        """
        text = "確認いたします…ゼロ、きゅう、ゼロ"
        tracker = WordCompletionTracker(text, llm_text=text, user_facing_text=text)
        for word in (
            "確",
            "認",
            "い",
            "た",
            "し",
            "ま",
            "す",
            "…",
            "ゼ",
            "ロ",
            "、",
            "きゅ",
            "う",
        ):
            tracker.add_word_and_check_complete(word)
        self.assertEqual(tracker.get_remaining_tts_text(), "、ゼロ")
        self.assertEqual(tracker.get_remaining_llm_text(), "、ゼロ")
        self.assertEqual(
            tracker.get_accumulated_llm_text(),
            "確認いたします…ゼロ、きゅう",
        )

    def test_cjk_frame_ended_before_the_mark_is_reported(self):
        """The provider stops reporting mid-turn, one character short of the mark.

        The mark travelled with the character before it, so without it being owed
        back the tail loses it and force_complete discards the whole tail.
        """
        text = "確認いたします…ゼロ、いち"
        tracker = WordCompletionTracker(text, llm_text=text, user_facing_text=text)
        for word in ("確", "認", "い", "た", "し", "ま", "す"):
            tracker.add_word_and_check_complete(word)
        self.assertEqual(tracker.get_remaining_tts_text(), "…ゼロ、いち")
        self.assertEqual(tracker.get_remaining_llm_text(), "…ゼロ、いち")


class TestWordCompletionTrackerMarkdownTokens(unittest.TestCase):
    """Markdown sent to the TTS verbatim, reported the way Cartesia reports it.

    Cartesia keeps the markdown on each whitespace-separated token (``**General``,
    ``Overview**``) and appends a period to the last token of every line, even one
    made only of punctuation (``---.``). Every such token must be placed where it
    is, without the frame ending early: once a frame is force-completed, every
    word after it is dropped for the rest of the turn.
    """

    def _assert_tracks_to_the_end(self, text: str, words: list[str]):
        tracker = WordCompletionTracker(text, llm_text=text, user_facing_text=text)
        for i, word in enumerate(words):
            self.assertTrue(tracker.word_belongs_here(word), f"word {i} {word!r} rejected")
            complete = tracker.add_word_and_check_complete(word)
            is_last = i == len(words) - 1
            self.assertEqual(complete, is_last, f"word {i} {word!r} complete={complete}")
        self.assertEqual(tracker.get_accumulated_user_facing_text(), text)

    def test_horizontal_rule_then_heading(self):
        text = "Look:\n\n---\n\n### **Title**\nBody text."
        self._assert_tracks_to_the_end(
            text, ["Look:.", "---.", "###", "**Title**.", "Body", "text."]
        )

    def test_horizontal_rule_at_frame_start(self):
        text = "---\n\n### **Summary**\nThe provided images are comprehensive."
        self._assert_tracks_to_the_end(
            text,
            ["---.", "###", "**Summary**.", "The", "provided", "images", "are", "comprehensive."],
        )

    def test_bold_label_after_a_line_ending_in_bold(self):
        text = "#### **Week 1 (SY 25/26)**\n- **Monday**:\n  - **ENTREE**: Chicken Sandwich"
        self._assert_tracks_to_the_end(
            text,
            [
                "####",
                "**Week",
                "1",
                "(SY",
                "25/26)**.",
                "-",
                "**Monday**:.",
                "-",
                "**ENTREE**:",
                "Chicken",
                "Sandwich.",
            ],
        )

    def test_bullet_with_bold_label(self):
        text = "- **Structure**: Each day has a designated **ENTREE** (main course)."
        self._assert_tracks_to_the_end(
            text,
            [
                "-",
                "**Structure**:",
                "Each",
                "day",
                "has",
                "a",
                "designated",
                "**ENTREE**",
                "(main",
                "course).",
            ],
        )

    def test_frame_from_the_log(self):
        """The frame that fell out of step in the reported session."""
        text = (
            "Below is a detailed description of the content across the images:\n\n---\n\n"
            "### **General Overview**\n"
            "- **Purpose**: These menus are designed for elementary and high school "
            "students, offering a variety of meals each day."
        )
        words = [
            "Below", "is", "a", "detailed", "description", "of", "the", "content", "across",
            "the", "images:.", "---.", "###", "**General", "Overview**.", "-", "**Purpose**:",
            "These", "menus", "are", "designed", "for", "elementary", "and", "high", "school",
            "students,", "offering", "a", "variety", "of", "meals", "each", "day.",
        ]  # fmt: skip
        self._assert_tracks_to_the_end(text, words)


class TestWordCompletionTrackerUnmatchedSymbolStaysPut(unittest.TestCase):
    """A symbol token that matches nothing must not jump over symbols still to come.

    A provider can report a symbol other than the one it was given -- ElevenLabs
    reports ``→`` as ``-`` -- so the token is accepted without being placed. The
    cursor may step past the unmatched symbol, but not past whitespace into the
    symbol tokens that follow it (``###``, ``-``). Those arrive as their own
    events, and once the cursor is past them they no longer belong here, so the
    frame is force-completed and every later word of the turn is dropped.
    """

    def _assert_tracks_to_the_end(self, text: str, words: list[str]):
        tracker = WordCompletionTracker(text, llm_text=text, user_facing_text=text)
        for i, word in enumerate(words):
            self.assertTrue(tracker.word_belongs_here(word), f"word {i} {word!r} rejected")
            complete = tracker.add_word_and_check_complete(word)
            is_last = i == len(words) - 1
            self.assertEqual(complete, is_last, f"word {i} {word!r} complete={complete}")
        self.assertEqual(tracker.get_accumulated_user_facing_text(), text)

    def test_swapped_symbol_before_a_heading(self):
        text = "Step one →\n\n### **Step two**\nDone."
        self._assert_tracks_to_the_end(
            text, ["Step", "one", "-", "###", "**Step", "two**", "Done."]
        )

    def test_swapped_symbol_before_a_real_one(self):
        text = "Step one → - step two"
        self._assert_tracks_to_the_end(text, ["Step", "one", "-", "-", "step", "two"])

    def test_swapped_symbol_before_a_word(self):
        """A letter right after the symbol already stops the step."""
        text = "Step one → step two"
        self._assert_tracks_to_the_end(text, ["Step", "one", "-", "step", "two"])


if __name__ == "__main__":
    unittest.main()


class TestTagsOnlyTheLLMTextCarries(unittest.TestCase):
    """Tags such as expressive conversation's are in the LLM's text alone: the
    cursor into it passes over them, so a word is never attributed half a tag.
    """

    LLM_TEXT = "<<calm>> It's [[laugh]] fine now."
    TTS_TEXT = "It's [laughter] fine now."
    USER_FACING = "It's fine now."

    def _llm_consumed(self, llm_markup):
        tracker = WordCompletionTracker(
            self.TTS_TEXT,
            llm_text=self.LLM_TEXT,
            user_facing_text=self.USER_FACING,
            llm_markup=llm_markup,
        )
        consumed = []
        for word in ["It's", "[laughter]", "fine", "now."]:
            tracker.add_word_and_check_complete(word)
            consumed.append(tracker.get_llm_consumed())
        return consumed

    def test_a_word_is_attributed_whole_tags(self):
        consumed = self._llm_consumed(re.compile(r"<<[^<>]*>>|\[\[[^\[\]]*\]\]"))
        self.assertEqual(consumed, ["<<calm>> It's", None, "[[laugh]] fine", "now."])

    def test_what_is_left_starts_after_the_words_spoken(self):
        # The service's markup takes the space after it, as the tag does.
        tracker = WordCompletionTracker(
            '<emotion value="calm"/> I\'m so sorry.',
            llm_text="<<calm>> I'm so sorry.",
            user_facing_text="I'm so sorry.",
            llm_markup=re.compile(r"<<[^<>]*>>|\[\[[^\[\]]*\]\]"),
        )
        tracker.add_word_and_check_complete("I'm")
        self.assertEqual(tracker.get_remaining_llm_text(), "so sorry.")

    def test_a_two_character_tag_is_crossed_whole(self):
        # The closing ">>" of a span is stood in for by the shortest tag there
        # is. Were the cursor to stop inside it, it would count the stand-in's
        # characters as words spoken.
        tracker = WordCompletionTracker(
            '<emotion value="calm"/> Hello there my friend.',
            llm_text="<<calm: Hello there>> my friend.",
            user_facing_text="Hello there my friend.",
            llm_markup=re.compile(r"<<calm: |>>"),
        )
        answers = []
        for word in ["Hello", "there", "my", "friend."]:
            tracker.add_word_and_check_complete(word)
            answers.append((tracker.get_llm_consumed(), tracker.get_accumulated_llm_text()))

        self.assertEqual(
            answers,
            [
                ("<<calm: Hello", "<<calm: Hello"),
                ("there>>", "<<calm: Hello there"),
                ("my", "<<calm: Hello there>> my "),
                ("friend.", "<<calm: Hello there>> my friend."),
            ],
        )


class TestWordsCarryingTheirOwnSpacing(unittest.TestCase):
    """A word that carries its own spacing gets no space put before it downstream,
    so the space the text has in front of it comes with the word.
    """

    def test_word_brings_the_space_before_it(self):
        text = "ค่ะ คุณ"
        tracker = WordCompletionTracker(text, llm_text=text)
        tracker.add_word_and_check_complete("ค่ะ")
        tracker.add_word_and_check_complete("คุ")
        self.assertEqual(tracker.get_word_for_frame(strip=False), " คุ")
        self.assertEqual(tracker.get_llm_consumed(strip=False), " คุ")

    def test_word_based_timestamps_are_trimmed(self):
        text = "Hello world"
        tracker = WordCompletionTracker(text, llm_text=text)
        tracker.add_word_and_check_complete("Hello")
        tracker.add_word_and_check_complete("world")
        self.assertEqual(tracker.get_word_for_frame(), "world")
        self.assertEqual(tracker.get_llm_consumed(), "world")
