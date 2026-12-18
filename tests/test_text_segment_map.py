#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

import unittest

from pipecat.utils.context.text_segment_map import TextSegment, TextSegmentMap
from pipecat.utils.context.word_completion_tracker import WordCompletionTracker
from pipecat.utils.text.alnum_utils import fold_for_matching


def completed_segments(smap: TextSegmentMap, words: list[str]) -> list[TextSegment]:
    """Speak *words* and return the segments they finish, in order."""
    segments = []
    for word in words:
        smap.advance_word(word)
        if smap.last_completed_segment is not None:
            segments.append(smap.last_completed_segment)
    return segments


def spoken_segments(tts_text: str, original_text: str) -> list[TextSegment]:
    """Speak every word of *tts_text* and return the segments that finish."""
    return completed_segments(TextSegmentMap(tts_text, original_text), tts_text.split())


class TestTextSegmentMapBuild(unittest.TestCase):
    def test_equal_texts_produce_unchanged_segments(self):
        segments = spoken_segments("hello world", "hello world")
        self.assertEqual([s.original for s in segments], ["hello world"])
        for seg in segments:
            self.assertFalse(seg.is_transformed)

    def test_currency_produces_transformed_segment(self):
        segments = spoken_segments("forty two dollars and fifty cents", "$42.50")
        transformed = [s for s in segments if s.is_transformed]
        self.assertEqual([s.original for s in transformed], ["$42.50"])

    def test_segment_original_end_covers_full_text(self):
        original = "Your balance is $42.50"
        segments = spoken_segments("Your balance is forty two dollars and fifty cents", original)
        self.assertEqual(segments[-1].original_end, len(original))

    def test_unchanged_prefix_segment(self):
        segments = spoken_segments("Your balance is forty two dollars", "Your balance is $42")
        first = segments[0]
        self.assertFalse(first.is_transformed)
        self.assertEqual(first.original, "Your balance is ")

    def test_tts_alnum_count_correct(self):
        seg = next(s for s in spoken_segments("forty two", "$42") if s.is_transformed)
        self.assertEqual(seg.tts_alnum_count, len("fortytwo"))

    def test_original_alnum_count_correct(self):
        seg = next(s for s in spoken_segments("fifty percent", "50%") if s.is_transformed)
        self.assertEqual(seg.original_alnum_count, 2)  # "50"


class TestTextSegmentMapAdvance(unittest.TestCase):
    def _make_currency_map(self):
        return TextSegmentMap(
            "Your balance is forty two dollars and fifty cents",
            "Your balance is $42.50",
        )

    def test_unchanged_words_advance_user_facing_pos(self):
        smap = self._make_currency_map()
        smap.advance_word("Your")
        self.assertGreater(smap.user_facing_pos, 0)
        self.assertFalse(smap.in_transformed_segment)

    def test_in_transformed_segment_true_mid_segment(self):
        smap = self._make_currency_map()
        smap.advance_word("Your")
        smap.advance_word("balance")
        smap.advance_word("is")
        smap.advance_word("forty")  # enters transformed segment
        self.assertTrue(smap.in_transformed_segment)

    def test_cursors_held_during_transformed_segment(self):
        smap = self._make_currency_map()
        smap.advance_word("Your")
        smap.advance_word("balance")
        smap.advance_word("is")
        pos_before = smap.user_facing_pos
        smap.advance_word("forty")
        smap.advance_word("two")
        self.assertEqual(smap.user_facing_pos, pos_before)

    def test_cursors_jump_on_segment_completion(self):
        smap = self._make_currency_map()
        smap.advance_word("Your")
        smap.advance_word("balance")
        smap.advance_word("is")
        pos_before = smap.user_facing_pos
        smap.advance_word("forty")
        smap.advance_word("two")
        smap.advance_word("dollars")
        smap.advance_word("and")
        smap.advance_word("fifty")
        smap.advance_word("cents")  # segment completes
        self.assertGreater(smap.user_facing_pos, pos_before)
        self.assertFalse(smap.in_transformed_segment)

    def test_last_completed_segment_on_transform_completion(self):
        smap = self._make_currency_map()
        for word in ["Your", "balance", "is", "forty", "two", "dollars", "and", "fifty", "cents"]:
            smap.advance_word(word)
        seg = smap.last_completed_segment
        self.assertIsNotNone(seg)
        self.assertTrue(seg.is_transformed)
        self.assertIn("42", seg.original)

    def test_last_completed_segment_none_before_completion(self):
        smap = self._make_currency_map()
        smap.advance_word("Your")
        self.assertIsNone(smap.last_completed_segment)

    def test_in_transformed_segment_false_before_segment(self):
        smap = self._make_currency_map()
        self.assertFalse(smap.in_transformed_segment)

    def test_in_transformed_segment_false_after_completion(self):
        smap = self._make_currency_map()
        for word in ["Your", "balance", "is", "forty", "two", "dollars", "and", "fifty", "cents"]:
            smap.advance_word(word)
        self.assertFalse(smap.in_transformed_segment)


class TestTextSegmentMapWithLlmText(unittest.TestCase):
    def test_llm_pos_advances_past_digits_and_the_closing_tag_on_them(self):
        # Transformed segment: "$42" → "forty two dollars" (15 alnum)
        # advance_by_alnums("<card>$42</card>", 0, 2) counts "4" and "2",
        # then the trailing loop takes the "</card>" written against them.
        smap = TextSegmentMap(
            "forty two dollars",
            "$42",
            llm_text="<card>$42</card>",
        )
        smap.advance_word("forty")
        smap.advance_word("two")
        smap.advance_word("dollars")
        self.assertEqual(smap.llm_pos, 16)

    def test_llm_pos_defaults_to_original_text_when_not_provided(self):
        # "50%" → "fifty percent" (12 alnum).  original_alnum_count = 2 ("50").
        # advance_by_alnums("50%", 0, 2) consumes "5" and "0", then the
        # trailing loop advances past "%" (non-alnum, non-space, non-tag) → 3.
        smap = TextSegmentMap("fifty percent", "50%")
        smap.advance_word("fifty")
        smap.advance_word("percent")
        self.assertEqual(smap.llm_pos, 3)  # past "50%"


class TestTextSegmentMapReset(unittest.TestCase):
    def test_reset_restores_initial_state(self):
        smap = TextSegmentMap(
            "forty two dollars",
            "$42",
        )
        smap.advance_word("forty")
        smap.advance_word("two")
        smap.reset()
        self.assertEqual(smap.user_facing_pos, 0)
        self.assertEqual(smap.llm_pos, 0)
        self.assertFalse(smap.in_transformed_segment)
        self.assertIsNone(smap.last_completed_segment)

    def test_reset_allows_replay(self):
        smap = TextSegmentMap("forty two dollars", "$42")
        smap.advance_word("forty")
        smap.advance_word("two")
        pos_first = smap.user_facing_pos
        smap.reset()
        smap.advance_word("forty")
        smap.advance_word("two")
        self.assertEqual(smap.user_facing_pos, pos_first)


class TestTextSegmentMapEqualTexts(unittest.TestCase):
    def test_all_segments_unchanged(self):
        for seg in spoken_segments("hello world", "hello world"):
            self.assertFalse(seg.is_transformed)

    def test_advance_works_for_equal_texts(self):
        smap = TextSegmentMap("hello world", "hello world")
        smap.advance_word("hello")
        self.assertFalse(smap.in_transformed_segment)
        smap.advance_word("world")
        self.assertFalse(smap.in_transformed_segment)


class TestTextSegmentMapTokenChangingReplacements(unittest.TestCase):
    """Whether segments are flagged as transformed when a replacement changes
    tokenization, versus when it only changes case or the connector between
    words.

    A replacement that splits one word into several changes the *word count*
    within the segment, which breaks the 1:1 token correspondence proportional
    advancement assumes -- it must be flagged transformed so the segment is
    held and committed atomically instead. A replacement that only changes
    case or swaps the connector between words (space vs. hyphen) keeps the
    same single-token structure, so proportional advancement still lands at
    the correct position; those are intentionally left unflagged here and are
    instead handled by lenient (case/connector-insensitive) span validation in
    ``WordCompletionTracker``.
    """

    def test_word_splitting_replacement_is_flagged_transformed(self):
        # "BODYPUMP" -> "body pump": same alnum content, different tokenization.
        segments = spoken_segments(
            "Try body pump on Monday morning.",
            "Try BODYPUMP on Monday morning.",
        )
        seg = next(s for s in segments if s.original == "BODYPUMP")
        self.assertTrue(
            seg.is_transformed,
            "a replacement that splits one word into several must be treated as transformed",
        )

    def test_case_only_replacement_is_not_flagged_transformed(self):
        # "SQL" -> "sql": only case differs, so the word lines up with the
        # original and stays in an equal segment with the words around it.
        segments = spoken_segments(
            "Contact sql support today.",
            "Contact SQL support today.",
        )
        seg = next(s for s in segments if "SQL" in s.original)
        self.assertEqual(seg.tts, "Contact sql support today.")
        self.assertFalse(seg.is_transformed)

    def test_case_only_word_after_a_tag_lines_up_with_the_original(self):
        # A stressed word in capitals right after a tag is matched on its own,
        # not folded into one all-or-nothing segment with the tag.
        tracker = WordCompletionTracker(
            '<break time="600ms"/> REALLY good.',
            llm_text="[[pause 600]] ^^Really^^ good.",
            user_facing_text="Really good.",
        )

        self.assertTrue(tracker.word_belongs_here("REALLY"))
        self.assertFalse(tracker.add_word_and_check_complete("REALLY"))
        self.assertTrue(tracker.add_word_and_check_complete("good."))

    def test_hyphenated_single_token_replacement_is_not_flagged_transformed(self):
        # "BODYPUMP" -> "body-pump": still a single token on both sides.
        segments = spoken_segments(
            "Try body-pump on Monday morning.",
            "Try BODYPUMP on Monday morning.",
        )
        seg = next(s for s in segments if s.original == "BODYPUMP")
        self.assertFalse(seg.is_transformed)

    def test_different_length_replacement_is_already_flagged_transformed(self):
        # Control case: "HIIT" -> "hit" differs in alnum length, so it takes
        # the transformed/atomic path via the existing alnum-content check.
        segments = spoken_segments(
            "We run hit classes on Tuesday.",
            "We run HIIT classes on Tuesday.",
        )
        seg = next(s for s in segments if s.original == "HIIT")
        self.assertTrue(seg.is_transformed)

    def test_acronym_letter_spacing_is_flagged_transformed(self):
        # "API" -> "A P I": same alnum content, but letter-spacing splits one
        # word into three -- the same word-count change as splitting replacements.
        segments = spoken_segments("A P I launched", "API launched")
        seg = next(s for s in segments if s.original == "API")
        self.assertTrue(seg.is_transformed)


class TestTextSegmentMapSsmlPhonemeTag(unittest.TestCase):
    """SSML phoneme tags (e.g. ElevenLabs' <phoneme alphabet="ipa" ph="...">)
    wrap a word for pronunciation without changing its alnum content, but the
    surrounding markup means the segment must be treated as transformed (held
    atomically) rather than assumed to advance proportionally word-by-word.
    """

    def test_phoneme_wrapped_word_is_flagged_transformed(self):
        llm_text = "My name is Siobhan."
        tts_text = 'My name is <phoneme alphabet="ipa" ph="ʃəˈvɔːn">Siobhan</phoneme>.'
        smap = TextSegmentMap(tts_text, llm_text, llm_text)
        segments = completed_segments(smap, ["My", "name", "is", "Siobhan."])
        seg = next(s for s in segments if "Siobhan" in s.original)
        self.assertTrue(seg.is_transformed)

    def test_in_transformed_segment_true_for_leading_zero_alnum_fragment(self):
        """Once the preceding segment is fully consumed, a fragment that itself
        contributes zero alnum chars (e.g. a still-open tag's attribute text,
        which normalizes to '') is textually already inside the transformed
        segment and must report in_transformed_segment=True. Otherwise callers
        (WordCompletionTracker.suppress_in_context) wrongly treat the fragment
        as outside any transform and try to attribute raw llm_text chars to it."""
        llm_text = "My name is Siobhan."
        tts_text = 'My name is <phoneme alphabet="ipa" ph="ʃəˈvɔːn">Siobhan</phoneme>.'
        smap = TextSegmentMap(tts_text, llm_text, llm_text)
        smap.advance_word("My")
        smap.advance_word("name")
        smap.advance_word("is")  # prior unchanged segment now fully consumed
        smap.advance_word("<phoneme")  # 0 alnum chars, but inside the transformed segment
        self.assertTrue(smap.in_transformed_segment)


class TestTextSegmentMapStrayAngleBracket(unittest.TestCase):
    """A literal '<' with no matching '>' in ordinary TTS text (e.g. an emoticon
    like "<3" or a comparison like "5 < 10") is real content, not a truncated
    SSML tag, so it must not cause a segment to be misclassified as transformed."""

    def test_unchanged_segment_with_stray_angle_bracket_not_flagged_transformed(self):
        text = "I love you <3 always"
        segments = spoken_segments(text, text)
        self.assertEqual(len(segments), 1)
        self.assertEqual(segments[0].tts, text)
        self.assertFalse(segments[0].is_transformed)


class TestLiteralAngleBracketWord(unittest.TestCase):
    """A literal '<3' arriving as its own word-timestamp token (e.g. an emoticon
    in ordinary text) is matched character for character against the text, so
    the cursor lands right after it.
    """

    def test_literal_angle_bracket_word_is_placed_right_after_itself(self):
        text = "I love you <3 always"
        smap = TextSegmentMap(text, text)
        for word in ("I", "love", "you"):
            smap.advance_word(word)
        self.assertTrue(smap.word_belongs_current_segment("<3"))
        smap.advance_word("<3")
        self.assertEqual(text[: smap.raw_pos], "I love you <3")


class TestSkipsLeadingPunctuation(unittest.TestCase):
    """A word arriving right after punctuation the provider didn't repeat as its
    own token (e.g. the comma in "Yeah, I can") must still be placed -- the
    segment's leading punctuation run has to be skipped, not just its leading
    whitespace.
    """

    def test_word_after_comma_and_space_is_placed(self):
        text = "Yeah, I can do that."
        smap = TextSegmentMap(text, text)
        smap.advance_word("Yeah")
        self.assertTrue(smap.word_belongs_current_segment("I"))
        smap.advance_word("I")
        self.assertEqual(text[: smap.raw_pos], "Yeah, I")

    def test_full_sentence_advances_word_by_word(self):
        smap = TextSegmentMap("Yeah, I can do that.", "Yeah, I can do that.")
        for word in ("Yeah", "I", "can", "do"):
            self.assertTrue(smap.word_belongs_current_segment(word))
            smap.advance_word(word)
        self.assertTrue(smap.word_belongs_current_segment("that"))
        smap.advance_word("that")
        self.assertTrue(smap.is_complete)

    def test_tag_name_is_not_matched_as_a_spoken_word(self):
        """The punctuation skip must stop at '<' rather than scanning into a
        tag's name, or a tag name arriving as its own word-timestamp token would
        be placed as if it were spoken content and consume the tag.
        """
        text = "Wait <break/>hello"
        smap = TextSegmentMap(text, text)
        smap.advance_word("Wait")
        self.assertFalse(
            smap.word_belongs_current_segment("break"),
            "'break' is the tag's name, not spoken content",
        )
        self.assertTrue(smap.word_belongs_current_segment("hello"))

    def test_word_after_leading_tag_is_still_placed(self):
        """Stopping the punctuation skip at '<' must not stop a word from
        matching in a segment that opens with a tag.
        """
        text = "<spell>4111 1111 1111 1111</spell>"
        smap = TextSegmentMap(text, text)
        self.assertTrue(smap.word_belongs_current_segment("4111"))
        smap.advance_word("4111")
        self.assertEqual(text[: smap.raw_pos], "<spell>4111")


class TestProviderTokenShapes(unittest.TestCase):
    """Word-timestamp tokens arrive in provider-specific shapes. Each shape below
    is handled by a different part of the word matching, so each needs its own
    scenario.
    """

    def test_tokens_carrying_their_own_leading_whitespace(self):
        """Some providers include the separating space in the token (Inworld's
        " world"), so the match must succeed against the segment text as-is --
        before any leading-whitespace skip is applied.
        """
        smap = TextSegmentMap("Hello world", "Hello world")
        for word in ("Hello", " world"):
            self.assertTrue(smap.word_belongs_current_segment(word), f"{word!r} should belong")
            smap.advance_word(word)
        self.assertTrue(smap.is_complete)

    def test_tokens_uppercased_by_the_provider(self):
        """A provider that upper-cases its tokens needs the *word* side folded, not
        just the segment side -- the folded-candidate pass alone would still be
        comparing an upper-case word against lower-case source text.
        """
        smap = TextSegmentMap("hello world", "hello world")
        for word in ("HELLO", "WORLD"):
            self.assertTrue(smap.word_belongs_current_segment(word), f"{word!r} should belong")
            smap.advance_word(word)
        self.assertTrue(smap.is_complete)

    def test_tokens_carrying_an_accent_absent_from_the_source(self):
        """Accent folding must work in both directions: the provider may report a
        diacritic the source text doesn't have, not only strip one it does.
        """
        smap = TextSegmentMap("Visit the cafe today", "Visit the cafe today")
        for word in ("Visit", "the"):
            smap.advance_word(word)
        self.assertTrue(smap.word_belongs_current_segment("café"))


class TestCaseFoldRequiresWordBoundary(unittest.TestCase):
    """The case/accent-folded fallback strategy must not place a word mid-word.

    Folding erases case before the prefix (startswith) match, so a short word
    that is only a case-insensitive prefix of a longer word (e.g. "account" vs
    "Accountant") must not be accepted -- that would silently corrupt the
    cursor by landing inside the longer word instead of at a real boundary.
    """

    def test_short_word_not_placed_inside_longer_word_via_case_fold(self):
        smap = TextSegmentMap("Please talk to the Accountant", "Please talk to the Accountant")
        for word in ("Please", "talk", "to", "the"):
            smap.advance_word(word)
        self.assertFalse(
            smap.word_belongs_current_segment("account"),
            "must not match 'account' mid-word inside 'Accountant'",
        )

    def test_whole_word_case_fold_still_matches_at_boundary(self):
        smap = TextSegmentMap("Please open the SQL database", "Please open the SQL database")
        for word in ("Please", "open", "the"):
            smap.advance_word(word)

        self.assertTrue(smap.word_belongs_current_segment("sql"))
        smap.advance_word("sql")
        self.assertTrue(smap.word_belongs_current_segment("database"))


class TestLeadingDuplicatePunctuation(unittest.TestCase):
    """A provider that reports a mark with the *following* word rather than the one
    it trails.

    The raw cursor stops before punctuation so the next token can still match it,
    while the LLM cursor sweeps it into the preceding word's span. A token that
    then leads with that same mark carries it a second time, and the map reports
    how much of its head to drop.
    """

    SENTENCE = "Yeah, I can do that."

    def _map_after_first_word(self):
        smap = TextSegmentMap(self.SENTENCE, self.SENTENCE, self.SENTENCE)
        smap.advance_word("Yeah")
        return smap

    def test_cursors_disagree_about_the_trailing_mark(self):
        smap = self._map_after_first_word()
        self.assertEqual(smap.raw_pos, 4, "raw cursor stops before the comma")
        self.assertEqual(smap.llm_pos, 5, "llm cursor swept the comma into 'Yeah'")

    def test_repeated_mark_is_reported_as_a_leading_duplicate(self):
        smap = self._map_after_first_word()
        smap.advance_word(", I")
        self.assertEqual(smap.last_leading_duplicate, 2, "drop the comma and its space")

    def test_word_without_the_mark_reports_nothing(self):
        smap = self._map_after_first_word()
        smap.advance_word("I")
        self.assertEqual(smap.last_leading_duplicate, 0)

    def test_punctuation_only_token_is_left_alone(self):
        """The mark arriving as its own event stands for this position itself."""
        smap = self._map_after_first_word()
        smap.advance_word(", ")
        self.assertEqual(smap.last_leading_duplicate, 0)

    def test_unconsumed_opening_punctuation_is_not_a_duplicate(self):
        sentence = 'He said "hello" today'
        smap = TextSegmentMap(sentence, sentence, sentence)
        smap.advance_word("He")
        smap.advance_word("said")
        smap.advance_word('"hello')
        self.assertEqual(smap.last_leading_duplicate, 0, "the quote is new content")

    def test_reset_clears_it(self):
        smap = self._map_after_first_word()
        smap.advance_word(", I")
        smap.reset()
        self.assertEqual(smap.last_leading_duplicate, 0)


class TestWordCarriesItsOwnPunctuation(unittest.TestCase):
    """A provider may punctuate a tagged span more than the source text does."""

    def test_word_whose_punctuation_the_span_lacks_is_placed(self):
        """Cartesia reports "1234." for "<spell>1234</spell>\\n\\nHow ...", turning the
        line break into a sentence ending. Matching through the tags drops the
        word's trailing punctuation and tries again, as plain matching does.
        """
        text = "I love to count <spell>1234</spell>\n\nHow can I help you today?"
        smap = TextSegmentMap(text, text)
        for word in ["I", "love", "to", "count"]:
            smap.advance_word(word)
        self.assertTrue(smap.word_belongs_current_segment("1234."))
        smap.advance_word("1234.")
        self.assertEqual(text[: smap.raw_pos], "I love to count <spell>1234</spell>")

    def test_sentence_tracks_through_the_extra_punctuation(self):
        text = "I love to count <spell>1234</spell>\n\nHow can I help you today?"
        smap = TextSegmentMap(text, text)
        for word in ["I", "love", "to", "count", "1234.", "How", "can", "I", "help", "you"]:
            smap.advance_word(word)
            self.assertIsNone(smap.last_overflow, f"{word!r} should not overflow")
        smap.advance_word("today?")
        self.assertTrue(smap.is_complete)
        self.assertEqual(smap.user_facing_pos, len(text))


class TestFoldsTypographicVariants(unittest.TestCase):
    """Word matching folds typographic variants, not just case and accents.

    LLMs emit the typographic forms; a TTS service may report the ASCII form in its
    word-timestamp events (or the reverse). Without folding, the word matches nothing and
    the slot force-completes, collapsing the rest of the sentence into one frame.
    """

    def assert_word_placed(self, text: str, word: str, spoken: str):
        smap = TextSegmentMap(text, text)
        self.assertTrue(smap.word_belongs_current_segment(word))
        smap.advance_word(word)
        self.assertEqual(text[: smap.raw_pos], spoken)

    def test_curly_apostrophe_matches_ascii_token(self):
        self.assert_word_placed("don’t worry", "don't", "don’t")

    def test_ascii_apostrophe_matches_curly_token(self):
        self.assert_word_placed("don't worry", "don’t", "don't")

    def test_en_dash_matches_hyphen_token(self):
        self.assert_word_placed("2020–2021 report", "2020-2021", "2020–2021")

    def test_curly_quotes_match_straight_quotes(self):
        self.assert_word_placed("“hello” there", '"hello"', "“hello”")

    def test_unrelated_token_still_does_not_match(self):
        """Folding must not turn a genuine mismatch into a match."""
        smap = TextSegmentMap("hello world", "hello world")
        self.assertFalse(smap.word_belongs_current_segment("goodbye"))


class TestFoldPreservesLength(unittest.TestCase):
    """The fold must map each character to exactly one character.

    Folded matching finds a match offset in folded space and applies it to the raw text, so a
    fold that changed length would silently mis-place the cursor rather than fail loudly.
    The property is not self-evident: ``str.lower()`` is not length-preserving in Unicode
    (``"İ".lower()`` is two characters), and the fold survives that only because
    ``_fold_accented_char`` decomposes first and keeps the base character.
    """

    def test_fold_is_length_preserving_across_unicode(self):
        sample = "".join(chr(i) for i in range(32, 0x110000) if chr(i).isprintable())
        self.assertEqual(len(fold_for_matching(sample)), len(sample))

    def test_dotted_capital_i_folds_to_one_character(self):
        # "İ".lower() is "i" + COMBINING DOT ABOVE; folding must not inherit that.
        self.assertEqual(fold_for_matching("\u0130"), "i")

    def test_fold_is_narrow(self):
        """Only the listed variants change -- no blanket Unicode compatibility folding.

        A compatibility normalization would fold thousands of characters (CJK
        compatibility ideographs, halfwidth katakana, math alphanumerics) that no TTS
        service is known to substitute, widening the match surface far beyond the
        provider behaviour this is meant to absorb.
        """
        for char in ("\ufb01", "\u00bd", "\uff11", "\u4e09", "\u2032", "\u00a0"):
            self.assertEqual(fold_for_matching(char), char)


class TestPunctuationOnlyRewrite(unittest.TestCase):
    """A rewrite that changes only the marks between words, such as ``"."`` sent as
    ``"..."``.

    Both sides keep the same letters and words, so the segment is walked word by
    word rather than held, but the TTS side is longer. The cursors into the other
    two texts count the original's characters, so they stay on the words the
    provider reports.
    """

    ORIGINAL = "Okay. I can help you today."
    TTS = "Okay... I can help you today."

    def _walk(self, words: list[str]) -> list[tuple[str, str, str]]:
        smap = TextSegmentMap(self.TTS, self.ORIGINAL, self.ORIGINAL)
        reached = []
        for word in words:
            smap.advance_word(word)
            reached.append(
                (
                    self.ORIGINAL[: smap.user_facing_pos],
                    self.ORIGINAL[: smap.llm_spoken_pos],
                    self.ORIGINAL[: smap.llm_pos],
                )
            )
        return reached

    def test_cursors_stop_at_the_end_of_each_word(self):
        reached = self._walk(["Okay...", "I", "can", "help", "you", "today."])
        self.assertEqual(
            [llm for _, _, llm in reached],
            [
                "Okay.",
                "Okay. I",
                "Okay. I can",
                "Okay. I can help",
                "Okay. I can help you",
                "Okay. I can help you today.",
            ],
        )
        self.assertEqual([spoken for _, spoken, _ in reached], [llm for _, _, llm in reached])

    def test_marks_reported_as_their_own_word(self):
        reached = self._walk(["Okay", "...", "I", "can"])
        self.assertEqual(
            reached,
            [
                ("Okay.", "Okay", "Okay."),
                ("Okay.", "Okay.", "Okay."),
                ("Okay. I", "Okay. I", "Okay. I"),
                ("Okay. I can", "Okay. I can", "Okay. I can"),
            ],
        )

    def test_a_lone_angle_bracket_reported_as_a_word_is_not_a_tag(self):
        original = "Is 3 < 5? Yes. Good."
        smap = TextSegmentMap("Is 3 < 5? Yes... Good.", original, original)
        for word in ["Is", "3", "<"]:
            smap.advance_word(word)
        self.assertEqual(original[: smap.user_facing_pos], "Is 3 <")


if __name__ == "__main__":
    unittest.main()
