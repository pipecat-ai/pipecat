#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

import unittest

from pipecat.utils.text.alnum_utils import (
    advance_by_alnums,
    advance_by_chars,
    alnum_only,
    has_alnum,
)
from pipecat.utils.text.markup_utils import (
    LLM_MARKUP_MASK,
    markup_end,
    raw_offset_after_clean_chars,
    split_markup_runs,
    strip_complete_markup,
    strip_markup,
)


class TestStripMarkupHelpers(unittest.TestCase):
    """The markup-stripping primitives behind TextSegmentMap._markup_hop."""

    def test_strip_markup_removes_tags(self):
        self.assertEqual(strip_markup("<b>hi</b> there"), "hi there")

    def test_strip_markup_preserves_non_markup(self):
        self.assertEqual(strip_markup("1234-5678"), "1234-5678")

    def test_strip_markup_unclosed_tag_swallows_rest(self):
        # A '<' with no closing '>' consumes to the end (how a mid-tag fragment reads).
        self.assertEqual(strip_markup("keep <phoneme attr"), "keep ")

    def test_strip_markup_stray_gt_is_kept(self):
        self.assertEqual(strip_markup("a > b"), "a > b")

    def test_raw_len_maps_clean_prefix_to_raw_offset(self):
        # "hello" (5 clean chars) ends just before "</speak>" at raw index 12.
        self.assertEqual(raw_offset_after_clean_chars("<speak>hello</speak>", 5), 12)

    def test_raw_len_identity_without_markup(self):
        self.assertEqual(raw_offset_after_clean_chars("1234-5678", 9), 9)

    def test_raw_len_zero_or_negative_is_zero(self):
        self.assertEqual(raw_offset_after_clean_chars("<b>x</b>", 0), 0)

    def test_raw_len_beyond_available_returns_full_length(self):
        self.assertEqual(raw_offset_after_clean_chars("<b>x</b>", 99), len("<b>x</b>"))

    def test_raw_len_agrees_with_strip_markup(self):
        # Consuming len(strip_markup(t)) clean chars must land exactly at the raw
        # offset just past the last clean char: t[:pos] must strip down to the
        # same clean text (nothing missing), and t[pos] must be either past the
        # end of t or the start of trailing markup (nothing extra) -- the second
        # check matters because an implementation that overshoots a few chars
        # into a still-open trailing tag (short of reaching another clean char)
        # would still pass the first check alone, since strip_markup() truncates
        # an over-sliced, still-unclosed tag the same way either way.
        for t in ["<speak>hello</speak>", "1234-5678", "<a>x</a><b>y</b>", "plain"]:
            clean = strip_markup(t)
            pos = raw_offset_after_clean_chars(t, len(clean))
            self.assertEqual(strip_markup(t[:pos]), clean)
            self.assertTrue(pos == len(t) or t[pos] == "<")


class TestStripCompleteMarkupHelper(unittest.TestCase):
    """strip_complete_markup() is used on complete texts (TextSegment.is_transformed,
    WordCompletionTracker's default user_facing_text) where, unlike strip_markup(),
    a lone unmatched '<' is real content rather than a truncated tag."""

    def test_strip_complete_markup_removes_well_formed_tags(self):
        self.assertEqual(strip_complete_markup("<b>hi</b> there"), "hi there")

    def test_strip_complete_markup_keeps_unmatched_angle_bracket(self):
        self.assertEqual(strip_complete_markup("5 < 10"), "5 < 10")

    def test_strip_complete_markup_keeps_emoticon(self):
        self.assertEqual(strip_complete_markup("I love you <3 always"), "I love you <3 always")

    def test_strip_complete_markup_keeps_comparisons(self):
        self.assertEqual(strip_complete_markup("Is 3 < 5 and 7 > 2?"), "Is 3 < 5 and 7 > 2?")

    def test_strip_complete_markup_keeps_unspaced_comparisons(self):
        for text in ["Is 3<5 and 7>2?", "Is a <= b and c >= d?", "I love you <3 and you > me"]:
            self.assertEqual(strip_complete_markup(text), text)

    def test_strip_complete_markup_strips_numeric_pause_tag(self):
        self.assertEqual(strip_complete_markup("Hello <500.0> world"), "Hello  world")
        self.assertEqual(strip_complete_markup("Hello <500> world"), "Hello  world")
        self.assertEqual(strip_complete_markup("<400ms> <cheerful> Bye!"), "  Bye!")

    def test_strip_complete_markup_strips_minimax_pause_tag(self):
        self.assertEqual(strip_complete_markup("Sure <#0.5#> one moment"), "Sure  one moment")

    def test_strip_complete_markup_strips_gradium_markup(self):
        self.assertEqual(
            strip_complete_markup("<[happy]>So <**>what<**>? <[[oh·no]]> Yes."),
            "So what?  Yes.",
        )

    def test_strip_complete_markup_strips_a_single_word_tag_of_any_shape(self):
        self.assertEqual(strip_complete_markup("Wait <%pause%> now"), "Wait  now")

    def test_strip_complete_markup_keeps_a_bracket_led_phrase(self):
        self.assertEqual(strip_complete_markup("x <[1] and y> z"), "x <[1] and y> z")

    def test_strip_complete_markup_strips_closing_tag_and_comment(self):
        self.assertEqual(strip_complete_markup("a <!-- note --> b </spell>"), "a  b ")


class TestSplitMarkupRuns(unittest.TestCase):
    """split_markup_runs() gives a tag its own run so TextSegmentMap._build can
    give it its own segment, keeping the atomic span down to the tagged words."""

    def test_no_markup_yields_single_run(self):
        self.assertEqual(split_markup_runs("just plain text"), ["just plain text"])

    def test_empty_text_yields_no_runs(self):
        self.assertEqual(split_markup_runs(""), [])

    def test_tag_is_split_from_surrounding_text(self):
        self.assertEqual(
            split_markup_runs("I love to count <spell>1234</spell>."),
            ["I love to count ", "<spell>1234</spell>."],
        )

    def test_whitespace_inside_a_tag_does_not_split_it(self):
        self.assertEqual(
            split_markup_runs('say <phoneme alphabet="ipa">Siobhan</phoneme> now'),
            ["say ", '<phoneme alphabet="ipa">Siobhan</phoneme>', " now"],
        )

    def test_lone_angle_bracket_is_content(self):
        self.assertEqual(split_markup_runs("5 < 10 always"), ["5 < 10 always"])

    def test_comparisons_are_content(self):
        self.assertEqual(split_markup_runs("Is 3 < 5 and 7 > 2?"), ["Is 3 < 5 and 7 > 2?"])
        self.assertEqual(split_markup_runs("Is 3<5 and 7>2?"), ["Is 3<5 and 7>2?"])

    def test_numeric_pause_tag_gets_its_own_run(self):
        self.assertEqual(split_markup_runs("Hello <500.0> world"), ["Hello ", "<500.0>", " world"])

    def test_runs_concatenate_back_to_the_input(self):
        for text in [
            "I love to count <spell>1234</spell>.",
            'say <phoneme alphabet="ipa">Siobhan</phoneme> now',
            "<break/>hello",
            "plain",
        ]:
            self.assertEqual("".join(split_markup_runs(text)), text)


class TestHasAlnum(unittest.TestCase):
    """has_alnum() is the predicate form of alnum_only(), markup included."""

    def test_agrees_with_alnum_only(self):
        for text in ["hello", "", "   ", "<break/>", "<b>hi</b>", "!!!", "😊", "5 < 10", "1234"]:
            self.assertEqual(has_alnum(text), bool(alnum_only(text)), text)

    def test_tag_name_is_not_content(self):
        self.assertFalse(has_alnum("<break/>"))


if __name__ == "__main__":
    unittest.main()


class TestOneTagRule(unittest.TestCase):
    """Every helper that decides what a tag is agrees on the same text."""

    COMPARISONS = "Is 3 < 5 and 7 > 2?"

    def test_markup_end(self):
        self.assertEqual(markup_end("a <break/> b", 2), 10)
        self.assertEqual(markup_end("a <#0.5#> b", 2), 9)
        self.assertIsNone(markup_end(self.COMPARISONS, 5))
        self.assertIsNone(markup_end("3<5 and 7>2", 1))
        self.assertIsNone(markup_end("I love you <3", 11))
        self.assertIsNone(markup_end("a", 0))

    def test_markup_end_fragment_runs_an_open_tag_to_the_end(self):
        self.assertEqual(markup_end("Hi <brea", 3, fragment=True), 8)
        self.assertEqual(markup_end("Hi <", 3, fragment=True), 4)
        self.assertIsNone(markup_end("Hi < 5", 3, fragment=True))

    def test_markup_end_crosses_a_masked_run(self):
        text = "a" + LLM_MARKUP_MASK * 3 + "b"
        self.assertEqual(markup_end(text, 1), 4)

    def test_comparisons_are_content_everywhere(self):
        text = self.COMPARISONS
        self.assertEqual(strip_markup(text), text)
        self.assertEqual(strip_complete_markup(text), text)
        self.assertEqual(alnum_only(text), "is35and72")
        # "Is 3" is four characters / three letters and digits: no cursor
        # reaches into the comparison.
        self.assertEqual(advance_by_chars(text, 0, 4), 4)
        self.assertEqual(advance_by_alnums(text, 0, 3), 4)
        self.assertEqual(advance_by_alnums(text, 4, 1), 8)

    def test_unclosed_tag_is_not_taken_as_punctuation(self):
        self.assertEqual(advance_by_alnums("Hi<break", 0, 2), 2)
        self.assertEqual(advance_by_alnums("3<5 and", 0, 1), 2)

    def test_minimax_pause_tag_is_markup_everywhere(self):
        text = "Sure <#0.5#> one"
        self.assertEqual(strip_markup(text), "Sure  one")
        self.assertEqual(strip_complete_markup(text), "Sure  one")
        self.assertEqual(alnum_only(text), "sureone")
        self.assertEqual(advance_by_chars(text, 5, 1), 13)
        self.assertEqual(advance_by_alnums(text, 0, 5), len(text) - 2)
