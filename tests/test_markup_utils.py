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
    raw_offset_after_clean_chars,
    split_markup_runs,
    strip_complete_markup,
    strip_markup,
    tag_end,
)

# A '<' and a later '>' used to compare are content, and so is anything else
# between the two that opens no tag. Real tags sit beside them here, the way a
# sentence holds both.
COMPARISONS_AND_TAGS = [
    "Is 3 < 5 and 7 > 2?",
    "Is 3<5 and 7>2?",
    "a <= b and c >= d",
    "I love you <3 and you > me",
    "a <-> b when x > 0",
    "x < y <break/> z",
    "Sure <#0.5#> one moment",
    "Hello <500.0> world",
    "I love to count <spell>1234</spell>.",
    "<card>4111 1111</card>",
]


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

    def test_strip_markup_keeps_a_comparison(self):
        # A '<' that opens no tag is content here too. Only one with no '>' after
        # it is taken for a tag cut off mid-way.
        self.assertEqual(strip_markup("3 < 5 and 7 > 2?"), "3 < 5 and 7 > 2?")
        self.assertEqual(strip_markup("3 < 5"), "3 ")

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

    def test_raw_len_agrees_with_strip_markup_over_comparisons(self):
        for t in COMPARISONS_AND_TAGS:
            clean = strip_markup(t)
            pos = raw_offset_after_clean_chars(t, len(clean))
            self.assertEqual(strip_markup(t[:pos]), clean, t)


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
        # No tag has a space right after its '<', a digit run that a space breaks,
        # or '=' there, so none of these opens one.
        for text in [
            "Is 3 < 5 and 7 > 2?",
            "Is 3<5 and 7>2?",
            "a <= b and c >= d",
            "I love you <3 and you > me",
            "a <-> b when x > 0",
        ]:
            self.assertEqual(strip_complete_markup(text), text)

    def test_strip_complete_markup_keeps_a_comparison_beside_a_tag(self):
        self.assertEqual(strip_complete_markup("x < y <break/> z"), "x < y  z")

    def test_strip_complete_markup_removes_tags_however_they_are_spelled(self):
        for text, stripped in [
            ("hello <spell>1234</spell> world", "hello 1234 world"),
            ("a <break/> b", "a  b"),
            ('a <break time="500ms"/> b', "a  b"),
            ("a <!-- note --> b", "a  b"),
            ('a <?xml version="1.0"?> b', "a  b"),
            ('a <mstts:express-as style="cheerful">hi</mstts:express-as> b', "a hi b"),
            # Gemini's is a tag spelled as words, and a letter of any script names one.
            ("Sure <short pause> one moment", "Sure  one moment"),
            ("你好 <停顿> 世界", "你好  世界"),
        ]:
            self.assertEqual(strip_complete_markup(text), stripped, text)

    def test_strip_complete_markup_removes_the_minimax_pause_tag(self):
        # MiniMaxExpressionAdapter.format_pause() writes a pause as <#0.5#>.
        self.assertEqual(strip_complete_markup("Sure <#0.5#> one moment"), "Sure  one moment")

    def test_strip_complete_markup_removes_numeric_pause_tags(self):
        # Rime's pause tag, and one that carries its unit.
        self.assertEqual(strip_complete_markup("Hello <500.0> world"), "Hello  world")
        self.assertEqual(strip_complete_markup("Hello <400ms> world"), "Hello  world")

    def test_strip_complete_markup_strips_an_otherwise_empty_pair(self):
        # No service sends one. The only source is TextSegmentMap._llm_scan, which
        # stands the LLM's own 2-char ">>" for a tag of the same length this way
        # so the cursors cross it whole. strip_complete_markup strips it on main
        # too — the old regex r"<[^>]+>" doesn't match, but the old cursors used
        # to skip any "<...>" via text.find(">"), so agreement is what matters.
        self.assertEqual(strip_complete_markup("a <> b"), "a  b")
        self.assertEqual(strip_complete_markup("a < > b"), "a  b")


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
        for text in ["Is 3 < 5 and 7 > 2?", "Is 3<5 and 7>2?"]:
            self.assertEqual(split_markup_runs(text), [text])

    def test_numeric_pause_tag_gets_its_own_run(self):
        self.assertEqual(split_markup_runs("Hello <400ms> world"), ["Hello ", "<400ms>", " world"])

    def test_only_the_tag_is_split_out_beside_a_comparison(self):
        # As on main, a tag that whitespace sets apart gets a run of its own.
        self.assertEqual(split_markup_runs("x < y <break/> z"), ["x < y ", "<break/>", " z"])

    def test_runs_concatenate_back_to_the_input(self):
        for text in [
            "I love to count <spell>1234</spell>.",
            'say <phoneme alphabet="ipa">Siobhan</phoneme> now',
            "<break/>hello",
            "plain",
        ]:
            self.assertEqual("".join(split_markup_runs(text)), text)

    def test_runs_concatenate_back_to_a_text_holding_both(self):
        for text in COMPARISONS_AND_TAGS:
            self.assertEqual("".join(split_markup_runs(text)), text)


class TestHasAlnum(unittest.TestCase):
    """has_alnum() is the predicate form of alnum_only(), markup included."""

    def test_agrees_with_alnum_only(self):
        for text in ["hello", "", "   ", "<break/>", "<b>hi</b>", "!!!", "😊", "5 < 10", "1234"]:
            self.assertEqual(has_alnum(text), bool(alnum_only(text)), text)

    def test_tag_name_is_not_content(self):
        self.assertFalse(has_alnum("<break/>"))

    def test_comparison_is_content(self):
        self.assertEqual(alnum_only("Is 3 < 5 and 7 > 2?"), "is35and72")

    def test_pause_tags_are_not_content(self):
        self.assertEqual(alnum_only("Sure <#0.5#> one <500.0> moment"), "sureonemoment")


class TestTagEnd(unittest.TestCase):
    """tag_end() is the one place a tag is recognised; every caller asks it."""

    def test_ends_a_tag_where_its_gt_does(self):
        self.assertEqual(tag_end("<spell>1234</spell>", 0), 7)
        self.assertEqual(tag_end("a <spell>1234</spell>", 2), 9)
        self.assertEqual(tag_end("Sure <#0.5#>", 5), 12)
        self.assertEqual(tag_end("a <400ms> b", 2), 9)

    def test_answers_for_the_offset_given(self):
        # It answers for text[start] alone, not for the next '<' along.
        self.assertIsNone(tag_end("a < spell>", 2))

    def test_content_opens_no_tag(self):
        for text, start in [
            ("Is 3 < 5 and 7 > 2?", 5),
            ("Is 3<5 and 7>2?", 4),
            ("a <= b", 2),
            ("5 < 10", 2),
            ("a <-> b", 2),
        ]:
            self.assertIsNone(tag_end(text, start), text)

    def test_an_empty_or_blank_pair_is_a_tag(self):
        # No service sends one. The only source is _llm_scan, which writes a same-
        # length pair for the LLM's own 2-char ">>" so a cursor can cross it whole.
        self.assertEqual(tag_end("a <> b", 2), 4)
        self.assertEqual(tag_end("a < > b", 2), 5)


class TestCursorsShareTheTagDefinition(unittest.TestCase):
    """The cursors in alnum_utils skip what the strippers remove, and nothing else.

    WordCompletionTracker counts the letters and digits a word spoke with
    alnum_only() and moves through the LLM's text with these cursors. A cursor
    that skipped a span the stripper kept would run ahead of the audio; one that
    stopped short of a span the stripper removed would fall behind it. So over a
    text holding comparisons and tags both, walking the raw text with a cursor has
    to cover exactly what the stripped text holds.
    """

    def test_chars_cursor_crosses_what_the_stripper_removes(self):
        # The first n stripped characters are the raw text up to the cursor.
        for text in COMPARISONS_AND_TAGS:
            stripped = strip_complete_markup(text)
            for n in range(len(stripped) + 1):
                pos = advance_by_chars(text, 0, n)
                self.assertEqual(strip_complete_markup(text[:pos]), stripped[:n], (text, n))

    def test_alnum_cursor_spends_what_the_stripper_keeps(self):
        # Moving past k letters and digits covers exactly k of them.
        for text in COMPARISONS_AND_TAGS:
            total = len(alnum_only(text))
            for k in range(total + 1):
                pos = advance_by_alnums(text, 0, k)
                self.assertEqual(len(alnum_only(text[:pos])), k, (text, k))

    def test_cursors_walk_through_a_comparison(self):
        text = "Is 3 < 5 and 7 > 2?"
        self.assertEqual(advance_by_chars(text, 5, 2), 7)
        self.assertEqual(advance_by_alnums(text, 0, 4), 8)


if __name__ == "__main__":
    unittest.main()
