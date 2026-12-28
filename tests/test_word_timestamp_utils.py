#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

import unittest

from pipecat.utils.text.word_timestamp_utils import (
    WordTokenBuffer,
    merge_punct_tokens,
    merge_word_tokens,
)


class TestMergePunctTokens(unittest.TestCase):
    def test_empty_list(self):
        self.assertEqual(merge_punct_tokens([]), [])

    def test_all_alnum_words_pass_through(self):
        input = [("hello", 0.0), ("world", 1.0)]
        self.assertEqual(merge_punct_tokens(input), [("hello", 0.0), ("world", 1.0)])

    def test_trailing_space_merged_and_stripped(self):
        input = [("I", 0.0), (" ", 0.2)]
        self.assertEqual(merge_punct_tokens(input), [("I", 0.0)])

    def test_comma_space_merged_and_stripped(self):
        input = [("questions", 1.0), (", ", 1.2), ("explain", 1.4)]
        self.assertEqual(merge_punct_tokens(input), [("questions,", 1.0), ("explain", 1.4)])

    def test_leading_space_with_no_preceding_word_discarded(self):
        input = [(" ", 0.0), ("hello", 0.5)]
        self.assertEqual(merge_punct_tokens(input), [("hello", 0.5)])

    def test_leading_empty_string_discarded(self):
        input = [("", 0.0), ("hello", 0.5)]
        self.assertEqual(merge_punct_tokens(input), [("hello", 0.5)])

    def test_multiple_consecutive_punct_tokens_merged_and_stripped(self):
        input = [("word", 0.0), (",", 0.1), (" ", 0.2), ("next", 0.3)]
        self.assertEqual(merge_punct_tokens(input), [("word,", 0.0), ("next", 0.3)])

    def test_timestamp_of_preceding_word_is_kept(self):
        """Merged punct tokens adopt the preceding word's timestamp."""
        input = [("hello", 2.5), (",", 2.7)]
        result = merge_punct_tokens(input)
        self.assertEqual(result, [("hello,", 2.5)])

    def test_xml_tag_only_token_is_treated_as_punct(self):
        """A token that is only an XML tag (no alnum chars) merges into the preceding word."""
        input = [("word", 0.0), ("<break/>", 0.1), ("next", 0.3)]
        self.assertEqual(merge_punct_tokens(input), [("word<break/>", 0.0), ("next", 0.3)])

    def test_xml_tag_with_alnum_content_passes_through(self):
        """A token like '<spell>123</spell>' has alnum chars after stripping tags."""
        input = [("<spell>123</spell>", 0.0), ("and", 0.5)]
        self.assertEqual(merge_punct_tokens(input), [("<spell>123</spell>", 0.0), ("and", 0.5)])

    def test_inworld_style_full_stream(self):
        """Full Inworld-style raw stream produces expected merged and stripped output."""
        raw = [
            ("", 0.0),
            ("I", 0.1),
            (" ", 0.2),
            ("can", 0.3),
            (" ", 0.4),
            ("answer", 0.5),
            (" ", 0.6),
            ("questions", 0.7),
            (", ", 0.8),
            ("explain", 0.9),
            (" ", 1.0),
            ("things", 1.1),
            (".", 1.2),
        ]
        expected = [
            ("I", 0.1),
            ("can", 0.3),
            ("answer", 0.5),
            ("questions,", 0.7),
            ("explain", 0.9),
            ("things.", 1.1),
        ]
        self.assertEqual(merge_punct_tokens(raw), expected)

    def test_only_punct_tokens_returns_empty(self):
        """A list containing only punct/space tokens produces an empty result."""
        input = [(" ", 0.0), (",", 0.1), (".", 0.2)]
        self.assertEqual(merge_punct_tokens(input), [])

    def test_merged_word_ends_where_its_punctuation_ends(self):
        input = [("hello", 0.0, 0.4), (", ", 0.4, 0.5), ("world", 0.6, 1.0)]
        self.assertEqual(merge_punct_tokens(input), [("hello,", 0.0, 0.5), ("world", 0.6, 1.0)])

    def test_leading_non_whitespace_punct_attaches_to_following_word(self):
        self.assertEqual(merge_punct_tokens([("$", 0.0), ("50", 0.1)]), [("$50", 0.0)])
        self.assertEqual(
            merge_punct_tokens([("(", 0.0), ("test", 0.1), (")", 0.2)]), [("(test)", 0.0)]
        )
        self.assertEqual(
            merge_punct_tokens([("(", 0.0), ("$", 0.05), ("50", 0.1), (")", 0.2)]),
            [("($50)", 0.0)],
        )

    def test_leading_punct_preserves_start_and_end_timestamps(self):
        input = [("$", 0.0, 0.1), ("50", 0.1, 0.4)]
        self.assertEqual(merge_punct_tokens(input), [("$50", 0.0, 0.4)])

    def test_leading_cjk_opening_quote_attaches_to_following_character(self):
        input = [("「", 0.0), ("歯", 0.1), ("科", 0.2), ("」", 0.3)]
        self.assertEqual(merge_punct_tokens(input), [("「歯", 0.0), ("科」", 0.2)])

    def test_leading_punct_separated_by_space_is_discarded(self):
        self.assertEqual(merge_punct_tokens([(", ", 0.0), ("hello", 0.5)]), [("hello", 0.5)])
        self.assertEqual(merge_punct_tokens([("$", 0.0), (" ", 0.1), ("50", 0.2)]), [("50", 0.2)])
        self.assertEqual(merge_punct_tokens([("$", 0.0), (" 50", 0.2)]), [("50", 0.2)])


class TestWordTokenBuffer(unittest.TestCase):
    def test_empty_and_whitespace_only(self):
        buf = WordTokenBuffer()
        self.assertEqual(buf.add([]), [])
        self.assertEqual(buf.add([("", 0.0), (" ", 0.1), ("  ", 0.2)]), [])
        self.assertEqual(buf.flush(), [])

    def test_intra_word_colon_joins_while_colon_space_splits(self):
        tokens = [
            ("at", 0.0),
            (" ", 0.1),
            ("9", 0.2),
            (":", 0.25),
            ("00", 0.3),
            (" ", 0.4),
            ("a.m.", 0.5),
        ]
        self.assertEqual(
            merge_word_tokens(tokens),
            [("at", 0.0), ("9:00", 0.2), ("a.m.", 0.5)],
        )

        spaced_colon = [
            ("Option", 0.0),
            (" ", 0.1),
            ("1", 0.2),
            (": ", 0.25),
            ("30", 0.3),
        ]
        self.assertEqual(
            merge_word_tokens(spaced_colon),
            [("Option", 0.0), ("1:", 0.2), ("30", 0.3)],
        )

    def test_intra_word_punctuation_and_compounds(self):
        cases = [
            ([("12", 0.0), (":", 0.1), ("30", 0.2)], [("12:30", 0.0)]),
            ([("3", 0.0), (".", 0.1), ("14", 0.2)], [("3.14", 0.0)]),
            ([("1", 0.0), (",", 0.1), ("000", 0.2)], [("1,000", 0.0)]),
            ([("don", 0.0), ("'", 0.1), ("t", 0.2)], [("don't", 0.0)]),
            ([("H", 0.0), ("-", 0.1), ("1", 0.2), ("B", 0.3)], [("H-1B", 0.0)]),
            ([("a", 0.0), ("/", 0.1), ("b", 0.2)], [("a/b", 0.0)]),
            ([("2", 0.0), ("5", 0.1), ("0", 0.2)], [("250", 0.0)]),
        ]
        for tokens, expected in cases:
            with self.subTest(expected=expected):
                self.assertEqual(merge_word_tokens(tokens), expected)

    def test_leading_punctuation_and_quotes(self):
        self.assertEqual(merge_word_tokens([("$", 0.0), ("50", 0.1)]), [("$50", 0.0)])
        self.assertEqual(
            merge_word_tokens([("(", 0.0), ("test", 0.1), (")", 0.2)]), [("(test)", 0.0)]
        )
        self.assertEqual(
            merge_word_tokens([('"', 0.0), ("hello", 0.1), ('"', 0.2)]), [('"hello"', 0.0)]
        )
        self.assertEqual(
            merge_word_tokens([("costs", 0.0), (" ", 0.1), ("$", 0.2), ("50", 0.3)]),
            [("costs", 0.0), ("$50", 0.2)],
        )
        self.assertEqual(
            merge_word_tokens([("costs", 0.0), (" $", 0.1), ("50", 0.2)]),
            [("costs", 0.0), ("$50", 0.1)],
        )

    def test_leading_and_trailing_space_tokens(self):
        tokens = [
            ("hello", 0.0),
            (" world", 0.15),
            ("! ", 0.3),
            ("How", 0.45),
            (" are", 0.6),
            (" you", 0.75),
            ("?", 0.9),
        ]
        self.assertEqual(
            merge_word_tokens(tokens),
            [("hello", 0.0), ("world!", 0.15), ("How", 0.45), ("are", 0.6), ("you?", 0.75)],
        )

    def test_streaming_chunk_boundaries(self):
        buf = WordTokenBuffer()
        out = []
        # Full multi-chunk stream covering split numbers, split decimals, split clock time,
        # leading punctuation, and punctuation arriving at the start of the next chunk.
        chunks = [
            [("We", 0.0)],
            [(" ", 0.1), ("have", 0.2), (" ", 0.3), ("2", 0.4), ("5", 0.5), ("0", 0.6), (" ", 0.7)],
            [("customers", 0.8)],
            [(", ", 0.9), ("3", 1.0), (",", 1.1), ("5", 1.2)],
            [("0", 1.3), ("0", 1.4), (" ", 1.5), ("users", 1.6)],
            [(", ", 1.7), ("12", 1.8), (":", 1.85)],
            [("00", 1.9), (" ", 2.0), ("and", 2.1), (" ", 2.2), ("$", 2.3)],
            [("50", 2.4), (" ", 2.5), ("in", 2.6), (" ", 2.7), ("20", 2.8)],
            [("26", 2.9), (" ", 3.0), ("plans", 3.1)],
            [(". ", 3.2)],
            [("", 3.3)],
        ]
        for chunk in chunks:
            out.extend(buf.add(chunk))
        out.extend(buf.flush())

        self.assertEqual(
            out,
            [
                ("We", 0.0),
                ("have", 0.2),
                ("250", 0.4),
                ("customers,", 0.8),
                ("3,500", 1.0),
                ("users,", 1.6),
                ("12:00", 1.8),
                ("and", 2.1),
                ("$50", 2.3),
                ("in", 2.6),
                ("2026", 2.8),
                ("plans.", 3.1),
            ],
        )

    def test_expression_markup_preserves_internal_spaces_and_joins_split_brackets(self):
        tokens = [
            ("[calm and slow]", 0.0),
            (" ", 0.1),
            ("Hi", 0.2),
            (" ", 0.3),
            ("[", 0.4),
            ("laugh", 0.5),
            ("]", 0.6),
            (" ", 0.7),
            ("there", 0.8),
            ("  ", 0.9),
            ("friend", 1.0),
        ]
        self.assertEqual(
            merge_word_tokens(tokens),
            [
                ("[calm and slow]", 0.0),
                ("Hi", 0.2),
                ("[laugh]", 0.4),
                ("there", 0.8),
                ("friend", 1.0),
            ],
        )

    def test_standalone_symbol_surrounded_by_spaces_is_preserved(self):
        tokens = [("Hello", 0.0), (" ", 0.1), ("—", 0.2), (" ", 0.3), ("world", 0.4)]
        self.assertEqual(merge_word_tokens(tokens), [("Hello", 0.0), ("—", 0.2), ("world", 0.4)])

    def test_end_timestamps_use_last_non_whitespace_token(self):
        tokens = [
            ("9", 0.2, 0.3),
            (":", 0.3, 0.35),
            ("00", 0.35, 0.5),
            (" ", 0.5, 0.6),
            ("hello", 0.6, 0.9),
            (", ", 0.9, 1.0),
            ("world", 1.0, 1.3),
        ]
        self.assertEqual(
            merge_word_tokens(tokens),
            [("9:00", 0.2, 0.5), ("hello,", 0.6, 1.0), ("world", 1.0, 1.3)],
        )

    def test_flush_is_idempotent(self):
        buf = WordTokenBuffer()
        self.assertEqual(buf.add([("9", 0.1), (":", 0.2)]), [])
        self.assertEqual(buf.flush(), [("9:", 0.1)])
        self.assertEqual(buf.flush(), [])

    def test_unspaced_scripts_preserve_per_token_timestamps(self):
        ja_tokens = [("こんにちは", 0.0), ("、", 0.2), ("世界", 0.3), ("。", 0.5)]
        self.assertEqual(
            merge_word_tokens(ja_tokens),
            [("こんにちは、", 0.0), ("世界。", 0.3)],
        )

        zh_tokens = [("你好", 0.0), ("，", 0.2), ("世界", 0.3), ("。", 0.5)]
        self.assertEqual(
            merge_word_tokens(zh_tokens),
            [("你好，", 0.0), ("世界。", 0.3)],
        )

        quoted = [("「", 0.0), ("歯", 0.1), ("科", 0.2), ("」", 0.3)]
        self.assertEqual(
            merge_word_tokens(quoted),
            [("「歯", 0.0), ("科」", 0.2)],
        )

    def test_unspaced_scripts_across_chunks_and_mixed_with_numbers(self):
        buf = WordTokenBuffer()
        out = []
        out.extend(buf.add([("こんにちは", 0.0)]))
        out.extend(buf.add([("、", 0.2), ("世界", 0.3)]))
        out.extend(buf.add([("。", 0.5)]))
        out.extend(buf.flush())
        self.assertEqual(out, [("こんにちは、", 0.0), ("世界。", 0.3)])

        mixed = [
            ("午前", 0.0),
            ("9", 0.2),
            (":", 0.25),
            ("00", 0.3),
            ("です", 0.4),
            ("。", 0.5),
        ]
        self.assertEqual(
            merge_word_tokens(mixed),
            [("午前", 0.0), ("9:00", 0.2), ("です。", 0.4)],
        )

        thai = [("ด", 0.0), ("ี", 0.05), ("ค", 0.1), ("รับ", 0.2)]
        self.assertEqual(
            merge_word_tokens(thai),
            [("ดี", 0.0), ("ค", 0.1), ("รับ", 0.2)],
        )


if __name__ == "__main__":
    unittest.main()
