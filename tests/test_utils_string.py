#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

import unittest

from pipecat.utils.string import (
    json_text,
    longest_trailing_partial_match,
    match_endofsentence,
    parse_start_end_tags,
)


class TestUtilsString(unittest.IsolatedAsyncioTestCase):
    async def test_endofsentence(self):
        assert match_endofsentence("This is a sentence.") == 19
        assert match_endofsentence("This is a sentence!") == 19
        assert match_endofsentence("This is a sentence?") == 19
        assert match_endofsentence("This is a sentence;") == 19
        assert match_endofsentence("This is a sentence...") == 21
        assert match_endofsentence("This is a sentence. This is another one") == 19
        assert match_endofsentence("This is for Mr. and Mrs. Jones.") == 31
        assert match_endofsentence("Meet the new Mr. and Mrs.") == 25
        assert match_endofsentence("U.S.A. and N.A.S.A.") == 19
        assert match_endofsentence("USA and NASA.") == 13
        assert match_endofsentence("My number is 123-456-7890.") == 26
        assert match_endofsentence("For information, call 411.") == 26
        assert match_endofsentence("My emails are foo@pipecat.ai and bar@pipecat.ai.") == 48
        assert match_endofsentence("My email is foo.bar@pipecat.ai.") == 31
        assert match_endofsentence("My email is spell(foo.bar@pipecat.ai).") == 38
        assert match_endofsentence("My email is <spell>foo.bar@pipecat.ai</spell>.") == 46
        assert match_endofsentence("The number pi is 3.14159.") == 25
        assert match_endofsentence("Valid scientific notation 1.23e4.") == 33
        assert match_endofsentence("Valid scientific notation 0.e4.") == 31
        assert match_endofsentence("It still early, it's 3:00 a.m.") == 30
        assert not match_endofsentence("This is not a sentence")
        assert not match_endofsentence("This is not a sentence,")
        assert not match_endofsentence("This is not a sentence, ")
        assert not match_endofsentence("Ok, Mr. Smith let's ")
        assert not match_endofsentence("Dr. Walker, I presume ")
        assert not match_endofsentence("Prof. Walker, I presume ")
        assert not match_endofsentence("zweitens, und 3")
        assert not match_endofsentence("Heute ist Dienstag, der 3")  # 3. Juli 2024
        assert not match_endofsentence("America, or the U.S")  # U.S.A.
        assert not match_endofsentence("My emails are foo@pipecat.ai and bar@pipecat.ai")
        assert not match_endofsentence("The number pi is 3.14159")

    async def test_endofsentence_multilingual(self):
        """Test sentence detection across various language families and scripts."""

        # Arabic script (Arabic, Urdu, Persian)
        arabic_sentences = [
            "مرحبا؟",  # Arabic question mark
            "السلام عليكم؛",  # Arabic semicolon
            "یہ اردو ہے۔",  # Urdu full stop
        ]
        for sentence in arabic_sentences:
            assert match_endofsentence(sentence), f"Failed for Arabic/Urdu: {sentence}"

        # Should not match incomplete Arabic
        assert not match_endofsentence("مرحبا،"), "Arabic comma should not end sentence"

        chinese_sentences = [
            "你好。",
            "你好！",
            "吃了吗？",
            "安全第一；",
        ]
        for sentence in chinese_sentences:
            assert match_endofsentence(sentence), f"Failed for Chinese: {sentence}"
        assert not match_endofsentence("你好，")

        hindi_sentences = [
            "हैलो।",
            "हैलो！",
            "आप खाये हैं？",
            "सुरक्षा पहले।",
        ]
        for sentence in hindi_sentences:
            assert match_endofsentence(sentence), f"Failed for Hindi: {sentence}"
        assert not match_endofsentence("हैलो，")

        # East Asian (Japanese, Korean)
        japanese_sentences = [
            "こんにちは。",  # Japanese
            "元気ですか？",  # Japanese question
            "ありがとう！",  # Japanese exclamation
        ]
        for sentence in japanese_sentences:
            assert match_endofsentence(sentence), f"Failed for Japanese: {sentence}"

        korean_sentences = [
            "안녕하세요。",  # Korean with ideographic period
            "어떻게 지내세요？",  # Korean question
        ]
        for sentence in korean_sentences:
            assert match_endofsentence(sentence), f"Failed for Korean: {sentence}"

        # Southeast Asian scripts
        thai_sentences = [
            "สวัสดี।",  # Thai with Devanagari-style punctuation
        ]
        for sentence in thai_sentences:
            assert match_endofsentence(sentence), f"Failed for Thai: {sentence}"

        myanmar_sentences = [
            "မင်္ဂလာပါ၊",  # Myanmar little section
            "ကျေးဇူးတင်ပါတယ်။",  # Myanmar section
        ]
        for sentence in myanmar_sentences:
            assert match_endofsentence(sentence), f"Failed for Myanmar: {sentence}"

        # Other Indic scripts (same punctuation as Hindi but different scripts)
        bengali_sentences = [
            "নমস্কার।",  # Bengali
            "আপনি কেমন আছেন？",  # Bengali question (uses Latin ?)
        ]
        for sentence in bengali_sentences:
            assert match_endofsentence(sentence), f"Failed for Bengali: {sentence}"

        tamil_sentences = [
            "வணக்கம்।",  # Tamil
            "நீங்கள் எப்படி இருக்கிறீர்கள்？",  # Tamil question
        ]
        for sentence in tamil_sentences:
            assert match_endofsentence(sentence), f"Failed for Tamil: {sentence}"

        # Armenian: the full stop ends the sentence, and the question and
        # exclamation marks sit over a vowel inside a word.
        armenian_sentences = [
            "Բարև։",  # Armenian full stop
            "Ինչպե՞ս եք։",  # Armenian question mark
            "Ի՜նչ գեղեցիկ է։",  # Armenian exclamation mark
        ]
        for sentence in armenian_sentences:
            assert match_endofsentence(sentence), f"Failed for Armenian: {sentence}"

        # Ethiopic (Amharic)
        amharic_sentences = [
            "ሰላም።",  # Ethiopic full stop
            "እንዴት ነዎት፧",  # Ethiopic question mark
        ]
        for sentence in amharic_sentences:
            assert match_endofsentence(sentence), f"Failed for Amharic: {sentence}"

        # Languages using Latin punctuation (should still work)
        latin_script_sentences = [
            "Hola.",  # Spanish
            "Bonjour!",  # French
            "Guten Tag?",  # German
            "Привет.",  # Russian (Cyrillic but uses Latin punctuation)
            "Γεια σας.",  # Greek
            "שלום.",  # Hebrew
            "გამარჯობა.",  # Georgian
        ]
        for sentence in latin_script_sentences:
            assert match_endofsentence(sentence), f"Failed for Latin script: {sentence}"

    async def test_endofsentence_ignores_marks_inside_words(self):
        """A mark written inside a word doesn't end a sentence there."""
        # Armenian question and exclamation marks sit over the stressed vowel.
        for language in (None, "hy"):
            with self.subTest(language=language):
                assert match_endofsentence("Ո՞վ", language=language) == 0
                assert match_endofsentence("Ինչո՞", language=language) == 0
                assert match_endofsentence("Ի՜նչ", language=language) == 0
                assert match_endofsentence("Ո՞վ է նա։ Նա", language=language) == 9
                assert match_endofsentence("Ի՜նչ գեղեցիկ է։ Նա", language=language) == 15

        # The Lao cancellation mark silences the consonant it sits on.
        for language in (None, "lo"):
            with self.subTest(language=language):
                assert match_endofsentence("ໃຊ້ໄຟລ໌ນີ້", language=language) == 0

    async def test_endofsentence_cjk_closing_marks(self):
        """A closing quote or bracket stays with the sentence it closes."""
        cases = [
            # 『』 is the Japanese quote inside 「」; 〈〉 marks titles and quotes.
            ("ja", "『終わりです。』彼はそう書いた。", "『終わりです。』"),
            ("zh", "他说：〈我们走吧。〉大家都同意了。", "他说：〈我们走吧。〉"),
            # A sentence inside full-width brackets doesn't end the one around it.
            (
                "ja",
                "【お知らせです。】明日は休みです。来週です。",
                "【お知らせです。】明日は休みです。",
            ),
            (
                "ja",
                "［注：例です。］〔参考です。〕次の文です。最後です。",
                "［注：例です。］〔参考です。〕次の文です。",
            ),
            ("zh", "〖附录。〗这里是说明。下一句。", "〖附录。〗这里是说明。"),
        ]
        for language, text, first_sentence in cases:
            for lang in (None, language):
                with self.subTest(text=text, language=lang):
                    assert match_endofsentence(text, language=lang) == len(first_sentence)

    async def test_endofsentence_cjk_with_lookahead(self):
        """Test sentence detection for CJK text with lookahead characters.

        This tests the NLTK fallback path: NLTK returns entire text as one
        sentence because it doesn't support CJK languages, but unambiguous
        punctuation is detected via the fallback scan.
        """
        # Japanese: sentence + lookahead character
        assert match_endofsentence("こんにちは。元") == 6
        assert match_endofsentence("元気ですか？は") == 6
        assert match_endofsentence("ありがとう！次") == 6

        # Chinese: sentence + lookahead character
        assert match_endofsentence("你好世界。下") == 5
        assert match_endofsentence("你好吗？我") == 4

        # Korean: sentence + lookahead character
        assert match_endofsentence("안녕하세요。다") == 6

        # Multiple CJK sentences with lookahead - should return first sentence
        assert match_endofsentence("こんにちは。元気ですか？は") == 6

        # Indic script with lookahead
        assert match_endofsentence("हैलो।अ") == 5

        # Arabic with lookahead
        assert match_endofsentence("مرحبا؟ك") == 6

    async def test_endofsentence_latin_not_affected_by_fallback(self):
        """Verify that the CJK fallback does not change behavior for Latin text."""
        # These should still return 0 - Latin "." is NOT in the unambiguous set
        assert not match_endofsentence("Mr. S")
        assert not match_endofsentence("Ok, Mr. Smith let's ")
        assert not match_endofsentence("The number pi is 3.14159")
        assert not match_endofsentence("America, or the U.S")

        # These should still return correct values via NLTK path
        assert match_endofsentence("This is a sentence. This is another one") == 19
        assert match_endofsentence("For information, call 411.") == 26

    async def test_endofsentence_numbered_list_marker(self):
        # A line-start list marker is not a sentence on its own.
        assert not match_endofsentence("1. T")
        assert not match_endofsentence("  12. The")
        assert not match_endofsentence("Options:\n1. Take")
        assert match_endofsentence("1. Take a walk.\n2. Read") == 15
        assert match_endofsentence("Pick one.\n1. Walk") == 9
        # Numbers that end a sentence still split.
        assert match_endofsentence("The answer is 1. Next") == 16
        assert match_endofsentence("1990.\nThat was the year") == 5
        # The marker stays masked when an unfinished quote triggers a recheck.
        assert not match_endofsentence('1. She said, "Dr. Smith')
        # Languages whose rules never start a sentence at a digit still split
        # between items.
        for language in ("de", "da", "fi", "cs", "sk", "ca"):
            assert match_endofsentence("1. Zug nehmen.\n2. Auto", language=language) == 14

    async def test_endofsentence_numbered_list_multilingual(self):
        # (language, first item, start of the next item)
        cases = [
            ("en", "Options:\n1. Take the train.", "\n2. Drive"),
            ("fr", "Voici les options :\n1. Prendre le train.", "\n2. Prendre"),
            ("de", "Optionen:\n1. Den Zug nehmen.", "\n2. Mit"),
            ("es", "Opciones:\n1. Tomar el tren.", "\n2. Ir"),
            ("it", "Opzioni:\n1. Prendi il treno.", "\n2. Vai"),
            ("pt", "Opções:\n1. Pegar o trem.", "\n2. Ir"),
            ("ru", "Варианты:\n1. Поехать на поезде.", "\n2. Поехать"),
            ("hi", "विकल्प:\n1. ट्रेन लें।", "\n2. कार"),
            ("hi", "विकल्प:\n१. ट्रेन लें।", "\n२. कार"),
            ("ar", "الخيارات:\n1. ركوب القطار.", "\n2. قيادة"),
            ("ar", "الخيارات:\n١. ركوب القطار.", "\n٢. قيادة"),
            ("ja", "選択肢：\n1. 電車に乗る。", "\n2. 車で"),
            ("zh", "选项：\n1. 坐火车。", "\n2. 开车"),
        ]
        for language, first, rest in cases:
            with self.subTest(language=language, text=first + rest):
                assert match_endofsentence(first + rest, language=language) == len(first)

    async def test_endofsentence_emphasis_closer(self):
        assert match_endofsentence("**Great question!** Let") == 19
        assert match_endofsentence("**_Wow!_** That") == 10
        assert match_endofsentence("*Wow **really**!* Next") == 17
        assert match_endofsentence("**Note: _this matters!_** Next") == 25
        assert match_endofsentence("**Bold *and italic!*** Next") == 22
        assert match_endofsentence("_Set my_var to 2*3!_ Next") == 20
        assert match_endofsentence("I loved *Oklahoma!*. It") == 20
        assert match_endofsentence("**नमस्ते!**। आप", language="hi") == 12
        # Markers that close no span opened in the sentence stay.
        assert match_endofsentence("*Prices\nvary* by store.* Terms") == 23
        assert match_endofsentence("Our **best** plan is free.* Terms") == 26
        assert match_endofsentence("* Free shipping on orders.* Some") == 26

    async def test_endofsentence_streaming_tokens(self):
        """Test the specific use case of streaming LLM tokens."""

        # These are the scenarios that were problematic with the original regex
        # Single tokens should not be considered complete sentences
        assert not match_endofsentence("Hello"), "Single token should not be sentence"
        assert not match_endofsentence("world"), "Single token should not be sentence"
        assert not match_endofsentence("The"), "Single token should not be sentence"
        assert not match_endofsentence("quick"), "Single token should not be sentence"

        # But accumulating tokens should eventually form sentences
        assert not match_endofsentence("Hello world"), "No punctuation = incomplete"
        assert match_endofsentence("Hello world.") == 12, "With punctuation = complete"

        # Test progressive building (simulating token streaming)
        tokens = ["The", " quick", " brown", " fox", " jumps", "."]
        accumulated = ""
        for i, token in enumerate(tokens):
            accumulated += token
            if i < len(tokens) - 1:  # All but the last token
                assert not match_endofsentence(accumulated), (
                    f"Should be incomplete at token {i}: '{accumulated}'"
                )
            else:  # Last token adds the period
                assert match_endofsentence(accumulated) == len(accumulated), (
                    f"Should be complete: '{accumulated}'"
                )

        # Test with multiple sentences
        assert match_endofsentence("First sentence. Second incomplete") == 15, (
            "Should return end of first sentence"
        )


class TestStartEndTags(unittest.IsolatedAsyncioTestCase):
    async def test_empty(self):
        assert parse_start_end_tags("", [], None, 0) == (None, 0)
        assert parse_start_end_tags("Hello from Pipecat!", [], None, 0) == (None, 0)

    async def test_simple(self):
        # (<a>, </a>)
        assert parse_start_end_tags("Hello from <a>Pipecat</a>!", [("<a>", "</a>")], None, 0) == (
            None,
            25,
        )
        assert parse_start_end_tags("Hello from <a>Pipecat", [("<a>", "</a>")], None, 0) == (
            ("<a>", "</a>"),
            14,
        )
        assert parse_start_end_tags("Hello from <a>Pipecat", [("<a>", "</a>")], None, 6) == (
            ("<a>", "</a>"),
            14,
        )

        # (spell(, ))
        assert parse_start_end_tags("Hello from spell(Pipecat)!", [("spell(", ")")], None, 0) == (
            None,
            25,
        )
        assert parse_start_end_tags("Hello from spell(Pipecat", [("spell(", ")")], None, 0) == (
            ("spell(", ")"),
            17,
        )

    async def test_multiple(self):
        # (<a>, </a>)
        assert parse_start_end_tags(
            "Hello from <a>Pipecat</a>! Hello <a>World</a>!", [("<a>", "</a>")], None, 0
        ) == (
            None,
            45,
        )

        assert parse_start_end_tags(
            "Hello from <a>Pipecat</a>! Hello <a>World", [("<a>", "</a>")], None, 0
        ) == (
            ("<a>", "</a>"),
            36,
        )

    async def test_several_pairs(self):
        tags = [("<a>", "</a>"), ("spell(", ")")]
        # A tag of any pair opens, not only the first pair's.
        assert parse_start_end_tags("Hello spell(Pip", tags, None, 0) == (("spell(", ")"), 12)
        assert parse_start_end_tags("<a>Hi</a> and spell(Pipecat) now", tags, None, 0) == (
            None,
            28,
        )

    async def test_a_pair_with_one_delimiter(self):
        tags = [("**", "**")]
        assert parse_start_end_tags("It's **back", tags, None, 0) == (("**", "**"), 7)
        assert parse_start_end_tags("It's **back up** now", tags, None, 0) == (None, 16)


class TestLongestTrailingPartialMatch(unittest.IsolatedAsyncioTestCase):
    async def test_empty_and_no_match(self):
        assert longest_trailing_partial_match("", ["<a>"]) == 0
        assert longest_trailing_partial_match("Hello", []) == 0
        assert longest_trailing_partial_match("Hello", ["<a>"]) == 0

    async def test_single_candidate(self):
        assert longest_trailing_partial_match("Hello <", ["<think>"]) == 1
        assert longest_trailing_partial_match("Hello <thin", ["<think>"]) == 5
        # A complete candidate is not a partial match (proper prefixes only).
        assert longest_trailing_partial_match("Hello <think>", ["<think>"]) == 0

    async def test_text_shorter_than_candidate(self):
        assert longest_trailing_partial_match("<th", ["<think>"]) == 3

    async def test_multiple_candidates_longest_wins(self):
        # "<te" matches "<test>" (3) over the shared "<t" prefix of "<think>" (2).
        assert longest_trailing_partial_match("Hi <te", ["<think>", "<test>"]) == 3
        assert longest_trailing_partial_match("Hi <th", ["<think>", "<test>"]) == 3
        # Shared prefix alone matches both; length is the same either way.
        assert longest_trailing_partial_match("Hi <t", ["<think>", "<test>"]) == 2
        # Candidate order doesn't change the result.
        assert longest_trailing_partial_match("Hi <te", ["<test>", "<think>"]) == 3

    async def test_single_char_candidate_has_no_proper_prefix(self):
        assert longest_trailing_partial_match("Hello <", ["<"]) == 0


class TestJsonText(unittest.TestCase):
    def test_non_ascii_text_is_written_as_is(self):
        assert json_text({"user": "六点 😀"}) == '{"user": "六点 😀"}'
        assert json_text(["छह बजे"], indent=2) == '[\n  "छह बजे"\n]'

    def test_an_emoji_cut_in_half_is_joined_or_replaced(self):
        assert json_text(["\ud83d" + "\ude00"]) == '["😀"]'
        assert json_text(["ok \ud83d", "\ude00 ok"]) == '["ok \ufffd", "\ufffd ok"]'


if __name__ == "__main__":
    unittest.main()
