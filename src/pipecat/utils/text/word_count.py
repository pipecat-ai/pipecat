#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Spoken-word counting for transcripts that may omit spaces."""

import unicodedata

# Combining and halfwidth forms of dakuten and handakuten.
_KANA_VOICING_MARKS = "\u3099\u309a\uff9e\uff9f"

# Chinese and Japanese letters, including supplementary ideographs. Hangul is
# omitted: Korean separates words with spaces, so a Hangul token stays one word.
_CJK_RANGES = (
    (0x3400, 0x4DBF),  # CJK Unified Ideographs Extension A
    (0x4E00, 0x9FFF),  # CJK Unified Ideographs
    (0xF900, 0xFAFF),  # CJK Compatibility Ideographs
    (0x3040, 0x30FF),  # Hiragana and Katakana
    (0x31F0, 0x31FF),  # Katakana Phonetic Extensions
    (0xFF66, 0xFF9D),  # Halfwidth Katakana
    (0x20000, 0x2A6DF),  # CJK Unified Ideographs Extension B
    (0x2A700, 0x2B73F),  # CJK Unified Ideographs Extension C
    (0x2B740, 0x2B81F),  # CJK Unified Ideographs Extension D
    (0x2B820, 0x2CEAF),  # CJK Unified Ideographs Extension E
    (0x2CEB0, 0x2EBEF),  # CJK Unified Ideographs Extension F
    (0x2EBF0, 0x2EE5F),  # CJK Unified Ideographs Extension I
    (0x2F800, 0x2FA1F),  # CJK Compatibility Ideographs Supplement
    (0x30000, 0x3134F),  # CJK Unified Ideographs Extension G
    (0x31350, 0x323AF),  # CJK Unified Ideographs Extension H
    (0x323B0, 0x3347F),  # CJK Unified Ideographs Extension J
)


def _is_cjk_word_char(char: str) -> bool:
    """Whether *char* is a Chinese or Japanese letter, not punctuation in those blocks."""
    code = ord(char)
    if not any(start <= code <= end for start, end in _CJK_RANGES):
        return False
    return char not in _KANA_VOICING_MARKS and not unicodedata.category(char).startswith("P")


def count_spoken_words(text: str) -> int:
    """Count spoken words, treating each Chinese or Japanese character as a word.

    Whitespace-separated tokens count as one word, the same as ``str.split``.
    Chinese and Japanese are written without spaces between words, so each
    ideograph, hiragana, or katakana character inside a token counts as one
    word. Punctuation and kana voicing marks in that token add no words.
    A run of other characters, such as a Latin word or a number, still counts
    as one word.

    Args:
        text: Transcript or reply text.

    Returns:
        The number of spoken words.
    """
    total = 0
    for token in text.split():
        if not any(_is_cjk_word_char(char) for char in token):
            total += 1
            continue
        in_run = False
        for char in token:
            if char in _KANA_VOICING_MARKS:
                continue
            if _is_cjk_word_char(char):
                total += 1
                in_run = False
            elif unicodedata.category(char).startswith("P"):
                in_run = False
            elif not in_run:
                total += 1
                in_run = True
    return total
