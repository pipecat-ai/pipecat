#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Text processing utilities for sentence boundary detection and tag parsing.

This module provides utilities for natural language text processing including
sentence boundary detection, email and number pattern handling, and XML-style
tag parsing for structured text content.

Sentence boundaries use sentencex's embedded language rules without external data.
"""

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import cache

# The native extension does not publish Python type stubs.
from sentencex import segment  # pyright: ignore[reportAttributeAccessIssue]

_QUOTED_WORD_END = re.compile(r"(?<!\w)([\"'“‘«‹„‟「『]+)[\w.]+\.$")
# A numbered-list marker such as "1." at the start of a line.
_LIST_MARKER = re.compile(r"(?m)^[ \t]*\d+\.(?=[ \t])")


def is_automatic_language(language: str) -> bool:
    """Whether a language setting names no language: empty, or ``"auto"``.

    Args:
        language: The language setting.

    Returns:
        True when the provider picks the language itself.
    """
    return language.strip().lower() in ("", "auto")


def resolve_sentence_tokenizer_language(language: str | None) -> str:
    """Normalize a language code for sentencex's language fallback map.

    Args:
        language: Language code, optionally with a region. None, empty, and
            automatic language selections use English.

    Returns:
        A lowercase base language code. Sentencex resolves unsupported codes.
    """
    if not isinstance(language, str):
        return "en"
    normalized = language.strip().lower().replace("_", "-").split("-")[0]
    return "en" if is_automatic_language(normalized) else normalized


@cache
def _sent_tokenizer(language: str = "en") -> Callable[[str], list[str]]:
    """Return a sentence splitter that preserves source offsets before whitespace.

    Paragraph separators belong to the following sentence. Trailing whitespace
    stays in the aggregation buffer until that sentence is emitted.
    """
    code = resolve_sentence_tokenizer_language(language)

    def tokenize(text: str) -> list[str]:
        sentences = []
        pending = ""
        for span in segment(code, text):
            pending += span
            if span.strip():
                sentence = pending.rstrip()
                sentences.append(sentence)
                pending = pending[len(sentence) :]
        return sentences

    return tokenize


SENTENCE_ENDING_PUNCTUATION: frozenset[str] = frozenset(
    {
        # Latin script punctuation (most European languages, Filipino, etc.)
        ".",
        "!",
        "?",
        ";",
        "…",
        # East Asian punctuation (Chinese (Traditional & Simplified), Japanese, Korean)
        "。",  # Ideographic full stop
        "？",  # Full-width question mark
        "！",  # Full-width exclamation mark
        "；",  # Full-width semicolon
        "．",  # Full-width period
        "｡",  # Halfwidth ideographic period
        # Indic scripts punctuation (Hindi, Sanskrit, Marathi, Nepali, Bengali, Tamil, Telugu, Kannada, Malayalam, Gujarati, Punjabi, Oriya, Assamese)
        "।",  # Devanagari danda (single vertical bar)
        "॥",  # Devanagari double danda (double vertical bar)
        # Arabic script punctuation (Arabic, Persian, Urdu, Pashto)
        "؟",  # Arabic question mark
        "؛",  # Arabic semicolon
        "۔",  # Urdu full stop
        "؏",  # Arabic sign misra (classical texts)
        # Myanmar/Burmese
        "၊",  # Myanmar sign little section
        "။",  # Myanmar sign section
        # Khmer
        "។",  # Khmer sign khan
        "៕",  # Khmer sign bariyoosan
        # Tibetan
        "།",  # Tibetan mark intersyllabic tsheg
        "༎",  # Tibetan mark delimiter tsheg bstar
        # Armenian
        "։",  # Armenian full stop
        # Ethiopic script (Amharic)
        "።",  # Ethiopic full stop
        "፧",  # Ethiopic question mark
        "፨",  # Ethiopic paragraph separator
    }
)

# Closing emphasis markers (group 1) and any sentence punctuation after them, before
# whitespace, as in "*Hi!*. Next". Strikethrough is left out: a struck sentence kept whole
# transforms to nothing, which TTSService leaves out of the context.
_EMPHASIS_CLOSER = re.compile(rf"([*_]+)[{re.escape(''.join(SENTENCE_ENDING_PUNCTUATION))}]*(?=\s)")
# A run of one emphasis marker: "**_" is the run "**" and then "_".
_EMPHASIS_RUN = re.compile(r"\*+|_+")

# Opening quotes at the end of a sentence, after its punctuation and a space ('He left. "').
_TRAILING_OPENING_QUOTES = re.compile(
    rf"(?<=[{re.escape(''.join(SENTENCE_ENDING_PUNCTUATION))}])\s+[\"'“‘«‹„‟「『]+$"
)
# The start of the sentence such a quote opens: its first character, after any
# emphasis markers that open with it ('"Are', '"**Are') and the no-break space
# French puts inside its quote marks.
_QUOTED_SENTENCE_START = re.compile(r"[\u00a0\u202f]?[*_]*[^\s*_]")

# Latin punctuation that sentencex handles well — these need sentencex's disambiguation
# because "." can appear in abbreviations, decimals, etc.
_LATIN_SENTENCE_ENDING_PUNCTUATION: frozenset[str] = frozenset({".", "!", "?", ";", "…"})

# Non-Latin sentence-ending punctuation that is always unambiguous and never needs
# the tokenizer's disambiguation logic. Used for punctuation outside its rules.
UNAMBIGUOUS_SENTENCE_ENDING_PUNCTUATION: frozenset[str] = (
    SENTENCE_ENDING_PUNCTUATION - _LATIN_SENTENCE_ENDING_PUNCTUATION
)

StartEndTags = tuple[str, str]


def replace_match(text: str, match: re.Match, old: str, new: str) -> str:
    """Replace occurrences of a substring within a matched section of text.

    Args:
        text: The input text in which replacements will be made.
        match: A regex match object representing the section of text to modify.
        old: The substring to be replaced.
        new: The substring to replace `old` with.

    Returns:
        The modified text with the specified replacements made within the matched section.
    """
    start = match.start()
    end = match.end()
    replacement = text[start:end].replace(old, new)
    text = text[:start] + replacement + text[end:]
    return text


def open_emphasis_runs(text: str) -> list[str]:
    """Find the Markdown emphasis runs that the text opens and leaves open.

    A run touching the text after it, with no letter or digit before it, opens
    (``*Hi``). A run touching the text before it, with no letter or digit after
    it, closes the innermost open runs it matches (``Hi*``). Bullets
    (``* item``), ``2*3`` and ``my_var`` neither open nor close.

    Args:
        text: The text to scan for ``*`` and ``_`` runs.

    Returns:
        The open runs, outermost first: ``["**", "_"]`` for ``**Note: _this``.
    """
    runs: list[str] = []
    for match in _EMPHASIS_RUN.finditer(text):
        run = match[0]
        before = text[match.start() - 1 : match.start()]
        after = text[match.end() : match.end() + 1]
        if before and not before.isspace() and not after.isalnum():
            while runs and run.startswith(runs[-1]):
                run = run[len(runs.pop()) :]
        if run and after and not after.isspace() and not before.isalnum():
            runs.append(run)
    return runs


def match_endofsentence(text: str, *, language: str | None = None) -> int:
    """Find the position of the end of a sentence in the provided text.

    This function uses sentencex's sentence tokenizer to detect sentence boundaries
    in the input text, combined with punctuation verification to ensure that
    single tokens without proper sentence endings aren't considered complete sentences.

    Args:
        text: The input text in which to find the end of the sentence.
        language: Language code. Defaults to English.

    Returns:
        The position of the end of the sentence if found, otherwise 0.
    """
    text = text.rstrip()

    if not text:
        return 0

    # Sentencex splits after a list marker ("1. The" -> "1.", "The"). Blank the
    # marker with equal-width spaces so it stays with its item; boundary offsets
    # still refer to the original text. The digits are blanked too because some
    # languages' rules (German, Finnish, Czech, ...) never start a sentence at a
    # digit, which would merge each item into the one before it.
    tokenizer_text = _LIST_MARKER.sub(lambda m: " " * len(m[0]), text)
    sentences = _sent_tokenizer(resolve_sentence_tokenizer_language(language))(tokenizer_text)

    if not sentences:
        return 0

    first_sentence = sentences[0]

    # With an unfinished quote such as 'She said, "Dr. S', sentencex can split
    # after '"Dr.'. Recheck a proposed split after a quoted word ending in a
    # period, letting sentencex decide whether that word is an abbreviation.
    if len(sentences) > 1 and (quote := _QUOTED_WORD_END.search(first_sentence)):
        # Group 1 contains only the opening quote characters. Replace them with
        # equal-width spaces so sentencex sees the abbreviation without the quote.
        # Boundary offsets still refer to the original text, which keeps its quotes.
        start, end = quote.span(1)
        tokenizer_text = tokenizer_text[:start] + " " * (end - start) + tokenizer_text[end:]
        sentences = _sent_tokenizer(resolve_sentence_tokenizer_language(language))(tokenizer_text)
        first_sentence = sentences[0]

    # A single span can be an incomplete fragment; require terminal punctuation.
    if len(sentences) == 1 and first_sentence == tokenizer_text:
        if text and text[-1] in SENTENCE_ENDING_PUNCTUATION:
            return len(text)
        # Additional punctuation can delimit sentences outside the selected rules.
        for i, ch in enumerate(text):
            if ch in UNAMBIGUOUS_SENTENCE_ENDING_PUNCTUATION:
                return i + 1
        return 0

    if len(sentences) > 1:
        end = len(first_sentence)
        # Until a quote's closing mark arrives, sentencex puts its opening mark at
        # the end of the sentence before it ('He left. "', 'Are'). The mark starts
        # the next sentence when that sentence follows it directly. A mark with a
        # space on either side can also be one that closes this sentence ('" Oui. "
        # Non', "'Yes. ' No", '»Ja. « Nein'), and the mark that opened it may be in
        # text the caller has already consumed, so it stays where sentencex puts it.
        quotes = _TRAILING_OPENING_QUOTES.search(first_sentence)
        if quotes and _QUOTED_SENTENCE_START.match(text, end):
            end = quotes.start()
        # Sentencex gives a span's closing markers to the next sentence ("**Hi!", "** Next").
        # Keep them here when they close a span this sentence left open.
        closer = _EMPHASIS_CLOSER.match(text, end)
        if closer:
            still_open = open_emphasis_runs(text[: closer.end(1)])
            if len(still_open) < len(open_emphasis_runs(text[:end])):
                end = closer.end()
        return end

    return 0


def parse_start_end_tags(
    text: str,
    tags: Sequence[StartEndTags],
    current_tag: StartEndTags | None,
    current_tag_index: int,
) -> tuple[StartEndTags | None, int]:
    """Parse text to identify start and end tag pairs.

    Scans the text from ``current_tag_index``: inside a tag, for its end tag;
    outside one, for the earliest start tag of any pair, and then for that
    pair's end tag after it. A pair whose start and end tags are the same,
    such as ``("^^", "^^")``, is found the same way.

    Args:
        text: The text to be parsed.
        tags: List of tuples containing start and end tags.
        current_tag: The currently active tags, if any.
        current_tag_index: Where in the text to resume scanning.

    Returns:
        The tag the text ends inside, or None, and where to resume scanning:
        just past the open tag's start, or past the last tag that closed.
    """
    index = current_tag_index
    while True:
        if current_tag:
            end = text.find(current_tag[1], index)
            if end < 0:
                return (current_tag, index)
            index = end + len(current_tag[1])
            current_tag = None
        starts = [(text.find(start, index), (start, end)) for start, end in tags]
        found = [(position, tag) for position, tag in starts if position >= 0]
        if not found:
            return (None, index)
        position, current_tag = min(found, key=lambda found_tag: found_tag[0])
        index = position + len(current_tag[0])


def longest_trailing_partial_match(text: str, candidates: Sequence[str]) -> int:
    """Find the length of the longest suffix of text that is a proper prefix of a candidate.

    Used to detect a delimiter (e.g., an XML-style start tag) that has been
    split across two text chunks: the trailing partial delimiter can be held
    back from output until the next chunk completes it, rather than being
    flushed as plain text and losing the delimiter.

    Args:
        text: The text to check for a trailing partial match.
        candidates: Full strings to match a proper prefix of against the end of text.

    Returns:
        The length of the longest matching suffix, or 0 if no candidate has a
        proper prefix matching the end of text.
    """
    longest = 0
    for candidate in candidates:
        max_len = min(len(text), len(candidate) - 1)
        for length in range(max_len, longest, -1):
            if text[-length:] == candidate[:length]:
                longest = length
                break
    return longest


@dataclass
class TextPartForConcatenation:
    """Class representing a part of text for concatenation with concatenate_aggregated_text.

    Parameters:
        text: The text content.
        includes_inter_part_spaces: Whether any necessary inter-frame
            (leading/trailing) spaces are already included in the text.
    """

    text: str
    includes_inter_part_spaces: bool

    def __str__(self):
        return f"{type(self).__name__}(text: [{self.text}], includes_inter_part_spaces: {self.includes_inter_part_spaces})"


def concatenate_aggregated_text(text_parts: list[TextPartForConcatenation]) -> str:
    """Concatenate a list of text parts into a single string.

    This function joins the provided list of text parts into a single string,
    taking into account whether or not the parts already contain spacing.

    This function is useful for aggregating text segments received from LLMs or
    transcription services.

    Args:
        text_parts: A list of text parts to concatenate.

    Returns:
        A single concatenated string.
    """
    result = ""
    last_includes_inter_part_spaces = False

    if not text_parts:
        return result

    def append_part(part: TextPartForConcatenation):
        nonlocal result
        nonlocal last_includes_inter_part_spaces
        result += part.text
        last_includes_inter_part_spaces = part.includes_inter_part_spaces

    for part in text_parts:
        # Part is empty.
        # Skip.
        if not part.text:
            continue

        # Result is as yet empty.
        # Just append.
        if not result:
            append_part(part)
            continue

        if part.includes_inter_part_spaces and last_includes_inter_part_spaces:
            # This part is part of an ongoing run that has spaces already included.
            # Just append.
            append_part(part)
        elif not part.includes_inter_part_spaces and not last_includes_inter_part_spaces:
            # This part is part of an ongoing run that has no spaces included.
            # Add a space before appending.
            result += " "
            append_part(part)
        else:
            # This part represents a transition to a new run (spaces -> no spaces, or vice versa).
            # Add a space if needed, before appending.
            if not result[-1].isspace() and not part.text[0].isspace():
                result += " "
            append_part(part)

    # NOTE: the above logic assumes that runs of text parts with
    # includes_inter_part_spaces=True are well-formed, i.e. they're not
    # actually multiple separate runs with a space-less boundary, like
    # "hello ", "world.", "goodnight ", "moon."

    # Clean up any excessive whitespace
    result = result.strip()

    return result


# Characters of scripts that are written without spaces between words (Chinese,
# Japanese kana, Thai). A word boundary can't be required next to them: in
# "你好小助手今天天气怎么样" there is no boundary between "手" and "今", because both
# are word characters.
UNSPACED_SCRIPT_CHAR_RE = re.compile(
    r"[\u0e00-\u0e7f\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\U00020000-\U0002fa1f]"
)


def compile_phrase_pattern(phrase: str) -> re.Pattern:
    """Compile a case-insensitive pattern that finds a spoken phrase in text.

    The words of the phrase may be separated by any amount of whitespace
    (including none). The match must start and end on a word boundary, except
    next to characters of scripts written without spaces (Chinese, Japanese,
    Thai), where speech-to-text output has no boundaries between words.

    Args:
        phrase: The phrase to find, for example "hey pipecat" or "小助手".

    Returns:
        The compiled pattern.
    """
    words = phrase.split()
    body = r"\s*".join(re.escape(word) for word in words)
    start = "" if words and UNSPACED_SCRIPT_CHAR_RE.match(words[0][0]) else r"\b"
    end = "" if words and UNSPACED_SCRIPT_CHAR_RE.match(words[-1][-1]) else r"\b"
    return re.compile(start + body + end, re.IGNORECASE)
