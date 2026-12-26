#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Shared XML/SSML markup utilities for text matching and cursor advancement.

What counts as a tag is decided in one place, :func:`markup_end`, by the
text after the ``'<'``: a tag opens with a letter, ``'/'``, ``'!'`` or ``'?'``
(``<break/>``, ``</spell>``, ``<!-- -->``), or is a single word with no spaces,
such as Rime's ``<500.0>``, MiniMax's ``<#0.5#>`` or Gradium's ``<[happy]>``.
Any other ``'<'`` is content, so comparisons like
``"3 < 5 and 7 > 2"`` or ``"a <= b"`` are left alone.

Two views of markup are built on that rule, and they differ on a single point
-- a ``'<'`` that could open a tag but has no ``'>'`` yet:

- :func:`strip_markup` treats it as an open tag and swallows the rest of the
  string. Correct for a *fragment* that may have been cut mid-tag, such as a
  single token from a TTS word-timestamp stream.
- :func:`strip_complete_markup` treats it as content. Correct for a *complete*
  text, where an unclosed ``'<'`` is real (``"<3"``).

Every markup decision in the word-timestamp path routes through these, so the
callers can't disagree about which characters are a tag.
"""

import re
from collections.abc import Iterator


def _iter_clean_chars(text: str) -> Iterator[tuple[int, str]]:
    """Yield ``(raw_index, char)`` for each character of *text* outside markup.

    The fragment-tolerant view of markup shared by :func:`strip_markup` and
    :func:`raw_offset_after_clean_chars`, so the two can't disagree. A tag still
    open at the end of *text* swallows the rest of it.
    """
    pos = 0
    while pos < len(text):
        end = markup_end(text, pos, fragment=True)
        if end is not None:
            pos = end
        else:
            yield pos, text[pos]
            pos += 1


def strip_markup(text: str) -> str:
    """Remove XML/SSML-like markup from a possibly-truncated text fragment.

    Syntax-based, not tag-name based: removes every tag :func:`markup_end`
    recognizes and preserves text outside them. A tag still open at the end
    swallows the rest of *text*, matching how a raw word-timestamp token can
    arrive mid-tag (see :func:`_iter_clean_chars`).

    For a *complete* text, use :func:`strip_complete_markup` instead.

    Used by :class:`~pipecat.utils.context.text_segment_map.TextSegmentMap` to
    match a word against a segment, where the incoming word may be a fragment of
    a still-open tag.
    """
    return "".join(ch for _, ch in _iter_clean_chars(text))


_TAG_BODY = r"(?:[A-Za-z/!?][^>]*|[^\s<=>][^>\s]*)"
"""What may follow a tag's ``'<'``: a letter, ``'/'``, ``'!'`` or ``'?'`` and
then anything up to the ``'>'``, or a single word with no spaces that doesn't
open with ``'<'``, ``'='`` or ``'>'``."""

_COMPLETE_MARKUP_RE = re.compile(rf"<{_TAG_BODY}>")
"""A complete tag, from its ``'<'`` to its ``'>'``."""

_OPEN_MARKUP_RE = re.compile(rf"<{_TAG_BODY}?\Z")
"""A ``'<'`` at the end of a fragment that could still become a tag."""

LLM_MARKUP_MASK = "\x00"
"""Fills a span the caller has marked as markup, for text no one reads.

A run of it counts as a tag in :func:`markup_end`, and so is crossed for free by
:func:`~pipecat.utils.text.alnum_utils.advance_by_chars` and
:func:`~pipecat.utils.text.alnum_utils.advance_by_alnums`.
"""


def markup_end(text: str, pos: int, *, fragment: bool = False) -> int | None:
    """Return the position just past the tag that starts at *pos*, or None.

    The single definition of a tag in the word-timestamp path (see the module
    docstring). A run of :data:`LLM_MARKUP_MASK` also counts as one.

    Args:
        text: The text to look in.
        pos: Where the tag would start.
        fragment: Whether *text* may end mid-tag. If so, a ``'<'`` that could
            still open a tag but has no ``'>'`` runs to the end of *text*.

    Returns:
        The position just past the tag, or None when no tag starts at *pos*.
    """
    if pos >= len(text):
        return None
    if text[pos] == LLM_MARKUP_MASK:
        end = pos
        while end < len(text) and text[end] == LLM_MARKUP_MASK:
            end += 1
        return end
    if text[pos] != "<":
        return None
    match = _COMPLETE_MARKUP_RE.match(text, pos)
    if match:
        return match.end()
    if fragment and _OPEN_MARKUP_RE.match(text, pos):
        return len(text)
    return None


def has_markup(text: str) -> bool:
    """Return True if *text* holds a tag, or a ``'<'`` that could still open one."""
    return any(markup_end(text, i, fragment=True) is not None for i in range(len(text)))


def strip_complete_markup(text: str) -> str:
    """Remove well-formed '<...>' markup from a complete, static text.

    Unlike :func:`strip_markup`, only strips complete tags -- a ``'<'`` with no
    later ``'>'`` is left in place as real content rather than swallowing the
    rest of *text*, since there is no streamed fragment here that could be
    mid-tag.

    Used by
    :attr:`~pipecat.utils.context.text_segment_map.TextSegment.is_transformed`,
    by :func:`~pipecat.utils.text.alnum_utils.alnum_only`, and by
    :class:`~pipecat.utils.context.word_completion_tracker.WordCompletionTracker`
    to default ``user_facing_text`` to a tag-free string.
    """
    return _COMPLETE_MARKUP_RE.sub("", text)


def raw_offset_after_clean_chars(text: str, n: int) -> int:
    """Return the raw offset into *text* just past its *n*-th markup-stripped char.

    Inverse of :func:`strip_markup` for a prefix: where ``strip_markup`` collects
    every non-markup char, this finds the raw index one past the *n*-th of them --
    converting a match measured in markup-stripped space back to a raw offset.
    Returns ``len(text)`` when *text* has fewer than *n* non-markup chars.
    """
    if n <= 0:
        return 0
    seen = 0
    for i, _ in _iter_clean_chars(text):
        seen += 1
        if seen == n:
            return i + 1
    return len(text)


def split_markup_runs(text: str) -> list[str]:
    """Split *text* into alternating runs of tagged and untagged words.

    A word is considered tagged if it overlaps a complete ``'<...>'`` pair. A lone
    ``'<'`` is treated as content, not as the start of a tag (see
    :func:`strip_complete_markup`). Consecutive words with the same classification
    form a single run, so whitespace inside a tag such as
    ``<phoneme alphabet="ipa">`` never splits the words it spans across runs.

    Example::

        split_markup_runs("I love to count <spell>1234</spell>.")
        # -> ["I love to count ", "<spell>1234</spell>."]

    Text with no markup yields a single run, unchanged. Both the tokens and the
    tag spans come in text order and a tag span never overlaps another, so the
    spans are walked once rather than rescanned for every token.

    Used by :class:`~pipecat.utils.context.text_segment_map.TextSegmentMap` when
    it builds its segments, to give a tag one of its own.
    """
    tag_spans = [m.span() for m in _COMPLETE_MARKUP_RE.finditer(text)]
    if not tag_spans:
        return [text] if text else []

    runs: list[str] = []
    run_is_tagged: bool | None = None
    pos = 0
    span_index = 0

    for token in re.split(r"(\s+)", text):
        if not token:
            continue
        start, end = pos, pos + len(token)
        pos = end
        # A span that ends at or before this token starts can't overlap it, and
        # the next token starts even later, so drop it for good. What's left is
        # the first span that could still overlap: the token is tagged if that
        # one starts before the token ends.
        while span_index < len(tag_spans) and tag_spans[span_index][1] <= start:
            span_index += 1
        is_tagged = span_index < len(tag_spans) and tag_spans[span_index][0] < end
        if is_tagged == run_is_tagged:
            runs[-1] += token
        else:
            runs.append(token)
            run_is_tagged = is_tagged

    return runs
