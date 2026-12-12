#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Shared XML/SSML markup utilities for text matching and cursor advancement.

One definition of a tag lives here, :data:`_COMPLETE_MARKUP_RE`, and every part
of the word-timestamp path goes through it: the strippers below, and the cursors
in :mod:`pipecat.utils.text.alnum_utils`. That matters because the tracker counts
the letters and digits of a text with one of them and moves through the same text
with another. If they disagreed about which characters are a tag, the two would
drift apart, as they did over a comparison such as ``"Is 3 < 5 and 7 > 2?"``,
read from the ``'<'`` to the ``'>'`` as one tag. See the definition for what is a
tag and what is content the LLM wrote.

Two notions of "what is markup" are built on that definition, and they differ on
a single point -- a ``'<'`` with no later ``'>'``:

- :func:`strip_markup` treats it as an open tag and swallows the rest of the
  string. Correct for a *fragment* that may have been cut mid-tag, such as a
  single token from a TTS word-timestamp stream.
- :func:`strip_complete_markup` treats it as content. Correct for a *complete*
  text, where a lone ``'<'`` is real (``"5 < 10"``, ``"<3"``).
"""

import re
from collections.abc import Iterator


def _iter_clean_chars(text: str) -> Iterator[tuple[int, str]]:
    """Yield ``(raw_index, char)`` for each character of *text* outside markup.

    The fragment-tolerant view of :func:`tag_end`, shared by :func:`strip_markup`
    and :func:`raw_offset_after_clean_chars` so the two can't disagree. A tag is
    skipped wherever it starts. A ``'<'`` that no ``'>'`` follows is taken for a
    tag cut off mid-way and swallows the rest of the string.
    """
    i = 0
    while i < len(text):
        ch = text[i]
        if ch == "<":
            end = tag_end(text, i)
            if end is not None:
                i = end
                continue
            if text.find(">", i + 1) == -1:
                return
        yield i, ch
        i += 1


def strip_markup(text: str) -> str:
    """Remove XML/SSML-like markup from a possibly-truncated text fragment.

    Removes the tags :func:`tag_end` recognises, whatever their names, and keeps
    everything outside them -- a ``<...>`` that is content included, such as the
    comparison in ``"3 < 5 and 7 > 2"``. An unclosed '<' swallows the rest of
    *text*, matching how a raw word-timestamp token can arrive mid-tag (see
    :func:`_iter_clean_chars`).

    For a *complete* text, use :func:`strip_complete_markup` instead.

    Used by :class:`~pipecat.utils.context.text_segment_map.TextSegmentMap` to
    match a word against a segment, where the incoming word may be a fragment of
    a still-open tag.
    """
    return "".join(ch for _, ch in _iter_clean_chars(text))


_COMPLETE_MARKUP_RE = re.compile(
    r"""<
    (?:
        (?:[^\W\d_]|[/!?#])[^>]*  # named: a letter (any script), or / ! ? #
      | \d[^>\s]*                 # a number with no whitespace in it
      | \s*                       # nothing but whitespace, if that
    )
    >""",
    re.VERBOSE,
)
"""Matched tags in a complete text: the one definition of what a tag is.

A tag is a ``<...>`` pair whose first character after the ``'<'`` is:

- a letter, in any script, or one of ``/ ! ? #``: every XML and SSML start, end
  and self-closing tag and comment (``<spell>``, ``</spell>``,
  ``<break time="500ms"/>``, ``<!-- -->``), MiniMax's ``<#0.5#>`` pause, and a
  tag spelled as words, such as Gemini's ``<short pause>``. Whitespace can come
  later, in an attribute, but never first: no tag has a space right after its
  ``'<'``.
- a digit, as long as nothing but non-whitespace follows: the numeric pause tags
  ``<500.0>`` and ``<400ms>``.

An empty pair, or one holding only whitespace, counts as well. No service sends
one, and it is what
:class:`~pipecat.utils.context.text_segment_map.TextSegmentMap` writes for the
markup that only the LLM's text carries, so a cursor crossing the LLM text can
skip it whole.

Anything else is content the LLM wrote, and a comparison is the usual case. The
``'<'`` of ``"3 < 5 and 7 > 2"`` is followed by a space, that of ``"3<5 and 7>2"``
by a digit run that a space breaks, and that of ``"a <= b"`` by ``'='``. Arrows
(``"a <-> b"``) are content the same way, and ``"I <3 this"`` has no ``'>'``.

Every caller reads the pattern through :func:`tag_end`.
"""


def tag_end(text: str, start: int) -> int | None:
    """Return the offset just past the tag starting at ``text[start]``, or ``None``.

    The one place a tag is recognised. Everything that removes or skips markup
    asks it, so that none of them can disagree about which characters are a tag:
    :func:`_iter_clean_chars` for a fragment, and the cursors in
    :mod:`pipecat.utils.text.alnum_utils`. :func:`strip_complete_markup` and
    :func:`split_markup_runs` read the pattern itself. See
    :data:`_COMPLETE_MARKUP_RE` for what counts as a tag.

    Args:
        text: The text to look in.
        start: An offset into *text*, at its ``'<'``.

    Returns:
        The offset just past the tag's ``'>'``, or ``None`` when no tag starts at
        *start*.
    """
    match = _COMPLETE_MARKUP_RE.match(text, start)
    return match.end() if match else None


def strip_complete_markup(text: str) -> str:
    """Remove tags from a complete, static text.

    Unlike :func:`strip_markup`, only removes matched tags (see
    :data:`_COMPLETE_MARKUP_RE`) -- a lone '<' with no later '>' is left in place
    as real content rather than swallowing the rest of *text*, since there is no
    streamed fragment here that could be mid-tag.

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

    A word is considered tagged if it overlaps a tag (see
    :data:`_COMPLETE_MARKUP_RE`). Anything else between a ``'<'`` and a later
    ``'>'`` is content, a lone ``'<'`` and a comparison included, and belongs to
    the untagged run. Consecutive words with the same classification form a
    single run, so whitespace inside a tag such as
    ``<phoneme alphabet="ipa">`` never splits the words it spans across runs.

    Example::

        split_markup_runs("I love to count <spell>1234</spell>.")
        # -> ["I love to count ", "<spell>1234</spell>."]

    Text with no markup yields a single run, unchanged.

    Used by :class:`~pipecat.utils.context.text_segment_map.TextSegmentMap` when
    it builds its segments, to give a tag one of its own.
    """
    tag_spans = [m.span() for m in _COMPLETE_MARKUP_RE.finditer(text)]
    if not tag_spans:
        return [text] if text else []

    runs: list[str] = []
    run_is_tagged: bool | None = None
    pos = 0

    for token in re.split(r"(\s+)", text):
        if not token:
            continue
        start, end = pos, pos + len(token)
        pos = end
        is_tagged = any(tag_start < end and start < tag_end for tag_start, tag_end in tag_spans)
        if is_tagged == run_is_tagged:
            runs[-1] += token
        else:
            runs.append(token)
            run_is_tagged = is_tagged

    return runs
