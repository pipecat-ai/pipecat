#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Utilities for normalizing word-timestamp streams from TTS services."""

from collections.abc import Sequence

from pipecat.utils.context.word_timestamp_tracker import WordTime, word_time_end
from pipecat.utils.string import UNSPACED_SCRIPT_CHAR_RE
from pipecat.utils.text.alnum_utils import has_alnum


class WordTokenBuffer:
    """Assemble whitespace-delimited words from sub-word timestamp tokens.

    Some TTS services (e.g. Inworld) include explicit whitespace in their
    word-timestamp stream (``" "``, ``", "``, ``": "``) while emitting bare
    punctuation, digits, or word fragments as separate tokens without
    whitespace (``["9", ":", "00"]``, ``["$", "50"]``, ``["2", "5", "0"]``).
    A token sequence can also straddle streaming messages (``["12", ":"]``
    followed by ``["00", "."]``).

    Tokens with no whitespace between them are joined into a single word using
    the first token's start timestamp and the last non-whitespace token's end
    timestamp (when reported). Any leading, trailing, or standalone whitespace
    closes the pending word and releases it; a trailing word not yet closed by
    whitespace stays buffered until the next :meth:`add` continues or closes
    it, or until :meth:`flush` is called. Whitespace inside a single token
    (such as multi-word expression markup like ``"[calm and slow]"``) is
    preserved intact. Alphanumeric tokens containing characters from scripts
    written without inter-word spaces (Chinese, Japanese, Thai) also close any
    preceding alphanumeric word so per-token timestamps are preserved even when
    the service language is omitted, while adjacent punctuation and combining
    marks still attach.
    """

    def __init__(self):
        """Initialize an empty token buffer."""
        self._pending: tuple[str, float, float | None] | None = None

    def _take_pending(self) -> WordTime | None:
        if self._pending is None:
            return None
        word, start, end = self._pending
        self._pending = None
        return (word, start) if end is None else (word, start, end)

    def add(self, word_times: Sequence[WordTime]) -> list[WordTime]:
        """Feed a chunk of raw word-timestamp tokens and return completed words.

        Args:
            word_times: Raw ``(word, timestamp)`` pairs, or ``(word, timestamp,
                end)`` triples, from the TTS service.

        Returns:
            Words closed by whitespace within this chunk. Any trailing word not
            yet closed by whitespace remains buffered until the next :meth:`add`
            or :meth:`flush`.
        """
        completed: list[WordTime] = []
        for word_time in word_times:
            word = word_time[0]
            if not word:
                continue
            if word.isspace():
                done = self._take_pending()
                if done is not None:
                    completed.append(done)
                continue

            has_leading_space = word[0].isspace()
            has_trailing_space = word[-1].isspace()
            stripped = word.strip()

            if has_leading_space:
                done = self._take_pending()
                if done is not None:
                    completed.append(done)
            elif (
                self._pending is not None
                and has_alnum(stripped)
                and has_alnum(self._pending[0])
                and (
                    UNSPACED_SCRIPT_CHAR_RE.search(stripped)
                    or UNSPACED_SCRIPT_CHAR_RE.search(self._pending[0])
                )
            ):
                done = self._take_pending()
                if done is not None:
                    completed.append(done)

            end = word_time_end(word_time)
            if self._pending is None:
                self._pending = (stripped, word_time[1], end)
            else:
                prev_word, prev_start, prev_end = self._pending
                self._pending = (
                    prev_word + stripped,
                    prev_start,
                    end if end is not None else prev_end,
                )

            if has_trailing_space:
                done = self._take_pending()
                if done is not None:
                    completed.append(done)

        return completed

    def flush(self) -> list[WordTime]:
        """Release any buffered word when no further tokens can continue it.

        Returns:
            A one-element list containing the pending word, or an empty list.
        """
        done = self._take_pending()
        return [done] if done is not None else []


def merge_word_tokens(word_times: Sequence[WordTime]) -> list[WordTime]:
    """Assemble whitespace-delimited words from a complete sequence of raw tokens.

    Stateless wrapper around :class:`WordTokenBuffer` for a single self-contained
    token sequence.

    Args:
        word_times: Raw ``(word, timestamp)`` pairs, or ``(word, timestamp,
            end)`` triples, from the TTS service.

    Returns:
        Assembled word-timestamp entries with surrounding whitespace stripped.

    Example::

        merge_word_tokens([("9", 0.2), (":", 0.25), ("00", 0.3), (" ", 0.4), ("a.m.", 0.5)])
        # → [("9:00", 0.2), ("a.m.", 0.5)]
    """
    buf = WordTokenBuffer()
    return buf.add(word_times) + buf.flush()


def merge_punct_tokens(word_times: Sequence[WordTime]) -> list[WordTime]:
    """Merge punctuation/mark-only tokens into adjacent words.

    Used for streams where each alphanumeric token is already a separate unit
    (such as per-character CJK/Thai streams where ``includes_inter_frame_spaces``
    is True, or word lists without explicit whitespace tokens).

    A token is considered punct/space-only when its text contains no alphanumeric
    characters once markup is stripped (via :func:`has_alnum`).  Such tokens
    after a word are appended to that word, keeping its start timestamp and
    extending its end timestamp when present.  Leading non-whitespace punctuation
    with no preceding word (e.g. ``"$"``, ``"("``, ``"「"``) attaches to the
    following word when no whitespace separates them, keeping the leading token's
    start timestamp; leading whitespace, trailing-whitespace punctuation with no
    preceding word, and punct-only sequences with no following word are
    discarded.  Every output token is stripped of leading and trailing whitespace.

    Args:
        word_times: Raw list of ``(word, timestamp)`` pairs, or ``(word, timestamp,
            end)`` triples, from the TTS service.

    Returns:
        Merged list where every entry contains at least one alphanumeric character
        and has no leading or trailing whitespace.

    Example::

        merge_punct_tokens([("questions", 1.0), (", ", 1.2), ("explain", 1.4)])
        # → [("questions,", 1.0), ("explain", 1.4)]
    """
    merged: list[tuple[str, float, float | None]] = []
    leading_prefix: tuple[str, float] | None = None

    for word_time in word_times:
        word = word_time[0]
        end = word_time_end(word_time)
        if not has_alnum(word):
            if merged:
                prev_word, prev_start, prev_end = merged[-1]
                merged[-1] = (prev_word + word, prev_start, end if end is not None else prev_end)
            elif not word or word.isspace() or word[-1].isspace():
                # Whitespace-only tokens or trailing punctuation (e.g. ", ") with no
                # preceding word cannot prefix the next word.
                leading_prefix = None
            else:
                stripped = word.lstrip()
                if leading_prefix is None or word[0].isspace():
                    leading_prefix = (stripped, word_time[1])
                else:
                    leading_prefix = (leading_prefix[0] + stripped, leading_prefix[1])
        else:
            if leading_prefix is not None and not word[0].isspace():
                merged.append((leading_prefix[0] + word, leading_prefix[1], end))
            else:
                merged.append((word, word_time[1], end))
            leading_prefix = None

    return [
        (word.strip(), start) if end is None else (word.strip(), start, end)
        for word, start, end in merged
    ]
