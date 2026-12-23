#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Utilities for normalizing word-timestamp streams from TTS services."""

import re
from collections.abc import Sequence

from pipecat.utils.context.word_timestamp_tracker import WordTime, word_time_end

# A number as it builds up digit by digit, with the separators a number carries
# inside it. A space merged onto its end means the number is finished.
_NUMBER = re.compile(r"[\d.,:]+")


def is_number(word: str) -> bool:
    """Whether a merged token is a number, which may still be building digit by digit.

    Args:
        word: One merged token, as :func:`merge_punct_tokens` returns it.

    Returns:
        True when the token is only digits and the separators a number carries
        inside it, such as ``"250"``, ``"3,"``, ``"7."`` or ``"9:00"``.
    """
    return bool(_NUMBER.fullmatch(word))


def merge_punct_tokens(
    word_times: Sequence[WordTime], *, merge_digits: bool = False
) -> list[WordTime]:
    """Merge punctuation/space-only tokens into the preceding word.

    Some TTS services (e.g. Inworld) emit spaces and punctuation as separate
    word-timestamp tokens rather than attaching them to the adjacent word.
    This function collapses those tokens so downstream consumers always receive
    words with trailing punctuation already attached — identical to the format
    produced by ElevenLabs or Cartesia.

    A token is considered punct/space-only when its text contains no alphanumeric
    characters after stripping XML/HTML tags.  Such tokens are appended to the
    preceding word's text and their timestamp is discarded (the preceding word's
    timestamp is kept); when tokens carry an end, the merged word ends where the
    last token merged into it does.  Leading punct/space tokens with no preceding word are
    silently discarded.  Every output token is stripped of leading and trailing
    whitespace (spaces, tabs, newlines).

    Args:
        word_times: Raw list of ``(word, timestamp)`` pairs, or ``(word, timestamp,
            end)`` triples, from the TTS service.
        merge_digits: Also join a digit-only token onto the number before it when
            no space token separates them, so a number the service reports a
            digit at a time reads as one word (``"2", "5", "0"`` -> ``"250"``).
            For a service that reports words without their own spacing; one that
            reports each character separately already spaces its frames itself.

    Returns:
        Merged list where every entry contains at least one alphanumeric character
        and has no leading or trailing whitespace.

    Example::

        merge_punct_tokens([("questions", 1.0), (", ", 1.2), ("explain", 1.4)])
        # → [("questions,", 1.0), ("explain", 1.4)]
    """
    merged: list[list] = []
    for word_time in word_times:
        word = word_time[0]
        stripped = re.sub(r"<[^>]+>", "", word)
        has_alnum = any(c.isalnum() for c in stripped)
        if not has_alnum:
            if merged:
                merged[-1][0] += word
                end = word_time_end(word_time)
                if end is not None:
                    merged[-1][2:] = [end]
            # else: leading punct/space with no preceding word → discard
        elif merge_digits and merged and word.isdigit() and _NUMBER.fullmatch(merged[-1][0]):
            # A space token would have been merged into the number already, so a
            # number still bare at its end continues into this digit.
            merged[-1][0] += word
            end = word_time_end(word_time)
            if end is not None:
                merged[-1][2:] = [end]
        else:
            merged.append(list(word_time))
    return [(word.strip(), *rest) for word, *rest in merged]
