#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Replace words with a TTS service's pronunciation markup.

Applications usually reach this through a service's
:meth:`~pipecat.services.tts_service.TTSService.pronunciation_transform_ipa`
classmethod, which supplies the service's own formatter.
"""

import re
import unicodedata
from collections.abc import Callable, Mapping
from functools import cache

from loguru import logger

from pipecat.frames.frames import TextType

PronunciationFormatter = Callable[[str, str], str | None]


class PronunciationTransform:
    """A text transform that replaces words with a service's pronunciation markup.

    TTS services recognize it among their ``text_transforms`` and skip it while
    they cannot read pronunciation markup (see
    :attr:`~pipecat.services.tts_service.TTSService.supports_pronunciations`),
    so the words are spoken as written.
    """

    def __init__(self, pattern: re.Pattern | None, replace: Callable[[re.Match], str]):
        """Initialize the transform.

        Args:
            pattern: Matches the words to replace, or None when there are none.
            replace: Returns the text to send in place of a match.
        """
        self._pattern = pattern
        self._replace = replace

    async def __call__(self, text: str, text_type: str | TextType) -> str:
        """Replace every matched word in ``text``.

        Args:
            text: The text about to be sent to the service.
            text_type: The text type of the text (unused).

        Returns:
            The text with each matched word replaced.
        """
        return self._pattern.sub(self._replace, text) if self._pattern else text


@cache
def _word_character_class() -> str:
    """Return a regex class of the characters that make a match part of a longer word.

    ``re`` doesn't count combining marks as word characters, but they write the
    vowels of scripts such as Devanagari and Tamil. Variation selectors are marks
    too, but only change how a character is drawn.
    """
    marks = "".join(
        char
        for char in map(chr, range(0x300, 0x20000))
        if unicodedata.category(char) in ("Mn", "Mc") and not "\ufe00" <= char <= "\ufe0f"
    )
    return rf"[\w{marks}-]"


def pronunciation_transform(
    pronunciations: Mapping[str, str],
    format_pronunciation: PronunciationFormatter,
    *,
    service_name: str = "TTS service",
) -> PronunciationTransform:
    """Return a transform that replaces each word with its formatted pronunciation.

    Words match whole and case-insensitively, longest first, and never as part of
    a longer or hyphenated word. The matched text is passed to the formatter, so
    markup that keeps the word (such as an SSML ``<phoneme>`` tag) keeps it as
    written.

    Every pronunciation is formatted once here, so one the service cannot use is
    reported when the transform is built rather than while speaking. Those words
    are left out and spoken as written.

    Args:
        pronunciations: Word to IPA, e.g. ``{"Metformin": "mɛtˈfɔɹmɪn"}``.
        format_pronunciation: Turns ``(word, ipa)`` into the text to send, or None
            when it cannot.
        service_name: Name used in the warning for unusable pronunciations.

    Returns:
        A transform to register with ``text_transforms``.
    """
    phonemes: dict[str, str] = {}
    unusable: list[str] = []
    for word, value in pronunciations.items():
        word = word.strip()
        if not word:
            continue
        if format_pronunciation(word, value) is None:
            unusable.append(word)
        else:
            phonemes[word.lower()] = value

    if unusable:
        logger.warning(
            f"{service_name} cannot use these IPA pronunciations, so they "
            f"will be spoken as written: {', '.join(unusable)}"
        )

    pattern = None
    ipa_by_group: dict[str, str] = {}
    if phonemes:
        words = sorted(phonemes, key=len, reverse=True)
        alternatives = []
        for index, word in enumerate(words):
            group = f"word_{index}"
            alternatives.append(f"(?P<{group}>{re.escape(word)})")
            ipa_by_group[group] = phonemes[word]
        word_character = _word_character_class()
        pattern = re.compile(
            rf"(?<!{word_character})(?:" + "|".join(alternatives) + rf")(?!{word_character})",
            re.IGNORECASE,
        )

    def _replace(match: re.Match) -> str:
        word = match.group(0)
        group = match.lastgroup
        assert group is not None
        return format_pronunciation(word, ipa_by_group[group]) or word

    return PronunciationTransform(pattern, _replace)
