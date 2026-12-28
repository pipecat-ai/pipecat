#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""The text transform callable shared by STT and TTS services and the LLM text processor."""

import inspect
import weakref
from collections.abc import Awaitable, Callable, Collection, Mapping
from typing import TypeVar

from pipecat.transcriptions.language import Language
from pipecat.utils.string import is_automatic_language
from pipecat.utils.text.base_text_aggregator import TextType

TextTransform = (
    Callable[[str, str | TextType], Awaitable[str]]
    | Callable[[str, str | TextType, Language | str | None], Awaitable[str]]
)
"""An async callable that rewrites text of a given type: ``(text, text_type) -> text``.

A transform that also takes a ``language`` argument, ``(text, text_type, language)``,
is given the language of the text: the TTS service's language, the language of the
transcript, or the language set on the LLM text processor. It is ``None`` when the
language is unknown or chosen by the provider (``"auto"``), and the code as the source reported it (``"xx-YY"``) when that
code names no :class:`Language`.

Where a transform is registered decides who sees the rewrite. On a TTS service it
reaches the synthesizer only, and the context keeps the text as the LLM wrote it. On
:class:`~pipecat.processors.aggregators.llm_text_processor.LLMTextProcessor` it reaches
everything downstream: the voice, the context and the client. On an STT service it
rewrites what the user said before anything else sees it, observers included.
"""

T = TypeVar("T")


# Whether each transform takes a ``language`` argument, decided once per transform.
_accepts_language_cache: "weakref.WeakKeyDictionary[Callable, bool]" = weakref.WeakKeyDictionary()


def _accepts_language(transform: TextTransform) -> bool:
    try:
        return _accepts_language_cache[transform]
    except (KeyError, TypeError):
        pass
    try:
        inspect.signature(transform).bind("", "", language=None)
        accepts = True
    except (TypeError, ValueError):
        accepts = False
    try:
        _accepts_language_cache[transform] = accepts
    except TypeError:
        # A transform that can't be weakly referenced or hashed is checked each time.
        pass
    return accepts


async def apply_text_transform(
    transform: TextTransform,
    text: str,
    text_type: str | TextType,
    language: Language | str | None,
) -> str:
    """Run a transform, giving it the language if it takes a ``language`` argument.

    Args:
        transform: The transform to run.
        text: The text to rewrite.
        text_type: The type of the text.
        language: The language of the text, or ``None`` when unknown. A language
            code ("es-AR"), as some STT services report it, is given to the
            transform as the :class:`Language` it names, and as given when it names
            none. An automatic selection (``"auto"`` or empty) is given as ``None``.

    Returns:
        The rewritten text.
    """
    if _accepts_language(transform):
        if language is not None and is_automatic_language(language):
            language = None
        language = to_language(language) or language
        return await transform(text, text_type, language=language)  # type: ignore[call-arg]
    return await transform(text, text_type)  # type: ignore[call-arg]


def to_language(value: Language | str | None) -> Language | None:
    """Read a language given as a :class:`Language` or a code such as ``"es-ES"``.

    A code is matched whatever its case, with ``-`` or ``_`` between its parts
    (``"es-ar"`` and ``"es_AR"`` are :attr:`Language.ES_AR`).

    Args:
        value: The language, a language code, or ``None``.

    Returns:
        The language, or ``None`` when there is none or the code isn't recognized.
    """
    if value is None or isinstance(value, Language):
        return value
    return _LANGUAGES_BY_CODE.get(value.replace("_", "-").lower())


_LANGUAGES_BY_CODE = {language.value.lower(): language for language in Language}


def _base_language(language: Language) -> Language | None:
    return to_language(language.value.split("-")[0])


def language_entry(table: Mapping[Language, T], language: Language) -> T | None:
    """Look a language up in a table kept per language.

    A regional variant with no entry of its own uses its base language's:
    :attr:`Language.ES_AR` uses the entry for :attr:`Language.ES`.

    Args:
        table: The entries, by language.
        language: The language to look up.

    Returns:
        The entry for the language, or ``None`` when there is none.
    """
    if language in table:
        return table[language]
    base = _base_language(language)
    return table.get(base) if base is not None else None
