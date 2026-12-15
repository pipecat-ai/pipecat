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

from loguru import logger

from pipecat.transcriptions.language import Language
from pipecat.utils.text.base_text_aggregator import TextType

TextTransform = (
    Callable[[str, str | TextType], Awaitable[str]]
    | Callable[[str, str | TextType, Language | None], Awaitable[str]]
)
"""An async callable that rewrites text of a given type: ``(text, text_type) -> text``.

A transform that also takes a ``language`` argument, ``(text, text_type, language)``,
is given the language of the text: the TTS service's language, the language of the
transcript, or the language set on the LLM text processor. It is ``None`` when the
language is unknown.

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
    language: Language | None,
) -> str:
    """Run a transform, giving it the language if it takes a ``language`` argument.

    Args:
        transform: The transform to run.
        text: The text to rewrite.
        text_type: The type of the text.
        language: The language of the text, or ``None`` when unknown.

    Returns:
        The rewritten text.
    """
    if _accepts_language(transform):
        return await transform(text, text_type, language=language)  # type: ignore[call-arg]
    return await transform(text, text_type)  # type: ignore[call-arg]


def to_language(value: Language | str | None) -> Language | None:
    """Read a language given as a :class:`Language` or a code such as ``"es-ES"``.

    Args:
        value: The language, a language code, or ``None``.

    Returns:
        The language, or ``None`` when there is none or the code isn't recognized.
    """
    if value is None or isinstance(value, Language):
        return value
    try:
        return Language(value)
    except ValueError:
        return None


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


_warned: set[tuple[str, Language]] = set()


def transform_language(
    name: str, language: Language | None, supported: Collection[Language]
) -> Language | None:
    """Pick the language a transform writes text in.

    A transform supports a language it lists, and a regional variant of one it
    lists: a transform that supports :attr:`Language.ES` writes
    :attr:`Language.ES_AR` text in Spanish. The language is returned as given, so
    a table kept per language can still have an entry for the region (see
    :func:`language_entry`). Text whose language is unknown (``None``) is written
    in English. The first time a transform is given a language it doesn't
    support, a warning naming it is logged.

    Args:
        name: The transform's name, for the warning.
        language: The language of the text, or ``None`` when unknown.
        supported: The languages the transform supports.

    Returns:
        The language to write the text in, or ``None`` to leave it unchanged.
    """
    if language is None:
        return Language.EN
    if language in supported or _base_language(language) in supported:
        return language
    if (name, language) not in _warned:
        _warned.add((name, language))
        logger.warning(f"{name} doesn't support {language.value}; leaving the text unchanged")
    return None


def supports_language(
    name: str, language: Language | None, supported: Collection[Language]
) -> bool:
    """Whether a transform supports the language of the text, as :func:`transform_language` picks it.

    Args:
        name: The transform's name, for the warning.
        language: The language of the text, or ``None`` when unknown.
        supported: The languages the transform supports.

    Returns:
        True when the transform supports the language.
    """
    return transform_language(name, language, supported) is not None
