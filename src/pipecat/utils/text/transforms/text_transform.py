#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""The text transform callable shared by STT and TTS services and the LLM text processor."""

import inspect
from collections.abc import Awaitable, Callable, Collection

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


def _accepts_language(transform: TextTransform) -> bool:
    try:
        inspect.signature(transform).bind("", "", language=None)
    except (TypeError, ValueError):
        return False
    return True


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


_warned: set[tuple[str, Language]] = set()


def transform_language(
    name: str, language: Language | None, supported: Collection[Language]
) -> Language | None:
    """Pick which of a transform's languages to write text in.

    A language the transform supports is used as it is. A regional variant it has
    nothing specific for uses its base language: a transform that supports
    :attr:`Language.ES` writes :attr:`Language.ES_AR` text in Spanish. Text whose
    language is unknown (``None``) is written in English. The first time a
    transform is given a language it doesn't support, a warning naming it is logged.

    Args:
        name: The transform's name, for the warning.
        language: The language of the text, or ``None`` when unknown.
        supported: The languages the transform supports.

    Returns:
        The language to write the text in, or ``None`` to leave it unchanged.
    """
    if language is None:
        return Language.EN
    if language in supported:
        return language
    base = to_language(language.value.split("-")[0])
    if base in supported:
        return base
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
