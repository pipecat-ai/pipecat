#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""The text transform callable shared by STT and TTS services and the LLM text processor."""

import inspect
from collections.abc import Awaitable, Callable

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
