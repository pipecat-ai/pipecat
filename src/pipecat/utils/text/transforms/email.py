#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Transform email addresses into spoken form for TTS."""

import re
from dataclasses import dataclass

from pipecat.frames.frames import TextType
from pipecat.transcriptions.language import Language
from pipecat.utils.text.transforms.text_transform import language_entry, transform_language

_EMAIL_RE = re.compile(r"[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,}")


@dataclass(frozen=True)
class _EmailWords:
    """How one language says the symbols of an email address."""

    at: str
    dot: str
    underscore: str
    dash: str
    plus: str


# The languages this transform writes; text in any other language is left unchanged.
_LANGUAGES: dict[Language, _EmailWords] = {
    Language.EN: _EmailWords(at="at", dot="dot", underscore="underscore", dash="dash", plus="plus"),
    Language.ES: _EmailWords(
        at="arroba", dot="punto", underscore="guion bajo", dash="guion", plus="más"
    ),
}


def _email_to_spoken(match: re.Match, words: _EmailWords) -> str:
    email = match.group(0)
    local, domain = email.split("@", 1)
    local_spoken = (
        local.replace(".", f" {words.dot} ")
        .replace("_", f" {words.underscore} ")
        .replace("-", f" {words.dash} ")
        .replace("+", f" {words.plus} ")
    )
    domain_spoken = domain.replace(".", f" {words.dot} ").replace("-", f" {words.dash} ")
    return f"{local_spoken} {words.at} {domain_spoken}"


async def email_to_speech(
    text: str, text_type: str | TextType, language: Language | None = None
) -> str:
    """Transform email addresses into their spoken form.

    Args:
        text: Input text possibly containing email addresses.
        text_type: Text type of the text frame (unused).
        language: Language of the text. English and Spanish are supported; text in
            any other language is left unchanged. ``None`` (unknown) is read as
            English.

    Returns:
        Text with email addresses replaced by spoken equivalents.

    Example::

        result = await email_to_speech("Contact user@example.com today", "*")
        # "Contact user at example dot com today"

        result = await email_to_speech("Escribe a ana@empresa.es", "*", Language.ES)
        # "Escribe a ana arroba empresa punto es"
    """
    language = transform_language("email_to_speech", language, _LANGUAGES)
    words = language_entry(_LANGUAGES, language) if language else None
    if words is None:
        return text
    return _EMAIL_RE.sub(lambda m: _email_to_spoken(m, words), text)
