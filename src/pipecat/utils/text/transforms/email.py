#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Transform email addresses into spoken form for TTS."""

import re

from pipecat.frames.frames import TextType
from pipecat.transcriptions.language import Language
from pipecat.utils.text.transforms.languages import EMAIL
from pipecat.utils.text.transforms.languages.base import EmailWords
from pipecat.utils.text.transforms.text_transform import transform_entry

_EMAIL_RE = re.compile(r"[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,}")


def _email_to_spoken(match: re.Match, words: EmailWords) -> str:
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
    text: str, text_type: str | TextType, language: Language | str | None = None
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
    found = transform_entry("email_to_speech", language, EMAIL)
    if found is None:
        return text
    _, words = found
    return _EMAIL_RE.sub(lambda m: _email_to_spoken(m, words), text)
