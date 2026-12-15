#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Transform email addresses into spoken form for TTS."""

import re

from pipecat.frames.frames import TextType
from pipecat.transcriptions.language import Language
from pipecat.utils.text.transforms.text_transform import supports_language

# The languages this transform writes; text in any other language is left unchanged.
_SUPPORTED_LANGUAGES = {Language.EN}

_EMAIL_RE = re.compile(r"[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,}")


def _email_to_spoken(match: re.Match) -> str:
    email = match.group(0)
    local, domain = email.split("@", 1)
    local_spoken = (
        local.replace(".", " dot ")
        .replace("_", " underscore ")
        .replace("-", " dash ")
        .replace("+", " plus ")
    )
    domain_spoken = domain.replace(".", " dot ").replace("-", " dash ")
    return f"{local_spoken} at {domain_spoken}"


async def email_to_speech(
    text: str, text_type: str | TextType, language: Language | None = None
) -> str:
    """Transform email addresses into their spoken form.

    Args:
        text: Input text possibly containing email addresses.
        text_type: Text type of the text frame (unused).
        language: Language of the text. Text in a language other than English is
            left unchanged; ``None`` (unknown) is treated as English.

    Returns:
        Text with email addresses replaced by spoken equivalents.

    Example::

        result = await email_to_speech("Contact user@example.com today", "*")
        # "Contact user at example dot com today"
    """
    if not supports_language("email_to_speech", language, _SUPPORTED_LANGUAGES):
        return text
    return _EMAIL_RE.sub(_email_to_spoken, text)
