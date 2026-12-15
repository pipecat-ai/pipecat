#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Expand percentage expressions into spoken form for TTS."""

import re
from collections.abc import Awaitable
from typing import overload

from num2words import num2words

from pipecat.frames.frames import TextType
from pipecat.transcriptions.language import Language
from pipecat.utils.deprecation import warn_deprecated
from pipecat.utils.text.transforms._amount import missing_zero
from pipecat.utils.text.transforms.text_transform import TextTransform, supports_language

# The languages this transform writes; text in any other language is left unchanged.
_SUPPORTED_LANGUAGES = {Language.EN}

# Matches integers and decimals, with optional thousand separators.
_PERCENT_RE = re.compile(r"(\d{1,3}(?:,\d{3})*|\d+)(?:\.(\d+))?\s*%")

_MISSING_ZERO_RE = missing_zero(r"\s*%")

# A range such as "5-10%" or "5 – 10%": the dash becomes "to". The first number must not be
# glued to a word or another dash ("Q3-5%", "1-2-3%"), and the dash is spaced on both sides or
# neither, so "5% -2%" keeps its minus sign.
_PERCENT_RANGE_RE = re.compile(
    r"(?<![\w.,\-–])(\d[\d,]*(?:\.\d+)?\s*%?)(?:[-–]|\s[-–]\s)(?=\d[\d,]*(?:\.\d+)?\s*%)"
)

# A minus sign in front of a percentage, not a hyphen joined to a preceding word or number.
_NEGATIVE_PERCENT_RE = re.compile(r"(?<![\w.,%/+])[-−](?=\d[\d,]*(?:\.\d+)?\s*%)")


@overload
def expand_percentages(*, read_trailing_zeros: bool = False) -> TextTransform: ...


@overload
def expand_percentages(text: str, text_type: str | TextType) -> Awaitable[str]: ...


def expand_percentages(
    text: str | None = None,
    text_type: str | TextType | None = None,
    *,
    read_trailing_zeros: bool = False,
) -> TextTransform | Awaitable[str]:
    """Return a transform that expands percentage expressions to their spoken form.

    By default a decimal is read as a quantity, so trailing zeros are dropped
    (``"1.0%"`` becomes ``"one percent"``). With *read_trailing_zeros* set, the
    fraction is read one digit at a time, like ``expand_numbers``, so every
    written digit is spoken (``"1.10%"`` becomes ``"one point one zero percent"``).

    The transform rewrites English text, and text whose language is unknown. Text in
    any other language is left unchanged.

    Args:
        text: Text to transform directly, when ``expand_percentages`` itself is
            used as the transform.

            .. deprecated:: 1.18.0
                Use ``expand_percentages()`` instead, which returns the transform.
                Will be removed in 2.0.0.

        text_type: Text type of the text frame, with *text*.

            .. deprecated:: 1.18.0
                Use ``expand_percentages()`` instead, which returns the transform.
                Will be removed in 2.0.0.

        read_trailing_zeros: Read every written fraction digit, including
            trailing zeros. Defaults to ``False``.

    Returns:
        An async transform callable compatible with ``text_transforms``.

    Example::

        transform = expand_percentages()
        result = await transform("50% off today", "*")
        # "fifty percent off today"
    """
    if text is not None:
        warn_deprecated(
            "`expand_percentages(text, text_type)` is deprecated since 1.18.0 and will be "
            "removed in 2.0.0. Use `expand_percentages()` instead.",
            stacklevel=2,
        )
        return _percent_transform(read_trailing_zeros=False)(text, text_type or "")
    return _percent_transform(read_trailing_zeros=read_trailing_zeros)


def _percent_transform(read_trailing_zeros: bool) -> TextTransform:
    def _percent_to_words(match: re.Match) -> str:
        whole_str = match.group(1).replace(",", "")
        frac_str = match.group(2)
        if frac_str and read_trailing_zeros:
            number_str = f"{num2words(int(whole_str), lang='en')} point " + " ".join(
                num2words(int(digit), lang="en") for digit in frac_str
            )
        else:
            value = f"{whole_str}.{frac_str}" if frac_str else whole_str
            number_str = num2words(float(value), lang="en")
        return f"{number_str} percent"

    async def _transform(
        text: str, text_type: str | TextType, language: Language | None = None
    ) -> str:
        if not supports_language("expand_percentages", language, _SUPPORTED_LANGUAGES):
            return text
        text = _MISSING_ZERO_RE.sub("0", text)
        text = _PERCENT_RANGE_RE.sub(lambda m: f"{m.group(1).rstrip()} to ", text)
        text = _NEGATIVE_PERCENT_RE.sub("minus ", text)
        return _PERCENT_RE.sub(_percent_to_words, text)

    return _transform
