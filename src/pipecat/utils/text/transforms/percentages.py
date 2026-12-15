#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Expand percentage expressions into spoken form for TTS."""

import re
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from functools import cache
from typing import overload

from pipecat.frames.frames import TextType
from pipecat.transcriptions.language import Language
from pipecat.utils.deprecation import warn_deprecated
from pipecat.utils.text.transforms._amount import grouped_digits, missing_zero
from pipecat.utils.text.transforms.languages import PERCENT, number_language
from pipecat.utils.text.transforms.languages.base import NumberLanguage
from pipecat.utils.text.transforms.text_transform import TextTransform, transform_entry


@dataclass(frozen=True)
class _PercentPatterns:
    percent: re.Pattern[str]
    missing_zero: re.Pattern[str]
    range: re.Pattern[str]
    negative: re.Pattern[str]


@cache
def _patterns(decimal: str, group: str) -> _PercentPatterns:
    """Build the patterns for numbers written with these separators."""
    d, g = re.escape(decimal), re.escape(group)
    number = rf"\d[\d{g}]*(?:{d}\d+)?"
    return _PercentPatterns(
        # A whole number, grouped or not, and an optional fraction. It must start a
        # number, not follow a digit or a digit and a separator, so a number written
        # with the other language's separators ("12,5%" in English) is left whole
        # rather than read from its last digits.
        percent=re.compile(
            rf"(?<!\d)(?<!\d[.,])({grouped_digits(group, lakh=False)})(?:{d}(\d+))?\s*%"
        ),
        missing_zero=missing_zero(r"\s*%", decimal),
        # A range such as "5-10%" or "5 – 10%": the dash becomes the language's "to".
        # The first number must not be glued to a word or another dash ("Q3-5%",
        # "1-2-3%"), and the dash is spaced on both sides or neither, so "5% -2%"
        # keeps its minus sign.
        range=re.compile(rf"(?<![\w.,\-–])({number}\s*%?)(?:[-–]|\s[-–]\s)(?={number}\s*%)"),
        # A minus sign in front of a percentage, not a hyphen joined to a preceding
        # word or number.
        negative=re.compile(rf"(?<![\w.,%/+])[-−](?={number}\s*%)"),
    )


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

    The transform writes English and Spanish, each read with its own separators:
    ``"12,5 %"`` in Spanish is ``"doce coma cinco por ciento"``, and in Mexican
    Spanish, which writes a decimal point, ``"12.5 %"`` is ``"doce punto cinco por
    ciento"``. Text in any other language is left unchanged, and text whose
    language is unknown is read as English.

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
        return _percent_transform(read_trailing_zeros=False)(text, text_type or "", None)
    return _percent_transform(read_trailing_zeros=read_trailing_zeros)


def _percent_transform(
    read_trailing_zeros: bool,
) -> Callable[[str, str | TextType, Language | str | None], Awaitable[str]]:
    def _percent_to_words(match: re.Match, numbers: NumberLanguage, percent: str) -> str:
        whole = int(match.group(1).replace(numbers.group, ""))
        # By default a decimal is read as a quantity, without its trailing zeros.
        fraction = match.group(2) or ""
        if not read_trailing_zeros:
            fraction = fraction.rstrip("0")
        return f"{numbers.spell_decimal(whole, fraction)} {percent}"

    async def _transform(
        text: str, text_type: str | TextType, language: Language | str | None = None
    ) -> str:
        found = transform_entry("expand_percentages", language, PERCENT)
        if found is None:
            return text
        language, percent = found
        numbers = number_language(language)
        patterns = _patterns(numbers.decimal, numbers.group)
        text = patterns.missing_zero.sub("0", text)
        text = patterns.range.sub(lambda m: f"{m.group(1).rstrip()} {numbers.to} ", text)
        text = patterns.negative.sub(f"{numbers.minus} ", text)
        return patterns.percent.sub(lambda m: _percent_to_words(m, numbers, percent), text)

    return _transform
