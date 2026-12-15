#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Expand percentage expressions into spoken form for TTS."""

import re
from collections.abc import Awaitable
from dataclasses import dataclass
from functools import cache
from typing import overload

from num2words import num2words

from pipecat.frames.frames import TextType
from pipecat.transcriptions.language import Language
from pipecat.utils.deprecation import warn_deprecated
from pipecat.utils.text.transforms._amount import missing_zero
from pipecat.utils.text.transforms.text_transform import TextTransform, transform_language


@dataclass(frozen=True)
class _PercentLanguage:
    """How one language writes a percentage, and the words it says it with.

    Parameters:
        num2words_lang: The language code num2words spells whole numbers in.
        decimal: The decimal separator written in a number (``"."`` or ``","``).
        group: The thousands separator written in a number.
        percent: The word for the percent sign.
        point: The word read between a number's whole part and its fraction.
        to: The word a range's dash is read as.
        minus: The word for a minus sign.
    """

    num2words_lang: str
    decimal: str
    group: str
    percent: str
    point: str
    to: str
    minus: str


# The languages this transform writes; text in any other language is left unchanged.
# Spain writes a decimal comma ("12,5 %"); Mexico, like English, a decimal point.
_LANGUAGES: dict[Language, _PercentLanguage] = {
    Language.EN: _PercentLanguage(
        num2words_lang="en",
        decimal=".",
        group=",",
        percent="percent",
        point="point",
        to="to",
        minus="minus",
    ),
    Language.ES: _PercentLanguage(
        num2words_lang="es",
        decimal=",",
        group=".",
        percent="por ciento",
        point="coma",
        to="a",
        minus="menos",
    ),
    Language.ES_MX: _PercentLanguage(
        num2words_lang="es",
        decimal=".",
        group=",",
        percent="por ciento",
        point="punto",
        to="a",
        minus="menos",
    ),
}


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
        percent=re.compile(rf"(?<!\d)(?<!\d[.,])(\d{{1,3}}(?:{g}\d{{3}})*|\d+)(?:{d}(\d+))?\s*%"),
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
        return _percent_transform(read_trailing_zeros=False)(text, text_type or "")
    return _percent_transform(read_trailing_zeros=read_trailing_zeros)


def _percent_transform(read_trailing_zeros: bool) -> TextTransform:
    def _percent_to_words(match: re.Match, spec: _PercentLanguage) -> str:
        whole = num2words(int(match.group(1).replace(spec.group, "")), lang=spec.num2words_lang)
        # By default a decimal is read as a quantity, without its trailing zeros.
        frac_str = match.group(2) or ""
        if not read_trailing_zeros:
            frac_str = frac_str.rstrip("0")
        if frac_str:
            digits = " ".join(num2words(int(d), lang=spec.num2words_lang) for d in frac_str)
            whole = f"{whole} {spec.point} {digits}"
        return f"{whole} {spec.percent}"

    async def _transform(
        text: str, text_type: str | TextType, language: Language | None = None
    ) -> str:
        language = transform_language("expand_percentages", language, _LANGUAGES)
        if language is None:
            return text
        spec = _LANGUAGES[language]
        patterns = _patterns(spec.decimal, spec.group)
        text = patterns.missing_zero.sub("0", text)
        text = patterns.range.sub(lambda m: f"{m.group(1).rstrip()} {spec.to} ", text)
        text = patterns.negative.sub(f"{spec.minus} ", text)
        return patterns.percent.sub(lambda m: _percent_to_words(m, spec), text)

    return _transform
