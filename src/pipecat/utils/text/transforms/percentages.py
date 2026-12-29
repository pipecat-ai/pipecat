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
from pipecat.utils.text.transforms._amount import (
    NOT_AFTER_SPACE_GROUP,
    SPACES,
    grouped_digits,
    missing_zero,
    say_minus,
    word_after,
)
from pipecat.utils.text.transforms._matches import is_sure_at, say_matches
from pipecat.utils.text.transforms.languages import (
    SpokenLanguage,
    TransformCategory,
    write_in_language,
)
from pipecat.utils.text.transforms.text_transform import TextTransform


@dataclass(frozen=True)
class _PercentPatterns:
    percent: re.Pattern[str]
    percent_first: re.Pattern[str]
    missing_zero: re.Pattern[str]
    range: re.Pattern[str]
    range_first: re.Pattern[str]
    negative: re.Pattern[str]
    negative_first: re.Pattern[str]
    number: re.Pattern[str]


@cache
def _patterns(decimal: str, group: str) -> _PercentPatterns:
    """Build the patterns for numbers written with these separators."""
    d, g = re.escape(decimal), re.escape(group)
    number = rf"\d(?:[\d{g}]*\d)?(?:{d}\d+)?"
    # A range bound may carry a minus sign; "+/-5-10%" and "5%-3-5%" do not.
    low = rf"(?:(?<![/+%])[-−])?(?:{number}|{d}\d+)"
    high = rf"[-−]?{number}"
    # A percentage written with its sign first. The number must not go on after it, so
    # one with the other language's separators ("%12.5" in Turkish) is left whole.
    first = rf"%{SPACES}?({grouped_digits(group, lakh=False)})(?:{d}(\d+))?(?!\d|[{d}{g}]\d)"
    return _PercentPatterns(
        # A whole number, grouped or not, and an optional fraction. It must start a
        # number, not follow a digit or a digit and a separator, so a number written
        # with the other language's separators ("12,5%" in English) is left whole
        # rather than read from its last digits.
        percent=re.compile(
            rf"(?<!\d)(?<!\d[.,]){NOT_AFTER_SPACE_GROUP}"
            rf"({grouped_digits(group, lakh=False)})(?:{d}(\d+))?\s*%"
        ),
        # A percentage written with its sign first ("%18", "% 18").
        percent_first=re.compile(rf"(?<![\w%]){first}"),
        missing_zero=missing_zero(r"\s*%", decimal),
        # A range such as "5-10%", "-10–-5%" or ".5 – 1%", the sign written after either
        # number or both. The first number must not be glued to a word or another dash
        # ("Q3-5%", "1-2-3%"), and the dash is spaced on both sides or neither, so
        # "5% -2%" keeps its minus sign.
        range=re.compile(rf"(?<![\w.,\-–−])({low})(\s*%)?(?:[-–]|\s[-–]\s)({high})(\s*%)"),
        # A range written with the sign first ("%5-10", "% 5-10", "%5-%10").
        range_first=re.compile(
            rf"(?<![\w%])%{SPACES}?({number})[-–]%?({number})(?![\d%]|[{d}{g}]\d)"
        ),
        # A minus sign in front of a percentage, not a hyphen joined to a preceding
        # word or number.
        negative=re.compile(rf"(?<![\w.,%/+])[-−](?={number}\s*%)"),
        # The same, in front of a percentage written with its sign first ("-%5").
        negative_first=re.compile(rf"(?<![\w.,%/+])[-−](?={first})"),
        # A number written with these separators, unlike "2.5" in Turkish.
        number=re.compile(rf"{grouped_digits(group, lakh=False)}(?:{d}\d+)?"),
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

    The transform writes English, Spanish, Turkish and any language registered with
    :func:`~pipecat.utils.text.transforms.languages.register_language`, each read
    with its own separators:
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
    def _sure(spoken: SpokenLanguage, match: re.Match) -> bool:
        return is_sure_at(
            spoken, TransformCategory.PERCENTAGES, match.string, *match.span(), is_range=True
        )

    def _spell(spoken: SpokenLanguage, number: str) -> str:
        whole, _, fraction = number.replace(spoken.group, "").partition(spoken.decimal)
        if not read_trailing_zeros:
            fraction = fraction.rstrip("0")
        return spoken.spell_decimal(int(whole), fraction)

    def _split_bound(spoken: SpokenLanguage, number: str) -> tuple[str, str]:
        """Split a range bound into its spoken sign and its number written in full."""
        sign = f"{spoken.minus} " if number[0] in "-−" else ""
        digits = number.lstrip("-−")
        if digits.startswith(spoken.decimal):
            digits = f"0{digits}"
        return sign, digits

    def _say_range(match: re.Match, spoken: SpokenLanguage, low: str, high: str) -> str:
        """Say a range whole, as the language says it, or leave it as written.

        A range with a number not written with the language's separators is left too.
        """
        number = _patterns(spoken.decimal, spoken.group).number
        low_sign, low = _split_bound(spoken, low)
        high_sign, high = _split_bound(spoken, high)
        if not (number.fullmatch(low) and number.fullmatch(high)):
            return match.group(0)
        word = spoken.range_word(word_after(match.string, match.end()))
        said = spoken.say_percent_range(_spell(spoken, low), high_sign + _spell(spoken, high), word)
        # The first number's sign goes in front of the whole range, as it does in
        # front of a single percentage.
        return match.group(0) if said is None else low_sign + said

    def _write_ranges(spoken: SpokenLanguage, patterns: _PercentPatterns, text: str) -> str:
        # A range the language says whole is said first; any other is read as any
        # range is: its dash as the range word, then each percentage on its own.
        text = say_matches(
            patterns.range,
            lambda m: _say_range(m, spoken, m[1], m[3]),
            text,
            spoken,
            TransformCategory.PERCENTAGES,
            is_range=True,
        )

        def dash(m: re.Match) -> str:
            if not _sure(spoken, m):
                return m.group(0)
            word = spoken.range_word(word_after(m.string, m.end()))
            first = (m[1] + (m[2] or "")).rstrip()
            low = "".join(_split_bound(spoken, first))
            high = "".join(_split_bound(spoken, m[3]))
            return f"{low} {word} {high}{m[4]}"

        def dash_first(m: re.Match) -> str:
            if not _sure(spoken, m):
                return m.group(0)
            return f"%{m[1]} {spoken.range_word(word_after(m.string, m.end()))} %{m[2]}"

        text = patterns.range.sub(dash, text)
        if not spoken.percent_before:
            return text
        text = say_matches(
            patterns.range_first,
            lambda m: _say_range(m, spoken, m[1], m[2]),
            text,
            spoken,
            TransformCategory.PERCENTAGES,
            is_range=True,
        )
        return patterns.range_first.sub(dash_first, text)

    def _percent_to_words(match: re.Match, spoken: SpokenLanguage) -> str:
        whole = int(match.group(1).replace(spoken.group, ""))
        # By default a decimal is read as a quantity, without its trailing zeros.
        fraction = match.group(2) or ""
        if not read_trailing_zeros:
            fraction = fraction.rstrip("0")
        return spoken.say_percent(whole, fraction)

    def _write(spoken: SpokenLanguage, text: str) -> str:
        patterns = _patterns(spoken.decimal, spoken.group)
        text = patterns.missing_zero.sub("0", text)
        if spoken.percent_before:
            text = say_minus(patterns.negative_first, text, spoken.minus)
        text = _write_ranges(spoken, patterns, text)
        text = say_minus(patterns.negative, text, spoken.minus)
        if spoken.percent_before:
            text = say_matches(
                patterns.percent_first,
                lambda m: _percent_to_words(m, spoken),
                text,
                spoken,
                TransformCategory.PERCENTAGES,
            )
        return say_matches(
            patterns.percent,
            lambda m: _percent_to_words(m, spoken),
            text,
            spoken,
            TransformCategory.PERCENTAGES,
        )

    async def _transform(
        text: str, text_type: str | TextType, language: Language | str | None = None
    ) -> str:
        return await write_in_language(TransformCategory.PERCENTAGES, text, language, _write)

    return _transform
