#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Expand numeric expressions into spoken form for TTS."""

import re
from dataclasses import dataclass
from functools import cache

from pipecat.frames.frames import TextType
from pipecat.transcriptions.language import Language
from pipecat.utils.text.transforms._amount import (
    NOT_AFTER_SPACE_GROUP,
    NOT_BEFORE_SPACE_GROUP,
    alternation,
    minus_before,
    missing_zero,
    say_minus,
    word_after,
)
from pipecat.utils.text.transforms._matches import (
    is_period_ordinal,
    is_sure_at,
    number_separators,
    say_matches,
    unread_prices,
)
from pipecat.utils.text.transforms.languages import (
    SpokenLanguage,
    TransformCategory,
    write_in_language,
)
from pipecat.utils.text.transforms.text_transform import TextTransform

_NEGATIVE_NUMBER_RE = minus_before(r"\d")

# A full numeric date ("15/07/2026", "2026-07-15"), whichever separators the language
# writes dates with. Its numbers aren't read one by one.
_DATE_RE = re.compile(r"\b(?:\d{1,2}([/.-])\d{1,2}\1\d{4}|\d{4}-\d{2}-\d{2})\b")


def _has_leading_zero(whole: str) -> bool:
    """Whether a whole number is written with a leading zero ("004512"), as codes are."""
    return len(whole) > 1 and whole.startswith("0")


@dataclass(frozen=True)
class _NumberPatterns:
    number: re.Pattern[str]
    range: re.Pattern[str]
    missing_zero: re.Pattern[str]
    ordinal_mark: re.Pattern[str]


@cache
def _patterns(spoken: SpokenLanguage) -> _NumberPatterns:
    """Build the patterns for numbers written the way *spoken* writes them."""
    d = re.escape(spoken.decimal)
    # A dotted sequence such as a version ("1.2.3") or an IP address is not a decimal,
    # and neither is a number written with the other convention's separators ("3.5" in
    # Spain). A clock time ("9:05") or ratio ("3:1") is not two numbers. No part of any
    # of them matches.
    joined = re.escape(number_separators(spoken)) + ":"
    # A number grouped with spaces ("10 000") is left whole rather than read as two.
    number = (
        rf"(?<!\d[{joined}]){NOT_AFTER_SPACE_GROUP}\b({spoken.grouped_digits})(?:{d}(\d+))?\b"
        rf"(?![{joined}]\d){NOT_BEFORE_SPACE_GROUP}"
    )
    marks = alternation(m for m in spoken.ordinal_marks if not m.endswith("."))
    return _NumberPatterns(
        # An integer or a decimal, with the language's grouping ("1,000,000", and
        # in English also lakh/crore grouping, "1,00,000").
        number=re.compile(number),
        # Two numbers joined by a dash ("2-3 gün"), unspaced or spaced on both sides.
        # Neither may be glued to a word or another dash ("Q3-5", "1-2-3").
        range=re.compile(
            rf"(?<![\w.,\-–])({spoken.grouped_digits})(?:[-–]|\s[-–]\s)"
            rf"(?=({spoken.grouped_digits})(?![\w%\-–]|[{joined}]\d))"
        ),
        missing_zero=missing_zero(rf"\b(?![{joined}]\d)", spoken.decimal),
        # A number before an ordinal mark that doesn't end in a period and ends the word ("3.º",
        # not "2.ºB") is left whole for expand_ordinals; the mark's period can't end a sentence.
        ordinal_mark=re.compile(rf"(?:{marks})(?!\w)"),
    )


def expand_numbers(
    digit_cutoff: int | None = 2025,
) -> TextTransform:
    """Return a transform that expands numbers to their spoken form.

    When *digit_cutoff* is set, numbers above it are read digit-by-digit
    (e.g. ``"2026"`` → ``"2 0 2 6"``). Numbers at or below the cutoff, and
    numbers written with thousand separators (``"5,000"``), are expanded as
    quantities (e.g. ``"42"`` → ``"forty-two"``). Pass ``None`` to expand all
    numbers as words regardless of magnitude.

    The transform writes English, Spanish, Turkish and any language registered with
    :func:`~pipecat.utils.text.transforms.languages.register_language`, each read
    with its own separators:
    ``"1.234,5"`` in Spanish is ``"mil doscientos treinta y cuatro coma cinco"``.
    Text in any other language is left unchanged, and text whose language is
    unknown is read as English. A number is spelled on its own, without knowing the
    gender of the noun after it, so Spanish leaves one that would agree with it as
    written (``"21 personas"``). The transforms that know the noun (currency, units)
    spell their own numbers in agreement.

    Decimals are read as the whole part followed by their fractional digits, one at a
    time, so every written digit is spoken (``"1.0"`` → ``"one point zero"``). A
    decimal written without its leading zero reads as if it had one (``".5"`` →
    ``"zero point five"``).

    Some numbers are left as written for the TTS service: the parts of a numeric date
    (``"15/07/2026"``, which ``normalize_dates`` reads), a number written as an ordinal
    with a period (``"3. kerta"``, which ``expand_ordinals`` reads), an amount of money
    ``expand_currency`` left in a language that mixes separators (``"$1,500"`` in
    Spanish), and a number with a leading zero (``"004512"``), a code rather than a quantity, unless it is above
    *digit_cutoff* and read digit-by-digit.

    A number written with a leading zero is always read digit-by-digit, whatever the
    cutoff: the zero is significant, so ``"Flight 007"`` reads as ``"Flight 0 0 7"``.

    Args:
        digit_cutoff: Numbers larger than this value are read digit-by-digit,
            unless written with thousand separators. ``None`` disables the
            cutoff so every number is expanded as a word. Numbers with a
            leading zero are read digit-by-digit regardless.

    Returns:
        An async transform callable compatible with ``text_transforms``.

    Example::

        transform = expand_numbers(digit_cutoff=2025)
        result = await transform("Room 42 has 1234 seats and opens in 2026", "*")
        # "Room forty-two has one thousand, two hundred and thirty-four seats and opens in 2 0 2 6"
    """

    def _num_to_words(match: re.Match, spoken: SpokenLanguage) -> str:
        whole_str = match.group(1).replace(spoken.group, "")
        frac_str = match.group(2)
        whole = int(whole_str)
        # Thousand separators mark a quantity ("5,000 people"), never an ID or a year.
        grouped = whole_str != match.group(1)

        # A leading zero marks an identifier rather than a quantity, and it is significant:
        # reading it as a number both drops the zero and says the wrong thing, so "Flight 007"
        # becomes "Flight seven". Read those digit-by-digit like an over-cutoff number.
        if len(whole_str) > 1 and whole_str[0] == "0":
            result = " ".join(whole_str)
            if frac_str:
                result += " point " + " ".join(frac_str)
            return result

        if digit_cutoff is not None and whole > digit_cutoff and not grouped:
            result = " ".join(whole_str)
            if frac_str:
                result += f" {spoken.point} " + " ".join(frac_str)
            return result

        if _has_leading_zero(whole_str):
            return match.group(0)

        # Reading the fraction one digit at a time keeps trailing zeros audible,
        # which also keeps a decimal agreeing with the plural unit expand_units
        # picks for it ("1.0 kilometers").
        return spoken.spell_decimal(whole, frac_str or "")

    def _range(match: re.Match, spoken: SpokenLanguage) -> str:
        # A range the language is sure of has its dash read as the range word; each
        # number is then read on its own.
        end = match.end(2)
        if _has_leading_zero(match.group(1)) or _has_leading_zero(match.group(2)):
            return match.group(0)
        if not is_sure_at(
            spoken, TransformCategory.NUMBERS, match.string, match.start(), end, is_range=True
        ):
            return match.group(0)
        return f"{match.group(1)} {spoken.range_word(word_after(match.string, end))} "

    async def _transform(
        text: str, text_type: str | TextType, language: Language | str | None = None
    ) -> str:
        return await write_in_language(TransformCategory.NUMBERS, text, language, _write)

    def _write(spoken: SpokenLanguage, text: str) -> str:
        patterns = _patterns(spoken)
        text = patterns.missing_zero.sub("0", text)
        text = patterns.range.sub(lambda m: _range(m, spoken), text)
        text = say_minus(_NEGATIVE_NUMBER_RE, text, spoken.minus)
        left_whole = [m.span() for m in _DATE_RE.finditer(text)] + unread_prices(spoken, text)

        def _say(match: re.Match) -> str:
            is_left = any(start <= match.start() < end for start, end in left_whole)
            is_ordinal = not match.group(2) and (
                is_period_ordinal(spoken, text, match.end())
                or patterns.ordinal_mark.match(text, match.end()) is not None
            )
            return match.group(0) if is_left or is_ordinal else _num_to_words(match, spoken)

        return say_matches(
            patterns.number,
            _say,
            text,
            spoken,
            TransformCategory.NUMBERS,
        )

    return _transform
