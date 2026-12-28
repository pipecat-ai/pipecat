#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Mandarin readings for year-first dates and clock times in Simplified Chinese."""

import re
from datetime import datetime

from pipecat.transcriptions.language import Language
from pipecat.utils.text.transforms.languages.base import Context, SpokenLanguage, TransformCategory

_DIGITS = "零一二三四五六七八九"
_YEAR = str.maketrans("0123456789", "〇一二三四五六七八九")

# Han characters and digits are both word characters. A word boundary would miss
# the date in "预约2026-12-28复诊". Still leave identifiers and paths intact.
_DATE = re.compile(
    r"(?<![a-zA-Z0-9_./=-])([0-9]{4})([-/])([0-9]{1,2})\2([0-9]{1,2})"
    r"(?![a-zA-Z0-9_日号/-]|\.[a-zA-Z0-9])"
)
_CLOCK = r"([0-9]{1,2})[:：]([0-9]{2})"
_RANGE_SEPARATOR = r"[ \t]*[-–—到至][ \t]*"
# A range with seconds or an invalid endpoint must not be read one half at a time.
# 到 also starts words like 到店, so require a clock after it, not just a digit.
_TIME = re.compile(
    rf"(?<![a-zA-Z0-9_./=–—-])(?<![0-9:：][:：]){_CLOCK}(?:{_RANGE_SEPARATOR}{_CLOCK})?"
    r"(?![a-zA-Z0-9_/–—:-]|[.：][0-9]|[ \t]*[-–—][ \t]*[0-9]|[ \t]*[到至][ \t]*[0-9]+[:：])"
)
_AFTER_CLOCK_SEPARATOR = re.compile(rf"[0-9][:：][0-9]+{_RANGE_SEPARATOR}$")

_AM_PM = re.compile(r"\s+[ap]\.?\s?m(?![a-z])", re.IGNORECASE)

_SCORE_OR_RATIO = re.compile(r"(?:(?<!可)以|(?:比分|比例|比率|宽高比)(?:是|为|从|由)?)[：:]?\s*$")

# A bare "3:16" can also be a score, a ratio or a duration. Look on either
# side for a day, a time of day or an activity scheduled for that time.
_BEFORE_TIME = re.compile(
    r"(?:今天|明天|后天|昨天|日|号|凌晨|早上|上午|中午|下午|傍晚|晚上|今晚|明早|"
    r"时间|预约|定在|可选|从|至|改到|定于)[：:]?\s*$"
)
_AFTER_TIME = re.compile(
    r"\s*(?:见|开始|结束|出发|到达|到店|开门|关门|上班|下班|之前|之后|准时|左右)"
)


def _number(value: int) -> str:
    """Read a month, day, hour or minute, omitting the one in ten to nineteen."""
    tens, ones = divmod(value, 10)
    if not tens:
        return _DIGITS[ones]
    prefix = "" if tens == 1 else _DIGITS[tens]
    return prefix + "十" + (_DIGITS[ones] if ones else "")


class Chinese(SpokenLanguage):
    """Read year-first dates and clock times for zh and zh-CN.

    Dates are on by default. Enable clock times with the formatter's
    ``normalize_times`` option::

        formatter = VoiceFormatter(normalize_times=True)
        await formatter("明天09:05见", "*", "zh-CN")  # "明天九点零五分见"
    """

    language = Language.ZH
    categories = frozenset({TransformCategory.DATES, TransformCategory.TIMES})
    day_first = False
    time_separators = ":："
    to = "到"

    def __init__(self, region: Language):
        """Keep other regional readings and scripts with the speech service.

        Args:
            region: The language or regional variant of the text.
        """
        super().__init__(region)
        if region not in (Language.ZH, Language.ZH_CN):
            self.categories = frozenset()

    def say_date(self, date: datetime) -> str:
        """Read the year digit by digit, then the month and day as numbers.

        Args:
            date: Calendar date to read.

        Returns:
            The spoken date in year, month, day order.
        """
        year = f"{date.year:04d}".translate(_YEAR)
        return f"{year}年{_number(date.month)}月{_number(date.day)}日"

    def say_time(self, hour: int, minute: int) -> str:
        """Read two o'clock with 两, but two minutes with 二.

        Args:
            hour: Hour on a 24-hour clock.
            minute: Minute within the hour.

        Returns:
            The spoken time, including 整 for a whole hour.
        """
        hours = "两" if hour == 2 else _number(hour)
        if not minute:
            return f"{hours}点整"
        zero = "零" if minute < 10 else ""
        return f"{hours}点{zero}{_number(minute)}分"

    async def rewrite(self, category: TransformCategory, text: str) -> str | None:
        """Recognize dates and times without spaces between words.

        Args:
            category: The transform to apply.
            text: Text to read.

        Returns:
            Text with the matching dates or times spoken, or None for other categories.
        """
        if category is TransformCategory.DATES:
            return _DATE.sub(self._date, text)
        if category is TransformCategory.TIMES:
            return _TIME.sub(self._time, text)
        return None

    def _date(self, match: re.Match) -> str:
        try:
            date = datetime(int(match[1]), int(match[3]), int(match[4]))
        except ValueError:
            return match[0]
        return self.say_date(date)

    def is_sure(self, category: TransformCategory, context: Context) -> bool:
        """Look for a clock range or a nearby scheduling cue.

        Args:
            category: The transform to apply.
            context: The match and the text on either side.

        Returns:
            Whether the match can be read aloud.
        """
        if category is not TransformCategory.TIMES:
            return super().is_sure(category, context)
        before = context.before or ""
        after = context.after or ""
        if _SCORE_OR_RATIO.search(before) or _AFTER_CLOCK_SEPARATOR.search(before):
            return False
        if _AM_PM.match(after) or after.lstrip().startswith(("小时", "分钟", "秒")):
            return False
        return (
            context.is_range
            or _BEFORE_TIME.search(before) is not None
            or _AFTER_TIME.match(after) is not None
        )

    def _time(self, match: re.Match) -> str:
        # Chinese cues can touch the digits. Both fit within a few characters.
        context = Context(
            written=match[0],
            before=match.string[max(0, match.start() - 16) : match.start()],
            after=match.string[match.end() : match.end() + 16],
            is_range=match[3] is not None,
        )
        if not self.is_sure(TransformCategory.TIMES, context):
            return match[0]
        hour, minute = int(match[1]), int(match[2])
        if hour > 23 or minute > 59:
            return match[0]
        if match[3] is None:
            return self.say_time(hour, minute)
        end_hour, end_minute = int(match[3]), int(match[4])
        if end_hour > 23 or end_minute > 59:
            return match[0]
        return self.say_time(hour, minute) + self.to + self.say_time(end_hour, end_minute)
