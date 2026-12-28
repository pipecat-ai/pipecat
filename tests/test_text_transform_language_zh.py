#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Mandarin dates and clock times in Simplified Chinese text."""

import pytest

from pipecat.transcriptions.language import Language
from pipecat.utils.text.transforms import VoiceFormatter
from pipecat.utils.text.transforms.languages import Chinese
from tests.text_transform_language_helpers import (
    DEFAULT_FORMATTER,
    FULL_FORMATTER,
    TRANSFORMS,
    case_params,
    categories_with_cases,
)

CASES = {
    "normalize_dates": [
        (Language.ZH, "已预约2026-12-28下午复诊", "已预约二〇二六年十二月二十八日下午复诊"),
        (Language.ZH_CN, "请在2026/3/2报到", "请在二〇二六年三月二日报到"),
        (Language.ZH_CN, "预约 2024-02-29 复诊", "预约 二〇二四年二月二十九日 复诊"),
        (Language.ZH_CN, "2000/10/10、2011/11/20", "二〇〇〇年十月十日、二〇一一年十一月二十日"),
        (Language.ZH_CN, "无效日期2026-02-29", "无效日期2026-02-29"),
        (Language.ZH, "2026-01-01至2026-01-02", "二〇二六年一月一日至二〇二六年一月二日"),
        (Language.ZH, "订单A-2026-12-28-1", "订单A-2026-12-28-1"),
        (Language.ZH, "03/04/2026 和 2026/3-2", "03/04/2026 和 2026/3-2"),
        (Language.ZH, "编号v2026-12-28b", "编号v2026-12-28b"),
        (Language.ZH, "https://example.com/2026/3/2", "https://example.com/2026/3/2"),
        (Language.ZH, "2026-12-28T09:00:00Z", "2026-12-28T09:00:00Z"),
    ],
    "normalize_times": [
        (Language.ZH_CN, "明天09:05到店", "明天九点零五分到店"),
        (Language.ZH, "下午2:00开始", "下午两点整开始"),
        (Language.ZH_CN, "晚上 22:02 出发", "晚上 二十二点零二分 出发"),
        (Language.ZH_CN, "时间：00：00", "时间：零点整"),
        (Language.ZH, "12:10开门，23:59关门", "十二点十分开门，二十三点五十九分关门"),
        (Language.ZH_CN, "可选09:00-10:30", "可选九点整到十点三十分"),
        (Language.ZH_CN, "可选09:00到10:30", "可选九点整到十点三十分"),
        (Language.ZH_CN, "预约09：00至10：30", "预约九点整到十点三十分"),
        (Language.ZH, "9:05 至 14:00", "九点零五分到十四点整"),
        (Language.ZH, "从9:05到10点开会", "从九点零五分到10点开会"),
        (Language.ZH, "明天09:00到25:30", "明天09:00到25:30"),
        (Language.ZH, "明天09:00至10:30:45", "明天09:00至10:30:45"),
        (Language.ZH, "09:30:15 至 10:00结束", "09:30:15 至 10:00结束"),
        (Language.ZH, "09:30:15 - 10:00开始", "09:30:15 - 10:00开始"),
        (Language.ZH, "上午9:00到10:00 AM", "上午9:00到10:00 AM"),
        (Language.ZH, "比分从3:16到4:16", "比分从3:16到4:16"),
        (Language.ZH, "比例为16:10至16:11", "比例为16:10至16:11"),
        (Language.ZH_CN, "从 9:05 – 14:00", "从 九点零五分到十四点整"),
        (Language.ZH, "明天24:00和下午12:73", "明天24:00和下午12:73"),
        (Language.ZH, "可选09:00-25:30", "可选09:00-25:30"),
        (Language.ZH, "时间00:12:30", "时间00:12:30"),
        (Language.ZH_CN, "版本v12:30b", "版本v12:30b"),
        (Language.ZH, "比分3:16，比例16:10", "比分3:16，比例16:10"),
        (Language.ZH_CN, "比赛以3:16结束。", "比赛以3:16结束。"),
        (Language.ZH_CN, "比分是 3:16 结束", "比分是 3:16 结束"),
        (Language.ZH_CN, "比例为16:10左右", "比例为16:10左右"),
        (Language.ZH_CN, "可以09:05开始", "可以九点零五分开始"),
        (Language.ZH_CN, "比赛明天09:05结束", "比赛明天九点零五分结束"),
        (Language.ZH_CN, "明天09:00 - 10:30:45", "明天09:00 - 10:30:45"),
        (Language.ZH_CN, "明天09:00-10:30:45", "明天09:00-10:30:45"),
        (Language.ZH_CN, "明天09:00 – 10:30b", "明天09:00 – 10:30b"),
        (Language.ZH, "John 3:16", "John 3:16"),
        (Language.ZH, "09:30-12:00", "九点三十分到十二点整"),
        (Language.ZH, "时间:14:00", "时间:十四点整"),
        (Language.ZH, "时间1:30小时", "时间1:30小时"),
        (Language.ZH, "明天00：12：30开始", "明天00：12：30开始"),
        (Language.ZH, "明天9:00-10:00 a.m.", "明天9:00-10:00 a.m."),
        (Language.ZH, "下午2:00 PM", "下午2:00 PM"),
    ],
}

EVERYDAY = [
    (
        "2026/3/2 14:30到15:30",
        "二〇二六年三月二日 14:30到15:30",
        "二〇二六年三月二日 十四点三十分到十五点三十分",
    ),
    (
        "预约2026-12-28，09:05见",
        "预约二〇二六年十二月二十八日，09:05见",
        "预约二〇二六年十二月二十八日，九点零五分见",
    ),
    ("2026/3/2 14:30", "二〇二六年三月二日 14:30", "二〇二六年三月二日 十四点三十分"),
    ("验证码004512，费用¥20，距离5km。",) * 3,
]


@pytest.mark.asyncio
@pytest.mark.parametrize(("transform", "language", "written", "spoken"), case_params(CASES))
async def test_case(transform, language, written, spoken):
    assert await TRANSFORMS[transform](written, "*", language) == spoken


@pytest.mark.asyncio
@pytest.mark.parametrize(("written", "by_default", "in_full"), EVERYDAY)
async def test_everyday_sentence(written, by_default, in_full):
    assert await DEFAULT_FORMATTER(written, "*", Language.ZH_CN) == by_default
    assert await FULL_FORMATTER(written, "*", Language.ZH_CN) == in_full


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "language", [Language.ZH_HK, Language.ZH_TW, Language.ZH_CN_SICHUAN, Language.YUE]
)
async def test_other_varieties_keep_their_own_readings(language):
    written = "预约2026-12-28下午2:00"
    assert await FULL_FORMATTER(written, "*", language) == written


@pytest.mark.asyncio
async def test_dates_and_times_can_both_be_disabled():
    written = "预约2026-12-28下午2:00"
    formatter = VoiceFormatter(normalize_dates=False, normalize_times=False)
    assert await formatter(written, "*", "zh-CN") == written


def test_every_category_chinese_writes_has_cases():
    assert Chinese.categories <= categories_with_cases(CASES)
