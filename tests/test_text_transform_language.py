#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for how text transforms are given the language of the text."""

import pytest
from loguru import logger

from pipecat.frames.frames import (
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
    TranscriptionFrame,
    TTSSpeakFrame,
    TTSUpdateSettingsFrame,
)
from pipecat.processors.aggregators.llm_text_processor import LLMTextProcessor
from pipecat.services.settings import TTSSettings
from pipecat.tests.utils import SleepFrame, run_test
from pipecat.transcriptions.language import Language
from pipecat.utils.text.transforms import (
    VoiceFormatter,
    email_to_speech,
    expand_currency,
    expand_numbers,
    expand_percentages,
    expand_units,
    normalize_dates,
)
from pipecat.utils.text.transforms.text_transform import (
    apply_text_transform,
    language_entry,
    to_language,
)
from tests.test_stt_service import _make_capturing_service, pushed_frames  # noqa: F401
from tests.test_tts_expression import EXPRESSIVE, PushTextTTSService, record_requests

# Each word-writing transform, with text it rewrites in English.
WORD_TRANSFORMS = [
    (expand_currency, "It costs $42.50"),
    (expand_numbers(digit_cutoff=None), "I have 42 apples"),
    (expand_percentages(), "50% off"),
    (expand_units, "Run 5km"),
    (email_to_speech, "Write to ana@empresa.es"),
    (normalize_dates, "On 2023-05-10"),
]


@pytest.fixture
def warnings():
    messages: list[str] = []
    handler = logger.add(lambda m: messages.append(m.record["message"]), level="WARNING")
    yield messages
    logger.remove(handler)


# Calling a transform


@pytest.mark.asyncio
async def test_a_transform_without_a_language_argument_is_called_as_before():
    async def upper(text, text_type):
        return text.upper()

    assert await apply_text_transform(upper, "hi", "*", Language.ES) == "HI"


@pytest.mark.asyncio
@pytest.mark.parametrize("keyword_only", [False, True])
async def test_a_transform_with_a_language_argument_is_given_the_language(keyword_only):
    if keyword_only:

        async def tag(text, text_type, *, language):
            return f"{text} [{language}]"
    else:

        async def tag(text, text_type, language):
            return f"{text} [{language}]"

    assert await apply_text_transform(tag, "hi", "*", Language.ES) == "hi [es]"


@pytest.mark.asyncio
async def test_a_transform_with_an_unrelated_third_argument_is_not_given_the_language():
    async def suffix(text, text_type, suffix="!"):
        return text + suffix

    assert await apply_text_transform(suffix, "hi", "*", Language.ES) == "hi!"


@pytest.mark.asyncio
async def test_a_transform_that_cant_be_hashed_is_still_called():
    class Tag:
        __hash__ = None  # type: ignore[assignment]

        async def __call__(self, text, text_type, language):
            return f"{text} [{language}]"

    assert await apply_text_transform(Tag(), "hi", "*", Language.ES) == "hi [es]"


@pytest.mark.asyncio
async def test_a_transform_is_given_the_language_a_code_names():
    async def tag(text, text_type, language):
        return f"{text} [{language!r}]"

    assert await apply_text_transform(tag, "hi", "*", "es-AR") == f"hi [{Language.ES_AR!r}]"
    assert await apply_text_transform(tag, "hi", "*", "not-a-language") == "hi ['not-a-language']"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("code", "expected"),
    [
        ("es-AR", "Tengo veintiún pesos"),
        ("fr", "Tengo $21"),
        ("not-a-language", "Tengo $21"),
    ],
)
async def test_the_voice_formatter_reads_a_language_code(code, expected):
    # Some STT services report the provider's language code instead of a Language.
    assert await apply_text_transform(VoiceFormatter(), "Tengo $21", "*", code) == expected


def test_a_region_uses_its_own_entry_or_its_base_languages():
    table = {Language.ES: "es", Language.ES_MX: "mx"}

    assert language_entry(table, Language.ES_MX) == "mx"
    assert language_entry(table, Language.ES_AR) == "es"
    assert language_entry(table, Language.FR) is None


def test_a_language_code_is_read_as_a_language():
    assert to_language("es-ES") == Language.ES_ES
    assert to_language("es-ar") == Language.ES_AR
    assert to_language("EN_us") == Language.EN_US
    assert to_language(Language.EN) == Language.EN
    assert to_language("not-a-language") is None
    assert to_language(None) is None


# The built-in transforms


@pytest.mark.asyncio
@pytest.mark.parametrize(("transform", "text"), WORD_TRANSFORMS)
@pytest.mark.parametrize("language", [None, Language.EN, Language.EN_GB, Language.EN_IN])
async def test_word_transforms_rewrite_english_and_unknown_languages(transform, text, language):
    assert await transform(text, "*", language) == await transform(text, "*")
    assert await transform(text, "*") != text


@pytest.mark.asyncio
@pytest.mark.parametrize(("transform", "text"), WORD_TRANSFORMS)
async def test_word_transforms_leave_an_unsupported_language_unchanged(transform, text):
    assert await transform(text, "*", Language.FR) == text


@pytest.mark.asyncio
async def test_leaving_a_language_unchanged_warns_once(warnings):
    for _ in range(3):
        await expand_currency("$5", "*", Language.DE)

    assert sum("expand_currency" in m and "de" in m for m in warnings) == 1


# VoiceFormatter


@pytest.mark.asyncio
async def test_voice_formatter_passes_the_language_on():
    formatter = VoiceFormatter()

    assert await formatter("**Cuesta** $42.50", "*", Language.ES) == "Cuesta $42.50"
    assert await formatter("**It costs** $42.50", "*", Language.EN) == (
        "It costs forty-two dollars and fifty cents"
    )


# Where the language comes from


def _speak(*frames):
    return [f for frame in frames for f in (frame, SleepFrame(sleep=0.2))]


@pytest.mark.asyncio
async def test_tts_transforms_are_given_the_service_language():
    tts = PushTextTTSService(
        settings=TTSSettings(language=Language.ES),
        text_transforms=[("*", VoiceFormatter())],
    )
    requests = record_requests(tts)

    await run_test(
        tts,
        frames_to_send=_speak(
            TTSSpeakFrame("Cuesta $42.50."),
            TTSUpdateSettingsFrame(delta=TTSSettings(language=Language.EN)),
            TTSSpeakFrame("It costs $42.50."),
        ),
    )

    assert [r.strip() for r in requests] == [
        "Cuesta $42.50.",
        "It costs forty-two dollars and fifty cents.",
    ]


@pytest.mark.asyncio
async def test_expressive_tts_transforms_are_given_the_service_language():
    tts = PushTextTTSService(
        settings=TTSSettings(language=Language.ES),
        text_transforms=[("*", VoiceFormatter())],
    )
    requests = record_requests(tts)

    await run_test(
        tts,
        frames_to_send=[
            LLMFullResponseStartFrame(),
            LLMTextFrame("<<cheerful>> Cuesta $42.50."),
            LLMFullResponseEndFrame(),
        ],
        pipeline_params=EXPRESSIVE,
    )

    assert requests == ["<cheerful> Cuesta $42.50."]


@pytest.mark.asyncio
async def test_stt_transforms_are_given_the_transcript_language(pushed_frames):  # noqa: F811
    service = _make_capturing_service(text_transforms=[("*", expand_currency)])

    for text, language in [
        ("Cuesta $5", Language.FR),
        ("Cuesta $5", Language.ES),
        ("It costs $5", Language.EN),
    ]:
        await service.push_frame(TranscriptionFrame(text, "user", "now", language=language))

    assert [f.text for f in pushed_frames] == [
        "Cuesta $5",
        "Cuesta cinco dólares",
        "It costs five dollars",
    ]


@pytest.mark.asyncio
async def test_llm_text_processor_transforms_are_given_its_language():
    seen: list[Language | None] = []

    async def record(text, text_type, language):
        seen.append(language)
        return text

    await run_test(
        LLMTextProcessor(text_transforms=[("*", record)], language="es"),
        frames_to_send=[
            LLMFullResponseStartFrame(),
            LLMTextFrame("Hola."),
            LLMFullResponseEndFrame(),
        ],
    )

    assert seen and set(seen) == {Language.ES}


@pytest.mark.asyncio
async def test_llm_text_processor_keeps_a_code_that_names_no_language():
    seen = []

    async def record(text, text_type, language):
        seen.append(language)
        return text

    await run_test(
        LLMTextProcessor(text_transforms=[("*", record)], language="xx-YY"),
        frames_to_send=[
            LLMFullResponseStartFrame(),
            LLMTextFrame("Hola."),
            LLMFullResponseEndFrame(),
        ],
    )

    # Kept as given, so the built-in transforms leave the text unchanged rather
    # than reading it as English.
    assert seen and set(seen) == {"xx-YY"}
