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


def test_a_region_uses_its_own_entry_or_its_base_languages():
    table = {Language.ES: "es", Language.ES_MX: "mx"}

    assert language_entry(table, Language.ES_MX) == "mx"
    assert language_entry(table, Language.ES_AR) == "es"
    assert language_entry(table, Language.FR) is None


def test_a_language_code_is_read_as_a_language():
    assert to_language("es-ES") == Language.ES_ES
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


# Spanish


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("language", "text", "expected"),
    [
        # Spain writes a decimal comma and a thousands point.
        (Language.ES, "Sube un 12,5 %", "Sube un doce coma cinco por ciento"),
        (Language.ES, "Un 1.000 % más", "Un mil por ciento más"),
        (Language.ES, "Baja un -3 %", "Baja un menos tres por ciento"),
        (Language.ES, "Solo ,5 %", "Solo cero coma cinco por ciento"),
        (Language.ES, "De 5-10 %", "De 5 a diez por ciento"),
        # Before "mil", "uno" shortens.
        (Language.ES, "Un 21.000 %", "Un veintiún mil por ciento"),
        # A region with no table of its own uses its base language's.
        (Language.ES_AR, "Sube un 12,5 %", "Sube un doce coma cinco por ciento"),
        # Mexico writes a decimal point.
        (Language.ES_MX, "Sube un 12.5 %", "Sube un doce punto cinco por ciento"),
        # A number written in the other convention is left whole.
        (Language.ES, "Sube un 12.5 %", "Sube un 12.5 %"),
        (Language.ES_MX, "Sube un 12,5 %", "Sube un 12,5 %"),
        (Language.EN, "Up 12,5%", "Up 12,5%"),
    ],
)
async def test_percentages_in_spanish(language, text, expected):
    assert await expand_percentages()(text, "*", language) == expected


@pytest.mark.asyncio
async def test_percentages_in_spanish_read_trailing_zeros():
    transform = expand_percentages(read_trailing_zeros=True)

    assert await transform("1,10 %", "*", Language.ES) == "uno coma uno cero por ciento"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("language", "text", "expected"),
    [
        (Language.ES, "Tengo 42 manzanas", "Tengo cuarenta y dos manzanas"),
        (Language.ES, "Son 1.234,5 kilos", "Son mil doscientos treinta y cuatro coma cinco kilos"),
        (Language.ES, "Unos 21.000 habitantes", "Unos veintiún mil habitantes"),
        (Language.ES, "Hace -5 grados", "Hace menos cinco grados"),
        (Language.ES, "Solo ,5", "Solo cero coma cinco"),
        (Language.ES, "Versión 1.2.3", "Versión 1.2.3"),
        (Language.ES_AR, "Mide 3,5 metros", "Mide tres coma cinco metros"),
        (Language.ES_MX, "Mide 3.5 metros", "Mide tres punto cinco metros"),
        # A number written in the other convention is left whole.
        (Language.ES, "Mide 3.5 metros", "Mide 3.5 metros"),
    ],
)
async def test_numbers_in_spanish(language, text, expected):
    assert await expand_numbers(digit_cutoff=None)(text, "*", language) == expected


@pytest.mark.asyncio
async def test_numbers_in_spanish_above_the_cutoff_are_read_digit_by_digit():
    transform = expand_numbers(digit_cutoff=2025)

    assert await transform("Código 2030,5", "*", Language.ES) == "Código 2 0 3 0 coma 5"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("language", "text", "expected"),
    [
        # The symbol is written before or after the amount.
        (Language.ES, "Cuesta 42,50 €", "Cuesta cuarenta y dos euros con cincuenta céntimos"),
        (Language.ES, "Cuesta €42,50", "Cuesta cuarenta y dos euros con cincuenta céntimos"),
        (
            Language.ES,
            "Son 1.234,56 €",
            "Son mil doscientos treinta y cuatro euros con cincuenta y seis céntimos",
        ),
        # The number agrees with the currency's gender.
        (Language.ES, "Son 21 €", "Son veintiún euros"),
        (Language.ES, "Son 1 €", "Son un euro"),
        (Language.ES, "Son £21", "Son veintiuna libras"),
        (Language.ES, "Son £200", "Son doscientas libras"),
        # A round million takes "de" before the currency.
        (Language.ES, "Son 1.000.000 €", "Son un millón de euros"),
        (Language.ES, "Ganó $2,5 millones", "Ganó dos coma cinco millones de dólares"),
        (Language.ES, "Ganó $3 mil millones", "Ganó tres mil millones de dólares"),
        (Language.ES, "Ganó £200 mil", "Ganó doscientas mil libras"),
        (Language.ES, "Ganó $21 millones", "Ganó veintiún millones de dólares"),
        # Ranges and negative amounts.
        (Language.ES, "De $10-20", "De diez dólares a veinte dólares"),
        (Language.ES, "De 10-20 €", "De 10 a veinte euros"),
        (Language.ES, "Baja -5 €", "Baja menos cinco euros"),
        (Language.ES, "Son US$5", "Son cinco dólares"),
        # "$" is the peso in Mexico and much of South America.
        (Language.ES_MX, "Cuesta $42.50", "Cuesta cuarenta y dos pesos con cincuenta centavos"),
        (Language.ES_MX, "Cuesta US$42.50", "Cuesta cuarenta y dos dólares con cincuenta centavos"),
        (Language.ES_AR, "Cuesta $42,50", "Cuesta cuarenta y dos pesos con cincuenta centavos"),
        # An amount written in the other convention is left whole.
        (Language.ES, "Cuesta $42.50", "Cuesta $42.50"),
        (Language.ES_MX, "Son 42,50 €", "Son 42,50 €"),
    ],
)
async def test_currency_in_spanish(language, text, expected):
    assert await expand_currency(text, "*", language) == expected


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("language", "text", "expected"),
    [
        (Language.ES, "Solo 1 km", "Solo 1 kilómetro"),
        (Language.ES, "Faltan 2,5 km", "Faltan 2,5 kilómetros"),
        (Language.ES, "Pesa 1,0 kg", "Pesa 1,0 kilogramos"),
        (Language.ES, "Corre a 100 km/h", "Corre a 100 kilómetros por hora"),
        (Language.ES, "Hace 1 °C", "Hace 1 grado Celsius"),
        (Language.ES, "Bajó a -5 °C", "Bajó a menos 5 grados Celsius"),
        (Language.ES, "Entre 5-10 km", "Entre 5 a 10 kilómetros"),
        (Language.ES_MX, "Faltan 2.5 km", "Faltan 2.5 kilómetros"),
    ],
)
async def test_units_in_spanish(language, text, expected):
    assert await expand_units(text, "*", language) == expected


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("language", "text", "expected"),
    [
        # A numeric date puts the day first.
        (Language.ES, "El 10/05/2023", "El diez de mayo de dos mil veintitrés"),
        (Language.ES, "El 2023-05-10", "El diez de mayo de dos mil veintitrés"),
        (
            Language.ES,
            "El 21-12-1999",
            "El veintiuno de diciembre de mil novecientos noventa y nueve",
        ),
        (Language.ES, "El 05/13/2023", "El 05/13/2023"),
        # Spain says the first of the month "uno", Latin America "primero".
        (Language.ES, "El 01/01/2000", "El uno de enero de dos mil"),
        (Language.ES_MX, "El 01/01/2000", "El primero de enero de dos mil"),
        (Language.ES_AR, "El 01/01/2000", "El primero de enero de dos mil"),
    ],
)
async def test_dates_in_spanish(language, text, expected):
    assert await normalize_dates(text, "*", language) == expected


@pytest.mark.asyncio
async def test_email_in_spanish():
    text = "Escribe a ana_lopez-g+news@mi-empresa.com.mx"

    assert await email_to_speech(text, "*", Language.ES_MX) == (
        "Escribe a ana guion bajo lopez guion g más news arroba mi guion empresa punto com punto mx"
    )


@pytest.mark.asyncio
async def test_voice_formatter_writes_spanish():
    formatter = VoiceFormatter()

    assert await formatter("Un 15 % de $40 para ana@empresa.es", "*", Language.ES) == (
        "Un quince por ciento de cuarenta dólares para ana arroba empresa punto es"
    )


# VoiceFormatter


@pytest.mark.asyncio
async def test_voice_formatter_passes_the_language_on():
    formatter = VoiceFormatter()

    assert await formatter("**Cuesta** $42.50", "*", Language.ES) == "Cuesta $42.50"
    assert await formatter("**It costs** $42.50", "*", Language.EN) == (
        "It costs forty-two dollars and fifty cents"
    )


@pytest.mark.asyncio
async def test_voice_formatter_language_replaces_the_one_it_is_given():
    formatter = VoiceFormatter(language="es")

    assert await formatter("Cuesta $42.50", "*", Language.EN) == "Cuesta $42.50"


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
