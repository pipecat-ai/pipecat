#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for how text transforms are given the language of the text, and write it.

What each language says is tested in its own file, ``test_text_transform_language_<code>.py``.
"""

import importlib.util
import itertools
import random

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
    expand_abbreviations,
    expand_currency,
    expand_numbers,
    expand_ordinals,
    expand_percentages,
    expand_units,
    normalize_acronyms,
    normalize_dates,
    normalize_times,
)
from pipecat.utils.text.transforms.languages import (
    Context,
    Currency,
    CurrencyName,
    EmailWords,
    Noun,
    PluralCategory,
    Spanish,
    SpokenLanguage,
    TransformCategory,
    Unit,
    register_language,
    registered_languages,
    spoken_language,
    unregister_language,
)
from pipecat.utils.text.transforms.text_transform import (
    apply_text_transform,
    language_entry,
    to_language,
)
from tests.test_stt_service import _make_capturing_service, pushed_frames  # noqa: F401
from tests.test_tts_expression import EXPRESSIVE, PushTextTTSService, record_requests
from tests.text_transform_language_helpers import TRANSFORMS, transform_category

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
@pytest.mark.parametrize("language", ["auto", "Auto", ""])
async def test_an_automatic_language_is_given_as_unknown(language):
    seen = []

    async def record(text, text_type, language):
        seen.append(language)
        return text

    tts = PushTextTTSService(
        settings=TTSSettings(language=language),
        text_transforms=[("*", record), ("*", expand_currency)],
    )
    requests = record_requests(tts)

    await run_test(tts, frames_to_send=_speak(TTSSpeakFrame("It costs $21.")))

    assert set(seen) == {None}
    assert [r.strip() for r in requests] == ["It costs twenty-one dollars."]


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


@pytest.mark.asyncio
async def test_a_price_left_as_written_keeps_its_abbreviation():
    class _Mixing(Spanish):
        categories = Spanish.categories | {TransformCategory.ABBREVIATIONS}
        currency_codes = {"EUR": Currency.EURO}
        abbreviations = {"EUR": "euros"}

    formatter = VoiceFormatter(expand_abbreviations=True, expand_numbers=True)
    register_language(_Mixing)
    try:
        assert await formatter("Son 1,500 EUR", "*", Language.ES) == "Son 1,500 EUR"
        assert await formatter("Pago en EUR", "*", Language.ES) == "Pago en euros"
    finally:
        register_language(Spanish)


# Every language


@pytest.mark.parametrize("language_class", registered_languages(), ids=lambda c: c.language.value)
def test_every_built_in_language_has_its_own_test_file(language_class):
    name = f"tests.test_text_transform_language_{language_class.language.value}"

    assert importlib.util.find_spec(name) is not None, f"{name} is missing"


@pytest.mark.asyncio
@pytest.mark.parametrize("language_class", registered_languages(), ids=lambda c: c.language.value)
async def test_a_duration_takes_every_abbreviation_for_its_parts(language_class):
    language = language_class.language
    own = spoken_language(language).unit_abbreviations
    hours, minutes, seconds = (
        [*shared, *(a for a, u in own.items() if u is unit)]
        for unit, shared in (
            (Unit.HOUR, ("h", "hr", "hrs")),
            (Unit.MINUTE, ("m", "min", "mins")),
            (Unit.SECOND, ("s", "sec", "secs")),
        )
    )
    expected = await expand_units("2hr 30min 10sec", "*", language)

    for h, m, s in itertools.product(hours, minutes, seconds):
        written = f"2{h} 30{m} 10{s}"
        assert await expand_units(written, "*", language) == expected, written


# Text made of the pieces the transforms read, joined at random.
_PIECES = [
    "5", "10", "21", "200", "1", "2023", "3.5", "3,5", "1,000", "1.000", ".5", ",5",
    "1,234.50", "1.234,50", "1,00,000", "-", "−", "–", " ", "%", " %", ",", ".", ":", "/",
    "x", "Q3", "$", "€", "£", "¥", "₹", "Rs ", "US$", "MX$", " €", " million", " millones",
    " mil", "k", "bn", " km", "km", " mi", " kg", "°C", " °F", "/h", " mph", "05/10/2023",
    "2023-05-10", "01/01/2000", "ana@x.es", "14:30", "9.05", "3rd", "º", ".ª", "3. ",
    " kerta", "XIV.", "'ssa", "’lla", "%18", " EUR", "05.03.2026", "13:00-17:00", "%5-10",
    " välillä", " - ", "1h", " 30m", " 30s",
]  # fmt: skip


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "transform", [name for name in TRANSFORMS if not name.startswith("VoiceFormatter")]
)
async def test_transforms_handle_any_text_in_every_language(transform):
    category = transform_category(transform)
    written = [
        language
        for language in Language
        if (spoken := spoken_language(language)) and category in spoken.categories
    ]
    rng = random.Random(0)
    texts = ["".join(rng.choices(_PIECES, k=rng.randint(1, 8))) for _ in range(300)]

    for language in [None, *written]:
        for text in texts:
            assert isinstance(await TRANSFORMS[transform](text, "*", language), str)


@pytest.mark.asyncio
@pytest.mark.parametrize("language", [Language.EN, Language.ES])
@pytest.mark.parametrize(
    "text", ["{}", "{} km", "{} kg/h", "{}°C", "{}%", "${}", "{} €", "5-{} km"]
)
@pytest.mark.parametrize(
    "transform", [name for name in TRANSFORMS if not name.startswith("VoiceFormatter")]
)
async def test_a_number_too_long_to_say_keeps_its_digits(transform, text, language):
    digits = "1" * 5000

    assert digits in await TRANSFORMS[transform](text.format(digits), "*", language)


@pytest.mark.asyncio
@pytest.mark.parametrize("language", [Language.EN, Language.ES])
async def test_the_longest_number_said_has_24_digits(language):
    transform = expand_numbers(digit_cutoff=None)

    assert not any(c.isdigit() for c in await transform("1" * 24, "*", language))
    for length in (25, 28, 40):
        assert await transform("1" * length, "*", language) == "1" * length


# Registering a language


class _Incomplete(SpokenLanguage):
    language = Language.IT
    categories = frozenset(
        {TransformCategory.CURRENCY, TransformCategory.UNITS, TransformCategory.DATES}
    )
    decimal, group = ",", "."
    point, minus, to = "virgola", "meno", "a"
    currency_names = {Currency.EURO: CurrencyName(Noun("euro", "euro"))}
    unit_names = {Unit.HOUR: Noun("ora", "ore")}


def test_registering_an_incomplete_language_says_what_it_lacks():
    with pytest.raises(ValueError) as error:
        register_language(_Incomplete)

    assert str(error.value) == (
        "Can't register _Incomplete: currency needs cents_joiner; units needs per, since it "
        "names a time unit; dates needs day_first; dates needs say_date, which isn't implemented"
    )
    assert spoken_language(Language.IT) is None


class _Swahili(SpokenLanguage):
    language = Language.SW
    categories = frozenset({TransformCategory.PERCENTAGES})
    decimal, group = ".", ","
    point, minus, to = "nukta", "toa", "hadi"
    percent = "asilimia"


def test_registering_a_language_needs_number_words_for_it():
    # num2words doesn't write Swahili, so the language must spell numbers itself.
    with pytest.raises(ValueError, match="numbers needs cardinal, which isn't implemented"):
        register_language(_Swahili)


class _MexicoWithoutPoint(Spanish):
    def __init__(self, region: Language):
        super().__init__(region)
        if region is Language.ES_MX:
            del self.point


def test_registering_names_the_regions_a_problem_is_in():
    with pytest.raises(ValueError, match=r"numbers needs point \(in es-MX\)"):
        register_language(_MexicoWithoutPoint)


# A language defined outside Pipecat


class _Italian(SpokenLanguage):
    language = Language.IT
    categories = frozenset({TransformCategory.PERCENTAGES, TransformCategory.UNITS})
    decimal, group = ",", "."
    point, minus, to = "virgola", "meno", "a"
    percent = "per cento"
    unit_names = {Unit.KILOMETER: Noun("chilometro", "chilometri", few="chilometri pochi")}
    per = "all'"

    def plural_category(self, n: int, fraction: str = "") -> PluralCategory:
        # Not Italian's rule: one that uses a third category, to check it is read.
        if not fraction and 2 <= n <= 4:
            return PluralCategory.FEW
        return super().plural_category(n, fraction)

    async def rewrite(self, category: TransformCategory, text: str) -> str | None:
        if category is TransformCategory.PERCENTAGES and "%%" in text:
            return text.replace("%%", " per mille")
        return None


@pytest.fixture
def italian():
    register_language(_Italian)
    yield
    unregister_language(_Italian)


@pytest.mark.asyncio
async def test_a_registered_language_is_written_by_the_transforms(italian):
    assert (
        await expand_percentages()("Il 12,5%", "*", Language.IT)
        == "Il dodici virgola cinque per cento"
    )
    assert await expand_percentages()("Il 5-10%", "*", Language.IT_CH) == "Il 5 a dieci per cento"


@pytest.mark.asyncio
async def test_a_registered_language_names_a_noun_by_its_plural_category(italian):
    assert await expand_units("1 km, 3 km, 7 km", "*", Language.IT) == (
        "1 chilometro, 3 chilometri pochi, 7 chilometri"
    )


@pytest.mark.asyncio
async def test_a_unit_a_language_doesnt_name_is_left_unchanged(italian):
    assert await expand_units("5 kg, 25°C", "*", Language.IT) == "5 kg, 25°C"


@pytest.mark.asyncio
async def test_a_category_a_language_doesnt_write_is_left_unchanged(italian):
    assert await expand_currency("Costa $5", "*", Language.IT) == "Costa $5"


@pytest.mark.asyncio
async def test_a_language_may_rewrite_a_category_with_its_own_code(italian):
    assert await expand_percentages()("Il 5%%", "*", Language.IT) == "Il 5 per mille"


@pytest.mark.asyncio
async def test_an_unregistered_language_is_no_longer_written():
    register_language(_Italian)
    unregister_language(_Italian)

    assert await expand_percentages()("Il 50%", "*", Language.IT) == "Il 50%"


# What a language can set
#
# A language whose words are placeholders ("<1250>"), so each test shows the
# mechanism rather than a language's grammar.


class _Marked(SpokenLanguage):
    language = Language.FI
    categories = frozenset(TransformCategory)
    decimal, group = ",", "."
    point, minus, to = "<point>", "<minus>", "<to>"
    percent = "<percent>"
    percent_before = True
    currency_codes = {"EUR": Currency.EURO}
    currency_names = {Currency.EURO: CurrencyName(Noun("<euro>", "<euros>"), Noun("<c>", "<cs>"))}
    scale_words = {"milj": "<milj>"}
    cents_joiner = ""
    symbol_after = True
    space_grouped_amounts = True
    alternate_decimal = "."
    email_words = EmailWords("<at>", "<dot>", "<u>", "<dash>", "<plus>", {"com": "<com>"})
    unit_names = {
        Unit.KILOMETER: Noun("<km>", "<kms>"),
        Unit.MINUTE: Noun("<min>", "<mins>"),
        Unit.METER: Noun("<m>", "<ms>"),
        Unit.VOLT: Noun("<v>", "<vs>"),
        Unit.KILOWATT_HOUR: Noun("<kwh>", "<kwhs>"),
    }
    unit_abbreviations = {"mn": Unit.MINUTE}
    spaced_units = frozenset({Unit.VOLT})
    per = "<per>"
    day_first = True
    date_separators = "./"
    time_separators = ":."
    ordinal_marks = {".": None}
    roman_ordinals = True
    abbreviations = {"ALV": Noun("<alv>", "<alvs>"), "EU": "<eu>"}
    suffix_marks = frozenset({"'", "’"})

    def cardinal(self, n: int) -> str:
        return f"<{n}>"

    def say_date(self, date) -> str:
        return f"<{date.day}/{date.month}/{date.year}>"

    def say_time(self, hour: int, minute: int) -> str:
        return f"<{hour}h{minute:02}>"

    def spell_quantity(self, whole: int, fraction: str, noun: Noun) -> str:
        return f"<{whole},{fraction}>" if fraction else f"<{whole}>"

    def range_word(self, following: str | None) -> str:
        return "<with>" if following == "between" else self.to

    def say_percent_range(self, low: str, high: str, word: str) -> str:
        return f"{self.percent} {low} {word} {high}"

    def is_sure(self, category: TransformCategory, context: Context) -> bool:
        if category is TransformCategory.ORDINALS:
            return context.after in {"kerta", "vuosisata"}
        if category is TransformCategory.NUMBERS:
            if context.is_range:
                return context.after == "päivää"
            return context.before != "versio"
        if category is TransformCategory.TIMES and "." in context.written:
            return context.suffix is not None or context.before == "klo"
        if category is TransformCategory.UNITS:
            return context.after != "x"
        return super().is_sure(category, context)

    def say_ordinal(self, n: int, gender, before_noun: bool) -> str:
        return f"<{n}th{'+' if before_noun else ''}>"

    def attach_suffix(self, words: str, suffix: str, noun: Noun | None) -> str:
        return f"{words}[{suffix}:{noun.one if noun else ''}]"


@pytest.fixture
def marked():
    register_language(_Marked)
    yield
    unregister_language(_Marked)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("transform", "written", "spoken"),
    [
        (expand_numbers(digit_cutoff=None), "5'ssa ja 7", "<5>[ssa:] ja <7>"),
        (expand_percentages(), "%18'sta ja 5%", "<18> <percent>[sta:] ja <5> <percent>"),
        (expand_currency, "1.250,75 EUR'sta", "<1250> <euros> <75> <cs>[sta:<c>]"),
        (expand_currency, "5 EUR'n", "<5> <euros>[n:<euro>]"),
        (expand_currency, "2,5 milj EUR", "<2> <point> <5> <milj> <euros>"),
        (expand_currency, "5 EURX", "5 EURX"),
        (expand_currency, "1 234,50 EUR", "<1234> <euros> <50> <cs>"),
        (expand_currency, "2.50 EUR ja 1.250 EUR", "<2> <euros> <50> <cs> ja <1250> <euros>"),
        (
            expand_percentages(),
            "% 12,5 ja % 5-10",
            "<12> <point> <5> <percent> ja <percent> <5> <to> <10>",
        ),
        (
            expand_numbers(digit_cutoff=None),
            "2-3 päivää, 2-3 kertaa",
            "<2> <to> <3> päivää, <2>-<3> kertaa",
        ),
        (expand_numbers(digit_cutoff=None), "10 000 ja 5", "10 000 ja <5>"),
        (email_to_speech, "ana@firma.com", "ana <at> firma <dot> <com>"),
        (expand_currency, "10-20 EUR between", "10 <with> <20> <euros> between"),
        (
            expand_percentages(),
            "%5-10 ja 5-10%",
            "<percent> <5> <to> <10> ja <percent> <5> <to> <10>",
        ),
        (
            expand_percentages(),
            "% 1000, %12.5 ja -%5",
            "<1000> <percent>, %12.5 ja <minus> <5> <percent>",
        ),
        (expand_percentages(), "%2.5-3.5 ja -%12.5", "%2.5 <to> %3.5 ja -%12.5"),
        (expand_percentages(), "%5-%10.", "<percent> <5> <to> <10>."),
        (expand_currency, "2.50-3.50 EUR", "2.50 <to> <3> <euros> <50> <cs>"),
        (expand_percentages(), "5 - 10 % between", "<percent> <5> <with> <10> between"),
        (expand_units, "10-15 km between", "10 <with> <15> <kms> between"),
        (normalize_times, "13:00-17:00 between", "<13h00> <with> <17h00> between"),
        (normalize_times, "13.00 - 17.30'lla", "<13h00> <to> <17h30>[lla:]"),
        (normalize_times, "25:00-17:00", "25:00-<17h00>"),
        (normalize_times, "Oli 14.30 ja klo 14.30", "Oli 14.30 ja klo <14h30>"),
        (expand_numbers(digit_cutoff=None), "versio 2,5 ja 3", "versio 2,5 ja <3>"),
        (expand_units, "10-15 km x ja 5 km", "10-15 km x ja <5> <kms>"),
        (expand_units, "5 km’ssa ja 2,5 km", "<5> <kms>[ssa:<km>] ja <2,5> <kms>"),
        (expand_units, "5 mn, 5 km/mn", "<5> <mins>, <5> <kms> <per> <min>"),
        (expand_units, "5V, 5 V ja 5 kWh", "<5> <vs>, <5> <vs> ja <5> <kwhs>"),
        (expand_units, "5 v, 5 m ja 5m", "5 v, 5 m ja <5> <ms>"),
        # A duration is read only by a language that names hours, minutes and seconds.
        (expand_units, "1h 30m", "1h <30> <ms>"),
        (
            expand_units,
            "5-10 V, -5 V ja 5 Volvoa",
            "5 <to> <10> <vs>, <minus> <5> <vs> ja 5 Volvoa",
        ),
        # What another transform reads, or the language isn't sure of, is left whole.
        (expand_numbers(digit_cutoff=None), "3. talo, 2026. talo", "3. talo, 2026. talo"),
        (expand_numbers(digit_cutoff=None), "Sija 2. Hei 3.", "Sija <2>. Hei <3>."),
        (expand_numbers(digit_cutoff=None), "15.07.2026 ja 15/07/2026", "15.07.2026 ja 15/07/2026"),
        (expand_numbers(digit_cutoff=None), "01-05 päivää", "01-05 päivää"),
        (expand_numbers(digit_cutoff=None), "004512'n ja 0", "004512'n ja <0>"),
        (normalize_acronyms, "XIX. talo, XIX, EU. talo", "XIX. talo, X I X, E U. talo"),
        (normalize_acronyms, "Osa XIX. Hei", "Osa X I X. Hei"),
        (normalize_dates, "05.03.2026'lla", "<5/3/2026>[lla:]"),
        (normalize_times, "14.30'lla, 9:05", "<14h30>[lla:], <9h05>"),
        (expand_ordinals, "3. kerta ja 4. talo", "<3th+> kerta ja 4. talo"),
        (expand_ordinals, "Sija 2. Hei", "Sija 2. Hei"),
        (expand_ordinals, "XIV. vuosisata, IIII. kerta", "<14th+> vuosisata, IIII. kerta"),
        (expand_abbreviations, "ALV'n, EU'n ja ALVX", "<alv>[n:<alv>], <eu>[n:] ja ALVX"),
    ],
)
async def test_a_language_sets_how_it_writes_each_category(marked, transform, written, spoken):
    assert await transform(written, "*", Language.FI) == spoken


# Scale words written with combining marks, which ``re`` doesn't count as word characters.
# The Hindi word for crore is spelled out because its last mark is easily lost.
_CRORE = "करोड\u093c"


class _CombiningMarks(SpokenLanguage):
    language = Language.FI
    categories = frozenset({TransformCategory.CURRENCY})
    decimal, group = ".", ","
    point, minus, to = "<point>", "<minus>", "<to>"
    currency_names = {
        Currency.RUPEE: CurrencyName(Noun("<rupee>", "<rupees>"), Noun("<p>", "<ps>"))
    }
    scale_words = {"लाख": "<lakh>", _CRORE: "<crore>", "கோடி": "<kodi>"}
    scale_abbreviations = {"ल": "<lakh>", _CRORE: "<crore>"}
    cents_joiner = ""

    def cardinal(self, n: int) -> str:
        return f"<{n}>"


@pytest.fixture
def combining_marks():
    register_language(_CombiningMarks)
    yield
    unregister_language(_CombiningMarks)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("written", "spoken"),
    [
        (f"₹2 {_CRORE} का", "<2> <crore> <rupees> का"),
        (f"₹2.5 {_CRORE}", "<2> <point> <5> <crore> <rupees>"),
        (f"₹2 लाख {_CRORE}", "<2> <lakh> <crore> <rupees>"),
        (f"₹2-3 {_CRORE}", "<2> <crore> <rupees> <to> <3> <crore> <rupees>"),
        ("₹2 கோடி", "<2> <kodi> <rupees>"),
        (f"₹2{_CRORE}", "<2> <crore> <rupees>"),
        (f"₹2-3{_CRORE}", "<2> <crore> <rupees> <to> <3> <crore> <rupees>"),
    ],
)
async def test_a_scale_word_may_end_in_a_combining_mark(combining_marks, written, spoken):
    assert await expand_currency(written, "*", Language.FI) == spoken


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("written", "spoken"),
    [
        ("₹2 लाखों का", "<2> <rupees> लाखों का"),
        ("₹2-3 लाखों का", "<2> <rupees> <to> <3> <rupees> लाखों का"),
        ("₹2लाख", "₹2लाख"),
    ],
)
async def test_a_scale_word_is_not_read_in_a_word_a_combining_mark_continues(
    combining_marks, written, spoken
):
    assert await expand_currency(written, "*", Language.FI) == spoken


@pytest.mark.asyncio
@pytest.mark.parametrize("joiner", ["\u200c", "\u200d"])
async def test_an_invisible_joiner_continues_a_scale_word_only_before_a_letter(
    combining_marks, joiner
):
    # The joiners shape the letters around them, and "लाख" with one before "वाला" is one word.
    longer = f"लाख{joiner}वाला"
    assert await expand_currency(f"₹2 {longer}", "*", Language.FI) == f"<2> <rupees> {longer}"
    # One left at the end of a word joins nothing.
    assert (
        await expand_currency(f"₹2 लाख{joiner} का", "*", Language.FI)
        == f"<2> <lakh> <rupees>{joiner} का"
    )


@pytest.mark.parametrize(
    ("category", "attributes", "problem"),
    [
        (TransformCategory.ORDINALS, {}, "ordinals needs a mark in ordinal_marks"),
        (TransformCategory.TIMES, {}, "times needs say_time, which isn't implemented"),
        (TransformCategory.ABBREVIATIONS, {}, "abbreviations needs an entry in abbreviations"),
    ],
)
def test_registering_checks_the_new_categories(category, attributes, problem):
    language_class = type(
        "_Lacking", (SpokenLanguage,), {"language": Language.FI, "categories": {category}}
    )

    with pytest.raises(ValueError, match=problem):
        register_language(language_class)


@pytest.mark.asyncio
async def test_a_duration_takes_a_languages_own_abbreviations():
    class _Abbreviating(Spanish):
        unit_abbreviations = {"std": Unit.HOUR, "sek": Unit.SECOND}

    register_language(_Abbreviating)
    try:
        for written in ("1std 30m", "30m 10sek"):
            said = await expand_units(written, "*", Language.ES)
            assert "minutos" in said and "metros" not in said, said
    finally:
        register_language(Spanish)


def test_registering_a_language_again_replaces_it():
    class _Override(Spanish):
        percent = "por cien"

    register_language(_Override)
    assert isinstance(spoken_language(Language.ES_MX), _Override)

    # A class that isn't registered any more is not unregistered.
    register_language(Spanish)
    unregister_language(_Override)
    assert type(spoken_language(Language.ES_MX)) is Spanish
