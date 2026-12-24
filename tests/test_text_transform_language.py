#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for how text transforms are given the language of the text, and write it.

What each language says is tested in its own file, ``test_text_transform_language_<code>.py``.
"""

import importlib.util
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
    English,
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
from tests.text_transform_language_helpers import (
    FULL_FORMATTER,
    SITUATIONS,
    TRANSFORMS,
    transform_category,
)

# Two languages no class writes, whichever languages Pipecat has. A warning is logged once
# per process, so the test of the warning has one of its own.
UNSUPPORTED, UNSUPPORTED_AND_UNUSED = [
    language for language in Language if spoken_language(language) is None
][:2]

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
        (UNSUPPORTED.value, "Tengo $21"),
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
    assert await transform(text, "*", UNSUPPORTED) == text


@pytest.mark.asyncio
async def test_leaving_a_language_unchanged_warns_once(warnings):
    for _ in range(3):
        await expand_currency("$5", "*", UNSUPPORTED_AND_UNUSED)

    said = f"expand_currency doesn't support {UNSUPPORTED_AND_UNUSED.value};"
    assert sum(said in m for m in warnings) == 1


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
        ("Cuesta $5", UNSUPPORTED),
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


def _test_file(language_class):
    code = language_class.language.value
    return importlib.import_module(f"tests.test_text_transform_language_{code}")


@pytest.mark.parametrize("language_class", registered_languages(), ids=lambda c: c.language.value)
def test_every_built_in_language_says_what_it_does_in_each_situation(language_class):
    readings = _test_file(language_class).READINGS
    needed = {s for s, (category, _) in SITUATIONS.items() if category in language_class.categories}

    assert not needed - readings.keys(), "situations with no reading"
    assert not readings.keys() - SITUATIONS.keys(), "readings for no known situation"
    assert not [s for s, entries in readings.items() if not entries], "empty readings"


# A sentence is read the same whatever punctuation it is in.
_WRAPPED = ["{}!", "({})", "«{}»", "{}\n", "- {}"]


@pytest.mark.asyncio
@pytest.mark.parametrize("language_class", registered_languages(), ids=lambda c: c.language.value)
@pytest.mark.parametrize("wrapped", _WRAPPED)
async def test_punctuation_around_a_sentence_doesnt_change_its_reading(language_class, wrapped):
    everyday = [e for e in _test_file(language_class).EVERYDAY if e[0][0].isalpha()]

    for written, _, spoken in everyday:
        said = await FULL_FORMATTER(wrapped.format(written), "*", language_class.language)
        assert spoken in said


def _regions(language_class) -> list[Language]:
    return [r for r in Language if isinstance(spoken_language(r), language_class)]


@pytest.mark.asyncio
@pytest.mark.parametrize("language_class", registered_languages(), ids=lambda c: c.language.value)
async def test_a_number_is_read_whole_or_left_as_written(language_class):
    for region in _regions(language_class):
        spoken = spoken_language(region)
        d, g = spoken.decimal, spoken.group
        numbers = ["5", "42", f"1{g}234", f"1{g}234{d}50", f"12{d}5", f"1{g}234{g}567"]
        written = {
            TransformCategory.NUMBERS: ["{}"],
            TransformCategory.PERCENTAGES: ["{} %", "{}%"],
        }
        if TransformCategory.CURRENCY in spoken.categories:
            symbols = [s for s, c in spoken.currency_symbols.items() if c in spoken.currency_names]
            written[TransformCategory.CURRENCY] = [f"{s}{{}}" for s in symbols] + [
                f"{{}} {s}" for s in symbols if spoken.symbol_after
            ]
        for category, forms in written.items():
            if category not in spoken.categories:
                continue
            for text in (form.format(n) for form in forms for n in numbers):
                said = await FULL_FORMATTER(text, "*", region)
                assert said == text or not any(c.isdigit() for c in said), (
                    f"{region}: {text!r} is said {said!r}"
                )


# Text made of the pieces the transforms read, joined at random.
_PIECES = [
    "5", "10", "21", "200", "1", "2023", "3.5", "3,5", "1,000", "1.000", ".5", ",5",
    "1,234.50", "1.234,50", "1,00,000", "-", "−", "–", " ", "%", " %", ",", ".", ":", "/",
    "x", "Q3", "$", "€", "£", "¥", "₹", "Rs ", "US$", "MX$", " €", " million", " millones",
    " mil", "k", "bn", " km", "km", " mi", " kg", "°C", " °F", "/h", " mph", "05/10/2023",
    "2023-05-10", "01/01/2000", "ana@x.es", "14:30", "9.05", "3rd", "º", ".ª", "3. ",
    " kerta", "XIV.", "'ssa", "’lla", "%18", " EUR", "05.03.2026", "13:00-17:00", "%5-10",
    " välillä", " - ",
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
@pytest.mark.parametrize("language", [c.language for c in registered_languages()])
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
@pytest.mark.parametrize("language", [c.language for c in registered_languages()])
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
    before = registered_languages()
    with pytest.raises(ValueError) as error:
        register_language(_Incomplete)

    assert str(error.value) == (
        "Can't register _Incomplete: currency needs cents_joiner; units needs per, since it "
        "names a time unit; dates needs day_first; dates needs say_date, which isn't implemented"
    )
    assert registered_languages() == before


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
    language_class = type("_Unsupported", (_Italian,), {"language": UNSUPPORTED})
    # num2words may not write the language, so it spells its own numbers.
    language_class.cardinal = lambda self, n: f"<{n}>"
    register_language(language_class)
    assert await expand_percentages()("Il 50%", "*", UNSUPPORTED) == "Il <50> per cento"

    unregister_language(language_class)

    assert await expand_percentages()("Il 50%", "*", UNSUPPORTED) == "Il 50%"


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
    time_words = frozenset({"Uhr"})
    ordinal_marks = {".": None}
    roman_ordinals = True
    abbreviations = {"ALV": Noun("<alv>", "<alvs>"), "EU": "<eu>"}
    suffix_marks = frozenset({"'", "’"})

    def cardinal(self, n: int) -> str:
        return f"<{n}>"

    def say_date(self, date, context: Context) -> str:
        return f"<{date.day}/{date.month}/{date.year}>"

    def say_time(self, hour: int, minute: int, context: Context) -> str:
        return f"<{hour}h{minute:02}>"

    def spell_quantity(self, whole: int, fraction: str, noun: Noun, context: Context) -> str:
        return f"<{whole},{fraction}>" if fraction else f"<{whole}>"

    def range_word(self, following: str | None) -> str:
        return "<with>" if following == "between" else self.to

    def say_percent_range(self, low: str, high: str, word: str, context: Context) -> str:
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

    def say_ordinal(self, n: int, gender, context: Context) -> str:
        return f"<{n}th{'+' if context.after else ''}>"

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
        (normalize_times, "14:30 Uhr, 9:05Uhr ja 9:05 Uhren", "<14h30>, <9h05> ja <9h05> Uhren"),
        (normalize_times, "13:00 Uhr - 17:30 Uhr", "<13h00> <to> <17h30>"),
        (normalize_times, "Oli 14.30 ja klo 14.30", "Oli 14.30 ja klo <14h30>"),
        (expand_numbers(digit_cutoff=None), "versio 2,5 ja 3", "versio 2,5 ja <3>"),
        (expand_units, "10-15 km x ja 5 km", "10-15 km x ja <5> <kms>"),
        (expand_units, "5 km’ssa ja 2,5 km", "<5> <kms>[ssa:<km>] ja <2,5> <kms>"),
        (expand_units, "5 mn, 5 km/mn", "<5> <mins>, <5> <kms> <per> <min>"),
        (expand_units, "5V, 5 V ja 5 kWh", "<5> <vs>, <5> <vs> ja <5> <kwhs>"),
        (expand_units, "5 v, 5 m ja 5m", "5 v, 5 m ja <5> <ms>"),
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


class _Surrounded(_Marked):
    def say_date(self, date, context: Context) -> str:
        return f"<{context.before}|{context.after}>"

    def say_time(self, hour: int, minute: int, context: Context) -> str:
        return f"<{context.before}|{context.is_range}|{'Uhr' in context.written}>"

    def say_ordinal(self, n: int, gender, context: Context) -> str:
        return f"<{context.text_before}|{n}|{context.text_after}>"

    def count(self, n: int, gender, context: Context) -> str:
        return f"<{n}|{context.before}>"

    def noun_form(self, noun: Noun, category: PluralCategory, context: Context) -> str:
        return f"{noun.form(category)}|{context.before}"

    def spell_quantity(self, whole: int, fraction: str, noun: Noun, context: Context) -> str:
        return self.count(whole, noun.gender, context)

    def spell_range_start(self, n: int, noun: Noun, context: Context) -> str:
        return f"<{n}|{context.before}|{context.is_range}>"

    def say_percent(self, whole: int, fraction: str, context: Context) -> str:
        return f"{self.count(whole, None, context)} {self.percent}"

    def say_number(self, whole: int, fraction: str, context: Context) -> str:
        return f"<{whole}|{fraction}|{context.before}|{context.after}>"

    def say_percent_range(self, low: str, high: str, word: str, context: Context) -> str:
        return f"{low} {word} {high} {self.percent}|{context.before}|{context.is_range}"

    def is_sure(self, category: TransformCategory, context: Context) -> bool:
        return SpokenLanguage.is_sure(self, category, context)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("transform", "written", "spoken"),
    [
        (normalize_dates, "am 05.03.2026 noch", "am <am|noch> noch"),
        (normalize_dates, "2026-03-05", "<None|None>"),
        (normalize_times, "um 14:30 Uhr", "um <um|False|True>"),
        (
            normalize_times,
            "von 9:00-10:00",
            "von <von|True|False> <to> <von|True|False>",
        ),
        (expand_ordinals, "die 3. kerta", "die <die |3| kerta> kerta"),
        (expand_currency, "mit 1 EUR", "mit <1|mit> <euro>|mit"),
        (expand_currency, "mit €1.50", "mit <1|mit> <euro>|mit <50|mit> <cs>|mit"),
        # The suffix follows the cents, whatever form noun_form() gives them.
        (
            expand_currency,
            "mit 1,50 EUR'sta",
            "mit <1|mit> <euro>|mit <50|mit> <cs>|mit[sta:<c>]",
        ),
        (expand_currency, "mit 2 milj EUR", "mit <2|mit> <milj> <euros>|mit"),
        (expand_currency, "mit 1-2 EUR", "mit <1|mit|True> <to> <2|None> <euros>|None"),
        (expand_units, "mit 1 km", "mit <1|mit> <km>|mit"),
        (expand_units, "mit 1-2 km", "mit <1|mit|True> <to> <2|None> <kms>|None"),
        (expand_percentages(), "mit 1 %", "mit <1|mit> <percent>"),
        (expand_numbers(digit_cutoff=None), "am 3 maja", "am <3||am|maja> maja"),
        (expand_percentages(), "mit 5-10 %", "mit <5> <to> <10> <percent>|mit|True"),
    ],
)
async def test_a_language_is_given_what_surrounds_what_it_says(transform, written, spoken):
    register_language(_Surrounded)
    try:
        assert await transform(written, "*", Language.FI) == spoken
    finally:
        unregister_language(_Surrounded)


class _Priced(English):
    language = Language.FI

    def say_amount(
        self, whole: int, fraction: str, currency: CurrencyName, context: Context
    ) -> str:
        return f"<{context.written}|{context.after}>"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("written", "spoken"),
    [
        ("a $5 bag of coffee", "a <$5|bag> bag of coffee"),
        # "pound" is what is bought, so it is after the amount and not part of it.
        ("a $5 pound of coffee", "a <$5|pound> pound of coffee"),
        ("it costs $5 dollars today", "it costs <$5 dollars|today> today"),
    ],
)
async def test_a_word_kept_after_an_amount_surrounds_it(written, spoken):
    register_language(_Priced)
    try:
        assert await expand_currency(written, "*", Language.FI) == spoken
    finally:
        unregister_language(_Priced)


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


def test_registering_a_language_again_replaces_it():
    class _Override(Spanish):
        percent = "por cien"

    register_language(_Override)
    assert isinstance(spoken_language(Language.ES_MX), _Override)

    # A class that isn't registered any more is not unregistered.
    register_language(Spanish)
    unregister_language(_Override)
    assert type(spoken_language(Language.ES_MX)) is Spanish
