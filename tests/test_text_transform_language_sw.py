#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Swahili: what each transform should say."""

import pytest

from pipecat.transcriptions.language import Language
from pipecat.utils.text.transforms.languages import Swahili, TransformCategory
from tests.text_transform_language_helpers import (
    DEFAULT_FORMATTER,
    FULL_FORMATTER,
    TRANSFORMS,
    case_params,
    categories_with_cases,
)

CASES = {
    "expand_numbers": [
        (Language.SW, "Siku 7", "Siku saba"),
        (Language.SW, "Namba 0 na 10", "Namba sifuri na kumi"),
        (Language.SW, "Namba 21", "Namba ishirini na moja"),
        (Language.SW, "Namba 105", "Namba mia moja na tano"),
        (Language.SW, "Namba 234", "Namba mia mbili na thelathini na nne"),
        (Language.SW, "Namba 1,234", "Namba elfu moja, mia mbili na thelathini na nne"),
        # The comma keeps 21,000 and 20,001 apart.
        (Language.SW, "Namba 21,000", "Namba elfu ishirini na moja"),
        (Language.SW, "Namba 20,001", "Namba elfu ishirini, moja"),
        (Language.SW, "Namba 3,000,000", "Namba milioni tatu"),
        (Language.SW, "Wastani ni 2.05", "Wastani ni mbili nukta sifuri tano"),
        (Language.SW, "Badiliko ni -4", "Badiliko ni kasoro nne"),
        # A number that changes with its noun is left whole: "watu watano".
        (Language.SW, "Watu 5 na vitabu 3", "Watu 5 na vitabu 3"),
        (Language.SW, "Miaka 12 au magari 1,004", "Miaka 12 au magari 1,004"),
        (Language.SW, "Mtu 1 na kitabu 1", "Mtu 1 na kitabu 1"),
        # Six, seven, nine and ten don't change, and neither does any number after these nouns.
        (Language.SW, "Watu 6 na vitabu 10", "Watu sita na vitabu kumi"),
        (Language.SW, "Mara 5, maili 3, siku 1", "Mara tano, maili tatu, siku moja"),
        # "ya 1" may be "ya kwanza"; other ordinals are said as the number.
        (Language.SW, "Siku ya 1 na ya 2", "Siku ya 1 na ya 2"),
        (Language.SW, "Siku ya 3 na ya 10", "Siku ya tatu na ya kumi"),
        (Language.SW, "Umbali ni 1,500 km", "Umbali ni 1,500 km"),
        (Language.SW, "Umbali ni 1,500 mi", "Umbali ni 1,500 mi"),
        (Language.SW, "Uzito ni 1,500 lbs", "Uzito ni 1,500 lbs"),
        (Language.SW, "Toleo 1.2.3", "Toleo 1.2.3"),
        (Language.SW, "Namba ya siri 004512", "Namba ya siri 004512"),
        (Language.SW, "Kurasa 2-3", "Kurasa mbili-tatu"),
        (Language.SW, "Saa 3:00 asubuhi", "Saa 3:00 asubuhi"),
        (Language.SW, "Tarehe 45/13/2026", "Tarehe 45/13/2026"),
    ],
    "expand_numbers(digit_cutoff=2025)": [
        (Language.SW, "Namba 2030", "Namba 2 0 3 0"),
    ],
    "expand_percentages": [
        (Language.SW, "Punguzo la 15%", "Punguzo la asilimia kumi na tano"),
        (Language.SW, "Imepanda 12.5%", "Imepanda asilimia kumi na mbili nukta tano"),
        (Language.SW, "Imeshuka -3%", "Imeshuka kasoro asilimia tatu"),
        (Language.SW, "Kati ya 5-10%", "Kati ya asilimia tano hadi kumi"),
        # The word isn't said twice.
        (Language.SW, "Asilimia 15% ya watu", "asilimia kumi na tano ya watu"),
        (Language.SW, "Ni asilimia 5-10% tu", "Ni asilimia tano hadi kumi tu"),
        (Language.SW, "Ni asilimia -5%", "Ni kasoro asilimia tano"),
        (Language.SW, "Asilimia 5 au 10%", "Asilimia 5 au asilimia kumi"),
    ],
    "expand_percentages(read_trailing_zeros=True)": [
        (Language.SW, "Imepanda 1.10%", "Imepanda asilimia moja nukta moja sifuri"),
    ],
    "expand_currency": [
        (Language.SW_KE, "Lipa KSh 1,500", "Lipa shilingi elfu moja, mia tano"),
        (Language.SW_KE, "Lipa Ksh500 au KES 500", "Lipa shilingi mia tano au shilingi mia tano"),
        (Language.SW_KE, "Lipa Sh. 20.50", "Lipa shilingi ishirini na senti hamsini"),
        (Language.SW_KE, "Lipa 500 KSh", "Lipa shilingi mia tano"),
        (Language.SW_KE, "Lipa KSh 500 shilingi", "Lipa shilingi mia tano"),
        (Language.SW_TZ, "Lipa TSh 2,000", "Lipa shilingi elfu mbili"),
        (Language.SW_UG, "Lipa UGX 2,000", "Lipa shilingi elfu mbili"),
        (Language.SW, "Lipa KSh 5 au TZS 5", "Lipa shilingi tano au shilingi tano"),
        # Another country's shilling keeps the code that tells them apart.
        (Language.SW_KE, "TSh 500 au KSh 500", "TSh 500 au shilingi mia tano"),
        (Language.SW_TZ, "TSh 500 au KSh 500", "shilingi mia tano au KSh 500"),
        (Language.SW_RW, "TSh 500 au KSh 500", "TSh 500 au KSh 500"),
        (Language.SW, "Bei ni $42.50", "Bei ni dola arobaini na mbili na senti hamsini"),
        (Language.SW, "Bei ni US$5 au €1", "Bei ni dola tano au yuro moja"),
        (Language.SW, "Bei ni £3 au ₹4", "Bei ni pauni tatu au rupia nne"),
        (Language.SW, "Mkopo wa KSh 2.5 milioni", "Mkopo wa shilingi milioni mbili nukta tano"),
        (Language.SW, "Mkopo wa $2.5bn", "Mkopo wa dola bilioni mbili nukta tano"),
        (Language.SW, "Bei ni $10-20", "Bei ni dola kumi hadi dola ishirini"),
        (Language.SW, "Bei ni 10-20 KSh", "Bei ni shilingi kumi hadi shilingi ishirini"),
        (Language.SW, "Salio ni -$15", "Salio ni kasoro dola kumi na tano"),
    ],
    "expand_units": [
        (Language.SW, "Umbali ni 5 km", "Umbali ni kilomita tano"),
        (Language.SW, "Uzito ni 2.5kg", "Uzito ni kilogramu mbili nukta tano"),
        (Language.SW, "Umbali ni 5-10 km", "Umbali ni kilomita tano hadi kilomita kumi"),
        (Language.SW, "Upana ni 5m-10m", "Upana ni mita tano hadi mita kumi"),
        (Language.SW, "Mwendo wa 80 km/h", "Mwendo wa kilomita themanini kwa saa"),
        (Language.SW, "Mwendo wa 80kph", "Mwendo wa kilomita themanini kwa saa"),
        # The number goes inside the unit's name, which agrees with one or more.
        (Language.SW, "Eneo la 50 m²", "Eneo la mita hamsini za mraba"),
        (Language.SW, "Eneo la 1 m²", "Eneo la mita moja ya mraba"),
        (Language.SW, "Joto ni 25°C", "Joto ni digrii ishirini na tano Selsiasi"),
        (Language.SW, "Joto ni -3°C", "Joto ni kasoro digrii tatu Selsiasi"),
        (Language.SW, "Geuka 90°", "Geuka digrii tisini"),
        (Language.SW, "Safari ya 1h 30m", "Safari ya saa moja dakika thelathini"),
        (Language.SW, "Umbali wa 200 km", "Umbali wa kilomita mia mbili"),
        (Language.SW, "100 km", "kilomita mia moja"),
        (
            Language.SW,
            "Umbali: 100 km (250 kg)",
            "Umbali: kilomita mia moja (kilogramu mia mbili na hamsini)",
        ),
        # The unit would be said in the middle of the number.
        (Language.SW, "Umbali ni 1,500 km", "Umbali ni 1,500 km"),
        (Language.SW, "Kasi ni 1,500 km/h", "Kasi ni 1,500 km/h"),
        (Language.SW, "Joto ni 1,500°C", "Joto ni 1,500°C"),
        (Language.SW, "Eneo la 1,500 m²", "Eneo la 1,500 m²"),
        (Language.SW, "Muda ni 2:30 min", "Muda ni 2:30 min"),
        (Language.SW, "Umeme wa 5 kWh", "Umeme wa 5 kWh"),
    ],
    "normalize_dates": [
        (Language.SW, "Tarehe 05/10/2023", "Tarehe tano Oktoba elfu mbili, ishirini na tatu"),
        (Language.SW_KE, "Tarehe 2023-05-10", "Tarehe kumi Mei elfu mbili, ishirini na tatu"),
        (Language.SW, "Tarehe 13/13/2023", "Tarehe 13/13/2023"),
    ],
    "expand_abbreviations": [
        (Language.SW, "Bw. Otieno na Bi. Achieng", "Bwana Otieno na Bibi Achieng"),
        (Language.SW, "Dkt. Mwangi, S.L.P. 30", "Daktari Mwangi, Sanduku la Posta 30"),
        (Language.SW, "Chai, maziwa n.k.", "Chai, maziwa na kadhalika"),
        (Language.SW, "Matunda, k.m. maembe", "Matunda, kwa mfano maembe"),
        (Language.SW, "Matunda k.v. maembe", "Matunda kama vile maembe"),
    ],
    "VoiceFormatter": [
        (Language.SW, "**15%** ya $40", "asilimia kumi na tano ya dola arobaini"),
    ],
}

# Sentences a bot commonly says: as written, by default, and with every option on.
EVERYDAY = [
    (
        "Jumla ni KSh 1,250.50, lipa kabla ya 05/10/2025.",
        "Jumla ni shilingi elfu moja, mia mbili na hamsini na senti hamsini, "
        "lipa kabla ya tano Oktoba elfu mbili, ishirini na tano.",
        "Jumla ni shilingi elfu moja, mia mbili na hamsini na senti hamsini, "
        "lipa kabla ya tano Oktoba elfu mbili, ishirini na tano.",
    ),
    (
        "Mpango ni KSh 500-1,000 kwa siku 30.",
        "Mpango ni shilingi mia tano hadi shilingi elfu moja kwa siku 30.",
        "Mpango ni shilingi mia tano hadi shilingi elfu moja kwa siku thelathini.",
    ),
    (
        "Utaokoa 15-20% wiki hii.",
        "Utaokoa asilimia kumi na tano hadi ishirini wiki hii.",
        "Utaokoa asilimia kumi na tano hadi ishirini wiki hii.",
    ),
    (
        "1. Chai: KSh 50\n2. Kahawa: KSh 100",
        "1. Chai: shilingi hamsini\n2. Kahawa: shilingi mia moja",
        "moja. Chai: shilingi hamsini\nmbili. Kahawa: shilingi mia moja",
    ),
    (
        "Miadi yako ni saa 3:00 asubuhi.",
        "Miadi yako ni saa 3:00 asubuhi.",
        "Miadi yako ni saa 3:00 asubuhi.",
    ),
    (
        "Tuna watu 5 na magari 10.",
        "Tuna watu 5 na magari 10.",
        "Tuna watu 5 na magari kumi.",
    ),
    ("Namba yako ni 004512.", "Namba yako ni 004512.", "Namba yako ni 004512."),
]


@pytest.mark.asyncio
@pytest.mark.parametrize(("transform", "language", "written", "spoken"), case_params(CASES))
async def test_case(transform, language, written, spoken):
    assert await TRANSFORMS[transform](written, "*", language) == spoken


@pytest.mark.asyncio
@pytest.mark.parametrize(("written", "by_default", "in_full"), EVERYDAY)
async def test_everyday_sentence(written, by_default, in_full):
    assert await DEFAULT_FORMATTER(written, "*", Language.SW_KE) == by_default
    assert await FULL_FORMATTER(written, "*", Language.SW_KE) == in_full


def test_every_category_swahili_writes_has_cases():
    assert Swahili.categories <= categories_with_cases(CASES)


def test_times_are_left_to_the_tts_service():
    assert TransformCategory.TIMES not in Swahili.categories
