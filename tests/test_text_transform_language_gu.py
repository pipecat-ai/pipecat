#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Gujarati: what each transform should say."""

import pytest

from pipecat.transcriptions.language import Language
from pipecat.utils.text.transforms.languages import Gujarati
from tests.text_transform_language_helpers import (
    DEFAULT_FORMATTER,
    FULL_FORMATTER,
    TRANSFORMS,
    case_params,
    categories_with_cases,
)

GU, GU_IN = Language.GU, Language.GU_IN

CASES = {
    "expand_numbers": [
        (GU, "0, 7, 42, 99", "શૂન્ય, સાત, બેંતાલીસ, નવ્વાણું"),
        (GU, "100, 101, 200, 250", "સો, એક સો એક, બસો, બસો પચાસ"),
        (GU, "1,200", "એક હજાર બસો"),
        (GU_IN, "1,25,000 લોકો", "એક લાખ પચ્ચીસ હજાર લોકો"),
        # The same number, grouped in thousands.
        (GU_IN, "125,000 લોકો", "એક લાખ પચ્ચીસ હજાર લોકો"),
        (
            GU,
            "12,34,56,789",
            "બાર કરોડ ચોત્રીસ લાખ છપ્પન હજાર સાત સો નેવ્યાસી",
        ),
        (GU, "1,00,00,00,000", "સો કરોડ"),
        (GU, "૧,૨૫,૦૦૦ લોકો", "એક લાખ પચ્ચીસ હજાર લોકો"),
        (GU, "2.05 અને .5", "બે પોઇન્ટ શૂન્ય પાંચ અને શૂન્ય પોઇન્ટ પાંચ"),
        (GU, "-5", "માઇનસ પાંચ"),
        # An ending joined to the number.
        (GU, "10,000થી ઓછા", "10,000થી ઓછા"),
        (GU, "5મી તારીખ", "5મી તારીખ"),
        (GU, "કોડ 004512, 1.2.3", "કોડ 004512, 1.2.3"),
    ],
    "expand_percentages": [
        (GU_IN, "12.5% વ્યાજ", "બાર પોઇન્ટ પાંચ ટકા વ્યાજ"),
        (GU, "-5%", "માઇનસ પાંચ ટકા"),
        (GU, "૧૨%", "બાર ટકા"),
        (GU, "5%-10%", "પાંચ ટકા થી દસ ટકા"),
        # An ending joins the word it is said after.
        (GU, "12%નો વધારો", "બાર ટકાનો વધારો"),
        (GU, "12,5%", "12,5%"),
    ],
    "expand_currency": [
        (GU_IN, "₹1,25,000", "એક લાખ પચ્ચીસ હજાર રૂપિયા"),
        (GU, "₹42.50", "બેંતાલીસ રૂપિયા અને પચાસ પૈસા"),
        (GU, "₹1, ₹1.01", "એક રૂપિયો, એક રૂપિયો અને એક પૈસો"),
        (GU, "રૂ. 500, Rs. 500, INR 500", "પાંચ સો રૂપિયા, પાંચ સો રૂપિયા, પાંચ સો રૂપિયા"),
        (GU, "₹1.5 કરોડ", "દોઢ કરોડ રૂપિયા"),
        (GU, "₹2.5 કરોડ", "બે પોઇન્ટ પાંચ કરોડ રૂપિયા"),
        (GU, "₹2-5 લાખ", "બે લાખ રૂપિયા થી પાંચ લાખ રૂપિયા"),
        (GU, "₹500 રૂપિયા", "પાંચ સો રૂપિયા"),
        (GU, "-₹500", "માઇનસ પાંચ સો રૂપિયા"),
        (GU, "$5, €5, £5, ¥5", "પાંચ ડોલર, પાંચ યુરો, પાંચ પાઉન્ડ, પાંચ યેન"),
        (GU, "₹500 લાગશે", "પાંચ સો રૂપિયા લાગશે"),
        # "₹5" and "₹10" aren't the amounts here.
        (GU, "₹5 લાખથી વધુ", "₹5 લાખથી વધુ"),
        (GU, "₹5 લાખ કરોડનું", "₹5 લાખ કરોડનું"),
        (GU, "₹10,000થી ઓછું", "₹10,000થી ઓછું"),
        # "દારૂ" ends in "રૂ".
        (GU, "દારૂ 500", "દારૂ 500"),
    ],
    "expand_units": [
        (GU, "5 km, 2 GB", "5 કિલોમીટર, 2 ગીગાબાઇટ"),
        (GU, "250 g ખાંડ, 5 m કાપડ", "250 ગ્રામ ખાંડ, 5 મીટર કાપડ"),
        (GU, "60 km/h", "60 કિલોમીટર પ્રતિ કલાક"),
        (GU, "20-25°C", "20 થી 25 ડિગ્રી સેલ્સિયસ"),
        (GU, "1h 30m", "1 કલાક 30 મિનિટ"),
    ],
}

# Sentences a bot commonly says: as written, by default, and with every option on.
EVERYDAY = [
    (
        "તમારું બિલ ₹1,250.50 છે.",
        "તમારું બિલ એક હજાર બસો પચાસ રૂપિયા અને પચાસ પૈસા છે.",
        "તમારું બિલ એક હજાર બસો પચાસ રૂપિયા અને પચાસ પૈસા છે.",
    ),
    (
        "તમને 10% છૂટ મળશે.",
        "તમને દસ ટકા છૂટ મળશે.",
        "તમને દસ ટકા છૂટ મળશે.",
    ),
    (
        "દુકાન 3 km દૂર છે.",
        "દુકાન 3 કિલોમીટર દૂર છે.",
        "દુકાન ત્રણ કિલોમીટર દૂર છે.",
    ),
    # Times and dates aren't written yet.
    (
        "09:30 વાગ્યે, 05/10/2025",
        "09:30 વાગ્યે, 05/10/2025",
        "09:30 વાગ્યે, 05/10/2025",
    ),
]


@pytest.mark.asyncio
@pytest.mark.parametrize(("transform", "language", "written", "spoken"), case_params(CASES))
async def test_case(transform, language, written, spoken):
    assert await TRANSFORMS[transform](written, "*", language) == spoken


@pytest.mark.asyncio
@pytest.mark.parametrize(("written", "by_default", "in_full"), EVERYDAY)
async def test_everyday_sentence(written, by_default, in_full):
    assert await DEFAULT_FORMATTER(written, "*", GU_IN) == by_default
    assert await FULL_FORMATTER(written, "*", GU_IN) == in_full


def test_every_number_below_ten_thousand_is_said_differently():
    gujarati = Gujarati(GU)

    assert len({gujarati.cardinal(n) for n in range(10_000)}) == 10_000


def test_every_category_gujarati_writes_has_cases():
    assert Gujarati.categories <= categories_with_cases(CASES)


@pytest.mark.asyncio
@pytest.mark.parametrize("written", ["₹2 લાખે", "₹10-20 લાખથી", "₹5 લાખથી વધુ"])
async def test_preserve_uncertain_scale_suffix(written):
    assert await FULL_FORMATTER(written, "*", GU_IN) == written


@pytest.mark.asyncio
@pytest.mark.parametrize("price", ["₹2 લાખે", "₹10-20 લાખથી", "₹૧૦–૨૦ લાખથી"])
async def test_expand_other_prices_around_uncertain_price(price):
    text = f"₹5, {price}, ₹5"
    assert await FULL_FORMATTER(text, "*", GU_IN) == f"પાંચ રૂપિયા, {price}, પાંચ રૂપિયા"
