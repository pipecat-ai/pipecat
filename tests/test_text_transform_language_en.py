#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""English: what each transform should say.

``tests/test_voice_formatting.py`` covers English in depth; these cases are the
template for another language's test file.
"""

import pytest

from pipecat.transcriptions.language import Language
from pipecat.utils.text.transforms.languages import English
from tests.text_transform_language_helpers import TRANSFORMS, case_params, categories_with_cases

CASES = {
    "expand_numbers": [
        (Language.EN, "I have 42 apples", "I have forty-two apples"),
        (
            Language.EN,
            "It's 1,234.5 km",
            "It's one thousand, two hundred and thirty-four point five km",
        ),
        (Language.EN_IN, "About 1,00,000 people", "About one hundred thousand people"),
        (Language.EN, "Version 1.2.3", "Version 1.2.3"),
    ],
    "expand_numbers(digit_cutoff=2025)": [
        (Language.EN, "Code 2030", "Code 2 0 3 0"),
    ],
    "expand_percentages": [
        (Language.EN, "Up 12.5%", "Up twelve point five percent"),
        (Language.EN, "Down -3%", "Down minus three percent"),
        (Language.EN, "Up 12,5%", "Up 12,5%"),
    ],
    "expand_percentages(read_trailing_zeros=True)": [
        (Language.EN, "Up 1.10%", "Up one point one zero percent"),
    ],
    "expand_currency": [
        (Language.EN, "It costs $42.50", "It costs forty-two dollars and fifty cents"),
        (Language.EN, "It raised $2.5bn", "It raised two point five billion dollars"),
        (Language.EN, "Only ₹5 lakhs", "Only five lakh rupees"),
        (Language.EN, "From $10-20", "From ten dollars to twenty dollars"),
    ],
    "expand_units": [
        (Language.EN, "Only 1km left", "Only 1 kilometer left"),
        (Language.EN, "Run 5km at 100kph", "Run 5 kilometers at 100 kilometers per hour"),
        (Language.EN, "It's 25°C", "It's 25 degrees Celsius"),
    ],
    "email_to_speech": [
        (Language.EN, "Write to ana@example.com", "Write to ana at example dot com"),
    ],
    "normalize_dates": [
        (Language.EN, "On 05/10/2023", "On May 10th, twenty twenty-three"),
        (Language.EN, "On 2023-05-10", "On May 10th, twenty twenty-three"),
    ],
    "VoiceFormatter": [
        (Language.EN, "**15%** of $40", "fifteen percent of forty dollars"),
    ],
}


@pytest.mark.asyncio
@pytest.mark.parametrize(("transform", "language", "written", "spoken"), case_params(CASES))
async def test_case(transform, language, written, spoken):
    assert await TRANSFORMS[transform](written, "*", language) == spoken


def test_every_category_english_writes_has_cases():
    assert English.categories <= categories_with_cases(CASES)
