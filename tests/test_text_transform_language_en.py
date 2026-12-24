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
from tests.text_transform_language_helpers import (
    DEFAULT_FORMATTER,
    FULL_FORMATTER,
    TRANSFORMS,
    Gap,
    Readings,
    case_params,
    categories_with_cases,
    reading_params,
)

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
        (Language.EN, "Update to version 2.10", "Update to version 2.10"),
        (Language.EN, "I have 5 100 things", "I have 5 100 things"),
        # A year can't start a number grouped with spaces.
        (
            Language.EN,
            "In 2023 150 people joined",
            "In two thousand and twenty-three one hundred and fifty people joined",
        ),
        (Language.EN, "It takes 2-3 days", "It takes two-three days"),
        # A code or a date that isn't one is left whole.
        (Language.EN, "Room 007, code 004512", "Room 007, code 004512"),
        (Language.EN, "Got 0 of 10, 0.5 left", "Got zero of ten, zero point five left"),
        (Language.EN, "Due 13/45/2026", "Due 13/45/2026"),
        (Language.EN, "I have 3. then 4", "I have three. then four"),
    ],
    "expand_numbers(digit_cutoff=2025)": [
        (Language.EN, "Code 2030", "Code 2 0 3 0"),
        (Language.EN, "Code 004512", "Code 0 0 4 5 1 2"),
    ],
    "expand_percentages": [
        (Language.EN, "Up 12.5%", "Up twelve point five percent"),
        (Language.EN, "Down -3%", "Down minus three percent"),
        (Language.EN, "Up 12,5%", "Up 12,5%"),
        (Language.EN, "In 2023 100% renewed", "In 2023 one hundred percent renewed"),
        (Language.EN, "Up 10 000%", "Up 10 000%"),
    ],
    "expand_percentages(read_trailing_zeros=True)": [
        (Language.EN, "Up 1.10%", "Up one point one zero percent"),
    ],
    "expand_currency": [
        (Language.EN, "Pay $10 000 now", "Pay $10 000 now"),
        (Language.EN, "It costs $42.50", "It costs forty-two dollars and fifty cents"),
        (Language.EN, "It raised $2.5bn", "It raised two point five billion dollars"),
        (Language.EN, "Only ₹5 lakhs", "Only five lakh rupees"),
        (Language.EN, "From $10-20", "From ten dollars to twenty dollars"),
        # The currency's name after the amount isn't said twice.
        (Language.EN, "It costs $5 dollars", "It costs five dollars"),
        (Language.EN, "It raised $5 million dollars", "It raised five million dollars"),
        (Language.EN, "It costs $1.50 dollars", "It costs one dollar and fifty cents"),
        (Language.EN, "Only £1 pound", "Only one pound"),
        (Language.EN, "From $10-20 dollars", "From ten dollars to twenty dollars"),
        # Another noun is kept.
        (Language.EN, "A $5 pound of coffee", "A five dollars pound of coffee"),
        (Language.EN, "Send €5 dollars", "Send five euros dollars"),
    ],
    "expand_units": [
        (Language.EN, "It has 5m users", "It has 5m users"),
        (Language.EN, "It is 5m-10m wide", "It is 5 meters to 10 meters wide"),
        (Language.EN, "Rolling out 5g networks", "Rolling out 5g networks"),
        (Language.EN, "Add 2g of salt", "Add 2 grams of salt"),
        (Language.EN, "In 5 m or 5 V", "In 5 m or 5 V"),
        (Language.EN, "Only 1km left", "Only 1 kilometer left"),
        (Language.EN, "It's 1,001 ft or 2,001 km", "It's 1,001 feet or 2,001 kilometers"),
        (Language.EN, "Up to 1,001 km/h", "Up to 1,001 kilometers per hour"),
        (Language.EN, "At 2,001°C", "At 2,001 degrees Celsius"),
        (Language.EN, "Within +/-1 km", "Within +/-1 kilometer"),
        (Language.EN, "Run 5km at 100kph", "Run 5 kilometers at 100 kilometers per hour"),
        (Language.EN, "It's 25°C", "It's 25 degrees Celsius"),
    ],
    "email_to_speech": [
        (Language.EN, "Write to ana@example.com", "Write to ana at example dot com"),
    ],
    "normalize_dates": [
        (Language.EN_US, "Due 05/10/2023", "Due May 10th, twenty twenty-three"),
        (Language.EN_GB, "Due 05/10/2023", "Due October 5th, twenty twenty-three"),
        (Language.EN_IN, "Due 05/10/2023", "Due October 5th, twenty twenty-three"),
        (Language.EN, "On 05/10/2023", "On May 10th, twenty twenty-three"),
        (Language.EN, "On 2023-05-10", "On May 10th, twenty twenty-three"),
    ],
    "normalize_times": [
        (Language.EN, "The call is at 9:05", "The call is at nine oh five"),
        (Language.EN, "Open 9:00 to 14:30", "Open nine o'clock to fourteen thirty"),
        (Language.EN, "Lands at 14:00", "Lands at fourteen hundred"),
        # Not "nine o'clock am".
        (Language.EN, "Open 9:00 am to 5:00 PM", "Open 9:00 am to 5:00 PM"),
        (Language.EN, "Call at 9:00 a.m.", "Call at 9:00 a.m."),
        (Language.EN, "Open 9:00-5:00 pm", "Open 9:00-5:00 pm"),
        (Language.EN, "Call at 9:30 am", "Call at nine thirty am"),
        (Language.EN, "At 9:00 a man called", "At nine o'clock a man called"),
        (Language.EN, "Mixed 3:1 and 25:00", "Mixed 3:1 and 25:00"),
        (Language.EN, "A 16:10 aspect ratio", "A 16:10 aspect ratio"),
        # Without a cue it may not be a time.
        (Language.EN, "Read John 3:16", "Read John 3:16"),
        (Language.EN, "He ran it in 9:58", "He ran it in 9:58"),
        (Language.EN, "It takes about 1:30 hours", "It takes about 1:30 hours"),
        (Language.EN, "Doors open 7:30 pm", "Doors open seven thirty pm"),
        (Language.EN, "Open 9:00-17:30", "Open nine o'clock to seventeen thirty"),
    ],
    "expand_ordinals": [
        (Language.EN, "She finished 3rd", "She finished third"),
        (Language.EN, "The 21st century", "The twenty-first century"),
        (Language.EN, "Room 3rds", "Room 3rds"),
    ],
    "VoiceFormatter": [
        (Language.EN, "**15%** of $40", "fifteen percent of forty dollars"),
    ],
    "VoiceFormatter(all)": [
        (Language.EN, "The 2nd call is at 9:05", "The second call is at nine oh five"),
    ],
}

# Sentences a bot commonly says: as written, by default, and with every option on.
EVERYDAY = [
    (
        "Your total is $42.50, due on 05/10/2025.",
        "Your total is forty-two dollars and fifty cents, due on May 10th, twenty twenty-five.",
        "Your total is forty-two dollars and fifty cents, due on May tenth, twenty twenty-five.",
    ),
    (
        "The plan costs $20-30 a month.",
        "The plan costs twenty dollars to thirty dollars a month.",
        "The plan costs twenty dollars to thirty dollars a month.",
    ),
    (
        "It's $10 for 3 months.",
        "It's ten dollars for 3 months.",
        "It's ten dollars for three months.",
    ),
    (
        "1. Coffee: $2\n2. Tea: $3\n3. Juice: $4",
        "1. Coffee: two dollars\n2. Tea: three dollars\n3. Juice: four dollars",
        "one. Coffee: two dollars\ntwo. Tea: three dollars\nthree. Juice: four dollars",
    ),
    ("The room is 5m wide.", "The room is 5 meters wide.", "The room is five meters wide."),
    (
        "Keep 2m apart from others.",
        "Keep 2 meters apart from others.",
        "Keep two meters apart from others.",
    ),
    (
        "The pool is 5m-10m.",
        "The pool is 5 meters to 10 meters.",
        "The pool is five meters to ten meters.",
    ),
    ("Add 5g of salt.", "Add 5 grams of salt.", "Add five grams of salt."),
    (
        "We have 5m users on 5g networks.",
        "We have 5m users on 5g networks.",
        "We have 5m users on 5g networks.",
    ),
    (
        "It's between 20-25°C today.",
        "It's between 20 to 25 degrees Celsius today.",
        "It's between twenty to twenty-five degrees Celsius today.",
    ),
    (
        "Your balance is -$15.20.",
        "Your balance is minus fifteen dollars and twenty cents.",
        "Your balance is minus fifteen dollars and twenty cents.",
    ),
    ("Delivery takes 2-3 days.", "Delivery takes 2-3 days.", "Delivery takes two-three days."),
    (
        "You save 15-20% this week.",
        "You save 15 to twenty percent this week.",
        "You save fifteen to twenty percent this week.",
    ),
    (
        "Your appointment is at 9:30 on 2025-03-14.",
        "Your appointment is at 9:30 on March 14th, twenty twenty-five.",
        "Your appointment is at nine thirty on March fourteenth, twenty twenty-five.",
    ),
    ("Your code is 004512.", "Your code is 004512.", "Your code is 004512."),
    (
        "Call 415-555-0132.",
        "Call 4 1 5 5 5 5 0 1 3 2.",
        "Call four one five five five five zero one three two.",
    ),
    (
        "The 25 MB file is the 3rd one.",
        "The 25 megabytes file is the 3rd one.",
        "The twenty-five megabytes file is the third one.",
    ),
]


# What English does in each situation text is easy to misread in, with every option on.
READINGS: Readings = {
    "one before a noun": [
        (Language.EN, "You have 1 message.", "You have one message."),
        (Language.EN, "You have 1 new message.", "You have one new message."),
    ],
    "number ends a sentence": [
        (Language.EN, "I ordered 3. Is that right?", "I ordered three. Is that right?"),
    ],
    "opening hours": [
        Gap(
            Language.EN,
            "We're open 8-10 am.",
            "We're open eight to ten am.",
            "A range of plain numbers is read only before a counted noun",
        ),
        Gap(
            Language.EN,
            "We're open 9-17.",
            "We're open nine to seventeen.",
            "A range of plain numbers is read only before a counted noun",
        ),
    ],
    "counted range": [
        Gap(
            Language.EN,
            "Delivery takes 2-3 days.",
            "Delivery takes two to three days.",
            "English lists no nouns a range of plain numbers counts",
        ),
    ],
    "phone number": [
        (
            Language.EN,
            "Call +1 415-555-0132.",
            "Call one four one five five five five zero one three two.",
        ),
    ],
    "day and month name": [
        (Language.EN, "It's on May 10th.", "It's on May tenth."),
        Gap(
            Language.EN,
            "It's on May 10.",
            "It's on May tenth.",
            "English reads the day as a quantity",
        ),
    ],
    "year": [
        Gap(
            Language.EN,
            "It opened in 1985.",
            "It opened in nineteen eighty-five.",
            "expand_numbers reads a year up to its cutoff as a quantity",
        ),
        (Language.EN, "It opened in 2019.", "It opened in two thousand and nineteen."),
    ],
    "grouped number": [
        (
            Language.EN,
            "It seats 1,234 people.",
            "It seats one thousand, two hundred and thirty-four people.",
        ),
        (Language.EN_IN, "It has 1,00,000 users.", "It has one hundred thousand users."),
    ],
    "one percent": [
        (Language.EN, "There is a 1% fee.", "There is a one percent fee."),
    ],
    "percent range": [
        (Language.EN, "Save 5-10% today.", "Save five to ten percent today."),
    ],
    "one of a currency": [
        (Language.EN, "It costs $1.", "It costs one dollar."),
        (Language.EN, "Yours for $1.", "Yours for one dollar."),
    ],
    "local currency": [
        (Language.EN_US, "It costs $12.50.", "It costs twelve dollars and fifty cents."),
        (Language.EN_GB, "It costs £12.50.", "It costs twelve pounds and fifty pence."),
        (Language.EN_IN, "It costs Rs 500.", "It costs five hundred rupees."),
    ],
    "large amount": [
        (Language.EN, "It raised $2.5 million.", "It raised two point five million dollars."),
        (Language.EN, "It raised $2.5bn.", "It raised two point five billion dollars."),
        (Language.EN, "It costs $20k.", "It costs twenty thousand dollars."),
    ],
    "one of a unit": [
        (Language.EN, "After 1 km, turn right.", "After one kilometer, turn right."),
    ],
    "decimal unit": [
        (Language.EN, "It's 2.5 km away.", "It's two point five kilometers away."),
    ],
    "unit range": [
        (Language.EN, "It's 1-2 km away.", "It's one to two kilometers away."),
    ],
    "date in a sentence": [
        (
            Language.EN_US,
            "It's due on 05/10/2025.",
            "It's due on May tenth, twenty twenty-five.",
        ),
    ],
    "date without a year": [
        Gap(
            Language.EN_US,
            "It's due on 05/10.",
            "It's due on 05/10.",
            'expand_numbers reads half of it ("05/ten")',
        ),
    ],
    "time in a sentence": [
        (Language.EN, "The call is at 9:05 am.", "The call is at nine oh five am."),
        Gap(
            Language.EN,
            "The call is at 9:00 am.",
            "The call is at nine am.",
            "English doesn't read am and pm as part of a time (\"nine o'clock am\")",
        ),
    ],
    "ordinal in a sentence": [
        (Language.EN, "On the 3rd day.", "On the third day."),
        (Language.EN, "The 3rd big door.", "The third big door."),
    ],
    "ordinal mark ends a sentence": [
        (Language.EN, "I came 3rd. Can you check?", "I came third. Can you check?"),
    ],
}


@pytest.mark.asyncio
@pytest.mark.parametrize(("transform", "language", "written", "spoken"), case_params(CASES))
async def test_case(transform, language, written, spoken):
    assert await TRANSFORMS[transform](written, "*", language) == spoken


@pytest.mark.asyncio
@pytest.mark.parametrize(("written", "by_default", "in_full"), EVERYDAY)
async def test_everyday_sentence(written, by_default, in_full):
    assert await DEFAULT_FORMATTER(written, "*", Language.EN) == by_default
    assert await FULL_FORMATTER(written, "*", Language.EN) == in_full


@pytest.mark.asyncio
@pytest.mark.parametrize(("language", "written", "spoken"), reading_params(READINGS))
async def test_reading(language, written, spoken):
    assert await FULL_FORMATTER(written, "*", language) == spoken


def test_every_category_english_writes_has_cases():
    assert English.categories <= categories_with_cases(CASES)
