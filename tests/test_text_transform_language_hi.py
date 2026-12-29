#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Hindi number, percentage and rupee readings."""

import pytest

from pipecat.transcriptions.language import Language
from pipecat.utils.text.transforms.languages import Hindi
from tests.text_transform_language_helpers import (
    DEFAULT_FORMATTER,
    TRANSFORMS,
    case_params,
    categories_with_cases,
)

HI = Language.HI
HI_IN = Language.HI_IN

CASES = {
    "expand_numbers": [
        (HI, "कल 42 कॉल आए", "कल बयालीस कॉल आए"),
        (HI_IN, "1,25,000", "एक लाख पच्चीस हज़ार"),
        (HI_IN, "12,50,000", "बारह लाख पचास हज़ार"),
        (HI_IN, "1,250,000", "बारह लाख पचास हज़ार"),
        (HI_IN, "1,23,45,678", "एक करोड़ तेईस लाख पैंतालीस हज़ार छह सौ अठहत्तर"),
        (HI, "12.05", "बारह दशमलव शून्य पाँच"),
        (HI_IN, "१२.५", "बारह दशमलव पाँच"),
        (HI, "-5", "माइनस पाँच"),
        (HI, "0", "शून्य"),
        (HI, "004512", "004512"),
        (HI, "05/10/2026", "05/10/2026"),
        (HI, "1.2.3", "1.2.3"),
    ],
    "expand_percentages": [
        (HI, "12.5%", "बारह दशमलव पाँच प्रतिशत"),
        (HI, "-5%", "माइनस पाँच प्रतिशत"),
        (HI_IN, "१०%", "दस प्रतिशत"),
    ],
    "expand_currency": [
        (HI, "₹1", "एक रुपया"),
        (HI, "₹2", "दो रुपये"),
        (HI, "₹42", "बयालीस रुपये"),
        (HI, "₹42.5", "बयालीस रुपये और पचास पैसे"),
        (HI, "₹42.50", "बयालीस रुपये और पचास पैसे"),
        (HI_IN, "₹1,25,000", "एक लाख पच्चीस हज़ार रुपये"),
        (HI_IN, "INR 500", "पाँच सौ रुपये"),
        (HI_IN, "Rs. 5", "पाँच रुपये"),
        (HI_IN, "₹5 लाख", "पाँच लाख रुपये"),
    ],
    "VoiceFormatter": [
        (HI_IN, "आपका बिल ₹1,25,000 है।", "आपका बिल एक लाख पच्चीस हज़ार रुपये है।"),
        (HI, "छूट 12.5% है।", "छूट बारह दशमलव पाँच प्रतिशत है।"),
    ],
}


@pytest.mark.asyncio
@pytest.mark.parametrize(("transform", "language", "written", "spoken"), case_params(CASES))
async def test_case(transform, language, written, spoken):
    assert await TRANSFORMS[transform](written, "*", language) == spoken


@pytest.mark.asyncio
async def test_unsupported_date_is_not_changed():
    assert await DEFAULT_FORMATTER("आपकी तारीख 25/12/2026 है।", "*", HI_IN) == (
        "आपकी तारीख 25/12/2026 है।"
    )


def test_every_category_hindi_writes_has_cases():
    assert Hindi.categories <= categories_with_cases(CASES)
