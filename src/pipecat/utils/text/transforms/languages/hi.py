#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Hindi number, percentage and rupee formatting for speech."""

from pipecat.transcriptions.language import Language
from pipecat.utils.text.transforms.languages.base import (
    Currency,
    CurrencyName,
    Noun,
    SpokenLanguage,
    TransformCategory,
)

# Standard Hindi cardinal vocabulary is irregular below 100. Spellings checked
# against Unicode CLDR's Hindi spellout rules (common/rbnf/hi.xml).
# Source: https://github.com/unicode-org/cldr/blob/main/common/rbnf/hi.xml
# Unicode CLDR data attribution (applies to the spellings checked against CLDR):
# UNICODE LICENSE V3
#
# COPYRIGHT AND PERMISSION NOTICE
#
# Copyright © 2001–2026 Unicode, Inc.
#
# NOTICE TO USER: Carefully read the following legal agreement. BY
# DOWNLOADING, INSTALLING, COPYING OR OTHERWISE USING DATA FILES, AND/OR
# SOFTWARE, YOU UNEQUIVOCALLY ACCEPT, AND AGREE TO BE BOUND BY, ALL OF THE
# TERMS AND CONDITIONS OF THIS AGREEMENT. IF YOU DO NOT AGREE, DO NOT
# DOWNLOAD, INSTALL, COPY, DISTRIBUTE OR USE THE DATA FILES OR SOFTWARE.
#
# Permission is hereby granted, free of charge, to any person obtaining a
# copy of data files and any associated documentation (the "Data Files") or
# software and any associated documentation (the "Software") to deal in the
# Data Files or Software without restriction, including without limitation
# the rights to use, copy, modify, merge, publish, distribute, and/or sell
# copies of the Data Files or Software, and to permit persons to whom the
# Data Files or Software are furnished to do so, provided that either (a)
# this copyright and permission notice appear with all copies of the Data
# Files or Software, or (b) this copyright and permission notice appear in
# associated Documentation.
#
# THE DATA FILES AND SOFTWARE ARE PROVIDED "AS IS", WITHOUT WARRANTY OF ANY
# KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
# MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT OF
# THIRD PARTY RIGHTS.
#
# IN NO EVENT SHALL THE COPYRIGHT HOLDER OR HOLDERS INCLUDED IN THIS NOTICE
# BE LIABLE FOR ANY CLAIM, OR ANY SPECIAL INDIRECT OR CONSEQUENTIAL DAMAGES,
# OR ANY DAMAGES WHATSOEVER RESULTING FROM LOSS OF USE, DATA OR PROFITS,
# WHETHER IN AN ACTION OF CONTRACT, NEGLIGENCE OR OTHER TORTIOUS ACTION,
# ARISING OUT OF OR IN CONNECTION WITH THE USE OR PERFORMANCE OF THE DATA
# FILES OR SOFTWARE.
#
# Except as contained in this notice, the name of a copyright holder shall
# not be used in advertising or otherwise to promote the sale, use or other
# dealings in these Data Files or Software without prior written
# authorization of the copyright holder.
#
# SPDX-License-Identifier: Unicode-3.0
#
_BELOW_HUNDRED = (
    "शून्य एक दो तीन चार पाँच छह सात आठ नौ "
    "दस ग्यारह बारह तेरह चौदह पन्द्रह सोलह सत्रह अठारह उन्नीस "
    "बीस इक्कीस बाईस तेईस चौबीस पच्चीस छब्बीस सत्ताईस अट्ठाईस उनतीस "
    "तीस इकतीस बत्तीस तैंतीस चौंतीस पैंतीस छत्तीस सैंतीस अड़तीस उनतालीस "
    "चालीस इकतालीस बयालीस तैंतालीस चौवालीस पैंतालीस छियालीस सैंतालीस अड़तालीस उनचास "
    "पचास इक्यावन बावन तिरेपन चौवन पचपन छप्पन सत्तावन अट्ठावन उनसठ "
    "साठ इकसठ बासठ तिरेसठ चौंसठ पैंसठ छियासठ सड़सठ अड़सठ उनहत्तर "
    "सत्तर इकहत्तर बहत्तर तिहत्तर चौहत्तर पचहत्तर छिहत्तर सतहत्तर अठहत्तर उनासी "
    "अस्सी इक्यासी बयासी तिरासी चौरासी पचासी छियासी सत्तासी अट्ठासी नवासी "
    "नब्बे इक्यानबे बानबे तिरानबे चौरानबे पंचानबे छियानबे सत्तानबे अट्ठानबे निन्यानबे"
).split()

_SCALES = (
    (10**11, "खरब"),
    (10**9, "अरब"),
    (10**7, "करोड़"),
    (10**5, "लाख"),
    (10**3, "हज़ार"),
    (100, "सौ"),
)


class Hindi(SpokenLanguage):
    """Hindi, with Indian lakh/crore grouping and rupee amounts."""

    language = Language.HI
    categories = frozenset(
        {TransformCategory.NUMBERS, TransformCategory.PERCENTAGES, TransformCategory.CURRENCY}
    )

    decimal = "."
    group = ","
    lakh_grouping = True
    point = "दशमलव"
    minus = "माइनस"
    to = "से"
    percent = "प्रतिशत"

    currency_codes = {"INR": Currency.RUPEE, "Rs": Currency.RUPEE}
    currency_names = {Currency.RUPEE: CurrencyName(Noun("रुपया", "रुपये"), Noun("पैसा", "पैसे"))}
    cents_joiner = "और"
    scale_words = {
        "lakh": "लाख",
        "lakhs": "लाख",
        "crore": "करोड़",
        "crores": "करोड़",
        "लाख": "लाख",
        "करोड़": "करोड़",
    }

    def cardinal(self, n: int) -> str:
        """Spell a nonnegative whole number using Indian scales.

        Args:
            n: The number, zero or more.

        Returns:
            The number in Hindi words.
        """
        if n < 100:
            return _BELOW_HUNDRED[n]
        for divisor, name in _SCALES:
            if n >= divisor:
                quotient, remainder = divmod(n, divisor)
                return f"{self.cardinal(quotient)} {name}" + (
                    f" {self.cardinal(remainder)}" if remainder else ""
                )
        raise AssertionError("Unreachable cardinal scale")
