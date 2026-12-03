#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Shared handling of a decimal written without its leading zero for the number-like transforms."""

import re


def missing_zero(amount_end: str) -> re.Pattern[str]:
    """Build a pattern for the missing leading zero of a decimal such as ".5".

    Substituting ``"0"`` at each match writes the decimal in full (``"0.5"``), so
    a transform reads it like any other. The dot must not follow a word
    character or another dot, so the end of a dotted sequence ("1.2.3", "v1.5")
    or an ellipsis ("...5") is not a decimal.

    Args:
        amount_end: Regex fragment for what must follow the decimal's digits.

    Returns:
        A compiled pattern matching the empty position in front of the dot.
    """
    return re.compile(rf"(?<![\w.])(?=\.\d+{amount_end})")
