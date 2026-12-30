#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Shared pieces of the tests for each language the text transforms write.

Each language has its own test file, ``test_text_transform_language_<code>.py``,
with a ``CASES`` dict mapping a transform's name in :data:`TRANSFORMS` to its cases,
``(language, written, spoken)``. Its ``EVERYDAY`` list holds sentences a bot commonly says,
``(written, spoken by default, spoken with every option on)``, so a change made for one
way of writing shows what it does to the others.
"""

import pytest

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
    normalize_dates,
    normalize_times,
)
from pipecat.utils.text.transforms.languages import TransformCategory

Cases = dict[str, list[tuple[Language, str, str]]]

TRANSFORMS = {
    "expand_numbers": expand_numbers(digit_cutoff=None),
    "expand_numbers(digit_cutoff=2025)": expand_numbers(digit_cutoff=2025),
    "expand_percentages": expand_percentages(),
    "expand_percentages(read_trailing_zeros=True)": expand_percentages(read_trailing_zeros=True),
    "expand_currency": expand_currency,
    "expand_units": expand_units(),
    "email_to_speech": email_to_speech,
    "normalize_dates": normalize_dates,
    "normalize_times": normalize_times,
    "expand_ordinals": expand_ordinals,
    "expand_abbreviations": expand_abbreviations,
    "VoiceFormatter": VoiceFormatter(),
    "VoiceFormatter(all)": VoiceFormatter(
        normalize_times=True, expand_ordinals=True, expand_abbreviations=True
    ),
}
"""Each transform a case may name."""

DEFAULT_FORMATTER = VoiceFormatter()
FULL_FORMATTER = VoiceFormatter(
    expand_numbers=True, normalize_times=True, expand_ordinals=True, expand_abbreviations=True
)


def transform_category(transform: str) -> TransformCategory | None:
    """The category a transform, named as in :data:`TRANSFORMS`, writes, if it writes one."""
    name = transform.split("(")[0]
    return next((c for c in TransformCategory if c.value == name), None)


def case_params(cases: Cases) -> list:
    """One test parameter per case: ``(transform, language, written, spoken)``."""
    return [
        pytest.param(transform, language, written, spoken, id=f"{transform}-{written}")
        for transform, transform_cases in cases.items()
        for language, written, spoken in transform_cases
    ]


def categories_with_cases(cases: Cases) -> set[TransformCategory]:
    """The categories the cases cover."""
    return {c for transform in cases if (c := transform_category(transform)) is not None}
