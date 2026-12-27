#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""User-defined text replacements for TTS preprocessing."""

import re

from pipecat.frames.frames import TextType
from pipecat.utils.text.transforms.text_transform import TextTransform


def replace_text(
    replacements: list[tuple[str, str]],
) -> TextTransform:
    r"""Return a transform that applies a list of find-and-replace rules.

    Each rule is a ``(pattern, replacement)`` tuple. Patterns are treated as
    regular expressions; use ``re.escape(pattern)`` for literal string matching.

    Rules are applied in the order provided. Whether the resulting transform is
    alphanumeric-preserving depends on the replacements supplied.

    Patterns and replacement templates are validated at construction time.
    Invalid patterns and numeric group references raise :exc:`re.error`.
    Unknown named groups in a replacement raise :exc:`IndexError`.

    Args:
        replacements: Ordered list of ``(regex_pattern, replacement_string)`` pairs.

    Returns:
        An async transform callable compatible with ``text_transforms``.

    Example::

        transform = replace_text([
            (r"\bDr\.", "Doctor"),
            (r"\bSt\.", "Street"),
            (r"\bvs\b", "versus"),
        ])
        tts = CartesiaTTSService(text_transforms=[("*", transform)])
    """
    compiled = []
    for pattern, replacement in replacements:
        regex = re.compile(pattern)
        # sub validates group references even when the input has no matches.
        regex.sub(replacement, "")
        compiled.append((regex, replacement))

    async def _transform(text: str, text_type: str | TextType) -> str:
        for pattern, replacement in compiled:
            text = pattern.sub(replacement, text)
        return text

    return _transform
