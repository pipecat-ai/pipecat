#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Configurable voice formatting bundle for TTS preprocessing."""

from pipecat.frames.frames import TextType
from pipecat.transcriptions.language import Language


class VoiceFormatter:
    r"""Configurable bundle that applies a pipeline of voice-formatting transforms.

    Each option enables or disables one transform. Transforms are applied in a
    deliberate order: structural cleanup first, language expansions second, user
    replacements last.

    Example::

        formatter = VoiceFormatter(
            strip_markdown=True,
            expand_currency=True,
            number_digit_cutoff=2025,
            custom_replacements=[(r"\bDr\.", "Doctor")],
        )
        tts = CartesiaTTSService(
            text_transforms=[("*", formatter)],
        )
    """

    def __init__(
        self,
        *,
        language: Language | str | None = None,
        strip_markdown: bool = True,
        strip_urls: bool = True,
        expand_phone_numbers: bool = True,
        normalize_acronyms: bool = True,
        expand_currency: bool = True,
        expand_numbers: bool = False,
        number_digit_cutoff: int | None = None,
        expand_percentages: bool = True,
        percentage_trailing_zeros: bool = False,
        expand_units: bool = True,
        email_to_speech: bool = True,
        normalize_dates: bool = True,
        custom_replacements: list[tuple[str, str]] | None = None,
    ):
        """Initialize the voice formatter.

        Args:
            language: Language of the voice, as a :class:`Language` or language code.
                When set to a non-English language, English-only expansions for dates,
                currency, percentages, units, numbers, and email addresses are skipped
                so the TTS engine can read those expressions in its configured language.
                ``None`` keeps
                the historical English behavior.
            strip_markdown: Strip Markdown formatting symbols (bold, italic, headers,
                code spans). Enabled by default.
            strip_urls: Reduce a Markdown link or image to its label or alt text so
                the URL is not spoken. Enabled by default; only used when
                ``strip_markdown=True``.
            expand_phone_numbers: Space out phone number digits for individual
                pronunciation. Enabled by default.
            normalize_acronyms: Space out uppercase acronyms (e.g. ``"API"`` →
                ``"A P I"``). Enabled by default.
            expand_currency: Expand currency amounts to spoken form (e.g. ``"$42.50"``
                → ``"forty two dollars and fifty cents"``). Requires ``num2words``.
            expand_numbers: Expand numeric digits to spoken words. Disabled by default
                since it can affect numbers that are better read as digits. Requires
                ``num2words``.
            number_digit_cutoff: Numbers above this value are read digit-by-digit
                instead of as a quantity, unless written with thousand separators
                (``"5,000"``). Defaults to ``None`` (expand all numbers
                as words). Only used when ``expand_numbers=True``.
            expand_percentages: Expand percentage expressions (e.g. ``"50%"`` →
                ``"fifty percent"``). Requires ``num2words``.
            percentage_trailing_zeros: Read every written fraction digit of a
                percentage, including trailing zeros (``"1.0%"`` → ``"one point
                zero percent"`` instead of ``"one percent"``). Defaults to ``False``.
                Only used when ``expand_percentages=True``.
            expand_units: Expand unit abbreviations (e.g. ``"5km"`` →
                ``"5 kilometers"``). Enabled by default.
            email_to_speech: Transform email addresses to spoken form. Enabled by
                default.
            normalize_dates: Expand date expressions to spoken form. Requires
                ``num2words``.
            custom_replacements: List of ``(regex_pattern, replacement)`` pairs applied
                after all other transforms.
        """
        self._transforms = []

        # These built-in expansions currently produce English words and interpret
        # numeric punctuation using English conventions. Leave such expressions
        # untouched for other languages so the TTS engine can read them safely.
        language_code = str(language).replace("_", "-").split("-", 1)[0].lower()
        use_english_expansions = language is None or language_code == "en"

        if strip_markdown:
            from pipecat.utils.text.transforms.strip_markdown import StripMarkdown

            self._transforms.append(StripMarkdown(strip_urls=strip_urls))

        # email_to_speech must run before expand_phone_numbers (phone regex matches
        # digit-only domains) and before normalize_acronyms (all-caps local parts get
        # letter-spaced, breaking the email pattern).
        if email_to_speech and use_english_expansions:
            from pipecat.utils.text.transforms.email import email_to_speech as _email_to_speech

            self._transforms.append(_email_to_speech)

        if expand_phone_numbers:
            from pipecat.utils.text.transforms.phone import (
                expand_phone_numbers as _expand_phone_numbers,
            )

            self._transforms.append(_expand_phone_numbers)

        if normalize_dates and use_english_expansions:
            from pipecat.utils.text.transforms.dates import normalize_dates as _normalize_dates

            self._transforms.append(_normalize_dates)

        if expand_currency and use_english_expansions:
            from pipecat.utils.text.transforms.currency import expand_currency as _expand_currency

            self._transforms.append(_expand_currency)

        if expand_percentages and use_english_expansions:
            from pipecat.utils.text.transforms.percentages import (
                expand_percentages as _expand_percentages,
            )

            self._transforms.append(
                _expand_percentages(read_trailing_zeros=percentage_trailing_zeros)
            )

        # expand_units must run before normalize_acronyms: uppercase unit abbreviations
        # like "MB" or "MPH" would be letter-spaced first and then not recognized.
        if expand_units and use_english_expansions:
            from pipecat.utils.text.transforms.units import expand_units as _expand_units

            self._transforms.append(_expand_units)

        if normalize_acronyms:
            from pipecat.utils.text.transforms.acronyms import (
                normalize_acronyms as _normalize_acronyms,
            )

            self._transforms.append(_normalize_acronyms)

        if expand_numbers and use_english_expansions:
            from pipecat.utils.text.transforms.numbers import expand_numbers as _expand_numbers

            self._transforms.append(_expand_numbers(digit_cutoff=number_digit_cutoff))

        if custom_replacements:
            from pipecat.utils.text.transforms.replacements import replace_text

            self._transforms.append(replace_text(custom_replacements))

    async def __call__(self, text: str, text_type: str | TextType) -> str:
        """Apply all configured transforms in order.

        Args:
            text: Input text to transform.
            text_type: Text type passed through to each transform.

        Returns:
            Transformed text ready for TTS synthesis.
        """
        for transform in self._transforms:
            text = await transform(text, text_type)
        return text
