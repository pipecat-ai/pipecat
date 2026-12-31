#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Configurable voice formatting bundle for TTS preprocessing."""

from pipecat.frames.frames import TextType
from pipecat.transcriptions.language import Language
from pipecat.utils.text.transforms.text_transform import apply_text_transform


class VoiceFormatter:
    r"""Configurable bundle that applies a pipeline of voice-formatting transforms.

    Each option enables or disables one transform. Transforms are applied in a
    deliberate order: structural cleanup first, language expansions second, user
    replacements last.

    The formatter is given the language of the text by the service it is
    registered with, and passes it to each transform. Each transform that writes
    words (currency, numbers, percentages, units, email addresses, dates, times,
    ordinals and abbreviations) supports its own languages, and leaves text in any other language unchanged
    for the TTS service to read as written.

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
        normalize_times: bool = False,
        expand_ordinals: bool = False,
        expand_abbreviations: bool = False,
        custom_replacements: list[tuple[str, str]] | None = None,
    ):
        """Initialize the voice formatter.

        Args:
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
                since it can affect numbers that are better read as digits. In English,
                labeled OTPs, PINs and Aadhaar numbers are spoken one digit at a time.
                Requires ``num2words``.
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
            normalize_times: Expand clock times to spoken form (e.g. ``"at 9:05"`` →
                ``"at nine oh five"``). Disabled by default.
            expand_ordinals: Expand ordinals to spoken form (e.g. ``"3rd"`` →
                ``"third"``, ``"1.º piso"`` → ``"primer piso"`` in Spanish).
                Disabled by default.
            expand_abbreviations: Expand the abbreviations a registered language lists
                in its ``abbreviations``, as Turkish does. Disabled by default; English
                and Spanish list none, so their text is left unchanged.
            custom_replacements: List of ``(regex_pattern, replacement)`` pairs applied
                after all other transforms.
        """
        self._transforms = []

        if strip_markdown:
            from pipecat.utils.text.transforms.strip_markdown import StripMarkdown

            self._transforms.append(StripMarkdown(strip_urls=strip_urls))

        # email_to_speech must run before expand_phone_numbers (phone regex matches
        # digit-only domains) and before normalize_acronyms (all-caps local parts get
        # letter-spaced, breaking the email pattern).
        if email_to_speech:
            from pipecat.utils.text.transforms.email import email_to_speech as _email_to_speech

            self._transforms.append(_email_to_speech)

        if expand_phone_numbers:
            from pipecat.utils.text.transforms.phone import (
                expand_phone_numbers as _expand_phone_numbers,
            )

            self._transforms.append(_expand_phone_numbers)

        if normalize_dates:
            from pipecat.utils.text.transforms.dates import normalize_dates as _normalize_dates

            self._transforms.append(_normalize_dates)

        # Times run after dates, so "05.03.2026" is read whole rather than as the
        # time "05.03".
        if normalize_times:
            from pipecat.utils.text.transforms.times import normalize_times as _normalize_times

            self._transforms.append(_normalize_times)

        if expand_ordinals:
            from pipecat.utils.text.transforms.ordinals import expand_ordinals as _expand_ordinals

            self._transforms.append(_expand_ordinals)

        if expand_currency:
            from pipecat.utils.text.transforms.currency import expand_currency as _expand_currency

            self._transforms.append(_expand_currency)

        if expand_percentages:
            from pipecat.utils.text.transforms.percentages import (
                expand_percentages as _expand_percentages,
            )

            self._transforms.append(
                _expand_percentages(read_trailing_zeros=percentage_trailing_zeros)
            )

        # expand_units must run before normalize_acronyms: uppercase unit abbreviations
        # like "MB" or "MPH" would be letter-spaced first and then not recognized.
        if expand_units:
            from pipecat.utils.text.transforms.units import expand_units as _expand_units

            self._transforms.append(_expand_units)

        # expand_abbreviations runs after currency and units, which read codes such
        # as "US$" themselves, and before normalize_acronyms, which would letter-space
        # an abbreviation such as "IVA".
        if expand_abbreviations:
            from pipecat.utils.text.transforms.abbreviations import (
                expand_abbreviations as _expand_abbreviations,
            )

            self._transforms.append(_expand_abbreviations)

        # Recognize identifier labels before spacing acronyms. Otherwise "SPIN"
        # and "S PIN" both become "S P I N" and the label boundary is lost.
        if expand_numbers:
            from pipecat.utils.text.transforms.numbers import expand_numbers as _expand_numbers

            self._transforms.append(_expand_numbers(digit_cutoff=number_digit_cutoff))

        if normalize_acronyms:
            from pipecat.utils.text.transforms.acronyms import (
                normalize_acronyms as _normalize_acronyms,
            )

            self._transforms.append(_normalize_acronyms)

        if custom_replacements:
            from pipecat.utils.text.transforms.replacements import replace_text

            self._transforms.append(replace_text(custom_replacements))

    async def __call__(
        self, text: str, text_type: str | TextType, language: Language | str | None = None
    ) -> str:
        """Apply all configured transforms in order.

        Args:
            text: Input text to transform.
            text_type: Text type passed through to each transform.
            language: Language of the text, passed through to each transform.

        Returns:
            Transformed text ready for TTS synthesis.
        """
        for transform in self._transforms:
            text = await apply_text_transform(transform, text, text_type, language)
        return text
