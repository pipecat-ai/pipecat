#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Configurable voice formatting bundle for TTS preprocessing."""

from contextlib import contextmanager
from contextvars import ContextVar

from loguru import logger

from pipecat.frames.frames import TextType
from pipecat.transcriptions.language import Language
from pipecat.utils.string import resolve_sentence_tokenizer_language
from pipecat.utils.text.transforms.text_transform import TextTransform

# Base language codes recognized as English after resolve_sentence_tokenizer_language()
# normalization (covers ISO 639-1 "en", ISO 639-2/3 "eng" e.g. Rime, and full name
# "english" e.g. MiniMax/PocketTTS/AssemblyAI).
_ENGLISH_LANGUAGE_CODES: frozenset[str] = frozenset({"en", "eng", "english"})

# Per-task fallback language supplied by TTSService while invoking a VoiceFormatter
# through __call__, preserving any subclass __call__ overrides.
_FALLBACK_LANGUAGE: ContextVar[str | Language | None] = ContextVar(
    "voice_formatter_fallback_language", default=None
)


class VoiceFormatter:
    r"""Configurable bundle that applies a pipeline of voice-formatting transforms.

    Each option enables or disables one transform. Transforms are applied in a
    deliberate order: structural cleanup first, language expansions second, user
    replacements last.

    Several transforms (``email_to_speech``, ``normalize_dates``, ``expand_currency``,
    ``expand_percentages``, ``expand_units``, and ``expand_numbers``) are English-only.
    When ``language`` is set to a non-English language — or when the formatter is
    attached to a :class:`~pipecat.services.tts_service.TTSService` configured for a
    non-English language — those English-only transforms are skipped while
    language-agnostic transforms (``strip_markdown``, ``expand_phone_numbers``,
    ``normalize_acronyms``, and ``custom_replacements``) continue to run.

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
        language: str | Language | None = None,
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
            language: Optional language code or :class:`~pipecat.transcriptions.language.Language`
                for this formatter. When set to a non-English language (e.g. ``"fr"`` or
                ``Language.FR``), English-only transforms are skipped. When ``None`` (default),
                the formatter follows the language of the attached
                :class:`~pipecat.services.tts_service.TTSService`, or assumes English when
                called standalone.
            strip_markdown: Strip Markdown formatting symbols (bold, italic, headers,
                code spans). Enabled by default.
            strip_urls: Reduce a Markdown link or image to its label or alt text so
                the URL is not spoken. Enabled by default; only used when
                ``strip_markdown=True``.
            expand_phone_numbers: Space out phone number digits for individual
                pronunciation. Enabled by default.
            normalize_acronyms: Space out uppercase acronyms (e.g. ``"API"`` →
                ``"A P I"``). Enabled by default.
            expand_currency: Expand currency amounts to English spoken form (e.g.
                ``"$42.50"`` → ``"forty-two dollars and fifty cents"``). English-only;
                skipped for non-English languages. Requires ``num2words``.
            expand_numbers: Expand numeric digits to English spoken words. Disabled by
                default since it can affect numbers that are better read as digits.
                English-only; skipped for non-English languages. Requires ``num2words``.
            number_digit_cutoff: Numbers above this value are read digit-by-digit
                instead of as a quantity, unless written with thousand separators
                (``"5,000"``). Defaults to ``None`` (expand all numbers
                as words). Only used when ``expand_numbers=True``.
            expand_percentages: Expand percentage expressions to English spoken form
                (e.g. ``"50%"`` → ``"fifty percent"``). English-only; skipped for
                non-English languages. Requires ``num2words``.
            percentage_trailing_zeros: Read every written fraction digit of a
                percentage, including trailing zeros (``"1.0%"`` → ``"one point
                zero percent"`` instead of ``"one percent"``). Defaults to ``False``.
                Only used when ``expand_percentages=True``.
            expand_units: Expand unit abbreviations to English spoken form (e.g.
                ``"5km"`` → ``"5 kilometers"``). English-only; skipped for non-English
                languages. Enabled by default.
            email_to_speech: Transform email addresses to English spoken form.
                English-only; skipped for non-English languages. Enabled by default.
            normalize_dates: Expand date expressions (ISO and US ``MM/DD/YYYY``) to
                English spoken form. English-only; skipped for non-English languages.
                Requires ``num2words``.
            custom_replacements: List of ``(regex_pattern, replacement)`` pairs applied
                after all other transforms.
        """
        self._language: str | Language | None = language
        self._transforms: list[tuple[TextTransform, bool]] = []

        if strip_markdown:
            from pipecat.utils.text.transforms.strip_markdown import StripMarkdown

            self._transforms.append((StripMarkdown(strip_urls=strip_urls), False))

        # email_to_speech must run before expand_phone_numbers (phone regex matches
        # digit-only domains) and before normalize_acronyms (all-caps local parts get
        # letter-spaced, breaking the email pattern).
        if email_to_speech:
            from pipecat.utils.text.transforms.email import email_to_speech as _email_to_speech

            self._transforms.append((_email_to_speech, True))

        if expand_phone_numbers:
            from pipecat.utils.text.transforms.phone import (
                expand_phone_numbers as _expand_phone_numbers,
            )

            self._transforms.append((_expand_phone_numbers, False))

        if normalize_dates:
            from pipecat.utils.text.transforms.dates import normalize_dates as _normalize_dates

            self._transforms.append((_normalize_dates, True))

        if expand_currency:
            from pipecat.utils.text.transforms.currency import expand_currency as _expand_currency

            self._transforms.append((_expand_currency, True))

        if expand_percentages:
            from pipecat.utils.text.transforms.percentages import (
                expand_percentages as _expand_percentages,
            )

            self._transforms.append(
                (_expand_percentages(read_trailing_zeros=percentage_trailing_zeros), True)
            )

        # expand_units must run before normalize_acronyms: uppercase unit abbreviations
        # like "MB" or "MPH" would be letter-spaced first and then not recognized.
        if expand_units:
            from pipecat.utils.text.transforms.units import expand_units as _expand_units

            self._transforms.append((_expand_units, True))

        if normalize_acronyms:
            from pipecat.utils.text.transforms.acronyms import (
                normalize_acronyms as _normalize_acronyms,
            )

            self._transforms.append((_normalize_acronyms, False))

        if expand_numbers:
            from pipecat.utils.text.transforms.numbers import expand_numbers as _expand_numbers

            self._transforms.append((_expand_numbers(digit_cutoff=number_digit_cutoff), True))

        if custom_replacements:
            from pipecat.utils.text.transforms.replacements import replace_text

            self._transforms.append((replace_text(custom_replacements), False))

        if self._is_non_english(self._language) and self.has_english_transforms:
            logger.warning(
                f"VoiceFormatter language is set to '{self._language}'; "
                "English-only transforms will be skipped"
            )

    @property
    def language(self) -> str | Language | None:
        """Explicitly configured language for this formatter, or ``None``."""
        return self._language

    @property
    def has_english_transforms(self) -> bool:
        """Whether any English-only transforms are enabled on this formatter."""
        return any(english_only for _, english_only in self._transforms)

    @staticmethod
    def _is_non_english(language: str | Language | None) -> bool:
        if language is None:
            return False
        return resolve_sentence_tokenizer_language(str(language)) not in _ENGLISH_LANGUAGE_CODES

    @staticmethod
    @contextmanager
    def _fallback_language_context(language: str | Language | None):
        """Temporarily bind a fallback language for ``__call__`` within the current task."""
        token = _FALLBACK_LANGUAGE.set(language)
        try:
            yield
        finally:
            _FALLBACK_LANGUAGE.reset(token)

    async def format(
        self,
        text: str,
        text_type: str | TextType,
        *,
        language: str | Language | None = None,
    ) -> str:
        """Apply configured transforms in order, skipping English-only ones when non-English.

        Args:
            text: Input text to transform.
            text_type: Text type passed through to each transform.
            language: Fallback language used when this formatter has no explicit
                ``language`` set (for example, the language of a
                :class:`~pipecat.services.tts_service.TTSService`).

        Returns:
            Transformed text ready for TTS synthesis.
        """
        effective_language = (
            self._language
            if self._language is not None
            else (language if language is not None else _FALLBACK_LANGUAGE.get())
        )
        skip_english = self._is_non_english(effective_language)
        for transform, english_only in self._transforms:
            if skip_english and english_only:
                continue
            text = await transform(text, text_type)
        return text

    async def __call__(self, text: str, text_type: str | TextType) -> str:
        """Apply all configured transforms in order.

        Args:
            text: Input text to transform.
            text_type: Text type passed through to each transform.

        Returns:
            Transformed text ready for TTS synthesis.
        """
        return await self.format(text, text_type)
