#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Gradium multi-speaker Text-to-Speech service."""

import json
from dataclasses import dataclass, field
from typing import Any, ClassVar

from pipecat.services.gradium.tts.common import GradiumTTSBase, GradiumTTSJsonConfig
from pipecat.services.gradium.utils import GradiumLogLevel
from pipecat.services.settings import TTSSettings
from pipecat.utils.types import NOT_GIVEN, NotGiven, assert_given, is_given

DEFAULT_VOICES = ["ShNU5dzYbQnT1B5z", "4SZHfMpw-p46Ywgs"]


@dataclass
class GradiumMultiTTSSettings(TTSSettings):
    """Settings for GradiumMultiTTSService.

    ``voice`` is unused and always None: ``voices`` replaces it.

    Parameters:
        voices: One voice ID per speaker, speaker 0 first.
        speaker: Index in ``voices`` of the speaker who says the text that follows.
    """

    voices: list[str] | NotGiven = field(default_factory=lambda: NOT_GIVEN)
    speaker: int | NotGiven = field(default_factory=lambda: NOT_GIVEN)


def _speaker_problem(voices: list[str], speaker: int) -> str | None:
    """Why ``speaker`` and ``voices`` can't be used together, or None if they can."""
    if not voices:
        return "voices must name at least one voice"
    if not 0 <= speaker < len(voices):
        return f"speaker {speaker} is out of range for {len(voices)} voices"
    return None


class GradiumMultiTTSService(GradiumTTSBase):
    """Multi-speaker Text-to-Speech service using Gradium's multi-stream model.

    One model voices several speakers at once, each with its own voice and its
    own text input stream, so a dialogue sounds like a conversation, with the
    timing and overlap between speakers the model chooses, rather than turns
    synthesized one by one. The speakers' audio comes back as a single mono
    stream.

    Text is spoken by the current ``speaker``. Change it between pieces of text
    with a settings update; text already received keeps the speaker it was
    received under. Changes to ``model`` and ``voices`` apply to the next request.
    A speaker selected in the same update as a new voice list, or one only
    available in that list, also takes effect on the next request.
    Each audio context (an LLM response, or a
    ``TTSSpeakFrame``) is one request to the model, so speakers share a
    conversation only within one, as in this response::

        await worker.queue_frames(
            [
                LLMFullResponseStartFrame(),
                LLMTextFrame("Welcome to the show."),
                TTSUpdateSettingsFrame(delta=GradiumMultiTTSService.Settings(speaker=1)),
                LLMTextFrame("Thanks for having me."),
                LLMFullResponseEndFrame(),
            ]
        )
    """

    Settings = GradiumMultiTTSSettings
    _settings: Settings

    SETUP_FIELDS: ClassVar[frozenset[str]] = frozenset({"model", "voices"})
    LIVE_FIELDS: ClassVar[frozenset[str]] = frozenset({"speaker"})

    def __init__(
        self,
        *,
        api_key: str,
        url: str = "wss://api.gradium.ai/api/speech/tts",
        json_config: str | dict[str, Any] | GradiumTTSJsonConfig | None = None,
        log_level: GradiumLogLevel | None = None,
        settings: Settings | None = None,
        **kwargs,
    ):
        """Initialize the Gradium multi-speaker TTS service.

        Args:
            api_key: Gradium API key for authentication.
            url: Gradium websocket API endpoint.
            json_config: Advanced model settings, sent with every request: a
                ``GradiumMultiTTSService.JsonConfig``, or an object or its JSON
                string for keys it does not have. ``separate_input_streams`` and
                ``separate_output_streams`` are set by the service.
            log_level: Opt in to the server's log messages, such as a warning
                about an unknown or deprecated ``json_config`` key: the lowest
                level to receive ("debug", "info", "warning" or "error"). They
                are logged at their own level. Off by default.
            settings: Runtime-updatable settings, applied over the defaults.
            **kwargs: Additional arguments passed to parent class.

        Raises:
            ValueError: If ``settings`` leave no voice, or a ``speaker`` out of
                range of the voices, or a ``json_config`` string is not a JSON
                object.
        """
        default_settings = self.Settings(
            model="tts-multistream",
            voice=None,
            language=None,
            voices=list(DEFAULT_VOICES),
            speaker=0,
        )
        if settings is not None:
            default_settings.apply_update(settings)
        problem = _speaker_problem(
            assert_given(default_settings.voices), assert_given(default_settings.speaker)
        )
        if problem:
            raise ValueError(problem)

        config: dict[str, Any] = {}
        if isinstance(json_config, GradiumTTSJsonConfig):
            config = json_config.to_dict()
        elif isinstance(json_config, dict):
            config = json_config
        elif json_config is not None:
            parsed = json.loads(json_config)
            if not isinstance(parsed, dict):
                raise ValueError("json_config must be a JSON object")
            config = parsed
        # One text stream per speaker in, the speakers mixed into one stream out.
        config = {
            **config,
            "separate_input_streams": True,
            "separate_output_streams": False,
        }

        super().__init__(
            api_key=api_key,
            url=url,
            json_config=config,
            log_level=log_level,
            settings=default_settings,
            **kwargs,
        )

    async def _update_settings(self, delta: TTSSettings) -> dict[str, Any]:
        """Apply a settings delta, unless it leaves the speaker without a voice.

        Text still waiting to be aggregated is spoken before the speaker
        changes, so it keeps the speaker it was received under.

        Args:
            delta: A settings delta.

        Returns:
            Dict mapping changed field names to their previous values; empty
            when the delta is refused.
        """
        voices = getattr(delta, "voices", NOT_GIVEN)
        speaker = getattr(delta, "speaker", NOT_GIVEN)
        new_voices = voices if is_given(voices) else assert_given(self._settings.voices)
        new_speaker = speaker if is_given(speaker) else assert_given(self._settings.speaker)
        problem = _speaker_problem(new_voices, new_speaker)
        if problem:
            await self.push_error(f"{self}: settings update refused: {problem}")
            return {}

        context_id = self._turn_context_id
        current_speaker = self._speaker_for_context(context_id)
        voices_changed = new_voices != self._settings.voices
        request = self._requests.get(context_id) if context_id else None
        # A live speaker change can target an open request only if the
        # speaker is in the voice list sent with that request.
        switch_speaker = (
            is_given(speaker)
            and not voices_changed
            and (
                request is None or new_speaker <= len(request.setup.get("additional_voice_ids", ()))
            )
        )
        if (voices_changed and request is None) or (
            switch_speaker and new_speaker != current_speaker
        ):
            remaining = await self._text_aggregator.flush()
            if remaining:
                await self._handle_aggregated_text(self._aggregated_text_frame(remaining))

        if context_id and (request := self._requests.get(context_id)) is not None:
            request.speaker = new_speaker if switch_speaker else current_speaker

        return await super()._update_settings(delta)

    def _speaker_for_context(self, context_id: str | None) -> int:
        """Return the speaker for an open turn or the default for a new request."""
        request = self._requests.get(context_id) if context_id else None
        if request is not None and request.speaker is not None:
            return request.speaker
        return assert_given(self._settings.speaker)

    def _build_setup_msg(self, context_id: str) -> dict[str, Any]:
        """Build the ``setup`` message that opens a request, with every speaker's voice.

        Args:
            context_id: Context ID to use as ``client_req_id``.
        """
        first, *others = assert_given(self._settings.voices)
        setup_msg = {**super()._build_setup_msg(context_id), "voice_id": first}
        if others:
            setup_msg["additional_voice_ids"] = others
        return setup_msg

    def _build_text_msg(self, text: str, context_id: str) -> dict[str, Any]:
        """Build the ``text`` message that sends text to a request, for the current speaker.

        Args:
            text: The text to synthesize.
            context_id: Context ID to use as ``client_req_id``.
        """
        return {
            **super()._build_text_msg(text, context_id),
            "speaker_id": self._speaker_for_context(context_id),
        }
