#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Gradium single-speaker Text-to-Speech service."""

from dataclasses import dataclass, field
from typing import Any, ClassVar

from pydantic import BaseModel

from pipecat.services.gradium.tts.common import GradiumTTSBase
from pipecat.services.gradium.utils import GradiumLogLevel
from pipecat.services.settings import TTSSettings
from pipecat.utils.deprecation import deprecated
from pipecat.utils.types import NOT_GIVEN, NotGiven


@dataclass
class GradiumTTSSettings(TTSSettings):
    """Settings for GradiumTTSService.

    The model settings below are sent with each request; None leaves a value to
    the server, and a change applies from the next request.

    Parameters:
        temp: Sampling temperature. Lower is more deterministic, 0.0 fully so.
            The server's default is 0.7.
        padding_bonus: How much the voice pauses, from -5 to 5: negative
            pauses less, positive more. The server's default is 0.0.
        rewrite_rules: Text rewriting applied before synthesis: a language
            (``"en"``, ``"fr"``, ``"fr-be"``, ``"fr-ch"``, ``"de"``, ``"es"``,
            ``"pt"``) enables all of its rules, ``"none"`` disables rewriting.
            The server's default is the voice's language.
    """

    temp: float | None | NotGiven = field(default_factory=lambda: NOT_GIVEN)
    padding_bonus: float | None | NotGiven = field(default_factory=lambda: NOT_GIVEN)
    rewrite_rules: str | None | NotGiven = field(default_factory=lambda: NOT_GIVEN)


class GradiumTTSService(GradiumTTSBase):
    """Text-to-Speech service using Gradium's websocket API."""

    Settings = GradiumTTSSettings
    _settings: Settings

    JSON_CONFIG_FIELDS: ClassVar[frozenset[str]] = frozenset(
        {"temp", "padding_bonus", "rewrite_rules"}
    )
    SETUP_FIELDS: ClassVar[frozenset[str]] = frozenset({"model", "voice"}) | JSON_CONFIG_FIELDS

    @deprecated(
        "`GradiumTTSService.InputParams` is deprecated since 0.0.105 and will be removed in "
        "2.0.0. Use `GradiumTTSService.Settings` instead."
    )
    class InputParams(BaseModel):
        """Configuration parameters for Gradium TTS service.

        .. deprecated:: 0.0.105
            Use ``GradiumTTSService.Settings`` directly via the ``settings`` parameter instead.
            Will be removed in 2.0.0.

        Parameters:
            temp: Temperature to be used for generation, defaults to 0.6.
        """

        temp: float | None = 0.6

    def __init__(
        self,
        *,
        api_key: str,
        voice_id: str | None = None,
        url: str = "wss://api.gradium.ai/api/speech/tts",
        model: str | None = None,
        json_config: str | dict[str, Any] | None = None,
        log_level: GradiumLogLevel | None = None,
        params: InputParams | None = None,
        settings: Settings | None = None,
        **kwargs,
    ):
        """Initialize the Gradium TTS service.

        Args:
            api_key: Gradium API key for authentication.
            voice_id: the voice identifier.

                .. deprecated:: 0.0.105
                    Use ``settings=GradiumTTSService.Settings(voice=...)`` instead.
                    Will be removed in 2.0.0.

            url: Gradium websocket API endpoint.
            model: Model ID to use for synthesis.

                .. deprecated:: 0.0.105
                    Use ``settings=GradiumTTSService.Settings(model=...)`` instead.
                    Will be removed in 2.0.0.

            json_config: Model settings that have no setting of their own, as an
                object or its JSON string, sent with every request. Settings
                take precedence over the same keys here.
            log_level: Opt in to the server's log messages, such as a warning
                about an unknown or deprecated ``json_config`` key: the lowest
                level to receive ("debug", "info", "warning" or "error"). They
                are logged at their own level. Off by default.
            params: Additional configuration parameters.

                .. deprecated:: 0.0.105
                    Use ``settings=GradiumTTSService.Settings(...)`` instead.
                    Will be removed in 2.0.0.

            settings: Runtime-updatable settings. When provided alongside deprecated
                parameters, ``settings`` values take precedence.
            **kwargs: Additional arguments passed to parent class.
        """
        # 1. Initialize default_settings with hardcoded defaults
        default_settings = self.Settings(
            model="default",
            voice="_6Aslh2DxfmnRLmP",
            language=None,
            temp=None,
            padding_bonus=None,
            rewrite_rules=None,
        )

        # 2. Apply direct init arg overrides (deprecated)
        if model is not None:
            self._warn_init_param_moved_to_settings("model", "model")
            default_settings.model = model
        if voice_id is not None:
            self._warn_init_param_moved_to_settings("voice_id", "voice")
            default_settings.voice = voice_id

        # 3. Apply params overrides — only if settings not provided
        if params is not None:
            self._warn_init_param_moved_to_settings("params")

        # 4. Apply settings delta (canonical API, always wins)
        if settings is not None:
            default_settings.apply_update(settings)

        super().__init__(
            api_key=api_key,
            url=url,
            json_config=json_config,
            log_level=log_level,
            settings=default_settings,
            **kwargs,
        )

    async def _update_settings(self, delta: TTSSettings) -> dict[str, Any]:
        """Apply model settings to new requests and reconnect on a voice change.

        Args:
            delta: A settings delta.

        Returns:
            Dict mapping changed field names to their previous values.
        """
        changed = await super()._update_settings(delta)
        if "voice" in changed:
            await self._disconnect()
            await self._connect()
        return changed

    def _build_setup_msg(self, context_id: str) -> dict[str, Any]:
        """Build the ``setup`` message that opens a request, with the voice.

        Args:
            context_id: Context ID to use as ``client_req_id``.
        """
        return {**super()._build_setup_msg(context_id), "voice_id": self._settings.voice}
