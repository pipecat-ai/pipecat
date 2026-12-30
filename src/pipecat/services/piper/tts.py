#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Piper TTS service implementation."""

import asyncio
import os
from collections.abc import AsyncGenerator, AsyncIterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import aiohttp
from loguru import logger

from pipecat.frames.frames import (
    ErrorFrame,
    Frame,
    TTSStoppedFrame,
)
from pipecat.processors.frame_processor import FrameProcessorSetup
from pipecat.services.settings import TTSSettings
from pipecat.services.tts_service import TTSService
from pipecat.utils.tracing.service_decorators import traced_tts
from pipecat.utils.types import NOT_GIVEN, NotGiven, assert_given, require_given

try:
    from piper_tts import PiperVoice, SynthesisConfig
    from piper_tts.download_voices import download_voice
except ModuleNotFoundError as e:
    logger.error(f"Exception: {e}")
    logger.error('In order to use Piper, you need to `uv add "pipecat-ai[piper]"`.')
    raise ImportError(f"Missing module: {e}") from e

PIPER_CACHE_DIR = Path(os.path.expanduser("~/.cache/pipecat/piper"))

# Settings Piper takes with each utterance it synthesizes, so a runtime update of any
# of them applies to the next one.
_SYNTHESIS_FIELDS = ("speaker_id", "length_scale", "noise_scale", "noise_w_scale")


@dataclass
class _PiperBaseTTSSettings(TTSSettings):
    """Shared settings for Piper TTS services.

    Parameters:
        speaker_id: Which speaker to use, for voices trained on several speakers (such as
            ``en_US-libritts_r-medium``). It's an index from 0 to the voice's speaker count
            minus one, listed in the voice's ``.onnx.json`` file. Voices with a single speaker
            ignore it.
        length_scale: Phoneme length scale; below 1 is faster, above 1 is slower.
        noise_scale: Amount of generator noise, which varies the audio.
        noise_w_scale: Amount of phoneme width noise, which varies the speaking style.
    """

    speaker_id: int | None | NotGiven = field(default_factory=lambda: NOT_GIVEN)
    length_scale: float | None | NotGiven = field(default_factory=lambda: NOT_GIVEN)
    noise_scale: float | None | NotGiven = field(default_factory=lambda: NOT_GIVEN)
    noise_w_scale: float | None | NotGiven = field(default_factory=lambda: NOT_GIVEN)


@dataclass
class PiperTTSSettings(_PiperBaseTTSSettings):
    """Settings for PiperTTSService."""

    pass


class PiperTTSService(TTSService):
    """Piper TTS service implementation.

    Provides local text-to-speech synthesis using Piper voice models. Automatically
    downloads voice models if not already present and resamples audio output to
    match the configured sample rate.

    .. note::
        This service runs Piper in-process via the ``piper-tts`` package (the
        ``piper`` extra), which is **GPL-3.0 licensed**. Distributing an
        application that includes it may subject the application to the GPL's
        source-disclosure terms. To keep Piper out of your application's
        license scope, use :class:`PiperHttpTTSService` instead, which talks to
        a separately installed Piper HTTP server.
    """

    Settings = PiperTTSSettings
    _settings: Settings

    def __init__(
        self,
        *,
        voice_id: str | None = None,
        download_dir: Path | None = None,
        force_redownload: bool = False,
        use_cuda: bool = False,
        settings: Settings | None = None,
        **kwargs,
    ):
        """Initialize the Piper TTS service.

        Args:
            voice_id: Piper voice model identifier (e.g. `en_US-ryan-high`).

                .. deprecated:: 0.0.105
                    Use ``settings=PiperTTSService.Settings(voice=...)`` instead.
                    Will be removed in 2.0.0.

            download_dir: Directory for storing voice model files. Defaults to
                Pipecat's cache directory.
            force_redownload: Re-download the voice model even if it already exists.
            use_cuda: Use CUDA for GPU-accelerated inference.
            settings: Runtime-updatable settings. When provided alongside deprecated
                parameters, ``settings`` values take precedence.
            **kwargs: Additional arguments passed to the parent `TTSService`.
        """
        # 1. Initialize default_settings with hardcoded defaults
        default_settings = self.Settings(
            model=None,
            voice=None,
            language=None,
            speaker_id=None,
            length_scale=None,
            noise_scale=None,
            noise_w_scale=None,
        )

        # 2. Apply direct init arg overrides (deprecated)
        if voice_id is not None:
            self._warn_init_param_moved_to_settings("voice_id", "voice")
            default_settings.voice = voice_id

        # 3. (No step 3, as there's no params object to apply)

        # 4. Apply settings delta (canonical API, always wins)
        if settings is not None:
            default_settings.apply_update(settings)

        super().__init__(
            push_start_frame=True,
            push_stop_frames=True,
            settings=default_settings,
            **kwargs,
        )

        require_given(self._settings.voice, "Piper TTS voice")
        self._download_dir = download_dir or PIPER_CACHE_DIR
        self._force_redownload = force_redownload
        self._use_cuda = use_cuda
        self._voice: PiperVoice | None = None

    async def setup(self, setup: FrameProcessorSetup):
        """Set up the service and load the voice.

        Loading (and, on first use, downloading) takes a while, so it runs in a
        thread to keep the event loop free for other work.

        Args:
            setup: Configuration object containing setup parameters.
        """
        await super().setup(setup)
        await asyncio.to_thread(self._load)

    def _load(self):
        """Download (if needed) and load the Piper voice."""
        download_dir = self._download_dir
        if not download_dir.exists():
            download_dir.mkdir(parents=True, exist_ok=True)

        _voice = require_given(self._settings.voice, "Piper TTS voice")
        model_file = f"{_voice}.onnx"
        model_path_resolved = download_dir / model_file

        if not model_path_resolved.exists():
            logger.debug(f"Downloading Piper '{_voice}' model")
            download_voice(_voice, download_dir, force_redownload=self._force_redownload)

        logger.debug(f"Loading Piper '{_voice}' model from {model_path_resolved}")

        self._voice = PiperVoice.load(model_path_resolved, use_cuda=self._use_cuda)

        logger.debug(f"Loaded Piper '{_voice}' model")

    def can_generate_metrics(self) -> bool:
        """Check if this service can generate processing metrics.

        Returns:
            True, as Piper service supports metrics generation.
        """
        return True

    async def _update_settings(self, delta: Settings) -> dict[str, Any]:
        """Apply a settings delta.

        Synthesis controls take effect on the next utterance; the rest are
        stored but not applied to the loaded voice.
        """
        changed = await super()._update_settings(delta)
        if not changed:
            return changed
        # TODO: voice changes would require re-downloading and loading the model.
        self._warn_unhandled_updated_settings(changed.keys() - _SYNTHESIS_FIELDS)
        return changed

    @traced_tts
    async def run_tts(self, text: str, context_id: str) -> AsyncGenerator[Frame, None]:
        """Generate speech from text using Piper.

        Args:
            text: The text to convert to speech.
            context_id: Unique identifier for this TTS context.

        Yields:
            Frame: Audio frames containing the synthesized speech and status frames.
        """
        if not self._voice:
            yield ErrorFrame("Piper voice not available")
            return

        def async_next(it):
            try:
                return next(it)
            except StopIteration:
                return None

        async def async_iterator(iterator) -> AsyncIterator[bytes]:
            while True:
                item = await asyncio.to_thread(async_next, iterator)
                if item is None:
                    return
                yield item.audio_int16_bytes

        try:
            syn_config = SynthesisConfig(
                **{name: assert_given(getattr(self._settings, name)) for name in _SYNTHESIS_FIELDS}
            )

            await self.start_tts_usage_metrics(text)

            async for frame in self._stream_audio_frames_from_iterator(
                async_iterator(self._voice.synthesize(text, syn_config=syn_config)),
                in_sample_rate=self._voice.config.sample_rate,
                context_id=context_id,
            ):
                await self.stop_ttfb_metrics()
                yield frame
        except Exception as e:
            logger.error(f"{self} exception: {e}")
            yield ErrorFrame(error=f"Unknown error occurred: {e}")
        finally:
            logger.debug(f"{self}: Finished TTS [{text}]")
            await self.stop_ttfb_metrics()


# This assumes a running TTS service running:
# https://github.com/OHF-Voice/piper1-gpl/blob/main/docs/API_HTTP.md
#
# Usage:
#
#  $ uv pip install "piper-tts[http]"
#  $ uv run python -m piper_tts.http_server -m en_US-ryan-high
#
# The server listens on port 5000 and synthesizes on POST /synthesize, so
# `base_url` is "http://localhost:5000/synthesize".
#
@dataclass
class PiperHttpTTSSettings(_PiperBaseTTSSettings):
    """Settings for PiperHttpTTSService."""

    pass


class PiperHttpTTSService(TTSService):
    """Piper HTTP TTS service implementation.

    Provides integration with Piper's HTTP TTS server for text-to-speech
    synthesis. Supports streaming audio generation with configurable sample
    rates and automatic WAV header removal.

    Example::

        tts = PiperHttpTTSService(
            base_url="http://localhost:5000/synthesize",
            aiohttp_session=session,
            settings=PiperHttpTTSService.Settings(voice="en_US-ryan-high"),
        )
    """

    Settings = PiperHttpTTSSettings
    _settings: Settings

    def __init__(
        self,
        *,
        base_url: str,
        aiohttp_session: aiohttp.ClientSession,
        voice_id: str | None = None,
        settings: Settings | None = None,
        **kwargs,
    ):
        """Initialize the Piper TTS service.

        Args:
            base_url: URL of the Piper HTTP server's synthesis endpoint, which
                requests are posted to as-is (e.g.
                `http://localhost:5000/synthesize`).
            aiohttp_session: aiohttp ClientSession for making HTTP requests.
            voice_id: Piper voice model identifier (e.g. `en_US-ryan-high`).

                .. deprecated:: 0.0.105
                    Use ``settings=PiperHttpTTSService.Settings(voice=...)`` instead.
                    Will be removed in 2.0.0.

            settings: Runtime-updatable settings. When provided alongside deprecated
                parameters, ``settings`` values take precedence.
            **kwargs: Additional arguments passed to the parent TTSService.
        """
        # 1. Initialize default_settings with hardcoded defaults
        default_settings = self.Settings(
            model=None,
            voice=None,
            language=None,
            speaker_id=None,
            length_scale=None,
            noise_scale=None,
            noise_w_scale=None,
        )

        # 2. Apply direct init arg overrides (deprecated)
        if voice_id is not None:
            self._warn_init_param_moved_to_settings("voice_id", "voice")
            default_settings.voice = voice_id

        # 3. (No step 3, as there's no params object to apply)

        # 4. Apply settings delta (canonical API, always wins)
        if settings is not None:
            default_settings.apply_update(settings)

        super().__init__(
            push_start_frame=True,
            push_stop_frames=True,
            settings=default_settings,
            **kwargs,
        )

        if base_url.endswith("/"):
            logger.warning("Base URL ends with a slash, this is not allowed.")
            base_url = base_url[:-1]

        self._base_url = base_url
        self._session = aiohttp_session

    def can_generate_metrics(self) -> bool:
        """Check if this service can generate processing metrics.

        Returns:
            True, as Piper service supports metrics generation.
        """
        return True

    @traced_tts
    async def run_tts(self, text: str, context_id: str) -> AsyncGenerator[Frame, None]:
        """Generate speech from text using Piper's HTTP API.

        Args:
            text: The text to convert to speech.
            context_id: Unique identifier for this TTS context.

        Yields:
            Frame: Audio frames containing the synthesized speech and status frames.
        """
        headers = {
            "Content-Type": "application/json",
        }
        try:
            data: dict[str, Any] = {
                "text": text,
                "voice": self._settings.voice,
            }
            for name in _SYNTHESIS_FIELDS:
                value = assert_given(getattr(self._settings, name))
                if value is not None:
                    data[name] = value

            async with self._session.post(self._base_url, json=data, headers=headers) as response:
                if response.status != 200:
                    error = await response.text()
                    yield ErrorFrame(
                        error=f"Error getting audio (status: {response.status}, error: {error})"
                    )
                    yield TTSStoppedFrame(context_id=context_id)
                    return

                await self.start_tts_usage_metrics(text)

                CHUNK_SIZE = self.chunk_size

                async for frame in self._stream_audio_frames_from_iterator(
                    response.content.iter_chunked(CHUNK_SIZE),
                    strip_wav_header=True,
                    context_id=context_id,
                ):
                    await self.stop_ttfb_metrics()
                    yield frame
        except Exception as e:
            yield ErrorFrame(error=f"Unknown error occurred: {e}")
        finally:
            await self.stop_ttfb_metrics()
