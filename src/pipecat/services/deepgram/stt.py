#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Deepgram speech-to-text service implementation."""

import asyncio
import inspect
import time
from collections.abc import AsyncGenerator
from dataclasses import dataclass, field, fields
from typing import Any, ClassVar, cast

import aiohttp
from loguru import logger

from pipecat.frames.frames import (
    CancelFrame,
    EndFrame,
    ErrorFrame,
    Frame,
    InterimTranscriptionFrame,
    TranscriptionFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessorSetup
from pipecat.services.settings import STTSettings
from pipecat.services.stt_latency import DEEPGRAM_SEGMENTED_TTFS_P99, DEEPGRAM_TTFS_P99
from pipecat.services.stt_service import SegmentedSTTService, STTService
from pipecat.transcriptions.language import Language
from pipecat.utils.deprecation import deprecated
from pipecat.utils.network import QuickFailureTracker, exponential_backoff_time
from pipecat.utils.time import time_now_iso8601
from pipecat.utils.tracing.service_decorators import traced_stt
from pipecat.utils.types import NOT_GIVEN, NotGiven, assert_given, is_given

try:
    from deepgram import AsyncDeepgramClient
    from deepgram.core import ApiError
    from deepgram.core.events import EventType
    from deepgram.listen.v1.types import (
        ListenV1CloseStream,
        ListenV1Finalize,
        ListenV1KeepAlive,
        ListenV1Results,
    )
except ModuleNotFoundError as e:
    logger.error(f"Exception: {e}")
    logger.error('In order to use Deepgram, you need to `uv add "pipecat-ai[deepgram]"`.')
    raise ImportError(f"Missing module: {e}") from e


@deprecated(
    "`LiveOptions` is deprecated since 0.0.105 and will be removed in 2.0.0. Use "
    "`DeepgramSTTService.Settings` instead."
)
class LiveOptions:
    """Deepgram live transcription options.

    Compatibility wrapper that mirrors the ``LiveOptions`` class removed in
    deepgram-sdk v6.

    .. deprecated:: 0.0.105
        Use ``settings=DeepgramSTTService.Settings(...)`` for runtime-updatable fields
        and direct ``__init__`` parameters for connection-level config instead.
        Will be removed in 2.0.0.
    """

    def __init__(
        self,
        *,
        callback: str | None = None,
        callback_method: str | None = None,
        channels: int | None = None,
        detect_entities: bool | None = None,
        diarize: bool | None = None,
        dictation: bool | None = None,
        encoding: str | None = None,
        endpointing: Any | None = None,
        extra: Any | None = None,
        interim_results: bool | None = None,
        keyterm: Any | None = None,
        keywords: Any | None = None,
        language: str | None = None,
        mip_opt_out: bool | None = None,
        model: str | None = None,
        multichannel: bool | None = None,
        numerals: bool | None = None,
        profanity_filter: bool | None = None,
        punctuate: bool | None = None,
        redact: Any | None = None,
        replace: Any | None = None,
        sample_rate: int | None = None,
        search: Any | None = None,
        smart_format: bool | None = None,
        tag: Any | None = None,
        utterance_end_ms: int | None = None,
        version: str | None = None,
        **kwargs,
    ):
        """Initialize live transcription options.

        Args:
            callback: Callback URL for async transcription delivery.
            callback_method: HTTP method to use for the callback (``"GET"`` or ``"POST"``).
            channels: Number of audio channels.
            detect_entities: Enable named entity detection.
            diarize: Enable speaker diarization.
            dictation: Enable dictation mode (converts commands to punctuation).
            encoding: Audio encoding (e.g. ``"linear16"``).
            endpointing: Endpointing sensitivity in ms, or ``False`` to disable.
            extra: Additional key-value metadata to attach to the transcription (str or list).
            interim_results: Whether to emit interim transcriptions.
            keyterm: Keyterms to boost (str or list of str).
            keywords: Keywords to boost (str or list of str).
            language: BCP-47 language tag (e.g. ``"en-US"``).
            mip_opt_out: Opt out of model improvement program.
            model: Deepgram model name (e.g. ``"nova-3-general"``).
            multichannel: Enable per-channel transcription for multi-channel audio.
            numerals: Convert spoken numbers to numerals.
            profanity_filter: Filter profanity from transcripts.
            punctuate: Add punctuation to transcripts.
            redact: Redact sensitive information (str or list of redaction types).
            replace: Word replacement rules (str or list).
            sample_rate: Audio sample rate in Hz.
            search: Search terms to highlight (str or list of str).
            smart_format: Apply smart formatting to transcripts.
            tag: Custom billing tag (str or list of str).
            utterance_end_ms: Silence duration in ms before an utterance-end event.
            version: Model version (e.g. ``"latest"``).
            **kwargs: Any additional Deepgram query parameters.
        """
        self.callback = callback
        self.callback_method = callback_method
        self.channels = channels
        self.detect_entities = detect_entities
        self.diarize = diarize
        self.dictation = dictation
        self.encoding = encoding
        self.endpointing = endpointing
        self.extra = extra
        self.interim_results = interim_results
        self.keyterm = keyterm
        self.keywords = keywords
        self.language = language
        self.mip_opt_out = mip_opt_out
        self.model = model
        self.multichannel = multichannel
        self.numerals = numerals
        self.profanity_filter = profanity_filter
        self.punctuate = punctuate
        self.redact = redact
        self.replace = replace
        self.sample_rate = sample_rate
        self.search = search
        self.smart_format = smart_format
        self.tag = tag
        self.utterance_end_ms = utterance_end_ms
        self.version = version
        self._extra = kwargs

    def __getattr__(self, name: str):
        # Fall back to _extra for any params passed as **kwargs.
        # __getattr__ is only called when normal attribute lookup fails.
        extra = self.__dict__.get("_extra", {})
        try:
            return extra[name]
        except KeyError:
            raise AttributeError(f"'LiveOptions' object has no attribute '{name}'")

    def to_dict(self) -> dict:
        """Return a dict of all non-None options."""
        result = {k: v for k, v in vars(self).items() if not k.startswith("_") and v is not None}
        result.update({k: v for k, v in self._extra.items() if v is not None})
        return result


@dataclass
class BaseDeepgramSTTSettings(STTSettings):
    """Settings both Deepgram speech-to-text APIs accept, streaming and pre-recorded.

    The base of :class:`DeepgramSTTSettings` and
    :class:`DeepgramSegmentedSTTSettings`, which add the settings only their
    own API accepts.

    ``model`` and ``language`` are inherited from ``STTSettings`` /
    ``ServiceSettings``.  Additional Deepgram request params may
    be passed in through ``extra`` (also inherited).

    Parameters:
        detect_entities: Enable named entity detection.
        diarize: Enable speaker diarization. Each contiguous speaker run of a
            final result is emitted as its own frame with Deepgram's speaker number
            (``"0"``, ``"1"``, ...) as ``speaker.label``.
        dictation: Enable dictation mode (converts commands to punctuation).
        keyterm: Keyterms to boost (str or list of str).
        keywords: Keywords to boost (str or list of str).
        language_hint: BCP-47 language tag, or list of tags, biasing language
            detection on Nova-3 multilingual. Deepgram ignores it unless the
            request sets ``model="nova-3"`` and ``language="multi"``, and
            rejects a tag the multilingual model does not cover.
        numerals: Convert spoken numbers to numerals.
        profanity_filter: Filter profanity from transcripts.
        punctuate: Add punctuation to transcripts.
        redact: Redact sensitive information (str or list of redaction types).
        redact_usage: Store ``keyterm``, ``keywords``, ``replace``, ``search``
            and ``extra`` as ``[REDACTED]`` in Deepgram's usage records, plus
            ``custom_topic`` and ``custom_intent`` on pre-recorded requests.
            Transcription and the response are unaffected.
        replace: Word replacement rules (str or list).
        search: Search terms to highlight (str or list of str).
        smart_format: Apply smart formatting to transcripts.
        version: Model version to transcribe with, e.g. a dated standard-model
            version such as ``"2021-03-17.0"`` or a custom model's version id.
            ``None`` omits the parameter, leaving Deepgram on ``"latest"``.
        speaker_format: Optional format string for diarized speaker runs. Use ``{speaker}`` for the
            speaker label, ``{text}`` for the transcript text, and ``{speaker_number}`` for the
            speaker's order of first appearance in the session (``1``, ``2``, ...), e.g.
            ``"{speaker}: {text}"``. If ``None``, transcript text is not modified. Applied locally,
            so changing it does not reconnect.
    """

    detect_entities: bool | NotGiven = field(default_factory=lambda: NOT_GIVEN)
    diarize: bool | NotGiven = field(default_factory=lambda: NOT_GIVEN)
    dictation: bool | NotGiven = field(default_factory=lambda: NOT_GIVEN)
    keyterm: Any | NotGiven = field(default_factory=lambda: NOT_GIVEN)
    keywords: Any | NotGiven = field(default_factory=lambda: NOT_GIVEN)
    language_hint: str | list[str] | None | NotGiven = field(default_factory=lambda: NOT_GIVEN)
    numerals: bool | NotGiven = field(default_factory=lambda: NOT_GIVEN)
    profanity_filter: bool | None | NotGiven = field(default_factory=lambda: NOT_GIVEN)
    punctuate: bool | NotGiven = field(default_factory=lambda: NOT_GIVEN)
    redact: Any | NotGiven = field(default_factory=lambda: NOT_GIVEN)
    redact_usage: bool | None | NotGiven = field(default_factory=lambda: NOT_GIVEN)
    replace: Any | NotGiven = field(default_factory=lambda: NOT_GIVEN)
    search: Any | NotGiven = field(default_factory=lambda: NOT_GIVEN)
    smart_format: bool | NotGiven = field(default_factory=lambda: NOT_GIVEN)
    version: str | None | NotGiven = field(default_factory=lambda: NOT_GIVEN)
    speaker_format: str | None | NotGiven = field(default_factory=lambda: NOT_GIVEN)

    #: Fields applied locally to transcripts — never sent to Deepgram, and
    #: changing them needs no reconnect.
    LOCAL_FIELDS: ClassVar[frozenset[str]] = frozenset({"speaker_format"})

    def _sync_extra_to_fields(self) -> None:
        """Sync values from extra dict to declared fields.

        If a key in extra matches a field name and the field is NOT_GIVEN,
        promote the extra value to the field. This ensures self._settings
        always reflects the "final truth" of values that will be used.

        Keys in extra that match declared fields are always removed from extra
        to avoid confusion, even if the field was already set.
        """
        if not self.extra:
            return

        field_names = {
            f.name
            for f in fields(self)
            if f.name not in ("extra", "model", "language") and not f.name.startswith("_")
        }

        for key in list(self.extra.keys()):
            if key in field_names:
                current_value = getattr(self, key)
                if not is_given(current_value):
                    # Promote extra value to the field
                    setattr(self, key, self.extra[key])
                # Always remove from extra to avoid ambiguity
                del self.extra[key]


@dataclass
class DeepgramSTTSettings(BaseDeepgramSTTSettings):
    """Settings for DeepgramSTTService.

    ``language_hint`` requires deepgram-sdk 7.15.0 or later, and
    ``redact_usage`` 7.19.0 or later.

    Parameters:
        endpointing: Endpointing sensitivity in ms, or ``False`` to disable.
        interim_results: Whether to emit interim transcriptions. Interim
            results are not split by speaker.
        utterance_end_ms: Silence duration in ms before an utterance-end event.
    """

    endpointing: Any | NotGiven = field(default_factory=lambda: NOT_GIVEN)
    interim_results: bool | NotGiven = field(default_factory=lambda: NOT_GIVEN)
    utterance_end_ms: int | None | NotGiven = field(default_factory=lambda: NOT_GIVEN)


def _derive_deepgram_urls(base_url: str) -> tuple[str, str]:
    """Derive paired WebSocket and HTTP URLs from a single base URL.

    The Deepgram SDK client requires both a WebSocket URL (for streaming)
    and an HTTP URL (for REST calls). This helper lets developers provide
    a single ``base_url`` and consistently derives both, preserving the
    security level they chose. Useful for air-gapped or private deployments
    where insecure schemes (ws:// / http://) are acceptable.

    Accepted inputs:
        - ``wss://`` or ``https://`` — secure (paired as wss + https)
        - ``ws://`` or ``http://`` — insecure (paired as ws + http)
        - Bare hostname (no scheme) — defaults to secure
        - Unrecognized scheme — logs a warning, defaults to secure

    Args:
        base_url: Host with optional scheme, port, and path.

    Returns:
        A (ws_url, http_url) tuple with consistent schemes.
    """
    known_schemes = ("wss://", "https://", "ws://", "http://")
    if "://" in base_url:
        scheme, host = base_url.split("://", 1)
        scheme += "://"
        if scheme not in known_schemes:
            logger.warning(
                f"Unrecognized scheme in base_url '{base_url}', defaulting to wss:// / https://"
            )
    else:
        scheme = ""
        host = base_url

    insecure = scheme in ("ws://", "http://")
    ws_url = f"{'ws' if insecure else 'wss'}://{host}"
    http_url = f"{'http' if insecure else 'https'}://{host}"
    return ws_url, http_url


class DeepgramSTTService(STTService):
    """Deepgram speech-to-text service.

    Provides real-time speech recognition using Deepgram's WebSocket API.
    Supports configurable models, languages, and various audio processing options.
    """

    Settings = DeepgramSTTSettings
    _settings: Settings

    def __init__(
        self,
        *,
        api_key: str,
        base_url: str = "",
        encoding: str = "linear16",
        channels: int = 1,
        multichannel: bool = False,
        sample_rate: int | None = None,
        callback: str | None = None,
        callback_method: str | None = None,
        tag: Any | None = None,
        mip_opt_out: bool | None = None,
        live_options: LiveOptions | None = None,
        addons: dict | None = None,
        settings: Settings | None = None,
        ttfs_p99_latency: float | None = DEEPGRAM_TTFS_P99,
        **kwargs,
    ):
        """Initialize the Deepgram STT service.

        Args:
            api_key: Deepgram API key for authentication.
            base_url: Custom Deepgram API base URL.
            encoding: Audio encoding format. Defaults to "linear16".
            channels: Number of audio channels. Defaults to 1.
            multichannel: Transcribe each audio channel independently.
                Defaults to False.
            sample_rate: Audio sample rate in Hz. If None, uses the pipeline
                sample rate.
            callback: Callback URL for async transcription delivery.
            callback_method: HTTP method for the callback (``"GET"`` or ``"POST"``).
            tag: Custom billing tag.
            mip_opt_out: Opt out of Deepgram model improvement program.
            live_options: Legacy configuration options.

                .. deprecated:: 0.0.105
                    Use ``settings=DeepgramSTTService.Settings(...)`` for runtime-updatable
                    fields and direct init parameters for connection-level config.
                    Will be removed in 2.0.0.

            addons: Additional Deepgram features to enable.
            settings: Runtime-updatable settings. When provided alongside
                ``live_options``, ``settings`` values take precedence (applied
                after the ``live_options`` merge).
            ttfs_p99_latency: P99 latency from speech end to final transcript in seconds.
                Override for your deployment. See https://github.com/pipecat-ai/stt-benchmark
            **kwargs: Additional arguments passed to the parent STTService.
        """
        # 1. Initialize default_settings with hardcoded defaults
        default_settings = self.Settings(
            model="nova-3-general",
            language=Language.EN,
            detect_entities=False,
            diarize=False,
            dictation=False,
            endpointing=None,
            interim_results=True,
            keyterm=None,
            keywords=None,
            language_hint=None,
            numerals=False,
            profanity_filter=None,
            punctuate=True,
            redact=None,
            redact_usage=None,
            replace=None,
            search=None,
            smart_format=False,
            utterance_end_ms=None,
            version=None,
            speaker_format=None,
        )

        # 2. (No step 2, as there are no deprecated direct args)

        # 3. Apply live_options overrides — only if settings not provided
        if live_options is not None:
            self._warn_init_param_moved_to_settings("live_options")
            if not settings:
                # Extract init-only fields from live_options
                if live_options.sample_rate is not None and sample_rate is None:
                    sample_rate = live_options.sample_rate
                if live_options.encoding is not None:
                    encoding = live_options.encoding
                if live_options.channels is not None:
                    channels = live_options.channels
                if live_options.callback is not None:
                    callback = live_options.callback
                if live_options.callback_method is not None:
                    callback_method = live_options.callback_method
                if live_options.tag is not None:
                    tag = live_options.tag
                if live_options.mip_opt_out is not None:
                    mip_opt_out = live_options.mip_opt_out
                if live_options.multichannel is not None:
                    multichannel = live_options.multichannel

                # Build settings delta from remaining fields
                init_only = {
                    "sample_rate",
                    "encoding",
                    "channels",
                    "multichannel",
                    "callback",
                    "callback_method",
                    "tag",
                    "mip_opt_out",
                }
                lo_dict = {k: v for k, v in live_options.to_dict().items() if k not in init_only}
                delta = self.Settings.from_mapping(lo_dict)
                default_settings.apply_update(delta)

        # 4. Apply settings delta (canonical API, always wins)
        if settings is not None:
            # Sync the delta first: on a delta, an unset field is NOT_GIVEN, so a
            # matching extra key can still be promoted. On the merged store every
            # field already holds a default and the value would be dropped.
            settings = settings.copy()
            settings._sync_extra_to_fields()
            default_settings.apply_update(settings)

        # Sync extra to top-level fields so self._settings is unambiguous
        default_settings._sync_extra_to_fields()

        super().__init__(
            sample_rate=sample_rate,
            ttfs_p99_latency=ttfs_p99_latency,
            settings=default_settings,
            **kwargs,
        )

        self._addons = addons
        self._encoding = encoding
        self._channels = channels
        self._multichannel = multichannel
        self._callback = callback
        self._callback_method = callback_method
        self._tag = tag
        self._mip_opt_out = mip_opt_out

        # Build client - support optional custom base URL via DeepgramClientEnvironment
        if base_url:
            try:
                from deepgram import DeepgramClientEnvironment

                ws_url, http_url = _derive_deepgram_urls(base_url)
                env_kwargs: dict[str, str] = {
                    "base": http_url,
                    "production": ws_url,
                    "agent": ws_url,
                }
                # deepgram-sdk 7.2.0 added a required `agent_rest` kwarg; older
                # 6.x releases do not accept it. Pass it only when present.
                if "agent_rest" in inspect.signature(DeepgramClientEnvironment).parameters:
                    env_kwargs["agent_rest"] = http_url
                environment = DeepgramClientEnvironment(**env_kwargs)
                self._client = AsyncDeepgramClient(api_key=api_key, environment=environment)
            except Exception:
                logger.warning(
                    f"{self}: Custom base_url configuration failed, falling back to default"
                )
                self._client = AsyncDeepgramClient(api_key=api_key)
        else:
            self._client = AsyncDeepgramClient(api_key=api_key)

        self._connection = None
        self._connection_task = None

        # Set once connecting has resolved, whether it connected or gave up, so
        # that setting the service up doesn't outlast the attempt it started.
        self._connection_settled = asyncio.Event()

        # Rapid failure detection: if the connection keeps failing to stay up for
        # QuickFailureTracker.min_stable_duration (e.g. an invalid API key
        # rejected at the WebSocket handshake) enough times in a row, stop
        # retrying instead of looping forever. Shared with WebsocketService.
        self._quick_failure_tracker = QuickFailureTracker()

    def can_generate_metrics(self) -> bool:
        """Check if this service can generate processing metrics.

        Returns:
            True, as Deepgram service supports metrics generation.
        """
        return True

    async def _do_reconnect(self):
        """Disconnect and reconnect to Deepgram.

        Called by ``STTService._reconnect()`` inside the reconnecting guard.
        ``_connect()`` returns once connecting has resolved, so a connection
        that is still missing by then is one that isn't coming back: say so
        rather than let the caller replay buffered audio into nothing.

        Raises:
            ConnectionError: If the service could not reconnect.
        """
        await self._disconnect()
        await self._connect()
        if not self._connection:
            raise ConnectionError(f"{self} could not reconnect to Deepgram")

    async def _update_settings(self, delta: STTSettings) -> dict[str, Any]:
        """Apply a settings delta and reconnect if a connection setting changed."""
        if isinstance(delta, self.Settings):
            delta = delta.copy()
            delta._sync_extra_to_fields()

        changed = await super()._update_settings(delta)

        if not changed:
            return changed

        # Sync extra to fields after the update so self._settings stays unambiguous
        if isinstance(self._settings, self.Settings):
            self._settings._sync_extra_to_fields()

        if changed.keys() - self.Settings.LOCAL_FIELDS:
            await self._request_reconnect()

        return changed

    async def setup(self, setup: FrameProcessorSetup):
        """Set up the service and connect.

        Args:
            setup: Configuration object containing setup parameters.
        """
        await super().setup(setup)
        await self._connect()

    async def stop(self, frame: EndFrame):
        """Stop the Deepgram STT service.

        Args:
            frame: The end frame.
        """
        await super().stop(frame)
        await self._disconnect()

    async def cancel(self, frame: CancelFrame):
        """Cancel the Deepgram STT service.

        Args:
            frame: The cancel frame.
        """
        await super().cancel(frame)
        await self._disconnect()

    async def cleanup(self):
        """Release Deepgram resources."""
        await super().cleanup()
        await self._disconnect()

    async def run_stt(self, audio: bytes) -> AsyncGenerator[Frame | None, None]:
        """Send audio data to Deepgram for transcription.

        Args:
            audio: Raw audio bytes to transcribe.

        Yields:
            Frame: None (transcription results come via WebSocket callbacks).
        """
        if self._connection:
            try:
                await self._connection.send_media(audio)
            except Exception as e:
                logger.warning(f"{self}: send_media failed, connection will reconnect: {e}")
                self._connection = None
        yield None

    def _build_connect_kwargs(self) -> dict:
        """Build keyword arguments for ``client.listen.v1.connect()`` from current settings."""
        kwargs = {}
        s = self._settings

        # Declared Deepgram-specific fields
        for f in fields(s):
            if f.name in ("model", "language", "extra") or f.name.startswith("_"):
                continue
            if f.name in self.Settings.LOCAL_FIELDS:
                continue
            value = getattr(s, f.name)
            if not is_given(value) or value is None:
                continue
            # Lists (e.g. keyterm, keywords, search, redact, replace) must be
            # passed through as-is so the SDK's encode_query produces repeated
            # query params (keyterm=a&keyterm=b) instead of a stringified list.
            if isinstance(value, list):
                kwargs[f.name] = value
            elif isinstance(value, bool):
                kwargs[f.name] = str(value).lower()
            else:
                kwargs[f.name] = str(value)

        # model and language
        if is_given(s.model) and s.model is not None:
            kwargs["model"] = str(s.model)
        if is_given(s.language) and s.language is not None:
            kwargs["language"] = str(s.language)

        # Init-only connection config
        kwargs["encoding"] = self._encoding
        kwargs["channels"] = str(self._channels)
        kwargs["multichannel"] = str(self._multichannel).lower()
        kwargs["sample_rate"] = str(self.sample_rate)

        if self._callback is not None:
            kwargs["callback"] = self._callback
        if self._callback_method is not None:
            kwargs["callback_method"] = self._callback_method
        if self._tag is not None:
            kwargs["tag"] = str(self._tag)
        if self._mip_opt_out is not None:
            kwargs["mip_opt_out"] = str(self._mip_opt_out).lower()

        # Any remaining values in extra (that didn't map to declared fields)
        for key, value in s.extra.items():
            if value is not None:
                if isinstance(value, list):
                    kwargs[key] = value
                elif isinstance(value, bool):
                    kwargs[key] = str(value).lower()
                else:
                    kwargs[key] = str(value)

        if self._addons:
            for key, value in self._addons.items():
                kwargs[key] = str(value)

        return kwargs

    async def _connect(self):
        logger.debug("Connecting to Deepgram")
        self._quick_failure_tracker.reset()
        self._connection_settled.clear()
        self._connection_task = self.create_task(self._connection_handler())
        await self._connection_settled.wait()

    async def _disconnect(self):
        if not self._connection_task:
            return

        logger.debug(f"{self}: Disconnecting from Deepgram")
        # Clear the connection first to prevent run_stt from sending audio
        # during the close handshake.
        connection = self._connection
        self._connection = None

        if connection:
            await connection.send_close_stream(ListenV1CloseStream(type="CloseStream"))

        await self.cancel_task(self._connection_task)
        self._connection_task = None

    async def _connection_handler(self):
        """Manages the full WebSocket lifecycle inside a single async with block.

        Reconnects automatically after an error, with exponential backoff
        between attempts, and gives up once enough attempts in a row have
        failed to produce a connection that stays up. A 4xx ``ApiError``
        (e.g. an invalid API key rejected at the handshake) gives up at once,
        since the SDK has already told us the request itself is bad. Giving up
        leaves the service unusable either way, so a ``ServiceSwitcher`` can
        move off it. Exits cleanly when the task is cancelled (i.e. on
        stop/cancel).
        """
        try:
            while True:
                connect_kwargs = self._build_connect_kwargs()
                keepalive_task = None
                connected_at = None
                try:
                    async with self._client.listen.v1.connect(**connect_kwargs) as connection:
                        connected_at = time.monotonic()
                        self._connection = connection
                        self._connection_settled.set()
                        connection.on(EventType.MESSAGE, self._on_message)
                        connection.on(EventType.ERROR, self._on_error)

                        logger.debug(f"{self}: Websocket connection initialized")

                        keepalive_task = self.create_task(
                            self._keepalive_handler(), f"{self}::keepalive"
                        )
                        await connection.start_listening()
                except ApiError as e:
                    if e.status_code is not None and 400 <= e.status_code < 500:
                        msg = f"Deepgram rejected the connection (status {e.status_code}): {e}"
                        await self.push_error(
                            error_msg=msg, exception=e, force_treat_as_permanent=True
                        )
                        return
                    logger.warning(f"{self}: Connection lost, will retry: {e}")
                    await self.push_error(error_msg=f"connection error: {e}", exception=e)
                except Exception as e:
                    logger.warning(f"{self}: Connection lost, will retry: {e}")
                    await self.push_error(error_msg=f"connection error: {e}", exception=e)
                finally:
                    self._connection = None
                    if keepalive_task:
                        await self.cancel_task(keepalive_task)

                # How long the connection lasted, which is nothing at all when
                # the handshake never completed. Timing the attempt instead
                # would read a handshake that hangs before failing as a healthy
                # connection and keep retrying it forever.
                uptime = time.monotonic() - connected_at if connected_at is not None else 0.0
                if self._quick_failure_tracker.record(uptime).should_give_up:
                    msg = (
                        "connection failed to stay up "
                        f"{self._quick_failure_tracker.max_consecutive_failures} times in a row"
                    )
                    await self.push_error(error_msg=msg, force_treat_as_permanent=True)
                    return
                await asyncio.sleep(exponential_backoff_time(self._quick_failure_tracker.count))
        finally:
            # Nothing further will be attempted, so whoever is waiting for the
            # service to connect can stop waiting.
            self._connection_settled.set()

    async def _keepalive_handler(self):
        """Periodically send KeepAlive frames to prevent server-side timeout.

        Deepgram closes inactive connections after 10 seconds (NET-0001 error).
        Sending every 5 seconds stays within the recommended 3-5 second interval.
        """
        while True:
            await asyncio.sleep(5)
            if self._connection:
                try:
                    await self._connection.send_keep_alive(ListenV1KeepAlive(type="KeepAlive"))
                    logger.trace(f"{self}: Sent keepalive")
                except Exception as e:
                    logger.warning(f"{self}: Keepalive failed: {e}")

    async def _on_error(self, error):
        logger.warning(f"{self} connection error, will retry: {error}")
        await self.push_error(error_msg=f"{error}", exception=error)
        await self.stop_all_metrics()
        # Reconnection is handled automatically by the retry loop in
        # _connection_handler once start_listening() exits after the error.

    @traced_stt
    async def _handle_transcription(
        self, transcript: str, is_final: bool, language: Language | None = None
    ):
        """Handle a transcription result with tracing."""
        pass

    async def _on_message(self, message):
        if isinstance(message, ListenV1Results):
            if not message.channel or len(message.channel.alternatives) == 0:
                return
            is_final = message.is_final
            transcript = message.channel.alternatives[0].transcript
            language = None
            if message.channel.alternatives[0].languages:
                language = message.channel.alternatives[0].languages[0]
                language = Language(language)
            if is_final:
                # Check if this response is from a finalize() call.
                # Only mark as finalized when both we requested it AND Deepgram confirms it.
                from_finalize = getattr(message, "from_finalize", False) or False
                if from_finalize:
                    self.confirm_finalize()
                if len(transcript) > 0:
                    words = None
                    if self._settings.diarize:
                        words = [
                            (word.punctuated_word or word.word, word.speaker)
                            for word in message.channel.alternatives[0].words or []
                        ]
                    runs = self._diarized_runs(transcript, words)
                    # Report usage before the transcription frame so tracing can
                    # attach it to the STT span the frame closes.
                    await self.emit_stt_usage_metrics()
                    await self._push_transcription_runs(runs, language=language, result=message)
                    await self._handle_transcription(transcript, is_final, language)
                elif from_finalize:
                    # Deepgram's own endpointing already sent the transcript in
                    # a regular is_final, before it was asked to finalize, so
                    # the confirmation has no text to mark as finalized. Push it
                    # on its own: that finalizes those transcripts for the
                    # pipeline and reports the STT TTFB.
                    await self._push_transcription_finalized()
            elif len(transcript) > 0:
                # For interim transcriptions, just push the frame without tracing
                await self.push_frame(
                    InterimTranscriptionFrame(
                        transcript,
                        self._user_id,
                        time_now_iso8601(),
                        language,
                        result=message,
                    )
                )

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        """Process frames with Deepgram-specific handling.

        Args:
            frame: The frame to process.
            direction: The direction of frame processing.
        """
        await super().process_frame(frame, direction)

        if isinstance(frame, VADUserStoppedSpeakingFrame):
            # https://developers.deepgram.com/docs/finalize
            # Mark that we're awaiting a from_finalize response
            if self._connection:
                self.request_finalize()
                await self._connection.send_finalize(ListenV1Finalize(type="Finalize"))
                logger.trace(f"Triggered finalize event on: {frame.name=}, {direction=}")


@dataclass
class DeepgramSegmentedSTTSettings(BaseDeepgramSTTSettings):
    """Settings for :class:`DeepgramSegmentedSTTService`.

    Each setting is sent as the Deepgram query parameter of the same name,
    except ``diarize`` (see ``diarize_model``) and the local ``speaker_format``,
    and ``None`` leaves it out. Any other Deepgram pre-recorded query parameter
    can be passed through ``extra``.

    Parameters:
        detect_language: Detect the spoken language and transcribe in it,
            overriding ``language``. The detected language is reported on the
            transcript.
        diarize_model: The diarization model ``diarize`` turns on: ``"latest"``
            or a version such as ``"v2"``. Diarization is requested with this
            parameter alone, since Deepgram's ``diarize`` parameter selects its
            oldest model and is refused alongside ``diarize_model``.
        filler_words: Include filler words such as "uh" and "um".
    """

    detect_language: bool | NotGiven = field(default_factory=lambda: NOT_GIVEN)
    diarize_model: str | NotGiven = field(default_factory=lambda: NOT_GIVEN)
    filler_words: bool | NotGiven = field(default_factory=lambda: NOT_GIVEN)


def _query_values(value: Any) -> list[str]:
    """Encode a setting as query parameter values.

    A list becomes one value per item, sent as a repeated parameter, and a
    bool is spelled the way Deepgram expects (``true``/``false``).
    """
    items = value if isinstance(value, list) else [value]
    return [str(item).lower() if isinstance(item, bool) else str(item) for item in items]


class DeepgramSegmentedSTTService(SegmentedSTTService):
    """Deepgram speech-to-text service using the pre-recorded API.

    Transcribes each speech segment with one request to Deepgram's
    pre-recorded API (``POST /v1/listen``) instead of streaming audio over a
    WebSocket. It inherits from :class:`SegmentedSTTService`, which uses VAD
    events to buffer each utterance and calls :meth:`run_stt` once per segment
    with the audio as a WAV container. Transcripts are final only; there are
    no interim results.

    Settings are read for every request, so an update applies from the next
    segment.
    """

    Settings = DeepgramSegmentedSTTSettings
    _settings: Settings

    def __init__(
        self,
        *,
        api_key: str,
        aiohttp_session: aiohttp.ClientSession,
        base_url: str = "https://api.deepgram.com",
        sample_rate: int | None = None,
        tag: str | list[str] | None = None,
        mip_opt_out: bool | None = None,
        settings: Settings | None = None,
        ttfs_p99_latency: float | None = DEEPGRAM_SEGMENTED_TTFS_P99,
        **kwargs,
    ):
        """Initialize the Deepgram segmented STT service.

        Args:
            api_key: Deepgram API key for authentication.
            aiohttp_session: aiohttp ClientSession for HTTP requests.
            base_url: Base URL for the Deepgram API. Override for a regional
                endpoint (e.g. ``https://api.eu.deepgram.com``) or a
                self-hosted deployment.
            sample_rate: Audio sample rate in Hz. If not provided, uses the
                pipeline's rate.
            tag: Custom billing tag (str or list of str).
            mip_opt_out: Opt out of Deepgram's Model Improvement Program.
            settings: Runtime-updatable settings.
            ttfs_p99_latency: P99 latency from speech end to final transcript in
                seconds. Override for your deployment. See
                https://github.com/pipecat-ai/stt-benchmark
            **kwargs: Additional arguments passed to SegmentedSTTService.
        """
        default_settings = self.Settings(
            model="nova-3-general",
            language=Language.EN,
            detect_entities=False,
            detect_language=False,
            diarize=False,
            diarize_model="latest",
            dictation=False,
            filler_words=False,
            keyterm=None,
            keywords=None,
            language_hint=None,
            numerals=False,
            profanity_filter=None,
            punctuate=True,
            redact=None,
            redact_usage=None,
            replace=None,
            search=None,
            smart_format=False,
            version=None,
            speaker_format=None,
        )
        if settings is not None:
            # Sync the delta first: on a delta, an unset field is NOT_GIVEN, so a
            # matching extra key can still be promoted.
            settings = settings.copy()
            settings._sync_extra_to_fields()
            default_settings.apply_update(settings)
        default_settings._sync_extra_to_fields()

        super().__init__(
            sample_rate=sample_rate,
            ttfs_p99_latency=ttfs_p99_latency,
            settings=default_settings,
            **kwargs,
        )

        self._api_key = api_key
        self._session = aiohttp_session
        self._base_url = base_url.rstrip("/")
        self._tag = tag
        self._mip_opt_out = mip_opt_out

    def can_generate_metrics(self) -> bool:
        """Whether this service generates processing metrics.

        Returns:
            True. Each segment is a discrete request, so its duration is
            measured and reported.
        """
        return True

    async def _update_settings(self, delta: STTSettings) -> dict[str, Any]:
        """Apply a settings delta, promoting extra keys that name a setting."""
        if isinstance(delta, self.Settings):
            delta = delta.copy()
            delta._sync_extra_to_fields()
        changed = await super()._update_settings(delta)
        self._settings._sync_extra_to_fields()
        return changed

    def _query_params(self) -> list[tuple[str, str]]:
        """Build the request's query parameters from the current settings."""
        params: dict[str, Any] = {}
        for f in fields(self._settings):
            if f.name == "extra" or f.name.startswith("_"):
                continue
            if f.name in self.Settings.LOCAL_FIELDS:
                continue
            params[f.name] = getattr(self._settings, f.name)
        diarize = params.pop("diarize")
        diarize_model = params.pop("diarize_model")
        if diarize:
            params["diarize_model"] = diarize_model
        params["tag"] = self._tag
        params["mip_opt_out"] = self._mip_opt_out
        params.update(self._settings.extra)

        return [
            (name, encoded)
            for name, value in params.items()
            if is_given(value) and value is not None
            for encoded in _query_values(value)
        ]

    async def _transcribe(self, audio: bytes) -> dict:
        """POST an audio segment to the pre-recorded API and return the result.

        A request that fails on a dropped connection is sent once more.
        Deepgram closes an idle connection after about 5 s, so a request sent
        on a pooled connection as it closes can fail. aiohttp retries such a
        request itself only for idempotent methods (RFC 9112, section 9.3.1),
        which excludes POST; repeating this POST only transcribes the segment
        again, so it is retried here the same way. A failure to connect at all
        is not retried.

        Args:
            audio: Audio bytes in WAV format.

        Returns:
            The decoded JSON transcription result.

        Raises:
            aiohttp.ClientResponseError: If the API returns a non-200 status.
        """
        try:
            return await self._post_segment(audio)
        except aiohttp.ClientConnectorError:
            raise
        except (aiohttp.ServerDisconnectedError, aiohttp.ClientOSError) as e:
            logger.debug(f"{self}: connection dropped ({e}), retrying the segment")
            return await self._post_segment(audio)

    async def _post_segment(self, audio: bytes) -> dict:
        """Send one request for an audio segment and return the decoded result."""
        headers = {"Authorization": f"Token {self._api_key}", "Content-Type": "audio/wav"}
        async with self._session.post(
            f"{self._base_url}/v1/listen",
            params=self._query_params(),
            data=audio,
            headers=headers,
        ) as response:
            if response.status != 200:
                # The status rides on the exception so the framework can
                # classify the failure: a rejected key or setting leaves the
                # service unusable, a rate limit or a server error does not.
                raise aiohttp.ClientResponseError(
                    response.request_info,
                    response.history,
                    status=response.status,
                    message=await self._error_detail(response),
                )
            return await response.json()

    async def _error_detail(self, response: aiohttp.ClientResponse) -> str:
        """Build a readable message from a non-200 response.

        Deepgram reports errors as ``{"err_code", "err_msg", "request_id"}``;
        any other body is returned as is.
        """
        try:
            body = await response.json(content_type=None)
        except Exception:
            body = None
        if isinstance(body, dict) and (body.get("err_code") or body.get("err_msg")):
            detail = " - ".join(
                part for part in (body.get("err_code"), body.get("err_msg")) if part
            )
            if body.get("request_id"):
                detail += f" (request_id: {body['request_id']})"
            return detail
        return await response.text()

    def _result_language(self, channel: dict, alternative: dict) -> Language | None:
        """The language of a result: the one Deepgram detected, else the setting.

        A code that isn't a :class:`Language` (and the setting, which holds
        Deepgram's code) is returned as the raw string; Language is a StrEnum,
        so downstream handles either.
        """
        detected = channel.get("detected_language") or next(
            iter(alternative.get("languages") or []), None
        )
        if not detected:
            return cast("Language | None", assert_given(self._settings.language))
        try:
            return Language(detected)
        except ValueError:
            return cast("Language", detected)

    @traced_stt
    async def _handle_transcription(
        self, transcript: str, is_final: bool, language: Language | None = None
    ):
        """Handle a transcription result with tracing."""
        pass

    async def run_stt(self, audio: bytes) -> AsyncGenerator[Frame | None, None]:
        """Transcribe an audio segment using Deepgram's pre-recorded API.

        Args:
            audio: Audio bytes in WAV format (already converted by the base
                class).

        Yields:
            Frame: A TranscriptionFrame with the transcribed text, or an
            ErrorFrame on failure. Only non-empty transcriptions are yielded.
        """
        try:
            await self.start_processing_metrics()
            result = await self._transcribe(audio)
            await self.stop_processing_metrics()

            # Audio with no samples comes back with no channels at all.
            channels = result.get("results", {}).get("channels") or []
            alternatives = channels[0].get("alternatives") or [] if channels else []
            if not alternatives:
                return

            alternative = alternatives[0]
            text = (alternative.get("transcript") or "").strip()
            if not text:
                return

            language = self._result_language(channels[0], alternative)
            await self._handle_transcription(text, True, language)
            logger.debug(f"Transcription: [{text}]")

            words = None
            if self._settings.diarize:
                # Words carry punctuation only when punctuate or smart_format is on.
                words = [
                    (word.get("punctuated_word") or word.get("word", ""), word.get("speaker"))
                    for word in alternative.get("words") or []
                ]
            timestamp = time_now_iso8601()
            for speaker, run_text in self._diarized_runs(text, words):
                yield TranscriptionFrame(
                    run_text,
                    self._user_id,
                    timestamp,
                    language,
                    result=result,
                    speaker=speaker,
                )
        except aiohttp.ClientResponseError as e:
            # Its str() appends the request URL, whose query carries settings
            # such as keyterms; the message already names Deepgram's error.
            yield ErrorFrame(
                error=f"{self} transcription error: {e.status} {e.message}", exception=e
            )
        except TimeoutError as e:
            # A connection timeout's str() is the request URL, query included,
            # and the total timeout's is empty; the type says which one it was.
            yield ErrorFrame(error=f"{self} transcription error: {type(e).__name__}", exception=e)
        except Exception as e:
            yield ErrorFrame(error=f"{self} transcription error: {e}", exception=e)
