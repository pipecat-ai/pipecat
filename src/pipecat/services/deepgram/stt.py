#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Deepgram speech-to-text service implementation."""

import asyncio
import json
import time
import urllib.parse
from collections.abc import AsyncGenerator
from dataclasses import dataclass, field, fields
from typing import Any, ClassVar, cast

import aiohttp
from loguru import logger
from websockets.protocol import State

from pipecat import version as pipecat_version
from pipecat.frames.frames import (
    ErrorFrame,
    Frame,
    InterimTranscriptionFrame,
    TranscriptionFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessorSetup
from pipecat.services.deepgram._errors import describe_refusal
from pipecat.services.settings import STTSettings
from pipecat.services.stt_latency import DEEPGRAM_SEGMENTED_TTFS_P99, DEEPGRAM_TTFS_P99
from pipecat.services.stt_service import SegmentedSTTService, WebsocketSTTService
from pipecat.transcriptions.language import Language
from pipecat.utils.deprecation import deprecated
from pipecat.utils.time import time_now_iso8601
from pipecat.utils.tracing.service_decorators import traced_stt
from pipecat.utils.types import NOT_GIVEN, NotGiven, assert_given, is_given

USER_AGENT = f"pipecat/{pipecat_version()}"

# Deepgram accepts a mid-stream ``Configure`` on ``/v1/listen`` only on its global
# endpoint and only for Nova-3 models.
CONFIGURE_HOST = "api.deepgram.com"
CONFIGURE_MODEL_PREFIX = "nova-3"

# Deepgram processes one ``Configure`` at a time and rejects another sent before
# the answer. One with no answer after this long is treated as lost, so it can't
# block every later update.
CONFIGURE_ACK_TIMEOUT_SECONDS = 5.0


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

    Parameters:
        endpointing: Endpointing sensitivity in ms, or ``False`` to disable.
        interim_results: Whether to emit interim transcriptions. Interim
            results are not split by speaker.
        utterance_end_ms: Silence duration in ms before an utterance-end event.
    """

    endpointing: Any | NotGiven = field(default_factory=lambda: NOT_GIVEN)
    interim_results: bool | NotGiven = field(default_factory=lambda: NOT_GIVEN)
    utterance_end_ms: int | None | NotGiven = field(default_factory=lambda: NOT_GIVEN)


def _websocket_base_url(base_url: str) -> str:
    """Turn a ``base_url`` into the WebSocket URL Deepgram's API is under.

    Preserves the security level the caller chose. Useful for air-gapped or
    private deployments where an insecure scheme is acceptable.

    Accepted inputs:
        - ``wss://`` or ``https://``: secure (``wss://``)
        - ``ws://`` or ``http://``: insecure (``ws://``)
        - Bare hostname (no scheme): secure
        - Unrecognized scheme: logs a warning and uses ``wss://``

    Args:
        base_url: Host with optional scheme, port, and path.

    Returns:
        The URL with a ``ws://`` or ``wss://`` scheme and no trailing slash.
    """
    known_schemes = ("wss://", "https://", "ws://", "http://")
    if "://" in base_url:
        scheme, host = base_url.split("://", 1)
        scheme += "://"
        if scheme not in known_schemes:
            logger.warning(f"Unrecognized scheme in base_url '{base_url}', defaulting to wss://")
    else:
        scheme = ""
        host = base_url

    insecure = scheme in ("ws://", "http://")
    return f"{'ws' if insecure else 'wss'}://{host.rstrip('/')}"


class DeepgramSTTService(WebsocketSTTService):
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
        live_keyterm_updates: bool | None = None,
        **kwargs,
    ):
        """Initialize the Deepgram STT service.

        Args:
            api_key: Deepgram API key for authentication.
            base_url: Deepgram API base URL, for a regional endpoint or a
                self-hosted deployment. ``http``/``ws`` schemes connect
                without TLS. Defaults to ``wss://api.deepgram.com``.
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
            live_keyterm_updates: Apply a ``keyterm`` change on Nova-3 models with a
                ``Configure`` message on the open connection instead of reconnecting.
                Defaults to None, which turns it on only for Deepgram's global
                endpoint (``api.deepgram.com``), the only one Deepgram documents
                support for. If Deepgram replies ``CONFIGURE_KEYTERMS_NOT_SUPPORTED``,
                the service reconnects to apply the change, and later changes
                reconnect too.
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
            # Deepgram closes a connection that gets no audio for 10 seconds,
            # so an idle one is sent a KeepAlive message every 3 to 4 seconds.
            keepalive_timeout=3.0,
            keepalive_interval=1.0,
            settings=default_settings,
            **kwargs,
        )

        self._api_key = api_key
        self._url = f"{_websocket_base_url(base_url or 'wss://api.deepgram.com')}/v1/listen"
        self._addons = addons
        self._encoding = encoding
        self._channels = channels
        self._multichannel = multichannel
        self._callback = callback
        self._callback_method = callback_method
        self._tag = tag
        self._mip_opt_out = mip_opt_out
        self._receive_task = None

        if live_keyterm_updates is None:
            live_keyterm_updates = urllib.parse.urlsplit(self._url).hostname == CONFIGURE_HOST
        self._live_keyterm_updates = live_keyterm_updates
        self._accepted_keyterm: Any = None
        self._configure_sent_keyterm: Any = None
        self._configure_sent_at: float | None = None
        self._has_pending_configure = False
        self._keyterm_reconnect_task: asyncio.Task | None = None

    def can_generate_metrics(self) -> bool:
        """Check if this service can generate processing metrics.

        Returns:
            True, as Deepgram service supports metrics generation.
        """
        return True

    async def _update_settings(self, delta: STTSettings) -> dict[str, Any]:
        """Apply a settings delta.

        A keyterm-only change goes out in a ``Configure`` when the connection
        supports it; any other connection change reconnects.
        """
        if isinstance(delta, self.Settings):
            delta = delta.copy()
            delta._sync_extra_to_fields()

        changed = await super()._update_settings(delta)

        if not changed:
            return changed

        # Sync extra to fields after the update so self._settings stays unambiguous
        if isinstance(self._settings, self.Settings):
            self._settings._sync_extra_to_fields()

        connection_fields = changed.keys() - self.Settings.LOCAL_FIELDS
        if connection_fields == {"keyterm"} and self._can_configure_keyterms():
            await self._send_keyterm_configure()
        elif connection_fields:
            await self._request_reconnect()

        return changed

    def _can_configure_keyterms(self) -> bool:
        return (
            self._live_keyterm_updates
            and str(self._settings.model).startswith(CONFIGURE_MODEL_PREFIX)
            and self._websocket is not None
            and self._websocket.state is State.OPEN
        )

    async def _send_keyterm_configure(self):
        """Send the current keyterms in a ``Configure``, or queue them behind the one in flight.

        https://developers.deepgram.com/docs/configure
        """
        if (
            self._configure_sent_at is not None
            and time.monotonic() - self._configure_sent_at < CONFIGURE_ACK_TIMEOUT_SECONDS
        ):
            self._has_pending_configure = True
            return
        assert self._websocket is not None
        self._has_pending_configure = False
        keyterm = self._settings.keyterm
        self._configure_sent_keyterm = keyterm
        self._configure_sent_at = time.monotonic()
        keyterms = [] if keyterm is None else _query_values(keyterm)
        try:
            await self._websocket.send(json.dumps({"type": "Configure", "keyterms": keyterms}))
        except Exception as e:
            logger.warning(f"{self}: Configure send failed, connection will reconnect: {e}")

    async def _on_configure_success(self):
        self._accepted_keyterm = self._configure_sent_keyterm
        await self._finish_configure()

    async def _on_configure_failure(self, message: dict):
        code = message.get("code", "unknown")
        description = message.get("description", "no description")
        if code == "CONFIGURE_ALREADY_PENDING":
            # Sent after an earlier Configure timed out; resend once that one is answered.
            logger.warning(f"{self}: Configure sent while another was pending; will resend")
            self._has_pending_configure = True
            return
        await self.push_error(error_msg=f"{self} Configure rejected: [{code}] {description}")
        if code == "CONFIGURE_KEYTERMS_NOT_SUPPORTED":
            self._live_keyterm_updates = False
            self._configure_sent_at = None
            self._has_pending_configure = False
            # The settings hold the latest keyterms, so the new connection's URL
            # applies them. The reconnect runs in its own task because it stops
            # this receive loop.
            if self._keyterm_reconnect_task is None or self._keyterm_reconnect_task.done():
                self._keyterm_reconnect_task = self.create_task(
                    self._request_reconnect(), name="keyterm_reconnect"
                )
            return
        if not self._has_pending_configure:
            # Deepgram kept its previous keyterms. Keep the settings in step, so a
            # later reconnect doesn't send the rejected ones.
            self._settings.keyterm = self._accepted_keyterm
        await self._finish_configure()

    async def _finish_configure(self):
        self._configure_sent_at = None
        if self._has_pending_configure and self._can_configure_keyterms():
            await self._send_keyterm_configure()

    async def setup(self, setup: FrameProcessorSetup):
        """Set up the service and connect.

        Args:
            setup: Configuration object containing setup parameters.
        """
        await super().setup(setup)
        await self._connect()

    async def run_stt(self, audio: bytes) -> AsyncGenerator[Frame | None, None]:
        """Send audio data to Deepgram for transcription.

        Audio that arrives while the connection is down is dropped; the receive
        loop reconnects in the background.

        Args:
            audio: Raw audio bytes to transcribe.

        Yields:
            Frame: None (transcription results come via WebSocket callbacks).
        """
        if self._websocket and self._websocket.state is State.OPEN:
            try:
                await self._websocket.send(audio)
            except Exception as e:
                logger.warning(f"{self}: send failed, connection will reconnect: {e}")
        yield None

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
            if self._websocket and self._websocket.state is State.OPEN:
                self.request_finalize()
                await self._websocket.send(json.dumps({"type": "Finalize"}))
                logger.trace(f"Triggered finalize event on: {frame.name=}, {direction=}")

    def _query_params(self) -> list[tuple[str, str]]:
        """Build the ``/v1/listen`` query parameters from the current settings."""
        s = self._settings
        params: list[tuple[str, str]] = []

        def add(name: str, value: Any):
            if is_given(value) and value is not None:
                params.extend((name, v) for v in _query_values(value))

        add("model", s.model)
        add("language", s.language)
        for f in fields(s):
            if f.name in ("model", "language", "extra") or f.name.startswith("_"):
                continue
            if f.name in self.Settings.LOCAL_FIELDS:
                continue
            add(f.name, getattr(s, f.name))

        # Init-only connection config
        add("encoding", self._encoding)
        add("channels", self._channels)
        add("multichannel", self._multichannel)
        add("sample_rate", self.sample_rate)
        add("callback", self._callback)
        add("callback_method", self._callback_method)
        add("tag", self._tag)
        add("mip_opt_out", self._mip_opt_out)

        # Any remaining values in extra (that didn't map to declared fields)
        for key, value in s.extra.items():
            add(key, value)

        for key, value in (self._addons or {}).items():
            add(key, value)

        return params

    async def _connect(self):
        """Connect and start the receive loop.

        The receive loop starts even when the connection fails: with no socket
        it goes straight to its reconnect path, which retries the connect.
        """
        await super()._connect()
        await self._connect_websocket()
        if not self._receive_task:
            self._receive_task = self.create_task(self._receive_task_handler(self._report_error))

    async def _disconnect(self):
        """Stop the receive loop, then close the connection."""
        await super()._disconnect()
        task, self._keyterm_reconnect_task = self._keyterm_reconnect_task, None
        if task and not task.done() and task is not asyncio.current_task():
            await self.cancel_task(task)
        if self._receive_task:
            await self.cancel_task(self._receive_task)
            self._receive_task = None
        await self._disconnect_websocket()

    async def _connect_websocket(self):
        try:
            if self._websocket and self._websocket.state is State.OPEN:
                return
            logger.debug(f"{self}: Connecting to Deepgram")
            query = urllib.parse.urlencode(self._query_params())
            connected_keyterm = self._settings.keyterm
            self._websocket = await self._websocket_connect(
                f"{self._url}?{query}",
                additional_headers={"Authorization": f"Token {self._api_key}"},
                user_agent_header=USER_AGENT,
            )
            self._accepted_keyterm = connected_keyterm
            self._configure_sent_at = None
            self._has_pending_configure = False
            request_id = None
            if self._websocket.response:
                request_id = self._websocket.response.headers.get("dg-request-id")
            logger.debug(f"{self}: Websocket connection initialized ({request_id=})")
            await self._call_event_handler("on_connected")
        except Exception as e:
            self._websocket = None
            refusal = describe_refusal(e)
            await self.push_error(
                error_msg=refusal or f"Unable to connect to Deepgram: {e}", exception=e
            )
            await self._call_event_handler("on_connection_error", refusal or f"{e}")

    async def _disconnect_websocket(self):
        ws = self._websocket
        try:
            if ws and ws.state is State.OPEN:
                logger.debug(f"{self}: Disconnecting from Deepgram")
                await ws.send(json.dumps({"type": "CloseStream"}))
                await ws.close()
        except Exception as e:
            await self.push_error(error_msg=f"Error closing websocket: {e}", exception=e)
        finally:
            # Only clear if no concurrent _connect has already replaced it.
            if self._websocket is ws:
                self._websocket = None
            await self._call_event_handler("on_disconnected")

    def _get_websocket(self):
        if self._websocket:
            return self._websocket
        raise Exception("Websocket not connected")

    async def _receive_messages(self):
        async for message in self._get_websocket():
            if not isinstance(message, str):
                continue
            try:
                data = json.loads(message)
            except json.JSONDecodeError:
                logger.warning(f"{self}: received non-JSON message: {message}")
                continue
            try:
                await self._on_message(data)
            except Exception as e:
                await self.push_error(error_msg=f"Error handling message: {e}", exception=e)

    async def _send_keepalive(self, silence: bytes):
        """Send Deepgram's KeepAlive message in place of silence, so it isn't billed."""
        if self._websocket is None:
            return
        await self._websocket.send(json.dumps({"type": "KeepAlive"}))

    @traced_stt
    async def _handle_transcription(
        self, transcript: str, is_final: bool, language: Language | None = None
    ):
        """Handle a transcription result with tracing."""
        pass

    async def _on_message(self, message: dict):
        match message.get("type"):
            case "ConfigureSuccess":
                await self._on_configure_success()
                return
            case "ConfigureFailure":
                await self._on_configure_failure(message)
                return
            case "Results":
                pass
            case _:
                return
        alternatives = (message.get("channel") or {}).get("alternatives") or []
        if not alternatives:
            return
        alternative = alternatives[0]
        is_final = bool(message.get("is_final"))
        transcript = alternative.get("transcript") or ""
        language = None
        if languages := alternative.get("languages"):
            language = Language(languages[0])
        if is_final:
            # Check if this response is from a finalize() call.
            # Only mark as finalized when both we requested it AND Deepgram confirms it.
            from_finalize = bool(message.get("from_finalize"))
            if from_finalize:
                self.confirm_finalize()
            if len(transcript) > 0:
                words = None
                if self._settings.diarize:
                    words = [
                        (word.get("punctuated_word") or word.get("word"), word.get("speaker"))
                        for word in alternative.get("words") or []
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
        headers = {
            "Authorization": f"Token {self._api_key}",
            "Content-Type": "audio/wav",
            "User-Agent": USER_AGENT,
        }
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
