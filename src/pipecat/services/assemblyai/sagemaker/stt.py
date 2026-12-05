#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""AssemblyAI speech-to-text service for AWS SageMaker.

This module provides a Pipecat STT service that streams audio to an AssemblyAI
model package deployed from AWS Marketplace to a SageMaker endpoint. The
endpoint speaks AssemblyAI's v3 streaming protocol over SageMaker's HTTP/2
bidirectional streaming API.
"""

import asyncio
import json
import time
from dataclasses import dataclass, replace
from typing import Any
from urllib.parse import quote, urlencode

from loguru import logger

try:
    from aws_sdk_sagemaker_runtime_http2.models import (
        ResponseStreamEventInternalStreamFailure,
        ResponseStreamEventModelStreamError,
        ResponseStreamEventPayloadPart,
    )
except ModuleNotFoundError as e:
    logger.error(f"Exception: {e}")
    logger.error(
        'In order to use AssemblyAI on SageMaker, you need to `uv add "pipecat-ai[sagemaker]"`.'
    )
    raise ImportError(f"Missing module: {e}") from e

from pipecat.frames.frames import ErrorFrame
from pipecat.services.assemblyai.models import ErrorMessage, TurnMessage
from pipecat.services.assemblyai.stt import AssemblyAIStreamingSTTBase, AssemblyAISTTSettings
from pipecat.services.aws.sagemaker.bidi_client import (
    SageMakerBidiClient,
    classify_sagemaker_bidi_error,
)
from pipecat.services.stt_latency import ASSEMBLYAI_TTFS_P99
from pipecat.utils.errors import ErrorCategory
from pipecat.utils.network import exponential_backoff_time
from pipecat.utils.types import NOT_GIVEN, is_given

# The speech models AssemblyAI publishes as SageMaker model packages. An endpoint
# serves the model of the package deployed to it and refuses any other.
SAGEMAKER_SPEECH_MODELS = ("assemblyai-stt-3-7-realtime-agent", "universal-3-6-pro")

# Settings whose features run in AssemblyAI services a model package doesn't
# include. The endpoint refuses a session that turns any of them on.
UNSUPPORTED_SETTINGS = {
    "speaker_labels": "speaker diarization",
    "domain": "domain-specific (medical) correction",
    "voice_focus": "noise suppression",
}

# Longest ModelQueryString SageMaker accepts, URL-encoded.
MAX_MODEL_QUERY_STRING_CHARS = 2048

# Connection parameters AssemblyAI also accepts in an UpdateConfiguration
# message, so a query string too long for SageMaker sends them that way instead.
DEFERRABLE_PARAMS = ("prompt", "keyterms_prompt", "agent_context")

# What an AssemblyAI error code says about the failure. 3006 is invalid
# connection parameters, which the next session would repeat.
ERROR_CODE_CATEGORIES = {
    3005: ErrorCategory.SERVER,
    3006: ErrorCategory.INVALID_REQUEST,
    3009: ErrorCategory.RATE_LIMIT,
}

# SageMaker ends a bidirectional stream after 30 minutes.
SESSION_ROTATE_AFTER_SECS = 25 * 60

# A session that transcribes or stays open this long was working, so its end
# starts the reconnect attempts afresh.
STABLE_SESSION_SECS = 30.0

# How long to wait for SageMaker to open a session, connect retries included.
SESSION_START_TIMEOUT_SECS = 10.0

# How long a replaced session has to acknowledge its Terminate.
SESSION_TERMINATE_TIMEOUT_SECS = 5.0

# How long to wait for SageMaker to close a session's request stream.
SESSION_CLOSE_TIMEOUT_SECS = 2.0


@dataclass
class AssemblyAISageMakerSTTSettings(AssemblyAISTTSettings):
    """Settings for AssemblyAISageMakerSTTService.

    The fields of :class:`AssemblyAISTTSettings`. ``model`` must name the model
    of the package the endpoint serves, one of ``SAGEMAKER_SPEECH_MODELS``, and
    ``speaker_labels``, ``domain`` and ``voice_focus`` are not available: their
    features run in services a model package doesn't include.
    """

    pass


class AssemblyAISageMakerSTTService(AssemblyAIStreamingSTTBase):
    """AssemblyAI real-time speech-to-text on an AWS SageMaker endpoint.

    Streams audio to AssemblyAI-STT-3.7-Realtime-Agent or Universal-3.6 Pro,
    deployed to a SageMaker endpoint in your AWS account from AWS Marketplace.
    The endpoint speaks the same v3 streaming protocol as AssemblyAI's hosted
    API, so this service supports the same settings, turn detection modes and
    context carryover as :class:`AssemblyAISTTService`, except for the features
    a model package doesn't include (speaker labels, domain correction and
    voice focus).

    SageMaker ends a stream after 30 minutes, so the service opens a new session
    after a final transcript once a session has run 25 minutes. A session that
    ends unexpectedly is reopened, with backoff when sessions keep failing.

    Requirements:

    - AWS credentials with ``sagemaker:InvokeEndpointWithBidirectionalStream``
      on the endpoint (environment variables, AWS CLI configuration, or instance
      metadata)
    - An endpoint deployed from AssemblyAI's AWS Marketplace listing:
      https://www.assemblyai.com/docs/self-hosted/sagemaker/streaming

    Event handlers available:

    - on_connected: Called when a SageMaker session opens
    - on_disconnected: Called when the service closes its session
    - on_connection_error: Called when a session fails to open or the service
      gives up reopening one
    - on_end_of_turn(service, transcript): Called when AssemblyAI ends a turn

    Example::

        stt = AssemblyAISageMakerSTTService(
            endpoint_name="assemblyai-streaming",
            region="us-east-1",
            settings=AssemblyAISageMakerSTTService.Settings(
                model="assemblyai-stt-3-7-realtime-agent",
                keyterms_prompt=["Pipecat"],
            ),
        )
    """

    Settings = AssemblyAISageMakerSTTSettings
    _settings: Settings

    # Audio buffered while no session is open is sent in a burst once one
    # opens, so keep it short: the endpoint's HTTP/2 stream stalls on a burst
    # much faster than real time.
    _max_buffered_audio_ms = 1000

    def __init__(
        self,
        *,
        endpoint_name: str,
        region: str,
        sample_rate: int | None = None,
        encoding: str = "pcm_s16le",
        vad_force_turn_endpoint: bool = True,
        should_interrupt: bool = True,
        max_reconnect_attempts: int = 3,
        settings: Settings | None = None,
        ttfs_p99_latency: float | None = ASSEMBLYAI_TTFS_P99,
        **kwargs,
    ):
        """Initialize the AssemblyAI SageMaker STT service.

        Args:
            endpoint_name: Name of the SageMaker endpoint serving the AssemblyAI
                model package.
            region: AWS Region the endpoint is deployed in (e.g. "us-east-1").
            sample_rate: Audio sample rate in Hz. If None, uses the input sample
                rate from the start frame.
            encoding: Audio encoding format. Defaults to "pcm_s16le".
            vad_force_turn_endpoint: Whether Pipecat's VAD ends each turn, as for
                :class:`AssemblyAISTTService`. With the default True, each VAD
                stop sends a ForceEndpoint, and AssemblyAI-STT-3.7-Realtime-Agent
                runs in manual mode unless ``mode`` is set. With False,
                AssemblyAI's model ends turns and the service proposes them.
            should_interrupt: Whether to interrupt the bot when the user starts
                speaking with ``vad_force_turn_endpoint=False``. Passed along to
                the user turn strategies this service recommends; a user-supplied
                ``user_turn_strategies`` overrides it. Defaults to True.
            max_reconnect_attempts: How many times in a row to reopen a session
                that failed to open or ended soon after opening before giving
                up. Defaults to 3.
            settings: Runtime-updatable settings. ``model`` defaults to
                "assemblyai-stt-3-7-realtime-agent" and must name the model the
                endpoint serves.
            ttfs_p99_latency: P99 latency from speech end to final transcript in
                seconds. Override for your deployment.
            **kwargs: Additional arguments passed to the parent STTService.

        Raises:
            ValueError: If the settings name another model or turn on a feature
                the endpoint doesn't include.
        """
        default_settings = self._default_settings()
        if settings is not None:
            default_settings.apply_update(settings)

        if default_settings.model not in SAGEMAKER_SPEECH_MODELS:
            raise ValueError(
                f"model '{default_settings.model}' isn't available on SageMaker. Set the "
                f"model of the package the endpoint serves: one of "
                f"{', '.join(SAGEMAKER_SPEECH_MODELS)}."
            )
        for name, feature in UNSUPPORTED_SETTINGS.items():
            if getattr(default_settings, name):
                raise ValueError(
                    f"{name} isn't available on SageMaker: the model package doesn't "
                    f"include {feature}."
                )

        super().__init__(
            settings=default_settings,
            vad_force_turn_endpoint=vad_force_turn_endpoint,
            should_interrupt=should_interrupt,
            encoding=encoding,
            sample_rate=sample_rate,
            ttfs_p99_latency=ttfs_p99_latency,
            **kwargs,
        )

        self._endpoint_name = endpoint_name
        self._region = region
        self._max_reconnect_attempts = max_reconnect_attempts

        self._client: SageMakerBidiClient | None = None
        self._session_task: asyncio.Task | None = None
        self._rotation_task: asyncio.Task | None = None

        # Set while the service closes its session, so the session ending isn't
        # taken for a failure.
        self._disconnecting = False
        # Set while a new session replaces the current one.
        self._rotating = False
        # The session being replaced. Audio waits for its replacement, and it
        # stays open until it has ended its last turn.
        self._retiring_client: SageMakerBidiClient | None = None
        # A VAD stop that arrived while no session was open, to send to the
        # next one.
        self._pending_force_endpoint = False

        self._session_opened_at = 0.0
        self._session_transcribed = False

    def _classify_error(self, exception: Exception) -> ErrorCategory | None:
        """Classify a SageMaker session failure."""
        return classify_sagemaker_bidi_error(exception)

    async def _report_error(self, error: ErrorFrame, force_treat_as_permanent: bool = False):
        """Report a session failure to ``on_connection_error`` handlers and upstream."""
        await self._call_event_handler("on_connection_error", error.error)
        await self.push_error_frame(error, force_treat_as_permanent=force_treat_as_permanent)

    # ------------------------------------------------------------------
    # Transport
    # ------------------------------------------------------------------

    def _transport_is_open(self) -> bool:
        client = self._client
        return client is not None and client.is_active and client is not self._retiring_client

    async def _transport_send_audio(self, audio: bytes):
        await self._session_client().send_audio_chunk(audio)

    async def _transport_send_text(self, text: str):
        await self._session_client().send_text(text)

    def _session_client(self) -> SageMakerBidiClient:
        """Return the open session's client.

        Raises:
            RuntimeError: If no session is open.
        """
        if self._client is None:
            raise RuntimeError("No SageMaker session is open")
        return self._client

    def _model_query_string(self) -> tuple[str, dict[str, Any]]:
        """Build the session's ModelQueryString.

        A query string longer than SageMaker accepts sends the parameters
        AssemblyAI also takes in an UpdateConfiguration message that way instead.

        Returns:
            The URL-encoded query string, and the fields to send in an
            UpdateConfiguration before any audio, if any.

        Raises:
            ValueError: If the query string is too long even without them.
        """
        params = self._query_params()
        query = urlencode(params, quote_via=quote)
        deferred: dict[str, Any] = {}
        if len(query) > MAX_MODEL_QUERY_STRING_CHARS:
            for name in DEFERRABLE_PARAMS:
                if name in params:
                    value = params.pop(name)
                    # keyterms_prompt travels as JSON in the query string.
                    deferred[name] = json.loads(value) if name == "keyterms_prompt" else value
            query = urlencode(params, quote_via=quote)
            if len(query) > MAX_MODEL_QUERY_STRING_CHARS:
                raise ValueError(
                    f"The connection parameters are {len(query)} characters URL-encoded, "
                    f"more than the {MAX_MODEL_QUERY_STRING_CHARS} SageMaker accepts."
                )
        return query, deferred

    # ------------------------------------------------------------------
    # Session lifecycle
    # ------------------------------------------------------------------

    async def _connect(self):
        """Start the task that opens sessions and reads their messages."""
        self._disconnecting = False
        if self._session_task is None or self._session_task.done():
            self._session_task = self.create_task(self._session_task_handler())

    async def _disconnect(self):
        """End the open session and stop opening new ones.

        On an open session, sends any buffered audio and a termination message
        and waits for the acknowledgment before closing it.
        """
        self._disconnecting = True

        if self._rotation_task:
            await self.cancel_task(self._rotation_task)
            self._rotation_task = None

        if self._transport_is_open():
            # The session task sets the event on the acknowledgment, so it must
            # still be running while we wait.
            await self._terminate_session()

        if self._session_task:
            await self.cancel_task(self._session_task)
            self._session_task = None

        self._rotating = False
        self._pending_force_endpoint = False

        if self._retiring_client is not None:
            await self._close_client(self._retiring_client)
            self._retiring_client = None
        if self._client is not None:
            await self._close_client(self._client)
            await self._call_event_handler("on_disconnected")

    async def cleanup(self):
        """Close the session at teardown."""
        await super().cleanup()
        await self._disconnect()

    async def _session_task_handler(self):
        """Open sessions and read their messages until the service disconnects.

        A session that ends unexpectedly is replaced. Sessions that fail to open,
        or end before they were stable, are retried with backoff, and after
        ``max_reconnect_attempts`` of them in a row the service gives up.
        """
        failures = 0
        while not self._disconnecting:
            client = self._client
            if client is None:
                if failures > self._max_reconnect_attempts:
                    await self._report_error(
                        ErrorFrame(
                            f"{self} couldn't keep a SageMaker session open after "
                            f"{failures} attempts"
                        ),
                        force_treat_as_permanent=True,
                    )
                    return
                if failures:
                    await asyncio.sleep(exponential_backoff_time(failures, min_wait=1, max_wait=8))
                client = await self._open_session()
                if client is None:
                    failures += 1
                    if not self.is_usable:
                        return
                    continue

            await self._receive_session(client)
            rotation = self._rotation_task
            if rotation is not None and self._retiring_client is client:
                # The session being replaced ended before its Termination, while
                # its replacement may still be opening. Nothing more will come
                # from it, so the replacement needn't wait for one.
                self._termination_event.set()
                await asyncio.wait({rotation})
            replaced = self._client is not client
            stable = (
                replaced
                or self._session_transcribed
                or (time.monotonic() - self._session_opened_at >= STABLE_SESSION_SECS)
            )
            await self._close_client(client)
            if self._retiring_client is client:
                self._retiring_client = None
            if self._disconnecting or not self.is_usable:
                return
            if not replaced:
                logger.warning(f"{self} SageMaker session ended unexpectedly, reopening")
            failures = 0 if stable else failures + 1

    async def _open_session(self) -> SageMakerBidiClient | None:
        """Open a session and send it what must precede the audio.

        Returns:
            The open session's client, or None if the session didn't open.
        """
        try:
            query, deferred = self._model_query_string()
        except ValueError as e:
            await self._report_error(ErrorFrame(str(e), category=ErrorCategory.INVALID_REQUEST))
            return None

        # One client per session: streams that share an HTTP/2 connection can stall.
        client = SageMakerBidiClient(
            endpoint_name=self._endpoint_name,
            region=self._region,
            model_invocation_path="v3/ws",
            model_query_string=query,
        )
        self._termination_event.clear()
        try:
            await asyncio.wait_for(client.start_session(), timeout=SESSION_START_TIMEOUT_SECS)
        except Exception as e:
            reason = (
                f"no session within {SESSION_START_TIMEOUT_SECS:g}s"
                if isinstance(e, TimeoutError)
                else str(e)
            )
            await self._report_error(
                ErrorFrame(
                    f"Unable to open a session on SageMaker endpoint "
                    f"'{self._endpoint_name}': {reason} (see CloudWatch log group "
                    f"/aws/sagemaker/Endpoints/{self._endpoint_name})",
                    exception=e,
                )
            )
            return None

        self._client = client
        self._session_opened_at = time.monotonic()
        self._session_transcribed = False
        logger.debug(f"{self} opened a session on SageMaker endpoint '{self._endpoint_name}'")

        try:
            if deferred:
                await self._transport_send_text(
                    json.dumps({"type": "UpdateConfiguration", **deferred})
                )
            if self._pending_force_endpoint:
                self._pending_force_endpoint = False
                await self._send_buffered_chunks()
                await self._force_endpoint()
        except Exception as e:
            # The session task notices the session ending and replaces it.
            logger.warning(f"{self} failed to send to the new session: {e}")

        await self._call_event_handler("on_connected")
        return client

    async def _receive_session(self, client: SageMakerBidiClient):
        """Handle a session's messages until its stream ends.

        SageMaker can split a message across payload parts, marking all but the
        last ``PARTIAL``.
        """
        message = bytearray()
        try:
            while True:
                event = await client.receive_response()
                if event is None:
                    self._log_session_end(None)
                    return
                if isinstance(event, ResponseStreamEventPayloadPart):
                    part = event.value
                    if part.bytes_:
                        message.extend(part.bytes_)
                    if message and part.completion_state != "PARTIAL":
                        payload = bytes(message)
                        message.clear()
                        await self._handle_payload(payload)
                        if self._client is not client and self._termination_event.is_set():
                            # A replaced session is done once it has ended its
                            # last turn; its stream closes a few seconds later.
                            return
                elif isinstance(
                    event,
                    (ResponseStreamEventModelStreamError, ResponseStreamEventInternalStreamFailure),
                ):
                    self._log_session_end(event.value)
                    return
        except asyncio.CancelledError:
            raise
        except Exception as e:
            self._log_session_end(e)

    def _log_session_end(self, error: Exception | None):
        """Log how a session's stream ended.

        SageMaker reports every close of the stream as an error, the normal one
        after a Termination included.
        """
        if self._termination_event.is_set() or self._disconnecting:
            logger.debug(f"{self} SageMaker session closed")
        else:
            logger.warning(f"{self} SageMaker session closed: {error or 'stream ended'}")

    async def _handle_payload(self, payload: bytes):
        """Handle one message from the endpoint."""
        try:
            message = json.loads(payload.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            logger.warning(f"{self} received a non-JSON message: {payload[:200]!r}")
            return
        if isinstance(message, dict):
            await self._handle_message(message)

    async def _close_client(self, client: SageMakerBidiClient):
        """Close a session's request stream and forget the session."""
        try:
            await asyncio.wait_for(client.close_session(), timeout=SESSION_CLOSE_TIMEOUT_SECS)
        except Exception as e:
            logger.debug(f"{self} closing the SageMaker session failed: {e}")
        if self._client is client:
            self._client = None

    def _start_rotation(self):
        """Replace the session with a new one before SageMaker ends it."""
        if self._rotating or self._disconnecting or not self._transport_is_open():
            return
        logger.debug(f"{self} replacing the SageMaker session before its 30-minute limit")
        self._rotating = True
        self._rotation_task = self.create_task(self._rotate())

    async def _rotate(self):
        """Move the audio to a new session, then end the old one.

        Audio is held while the new session opens and goes to it once it does,
        so no speech is split between the two. The old session then ends, and
        the session task reads the new one once the old one's Termination
        arrives. If the new session doesn't open, the old one carries on.
        """
        old = self._client
        if old is None:
            return
        self._retiring_client = old
        try:
            if await self._open_session() is None:
                self._retiring_client = None
                return
            try:
                await old.send_text(json.dumps({"type": "Terminate"}))
                await asyncio.wait_for(
                    self._termination_event.wait(), timeout=SESSION_TERMINATE_TIMEOUT_SECS
                )
            except Exception as e:
                logger.warning(f"{self} the replaced SageMaker session didn't end cleanly: {e!r}")
                # Closing it ends the session task's read of it.
                await self._close_client(old)
        finally:
            self._rotating = False
            self._rotation_task = None

    # ------------------------------------------------------------------
    # Protocol
    # ------------------------------------------------------------------

    async def _force_endpoint(self):
        """End the current turn, or the first turn of the next session if none is open."""
        if self._transport_is_open():
            await super()._force_endpoint()
        elif (
            not self._disconnecting
            and self._session_task is not None
            and not self._session_task.done()
        ):
            self._pending_force_endpoint = True

    async def _handle_error(self, message: ErrorMessage):
        """Report an error AssemblyAI sent before closing the session."""
        await self.push_error(
            error_msg=f"AssemblyAI error {message.error_code}: {message.error}",
            category=ERROR_CODE_CATEGORIES.get(message.error_code),
        )

    async def _handle_transcription(self, message: TurnMessage):
        """Handle a Turn, replacing an old session once its turn is final."""
        self._session_transcribed = True
        await super()._handle_transcription(message)
        if (
            self._is_final_turn(message)
            and time.monotonic() - self._session_opened_at >= SESSION_ROTATE_AFTER_SECS
        ):
            self._start_rotation()

    async def _update_settings(self, delta: Settings) -> dict[str, Any]:
        """Apply a settings delta, leaving out what the endpoint can't serve.

        Args:
            delta: A settings delta with updated values.

        Returns:
            Dict mapping changed field names to their previous values.
        """
        if is_given(delta.model) and delta.model != self._settings.model:
            logger.warning(
                f"{self} ignoring model update: a SageMaker endpoint serves one model, "
                f"'{self._settings.model}' here."
            )
            delta = replace(delta, model=NOT_GIVEN)
        for name, feature in UNSUPPORTED_SETTINGS.items():
            value = getattr(delta, name)
            if is_given(value) and value:
                logger.warning(
                    f"{self} ignoring {name} update: the model package doesn't include {feature}."
                )
                delta = replace(delta, **{name: NOT_GIVEN})
        return await super()._update_settings(delta)
