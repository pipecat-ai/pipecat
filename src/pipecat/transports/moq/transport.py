#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""MOQ (Media over QUIC) transport implementation for Pipecat.

This module provides MoQ transport using the ``moq`` Python library
(`moq-rs <https://pypi.org/project/moq-rs/>`_) for the QUIC session,
discovery, subscription routing, and Opus encode/decode; this module
wires it into the pipecat frame pipeline. Each participant publishes an
audio track and an RTVI JSON transcript track under its own broadcast
path (``<namespace>/<participant_id>``) and subscribes to the peer's,
making MoQ a full bidirectional RTVI transport.
"""

import asyncio
import inspect
import re
import secrets
import time
from collections import deque
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from enum import IntEnum
from typing import Any, cast
from urllib.parse import urlsplit

import numpy as np
from loguru import logger
from pydantic import BaseModel, ConfigDict, model_validator

from pipecat.frames.frames import (
    CancelFrame,
    ClientConnectedFrame,
    EndFrame,
    Frame,
    InputAudioRawFrame,
    InputTransportMessageFrame,
    InterruptionFrame,
    OutputAudioRawFrame,
    OutputTransportMessageFrame,
    OutputTransportMessageUrgentFrame,
    StartFrame,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessorSetup
from pipecat.transports.base_input import BaseInputTransport
from pipecat.transports.base_output import BaseOutputTransport
from pipecat.transports.base_transport import BaseTransport, TransportParams
from pipecat.utils.asyncio.task_manager import BaseTaskManager
from pipecat.utils.deprecation import warn_deprecated
from pipecat.utils.errors import ErrorCategory

try:
    import moq
except ModuleNotFoundError as e:
    logger.error(f"Exception: {e}")
    logger.error("In order to use MOQ transport, you need to `pip install pipecat-ai[moq]`.")
    raise Exception(f"Missing module: {e}")

# UniFFI's generated bindings declare ``Error`` twice — the Exception
# subclass, then a plain namespace class for the variants — so static type
# checkers resolve it as a non-Exception type even though the Exception
# subclass is restored at runtime. Re-type it for use in ``except`` clauses.
_MoqError = cast("type[Exception]", moq.Error)


# 0.14 reset codes (moq-rs 0.14's shared moq-net registry) that mean "the
# peer is gone", not "something broke": the peer cancelled, its producer
# went away mid-track without finishing, or the handle was already closed.
# moq-rs 0.15 renumbered the registries, so a 0.14 peer's reset decodes to
# the wrong kind (stream 0 reads as Internal; 24 and 25 as unknown) and
# only the verbatim wire code identifies it. Stream code 0 is ambiguous
# with 0.15's own Internal; a 0.14 hangup is the common case, an 0.15
# internal error the rare one, so 0 reads as a hangup.
_LEGACY_NORMAL_CLOSE_CODES = frozenset({0, 24, 25})  # Cancel, Dropped, Closed
# Peer-gone additionally covers 0.14's refused-subscription codes,
# mirroring ``_PEER_GONE_KINDS``.
_LEGACY_PEER_GONE_CODES = _LEGACY_NORMAL_CLOSE_CODES | frozenset({13, 30})  # NotFound, Unroutable
# 0.14's Unauthorized session close. 0.15's session table decodes the same
# code as KEY_VALUE_FORMATTING, so ``moq.is_auth`` misses it.
_LEGACY_UNAUTHORIZED_CODE = 6

# Protocol close kinds (``Error.Protocol`` details) that mean the peer or
# its session ended cleanly.
_NORMAL_CLOSE_KINDS = frozenset(
    {
        moq.ProtocolKind.CANCEL,
        moq.ProtocolKind.SESSION_CLOSED,
        moq.ProtocolKind.GOING_AWAY,
    }
)

# Peer-gone additionally covers the peer's broadcast no longer being
# routable: a relay still announcing a path whose route died refuses the
# subscription with one of these.
_PEER_GONE_KINDS = _NORMAL_CLOSE_KINDS | frozenset(
    {
        moq.ProtocolKind.NOT_FOUND,
        moq.ProtocolKind.UNROUTABLE,
    }
)

# Normal-close reasons as moq-net renders them rather than a kind: moq-ffi
# renders an ``Error.Audio`` to a string, so what ended the audio track
# survives only as its message tail (``"moq: cancelled"``, ``"moq: dropped"``,
# ``"moq: no error"``). A relay cancels a subscription when the session
# publishing the broadcast ends, which includes a reconnecting peer replacing
# it with a fresh one; "no error" is a close with code 0, graceful by moq-net
# convention. Only the whole reason is matched, so an error that merely
# mentions cancellation still propagates.
_NORMAL_CLOSE_REASONS = frozenset({"dropped", "cancelled", "no error"})

# Remote reset codes inside a subsystem error message. A 0.14 peer's
# reset reaches moq-ffi 0.4 as an unregistered code, rendered "unknown
# code=N"; "remote error: code=N" is moq-ffi 0.2's rendering.
_REMOTE_CODE_RE = re.compile(r"(?:remote error: code|unknown code)=(\d+)")


def _error_message(exc: BaseException) -> str:
    """Message text of a moq subsystem error.

    UniFFI renders each error field with ``repr``, so a single string
    field arrives quoted (``Error.Audio("moq: dropped")`` prints as
    ``'moq: dropped'``); strip the quotes before matching.
    """
    msg = str(exc)
    if len(msg) >= 2 and msg[0] == msg[-1] == "'":
        msg = msg[1:-1]
    return msg


def _is_normal_close(exc: BaseException) -> bool:
    """Return True for the MoQ errors we see when the peer hangs up.

    A hangup surfaces at three levels, and all are the expected end of a
    session rather than a failure. ``Cancelled`` and ``Closed`` are typed
    bindings caught by ``moq.is_shutdown``. A session or stream close the
    peer sent arrives as an ``Error.Protocol`` whose details carry a
    normal-close kind. Finally the error can be raised locally by a
    subsystem, carrying the moq reason in its message — a browser that
    disconnects mid-call drops its microphone producer without finishing,
    and the bot's audio subscriber sees ``Error.Audio("moq: dropped")``;
    a relay that cancels the subscription when the peer's publishing
    session ends reads ``Error.Audio("moq: cancelled")``; a reset still
    in flight reads as ``"unknown code=n"`` (0.14's numbering is
    unregistered in 0.15's decode tables) or as ``"remote error: code=n"``.

    Callers log these at debug and skip the ``on_error`` handler instead
    of reporting ERROR + traceback.
    """
    if not isinstance(exc, _MoqError):
        return False
    if moq.is_shutdown(exc):
        return True
    details = moq.protocol_error(exc)
    if isinstance(details, moq.ProtocolError):
        # A 0.14 peer's reset carries the old registry's numbering; the
        # kind is decoded with 0.15's tables, so read the verbatim wire
        # code too.
        return details.kind in _NORMAL_CLOSE_KINDS or details.code in _LEGACY_NORMAL_CLOSE_CODES
    msg = _error_message(exc)
    if "webtransport error: closed" in msg or "session error" in msg and "closed" in msg:
        return True
    if msg.rsplit(":", 1)[-1].strip() in _NORMAL_CLOSE_REASONS:
        return True
    match = _REMOTE_CODE_RE.search(msg)
    return match is not None and int(match.group(1)) in _LEGACY_NORMAL_CLOSE_CODES


def _is_peer_gone(exc: BaseException) -> bool:
    """Return True when a peer subscription ended because the remote side left.

    When the peer closes its session (or the relay tears down its
    broadcast), the subscription being consumed fails with a protocol
    close whose kind says the session ended or the broadcast is no
    longer routed, or with a subsystem error carrying the remote reset
    (``"remote error: code=N"``). For the per-peer
    catalog/audio/transcript subscriptions that's the normal end of
    every call — treat it like a disconnect, not a transport failure.
    """
    if not isinstance(exc, _MoqError):
        return False
    details = moq.protocol_error(exc)
    if isinstance(details, moq.ProtocolError):
        return details.kind in _PEER_GONE_KINDS or details.code in _LEGACY_PEER_GONE_CODES
    msg = _error_message(exc)
    if "remote error" in msg:
        return True
    match = _REMOTE_CODE_RE.search(msg)
    if match is not None and int(match.group(1)) in _LEGACY_PEER_GONE_CODES:
        return True
    return _is_normal_close(exc)


def _is_unauthorized(exc: BaseException) -> bool:
    """Return True when the relay refused the token, at the dial or by closing the session.

    The relay accepts the QUIC connection before it checks the token, so
    a refused token arrives either as HTTP 401/403 on the dial or as the
    session closing with an ``Unauthorized`` protocol kind;
    ``moq.is_auth`` recognizes both. A 0.14 relay closes with the old
    registry's Unauthorized code, which 0.15's session table decodes as
    ``KEY_VALUE_FORMATTING``; the verbatim wire code identifies it.
    """
    if moq.is_auth(exc):
        return True
    details = moq.protocol_error(exc)
    return (
        isinstance(details, moq.ProtocolError)
        and details.code == _LEGACY_UNAUTHORIZED_CODE
        and details.kind == moq.ProtocolKind.KEY_VALUE_FORMATTING
    )


_moq_task_filter_installed = False


def _install_moq_task_exception_filter() -> None:
    """Chain a loop-level exception filter that swallows normal-close leaks.

    ``moq.Server`` spawns per-session tasks internally and doesn't await
    them; when the peer WebTransport closes those tasks exit with the
    normal-close ``Error.Protocol`` and, on garbage collection, asyncio
    prints a scary "Task exception was never retrieved" traceback. GC can
    fire well after our ``_run`` returns, so a scoped install/restore
    around ``_run`` misses it. Install once, permanently, on first
    ``_run`` — the filter only drops ``_is_normal_close`` errors and
    delegates everything else to the previously-installed handler, so
    leaving it in place is safe and idempotent across transport instances.
    """
    global _moq_task_filter_installed
    if _moq_task_filter_installed:
        return
    loop = asyncio.get_running_loop()
    previous = loop.get_exception_handler()

    def _filter(loop_, context):
        exc = context.get("exception")
        if exc is not None and _is_normal_close(exc):
            logger.debug(f"MOQ: swallowed unretrieved-task exception from a normal close: {exc}")
            return
        if previous is not None:
            previous(loop_, context)
        else:
            loop_.default_exception_handler(context)

    loop.set_exception_handler(_filter)
    _moq_task_filter_installed = True


DEFAULT_NAMESPACE = "pipecat"
DEFAULT_PARTICIPANT_ID = "response"
DEFAULT_PEER_ID = "request"
DEFAULT_AUDIO_OUT_TRACK = "bot-audio"
# Fixed-name JSON side-channel track (cf. ``catalog.json``). Carries RTVI
# events as a lossless, ordered append-log via moq's JSON stream helper —
# not the JSON *snapshot* helper, which collapses to the latest value and
# would drop events a slow consumer fell behind on. Not a catalog
# rendition, so the browser subscribes by this well-known name. The ``.z``
# suffix marks that the stream is compressed on the wire.
DEFAULT_TRANSCRIPT_TRACK = "transcript.json.z"

# Transport-level fields on every transcript record. The transcript is a
# single group that a subscriber always reads from its first record, so a
# reconnect on either side replays the whole log; these fields are how the
# subscriber drops what it has already seen (see ``_accept_peer_record``).
# ``seq`` counts records for the life of the publishing transport instance,
# across reconnects; ``epoch`` identifies that instance, so a fresh peer
# starts its own count instead of colliding with the previous one's
# watermark on the subscriber.
TRANSCRIPT_SEQ_FIELD = "seq"
TRANSCRIPT_EPOCH_FIELD = "epoch"

# Client-mode redial schedule: the delay before each attempt doubles from
# the first value up to the cap, and the outage as a whole is bounded by
# ``MOQParams.connection_timeout``. The cap is what the caller feels once
# the relay is back — a dial is one QUIC handshake, so it stays low.
_RECONNECT_BACKOFF_INITIAL_S = 0.5
_RECONNECT_BACKOFF_MAX_S = 2.0
# How many transcript records a redial replays before it yields to the
# event loop (see ``_rebuild_publish_side``).
_TRANSCRIPT_REPLAY_SLICE = 500
# A dropped connection ends the peer's subscriptions a beat before the
# session itself reports closed. After the subscriptions end, wait this long
# for the session before concluding the peer left a session that stayed up.
_SESSION_CLOSE_GRACE_S = 0.5
# A healthy session receives keepalive/ACK traffic every ~2.5-5s even when
# nothing is being published, so an inbound byte counter frozen this long
# means the network path is dead (see ``_session_stalled``). 3x the worst
# observed gap — a false trigger rebuilds a healthy session — yet half of
# QUIC's ~30s idle timeout.
_SESSION_STALL_POLL_S = 1.0
_SESSION_STALL_S = 15.0
# After subscribing to the peer's tracks, how long to wait for the first
# record or audio frame before treating the subscription as dead. A relay
# keeps announcing a path whose route died and serves nothing on it, so an
# announcement alone is not a sign of life; data is.
_PEER_DATA_GRACE_S = 5.0
# Idle gap in outbound audio writes past which the encoder epoch is
# re-anchored. Re-anchoring drops the encoder's pending samples and
# lookahead and publishes a discontinuity, so the threshold sits well
# above event-loop/TTS delivery jitter — a sub-threshold stall is
# absorbed as that much measured jitter in the player's delay floor —
# and well below any real turn gap.
_EPOCH_REANCHOR_MIN_GAP_S = 0.25
# How long to keep the session alive after the session-ending marker is
# published so the record reaches the wire before teardown cancels the
# connection task (see ``_publish_session_ending``). Well under any
# interactive perception threshold.
_SESSION_ENDING_SETTLE_S = 0.25

# Silence published on interruption to carry the epoch discontinuity
# to the player (see ``cut_audio``). One Opus frame's worth.
_AUDIO_CUT_SILENCE_S = 0.02

# Pin the Opus wire rate to its highest supported internal rate (Opus
# supports {8, 12, 16, 24, 48} kHz). Chrome's WebCodecs Opus decoder
# always emits AudioData at 48kHz regardless of the
# AudioDecoderConfig.sampleRate hint, so encoding at anything else
# creates a wire/playback rate mismatch on the browser side:
# @moq/watch's ring buffer is sized off the catalog rate, and if that
# disagrees with the AudioData rate the bot voice plays back
# octave-low at half speed. moq-rs handles the resampling from the
# pipeline rate up to this for us.
OPUS_SAMPLE_RATE = 48000


class _ConsumerFailure(Exception):
    """A failure reading the peer's tracks on a session that is still up.

    The caller decides how far a redial gets: a subscribe stream erroring is
    the peer's path through the relay, which only a fresh session resumes,
    while a fault of our own (a decode failure, say) would be met again on
    every attempt and ends the transport instead of starting an outage.
    """


async def _capture(coroutine):
    """Await ``coroutine`` and return ``(result, exception)`` instead of raising.

    The task manager logs and drops an exception its task raises, so a task
    whose failure the caller acts on hands it back as a value.
    """
    try:
        return await coroutine, None
    except asyncio.CancelledError:
        raise
    except Exception as e:
        return None, e


def _downmix_s16_to_mono(pcm: bytes, channels: int) -> bytes:
    """Downmix interleaved S16 PCM to mono by averaging channels.

    Used to compensate for the @moq/publish browser encoder publishing
    stereo even when the source mic is mono (the encoder defaults to
    the MediaStreamAudioSourceNode's channelCount=2 when the
    MediaStreamTrack doesn't expose channelCount in its settings).
    """
    samples = np.frombuffer(pcm, dtype=np.int16)
    if channels <= 1 or samples.size % channels != 0:
        return pcm
    frames = samples.size // channels
    summed = samples.reshape(frames, channels).astype(np.int32).sum(axis=1)
    out = np.clip(summed // channels, -32768, 32767).astype(np.int16)
    return out.tobytes()


class MOQTrackType(IntEnum):
    """Types of media tracks the transport surfaces in event callbacks."""

    AUDIO = 0x01
    VIDEO = 0x02
    DATA = 0x03


@dataclass
class MOQTrack:
    """Identifies a MOQ track for event callbacks.

    Parameters:
        broadcast_path: The full broadcast path (e.g. ``pipecat/response``).
        name: The track name (e.g. ``bot-audio``).
        track_type: The track media type.
    """

    broadcast_path: str
    name: str
    track_type: MOQTrackType = MOQTrackType.DATA

    @property
    def full_name(self) -> str:
        """Get the full track identifier."""
        return f"{self.broadcast_path}/{self.name}"


class MOQParams(TransportParams):
    """Configuration parameters for MOQ transport.

    Parameters:
        relay_url: Full relay URL, query string included,
            (e.g. ``https://relay.example.com:4080/moq?jwt=…``),
            If unset, the transport composes one from the constructor's
            ``host``/``port``/``path``. Ignored in serve mode.
        namespace: Top-level namespace shared by all participants.
        participant_id: This bot's id; the bot publishes under
            ``<namespace>/<participant_id>``. Defaults to ``response``,
            the direction the bot's own broadcast carries.
        peer_id: The id of the peer (browser/client) the bot subscribes
            to: ``<namespace>/<peer_id>``. Defaults to ``request``.
        response_path: Full broadcast path the bot publishes on (its
            responses), overriding ``<namespace>/<participant_id>``. Set
            this when the paths come from somewhere other than a shared
            namespace, e.g. a relay that routes on a path prefix and
            derives the bot's path from the peer's rather than
            rendezvousing both on a namespace.
        request_path: Full broadcast path the bot subscribes to (incoming
            requests), overriding ``<namespace>/<peer_id>``. See
            :attr:`response_path`.
        audio_out_track: Name of the bot's outgoing audio track.
        transcript_track: Name of the bot's outgoing transcript track. A
            fixed-name JSON stream track carrying RTVI messages as a
            lossless, ordered append-log (moq's ``publish_json_stream`` /
            ``subscribe_json_stream``, compression on), discovered by
            convention rather than via the catalog.
        verify_ssl: Verify the relay's TLS certificate. Client mode only.
        client_tls_cert: Path to a PEM-encoded client certificate chain to
            present when dialing. Client mode only, and only needed by a
            relay that authenticates its peers with mTLS. Independent of
            ``verify_ssl``, which verifies the relay's cert to us.
        client_tls_key: Path to the PEM-encoded private key matching
            ``client_tls_cert``. Both must be set for either to apply.
        client_tls_roots: Paths to PEM-encoded CA certificates to trust when
            verifying the relay, in addition to the system roots. Client
            mode only. Use this for a relay behind a private CA instead of
            turning ``verify_ssl`` off.
        client_tls_fingerprints: SHA-256 certificate fingerprints to accept
            when verifying the relay. Client mode only. Pins one specific
            certificate, which is what a self-signed relay needs -- a bot in
            serve mode publishes its own as
            :attr:`MOQTransport.cert_fingerprints` for exactly this. Again,
            an alternative to disabling ``verify_ssl``, not a companion.
        connection_timeout: How long, in seconds, the peer may be
            missing before the transport gives up on it. It bounds the
            wait for the peer to join and, in client mode, an outage,
            during which the transport redials the relay with backoff.
            When it expires, the transport fires
            ``on_client_disconnected`` for a peer it had seen, and
            pushes a permanent connectivity error if it has no session
            with the relay.
        serve: When ``True``, the bot binds its own UDP socket and accepts
            incoming MOQ sessions instead of dialing a relay.
        bind: Local UDP socket bind address. In serve mode it's the
            listen address (e.g. ``"[::]:4080"``), defaulting to
            ``"[::]:<port>"`` from the constructor's port. In client mode
            it's the source address to dial from; unset binds an
            ephemeral port.
        serve_bind: Serve-mode listen address.

            .. deprecated:: 1.8.0
                Use ``bind`` instead, which also covers client mode. Will be
                removed in 2.0.0.
        serve_tls_host: Hostname to use in the generated self-signed
            certificate when ``serve_tls_cert``/``serve_tls_key`` aren't
            provided. The browser pins this cert via its SHA-256
            fingerprint, so the value just needs to match what the
            browser sees in the URL (typically ``"localhost"``).
        serve_tls_cert: Path to a PEM-encoded TLS certificate chain.
            If unset alongside ``serve_tls_key``, a self-signed cert is
            generated on startup.
        serve_tls_key: Path to the PEM-encoded private key matching
            ``serve_tls_cert``.
        audio_out_sample_rate: Sample rate the bot publishes its audio
            at (Hz). Pipecat hands us audio at whatever rate the TTS
            produces; the library resamples to the nearest Opus-supported
            rate before encoding.
        audio_in_sample_rate: Sample rate the pipeline expects to receive
            user audio at (Hz). Decoded Opus is resampled to this rate
            before being pushed downstream.
        audio_in_max_latency_ms: How long :func:`subscribe_audio` will
            wait for a late frame before skipping ahead. Lower = more
            interactive (fewer fills, more drops on bad networks);
            higher = smoother audio with more glass-to-glass delay.
        audio_out_frame_ms: Opus frame duration for the bot's audio
            output. Must be 2, 5, 10, 20, 40, or 60. 20 ms is the
            real-time default.
        audio_out_max_buffer_ms: How far ahead of real-time the bot is
            allowed to write audio. The bot writes TTS faster than
            real-time with future-dated timestamps so the browser player
            (``@moq/watch``) can buffer and play at the encoded pace; this
            paces ``publish_audio`` so the in-flight buffer never grows
            past this many milliseconds. The player consumes whatever is
            in flight at 1x, so this also bounds how long a cancelled
            utterance keeps playing after an interruption (see
            :meth:`cut_audio`); keep it small for barge-in, larger for
            network-stall smoothing, and always under the player's drop
            ceiling (``MoqTransportOptions.audioBufferMaxMs``, 30s).
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    relay_url: str | None = None
    namespace: str = DEFAULT_NAMESPACE
    participant_id: str = DEFAULT_PARTICIPANT_ID
    peer_id: str = DEFAULT_PEER_ID
    response_path: str | None = None
    request_path: str | None = None
    audio_out_track: str = DEFAULT_AUDIO_OUT_TRACK
    transcript_track: str = DEFAULT_TRANSCRIPT_TRACK
    verify_ssl: bool = True
    client_tls_cert: str | None = None
    client_tls_key: str | None = None
    client_tls_roots: list[str] | None = None
    client_tls_fingerprints: list[str] | None = None
    connection_timeout: float = 60.0
    serve: bool = False
    bind: str | None = None
    serve_bind: str | None = None
    serve_tls_host: str = "localhost"
    serve_tls_cert: str | None = None
    serve_tls_key: str | None = None
    audio_out_sample_rate: int = 24000
    audio_in_sample_rate: int = 16000
    audio_in_max_latency_ms: int = 500
    audio_out_frame_ms: int = 20
    audio_out_max_buffer_ms: int = 2000

    @model_validator(mode="before")
    @classmethod
    def _carry_serve_bind(cls, data: Any) -> Any:
        """Accept the pre-1.8.0 ``serve_bind`` spelling of ``bind``.

        Pydantic ignores unknown fields by default, so without this a bot
        that pinned ``serve_bind`` would silently fall back to the default
        listen address rather than fail.
        """
        if isinstance(data, dict) and data.get("serve_bind") is not None:
            warn_deprecated(
                "`MOQParams.serve_bind` is deprecated since 1.8.0 and will be removed in "
                "2.0.0. Use `MOQParams.bind` instead.",
                stacklevel=3,
            )
            if data.get("bind") is None:
                data["bind"] = data["serve_bind"]
        return data


class MOQCallbacks(BaseModel):
    """Callback handlers bridging :class:`MOQTransportClient` to :class:`MOQTransport`.

    Decouples the moq-rs session/connection logic from pipecat's Frame
    pipeline: :class:`MOQTransportClient` only ever calls these, it never
    reaches into :class:`MOQInputTransport`/:class:`MOQOutputTransport` or
    pipecat frame types directly.

    Parameters:
        on_connected: Called when a MOQ session is established: the serve
            bind, or each session with the relay, the first and every
            redialed one.
        on_disconnected: Called when an established session ends, and when
            the transport stops without ever having had one. Client mode
            redials after it, so it does not mean the peer is gone.
        on_client_connected: Called when the peer's broadcast is announced.
        on_client_disconnected: Called when the peer is gone: its broadcast
            went away, or the session could not be re-established in time.
        on_track_subscribed: Called when a remote track subscription succeeds.
        on_error: Called when the underlying transport errors, with the
            message, the exception, the error category when it is known,
            and whether the transport can no longer do its job.
        on_audio_received: Called with decoded mono PCM audio from the peer's audio track.
        on_message_received: Called with each RTVI message from the peer's transcript stream.
    """

    on_connected: Callable[[], Awaitable[None]]
    on_disconnected: Callable[[], Awaitable[None]]
    on_client_connected: Callable[[], Awaitable[None]]
    on_client_disconnected: Callable[[], Awaitable[None]]
    on_track_subscribed: Callable[[MOQTrack], Awaitable[None]]
    on_error: Callable[[str, Exception, ErrorCategory | None, bool], Awaitable[None]]
    on_audio_received: Callable[[bytes, int], Awaitable[None]]
    on_message_received: Callable[[dict], Awaitable[None]]


class MOQTransportClient:
    """Owns the moq-rs QUIC session/connection for a single MOQ transport.

    Mirrors the ``<Provider>TransportClient`` pattern used by the other
    transports (e.g. ``DailyTransportClient``, ``SmallWebRTCClient``): it
    owns dialing/serving, the publish broadcast, and forwarding the
    peer's audio/transcript, and talks back to :class:`MOQTransport` only
    through ``callbacks`` — it has no knowledge of pipecat Frames or the
    input/output transports.
    """

    def __init__(
        self,
        params: MOQParams,
        url: str,
        bind: str | None,
        callbacks: MOQCallbacks,
    ):
        """Initialize the MOQ transport client.

        The publish broadcast and its transcript track are created here,
        synchronously, so the output processor can begin writing into
        them before the async session bring-up in :meth:`_run` finishes
        — otherwise the bot's first ~hundreds of ms of audio gets
        silently dropped while we're still dialing the relay.

        Args:
            params: MOQ configuration parameters.
            url: Full relay URL to dial in client mode.
            bind: Local UDP bind address (serve: listen address; client:
                source address, ephemeral if ``None``).
            callbacks: Event/data callbacks back to the owning transport.
        """
        self._params = params
        self._url = url
        # The query string can carry the relay token, so logs get the URL
        # without it.
        self._url_for_logs = urlsplit(url)._replace(query="", fragment="").geturl()
        self._bind = bind
        self._callbacks = callbacks

        self._connection_task: asyncio.Task | None = None
        # Shared task manager, wired in by the input/output processors'
        # setup() forwarding. Owns the serve-loop task in _run().
        self._task_manager: BaseTaskManager | None = None

        # `<namespace>/<id>` is a convenience layer over the paths: it only
        # works when both peers agree on a namespace up front. Callers whose
        # paths are assigned externally set them directly instead.
        self._broadcast_path = params.response_path or f"{params.namespace}/{params.participant_id}"
        self._peer_broadcast_path = params.request_path or f"{params.namespace}/{params.peer_id}"

        # Origins are local objects, so both are built here rather than in
        # ``_run()``: a broadcast is created ON its origin, and the publish
        # side has to exist before ``MOQOutputTransport.start()``. In serve
        # mode the two are the SAME origin — that shared origin is what
        # routes broadcasts between accepted sessions.
        self._publish_origin: moq.OriginProducer = moq.OriginProducer()
        self._subscribe_origin: moq.OriginProducer = (
            self._publish_origin if params.serve else moq.OriginProducer()
        )

        # Owned for the lifetime of this client. Created synchronously so
        # MOQOutputTransport.start() can publish_audio + write transcript
        # frames without racing with _run()'s async bring-up.
        self._publish_broadcast: moq.BroadcastProducer = self._publish_origin.create_broadcast(
            self._broadcast_path
        )
        # Lossless, ordered JSON append-log for RTVI (compression on). The
        # stream helper delivers every appended record in order — the
        # snapshot helper (publish_json_snapshot) would collapse to the
        # latest value and drop events a slow consumer fell behind on.
        self._transcript_out: moq.JsonStreamProducer = self._publish_broadcast.publish_json_stream(
            params.transcript_track, compression=True
        )
        # moq-rs 0.5 routes only announced broadcasts, and the announce
        # belongs after the last track a configuration creates. Audio off:
        # transcript is that track, announce now. Audio on:
        # ``open_audio_track`` announces after adding the audio track.
        if not params.audio_out_enabled:
            self._publish_broadcast.announce()
        # Audio track is opened lazily once the pipeline's output sample
        # rate is known (in :meth:`open_audio_track`). We stash the rate
        # because ``publish_audio`` uses it to convert byte length to
        # wall-clock duration for pacing.
        self._audio_out: moq.AudioProducer | None = None
        self._audio_out_sample_rate: int | None = None
        # Wall-clock target for the next publish_audio write. ``None``
        # means "reset" — the next write anchors to ``time.monotonic()``.
        self._publish_audio_clock: float | None = None
        # Monotonic presentation timestamp (microseconds) for the next
        # audio chunk, advanced by each chunk's duration. The browser
        # player uses these future-dated timestamps to buffer and pace
        # playback. Not reset on interruption — the player re-anchors on
        # its own (reset() on user-started-speaking).
        self._publish_pts_us: int = 0
        # Wall clock at pts 0, for re-anchoring the timeline across idle gaps.
        self._publish_pts_epoch: float | None = None
        # Uninterruptible audio already handed to moq, as (pacing-clock end,
        # PCM) per chunk. An interruption cut re-publishes the unplayed
        # remainder so protected audio survives the discontinuity (see
        # :meth:`cut_audio`). Entries whose end has passed are pruned on
        # each write.
        self._publish_protected: deque[tuple[float, bytes]] = deque()

        # Track consumers we created so disconnect() can cancel them.
        # Each entry has a sync .cancel() method that terminates any
        # pending await on the consumer.
        self._active_consumers: list = []

        self._cert_fingerprints: list[str] = []

        self._cleaned_up = False
        # Number of input/output transports currently holding the session
        # open. Both call :meth:`connect` on start and :meth:`stop`/
        # :meth:`cancel` on shutdown; the session is only actually torn
        # down once every holder has released it (see :meth:`_release`),
        # mirroring DailyTransportClient's join/leave counter.
        self._holders = 0
        # Monotonic moment the session-ending marker was published, if it
        # has been. The first holder to release the session publishes it
        # (see ``_release``); everything after — including ``disconnect`` —
        # only waits out the settle window, never re-publishes.
        self._session_ending_sent_at: float | None = None

        # Identifies this transport instance on its transcript records.
        self._epoch = secrets.token_hex(8)
        # Next record's ``seq``; spans reconnects because the stream does.
        self._next_seq = 0
        # Every record published, for replay into a redialed stream.
        self._transcript_log: list[dict] = []

        # Set while a redial replays the log into a new stream. A record
        # published mid-replay is only logged; the replay writes it in turn.
        self._transcript_replaying = False

        # Epoch of the peer's transcript records last seen; a new one
        # resets the watermark.
        self._peer_epoch: str | None = None
        # Dedupe watermark: highest peer ``seq`` accepted, kept across
        # redials.
        self._peer_last_seq = -1

        # Whether the peer's broadcast has been seen and not yet reported
        # gone. Cleared by ``_report_peer_gone``.
        self._peer_connected = False
        # Whether a dial has succeeded; a later dial is a redial.
        self._connected_once = False

        # Whether a session (or the serve bind) is up and reported
        # through ``on_connected``.
        self._session_up = False
        # Whether a session was _ever_ up.
        self._session_reported = False
        # When the peer went missing (monotonic): it has not joined yet, or
        # an outage is in progress. ``None`` while the peer is with us.
        # ``connection_timeout`` counts from here.
        self._peer_missing_since: float | None = None
        # Redials made while the peer has been missing; sets the backoff.
        self._redial_attempt = 0
        self._session_close_error: Exception | None = None
        # Whether current subscription to peer has delivered anything.
        self._peer_data_seen = False
        # Set when peer data arrives; wakes a waiter awaiting it.
        self._peer_data_event: asyncio.Event | None = None
        # Set by the peer's session-ending marker: its tracks are ending
        # because it is leaving, not because a relay between us failed.
        self._peer_goodbye = False

    async def setup(self, setup: FrameProcessorSetup):
        """Capture the task manager from the input/output processors.

        Both processors forward their setup here; we only need to store
        the reference once since they share the same task manager.
        """
        if self._task_manager is None:
            self._task_manager = setup.task_manager

    def connect(self):
        """Register a holder and start the MOQ session on the first call.

        Called by both :meth:`MOQInputTransport.setup` and
        :meth:`MOQOutputTransport.setup`, after ``setup()`` has wired in
        the task manager. Only the first call actually dials/serves;
        later calls just record another holder, balanced against
        :meth:`stop`/:meth:`cancel` releasing it.
        """
        self._holders += 1
        if self._connection_task is not None:
            return
        assert self._task_manager is not None, (
            "MOQTransportClient.setup() must run before connect(); "
            "input/output processors forward setup from their own setup()."
        )
        self._connection_task = self._task_manager.create_task(self._run(), "moq_run")

    # ------------------------------------------------------------------
    # Publishing helpers — called from the output transport.
    # ------------------------------------------------------------------

    def open_audio_track(self, sample_rate: int):
        """Open the bot's audio track via ``publish_audio``.

        Called by :meth:`MOQOutputTransport.setup` with the pipeline's
        output sample rate. No-op if the track is already open or audio
        output is disabled.
        """
        if self._audio_out is not None or not self._params.audio_out_enabled:
            return

        self._audio_out_sample_rate = sample_rate
        self._audio_out = self._publish_audio_track(sample_rate)
        # Announce broadcast to peers now that subscriber-needed tracks exist
        # (catalog via audio rendition above, transcript stream). moq-rs 0.5
        # requires explicit announce; until announced, broadcast is unroutable.
        self._publish_broadcast.announce()
        logger.debug(
            f"MOQ: publishing audio as Opus "
            f"(pipeline rate={sample_rate}Hz, opus rate={OPUS_SAMPLE_RATE}Hz, "
            f"frame={self._params.audio_out_frame_ms}ms, "
            f"track={self._params.audio_out_track!r})"
        )

    def _publish_audio_track(self, sample_rate: int) -> "moq.AudioProducer":
        """Open the bot's Opus audio track on the current publish broadcast."""
        return self._publish_broadcast.encode_audio(
            self._params.audio_out_track,
            moq.AudioEncoderInput(
                format=moq.AudioSampleFormat.S16,
                sample_rate=sample_rate,
                channels=1,
            ),
            moq.AudioEncoderOutput(
                codec=moq.AudioCodec.opus(),
                sample_rate=OPUS_SAMPLE_RATE,
                channels=None,
                bitrate=None,
                frame_duration_us=self._params.audio_out_frame_ms * 1000,
            ),
        )

    async def _rebuild_publish_side(self):
        """Replace the publish origin, broadcast and tracks before a redial.

        The origin carries the publisher identity the relay sees. A redial
        that re-announces under the identity of a publisher the relay still
        holds a dead route for leaves the path stuck on that route, while a
        new identity is parked until the dead route is reaped and then takes
        the path over. The transcript log is replayed into the new stream
        with its original ``seq`` and ``epoch``, so subscribers drop what
        they already have, and the audio track reopens at the same rate.

        The replay costs about 15 µs a record, so it yields to the event
        loop every ``_TRANSCRIPT_REPLAY_SLICE`` records rather than hold it
        for the whole log of a long call.
        """
        # The session that carried these is gone; finishing them is
        # best-effort tidiness.
        for producer in (self._audio_out, self._transcript_out, self._publish_broadcast):
            if producer is None:
                continue
            try:
                producer.finish()
            except Exception:
                pass
        self._publish_origin = moq.OriginProducer()
        self._publish_broadcast = self._publish_origin.create_broadcast(self._broadcast_path)
        self._transcript_out = self._publish_broadcast.publish_json_stream(
            self._params.transcript_track, compression=True
        )
        self._audio_out = None
        if self._audio_out_sample_rate is not None and self._params.audio_out_enabled:
            self._audio_out = self._publish_audio_track(self._audio_out_sample_rate)
        # Re-announce rebuilt broadcast (moq-rs 0.5 requires explicit
        # announce; see open_audio_track).
        self._publish_broadcast.announce()
        # By index against the live log: a record published while the
        # replay yields is only logged (see publish_transcript), and is
        # written from here, after the records before it.
        self._transcript_replaying = True
        try:
            replayed = 0
            while replayed < len(self._transcript_log):
                self._transcript_out.append(self._transcript_log[replayed])
                replayed += 1
                if replayed % _TRANSCRIPT_REPLAY_SLICE == 0:
                    await asyncio.sleep(0)
        finally:
            self._transcript_replaying = False

    def reset_audio_pacing(self):
        """Re-anchor the publish_audio pacing clock to wall-clock now.

        Called on InterruptionFrame (via :meth:`cut_audio`) so the next
        utterance plays immediately instead of waiting for the
        (now-cancelled) previous one to finish in pacing time.

        Part of the publish_audio pacing workaround; goes away once
        moq-rs exposes a flush primitive on ``AudioProducer``. See
        :meth:`publish_audio`.
        """
        self._publish_audio_clock = None

    async def cut_audio(self):
        """Stop the cancelled utterance on the player within a round trip.

        Called from :class:`MOQOutputTransport.process_frame` on
        InterruptionFrame. The browser flushes only its shallow playback
        ring on interruption; the cancelled utterance's write-ahead sits
        in its network buffer and keeps playing until an epoch
        discontinuity truncates it. ``reset_epoch`` reaches the wire
        with the next write, so after re-anchoring the pacing clock this
        publishes a short silence to carry the discontinuity immediately.

        The discontinuity drops *everything* the player has buffered, so
        the unplayed remainder of any uninterruptible audio already
        handed to moq is re-published right after the silence; the
        protected audio keeps playing while cancelled speech is cut
        (matching base_output, which preserves uninterruptible frames
        still in its queue).

        Runs concurrently with the output transport's audio task, which
        may be inside :meth:`publish_audio` with the next chunk. The
        drain, silence and replay therefore commit synchronously — no
        await from drain to last replayed write — so a concurrent chunk
        can only land after the whole cut, never inside it. The replayed
        remainder was already paced once, so skipping the pacing sleep
        overshoots the write-ahead cap by at most the cut silence.
        """
        had_audio = self._publish_audio_clock is not None
        protected = self._take_protected_remainder()
        self.reset_audio_pacing()
        if not had_audio or self._audio_out is None or not self._audio_out_sample_rate:
            return
        now = time.monotonic()
        samples = int(self._audio_out_sample_rate * _AUDIO_CUT_SILENCE_S)
        self._commit_audio(b"\x00\x00" * samples, now, interruptible=True)
        for chunk in protected:
            self._commit_audio(chunk, now, interruptible=False)

    def _take_protected_remainder(self) -> list[bytes]:
        """Drain the protected ledger, returning the unplayed audio.

        A chunk's entry carries the pacing-clock time its playback ends;
        the part of it past ``now`` hasn't played yet. The first live
        chunk may be mid-playback, so it is trimmed to its unplayed tail.
        """
        rate = self._audio_out_sample_rate
        entries = self._publish_protected
        self._publish_protected = deque()
        if not rate:
            return []
        now = time.monotonic()
        remainder = []
        for end, audio in entries:
            if end <= now:
                continue
            start = end - len(audio) / (rate * 2)
            if start < now:
                audio = audio[int((now - start) * rate) * 2 :]
            if audio:
                remainder.append(audio)
        return remainder

    async def publish_audio(self, audio: bytes, interruptible: bool = True):
        """Push a PCM chunk to the bot's audio track with real PTS, paced to a cap.

        The library does the Opus encode + resample inside the FFI, so we
        just write S16 PCM bytes.

        Each chunk is stamped with a monotonic presentation timestamp so
        the browser player (``@moq/watch``) can buffer the future-dated
        frames and play them at the encoded pace. ``AudioProducer.write()``
        is fire-and-forget, so to bound how far ahead the bot runs we pace
        the writes against a virtual clock: each call advances the clock by
        the chunk's audio duration, and we sleep until wall-clock is within
        ``audio_out_max_buffer_ms`` of it. The in-flight buffer is what a
        cancelled utterance keeps playing out of after an interruption
        (see :meth:`cut_audio`), so the cap bounds barge-in overhang; it
        must also stay under the player's drop ceiling
        (``MoqTransportOptions.audioBufferMaxMs``, 30s).

        Args:
            audio: S16 mono PCM at the track's sample rate.
            interruptible: Whether an interruption may cut this chunk.
                ``False`` records it in the protected ledger so
                :meth:`cut_audio` re-publishes its unplayed remainder.
        """
        if self._audio_out is None or not self._audio_out_sample_rate:
            return

        # Set `now` pre-sleep unless a reset lands mid-sleep, so late wake
        # leaves pacing clock on schedule.
        budget = self._params.audio_out_max_buffer_ms / 1000.0
        now = time.monotonic()
        if self._publish_audio_clock is not None:
            wait = self._publish_audio_clock - now - budget
            if wait > 0:
                await asyncio.sleep(wait)
                if self._audio_out is None:
                    return
                if self._publish_audio_clock is None:
                    now = time.monotonic()

        self._commit_audio(audio, now, interruptible=interruptible)

    def _commit_audio(self, audio: bytes, now: float, *, interruptible: bool):
        """Write a chunk to the audio track, advancing clock, pts and ledger.

        Synchronous on purpose: :meth:`cut_audio` commits its silence and
        replay through here so the cut can't interleave with a concurrent
        :meth:`publish_audio` (which awaits only in its pacing sleep,
        before committing).
        """
        audio_out = self._audio_out
        rate = self._audio_out_sample_rate
        if audio_out is None or not rate:
            return
        if self._publish_audio_clock is None or self._publish_audio_clock < now:
            # Writes resumed after idle (turn gap, interruption re-anchor).
            # Re-anchor encoder timeline: an un-anchored gap is measured as
            # jitter, published in the catalog, and sized into the browser
            # player's delay floor (5s user turn = 5s added playback delay,
            # compounding per turn).
            gap = None if self._publish_audio_clock is None else now - self._publish_audio_clock
            if gap is None or gap > _EPOCH_REANCHOR_MIN_GAP_S:
                audio_out.reset_epoch()
                # Carry the idle gap into the presentation timeline. The
                # player anchors pts to wall clock on the first frame and
                # holds that anchor while it buffers, so a timeline that
                # advances only by audio duration is short by every silence
                # between turns: each utterance plays late by the sum of the
                # gaps before it, and once the backlog passes the player's
                # `maxAge` the oldest groups are dropped. Never moves back,
                # so an interruption's cancelled lookahead keeps its place.
                if self._publish_pts_epoch is None:
                    self._publish_pts_epoch = now
                else:
                    self._publish_pts_us = max(
                        self._publish_pts_us,
                        int((now - self._publish_pts_epoch) * 1_000_000),
                    )
                logger.debug(
                    f"MOQ: audio epoch re-anchored after "
                    f"{'a fresh clock' if gap is None else f'a {gap:.3f}s gap'} "
                    f"(pts={self._publish_pts_us / 1e6:.3f}s)"
                )
            self._publish_audio_clock = now

        # Advance the virtual clock and the presentation timestamp by the
        # duration of this chunk. S16 = 2 bytes/sample, mono.
        duration_s = len(audio) / (rate * 2)
        self._publish_audio_clock += duration_s

        audio_out.write(moq.AudioFrame(timestamp_us=self._publish_pts_us, data=audio))
        self._publish_pts_us += int(duration_s * 1_000_000)

        # Keep the protected ledger current: drop chunks that have played
        # out, record this one if a cut must preserve it.
        played_out = time.monotonic()
        while self._publish_protected and self._publish_protected[0][0] <= played_out:
            self._publish_protected.popleft()
        if not interruptible:
            self._publish_protected.append((self._publish_audio_clock, audio))

    async def wait_for_audio_drain(self, jitter_buffer_margin_s: float = 0.3) -> None:
        """Block until the pacing clock catches up to wall-clock, then a bit more.

        ``publish_audio`` paces each write against ``_publish_audio_clock``,
        which tracks the presentation-time deadline of the last chunk
        written to the moq audio stream. When wall-clock reaches that
        value, the last audio chunk has (approximately) been consumed by
        the browser's player. Add a small margin for the client-side
        jitter buffer to drain past the final sample before the transport
        is torn down. (The session-ending marker does NOT wait for this —
        it is published before the drain, so the browser already knows
        the call is ending; see ``_publish_session_ending``.)

        No-op when no audio has been published yet or the clock has
        already caught up. Capped at ``audio_out_max_buffer_ms`` as a
        safety net so a bogus clock value can't stall shutdown.
        """
        if self._publish_audio_clock is None:
            return
        pending = self._publish_audio_clock - time.monotonic()
        if pending <= 0:
            return
        cap = self._params.audio_out_max_buffer_ms / 1000.0
        drain = min(pending, cap) + jitter_buffer_margin_s
        logger.debug(f"MOQ: draining {drain:.2f}s of buffered outbound audio before shutdown")
        await asyncio.sleep(drain)

    async def wait_for_audio_subscriber(self, timeout: float | None = None) -> bool:
        """Block until a subscriber is attached to the bot's audio track.

        Published audio is live media with no replay: whatever goes out before
        anyone subscribes is lost. RTVI ``client-ready`` can arrive before the
        peer has subscribed to the bot's audio, so a bot that speaks as soon as
        the client is ready waits here first.

        Args:
            timeout: Seconds to wait, or ``None`` to wait indefinitely.

        Returns:
            True when it is safe to speak: a subscriber is attached, or there
            is no audio track to wait on (audio output disabled, or the track
            not open yet). False when ``timeout`` passed with nobody
            subscribed.
        """
        producer = self._audio_out
        if producer is None:
            return True
        started = asyncio.get_running_loop().time()
        try:
            await asyncio.wait_for(producer.used(), timeout=timeout)
        except TimeoutError:
            logger.warning(f"MOQ: no subscriber on the bot audio track after {timeout:.0f}s")
            return False
        waited_ms = (asyncio.get_running_loop().time() - started) * 1000
        logger.debug(f"MOQ: audio subscriber attached after {waited_ms:.0f}ms")
        return True

    def publish_transcript(self, message: dict):
        """Append an RTVI message to the transcript JSON stream.

        The record is the message plus the ``seq`` and ``epoch`` fields a
        subscriber uses to drop replays (see ``TRANSCRIPT_SEQ_FIELD``); the
        message itself is not modified. The stream helper serializes and
        frames the record, appending it to the ordered log so no message
        is dropped.

        Args:
            message: The RTVI message dict.
        """
        record = dict(message)
        record[TRANSCRIPT_SEQ_FIELD] = self._next_seq
        record[TRANSCRIPT_EPOCH_FIELD] = self._epoch
        self._next_seq += 1
        self._transcript_log.append(record)
        if not self._transcript_replaying:
            self._transcript_out.append(record)

    @property
    def cert_fingerprints(self) -> list[str]:
        """SHA-256 fingerprints (hex) of the serving cert (server mode only).

        Populated once the bot has bound; empty in client mode or
        before :meth:`_run` has reached the listen step. Useful for
        telling a browser client which self-signed cert to pin.
        """
        return list(self._cert_fingerprints)

    # ------------------------------------------------------------------
    # Connection lifecycle.
    # ------------------------------------------------------------------

    async def _run(self):
        """Drive the MOQ session for the bot's lifetime.

        Serve mode binds once and accepts sessions until cancelled. Client
        mode dials the relay and redials when the session drops, within
        :attr:`MOQParams.connection_timeout` (see :meth:`_run_client`).
        Returns once the peer is gone, the transport has given up, or
        :meth:`disconnect` cancels it. ``on_disconnected`` fires on exit
        unless the session's end was already reported.

        The bot publishes its broadcast through ``publish_origin`` and
        consumes the peer's broadcast through a subscribe origin. In
        serve mode these are the same :class:`moq.OriginProducer` — the
        shared origin is what routes broadcasts between accepted
        sessions. In client mode they must be distinct: with a single
        shared origin, the relay's announcement of the peer broadcast
        lands in the consume origin — which is also the publish origin —
        so the client re-announces the peer's path as its own and the
        relay routes our subscription back to us, where no producer
        exists, killing it with ``Mux('... cancelled')``.
        """
        # Install the loop-level filter that swallows the normal-close
        # unretrieved-task warning from moq.Server's internal tasks.
        # Idempotent + permanent for the loop's lifetime — see the
        # helper's docstring for why we can't scope it to _run.
        _install_moq_task_exception_filter()

        try:
            if self._params.serve:
                await self._run_serve()
            else:
                await self._run_client()
        finally:
            self._audio_out = None
            self._cert_fingerprints = []
            if self._session_up or not self._session_reported:
                self._session_up = False
                await self._callbacks.on_disconnected()

    async def _report_session_up(self):
        """Fire ``on_connected`` for a session (or the serve bind) that is now up."""
        if not self._session_up:
            self._session_up = True
            self._session_reported = True
            await self._callbacks.on_connected()

    async def _report_session_down(self):
        """Fire ``on_disconnected`` for an established session that has ended."""
        if self._session_up:
            self._session_up = False
            await self._callbacks.on_disconnected()

    def _log_published(self):
        logger.debug(
            f"MOQ: published broadcast {self._broadcast_path!r} "
            f"(transcript: {self._params.transcript_track!r}, "
            f"audio: {self._params.audio_out_track!r})"
        )

    async def _run_serve(self):
        """Bind the serve socket, accept sessions, and forward the peer's tracks."""
        assert self._task_manager is not None, (
            "MOQTransportClient.setup() must run before _run(); "
            "input/output processors forward setup on the pipeline's first frame."
        )
        logger.debug(f"MOQ: serving {self._bind} as {self._broadcast_path}")
        try:
            async with self._make_transport(
                self._publish_origin, self._subscribe_origin
            ) as transport:
                server = cast(moq.Server, transport)
                self._cert_fingerprints = server.cert_fingerprints()
                logger.debug(
                    f"MOQ: bound on {server.local_addr} (cert sha256: {self._cert_fingerprints})"
                )
                self._log_published()
                await self._report_session_up()

                # Drive the accept loop in the background. serve() holds
                # each session task until the session closes, so memory
                # doesn't grow with past connections.
                serve_task = self._task_manager.create_task(server.serve(), f"{self}::moq_serve")
                try:
                    # Drive the subscribe side. The output side keeps
                    # writing frames into self._audio_out /
                    # self._transcript_out from whichever task is running
                    # the pipeline.
                    await self._consume_peer(self._subscribe_origin)
                finally:
                    await self._task_manager.cancel_task(serve_task)
        except asyncio.CancelledError:
            raise
        except Exception as e:
            if _is_normal_close(e):
                # The peer closed its session (or the bot did, via
                # disconnect()). Not an error: code=0 is a clean close,
                # expected at end-of-call.
                logger.debug(f"MOQ transport closed: {e}")
            else:
                await self._fail(e)
        finally:
            await self._report_peer_gone()

    async def _run_client(self):
        """Dial the relay and keep a session up until the peer is gone.

        A session that drops is redialed with backoff for as long as the
        peer may be missing (``connection_timeout``, see
        :meth:`_peer_wait_remaining`). So is a session a subscribe stream
        errored beneath: the relay is reachable either way, but only a
        fresh session can serve the peer's tracks again. A dial the relay
        refuses on authentication grounds ends the loop at once, since the
        same token would be refused again. When the loop gives up on a
        peer it had seen, that peer is reported disconnected first, so a
        bot's usual ``on_client_disconnected`` handling ends the call.
        """
        while True:
            error: Exception | None = None
            try:
                peer_left = await self._run_client_session()
            except asyncio.CancelledError:
                raise
            except _ConsumerFailure as e:
                cause = e.__cause__
                if not isinstance(cause, _MoqError):
                    await self._report_peer_gone()
                    await self._fail(cause if isinstance(cause, Exception) else e)
                    return
                # A subscribe stream failing beneath a live session is the
                # peer's path through the relay, not the session: a peer that
                # dropped uncleanly leaves a group range the relay cannot
                # serve, so the subscription a redial resumes at is errored
                # (moq-ffi renders it ``Error.Audio("moq: internal error")``)
                # until a fresh session starts. Drop this one for a new one,
                # as the served-nothing watchdog does.
                error = cause
                peer_left = False
                logger.warning(
                    f"MOQ: peer tracks errored on a live session ({cause}); "
                    f"dropping it for a fresh one"
                )
            except Exception as e:
                error = e
                peer_left = False

            if peer_left:
                await self._report_peer_gone()
                return

            if error is None:
                error = self._session_close_error
            if error is not None and _is_unauthorized(error):
                await self._report_peer_gone()
                await self._fail(error, category=self._auth_category(error))
                return

            remaining = self._peer_wait_remaining()
            if remaining <= 0:
                await self._report_peer_gone()
                gave_up = ConnectionError(
                    f"relay session not re-established within "
                    f"{self._params.connection_timeout:.0f}s"
                )
                gave_up.__cause__ = error
                await self._fail(gave_up, category=ErrorCategory.CONNECTIVITY, permanent=True)
                return

            self._redial_attempt += 1
            delay = min(
                _RECONNECT_BACKOFF_INITIAL_S * 2 ** (self._redial_attempt - 1),
                _RECONNECT_BACKOFF_MAX_S,
                remaining,
            )
            # The count opens at detection, not at the loss itself: a
            # relay that vanished without closing is noticed by the
            # traffic-stall watchdog (see _session_stalled), so this line
            # can trail the outage by up to _SESSION_STALL_S.
            logger.warning(
                f"MOQ: session lost ({error or 'closed'}); redialing in {delay:.1f}s "
                f"(attempt {self._redial_attempt}; "
                f"will keep redialing for up to {remaining:.0f}s)"
            )
            await self._report_session_down()
            await asyncio.sleep(delay)

    async def _run_client_session(self) -> bool:
        """Run one dialed session to its end.

        Returns:
            ``True`` when the peer is gone: it never appeared, it said
            goodbye, or its tracks ended and it did not reappear within
            ``connection_timeout`` on this session. ``False`` when the
            session itself closed, or when the peer is announced but its
            tracks keep ending or serve nothing, which is what a failed
            relay between the peers looks like: the caller redials with a
            fresh publisher. Raises what the dial raised, so the caller can
            tell a refused dial from a dropped session, and
            :class:`_ConsumerFailure` when reading the peer's tracks failed
            on a session that is still up.
        """
        assert self._task_manager is not None, (
            "MOQTransportClient.setup() must run before _run(); "
            "input/output processors forward setup on the pipeline's first frame."
        )
        # Fresh origins per dial: announcements belong to the session that
        # delivered them, and a redial must present a new publisher (see
        # _rebuild_publish_side).
        if self._connected_once:
            await self._rebuild_publish_side()
        subscribe_origin = moq.OriginProducer()
        logger.debug(f"MOQ: connecting to {self._url_for_logs} as {self._broadcast_path}")
        async with self._make_transport(self._publish_origin, subscribe_origin) as client:
            session = cast(moq.Client, client).session
            assert session is not None, "moq.Client exposes its session once connected"
            if self._connected_once:
                # The outage ends when the peer is back, not here: a relay
                # that accepts the dial and closes the session at once
                # must not restart the count (see _on_peer_available).
                logger.info(
                    f"MOQ: session re-established with {self._url_for_logs}; waiting for the peer"
                )
            else:
                self._connected_once = True
                self._log_published()
            await self._report_session_up()

            self._session_close_error = None
            self._peer_data_seen = False
            closed = self._task_manager.create_task(
                self._session_closed(session), f"{self}::moq_session_closed"
            )
            consume = self._task_manager.create_task(
                _capture(self._consume_peer(subscribe_origin)), f"{self}::moq_consume"
            )
            stalled = self._task_manager.create_task(
                self._session_stalled(session), f"{self}::moq_session_stalled"
            )
            try:
                done, _ = await asyncio.wait(
                    {closed, consume, stalled}, return_when=asyncio.FIRST_COMPLETED
                )
                if consume in done and closed not in done and stalled not in done:
                    await asyncio.wait({closed}, timeout=_SESSION_CLOSE_GRACE_S)
                if closed.done():
                    return False
                if stalled.done():
                    logger.warning(
                        f"MOQ: no inbound traffic for {_SESSION_STALL_S:.0f}s; "
                        f"treating the session as dead"
                    )
                    return False
                # The session is up, and the consume loop has decided or failed.
                peer_gone, failure = consume.result()
                if failure is not None:
                    raise _ConsumerFailure(str(failure)) from failure
                if peer_gone:
                    return True
                logger.warning("MOQ: dropping the session for a fresh one")
                return False
            finally:
                for task in (closed, consume, stalled):
                    if not task.done():
                        await self._task_manager.cancel_task(task)

    async def _session_closed(self, session: "moq.Session"):
        """Return when the session is closed by either side, however it closed."""
        try:
            await session.closed()
        except asyncio.CancelledError:
            raise
        except Exception as e:
            self._session_close_error = e
            logger.debug(f"MOQ: session closed: {e}")

    async def _session_stalled(self, session: "moq.Session"):
        """Return when the session's inbound byte counter stops moving.

        A healthy session receives keepalive/ACK traffic every few
        seconds even when nothing is being published, so a counter frozen
        for ``_SESSION_STALL_S`` means the network path is dead. QUIC
        itself only notices such a loss at its idle timeout (~30 s in
        moq-native, not tunable through moq-ffi); returning early is what
        starts the redial at the stall threshold instead. Never returns when the
        backend reports no counters (the WebSocket fallback), leaving
        ``session.closed()`` as the only signal.
        """
        stats = getattr(session, "stats", None)
        last: int | None = None
        last_changed = time.monotonic()
        while True:
            received: int | None = None
            if stats is not None:
                try:
                    received = stats().bytes_received
                except Exception as e:
                    logger.debug(f"MOQ: session.stats() raised: {e}")
                    stats = None
            if received is None:
                stats = None
                await asyncio.sleep(3600)
                continue
            if received != last:
                last = received
                last_changed = time.monotonic()
            elif time.monotonic() - last_changed >= _SESSION_STALL_S:
                return
            await asyncio.sleep(_SESSION_STALL_POLL_S)

    def _peer_wait_remaining(self) -> float:
        """Return the seconds left of ``connection_timeout`` for a missing peer.

        The count starts the first time this is asked while the peer is
        missing and runs until :meth:`_peer_is_back`, across redials and
        subscriptions, so none of them gets a fresh allowance.
        """
        now = time.monotonic()
        if self._peer_missing_since is None:
            self._peer_missing_since = now
        return self._params.connection_timeout - (now - self._peer_missing_since)

    def _peer_is_back(self):
        """Stop the ``connection_timeout`` count: the peer is with us."""
        self._peer_missing_since = None
        self._redial_attempt = 0

    async def _on_peer_available(self):
        """Record that the peer's broadcast is announced on the current session.

        The first time, the peer has joined, which is all a join takes: a
        client may hold its first message until it is ready to hear the
        bot. After that an announcement alone never ends an outage: a
        relay keeps announcing a path whose route died, and a relay that
        accepts a dial and closes the session at once would otherwise
        restart the count on every attempt. An outage ends when the
        peer's data flows again (see :meth:`_on_peer_data`).
        """
        self._peer_goodbye = False
        if not self._peer_connected:
            self._peer_connected = True
            self._peer_is_back()
            await self._callbacks.on_client_connected()

    async def _on_peer_data(self):
        """Record the first record or audio frame after a subscription to the peer.

        Data is the sign of life: it ends an outage in progress.
        """
        if self._peer_data_seen:
            return
        self._peer_data_seen = True
        if self._peer_data_event is not None:
            self._peer_data_event.set()
        if self._peer_missing_since is not None:
            logger.info("MOQ: peer data flowing again; outage over")
        self._peer_is_back()

    async def _report_peer_gone(self):
        """Fire ``on_client_disconnected`` once for a peer that had been seen."""
        if not self._peer_connected:
            return
        self._peer_connected = False
        await self._callbacks.on_client_disconnected()

    async def _fail(
        self,
        exc: Exception,
        *,
        category: ErrorCategory | None = None,
        permanent: bool = False,
    ):
        """Report a transport failure through ``on_error``.

        Args:
            exc: The failure.
            category: Why it failed, when known. A permanent category (a
                refused credential, say) marks the transport unusable on
                its own.
            permanent: Mark the transport unusable regardless of category,
                for a failure that will not clear by itself.
        """
        if category is None and not permanent:
            # Loguru ignores stdlib-style ``exc_info=``; ``opt(exception=...)``
            # is what captures the traceback.
            logger.opt(exception=exc).error(f"MOQ transport error: {exc}")
        else:
            logger.error(f"MOQ transport error: {exc}")
        await self._callbacks.on_error(str(exc), exc, category, permanent)

    @staticmethod
    def _auth_category(exc: Exception) -> ErrorCategory:
        """Map a refused token (see ``_is_unauthorized``) to its error category."""
        if isinstance(exc, moq.Error.Forbidden):
            return ErrorCategory.AUTHORIZATION
        return ErrorCategory.AUTHENTICATION

    def _make_transport(
        self,
        publish_origin: "moq.OriginProducer",
        subscribe_origin: "moq.OriginProducer",
    ):
        """Return the async-context-manager that owns the MOQ session.

        Client mode dials the relay; serve mode binds a local socket and
        accepts incoming sessions. See :meth:`_run` for why the origins
        are shared in serve mode but distinct in client mode.
        """
        if self._params.serve:
            # Serve mode always resolves a concrete listen address (the
            # constructor defaults it); only client mode leaves it None.
            assert self._bind is not None, "serve mode requires a bind address"
            tls_kwargs: dict = {}
            if self._params.serve_tls_cert and self._params.serve_tls_key:
                tls_kwargs["tls_cert"] = [self._params.serve_tls_cert]
                tls_kwargs["tls_key"] = [self._params.serve_tls_key]
            else:
                tls_kwargs["tls_generate"] = [self._params.serve_tls_host]
            return moq.Server(
                self._bind,
                publish=publish_origin,
                subscribe=subscribe_origin,
                **tls_kwargs,
            )

        # ``bind`` is optional here: unset dials from an ephemeral source
        # port; set pins a specific local address/port.
        client_tls: dict = {}
        if self._params.client_tls_cert and self._params.client_tls_key:
            client_tls["tls_cert"] = self._params.client_tls_cert
            client_tls["tls_key"] = self._params.client_tls_key
        if self._params.client_tls_roots:
            client_tls["tls_roots"] = self._params.client_tls_roots
        if self._params.client_tls_fingerprints:
            client_tls["tls_fingerprints"] = self._params.client_tls_fingerprints
        return moq.Client(
            self._url,
            tls_verify=self._params.verify_ssl,
            bind=self._bind,
            # This transport owns retry: ``_run_client`` redials with
            # backoff, a stall watchdog, and a fresh publisher per dial.
            # The library's own reconnect wraps a refused session's close
            # in a retry-timeout error, hiding the code
            # ``_is_unauthorized`` reads.
            reconnect=False,
            publish=publish_origin,
            subscribe=subscribe_origin,
            **client_tls,
        )

    async def _consume_peer(self, origin: "moq.OriginProducer") -> bool:
        """Wait for the peer broadcast and forward its audio and transcript tracks.

        Returns:
            ``True`` when the peer is gone from this session's point of
            view: it never appeared within ``connection_timeout``, it said
            goodbye, or its tracks ended and it did not reappear in time.
            ``False`` when this session should be dropped for a fresh one:
            the peer is announced but its tracks ended twice, or served
            nothing. Whether a gone peer is gone for good is the caller's
            call (see :meth:`_report_peer_gone`).

        In client mode the peer's tracks ending without its session-ending
        marker gets one more subscription on the same session. A peer that
        merely redialed re-announces within a moment and the second
        subscription carries on, which keeps two peers from redialing each
        other in a loop.

        Cancellation flows through the moq consumers themselves: every
        consumer we open is tracked in ``self._active_consumers`` so
        ``disconnect()`` can call ``.cancel()`` on it, which makes the
        relevant ``await`` return ``None`` cleanly. No bespoke race-with-
        an-event pattern needed.
        """
        consumer = origin.consume()
        retried = False
        while True:
            logger.debug(f"MOQ: waiting for peer broadcast {self._peer_broadcast_path!r}")
            announced = self._track(consumer.announced_broadcast(self._peer_broadcast_path))
            try:
                peer_broadcast = await asyncio.wait_for(
                    announced.available(), timeout=max(self._peer_wait_remaining(), 0)
                )
            except TimeoutError:
                logger.warning(
                    f"MOQ: peer broadcast {self._peer_broadcast_path!r} did not appear "
                    f"within {self._params.connection_timeout}s"
                )
                return True
            except (asyncio.CancelledError, StopAsyncIteration):
                return True

            logger.debug(f"MOQ: peer broadcast {self._peer_broadcast_path!r} available")
            # The subscription a peer joins on gets no silence watchdog: a
            # client may hold its first message until it is ready to hear
            # the bot. Every later subscription is checked.
            watchdog = not self._params.serve and self._peer_connected
            await self._on_peer_available()
            delivered = await self._forward_peer(peer_broadcast, watchdog)
            if self._params.serve or self._peer_goodbye:
                return True
            if watchdog and not delivered:
                logger.warning(
                    f"MOQ: peer broadcast {self._peer_broadcast_path!r} is announced but "
                    f"served nothing within {_PEER_DATA_GRACE_S:.0f}s"
                )
                return False
            if retried:
                return False
            retried = True
            logger.warning(
                "MOQ: peer tracks ended without a session-ending marker; "
                "subscribing again on this session"
            )

    async def _forward_peer(self, peer_broadcast: "moq.BroadcastConsumer", watchdog: bool) -> bool:
        """Pump the peer's tracks until they end; True when anything arrived.

        With ``watchdog`` a subscription that delivers nothing within
        ``_PEER_DATA_GRACE_S`` is cancelled, since a relay keeps announcing
        a path whose route died and serves nothing on it.
        """
        assert self._task_manager is not None, "MOQTransportClient.setup() must run before _run()"
        self._peer_data_seen = False
        self._peer_data_event = asyncio.Event()
        pumps = self._task_manager.create_task(
            _capture(self._forward_peer_tracks(peer_broadcast)), f"{self}::moq_peer_tracks"
        )
        waiter: asyncio.Task | None = None
        try:
            if watchdog:
                waiter = self._task_manager.create_task(
                    self._peer_data_event.wait(), f"{self}::moq_peer_data"
                )
                await asyncio.wait(
                    {pumps, waiter}, timeout=_PEER_DATA_GRACE_S, return_when=asyncio.FIRST_COMPLETED
                )
                if not pumps.done() and not self._peer_data_seen:
                    self._cancel_consumers()
            _result, failure = await pumps
        except asyncio.CancelledError:
            if not pumps.done():
                await self._task_manager.cancel_task(pumps)
            raise
        finally:
            if waiter is not None and not waiter.done():
                await self._task_manager.cancel_task(waiter)
            self._peer_data_event = None
        if failure is not None:
            raise failure
        return self._peer_data_seen

    async def _forward_peer_tracks(self, peer_broadcast: "moq.BroadcastConsumer"):
        """Run the peer audio pump and the peer transcript (RTVI) pump side by side.

        Both catch CancelledError internally; on disconnect,
        ``consumer.cancel()`` on their moq consumers makes each loop exit
        cleanly. ``return_exceptions=True`` so that if one raises, the
        other is still waited for instead of being left running as an
        orphaned task; the first real exception is then re-raised so
        callers see the same failure they would have without it.
        """
        results = await asyncio.gather(
            self._forward_peer_audio(peer_broadcast),
            self._forward_peer_transcript(peer_broadcast),
            return_exceptions=True,
        )
        for result in results:
            if isinstance(result, BaseException) and not isinstance(result, asyncio.CancelledError):
                raise result

    def _cancel_consumers(self):
        """Cancel every tracked moq consumer so its pending ``await`` returns."""
        for c in self._active_consumers:
            try:
                c.cancel()
            except Exception as e:
                logger.debug(f"MOQ: consumer.cancel() raised: {e}")
        self._active_consumers.clear()

    async def _forward_peer_audio(self, peer_broadcast: "moq.BroadcastConsumer"):
        """Read the catalog, subscribe to the first audio track, pump PCM."""
        if not self._params.audio_in_enabled:
            return

        # @moq/publish.Broadcast publishes an initial catalog before the
        # mic permission resolves, so the first frame typically has no
        # audio. Wait for an update that does — the catalog subscription
        # is an async iterator that emits each refresh — capped so we
        # don't hang forever if the peer never adds audio at all. The
        # subscribe itself is inside the guard: a relay still announcing a
        # path whose route died refuses the subscription as the peer's
        # tracks ending, not as a transport failure.
        catalog = None
        try:
            catalog_sub = self._track(await peer_broadcast.subscribe_catalog())
            async with asyncio.timeout(self._params.connection_timeout):
                async for next_catalog in catalog_sub:
                    if next_catalog.audio:
                        catalog = next_catalog
                        break
                    logger.debug(
                        f"MOQ: peer catalog has no audio yet "
                        f"(video={list(next_catalog.video)}); waiting for refresh"
                    )
        except (asyncio.CancelledError, StopAsyncIteration):
            return
        except _MoqError as e:
            if not _is_peer_gone(e):
                raise
            logger.debug(f"MOQ: peer catalog subscription ended: {e}")
            return
        except TimeoutError:
            logger.warning(
                f"MOQ: peer broadcast never advertised audio within "
                f"{self._params.connection_timeout}s"
            )
            return

        if catalog is None or not catalog.audio:
            logger.warning("MOQ: peer closed before publishing audio in catalog")
            return

        track_name, audio = next(iter(catalog.audio.items()))
        if audio.codec != "opus":
            logger.warning(
                f"MOQ: peer audio codec {audio.codec!r} != opus; subscribe may fail. Skipping."
            )
            return

        target_rate = self._params.audio_in_sample_rate
        # The moq-rs Opus decoder (as of 0.2.17) won't remap channels.
        # `@moq/publish`'s browser-side encoder tends to publish stereo
        # even when the source MediaStreamTrack reports mono, because
        # `MediaStreamAudioSourceNode.channelCount` defaults to 2 and
        # the encoder falls back to that when `track.getSettings()`
        # omits `channelCount` (common on macOS). We decode at the
        # source channel count and downmix in Python below.
        source_channels = audio.channel_count
        logger.debug(
            f"MOQ: subscribing to peer audio {track_name!r} "
            f"(source rate={audio.sample_rate}Hz, channels={source_channels}, "
            f"output rate={target_rate}Hz, "
            f"max_latency_ms={self._params.audio_in_max_latency_ms})"
        )
        await self._callbacks.on_track_subscribed(
            MOQTrack(
                broadcast_path=self._peer_broadcast_path,
                name=track_name,
                track_type=MOQTrackType.AUDIO,
            ),
        )

        try:
            consumer = self._track(
                await peer_broadcast.decode_audio(
                    track_name,
                    audio,
                    moq.AudioDecoderOutput(
                        format=moq.AudioSampleFormat.S16,
                        sample_rate=target_rate,
                        channels=source_channels,
                        max_age_us=self._params.audio_in_max_latency_ms * 1000,
                    ),
                )
            )
            async for frame in consumer:
                if frame.data:
                    await self._on_peer_data()
                    pcm = frame.data
                    if source_channels > 1:
                        pcm = _downmix_s16_to_mono(pcm, source_channels)
                    await self._callbacks.on_audio_received(pcm, target_rate)
        except asyncio.CancelledError:
            pass
        except _MoqError as e:
            if not _is_peer_gone(e):
                raise
            logger.debug(f"MOQ: peer audio subscription ended: {e}")

    async def _forward_peer_transcript(self, peer_broadcast: "moq.BroadcastConsumer"):
        """Subscribe to the peer's transcript stream and forward RTVI messages inbound.

        Symmetric with the bot's own ``transcript`` stream (see
        :meth:`publish_transcript`): the client appends each RTVI message
        as a record on the JSON stream; the ``subscribe_json_stream``
        consumer yields them, already parsed, in order — every message,
        losslessly. Delivered via :attr:`MOQCallbacks.on_message_received`,
        which :class:`MOQTransport` wires to push an
        :class:`InputTransportMessageFrame` into the pipeline, handled by
        :class:`~pipecat.processors.frameworks.rtvi.RTVIProcessor` the same way as any other transport. This
        is what lets ``client-ready`` (for protocol version negotiation),
        typed text input, function-call results, and any other
        client→server RTVI traffic reach the bot over MoQ.
        """
        track_name = self._params.transcript_track
        logger.debug(f"MOQ: subscribing to peer transcript {track_name!r}")
        dropped = 0
        try:
            consumer = self._track(
                await peer_broadcast.subscribe_json_stream(track_name, compression=True)
            )
            async for record in consumer:
                if not isinstance(record, dict):
                    logger.warning(
                        f"MOQ: expected RTVI object on transcript stream, got {type(record).__name__}"
                    )
                    continue
                await self._on_peer_data()
                message = self._accept_peer_record(record)
                if message is None:
                    dropped += 1
                    continue
                if message.get("label") == "moq-transport":
                    # Intra-transport signals never reach the pipeline. The
                    # peer's session-ending marker says its tracks are about
                    # to end because it is leaving.
                    if message.get("type") == "session-ending":
                        self._peer_goodbye = True
                    continue
                await self._callbacks.on_message_received(message)
        except asyncio.CancelledError:
            pass
        except _MoqError as e:
            if not _is_peer_gone(e):
                raise
            logger.debug(f"MOQ: peer transcript subscription ended: {e}")
        finally:
            if dropped:
                logger.debug(f"MOQ: dropped {dropped} replayed transcript record(s) from the peer")

    def _accept_peer_record(self, record: dict) -> dict | None:
        """Return the RTVI message in a peer transcript record, or ``None`` for a replay.

        Records carry ``seq`` and ``epoch`` (see ``TRANSCRIPT_SEQ_FIELD``). A
        record at or below the last ``seq`` seen for the current ``epoch``
        has already been delivered. A different ``epoch`` is a new peer
        instance whose count starts over. A record without ``seq`` comes
        from a peer that predates the fields and is delivered as is.

        Args:
            record: The parsed record from the peer's transcript stream.

        Returns:
            The message with the transport fields removed, or ``None``.
        """
        seq = record.get(TRANSCRIPT_SEQ_FIELD)
        if not isinstance(seq, int) or isinstance(seq, bool):
            return record
        epoch = record.get(TRANSCRIPT_EPOCH_FIELD)
        if epoch != self._peer_epoch:
            self._peer_epoch = epoch
            self._peer_last_seq = -1
        if seq <= self._peer_last_seq:
            return None
        self._peer_last_seq = seq
        return {
            k: v
            for k, v in record.items()
            if k not in (TRANSCRIPT_SEQ_FIELD, TRANSCRIPT_EPOCH_FIELD)
        }

    def _track(self, consumer):
        """Remember a consumer so ``disconnect()`` can cancel it.

        Each moq consumer (announced-broadcast, catalog, track, audio,
        media) exposes a synchronous ``.cancel()`` that terminates any
        in-flight ``await``. Tracking them lets us tear down a session
        without racing on an external cancel event.
        """
        self._active_consumers.append(consumer)
        return consumer

    def _publish_session_ending(self):
        """Publish the intra-transport ``session-ending`` marker, exactly once.

        The marker tells the browser-side MoQ transport the call is over:
        stop reconnecting, drain the jitter buffer, close the audio
        decoder cleanly — without that heads-up, WebTransport just
        vanishes underneath Chrome's WebCodecs decoder and can crash the
        renderer ("Aw snap"). It is published the moment the first holder
        releases the session (see :meth:`_release`), before any audio
        drain: everything between that release and full teardown — the
        paced drain alone can run to ``audio_out_max_buffer_ms`` — is
        invisible to the browser, which otherwise sits on a call that is
        already over with no way to tell.
        """
        if self._session_ending_sent_at is not None:
            return
        self._session_ending_sent_at = time.monotonic()
        try:
            if getattr(self, "_transcript_out", None) is not None:
                self.publish_transcript({"label": "moq-transport", "type": "session-ending"})
        except Exception as e:
            logger.debug(f"MOQ: could not send session-ending notification: {e}")

    async def disconnect(self):
        """Disconnect from the MOQ relay.

        Tears the session down: finishes the published tracks, cancels
        the open consumers and the connection task. The ``session-ending``
        notification itself is published by the first holder release (see
        :meth:`_publish_session_ending`); here we only wait out whatever
        is left of its settle window so the record reaches the wire
        before the connection task is cancelled.
        """
        self._publish_session_ending()
        settle = _SESSION_ENDING_SETTLE_S - (time.monotonic() - (self._session_ending_sent_at or 0))
        if settle > 0:
            await asyncio.sleep(settle)

        # Cancel any open consumers so their async iterations terminate.
        self._cancel_consumers()

        # Finish what we published before dropping it. ``finish()`` on the
        # audio track flushes samples still inside the encoder, and
        # finishing the broadcast unannounces it — a dropped producer is
        # instead lingered by the origin, so the relay keeps advertising a
        # dead bot to anyone browsing the namespace until it expires.
        # Tracks first, then the broadcast that carries them.
        for producer, what in (
            (self._audio_out, "audio track"),
            (self._transcript_out, "transcript stream"),
            (self._publish_broadcast, "broadcast"),
        ):
            if producer is None:
                continue
            try:
                producer.finish()
            except Exception as e:
                logger.debug(f"MOQ: finishing the {what} raised: {e}")
        self._audio_out = None

        if self._connection_task is not None and self._task_manager is not None:
            await self._task_manager.cancel_task(self._connection_task)
            self._connection_task = None

    async def cleanup(self):
        """Unconditionally tear down the underlying MOQ connection.

        Called as a last-resort safety net from
        :class:`MOQInputTransport.cleanup`/:class:`MOQOutputTransport.cleanup`
        (the FrameProcessor lifecycle hook, always invoked regardless of
        whether ``stop()``/``cancel()`` already released the session), so
        we guard against repeating the work. Prefer :meth:`stop`/
        :meth:`cancel` to end the session during normal shutdown — those
        wait for every holder to release before tearing anything down.
        """
        if self._cleaned_up:
            return
        self._cleaned_up = True
        await self.disconnect()

    async def _release(self, *, drain: bool):
        """Release one holder's claim on the session, draining first if asked.

        The session-ending marker is published on the FIRST release,
        before any drain (see :meth:`_publish_session_ending`) so the
        browser learns the call is over while the final audio is still
        playing out, not after. The session itself is only actually
        disconnected once every holder (input and output) has released
        it — see :attr:`_holders`.
        """
        self._publish_session_ending()
        if drain:
            await self.wait_for_audio_drain()
        self._holders -= 1
        if self._holders > 0:
            return
        await self.cleanup()

    async def stop(self):
        """Release this holder's claim on the session, draining buffered audio first.

        Called by both :meth:`MOQInputTransport.stop` and
        :meth:`MOQOutputTransport.stop`. Safe regardless of which one
        runs first: the session only actually disconnects once both
        have released their claim, and by the time the last one does,
        every audio frame written by the output side has already been
        drained. Draining twice (once per caller) is harmless — the
        second call just observes the clock has already caught up. The
        session-ending marker goes out with the FIRST release, before
        either drain — it no longer waits for the audio to finish.
        """
        await self._release(drain=True)

    async def cancel(self):
        """Release this holder's claim on the session immediately, without draining.

        Called by both :meth:`MOQInputTransport.cancel` and
        :meth:`MOQOutputTransport.cancel`: cancellation is a hard stop,
        so there's nothing to drain, and the session disconnects as soon
        as both have released their claim.
        """
        await self._release(drain=False)


class MOQInputTransport(BaseInputTransport):
    """MOQ input transport: subscribes to the peer's audio track."""

    def __init__(
        self,
        client: MOQTransportClient,
        params: MOQParams,
        **kwargs,
    ):
        """Initialize the MOQ input transport.

        Args:
            client: MOQTransportClient instance managing the MoQ session.
            params: MOQ transport configuration parameters.
            **kwargs: Additional arguments passed to the parent class.
        """
        super().__init__(params, **kwargs)
        self._client = client
        self._params = params

    async def setup(self, setup: FrameProcessorSetup):
        """Forward setup to the shared MOQTransportClient so it can create tasks.

        Args:
            setup: Configuration object containing setup parameters.
        """
        await super().setup(setup)

        await self._client.setup(setup)
        self._client.connect()

    async def cleanup(self):
        """Cleanup resources."""
        await super().cleanup()
        await self._client.cleanup()

    async def start(self, frame: StartFrame):
        """Auto-connect to the MOQ relay when the pipeline starts.

        Args:
            frame: The start frame containing initialization parameters.
        """
        await super().start(frame)

        await self.set_transport_ready(frame)

    async def stop(self, frame: EndFrame):
        """Stop the MOQ input transport.

        Releases this transport's claim on the shared session (see
        :meth:`MOQTransportClient.stop`). ``EndFrame`` reaches this
        (upstream) input transport before it reaches
        :class:`MOQOutputTransport` downstream, so this call alone
        doesn't end the session — the client waits for the output
        transport to release its own claim (after draining its buffered
        audio) before actually disconnecting.

        Args:
            frame: The end frame signaling transport shutdown.
        """
        await super().stop(frame)
        await self._client.stop()

    async def cancel(self, frame: CancelFrame):
        """Cancel the MOQ input transport.

        Releases this transport's claim on the shared session. Unlike
        ``stop()``, cancellation is immediate — there's no audio to
        drain.

        Args:
            frame: The cancel frame signaling immediate cancellation.
        """
        await super().cancel(frame)
        await self._client.cancel()

    async def push_received_audio(self, audio: bytes, sample_rate: int):
        """Push a received audio frame downstream.

        Args:
            audio: Raw mono 16-bit PCM audio bytes.
            sample_rate: Sample rate of ``audio``, in Hz.
        """
        # The MoQ session comes up during setup(), so a fast peer's audio can
        # arrive before StartFrame has created the audio queue
        # (_create_audio_task). Drop it instead of crashing the session task
        # with an AttributeError.
        if self._audio_task is None:
            return
        await self.push_audio_frame(
            InputAudioRawFrame(audio=audio, sample_rate=sample_rate, num_channels=1)
        )

    async def push_received_message(self, message: dict):
        """Push a received RTVI message to :class:`~pipecat.processors.frameworks.rtvi.RTVIProcessor` upstream.

        Called by :class:`MOQTransport` for every record delivered on the
        peer's transcript stream. ``RTVIProcessor`` sits upstream of this
        input transport (it's prepended by :class:`~pipecat.pipeline.worker.PipelineWorker` when
        ``enable_rtvi=True``), so pushing upstream is the direct route.

        Args:
            message: The parsed RTVI message.
        """
        await self.push_frame(
            InputTransportMessageFrame(message=message),
            FrameDirection.UPSTREAM,
        )


class MOQOutputTransport(BaseOutputTransport):
    """MOQ output transport: writes audio + transcript frames to MOQ tracks."""

    def __init__(
        self,
        client: MOQTransportClient,
        params: MOQParams,
        **kwargs,
    ):
        """Initialize the MOQ output transport.

        Args:
            client: MOQTransportClient instance managing the MoQ session.
            params: MOQ transport configuration parameters.
            **kwargs: Additional arguments passed to the parent class.
        """
        super().__init__(params, **kwargs)
        self._client = client
        self._params = params

    async def setup(self, setup: FrameProcessorSetup):
        """Forward setup to the shared MOQTransportClient so it can create tasks.

        Args:
            setup: Configuration object containing setup parameters.
        """
        await super().setup(setup)
        await self._client.setup(setup)
        # Open the publish_audio track before connecting: the broadcast is
        # already on the origin, so this is what guarantees it carries audio
        # before _run() attaches that origin to a session and anyone can
        # subscribe.
        self._client.open_audio_track(self.sample_rate)
        logger.debug(
            f"MOQ output: sample_rate={self.sample_rate}, chunk_size={self.audio_chunk_size}"
        )
        self._client.connect()

    async def start(self, frame: StartFrame):
        """Start the MOQ output transport.

        Args:
            frame: The start frame containing initialization parameters.
        """
        await super().start(frame)
        await self.set_transport_ready(frame)

    async def stop(self, frame: EndFrame):
        """Stop the MOQ output transport.

        On graceful end (an ``EndFrame`` — pushed by ``EndWorkerFrame``
        from an ``end_call`` tool, for example) let the moq audio buffer
        drain fully before releasing this transport's claim on the
        shared session (see :meth:`MOQTransportClient.stop`). Without
        this the bot's final TTS utterance gets clipped: base_output's
        stop() unblocks as soon as every audio frame has been *written*
        to moq's pacing queue, but moq buffers up to
        ``audio_out_max_buffer_ms`` of paced audio that still has
        to reach the browser and drain the client jitter buffer before
        it actually plays.

        Args:
            frame: The end frame signaling transport shutdown.
        """
        await super().stop(frame)
        await self._client.stop()

    async def cancel(self, frame: CancelFrame):
        """Cancel the MOQ output transport.

        Releases this transport's claim on the shared session. Unlike
        ``stop()``, cancellation is immediate — there's no audio to
        drain.

        Args:
            frame: The cancel frame signaling immediate cancellation.
        """
        await super().cancel(frame)
        await self._client.cancel()

    async def cleanup(self):
        """Cleanup resources."""
        await super().cleanup()
        await self._client.cleanup()

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        """Cut the cancelled utterance on interruption.

        ``cut_audio`` re-anchors the publish_audio pacing clock so the
        next utterance plays immediately, and publishes an epoch
        discontinuity so the player drops the cancelled utterance's
        buffered write-ahead instead of playing it out. Uninterruptible
        audio already handed to moq is re-published after the cut, so a
        protected announcement keeps playing through the interruption.

        Args:
            frame: The frame to process.
            direction: The direction of frame flow in the pipeline.
        """
        if isinstance(frame, InterruptionFrame):
            await self._client.cut_audio()
        await super().process_frame(frame, direction)

    async def _send_message(
        self, frame: OutputTransportMessageFrame | OutputTransportMessageUrgentFrame
    ):
        """Publish a transport message (RTVI JSON) on the transcript stream.

        Args:
            frame: The transport message frame to send.
        """
        try:
            self._client.publish_transcript(frame.message)
        except Exception as e:
            logger.warning(f"Failed to publish transport message: {e}")

    async def write_frame(self, frame: Frame) -> bool:
        """Write audio frames to the bot's audio track and transport messages to the session.

        Args:
            frame: The frame to write.

        Returns:
            Whether the transport took the frame.
        """
        written = False
        if isinstance(frame, OutputAudioRawFrame):
            written = await self._write_audio_frame(frame)
        elif isinstance(frame, (OutputTransportMessageFrame, OutputTransportMessageUrgentFrame)):
            await self._send_message(frame)
            written = True
        return written

    async def _write_audio_frame(self, frame: OutputAudioRawFrame) -> bool:
        """Write an audio frame to the bot's audio track.

        Args:
            frame: The output audio frame to write.

        Returns:
            True if the audio frame was written successfully, False otherwise.
        """
        try:
            await self._client.publish_audio(frame.audio, interruptible=frame.interruptible)
            return True
        except Exception as e:
            logger.error(f"Error writing audio frame: {e}")
            return False


def _wrap_legacy_client_handler(handler):
    """Wrap a ``(transport)``-only client-event handler to accept the client arg."""
    if inspect.iscoroutinefunction(handler):

        async def adapted_async(transport, client):
            await handler(transport)

        return adapted_async

    def adapted(transport, client):
        handler(transport)

    return adapted


def _adapt_legacy_client_handler(event_name: str, handler):
    """Wrap a ``(transport)``-only client-event handler to accept the client arg.

    A handler already taking ``(transport, client)`` is returned unchanged.
    A handler whose signature can't be inspected keeps the legacy
    one-argument call; wrap such a callable in an explicit
    ``(transport, client)`` function to receive the client.
    """
    try:
        sig = inspect.signature(handler)
    except (TypeError, ValueError):
        warn_deprecated(
            f"`{event_name}(transport)` is deprecated since 1.8.0 and will be removed in "
            f"2.0.0. Use `{event_name}(transport, client)` instead.",
            stacklevel=4,
        )
        return _wrap_legacy_client_handler(handler)
    params = list(sig.parameters.values())
    if any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in params):
        return handler
    positional = [
        p
        for p in params
        if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    if len(positional) != 1:
        return handler
    warn_deprecated(
        f"`{event_name}(transport)` is deprecated since 1.8.0 and will be removed in "
        f"2.0.0. Use `{event_name}(transport, client)` instead.",
        stacklevel=4,
    )
    return _wrap_legacy_client_handler(handler)


class MOQTransport(BaseTransport):
    """MOQ transport that connects to a MOQ relay via the ``moq`` library.

    Example::

        transport = MOQTransport(
            params=MOQParams(
                audio_in_enabled=True,
                audio_out_enabled=True,
                namespace="my-room",
            ),
            host="localhost",
            port=4080,
        )

        @transport.event_handler("on_connected")
        async def on_connected(transport):
            print("Connected to MOQ relay")

    Event handlers available:

    - ``on_connected`` — a session with the relay is established, the
      first and every redialed one (or the serve bind is up)
    - ``on_disconnected`` — the session ended. Client mode redials after
      it, so end the call from ``on_client_disconnected`` instead
    - ``on_client_connected`` — peer broadcast announced (client joined);
      receives the client as ``{"id": peer_id}``
    - ``on_client_disconnected`` — the peer is gone: it said goodbye, or
      it stayed missing for ``connection_timeout``; receives the client
      as ``{"id": peer_id}``
    - ``on_track_subscribed`` — remote track subscription succeeded
    - ``on_error`` — error in the underlying transport; receives the
      message and the exception

    A transport error also reaches the pipeline as an ``ErrorFrame`` from
    the input transport. A relay that refuses the dial on authentication
    grounds, or that cannot be re-established within
    ``connection_timeout``, leaves the transport unable to do its job, and
    the pipeline worker's ``processor_unusable_policy`` decides whether
    the pipeline ends.
    """

    def __init__(
        self,
        params: MOQParams,
        host: str = "localhost",
        port: int = 4080,
        path: str = "/moq",
        input_name: str | None = None,
        output_name: str | None = None,
    ):
        """Initialize the MOQ transport.

        Args:
            params: MOQ configuration parameters.
            host: Relay host address.
            port: Relay port number.
            path: MOQ endpoint path on the relay.
            input_name: Optional name for the input processor.
            output_name: Optional name for the output processor.
        """
        super().__init__(input_name=input_name, output_name=output_name)

        self._params = params

        callbacks = MOQCallbacks(
            on_connected=self._on_connected,
            on_disconnected=self._on_disconnected,
            on_client_connected=self._on_client_connected,
            on_client_disconnected=self._on_client_disconnected,
            on_track_subscribed=self._on_track_subscribed,
            on_error=self._on_error,
            on_audio_received=self._on_audio_received,
            on_message_received=self._on_message_received,
        )
        # Serve mode needs a concrete listen address; client mode passes
        # the optional local bind straight through (``None`` = ephemeral).
        bind = params.bind or (f"[::]:{port}" if params.serve else None)
        self._client = MOQTransportClient(
            params=params,
            url=params.relay_url or f"https://{host}:{port}{path}",
            bind=bind,
            callbacks=callbacks,
        )

        self._input: MOQInputTransport | None = None
        self._output: MOQOutputTransport | None = None

        # Client-event registrations in order, one (event_name, original,
        # adapted) entry per add_event_handler() call, so removal by the
        # original callback matches BaseObject's first-equal semantics.
        self._client_handler_registrations: list[tuple] = []

        self._register_event_handler("on_connected")
        self._register_event_handler("on_disconnected")
        self._register_event_handler("on_client_connected")
        self._register_event_handler("on_client_disconnected")
        self._register_event_handler("on_track_subscribed")
        self._register_event_handler("on_error")

    def input(self) -> MOQInputTransport:
        """Get the input transport for receiving media."""
        if not self._input:
            self._input = MOQInputTransport(self._client, self._params, name=self._input_name)
        return self._input

    def output(self) -> MOQOutputTransport:
        """Get the output transport for sending media."""
        if not self._output:
            self._output = MOQOutputTransport(self._client, self._params, name=self._output_name)
        return self._output

    @property
    def cert_fingerprints(self) -> list[str]:
        """SHA-256 fingerprints (hex) of the serving cert (server mode only).

        Populated once the bot has bound; empty in client mode or before
        the session bring-up has reached the listen step. Useful for
        telling a browser client which self-signed cert to pin.
        """
        return self._client.cert_fingerprints

    async def disconnect(self):
        """Disconnect from the MOQ relay.

        See :meth:`MOQTransportClient.disconnect` for details.
        """
        await self._client.disconnect()

    async def wait_for_audio_subscriber(self, timeout: float | None = None) -> bool:
        """Block until a subscriber is attached to the bot's audio track.

        See :meth:`MOQTransportClient.wait_for_audio_subscriber` for details.

        Args:
            timeout: Seconds to wait, or ``None`` to wait indefinitely.

        Returns:
            True when it is safe to speak; False when ``timeout`` passed with
            nobody subscribed.
        """
        return await self._client.wait_for_audio_subscriber(timeout)

    def add_event_handler(self, event_name: str, handler):
        """Add an event handler for the specified event.

        ``on_client_connected`` and ``on_client_disconnected`` handlers
        take ``(transport, client)``, matching the other transports; a
        legacy handler written as ``(transport)`` alone is adapted, with
        a deprecation warning. A handler whose signature can't be
        inspected (e.g. a builtin like ``deque.append``) is called with
        the legacy ``(transport)`` argument alone; wrap such a callable
        in an explicit ``(transport, client)`` function to receive the
        client.

        Args:
            event_name: The name of the event to handle.
            handler: The function to call when the event occurs.
        """
        if event_name in ("on_client_connected", "on_client_disconnected"):
            adapted = _adapt_legacy_client_handler(event_name, handler)
            self._client_handler_registrations.append((event_name, handler, adapted))
            handler = adapted
        super().add_event_handler(event_name, handler)

    def remove_event_handler(self, event_name: str, handler):
        """Remove a previously added event handler.

        A client-event handler is removed by the callback originally
        passed to :meth:`add_event_handler`; the first matching
        registration is removed, as :class:`BaseObject` does.

        Args:
            event_name: The name of the event the handler was added for.
            handler: The handler to remove.
        """
        for i, (event, original, adapted) in enumerate(self._client_handler_registrations):
            if event == event_name and (original is handler or original == handler):
                del self._client_handler_registrations[i]
                super().remove_event_handler(event_name, adapted)
                return
        super().remove_event_handler(event_name, handler)

    # ------------------------------------------------------------------
    # MOQTransportClient callbacks.
    # ------------------------------------------------------------------

    async def _on_connected(self):
        """Handle a MOQ session (client or server) being established."""
        await self._call_event_handler("on_connected")

    async def _on_disconnected(self):
        """Handle the MOQ session ending."""
        await self._call_event_handler("on_disconnected")

    async def _on_client_connected(self):
        """Handle the peer's broadcast being announced."""
        await self._call_event_handler("on_client_connected", {"id": self._params.peer_id})
        if self._input:
            await self._input.push_frame(ClientConnectedFrame())

    async def _on_client_disconnected(self):
        """Handle the peer's broadcast going away."""
        await self._call_event_handler("on_client_disconnected", {"id": self._params.peer_id})

    async def _on_track_subscribed(self, track: MOQTrack):
        """Handle a remote track subscription succeeding.

        Args:
            track: The subscribed track's identity.
        """
        await self._call_event_handler("on_track_subscribed", track)

    async def _on_error(
        self,
        message: str,
        exception: Exception,
        category: ErrorCategory | None = None,
        permanent: bool = False,
    ):
        """Handle an error from the underlying MOQ transport.

        Fires ``on_error`` and pushes an ``ErrorFrame`` from the input
        transport (the output transport when there is no input), so the
        pipeline sees the failure as it would from any other transport.

        Args:
            message: Human-readable description of the error.
            exception: The underlying exception.
            category: Why it failed, when known.
            permanent: Whether the transport can no longer do its job.
        """
        await self._call_event_handler("on_error", message, exception)
        processor = self._input or self._output
        if processor is None:
            logger.error(f"MOQ transport error with no input or output transport: {message}")
            return
        await processor.push_error(
            message, exception, category=category, force_treat_as_permanent=permanent
        )

    async def _on_audio_received(self, audio: bytes, sample_rate: int):
        """Handle decoded PCM audio received from the peer's audio track.

        Args:
            audio: Raw mono 16-bit PCM audio bytes.
            sample_rate: Sample rate of ``audio``, in Hz.
        """
        if self._input is not None:
            await self._input.push_received_audio(audio, sample_rate)

    async def _on_message_received(self, message: dict):
        """Handle an RTVI message received from the peer's transcript stream.

        Args:
            message: The parsed RTVI message.
        """
        if self._input is not None:
            await self._input.push_received_message(message)
