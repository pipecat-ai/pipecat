#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""SIP transport implementation for Pipecat.

:class:`SIPTransport` makes a pipeline a SIP endpoint: the bot registers
to a SIP server (or operates registration-less against a trunk), answers
and places calls, and exchanges audio and DTMF with the pipeline. The
event and method vocabulary is Daily's, verbatim, so a bot written
against :class:`~pipecat.transports.daily.transport.DailyTransport`'s
dial-in/dial-out surface swaps transports by changing only the
constructor and params.

Compatibility with DailyTransport, in three tiers:

**Identical or equivalent (registered and fired):** ``on_dialin_ready``
(payload: the registered address-of-record), ``on_dialin_connected/
stopped/error/warning``, ``on_dialout_connected/answered/stopped/error/
warning`` — payload keys match daily-js's event typings: every dial dict
carries ``sessionId`` and ``sipCallId`` (the SIP Call-ID, the cross-log
correlation key); dial-in adds ``sipFrom`` and ``sipHeaders`` (plus
SIP-only ``sipTo``); dial-out adds ``origin`` and ``destination``;
errors and warnings carry ``errorMsg``. Daily's ``provider`` and
``actionTraceId`` are cloud concepts, omitted rather than faked. Also:
``on_dtmf_event`` (``data["tone"]``), the establishment compound —
``on_first_participant_joined`` → ``on_participant_joined`` →
``on_client_connected`` → ``ClientConnectedFrame`` — and the close pair
``on_participant_left(participant, "leftCall")`` →
``on_client_disconnected``, ``on_participant_updated`` (hold/resume),
``on_connected``, ``on_left``, ``on_before_leave``, ``on_error``,
``on_call_state_updated``. Methods: ``start_dialout``, ``stop_dialout``,
``send_dtmf``, ``sip_call_transfer``, ``sip_refer``, and the SIP-only
``sip_attended_transfer``, its steered form (below) and
``set_hangup_headers`` — all return ``str | None`` errors and never
raise. ``on_sip_info`` is a SIP-only event: a SIP INFO request the far
end sent on the call.

**Equivalent with deltas:** ``sip_refer`` sends a true SIP REFER, and
takes Daily's ``sipHeaders`` to carry call context to the destination.
Both ``sip_refer`` (blind) and the SIP-only ``sip_attended_transfer``
(consult-then-splice, REFER with Replaces) are REFER-based, so they
need a peer that processes REFER — a SIP PBX or registrar
(FreeSWITCH, Asterisk, Kamailio), not a carrier PSTN trunk.

**Call transfer carried by the transport.** ``sip_call_transfer`` has
Daily's name, settings and return value, and like Daily's needs nothing
from the far end. Daily connects the caller to the target in its cloud;
here the transport calls the target itself and, when it answers,
bridges the two calls and carries the audio between them inside the SIP
stack, whatever codecs, sample rates and encryption the two calls use.
The method returns once the target is being called. The bot then
neither hears nor speaks; the caller hears ``SIPParams.hold_mixer``
while the target rings, or a ring tone when none is set. What differs
from Daily:

- The connected call lives in the bot's process. It outlives the
  pipeline, so a bot may end its pipeline as it does when a caller
  leaves, but the process must stay up until the call ends: await
  :func:`wait_for_call_transfers` after the pipeline has finished (the
  development runner does). A process that exits ends the call, and so
  does a deploy or a session limit that stops the process. On Pipecat
  Cloud the session stays occupied for as long as the call lasts.
  A connected call is two calls in the process: one that hosts several
  transports raises the connections' ``max_concurrent_calls`` to allow
  for them, or a new caller is refused as busy while transfers are up.
- The outcome is reported by events, where Daily sends webhooks:
  ``on_call_transfer_initiated`` (the target is being called),
  ``on_call_transfer_answered`` (the two calls are bridged) and
  ``on_call_transfer_completed``, whose ``completeStatus`` is
  ``"failed"`` with ``errorMsg`` and, when the target gave one,
  ``sipStatusCode`` and ``sipReasonPhrase``; or ``"completed"`` with
  ``endedBy``: ``"caller"``, ``"target"``, ``"time_limit"``,
  ``"application"`` or ``"shutdown"``. All three carry ``sessionId``,
  ``sipCallId`` and ``toEndPoint``. At the bridge the bot's own call
  is reported as ended, as Daily reports it: ``on_dialin_stopped`` or
  ``on_dialout_stopped`` with reason ``"transferred"``, then
  ``on_participant_left`` and ``on_client_disconnected``.
- ``toEndPoint`` is a ``sip:`` URI, or a phone number starting with
  ``+`` that is called through :attr:`SIPParams.trunk`. Daily's
  ``callerId``, ``extension`` and ``waitBeforeExtensionDialSec`` belong
  to its PSTN transfer and are refused. ``callerName`` sets the name
  the target sees; the address beside it stays the transport's own
  account, which is what a trunk accepts. To show the target who the
  caller is, send it in ``sipHeaders`` in the form the target's system
  reads, such as ``P-Asserted-Identity``, ``Diversion`` or an ``X-``
  header.
- The queued form is :class:`SIPCallTransferFrame`, where Daily's is
  ``DailySIPTransferFrame``.
- ``returnOnFailure`` keeps the caller's call when the target is not
  reached, with the bot back in it; by default that call ends, as on
  Daily.
- A connected call is bounded by
  :attr:`SIPParams.call_transfer_max_secs` (two hours by default) and
  can be ended with ``sip_end_call_transfer``. A party that vanishes
  without hanging up ends it through the connection's ``rtp_timeout``.
- DTMF digits are forwarded between the two calls. Video is not
  bridged, the target's ringing and announcements before it answers
  are not passed to the caller, and a REFER received on a connected
  call is refused. Under heavy packet loss or jitter a connected call
  loses more audio than a single call does, since each party's audio
  crosses two calls.

Which transfer fits which far end:

=========================================  ==========================================
The far end                                Use
=========================================  ==========================================
Processes REFER                            ``sip_refer``: the far end calls the
                                           target; the bot is out at once.
Processes REFER with Replaces              ``sip_attended_transfer``, or its steered
                                           form to speak to the target first.
Neither, or unknown (most carrier trunks)  ``sip_call_transfer``, or the steered
                                           form completed with ``bridge=True``.
=========================================  ==========================================

The first two free the bot's process as soon as the transfer is done;
the last keeps it for the length of the call.

**Attended transfer, steered by the bot (SIP-only).**
``sip_attended_transfer`` connects the caller the moment the target
answers. The steered form lets the bot speak to the target first and
call the transfer off: ``sip_start_attended_transfer`` calls the target
while the bot keeps talking to the caller,
``on_attended_transfer_answered`` / ``on_attended_transfer_failed``
report the target's call, ``sip_brief_attended_transfer`` moves the
pipeline to the target (the caller hears ``SIPParams.hold_mixer``
meanwhile), and ``sip_complete_attended_transfer`` or
``sip_cancel_attended_transfer`` ends it.
``sip_complete_attended_transfer(bridge=True)`` connects the two calls
in the transport, as ``sip_call_transfer`` does, for a far end that
does not process REFER with Replaces. The pipeline is on one call
at a time; every other method and event, DTMF included, stays with the
caller's call. Once the pipeline is with the target, the only way back
to the caller is to cancel: a bot that wants to tell the caller it is
still looking cancels and starts the transfer again.

The caller and the target share the bot's one LLM context. Moving the
pipeline switches the audio at once, but a transcript arrives a second
or two after the words were spoken. What the caller says just before
the move can therefore reach the context after it, and read as the
target's words. To prevent this, mute the user from the moment the bot
announces the move until the move is done, with a user mute strategy
on the user aggregator.

``on_connected`` fires with no payload (as on LiveKit), while Daily
passes its join data — a cross-transport handler should accept an
optional second argument (``on_connected(transport, data=None)``).
``send_dtmf`` supports both ``"telephone-event"`` and ``"sip-info"``,
but the method is a property of the connection
(``SIPConnection(dtmf_mode=...)``) rather than switchable per request,
and pacing is by inter-digit gap rather than per-digit duration;
``on_dtmf_event`` data omits Daily's ``method`` field (the stack does
not report how a digit arrived). Dial-out ``codecs`` are account-level
(the connection's ``audio_codecs``), not per call; and Daily's
per-dialout ``videoSettings`` (width/height/fps/bitrate) has no
equivalent — video geometry here is runtime-wide on the connection.
Daily's per-dialout ``callerId`` also has no equivalent: the caller ID
presented on outbound calls is the connection's account identity (the
``user`` becomes the From header user part), so a different caller ID
means a different :class:`~pipecat.transports.sip.connection.SIPConnection`.

**Non-mappable (never registered, never faked):** rooms (``on_joined``),
``on_active_speaker_changed``, ``on_app_message`` (no data channel),
``on_transcription_*`` and ``on_recording_*`` (cloud services; the
pipeline does its own STT, and baresip's ``sndfile`` driver covers
recording at the stack level), participant permissions, instance ids.

Video: calls made or answered with a video direction enabled exchange
VP8, crossing the pipeline boundary as RGB ``InputImageRawFrame``/``OutputImageRawFrame``
and converted to/from the call's packed I420 at the transport. The
transport aligns the call's geometry with ``video_out_width/height/
framerate`` at construction; a peer that declines video leaves a
working audio call. Video can also start and stop mid-call (SIP-only
additions): ``set_video_direction()`` / ``add_video()`` /
``remove_video()`` renegotiate a call whose video stream was
negotiated at setup (``start_dialout`` ``video="inactive"`` dials
audio-only with the stream ready to activate), and a peer's mid-call
change fires ``on_participant_updated``.

Trunk mode (registration-less): ``SIPConnection(reg_interval=0)`` never
sends REGISTER — dial-out INVITEs go straight to the target (or the
trunk host), with ``auth_user`` for trunks that digest-challenge
INVITEs from a credential list. Consequences: without a registration
binding a SIP server cannot route inbound calls to the bot's AOR, so
dial-in only works when the peer or provider reaches the bot's
listening socket directly (direct IP dialing, or a trunk origination
URI with IP-ACL auth) — which requires a stable, reachable address,
fixed with ``SIPConnection(sip_port=5060)`` since the stack
otherwise binds an ephemeral port — and ``on_dialin_ready`` never fires (it maps from REGISTER OK); treat
``on_connected`` as the ready signal instead. Trunk *mode* is
independent of :attr:`SIPParams.trunk`, which is only the host used to
build ``sip:+E164@host`` dial-out URIs from ``phoneNumber`` settings;
PSTN trunking typically combines both. Provider-specific setup
(Twilio Elastic SIP Trunking, etc.) is documented in baresip-python's
``TRUNKS.md``.

Deployment model: one call per transport instance; the process-wide
runtime, and the user agent and registration for each account, are
shared between instances (see
:mod:`pipecat.transports.sip.connection`).
"""

import asyncio
import re
import signal
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from loguru import logger

from pipecat.audio.dtmf.types import KeypadEntry
from pipecat.audio.mixers.base_audio_mixer import BaseAudioMixer
from pipecat.audio.utils import create_stream_resampler, mix_channels, repeat_channels
from pipecat.frames.frames import (
    CancelFrame,
    ClientConnectedFrame,
    DataFrame,
    EndFrame,
    Frame,
    InputAudioRawFrame,
    InputDTMFFrame,
    InputImageRawFrame,
    InterruptionFrame,
    MixerControlFrame,
    OutputAudioRawFrame,
    OutputDTMFFrame,
    OutputDTMFUrgentFrame,
    OutputImageRawFrame,
    StartFrame,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor, FrameProcessorSetup
from pipecat.transports.base_input import BaseInputTransport
from pipecat.transports.base_output import BaseOutputTransport
from pipecat.transports.base_transport import BaseTransport, TransportParams
from pipecat.transports.sip.connection import SIPConnection, _validate_headers

# How often the input reader polls the call for received audio, and how
# much it will pull per poll (catch-up headroom, in multiples of the
# poll interval).
AUDIO_IN_POLL_SECS = 0.01
AUDIO_IN_CATCHUP = 4

# During an attended transfer the transport holds two calls and the
# pipeline is on one of them. The other call's received audio has no
# reader, so the input reader discards up to this much of it per poll to
# keep that call's receive buffer from overflowing.
AUDIO_IN_DISCARD_BYTES = 65536

# The call's transmit buffer never blocks: writes return the bytes
# accepted and reject the rest, while the native transmit clock drains
# the buffer at exactly real time (padding silence when it runs dry).
# The output transport must therefore pace itself. It keeps the buffer
# filled at most AUDIO_OUT_BUFFER_SECS ahead of the transmit clock —
# enough cushion to ride out event-loop jitter — and retries a rejected
# remainder every AUDIO_OUT_RETRY_SECS. An interruption flushes the
# buffer (flush_tx), so with the default sender at most one in-flight
# frame (~20 ms) of stale bot speech survives it. (A mixer keeps the
# sender task alive across interruptions, so a write parked in its
# retry loop can land its remainder after the flush.)
AUDIO_OUT_BUFFER_SECS = 0.08
AUDIO_OUT_RETRY_SECS = 0.01

# Hold music is produced in chunks of this length, and the sender tops the
# caller's transmit buffer up to AUDIO_OUT_BUFFER_SECS once per chunk.
AUDIO_HOLD_CHUNK_SECS = 0.02

# WARNING: the stream resampler's quality preset directly buys or costs
# conversational latency. Soxr primes its filter before producing any
# output, and the priming is continuous pipeline delay, per direction
# (measured with 20 ms chunks, 16 kHz -> 8 kHz): VHQ ~105 ms, HQ ~96 ms,
# MQ ~92 ms, LQ ~24 ms, QQ ~0 ms. Telephony audio is 300-3400 Hz speech,
# where QQ is audibly indistinguishable — so this transport trades
# inaudible filter quality for ~100 ms less latency in each direction.
# Setting the pipeline rates to the call's rates bypasses resampling
# entirely (equal rates pass audio through untouched).
_RESAMPLER_QUALITY = "QQ"


class _CallResampler:
    """Stream resampler that follows the call's rate.

    A renegotiation can change the call's rate in place, and a stream
    resampler serves one pair of rates, so a new pair gets a new one.
    """

    def __init__(self):
        self.reset()

    def reset(self):
        """Discard the audio held in the filter and accept any pair of rates."""
        self._resampler = create_stream_resampler(quality=_RESAMPLER_QUALITY)
        self._rates: tuple[int, int] | None = None

    async def resample(self, audio: bytes, in_rate: int, out_rate: int) -> bytes:
        """Resample one chunk, starting over when the pair of rates changes."""
        if (in_rate, out_rate) != self._rates:
            self.reset()
            self._rates = (in_rate, out_rate)
        return await self._resampler.resample(audio, in_rate, out_rate)


async def _convert_audio(
    resampler, pcm: bytes, in_rate: int, in_channels: int, out_rate: int, out_channels: int
) -> bytes:
    """Convert interleaved 16-bit PCM to another rate and channel count.

    The stream resampler is mono-only, so a rate change goes through mono
    whatever the two channel counts. The result is empty while the
    resampler is still priming; that audio arrives with a later call.
    """
    if in_rate == out_rate and in_channels == out_channels:
        return pcm
    pcm = mix_channels(pcm, in_channels)
    if in_rate != out_rate:
        pcm = await resampler.resample(pcm, in_rate, out_rate)
    return repeat_channels(pcm, out_channels)


def _get_cv2():
    """Import OpenCV at point of use, so audio-only calls never load it."""
    try:
        import cv2

        return cv2
    except ModuleNotFoundError as e:
        logger.error(f"Exception: {e}")
        logger.error('In order to use SIP video, you need to `uv add "pipecat-ai[sip]"`.')
        raise ImportError(f"Missing module: {e}") from e


def _i420_to_rgb(data: bytes, width: int, height: int) -> bytes:
    """Convert one packed I420 frame to RGB bytes."""
    cv2 = _get_cv2()
    import numpy as np

    yuv = np.frombuffer(data, dtype=np.uint8).reshape((height * 3 // 2, width))
    rgb = cv2.cvtColor(yuv, cv2.COLOR_YUV2RGB_I420)
    return rgb.tobytes()


def _rgb_to_i420(data: bytes, width: int, height: int) -> bytes:
    """Convert RGB bytes to one packed I420 frame."""
    cv2 = _get_cv2()
    import numpy as np

    rgb = np.frombuffer(data, dtype=np.uint8).reshape((height, width, 3))
    i420 = cv2.cvtColor(rgb, cv2.COLOR_RGB2YUV_I420)
    return i420.tobytes()


# A queued call transfer waits this long, at most, for speech already
# written to the call to be sent before it starts.
AUDIO_OUT_DRAIN_SECS = 1.0


@dataclass
class SIPCallTransferFrame(DataFrame):
    """A call transfer that follows the speech queued before it.

    Queues :meth:`SIPTransport.sip_call_transfer`: the transfer starts
    once the audio ahead of this frame has been sent, so the bot finishes
    its sentence first. A transfer that cannot start is pushed as an
    error.

    The frame is uninterruptible, so a caller who talks over the bot does
    not call the transfer off. Set ``interruptible = False`` on the
    ``TTSSpeakFrame`` before it too, or the caller can cut that sentence
    short.

    Parameters:
        settings: The call transfer settings, as
            :meth:`SIPTransport.sip_call_transfer` takes them.
    """

    settings: Mapping[str, Any] = field(default_factory=dict)
    interruptible: bool = field(default=False, init=False)


class _RingToneMixer(BaseAudioMixer):
    """The ring tone a caller hears while a transfer's target rings.

    The North American tone: 440 Hz and 480 Hz together, two seconds on
    and four seconds off.
    """

    def __init__(self):
        self._cycle = b""
        self._position = 0

    async def start(self, sample_rate: int):
        t = np.arange(2 * sample_rate) / sample_rate
        ring = np.sin(2 * np.pi * 440 * t) + np.sin(2 * np.pi * 480 * t)
        cycle = np.zeros(6 * sample_rate, dtype=np.int16)
        cycle[: len(ring)] = (ring * 4000).astype(np.int16)
        self._cycle = cycle.tobytes()
        self._position = 0

    async def stop(self):
        self._cycle = b""

    async def process_frame(self, frame: MixerControlFrame):
        pass

    async def mix(self, audio: bytes) -> bytes:
        size = len(audio)
        if not self._cycle:
            return audio
        end = self._position + size
        tone = (self._cycle * (end // len(self._cycle) + 1))[self._position : end]
        self._position = end % len(self._cycle)
        return tone


# A SIP failure status and its reason phrase at the start of a call's close
# reason, as in "486 Busy Here" or "call failed: 603 Decline,Q.850;cause=21".
_SIP_FAILURE = re.compile(r"(?:^|: )([3-6][0-9][0-9]) ([^,;]*)")


# Daily's sip_call_transfer settings that only a PSTN transfer uses.
_PSTN_TRANSFER_SETTINGS = ("callerId", "extension", "waitBeforeExtensionDialSec")


@dataclass
class _CallTransfer:
    """A transfer the transport carries itself: two calls, bridged once the target answers.

    Parameters:
        target: The connection holding the call to the transfer target.
        data: What the transfer's events report: ``sessionId``,
            ``sipCallId`` and ``toEndPoint``.
        return_on_failure: Whether the bot goes back to the caller when the
            target is not reached; otherwise the caller's call ends.
        answered: Whether the target has answered; its calls are then being
            bridged, or are.
        bridged: Whether the caller's call and the target's are bridged.
        digits: Held while one digit is forwarded, so digits keep their order.
        limit: The timer that ends the bridged call at its time limit.
        over: Set once the transfer has ended and its calls are gone.
    """

    target: SIPConnection
    data: dict
    return_on_failure: bool = False
    answered: bool = False
    bridged: bool = False
    digits: asyncio.Lock = field(default_factory=asyncio.Lock)
    limit: asyncio.TimerHandle | None = None
    over: asyncio.Event = field(default_factory=asyncio.Event)


# Transports whose transferred call outlived the pipeline they ran in. The
# call needs nothing from the pipeline, so the pipeline's end leaves it up;
# the transport stays here, carrying it, until the call ends.
_CARRIED: set["SIPTransport"] = set()


def _end_carried_call_transfers():
    for transport in list(_CARRIED):
        if transport._carrying is not None:
            transport._carrying.cancel()


async def wait_for_call_transfers(handle_signals: bool = True):
    """Wait until no transferred call is left for this process to carry.

    A call connected by :meth:`SIPTransport.sip_call_transfer` lives in
    this process, and outlives the pipeline that transferred it: the bot
    is out of the call, so its pipeline can end while the two parties
    talk. Await this before the process exits, after the pipeline has
    finished, or the call ends with the process::

        await runner.run()
        await wait_for_call_transfers()

    Returns at once when there is no such call. While it waits, SIGINT
    and SIGTERM end the calls, as does cancelling the wait: both parties
    are hung up before it returns or the cancellation is raised.

    Args:
        handle_signals: Whether SIGINT and SIGTERM end the calls while this
            waits. Pass False in a process whose signals something else
            handles, such as a web server that runs bots in the background:
            the wait then leaves that handler in place, and only cancelling
            the wait ends the calls.
    """
    loop = asyncio.get_running_loop()
    handled = []
    if _CARRIED and handle_signals:
        for stop in (signal.SIGINT, signal.SIGTERM):
            try:
                loop.add_signal_handler(stop, _end_carried_call_transfers)
                handled.append(stop)
            except (NotImplementedError, RuntimeError, ValueError):
                # No signal handlers on this platform or off the main thread.
                pass
    try:
        while carrying := [t._carrying for t in _CARRIED if t._carrying is not None]:
            try:
                await asyncio.wait(carrying)
            except asyncio.CancelledError:
                _end_carried_call_transfers()
                await asyncio.gather(*carrying, return_exceptions=True)
                raise
    finally:
        for stop in handled:
            loop.remove_signal_handler(stop)


class SIPParams(TransportParams):
    """Configuration parameters for :class:`SIPTransport`.

    Parameters:
        auto_answer: Answer inbound calls as soon as they arrive. Video
            is accepted when the params enable a video direction. With
            ``auto_answer=False`` the transport leaves the call ringing:
            answer or decline it on :attr:`SIPTransport.connection` from
            an ``incoming`` event handler::

                @transport.connection.event_handler("incoming")
                async def on_incoming(connection, call):
                    if call["sipFrom"] in blocked:
                        await connection.reject(603)
                    else:
                        await connection.answer()
        trunk: Domain (or host:port) that turns a ``phoneNumber``
            dial-out into ``sip:+E164@trunk``. Without it, dial-out
            requires a full ``sipUri``.
        audio_out_10ms_chunks: Overrides the base default of 4 with 2,
            so outbound audio reaches the call in 20 ms buffers matching
            typical RTP packet time.
        hold_mixer: The music a caller hears while waiting in a
            transfer, for example a
            :class:`~pipecat.audio.mixers.soundfile_mixer.SoundfileMixer`:
            while the bot speaks to the target of an attended transfer
            (see :meth:`SIPTransport.sip_brief_attended_transfer`), and
            while the target of :meth:`SIPTransport.sip_call_transfer`
            rings. Like ``audio_out_mixer`` it is started at the
            transport's output sample rate and its sound is mono. With
            None the caller waits in silence in an attended transfer,
            and hears a ring tone in a call transfer.
        call_transfer_max_secs: The longest a call transferred with
            :meth:`SIPTransport.sip_call_transfer` may stay connected,
            counted from the target's answer; both calls are then ended.
            The transport carries such a call with the bot out of it, so
            this bounds what a forgotten call can cost. None sets no
            limit.

    ``audio_in_channels`` and ``audio_out_channels`` (1 or 2) are the
    pipeline's side of the call. The call's own channel count comes from
    the negotiated codec, and the transport converts between the two:
    received audio is delivered with ``audio_in_channels`` channels, and
    each frame to send is converted from its own channel count. A rate
    change goes through mono, so two channels survive as two only when the
    pipeline and the call share a sample rate.

    The call's sample rate is the negotiated codec's: 8 kHz for G.711 and
    AMR-NB, 16 kHz for G.722 and AMR-WB, 48 kHz for Opus. The transport
    resamples between it and ``audio_in_sample_rate`` and
    ``audio_out_sample_rate``, so a pipeline rate below the call's makes a
    wideband call narrowband: ``audio_out_sample_rate=8000`` suits a G.711
    call, not an AMR-WB one.
    """

    auto_answer: bool = True
    trunk: str | None = None
    audio_out_10ms_chunks: int = 2
    hold_mixer: BaseAudioMixer | None = None
    call_transfer_max_secs: float | None = 7200.0


class SIPInputTransport(BaseInputTransport):
    """Receives call audio and feeds it into the pipeline."""

    def __init__(self, transport: "SIPTransport", connection: SIPConnection, params: SIPParams):
        """Initialize the input transport.

        Args:
            transport: The parent transport, for event emission.
            connection: The shared SIP connection.
            params: Transport configuration.
        """
        super().__init__(params)
        self._transport = transport
        self._connection = connection
        self._receive_audio_task: asyncio.Task | None = None
        self._receive_video_task: asyncio.Task | None = None
        self._resampler = _CallResampler()
        self._streaming = False
        connection.add_event_handler("media_restarted", self._on_media_restarted)

    async def setup(self, setup: FrameProcessorSetup):
        """Set up the transport and attach the shared connection."""
        await super().setup(setup)
        try:
            await self._connection.connect()
        except Exception as e:
            await self._transport._report_error(str(e))
            raise

    async def start(self, frame: StartFrame):
        """Mark the transport ready, then start the audio reader."""
        await super().start(frame)
        self._streaming = self._params.audio_in_stream_on_start
        # Readiness must precede the reader: the input audio queue only
        # exists after set_transport_ready().
        await self.set_transport_ready(frame)
        if self._params.audio_in_enabled and self._receive_audio_task is None:
            self._receive_audio_task = self.create_task(self._receive_audio())
        if self._params.video_in_enabled and self._receive_video_task is None:
            self._receive_video_task = self.create_task(self._receive_video())

    async def _start_audio_in_streaming(self):
        """Begin pushing received audio, when not streaming from start."""
        self._streaming = True

    async def stop(self, frame: EndFrame):
        """Stop the reader and release the shared connection."""
        await super().stop(frame)
        await self._teardown()

    async def cancel(self, frame: CancelFrame):
        """Cancel the reader and release the shared connection."""
        await super().cancel(frame)
        await self._teardown()

    async def cleanup(self):
        """Clean up, releasing the shared connection if still held."""
        await super().cleanup()
        await self._teardown()

    async def _teardown(self):
        if self._receive_audio_task is not None:
            await self.cancel_task(self._receive_audio_task)
            self._receive_audio_task = None
        if self._receive_video_task is not None:
            await self.cancel_task(self._receive_video_task)
            self._receive_video_task = None
        if self._transport._keeps_call_transfer(self):
            return
        await self._transport._before_leave()
        await self._connection.disconnect()

    async def _on_media_restarted(self, connection, kind: str):
        if kind == "audio":
            self._resampler.reset()

    async def _receive_video(self):
        # Poll at the configured frame pacing; the call delivers
        # newest-frame semantics, so polling faster than the sender's
        # fps just returns None between frames.
        poll_secs = 1 / (float(self._params.video_out_framerate) or 30)
        try:
            while True:
                await asyncio.sleep(poll_secs)
                frame = self._connection.read_video_frame()
                if frame is None:
                    continue
                rgb = _i420_to_rgb(frame.data, frame.width, frame.height)
                await self.push_video_frame(
                    InputImageRawFrame(image=rgb, size=(frame.width, frame.height), format="RGB")
                )
        except asyncio.CancelledError:
            raise
        except Exception as e:
            await self.push_error(f"SIP video reader failed: {e}", exception=e)

    async def _receive_audio(self):
        # Expected conditions (no call, audio not active, renegotiation)
        # are absorbed by the connection's media taps; anything escaping
        # here is unexpected, and dying silently would leave the pipeline
        # deaf — surface it as a pipeline error instead.
        try:
            while True:
                await asyncio.sleep(AUDIO_IN_POLL_SECS)
                unheard = self._transport._unheard_connection()
                if unheard is not None:
                    unheard.read_audio(AUDIO_IN_DISCARD_BYTES)
                transfer = self._transport._transfer
                if transfer is not None:
                    # The bot hears neither call of a transfer it carries.
                    self._connection.read_audio(AUDIO_IN_DISCARD_BYTES)
                    transfer.target.read_audio(AUDIO_IN_DISCARD_BYTES)
                    continue
                if not self._streaming:
                    continue
                connection = self._transport._media_connection()
                info = connection.audio_info()
                if info is None or not info.rx_sample_rate:
                    continue
                rx_rate = info.rx_sample_rate
                rx_channels = info.rx_channels or 1
                max_bytes = int(rx_rate * AUDIO_IN_POLL_SECS) * 2 * rx_channels * AUDIO_IN_CATCHUP
                pcm = connection.read_audio(max_bytes)
                if not pcm:
                    continue
                in_channels = self._params.audio_in_channels
                pcm = await _convert_audio(
                    self._resampler, pcm, rx_rate, rx_channels, self.sample_rate, in_channels
                )
                if not pcm:
                    continue
                await self.push_audio_frame(
                    InputAudioRawFrame(
                        audio=pcm, sample_rate=self.sample_rate, num_channels=in_channels
                    )
                )
        except asyncio.CancelledError:
            raise
        except Exception as e:
            await self.push_error(f"SIP audio reader failed: {e}", exception=e)


class SIPOutputTransport(BaseOutputTransport):
    """Writes pipeline audio and DTMF to the call."""

    def __init__(self, transport: "SIPTransport", connection: SIPConnection, params: SIPParams):
        """Initialize the output transport.

        Args:
            transport: The parent transport, for event emission.
            connection: The shared SIP connection.
            params: Transport configuration.
        """
        super().__init__(params)
        self._transport = transport
        self._connection = connection
        self._resampler = _CallResampler()
        self._hold_mixer = params.hold_mixer
        self._hold_music_task: asyncio.Task | None = None
        self._hold_mixer_started = False
        connection.add_event_handler("media_restarted", self._on_media_restarted)

    async def setup(self, setup: FrameProcessorSetup):
        """Set up the transport and attach the shared connection."""
        await super().setup(setup)
        try:
            await self._connection.connect()
        except Exception as e:
            await self._transport._report_error(str(e))
            raise

    async def start(self, frame: StartFrame):
        """Mark the transport ready."""
        await super().start(frame)
        if self._hold_mixer and not self._hold_mixer_started:
            self._hold_mixer_started = True
            await self._hold_mixer.start(self.sample_rate)
        await self.set_transport_ready(frame)

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        """Process a frame, flushing queued call audio on interruption.

        The transmit buffer holds up to ``AUDIO_OUT_BUFFER_SECS`` of
        already-written audio; without the flush that much stale bot
        speech would still play after an interruption.
        """
        await super().process_frame(frame, direction)
        # Flush after the base has cancelled (and awaited) the audio sender, so a
        # sender waking from its high-water sleep cannot write one more chunk into
        # the buffer after it is emptied.
        if isinstance(frame, InterruptionFrame):
            self._transport._media_connection().flush_tx()

    async def stop(self, frame: EndFrame):
        """Flush the base transport and release the shared connection."""
        await super().stop(frame)
        await self._teardown()

    async def cancel(self, frame: CancelFrame):
        """Tear down immediately and release the shared connection."""
        await super().cancel(frame)
        await self._teardown()

    async def cleanup(self):
        """Clean up, releasing the shared connection if still held."""
        await super().cleanup()
        await self._teardown()

    async def _teardown(self):
        keeps_call = self._transport._keeps_call_transfer(self)
        if not keeps_call:
            await self._transport._before_leave()
        await self.set_hold_music(False)
        if self._hold_mixer and self._hold_mixer_started:
            self._hold_mixer_started = False
            await self._hold_mixer.stop()
        if not keeps_call:
            await self._connection.disconnect()

    async def _on_media_restarted(self, connection, kind: str):
        if kind == "audio":
            self._resampler.reset()

    async def set_hold_music(self, playing: bool, *, or_ring_tone: bool = False):
        """Start or stop playing ``hold_mixer`` to the transport's own call.

        Args:
            playing: Whether the caller should hear it.
            or_ring_tone: Play a ring tone when there is no ``hold_mixer``.
        """
        if playing:
            mixer = self._hold_mixer if self._hold_mixer_started else None
            if mixer is None and or_ring_tone and self.sample_rate:
                mixer = _RingToneMixer()
                await mixer.start(self.sample_rate)
            if mixer is not None and self._hold_music_task is None:
                self._hold_music_task = self.create_task(self._send_hold_music(mixer))
        elif self._hold_music_task is not None:
            task, self._hold_music_task = self._hold_music_task, None
            await self.cancel_task(task)
            # Music already written would delay the bot's first words.
            self._connection.flush_tx()

    async def _send_hold_music(self, mixer: BaseAudioMixer | None = None):
        # The pipeline's own audio goes to the other call of the transfer
        # meanwhile, or nowhere, so this is the only writer on the caller's call.
        mixer = mixer or self._hold_mixer
        if mixer is None:
            return
        silence = bytes(int(self.sample_rate * AUDIO_HOLD_CHUNK_SECS) * 2)
        resampler = _CallResampler()
        while True:
            await asyncio.sleep(AUDIO_HOLD_CHUNK_SECS)
            info = self._connection.audio_info()
            if info is None or not info.tx_sample_rate or not info.tx_ready:
                continue
            tx_rate = info.tx_sample_rate
            tx_channels = info.tx_channels or 1
            bytes_per_sec = tx_rate * 2 * tx_channels
            missing = int(AUDIO_OUT_BUFFER_SECS * bytes_per_sec) - info.tx_buffered
            chunk_bytes = int(AUDIO_HOLD_CHUNK_SECS * bytes_per_sec)
            for _ in range(-(-missing // chunk_bytes) if missing > 0 else 0):
                audio = await _convert_audio(
                    resampler, await mixer.mix(silence), self.sample_rate, 1, tx_rate, tx_channels
                )
                if audio:
                    self._connection.write_audio(audio)

    async def write_frame(self, frame: Frame) -> bool:
        """Write audio and video frames and DTMF to the call, and start a call transfer.

        A ``SIPCallTransferFrame`` reaches this after the speech queued before
        it, and the transfer starts once that speech has been sent.

        Args:
            frame: The frame to write.

        Returns:
            Whether the transport took the frame.
        """
        written = False
        if isinstance(frame, OutputAudioRawFrame):
            written = await self._write_audio_frame(frame)
        elif isinstance(frame, OutputImageRawFrame):
            written = await self._write_video_frame(frame)
        elif isinstance(frame, (OutputDTMFFrame, OutputDTMFUrgentFrame)):
            await self._write_dtmf(frame)
            written = True
        elif isinstance(frame, SIPCallTransferFrame):
            await self._start_call_transfer(frame)
            written = True
        return written

    async def _write_audio_frame(self, frame: OutputAudioRawFrame) -> bool:
        """Write one audio buffer to the call, at its rate and channel count.

        The call's transmit buffer never blocks and rejects what it
        cannot hold, so this paces the pipeline against the transmit
        clock: excess buffer fill is slept off before writing, and a
        rejected remainder is retried until the call takes it.

        The frame is converted from its own rate and channel count, so a
        mono frame plays correctly whatever ``audio_out_channels`` is.
        """
        if self._transport._transfer is not None:
            # The bot does not speak into a transfer it carries.
            return True
        connection = self._transport._media_connection()
        info = connection.audio_info()
        if info is None or not info.tx_sample_rate:
            return False
        tx_rate = info.tx_sample_rate
        tx_channels = info.tx_channels or 1
        audio = await _convert_audio(
            self._resampler,
            frame.audio,
            frame.sample_rate,
            frame.num_channels,
            tx_rate,
            tx_channels,
        )
        if not audio:
            # The stream resampler is still priming; the frame was consumed.
            return True
        bytes_per_sec = tx_rate * 2 * tx_channels
        high_water = int(AUDIO_OUT_BUFFER_SECS * bytes_per_sec)
        if info.tx_buffered > high_water:
            await asyncio.sleep((info.tx_buffered - high_water) / bytes_per_sec)
        while audio:
            accepted = connection.write_audio(audio)
            audio = audio[accepted:]
            if audio:
                info = connection.audio_info()
                if info is None or not info.tx_ready:
                    return False
                await asyncio.sleep(AUDIO_OUT_RETRY_SECS)
        return True

    async def _write_video_frame(self, frame: OutputImageRawFrame) -> bool:
        """Write one video frame to the call, converting RGB to I420.

        The base sender has already resized the frame to
        ``video_out_width`` × ``video_out_height``, which the transport
        aligned with the call's geometry at construction.
        """
        if frame.format != "RGB":
            logger.warning(f"{self} dropping video frame with format {frame.format!r} (need RGB)")
            return False
        width, height = frame.size
        i420 = _rgb_to_i420(frame.image, width, height)
        try:
            return self._connection.write_video_frame(i420)
        except ValueError as e:
            # Geometry drifted from the call's configured size.
            logger.warning(f"{self} video frame refused: {e}")
            return False

    async def _start_call_transfer(self, frame: SIPCallTransferFrame):
        """Start a queued call transfer once the speech before it has been sent."""
        await self._drain_tx()
        error = await self._transport.sip_call_transfer(frame.settings)
        if error:
            await self.push_error(f"Unable to transfer SIP call: {error}")

    async def _drain_tx(self):
        """Wait until the call has sent what was written to it."""
        waited = 0.0
        while waited < AUDIO_OUT_DRAIN_SECS:
            info = self._transport._media_connection().audio_info()
            if info is None or not info.tx_ready or not info.tx_buffered:
                return
            await asyncio.sleep(AUDIO_OUT_RETRY_SECS)
            waited += AUDIO_OUT_RETRY_SECS

    def _supports_native_dtmf(self) -> bool:
        return True

    async def _write_dtmf(self, frame: OutputDTMFFrame | OutputDTMFUrgentFrame):
        if not frame.buttons:
            return
        # Route through the transport's never-raise surface: a DTMF frame
        # can arrive with no active call (queued across a hangup, or
        # before establishment), and an exception here would kill the
        # media sender task for the rest of the session.
        error = await self._transport.send_dtmf({"tones": frame.to_string()})
        if error:
            logger.warning(f"{self} unable to send DTMF: {error}")


class SIPTransport(BaseTransport):
    """A SIP endpoint as a Pipecat transport.

    The application constructs a
    :class:`~pipecat.transports.sip.connection.SIPConnection` (the
    account and stack settings) and hands it to the transport; the
    transport owns the call's relationship to the pipeline. One call per
    transport instance — run several instances to hold several
    conversations on one account, **each with its own connection** (the
    transport binds event handlers to the connection it is given, so a
    connection is not reusable across transport instances). More than two
    concurrent calls needs the connections' ``max_concurrent_calls`` raised
    from its default of 2 (it is runtime-wide — set it on every connection).

    See the module docstring for the DailyTransport compatibility
    matrix.

    Example::

        connection = SIPConnection(user="1001", domain="example.com", password="...")
        transport = SIPTransport(connection, SIPParams(audio_in_enabled=True,
                                                       audio_out_enabled=True))

        @transport.event_handler("on_client_connected")
        async def on_client_connected(transport, participant):
            ...
    """

    def __init__(
        self,
        connection: SIPConnection,
        params: SIPParams | None = None,
        input_name: str | None = None,
        output_name: str | None = None,
    ):
        """Initialize the transport.

        Args:
            connection: The SIP connection to run the call over.
            params: Transport configuration.
            input_name: Optional name for the input processor.
            output_name: Optional name for the output processor.
        """
        super().__init__(input_name=input_name, output_name=output_name)
        self._connection = connection
        self._params = params or SIPParams()
        for name in ("audio_in_channels", "audio_out_channels"):
            if getattr(self._params, name) not in (1, 2):
                raise ValueError(f"SIPParams.{name} must be 1 or 2")
        self._input: SIPInputTransport | None = None
        self._output: SIPOutputTransport | None = None

        self._dial_in_session_id = ""
        self._dial_out_session_id = ""
        self._dialout_progressed = False
        self._other_participant_has_joined = False
        self._left = False

        # An attended transfer with a briefing places a second call, to
        # the transfer target. The pipeline hears and speaks to one call
        # at a time: the caller's, or the target's while the bot briefs it.
        self._agent: SIPConnection | None = None
        self._agent_answered = False
        self._agent_to_end_point = ""
        self._on_agent_leg = False
        self._completing_transfer = False

        # A transfer the transport carries itself (sip_call_transfer). Once
        # its two calls are bridged the bot's call is reported as ended,
        # which the caller's call closing later must not report again.
        self._transfer: _CallTransfer | None = None
        self._call_end_reported = False
        self._transfer_tasks: set = set()
        # A transferred call that outlives the pipeline: the task that
        # carries it to its end, and the processors whose hold on the
        # connection is released then.
        self._carrying: asyncio.Task | None = None
        self._connection_holders: set = set()

        # The call's video geometry must match what the base sender
        # produces; align the (not yet connected) connection with the
        # params — a late mismatch raises in configure_video.
        if self._params.video_out_enabled:
            connection.configure_video(
                (self._params.video_out_width, self._params.video_out_height),
                float(self._params.video_out_framerate),
            )

        # Register supported handlers. The user will only be able to
        # register these handlers.
        self._register_event_handler("on_connected")
        self._register_event_handler("on_left")
        self._register_event_handler("on_before_leave", sync=True)
        self._register_event_handler("on_error")
        self._register_event_handler("on_call_state_updated")
        self._register_event_handler("on_client_connected")
        self._register_event_handler("on_client_disconnected")
        self._register_event_handler("on_dialin_connected")
        self._register_event_handler("on_dialin_ready")
        self._register_event_handler("on_dialin_stopped")
        self._register_event_handler("on_dialin_error")
        self._register_event_handler("on_dialin_warning")
        self._register_event_handler("on_dialout_answered")
        self._register_event_handler("on_dialout_connected")
        self._register_event_handler("on_dialout_stopped")
        self._register_event_handler("on_dialout_error")
        self._register_event_handler("on_dialout_warning")
        self._register_event_handler("on_dtmf_event")
        self._register_event_handler("on_sip_info")
        self._register_event_handler("on_first_participant_joined")
        self._register_event_handler("on_participant_joined")
        self._register_event_handler("on_participant_left")
        self._register_event_handler("on_participant_updated")
        self._register_event_handler("on_call_quality_stats")
        self._register_event_handler("on_attended_transfer_answered")
        self._register_event_handler("on_attended_transfer_failed")
        self._register_event_handler("on_call_transfer_initiated")
        self._register_event_handler("on_call_transfer_answered")
        self._register_event_handler("on_call_transfer_completed")

        connection.add_event_handler("connected", self._on_connected)
        connection.add_event_handler("disconnected", self._on_disconnected)
        connection.add_event_handler("registered", self._on_registered)
        connection.add_event_handler("incoming", self._on_incoming)
        connection.add_event_handler("call_progress", self._on_call_progress)
        connection.add_event_handler("call_established", self._on_call_established)
        connection.add_event_handler("call_closed", self._on_call_closed)
        connection.add_event_handler("call_failed", self._on_call_failed)
        connection.add_event_handler("dtmf", self._on_dtmf)
        connection.add_event_handler("info", self._on_info)
        connection.add_event_handler("remote_hold", self._on_remote_hold)
        connection.add_event_handler("renegotiated", self._on_renegotiated)
        connection.add_event_handler("audio_warning", self._on_audio_warning)

    @property
    def connection(self) -> SIPConnection:
        """The SIP connection the call runs over.

        The same object whether the application built it or
        :func:`pipecat.runner.utils.create_transport` did. It gives what
        the transport does not wrap: the ``incoming`` event with
        ``answer()`` and ``reject()`` for a transport that does not
        answer by itself, and call facts such as ``media_encrypted``.
        """
        return self._connection

    def _media_connection(self) -> SIPConnection:
        """The connection whose call the pipeline hears and speaks to."""
        if self._on_agent_leg and self._agent is not None:
            return self._agent
        return self._connection

    def _unheard_connection(self) -> SIPConnection | None:
        """The other call of a transfer, which the pipeline is not on; None without one."""
        if self._agent is None:
            return None
        return self._connection if self._on_agent_leg else self._agent

    def input(self) -> FrameProcessor:
        """The input frame processor, created on first use."""
        if self._input is None:
            self._input = SIPInputTransport(self, self._connection, self._params)
        return self._input

    def output(self) -> FrameProcessor:
        """The output frame processor, created on first use."""
        if self._output is None:
            self._output = SIPOutputTransport(self, self._connection, self._params)
        return self._output

    #
    # Daily-verbatim call control
    #

    async def start_dialout(self, settings=None) -> tuple[str, str | None]:
        """Start a dial-out call.

        Args:
            settings: ``sipUri`` for a direct SIP target, or
                ``phoneNumber`` (with :attr:`SIPParams.trunk`) for a
                PSTN-style target; optional ``video`` — ``True`` offers
                sendrecv, a direction string offers that direction
                (``"inactive"`` negotiates video without activating it,
                so :meth:`set_video_direction` can bring it up later) —
                and ``headers`` (dict of extra INVITE headers — a
                SIP-only addition).

        Returns:
            A ``(session_id, error)`` pair; ``error`` is None on success.
        """
        settings = settings or {}
        if self._connection.has_active_call:
            return "", "transport already has an active call"
        uri = settings.get("sipUri")
        phone = settings.get("phoneNumber")
        if not uri and phone:
            if not self._params.trunk:
                return "", "phoneNumber dial-out requires SIPParams.trunk"
            uri = f"sip:{phone}@{self._params.trunk}"
        if not uri:
            return "", "settings must include 'sipUri' or 'phoneNumber'"
        try:
            video = settings.get("video", False)
            session_id = await self._connection.dial(
                uri,
                headers=settings.get("headers"),
                video=video if isinstance(video, str) else bool(video),
            )
        except Exception as e:
            logger.error(f"{self} unable to start dialout: {e}")
            return "", str(e)
        self._dial_out_session_id = session_id
        self._dialout_progressed = False
        return session_id, None

    async def stop_dialout(self, participant_id) -> str | None:
        """Stop a dial-out call.

        Args:
            participant_id: The dial-out call's session id.

        Returns:
            An error description, or None on success.
        """
        if not participant_id or participant_id != self._connection.session_id:
            return "no such dial-out session"
        try:
            await self._connection.hangup()
        except Exception as e:
            return str(e)
        return None

    async def set_hangup_headers(self, headers: dict | None) -> str | None:
        """Set the custom headers for the message that ends the active call.

        A contact-center platform reads from the bot's BYE where to route
        the caller next. The headers are sent however the call ends: on an
        ``EndFrame``, on :meth:`stop_dialout`, when the pipeline is
        cancelled, when the call receives no audio for ``rtp_timeout``
        seconds, and on the answer to the far end's own hang-up. Call it
        at any time once the call is connected; each call replaces the
        headers set before, and None clears them. A SIP-only addition; see
        :meth:`SIPConnection.set_hangup_headers
        <pipecat.transports.sip.connection.SIPConnection.set_hangup_headers>`.

        Example::

            await transport.set_hangup_headers({"X-RouteType": "queue", "X-RouteValue": "billing"})
            await task.queue_frames([TTSSpeakFrame("Connecting you now."), EndFrame()])

        Args:
            headers: Header names to values, or None to send none.

        Returns:
            An error description, or None on success.
        """
        try:
            await self._connection.set_hangup_headers(headers)
        except Exception as e:
            return str(e)
        return None

    async def send_dtmf(self, settings) -> str | None:
        """Send DTMF tones on the active call.

        The wire method is a property of the connection's account
        (``SIPConnection(dtmf_mode=...)``), not a per-request choice as
        it is on Daily: a ``method`` in the settings is validated
        against the connection's mode rather than switching it.

        Args:
            settings: ``tones`` (the digits); optional ``sessionId``
                (defaults to the transport's live call) and ``method``
                (``"telephone-event"`` or ``"sip-info"``; must match the
                connection's ``dtmf_mode``).

        Returns:
            An error description, or None on success.
        """
        settings = settings or {}
        session_id = (
            settings.get("sessionId") or self._dial_out_session_id or self._dial_in_session_id
        )
        if not session_id:
            return "Can't send DTMF if 'sessionId' is not set"
        if session_id != self._connection.session_id:
            return "no such session"
        method = settings.get("method")
        if method is not None:
            allowed_modes = {"telephone-event": ("rtpevent", "auto"), "sip-info": ("info", "auto")}
            modes = allowed_modes.get(method)
            if modes is None:
                return f"unknown DTMF method {method!r}"
            if self._connection.dtmf_mode not in modes:
                return (
                    f"connection is configured for {self._connection.dtmf_mode!r} DTMF; "
                    f"construct SIPConnection(dtmf_mode=...) to use {method!r}"
                )
        tones = settings.get("tones")
        if not tones:
            return "Can't send DTMF if 'tones' is not set"
        try:
            await self._connection.send_dtmf(tones)
        except Exception as e:
            return str(e)
        return None

    async def sip_call_transfer(self, settings) -> str | None:
        """Transfer the call to another destination, carried by this transport.

        The transport calls ``toEndPoint`` and, when it answers, connects
        the caller to it and carries the audio between the two calls
        itself. Nothing is asked of the far end and no REFER is sent, so
        it works where :meth:`sip_refer` and :meth:`sip_attended_transfer`
        do not. From this call on the bot neither hears nor speaks to the
        caller. DTMF digits either party sends reach the other. The two
        calls end together when either party hangs up, when
        :meth:`sip_end_call_transfer` is called, or at
        :attr:`SIPParams.call_transfer_max_secs`.

        The connected call lives in this process and outlives the
        pipeline: once the target has answered, the pipeline can end and
        the two parties keep talking. The process must stay up for it;
        see :func:`wait_for_call_transfers`. A pipeline that ends while
        the target still rings ends the transfer.

        Returns once the call to the target is placed, before it is
        answered. While it rings the caller hears
        :attr:`SIPParams.hold_mixer`, or a ring tone when none is set. A
        target that does not answer, is busy or refuses ends the caller's
        call; with ``returnOnFailure`` the bot is back in the call with
        the caller instead, and ``on_call_transfer_completed`` says why.

        Transfers at once, ahead of audio still queued in the pipeline, so
        the caller can miss the end of what the bot is saying. To transfer
        after queued audio has played, push a :class:`SIPCallTransferFrame`
        instead.

        Example::

            await transport.sip_call_transfer({
                "toEndPoint": "sip:agents@pbx.example.com",
                "callerName": "Support line",
                "sipHeaders": {"X-Case": "1234"},
            })

        Args:
            settings: ``toEndPoint``, the destination: a ``sip:`` URI, or
                a phone number that starts with ``+``, which is called
                through :attr:`SIPParams.trunk`. Optional ``sessionId``
                (the call to transfer; defaults to the active call),
                ``callerName`` (the name the target sees beside the
                transport's own address), ``sipHeaders`` (header names
                to string values, sent on the call to the target) and
                ``returnOnFailure`` (True keeps the caller's call when
                the target is not reached).
                Daily's ``callerId``, ``extension`` and
                ``waitBeforeExtensionDialSec`` are refused.

        Returns:
            An error description, or None once the target is being called.
        """
        uri, sip_headers, caller_name, error = self._call_transfer_target(settings)
        if error:
            return error
        target = self._connection.consult_connection()
        target.add_event_handler("call_answered", self._on_transfer_target_answered)
        target.add_event_handler("call_failed", self._on_transfer_target_failed)
        target.add_event_handler("call_closed", self._on_transfer_target_closed)
        target.add_event_handler("dtmf", self._on_transfer_target_dtmf)
        target.add_event_handler("audio_warning", self._on_transfer_target_audio_warning)
        caller = self._connection.call_data()
        data = {
            "sessionId": caller.get("sessionId"),
            "sipCallId": caller.get("sipCallId"),
            "toEndPoint": settings["toEndPoint"],
        }
        transfer = _CallTransfer(
            target=target, data=data, return_on_failure=bool(settings.get("returnOnFailure"))
        )
        self._transfer = transfer
        # Speech already written for the caller would otherwise play on.
        self._connection.flush_tx()
        await self._set_transfer_wait_sound(True)
        try:
            await target.connect()
            await target.dial(uri, headers=sip_headers, display_name=caller_name)
        except Exception as e:
            # Nothing was placed: the caller's call is as it was.
            if self._transfer is transfer:
                self._transfer = None
            await self._set_transfer_wait_sound(False)
            await self._teardown_consult(target)
            return str(e)
        await self._call_event_handler("on_call_transfer_initiated", dict(data))
        return None

    async def _set_transfer_wait_sound(self, playing: bool):
        """What the caller hears while a call transfer's target rings."""
        if self._output:
            await self._output.set_hold_music(playing, or_ring_tone=True)

    def _call_transfer_target(self, settings) -> tuple[str, dict | None, str | None, str | None]:
        """Check a call transfer's settings: ``(uri, sipHeaders, callerName, error)``."""
        settings = settings or {}

        def refused(error: str):
            return "", None, None, error

        unsupported = [key for key in _PSTN_TRANSFER_SETTINGS if settings.get(key) is not None]
        if unsupported:
            return refused(f"sip_call_transfer does not support {', '.join(unsupported)}")
        session_id = (
            settings.get("sessionId") or self._dial_out_session_id or self._dial_in_session_id
        )
        if not session_id:
            return refused("Can't transfer SIP call if 'sessionId' is not set")
        if session_id != self._connection.session_id:
            return refused("no such session")
        to_end_point = settings.get("toEndPoint")
        if not to_end_point:
            return refused("Can't transfer SIP call if 'toEndPoint' is not set")
        if not isinstance(to_end_point, str):
            return refused("toEndPoint must be a string")
        if to_end_point.startswith("+"):
            if not self._params.trunk:
                return refused("a phone number toEndPoint requires SIPParams.trunk")
            uri = f"sip:{to_end_point}@{self._params.trunk}"
        elif to_end_point.startswith(("sip:", "sips:")):
            uri = to_end_point
        else:
            return refused(f'toEndPoint: {to_end_point} must start with either "sip:" or "+"')
        try:
            sip_headers = _validate_headers(settings.get("sipHeaders"))
        except ValueError as e:
            return refused(str(e))
        caller_name = settings.get("callerName")
        if caller_name is not None and not isinstance(caller_name, str):
            return refused("callerName must be a string")
        if not isinstance(settings.get("returnOnFailure", False), bool):
            return refused("returnOnFailure must be true or false")
        if self._transfer is not None:
            return refused("a call transfer is already in progress")
        if self._agent is not None:
            return refused("an attended transfer is already in progress")
        return uri, sip_headers, caller_name, None

    async def _on_transfer_target_answered(self, connection, data: dict):
        transfer = self._transfer
        if transfer is None or connection is not transfer.target or transfer.answered:
            return
        transfer.answered = True
        try:
            # The answer is reported before the target's call has finished
            # setting up, which the bridge needs.
            await connection.wait_established()
            if self._transfer is not transfer:
                # The transfer ended while the target's call was setting up.
                return
            await self._set_transfer_wait_sound(False)
            await self._connection.bridge(connection)
        except Exception as e:
            await self._fail_call_transfer(transfer, str(e))
            return
        if self._transfer is not transfer:
            return
        await self._call_transfer_bridged(transfer)

    async def _call_transfer_bridged(self, transfer: _CallTransfer):
        """The two calls of a transfer are bridged: bound the call and report it."""
        transfer.bridged = True
        max_secs = self._params.call_transfer_max_secs
        if max_secs is not None:
            transfer.limit = asyncio.get_running_loop().call_later(
                max_secs, self._on_call_transfer_time_limit, transfer
            )
        # The bot's part in the call is over, and is reported the way a
        # call's end is; the two calls themselves go on without it.
        self._call_end_reported = True
        await self._report_call_ended(self._connection.call_data(), transferred=True)
        await self._call_event_handler("on_call_transfer_answered", dict(transfer.data))

    async def _on_transfer_target_failed(self, connection, data: dict):
        transfer = self._transfer
        if transfer is not None and connection is transfer.target:
            await self._fail_call_transfer(
                transfer,
                data.get("message", ""),
                status=data.get("sipStatusCode"),
                reason=data.get("sipReasonPhrase", ""),
            )

    async def _on_transfer_target_closed(self, connection, data: dict):
        transfer = self._transfer
        if transfer is None or connection is not transfer.target:
            return
        if transfer.bridged:
            await self._end_call_transfer(transfer, hang_up_caller=True, ended_by="target")
        else:
            await self._fail_call_transfer(transfer, data.get("reason", ""))

    def _keeps_call_transfer(self, processor: FrameProcessor) -> bool:
        """Whether a processor that is shutting down must leave the connection up.

        A transferred call goes on after the pipeline has ended; the
        transport then carries it alone, and disconnects when it is over.
        A transfer whose target has not answered ends with the pipeline.
        """
        transfer = self._transfer
        if transfer is None or not transfer.bridged:
            return False
        self._connection_holders.add(processor)
        if self._carrying is None:
            _CARRIED.add(self)
            # A plain task: the pipeline's task manager must not own it.
            self._carrying = asyncio.get_running_loop().create_task(
                self._carry_call_transfer(transfer)
            )
        return True

    async def _carry_call_transfer(self, transfer: _CallTransfer):
        """Keep a transferred call up after the pipeline's end, then disconnect."""
        try:
            await transfer.over.wait()
        except asyncio.CancelledError:
            # The process is stopping: hang both parties up first.
            await self._end_call_transfer(transfer, hang_up_caller=True, ended_by="shutdown")
            raise
        finally:
            await self._before_leave()
            holders, self._connection_holders = self._connection_holders, set()
            for _ in holders:
                try:
                    await self._connection.disconnect()
                except Exception as e:
                    logger.debug(f"{self} disconnecting after a call transfer: {e}")
            _CARRIED.discard(self)
            self._carrying = None

    def _on_call_transfer_time_limit(self, transfer: _CallTransfer):
        if self._transfer is not transfer:
            return
        logger.warning(
            f"{self} ending a transferred call at its time limit of "
            f"{self._params.call_transfer_max_secs} s (SIPParams.call_transfer_max_secs)"
        )
        self._transfer_tasks.add(
            task := asyncio.ensure_future(
                self._end_call_transfer(transfer, hang_up_caller=True, ended_by="time_limit")
            )
        )
        task.add_done_callback(self._transfer_tasks.discard)

    async def sip_end_call_transfer(self) -> str | None:
        """End the call :meth:`sip_call_transfer` connected.

        Hangs up both the caller and the target. The bot is out of such a
        call, so this is how an application ends one itself; the call
        also ends when either party hangs up, or at
        :attr:`SIPParams.call_transfer_max_secs`. While the target still
        rings, this calls the transfer off the same way.

        Returns:
            An error description, or None on success.
        """
        transfer = self._transfer
        if transfer is None:
            return "no call transfer is in progress"
        if transfer.bridged:
            await self._end_call_transfer(transfer, hang_up_caller=True, ended_by="application")
        else:
            transfer.return_on_failure = False
            await self._fail_call_transfer(transfer, "the application ended the transfer")
        return None

    async def _on_transfer_target_dtmf(self, connection, digit_event, session_id):
        transfer = self._transfer
        if transfer is not None and connection is transfer.target:
            await self._forward_dtmf(transfer, self._connection, digit_event.digit)

    async def _on_transfer_target_audio_warning(self, connection, warning, direction, session_id):
        # The bot never feeds or reads the target's call itself, so only a
        # slipping bridge is worth a line.
        if getattr(warning, "direction", None) == "bridge":
            await self._on_audio_warning(connection, warning, direction, session_id)

    async def _forward_dtmf(self, transfer: _CallTransfer, to: SIPConnection, digit: str):
        """Send a digit one bridged call received on the other call.

        The bridge carries audio only. The digit goes out in the receiving
        connection's own ``dtmf_mode``, whichever way it arrived.
        """
        if not transfer.bridged:
            return
        async with transfer.digits:
            if self._transfer is not transfer:
                return
            try:
                await to.send_dtmf(digit)
            except Exception as e:
                logger.debug(f"{self} forwarding DTMF digit {digit!r}: {e}")

    async def _fail_call_transfer(
        self,
        transfer: _CallTransfer,
        message: str,
        *,
        status: int | None = None,
        reason: str = "",
        hang_up_caller: bool = True,
    ):
        """The target was not reached: drop its call, and end the caller's or return to it."""
        if self._transfer is not transfer:
            return
        logger.debug(f"{self} call transfer failed: {message}")
        hang_up_caller = hang_up_caller and not transfer.return_on_failure
        failed: dict = {"completeStatus": "failed", "errorMsg": message}
        if status is None:
            # A call that closes before it is established gives its status
            # in the close reason alone.
            found = _SIP_FAILURE.search(message)
            if found:
                status, reason = int(found.group(1)), found.group(2).strip()
        if status is not None:
            failed["sipStatusCode"] = status
            failed["sipReasonPhrase"] = reason
        await self._end_call_transfer(transfer, hang_up_caller=hang_up_caller, completed=failed)

    async def _end_call_transfer(
        self,
        transfer: _CallTransfer,
        *,
        hang_up_caller: bool,
        ended_by: str = "",
        completed: dict | None = None,
    ):
        """End a call transfer: drop the target's call and, when asked, the caller's.

        Args:
            transfer: The transfer to end.
            hang_up_caller: Whether the caller's call is ended too.
            ended_by: Who ended a bridged call: ``"caller"``, ``"target"``,
                ``"time_limit"``, ``"application"`` or ``"shutdown"``.
            completed: What ``on_call_transfer_completed`` reports beside the
                transfer's own data, when it is not a bridged call ending.
        """
        if self._transfer is not transfer:
            return
        if completed is None:
            completed = {"completeStatus": "completed", "endedBy": ended_by}
        # Forget the transfer first: the events its teardown raises are
        # then no longer this transfer's.
        self._transfer = None
        if transfer.limit is not None:
            transfer.limit.cancel()
        if not transfer.bridged:
            await self._set_transfer_wait_sound(False)
        await self._teardown_consult(transfer.target)
        if hang_up_caller and self._connection.has_active_call:
            try:
                await self._connection.hangup()
            except Exception as e:
                logger.debug(f"{self} hanging the caller up after a call transfer: {e}")
        await self._call_event_handler("on_call_transfer_completed", {**transfer.data, **completed})
        transfer.over.set()

    async def sip_refer(self, settings) -> str | None:
        """Send a SIP REFER for the call (blind transfer).

        The caller is asked to call ``toEndPoint`` itself; on success this
        call closes. Needs a peer that processes REFER — a SIP PBX or
        registrar, not a carrier PSTN trunk. For a transfer that confirms the
        target answered first, see :meth:`sip_attended_transfer`.

        ``sipHeaders`` carries call context to the destination, so the
        caller does not have to repeat it: a contact center's
        ``User-to-User`` data, or a case number in an ``X-`` header. The
        headers travel attached to the destination URI, and the far end
        sets them on the call it places. Put them all in ``sipHeaders``:
        a ``toEndPoint`` that already carries headers (after a ``?``) is
        refused when ``sipHeaders`` is given too.

        Example::

            await transport.sip_refer({
                "toEndPoint": "sip:agents@pbx.example.com",
                "sipHeaders": {"User-to-User": "56a390f3;encoding=hex", "X-Case": "1234"},
            })

        Args:
            settings: ``toEndPoint`` (the destination URI); optional
                ``sessionId`` and ``sipHeaders`` (header names to values).

        Returns:
            An error description, or None on success.
        """
        return await self._refer(settings)

    async def sip_attended_transfer(self, settings) -> str | None:
        """Attended transfer: dial a target, confirm it answers, then splice.

        Places a consultation call to ``toEndPoint``, waits for it to be
        answered, then sends a REFER with a Replaces header on the active
        call so the two peers connect directly. On success both of the
        transport's legs close — the parties now talk without the bot — and
        the active call's close is reported with reason ``"transferred"``.

        Unlike :meth:`sip_refer`, the target is confirmed up before the caller
        is moved. Both transfers are REFER-based and need a peer that
        processes REFER/Replaces — a SIP PBX or registrar (FreeSWITCH,
        Asterisk, Kamailio), **not** a carrier PSTN trunk. A SIP-only addition
        (DailyTransport has no attended-transfer verb); for the cloud-mediated
        transfer that needs nothing from the far end, see
        :meth:`sip_call_transfer`.

        Args:
            settings: ``toEndPoint`` (the target URI); optional ``sessionId``
                (the leg to transfer; defaults to the active call) and
                ``sipHeaders`` (header names to values), sent on the
                consultation call so the target has the call's context when
                it rings.

        Returns:
            An error description, or None on success.
        """
        to_end_point, sip_headers, error = self._attended_transfer_target(settings)
        if error:
            return error
        # The consult leg is a sibling connection on the same account (a shared,
        # already-registered UA); it is dialed, spliced, and torn down entirely
        # within this call, so the bot never addresses it directly.
        consult = self._connection.consult_connection()
        try:
            await consult.connect()
            await consult.dial(to_end_point, headers=sip_headers)
            await consult.wait_established()
        except Exception as e:
            # The splice never started, so the active call is untouched.
            await self._teardown_consult(consult)
            return str(e)
        try:
            await self._connection.attended_transfer(consult)
        except Exception as e:
            await self._teardown_consult(consult)
            # attended_transfer holds the active call before the REFER; a failed
            # splice leaves it on hold, so resume it to keep talking to the caller.
            if self._connection.has_active_call:
                try:
                    await self._connection.resume()
                except Exception as resume_error:
                    logger.debug(f"{self} resume after failed transfer: {resume_error}")
            return str(e)
        # Success: the active call has already closed with reason "transferred"
        # (attended_transfer completes only once it does). The consult leg's own
        # close follows from the peer's Replaces; a BYE from us now only tears
        # down that already-replaced dialog, so releasing it here is safe.
        await self._teardown_consult(consult)
        return None

    async def _teardown_consult(self, consult):
        # Hang up whatever consult leg survives and release its runtime owner;
        # never let teardown raise out of a transfer method (which must return
        # an error string, not throw). A no-op if connect never succeeded.
        try:
            await consult.disconnect()
        except Exception as e:
            logger.debug(f"{self} consult leg teardown: {e}")

    def _attended_transfer_target(self, settings) -> tuple[str, dict | None, str | None]:
        """Check an attended transfer's settings: ``(toEndPoint, sipHeaders, error)``."""
        settings = settings or {}
        session_id = (
            settings.get("sessionId") or self._dial_out_session_id or self._dial_in_session_id
        )
        if not session_id:
            return "", None, "Can't transfer SIP call if 'sessionId' is not set"
        if session_id != self._connection.session_id:
            return "", None, "no such session"
        to_end_point = settings.get("toEndPoint")
        if not to_end_point:
            return "", None, "Can't transfer SIP call if 'toEndPoint' is not set"
        try:
            sip_headers = _validate_headers(settings.get("sipHeaders"))
        except ValueError as e:
            return "", None, str(e)
        if self._agent is not None:
            return "", None, "an attended transfer is already in progress"
        if self._transfer is not None:
            return "", None, "a call transfer is already in progress"
        return to_end_point, sip_headers, None

    async def sip_start_attended_transfer(self, settings) -> str | None:
        """Start an attended transfer the bot steers: call the transfer target.

        The first step of a transfer in which the bot can speak to the
        target before the caller is connected, and can call the transfer
        off. Unlike :meth:`sip_attended_transfer`, which runs to the end
        by itself, the steps are the bot's to take:

        1. This method places the call to the target and returns at
           once. The pipeline stays with the caller, so the bot keeps
           talking while the target rings.
        2. ``on_attended_transfer_answered`` reports that the target
           picked up; ``on_attended_transfer_failed`` that it did not,
           or hung up later.
        3. :meth:`sip_brief_attended_transfer` moves the pipeline to the
           target. The caller hears hold music meanwhile.
        4. :meth:`sip_complete_attended_transfer` connects the caller to
           the target and ends the bot's part, or
           :meth:`sip_cancel_attended_transfer` drops the target and
           returns the pipeline to the caller.

        A target that does not answer within the stack's 30 seconds
        fails the transfer. A caller who hangs up ends the call to the
        target too. Like every REFER-based transfer, completing needs a
        far end that processes REFER with Replaces.

        Args:
            settings: ``toEndPoint`` (the target URI); optional
                ``sessionId`` (the call to transfer; defaults to the
                active call) and ``sipHeaders`` (header names to string
                values), sent on the call to the target so it has the
                call's context when it rings.

        Returns:
            An error description, or None once the target is being called.
        """
        to_end_point, sip_headers, error = self._attended_transfer_target(settings)
        if error:
            return error
        agent = self._connection.consult_connection()
        # Answered, not established: the target has picked up even if it has
        # sent no audio yet, and the bot has a sentence to say before it turns
        # to the target anyway.
        agent.add_event_handler("call_answered", self._on_agent_answered)
        agent.add_event_handler("call_failed", self._on_agent_failed)
        agent.add_event_handler("call_closed", self._on_agent_closed)
        self._agent = agent
        self._agent_answered = False
        self._agent_to_end_point = settings["toEndPoint"]
        try:
            await agent.connect()
            if sip_headers:
                await agent.dial(to_end_point, headers=sip_headers)
            else:
                await agent.dial(to_end_point)
        except Exception as e:
            await self._end_attended_transfer()
            return str(e)
        return None

    async def sip_brief_attended_transfer(self) -> str | None:
        """Move the pipeline to the transfer target; the caller waits.

        From here the pipeline hears and speaks to the target of the
        transfer :meth:`sip_start_attended_transfer` started, until the
        transfer is completed, cancelled or fails. Speech still queued
        for the caller is dropped, so call this once the bot has
        finished speaking to them.

        Valid before the target answers: the caller waits from then on,
        and the pipeline is already on the target's call when it picks
        up. There is no way back to the caller that keeps the target
        ringing; cancel the transfer and start it again.

        Returns:
            An error description, or None on success.
        """
        if self._agent is None:
            return "no attended transfer is in progress"
        if not self._on_agent_leg:
            # Speech already written for the caller would otherwise play on.
            self._connection.flush_tx()
            self._on_agent_leg = True
            if self._output:
                await self._output.set_hold_music(True)
        return None

    async def sip_complete_attended_transfer(self, bridge: bool = False) -> str | None:
        """Connect the caller to the transfer target and leave.

        By default sends a REFER with a Replaces header on the caller's
        call. On success both of the transport's calls close and the
        caller's close is reported with reason ``"transferred"``. When
        the far end refuses, the call to the target is dropped and the
        pipeline is back on the caller's call.

        With ``bridge`` the transport connects the two calls itself and
        carries the audio between them, as :meth:`sip_call_transfer`
        does, which needs nothing from the far end. The bot is then out
        of both calls, and everything said there of a connected call
        holds for this one: how it ends, its time limit, DTMF, and that
        it outlives the pipeline. ``on_call_transfer_answered`` reports
        the bridge and ``on_call_transfer_completed`` its end.

        Args:
            bridge: Connect the two calls in the transport instead of
                asking the far end to, for a far end that does not
                process REFER with Replaces.

        Returns:
            An error description, or None on success.
        """
        agent = self._agent
        if agent is None:
            return "no attended transfer is in progress"
        if self._completing_transfer:
            return "the attended transfer is already being completed"
        if not self._agent_answered:
            return "the transfer target has not answered"
        self._completing_transfer = True
        error = None
        try:
            # The target's answer is reported before its call has finished
            # setting up, which the splice needs.
            await agent.wait_established()
            if bridge:
                await self._bridge_attended_transfer(agent)
                return None
            await self._connection.attended_transfer(agent)
        except Exception as e:
            error = str(e)
            # attended_transfer holds the caller's call before the REFER; a
            # refused splice leaves it on hold, so resume it.
            if not bridge and self._connection.has_active_call:
                try:
                    await self._connection.resume()
                except Exception as resume_error:
                    logger.debug(f"{self} resume after failed transfer: {resume_error}")
        finally:
            await self._end_attended_transfer()
            self._completing_transfer = False
        return error

    async def _bridge_attended_transfer(self, agent: SIPConnection):
        """Turn a steered attended transfer into a bridged call the transport carries."""
        caller = self._connection.call_data()
        data = {
            "sessionId": caller.get("sessionId"),
            "sipCallId": caller.get("sipCallId"),
            "toEndPoint": self._agent_to_end_point,
        }
        transfer = _CallTransfer(target=agent, data=data)
        if self._output:
            await self._output.set_hold_music(False)
        self._transfer = transfer
        try:
            await self._connection.bridge(agent)
        except Exception:
            self._transfer = None
            raise
        # The target's call is the transfer's from here: the steered
        # transfer is over without dropping it.
        self._agent = None
        self._agent_answered = False
        self._on_agent_leg = False
        agent.add_event_handler("call_closed", self._on_transfer_target_closed)
        agent.add_event_handler("dtmf", self._on_transfer_target_dtmf)
        agent.add_event_handler("audio_warning", self._on_transfer_target_audio_warning)
        await self._call_transfer_bridged(transfer)

    async def sip_cancel_attended_transfer(self) -> str | None:
        """Call an attended transfer off and return to the caller.

        Ends the call to the transfer target, whether it has answered or
        still rings, and puts the pipeline back on the caller's call.

        Returns:
            An error description, or None on success.
        """
        if self._agent is None:
            return "no attended transfer is in progress"
        if self._completing_transfer:
            return "the attended transfer is already being completed"
        await self._end_attended_transfer()
        return None

    async def _end_attended_transfer(self):
        """Drop the call to the transfer target; the pipeline is back with the caller."""
        agent = self._agent
        if agent is None:
            return
        # Forget the target's call first: the events its teardown raises
        # are then no longer this transfer's.
        self._agent = None
        self._agent_answered = False
        if self._on_agent_leg:
            self._on_agent_leg = False
            if self._output:
                await self._output.set_hold_music(False)
        await self._teardown_consult(agent)

    def _attended_transfer_data(self, data: dict) -> dict:
        return {k: data[k] for k in ("sessionId", "sipCallId", "destination") if k in data}

    async def _on_agent_answered(self, connection, data: dict):
        if connection is not self._agent or self._agent_answered:
            return
        self._agent_answered = True
        await self._call_event_handler(
            "on_attended_transfer_answered", self._attended_transfer_data(data)
        )

    async def _on_agent_failed(self, connection, data: dict):
        await self._fail_attended_transfer(connection, data, data.get("message", ""))

    async def _on_agent_closed(self, connection, data: dict):
        await self._fail_attended_transfer(connection, data, data.get("reason", ""))

    async def _fail_attended_transfer(self, connection, data: dict, message: str):
        # While the transfer is being completed the target's call closes by
        # protocol, and sip_complete_attended_transfer reports the outcome.
        if connection is not self._agent or self._completing_transfer:
            return
        await self._end_attended_transfer()
        failed = self._attended_transfer_data(data)
        failed["errorMsg"] = message
        await self._call_event_handler("on_attended_transfer_failed", failed)

    async def request_keyframe(self):
        """Ask the far end for a video keyframe (SIP-only addition).

        Useful for a consumer joining mid-stream that wants a decodable
        starting point sooner than the next natural keyframe.
        """
        await self._connection.request_keyframe()

    async def set_video_direction(self, direction: str) -> str | None:
        """Change the call's video direction mid-call (SIP-only addition).

        Renegotiates with a re-INVITE: ``"sendrecv"`` brings video up,
        ``"inactive"`` takes it down, leaving the audio call untouched.
        The call must carry a video stream — dialed with a ``video``
        setting, or answered to a video offer. Right after establishment
        the error may say "retry shortly" (the ACK is still in flight);
        the staged direction is kept, so calling again converges.

        Args:
            direction: ``"sendrecv"``, ``"sendonly"``, ``"recvonly"``
                or ``"inactive"``.

        Returns:
            An error description, or None on success.
        """
        if not self._connection.has_active_call:
            return "transport has no active call"
        try:
            await self._connection.set_video_direction(direction)
        except Exception as e:
            logger.error(f"{self} unable to set video direction: {e}")
            return str(e)
        return None

    async def add_video(self) -> str | None:
        """Bring video up mid-call; ``set_video_direction("sendrecv")``.

        Returns:
            An error description, or None on success.
        """
        return await self.set_video_direction("sendrecv")

    async def remove_video(self) -> str | None:
        """Take video down mid-call; ``set_video_direction("inactive")``.

        Returns:
            An error description, or None on success.
        """
        return await self.set_video_direction("inactive")

    async def _refer(self, settings) -> str | None:
        settings = settings or {}
        session_id = (
            settings.get("sessionId") or self._dial_out_session_id or self._dial_in_session_id
        )
        if not session_id:
            return "Can't transfer SIP call if 'sessionId' is not set"
        if session_id != self._connection.session_id:
            return "no such session"
        to_end_point = settings.get("toEndPoint")
        if not to_end_point:
            return "Can't transfer SIP call if 'toEndPoint' is not set"
        try:
            sip_headers = _validate_headers(settings.get("sipHeaders"))
        except ValueError as e:
            return str(e)
        if sip_headers and "?" in to_end_point:
            return (
                "SIP headers were given in both toEndPoint and sipHeaders: "
                "put them all in sipHeaders"
            )
        if self._transfer is not None:
            return "a call transfer is already in progress"
        try:
            await self._connection.transfer(to_end_point, headers=sip_headers)
        except Exception as e:
            return str(e)
        return None

    #
    # Connection event translation
    #

    def _participant(self, data: dict) -> dict:
        user_name = data.get("displayName") or data.get("sipFrom") or data.get("destination")
        return {"id": data.get("sessionId"), "info": {"userName": user_name}}

    async def _before_leave(self):
        await self._end_attended_transfer()
        transfer = self._transfer
        if transfer is not None:
            # The caller's call ends with the connection.
            if transfer.bridged:
                await self._end_call_transfer(
                    transfer, hang_up_caller=False, ended_by="application"
                )
            else:
                await self._fail_call_transfer(
                    transfer, "the transport left the call", hang_up_caller=False
                )
        if self._left:
            return
        self._left = True
        await self._call_event_handler("on_before_leave")

    async def _report_error(self, error: str):
        await self._call_event_handler("on_error", error)

    async def _on_connected(self, connection):
        await self._call_event_handler("on_connected")

    async def _on_disconnected(self, connection):
        await self._call_event_handler("on_left")

    async def _on_registered(self, connection, aor: str):
        await self._call_event_handler("on_dialin_ready", aor)

    async def _on_incoming(self, connection, data: dict):
        self._dial_in_session_id = data.get("sessionId") or ""
        if not self._params.auto_answer:
            return
        video = self._params.video_in_enabled or self._params.video_out_enabled
        try:
            await connection.answer(video=video)
        except Exception as e:
            logger.error(f"{self} unable to answer incoming call: {e}")
            await self._call_event_handler("on_dialin_error", self._error_data(data, str(e)))

    def _dialout_data(self, data: dict) -> dict:
        return {
            "sessionId": data.get("sessionId"),
            "sipCallId": data.get("sipCallId"),
            "origin": data.get("origin"),
            "destination": data.get("destination"),
        }

    async def _on_call_progress(self, connection, data: dict):
        await self._call_event_handler("on_call_state_updated", "ringing")
        if data.get("direction") == "out" and not self._dialout_progressed:
            self._dialout_progressed = True
            await self._call_event_handler("on_dialout_connected", self._dialout_data(data))

    async def _on_call_established(self, connection, data: dict):
        await self._call_event_handler("on_call_state_updated", "established")
        if data.get("direction") == "in":
            await self._call_event_handler("on_dialin_connected", data)
        else:
            await self._call_event_handler("on_dialout_answered", self._dialout_data(data))
        participant = self._participant(data)
        if not self._other_participant_has_joined:
            self._other_participant_has_joined = True
            await self._call_event_handler("on_first_participant_joined", participant)
        await self._call_event_handler("on_participant_joined", participant)
        await self._call_event_handler("on_client_connected", participant)
        if self._input:
            await self._input.push_frame(ClientConnectedFrame())

    async def _on_call_closed(self, connection, data: dict):
        if not self._completing_transfer:
            # The caller is gone; nobody is left to transfer.
            await self._end_attended_transfer()
        transfer = self._transfer
        if transfer is not None:
            # The caller hung up: the target's call, ringing or bridged, ends too.
            if transfer.bridged:
                await self._end_call_transfer(transfer, hang_up_caller=False, ended_by="caller")
            else:
                await self._fail_call_transfer(transfer, "the caller hung up", hang_up_caller=False)
        await self._call_event_handler("on_call_state_updated", "closed")
        # Next call on this transport gets its own on_first_participant_joined.
        self._other_participant_has_joined = False
        stats = connection.final_stats
        if stats is not None:
            await self._call_event_handler("on_call_quality_stats", stats)
        if data.get("direction") == "in":
            self._dial_in_session_id = ""
        else:
            self._dial_out_session_id = ""
        reported, self._call_end_reported = self._call_end_reported, False
        if not reported:
            # A completed transfer (blind REFER or attended Replaces) closes the
            # active call by protocol; the connection flags it from the call's
            # close cause, so report "transferred" to distinguish it from a
            # hangup — and a caller hangup racing the REFER is correctly not
            # flagged.
            await self._report_call_ended(data, transferred=bool(data.get("transferred")))

    async def _report_call_ended(self, data: dict, *, transferred: bool):
        """Fire the events that tell the application its call is over."""
        if data.get("direction") == "in":
            stopped = {
                k: v
                for k, v in data.items()
                if k not in ("established", "direction", "transferred")
            }
            if transferred:
                stopped["reason"] = "transferred"
            await self._call_event_handler("on_dialin_stopped", stopped)
        else:
            # Fire unconditionally, mirroring on_dialin_stopped above: a dial-out
            # that closes before connect (never established) must still signal its
            # end, or a bot that tears down on this event would hang on the close.
            stopped = self._dialout_data(data)
            stopped["reason"] = "transferred" if transferred else data.get("reason", "")
            await self._call_event_handler("on_dialout_stopped", stopped)
        if data.get("established"):
            participant = self._participant(data)
            await self._call_event_handler("on_participant_left", participant, "leftCall")
            await self._call_event_handler("on_client_disconnected", participant)

    async def _on_call_failed(self, connection, data: dict):
        self._dial_out_session_id = ""
        error = {
            "sessionId": data.get("sessionId"),
            "errorMsg": data.get("message", ""),
            "error": data.get("error"),
        }
        await self._call_event_handler("on_dialout_error", error)

    async def _on_info(self, connection, data: dict):
        # A received SIP INFO request, passed on as it arrived: sessionId,
        # contentType and the raw body. DTMF sent as INFO is not one of
        # these; it arrives through _on_dtmf.
        await self._call_event_handler("on_sip_info", data)

    async def _on_dtmf(self, connection, digit_event, session_id):
        transfer = self._transfer
        if transfer is not None:
            # The bot is out of the call: the digit is the target's to hear.
            await self._forward_dtmf(transfer, transfer.target, digit_event.digit)
            return
        # No "method" key: the binding's DigitEvent does not say how the
        # digit arrived, and guessing would fake Daily's field.
        data = {"sessionId": session_id, "tone": digit_event.digit}
        await self._call_event_handler("on_dtmf_event", data)
        try:
            button = KeypadEntry(digit_event.digit)
        except ValueError:
            # RFC 4733 defines A-D, but KeypadEntry (and every dialpad)
            # does not.
            logger.debug(f"{self} dropping non-keypad DTMF digit: {digit_event.digit!r}")
            return
        if self._input:
            await self._input.push_frame(InputDTMFFrame(button=button))

    async def _on_remote_hold(self, connection, data: dict):
        participant = self._participant(data)
        participant["media"] = {"onHold": data.get("on", False)}
        await self._call_event_handler("on_participant_updated", participant)

    async def _on_renegotiated(self, connection, data: dict):
        # Media state changed mid-call (video added or removed, a
        # direction change) — the same signal Daily maps to a
        # participant update.
        await self._call_event_handler("on_participant_updated", self._participant(data))

    async def _on_audio_warning(self, connection, warning, direction, session_id):
        if getattr(warning, "direction", None) == "bridge":
            # Two bridged calls whose far ends run at slightly different
            # rates, or lose packets, slip a frame now and then. Nothing the
            # application can act on, so it is logged and not reported.
            logger.warning(f"{self} transferred call: {warning.message}")
            return
        data = {"sessionId": session_id, "errorMsg": str(warning)}
        if direction == "in":
            await self._call_event_handler("on_dialin_warning", data)
        else:
            await self._call_event_handler("on_dialout_warning", data)

    def _error_data(self, data: dict, message: str) -> dict:
        return {"sessionId": data.get("sessionId"), "errorMsg": message}
