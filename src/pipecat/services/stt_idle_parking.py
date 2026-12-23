#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Idle parking for streaming STT services.

A parked service closes its provider connection while nobody is talking, so the
provider stops billing for silence, and opens it again when speech returns. All audio
goes through a queue, and one supervisor task owns the connection: it alone
sends the audio and opens and closes the connection. Frame handling only queues
audio and reports what happened (speech, a settings change, a mute).
"""

import asyncio
import math
import time
from collections import deque
from collections.abc import Sequence
from dataclasses import replace
from enum import Enum, auto
from typing import Protocol

from loguru import logger
from pydantic import BaseModel, Field

from pipecat.audio.utils import detect_speech_onset
from pipecat.frames.frames import InputAudioRawFrame

# Shortest pre-roll the speech-onset check can find speech in.
_MIN_PREROLL_SECS = 0.1
# Longest audio kept for a connection that is opening or failing to open.
_MAX_HELD_SECS = 5.0
# How often the supervisor checks a condition no event reports, such as a
# provider's turn closing.
_POLL_SECS = 0.25
# Delays between attempts to reopen a connection that failed to open.
_FIRST_RETRY_SECS = 0.5
_MAX_RETRY_SECS = 5.0
# Longest an EndFrame waits for queued audio to be sent, opening the
# connection for it if needed.
_DRAIN_TIMEOUT_SECS = 2.0


class STTIdleParkingParams(BaseModel):
    """Configuration for parking an idle STT connection.

    The connection closes once nobody has spoken for a while and opens again
    when speech returns. Speech is noticed from ``VADUserStartedSpeakingFrame``
    and, when ``wake_on_speech_onset`` is set, from the audio itself.

    Parameters:
        idle_secs: Seconds without speech or transcripts before parking while
            the bot is speaking.
        listening_secs: Seconds without speech or transcripts before parking
            while the bot is silent, waiting for the user to reply.
        mute_secs: Seconds the user stays muted before parking.
        preroll_secs: Seconds of the latest audio kept while parked and sent
            once the connection opens, so the start of speech is transcribed.
            It has to cover the time speech detection takes, including the VAD
            ``start_secs`` when speech is noticed from VAD.
        wake_on_bot_stopped_speaking: Whether to open the connection when the
            bot stops speaking, so it is ready for the user's reply.
        wake_on_speech_onset: Whether to open the connection when the held
            audio gets loud enough to be speech, which works without VAD.
    """

    idle_secs: float = Field(default=0.5, gt=0)
    listening_secs: float = Field(default=1.5, gt=0)
    mute_secs: float = Field(default=0.2, ge=0)
    preroll_secs: float = Field(default=0.5, ge=_MIN_PREROLL_SECS)
    wake_on_bot_stopped_speaking: bool = True
    wake_on_speech_onset: bool = True


class _ParkableService(Protocol):
    """What the supervisor needs from the STT service it parks."""

    _user_speaking: bool
    _can_reconnect: bool

    @property
    def supports_idle_parking(self) -> bool: ...

    @property
    def is_muted(self) -> bool: ...

    @property
    def is_usable(self) -> bool: ...

    def _is_user_turn_open(self) -> bool: ...

    async def _park_connection(self): ...

    async def _wake_connection(self): ...

    async def _close_turn_on_park(self): ...

    async def _send_audio_to_stt(self, frame: InputAudioRawFrame): ...

    async def _finalize_held_speech(self): ...

    async def _restart_audio_stream(self): ...

    async def push_error(self, error_msg: str, exception: Exception | None = None): ...

    def create_task(self, coroutine, name: str | None = None) -> asyncio.Task: ...

    async def cancel_task(self, task: asyncio.Task, timeout: float | None = None): ...


class _Marker(Enum):
    """A point in the queued audio where the supervisor acts on the service."""

    # The user stopped speaking after the audio before it.
    SPEECH_END = auto()
    # The audio after it does not continue the audio before it.
    STREAM_BREAK = auto()


_Queued = InputAudioRawFrame | _Marker


def _frame_secs(frame: InputAudioRawFrame) -> float:
    bytes_per_sec = frame.sample_rate * 2 * max(frame.num_channels, 1)
    return len(frame.audio) / bytes_per_sec if bytes_per_sec else 0.0


class _AudioQueue:
    """Audio and markers waiting to be sent, in arrival order.

    While parked with no wake asked for, the queue is a rolling pre-roll of
    ``preroll_secs``. Otherwise its audio is owed to the provider and kept, up
    to ``_MAX_HELD_SECS``, until it is sent.
    """

    def __init__(self, preroll_secs: float):
        self._preroll_secs = preroll_secs
        self._items: deque[_Queued] = deque()
        self._secs = 0.0
        self._owed = True

    def __bool__(self) -> bool:
        return bool(self._items)

    @property
    def owed(self) -> bool:
        """Whether the queued audio must reach the provider."""
        return self._owed

    def owe(self):
        """Keep what is queued, and what comes next, until it is sent."""
        self._owed = True

    def roll(self):
        """Keep only a rolling pre-roll, as while parked and idle."""
        self._owed = False
        self._trim(self._preroll_secs)

    def append(self, item: _Queued):
        """Queue audio or a marker, then drop the oldest audio past what may be kept."""
        self._items.append(item)
        if isinstance(item, InputAudioRawFrame):
            self._secs += _frame_secs(item)
            self._trim(_MAX_HELD_SECS if self._owed else self._preroll_secs)

    def take_leading_markers(self) -> list[_Marker]:
        """Remove and return the markers before any audio, which end audio already sent."""
        markers = []
        while self._items and isinstance(self._items[0], _Marker):
            markers.append(self._items.popleft())
        return markers

    def take(self) -> list[_Queued]:
        """Remove and return everything queued."""
        items = list(self._items)
        self.clear()
        return items

    def clear(self):
        """Drop everything queued."""
        self._items.clear()
        self._secs = 0.0

    def has_speech_onset(self, frame: InputAudioRawFrame) -> bool:
        """Whether the queued audio in ``frame``'s format contains the start of speech."""
        pcm = b"".join(
            item.audio
            for item in self._items
            if isinstance(item, InputAudioRawFrame)
            and item.sample_rate == frame.sample_rate
            and item.num_channels == frame.num_channels
        )
        return detect_speech_onset(pcm, frame.sample_rate, max(frame.num_channels, 1)) is not None

    def _trim(self, max_secs: float):
        dropped = False
        while self._secs > max_secs and self._items:
            oldest = self._items[0]
            if isinstance(oldest, _Marker):
                self._items.popleft()
                continue
            excess = self._secs - max_secs
            oldest_secs = _frame_secs(oldest)
            if oldest_secs > excess:
                self._items[0] = tail = self._tail(oldest, excess)
                self._secs -= oldest_secs - _frame_secs(tail)
                break
            self._items.popleft()
            self._secs -= oldest_secs
            dropped = True
        # A speech end whose audio was all dropped ends nothing still queued.
        while dropped and self._items and self._items[0] is _Marker.SPEECH_END:
            self._items.popleft()

    @staticmethod
    def _tail(frame: InputAudioRawFrame, drop_secs: float) -> InputAudioRawFrame:
        sample_width = 2 * max(frame.num_channels, 1)
        drop = int(frame.sample_rate * drop_secs) * sample_width
        return replace(frame, audio=frame.audio[drop:])


class _IdleParkingSupervisor:
    """Owns an STT service's connection and parks it while nobody talks.

    One task does everything that touches the connection: it sends the audio,
    finalizes speech, and opens and closes the connection, one step at a time.
    Frame handling only queues audio and reports events through the ``queue_*``,
    ``note_*`` and ``on_*`` methods, which return at once. So no send, open or
    close ever overlaps another, and audio reaches the provider in the order it
    arrived, whether or not the connection was parked in between.

    A connection is opened with the settings current when it starts opening.
    Each settings change bumps a version, and a connection that opened on an
    older version is opened again before anything is sent on it.
    """

    def __init__(self, service: _ParkableService, params: STTIdleParkingParams):
        """Initialize the supervisor.

        Args:
            service: The STT service whose connection is parked.
            params: When to park and wake the connection.
        """
        self._service = service
        self._params = params
        self._open = True
        self._queue = _AudioQueue(params.preroll_secs)
        self._last_activity = time.monotonic()
        self._opened_at = -math.inf
        self._muted_at: float | None = None
        self._bot_speaking = False
        self._settings_version = 0
        # Each connection that opens gets the next number, so a reconnect asked
        # of one connection is not made of the next.
        self._connection = 0
        self._reconnect_connection: int | None = None
        self._retry_at = 0.0
        self._retry_secs = _FIRST_RETRY_SECS
        self._changed = asyncio.Event()
        # Set while nothing queued is waiting to be sent or being sent.
        self._sent = asyncio.Event()
        self._sent.set()
        self._task: asyncio.Task | None = None

    def start(self):
        """Start supervising the connection, which is taken to be open."""
        self._last_activity = time.monotonic()
        if self._task is None:
            self._task = self._service.create_task(self._run(), name="stt_idle_parking")

    async def stop(self):
        """Stop supervising, leaving the connection as it is."""
        if self._task is not None:
            await self._service.cancel_task(self._task)
            self._task = None
        self._queue.clear()
        self._sent.set()

    async def drain(self):
        """Wait, briefly, until the audio owed to the provider has been sent."""
        if not self._owes_audio:
            return
        try:
            await asyncio.wait_for(self._sent.wait(), timeout=_DRAIN_TIMEOUT_SECS)
        except TimeoutError:
            logger.debug(f"{self._service}: queued audio was not sent before the end")

    def queue_audio(self, frame: InputAudioRawFrame):
        """Queue an audio frame to be sent once the connection is open."""
        speaking = self._service._user_speaking and not self._service.is_muted
        if speaking and not self._queue.owed:
            # Owed before it is queued, so none of it is trimmed to the pre-roll.
            self.note_activity()
        self._enqueue(frame)
        if (
            self._params.wake_on_speech_onset
            and not self._queue.owed
            and not self._service.is_muted
            and self._queue.has_speech_onset(frame)
        ):
            self.note_activity()
        self._changed.set()

    def note_activity(self):
        """Report speech, which keeps the connection wanted or wakes it."""
        self._last_activity = time.monotonic()
        if not self._service.is_muted:
            self._queue.owe()
        self._changed.set()

    def note_transcript(self):
        """Report a transcript, which keeps an open connection wanted.

        A transcript that arrives while the connection closes answers audio sent
        before, so it does not wake the connection.
        """
        if self._open:
            self._last_activity = time.monotonic()
            self._changed.set()

    def note_speech_end(self):
        """Report the user stopped speaking, finalized after the audio queued before."""
        self.note_activity()
        if self._open or self._queue:
            self._enqueue(_Marker.SPEECH_END)

    def on_bot_speaking(self, speaking: bool):
        """Report the bot started or stopped speaking."""
        self._bot_speaking = speaking
        if not speaking and self._params.wake_on_bot_stopped_speaking:
            self.note_activity()
        else:
            self._changed.set()

    def on_mute(self, muted: bool):
        """Report the user was muted or unmuted.

        Owed audio, queued before the mute, is still sent; the audio after the
        mute does not continue it. A parked pre-roll is dropped instead.
        """
        self._muted_at = time.monotonic() if muted else None
        if muted:
            if self._queue.owed:
                self._enqueue(_Marker.STREAM_BREAK)
            else:
                self._queue.clear()
                self._sent.set()
        self._changed.set()

    def on_settings_changed(self):
        """Report a settings change, so a connection opened before it is opened again."""
        self._settings_version += 1
        self._changed.set()

    def request_reconnect(self):
        """Ask for a new connection, made once the user's turn is over."""
        if self._open:
            self._reconnect_connection = self._connection
        else:
            # A parked connection opens with the current settings anyway.
            self._settings_version += 1
        self._changed.set()

    def poke(self):
        """Have the supervisor check the connection now."""
        self._changed.set()

    def _enqueue(self, item: _Queued):
        self._queue.append(item)
        self._sent.clear()

    @property
    def _owes_audio(self) -> bool:
        """Whether owed audio is queued or still being sent."""
        return self._queue.owed and not self._sent.is_set()

    def _wanted_until(self) -> float:
        """When the connection stops being wanted, or infinity while it is in use."""
        service = self._service
        if not service.supports_idle_parking:
            return math.inf
        if not service.is_usable:
            return -math.inf
        if self._owes_audio:
            return math.inf
        if service.is_muted and self._muted_at is not None:
            # Muted audio never reaches the provider, so a turn it has open
            # won't close on its own; the park hook ends it.
            return max(self._muted_at, self._opened_at) + self._params.mute_secs
        if service._user_speaking or service._is_user_turn_open():
            return math.inf
        window = self._params.idle_secs if self._bot_speaking else self._params.listening_secs
        return self._last_activity + window

    def _wanted(self, now: float) -> bool:
        return now < self._wanted_until()

    def _reconnect_due(self) -> bool:
        service = self._service
        return (
            self._reconnect_connection == self._connection
            and service._can_reconnect
            and not service._is_user_turn_open()
        )

    def _seconds_until_check(self, now: float) -> float | None:
        if not self._open:
            return max(0.0, self._retry_at - now) if self._wanted(now) else None
        # Polled as well, since no event reports a provider's turn closing or
        # the user's turn ending for a deferred reconnect.
        return min(_POLL_SECS, max(0.0, self._wanted_until() - now))

    async def _run(self):
        while True:
            self._changed.clear()
            try:
                await self._step()
            except Exception as e:
                logger.warning(f"{self._service}: idle parking step failed: {e}")
            if self._changed.is_set():
                continue
            timeout = self._seconds_until_check(time.monotonic())
            try:
                await asyncio.wait_for(self._changed.wait(), timeout=timeout)
            except TimeoutError:
                pass

    async def _step(self):
        now = time.monotonic()
        if not self._open:
            if not self._wanted(now) or now < self._retry_at:
                return
            await self._reopen()
            if not self._open:
                return
        await self._send_queued()
        if not self._wanted(time.monotonic()):
            await self._park()
        elif self._reconnect_due():
            await self._reconnect()

    async def _send_queued(self):
        """Send what is queued now; audio queued meanwhile waits for the next step.

        Stopping after one batch lets a due reconnect run between batches,
        however steadily audio arrives, and never in the middle of one.
        """
        await self._send(self._queue.take())
        if self._queue:
            self._changed.set()
        else:
            self._sent.set()

    async def _send(self, items: Sequence[_Queued]):
        service = self._service
        for item in items:
            try:
                if item is _Marker.SPEECH_END:
                    await service._finalize_held_speech()
                elif item is _Marker.STREAM_BREAK:
                    await service._restart_audio_stream()
                else:
                    await service._send_audio_to_stt(item)
            except Exception as e:
                await service.push_error(f"Error sending queued audio: {e}", e)

    async def _park(self):
        logger.debug(f"{self._service}: parking the idle connection")
        self._open = False
        self._queue.roll()
        await self._close_connection()
        try:
            await self._service._close_turn_on_park()
        except Exception as e:
            logger.warning(f"{self._service}: error closing the turn cut short by parking: {e}")

    async def _reconnect(self):
        logger.debug(f"{self._service}: reconnecting")
        self._reconnect_connection = None
        # Markers queued while their audio was being sent end that audio, so
        # they go to the connection that heard it.
        await self._send(self._queue.take_leading_markers())
        if not self._queue:
            self._sent.set()
        self._open = False
        await self._close_connection()
        await self._reopen()

    async def _reopen(self):
        logger.debug(f"{self._service}: opening the connection")
        self._queue.owe()
        while True:
            version = self._settings_version
            try:
                await self._service._wake_connection()
            except Exception as e:
                logger.warning(f"{self._service}: could not open the connection: {e}")
                await self._close_connection()
                self._retry_at = time.monotonic() + self._retry_secs
                self._retry_secs = min(self._retry_secs * 2, _MAX_RETRY_SECS)
                return
            if version == self._settings_version:
                break
            # The settings changed while the connection opened, so it may carry
            # the old ones.
            await self._close_connection()
        await self._service._restart_audio_stream()
        self._retry_at = 0.0
        self._retry_secs = _FIRST_RETRY_SECS
        self._connection += 1
        self._opened_at = self._last_activity = time.monotonic()
        self._open = True

    async def _close_connection(self):
        try:
            await self._service._park_connection()
        except Exception as e:
            logger.warning(f"{self._service}: error closing the connection: {e}")
