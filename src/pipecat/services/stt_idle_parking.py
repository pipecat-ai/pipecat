#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Idle parking for streaming STT services.

A parked service closes its provider connection while nobody is talking, so the
provider stops billing for silence, and opens it again when speech returns. The
audio that arrives while the connection is closed or opening is held and sent,
in order, as soon as it is open again.

One supervisor task owns the connection: it alone opens and closes it. Frame
handling only reports what happened (speech, a settings change, a mute) and the
supervisor works out whether the connection should be open.
"""

import asyncio
import math
import time
from collections import deque
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import replace
from enum import Enum, auto
from typing import Protocol

from loguru import logger
from pydantic import BaseModel, Field

from pipecat.audio.utils import detect_speech_onset
from pipecat.frames.frames import InputAudioRawFrame
from pipecat.processors.frame_processor import FrameDirection

# Shortest pre-roll the speech-onset check can find speech in.
_MIN_PREROLL_SECS = 0.1
# Longest audio held while a connection opens.
_MAX_HELD_SECS = 5.0
# How often the supervisor checks a condition no event reports, such as a
# provider's turn closing.
_POLL_SECS = 0.25
# Delays between attempts to reopen a connection that failed to open.
_FIRST_RETRY_SECS = 0.5
_MAX_RETRY_SECS = 5.0
# Longest the supervisor waits for work under way to finish: a send before a
# close, or a reopening connection at the end.
_SETTLE_SECS = 2.0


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

    def create_task(self, coroutine, name: str | None = None) -> asyncio.Task: ...

    async def cancel_task(self, task: asyncio.Task, timeout: float | None = None): ...


class _SpeechEnd:
    """Marks where in the held audio the user stopped speaking."""


_SPEECH_END = _SpeechEnd()


def _frame_secs(frame: InputAudioRawFrame) -> float:
    bytes_per_sec = frame.sample_rate * 2 * max(frame.num_channels, 1)
    return len(frame.audio) / bytes_per_sec if bytes_per_sec else 0.0


class _HeldAudioBuffer:
    """Audio and speech ends held in arrival order, the oldest audio dropped first.

    Held audio is a rolling pre-roll of ``preroll_secs`` until a wake makes it
    owed: owed audio belongs to the next connection, so it is kept, up to
    ``_MAX_HELD_SECS``, until it is taken for sending.
    """

    def __init__(self, preroll_secs: float):
        self._preroll_secs = preroll_secs
        self._items: deque[InputAudioRawFrame | _SpeechEnd] = deque()
        self._secs = 0.0
        self._owed = False

    def __bool__(self) -> bool:
        return bool(self._items)

    @property
    def owed(self) -> bool:
        """Whether the held audio must reach the next connection."""
        return self._owed

    def owe(self):
        """Keep what is held, and what comes next, for the next connection."""
        self._owed = True

    def forgive(self):
        """Go back to keeping a rolling pre-roll, as when a connection could not open."""
        self._owed = False
        self._trim(self._preroll_secs)

    def append_audio(self, frame: InputAudioRawFrame):
        """Hold a frame, then drop the oldest audio past what may be held."""
        self._items.append(frame)
        self._secs += _frame_secs(frame)
        self._trim(_MAX_HELD_SECS if self._owed else self._preroll_secs)

    def append_speech_end(self):
        """Mark that the user stopped speaking after the audio held so far."""
        self._items.append(_SPEECH_END)

    def _trim(self, max_secs: float):
        """Drop the oldest audio until no more than ``max_secs`` is held."""
        while self._secs > max_secs and self._items:
            oldest = self._items[0]
            if isinstance(oldest, _SpeechEnd):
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
        # A speech end with no audio before it ends nothing that is still held.
        while self._items and isinstance(self._items[0], _SpeechEnd):
            self._items.popleft()

    def take(self) -> list[InputAudioRawFrame | _SpeechEnd]:
        """Remove and return everything held."""
        items = list(self._items)
        self.clear()
        return items

    def clear(self):
        """Drop everything held."""
        self._items.clear()
        self._secs = 0.0
        self._owed = False

    def has_speech_onset(self, frame: InputAudioRawFrame) -> bool:
        """Whether the held audio in ``frame``'s format contains the start of speech."""
        pcm = b"".join(
            item.audio
            for item in self._items
            if isinstance(item, InputAudioRawFrame)
            and item.sample_rate == frame.sample_rate
            and item.num_channels == frame.num_channels
        )
        return detect_speech_onset(pcm, frame.sample_rate, max(frame.num_channels, 1)) is not None

    @staticmethod
    def _tail(frame: InputAudioRawFrame, drop_secs: float) -> InputAudioRawFrame:
        sample_width = 2 * max(frame.num_channels, 1)
        drop = int(frame.sample_rate * drop_secs) * sample_width
        return replace(frame, audio=frame.audio[drop:])


class _ConnectionState(Enum):
    OPEN = auto()
    OPENING = auto()
    PARKING = auto()
    PARKED = auto()


class _IdleParkingSupervisor:
    """Owns an STT service's connection and parks it while nobody talks.

    Only the supervisor task opens and closes the connection, one step at a
    time, so two attempts can never overlap. Frame handling reports events
    through the ``note_*`` and ``on_*`` methods, which return at once, reads
    :attr:`holding_audio` to know whether audio can be sent now, and sends
    inside :meth:`sending` or, for held audio, :meth:`delivery`. A connection is
    not closed while audio is being sent to it.

    A wake makes the held audio owed to the next connection. Until owed audio
    has been sent, the connection is wanted whatever else is going on, so a
    park, a mute or a slow open never drops speech already accepted.

    A connection is opened with the settings current when it starts opening.
    Each settings change bumps a version, and a connection that opened on an
    older version is opened again before any held audio is sent.
    """

    def __init__(self, service: _ParkableService, params: STTIdleParkingParams):
        """Initialize the supervisor.

        Args:
            service: The STT service whose connection is parked.
            params: When to park and wake the connection.
        """
        self._service = service
        self._params = params
        self._state = _ConnectionState.OPEN
        self._held = _HeldAudioBuffer(params.preroll_secs)
        self._delivering = False
        self._sends = 0
        self._no_sends = asyncio.Event()
        self._no_sends.set()
        self._last_activity = time.monotonic()
        self._delivered_at = -math.inf
        self._muted_at: float | None = None
        self._bot_speaking = False
        self._settings_version = 0
        # Each connection that opens gets the next number, so a reconnect asked
        # of one connection is not made of the next.
        self._connection = 0
        self._reconnect_connection: int | None = None
        self._retry_at = 0.0
        self._retry_secs = _FIRST_RETRY_SECS
        self._stream_restarted = False
        self._changed = asyncio.Event()
        self._opened = asyncio.Event()
        self._opened.set()
        self._task: asyncio.Task | None = None

    @property
    def holding_audio(self) -> bool:
        """Whether audio is held instead of sent, because the connection is not open."""
        return self._state is not _ConnectionState.OPEN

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
        self._held.clear()

    async def drain(self):
        """Wait, briefly, for a connection that is opening, so held audio can be sent."""
        if self._state is _ConnectionState.OPEN or not self._owes_audio:
            return
        try:
            await asyncio.wait_for(self._opened.wait(), timeout=_SETTLE_SECS)
        except TimeoutError:
            logger.debug(f"{self._service}: connection did not reopen before the end")

    def hold(self, frame: InputAudioRawFrame) -> bool:
        """Hold ``frame`` if the connection is not open.

        Returns:
            True if the frame is held, False if it can be sent now.
        """
        if self._state is _ConnectionState.OPEN:
            return False
        self._held.append_audio(frame)
        if (
            self._params.wake_on_speech_onset
            and not self._held.owed
            and not self._service.is_muted
            and self._held.has_speech_onset(frame)
        ):
            self.note_activity()
        return True

    @asynccontextmanager
    async def delivery(self) -> AsyncIterator[tuple[list[InputAudioRawFrame | _SpeechEnd], bool]]:
        """Take the held audio to send, once the connection is open.

        The connection stays wanted until the block exits, and sent audio
        counts as speech, so the connection is not parked before the service
        has answered it.

        Yields:
            The held audio and speech ends in order, and whether the connection
            reopened since audio was last sent, so the audio does not continue
            the audio sent before.
        """
        if self._state is not _ConnectionState.OPEN:
            yield [], False
            return
        restarted, self._stream_restarted = self._stream_restarted, False
        items = self._held.take()
        if not items:
            yield [], restarted
            return
        self._delivering = True
        try:
            async with self.sending():
                yield items, restarted
        finally:
            self._delivering = False
            self._delivered_at = self._last_activity = time.monotonic()
            self._changed.set()

    @asynccontextmanager
    async def sending(self):
        """Mark a send to the connection, which is not closed until the send ends."""
        self._sends += 1
        self._no_sends.clear()
        try:
            yield
        finally:
            self._sends -= 1
            if not self._sends:
                self._no_sends.set()

    def note_activity(self):
        """Report speech, which keeps the connection wanted or wakes it."""
        self._last_activity = time.monotonic()
        if self._state is not _ConnectionState.OPEN and not self._service.is_muted:
            self._held.owe()
        self._changed.set()

    def note_transcript(self):
        """Report a transcript, which keeps an open connection wanted.

        A transcript that arrives while the connection closes answers audio sent
        before, so it does not wake the connection.
        """
        if self._state is _ConnectionState.OPEN:
            self._last_activity = time.monotonic()
            self._changed.set()

    def note_speech_end(self):
        """Report the user stopped speaking while audio is held."""
        self.note_activity()
        if self.holding_audio and self._held:
            self._held.append_speech_end()

    def on_bot_speaking(self, speaking: bool):
        """Report the bot started or stopped speaking."""
        self._bot_speaking = speaking
        if not speaking and self._params.wake_on_bot_stopped_speaking:
            self.note_activity()
        else:
            self._changed.set()

    def on_mute(self, muted: bool):
        """Report the user was muted or unmuted.

        A pre-roll is dropped, as the audio after an unmute does not follow it.
        Owed audio, accepted before the mute, is still sent.
        """
        self._muted_at = time.monotonic() if muted else None
        if muted and not self._held.owed:
            self._held.clear()
        self._changed.set()

    def on_settings_changed(self):
        """Report a settings change, so a connection opened before it is opened again."""
        self._settings_version += 1
        self._changed.set()

    def request_reconnect(self):
        """Ask for a new connection, made once the user's turn is over."""
        if self._state is _ConnectionState.OPEN:
            self._reconnect_connection = self._connection
        else:
            # A connection that is opening is opened again; a parked one opens
            # with the current settings anyway.
            self._settings_version += 1
        self._changed.set()

    def poke(self):
        """Have the supervisor check the connection now."""
        self._changed.set()

    def _wanted_until(self) -> float:
        """When the connection stops being wanted, or infinity while it is in use."""
        service = self._service
        if not service.supports_idle_parking or self._owes_audio:
            return math.inf
        if not service.is_usable:
            return -math.inf
        if service.is_muted and self._muted_at is not None:
            # Muted audio never reaches the provider, so a turn it has open
            # won't close on its own; the park hook ends it.
            return max(self._muted_at, self._delivered_at) + self._params.mute_secs
        if service._user_speaking or service._is_user_turn_open():
            return math.inf
        window = self._params.idle_secs if self._bot_speaking else self._params.listening_secs
        return self._last_activity + window

    @property
    def _owes_audio(self) -> bool:
        return self._delivering or (self._held.owed and bool(self._held))

    def _wanted(self, now: float) -> bool:
        return now < self._wanted_until()

    def _seconds_until_check(self, now: float) -> float | None:
        if self._state is _ConnectionState.PARKED:
            return max(0.0, self._retry_at - now) if self._wanted(now) else None
        if self._state is not _ConnectionState.OPEN:
            return None
        # Polled as well, since no event reports a provider's turn closing or
        # the user's turn ending for a deferred reconnect.
        return min(_POLL_SECS, max(0.0, self._wanted_until() - now))

    async def _run(self):
        while True:
            timeout = self._seconds_until_check(time.monotonic())
            try:
                await asyncio.wait_for(self._changed.wait(), timeout=timeout)
            except TimeoutError:
                pass
            self._changed.clear()
            try:
                await self._check()
            except Exception as e:
                logger.warning(f"{self._service}: idle parking check failed: {e}")

    async def _check(self):
        now = time.monotonic()
        if self._state is _ConnectionState.PARKED:
            if self._wanted(now) and now >= self._retry_at:
                await self._open()
        elif self._state is _ConnectionState.OPEN:
            if not self._wanted(now):
                # A parked connection opens with the current settings, so this
                # also makes any reconnect asked of it.
                await self._park()
            elif self._reconnect_due():
                self._reconnect_connection = None
                self._set_state(_ConnectionState.OPENING)
                await self._close_connection()
                await self._open()

    def _reconnect_due(self) -> bool:
        service = self._service
        return (
            self._reconnect_connection == self._connection
            and service._can_reconnect
            and not service._is_user_turn_open()
        )

    async def _park(self):
        logger.debug(f"{self._service}: parking the idle connection")
        self._set_state(_ConnectionState.PARKING)
        # Owed audio keeps the connection wanted, so none is left; a wake that
        # was asked for and found no audio is over.
        self._held.clear()
        await self._close_connection()
        self._set_state(_ConnectionState.PARKED)
        try:
            await self._service._close_turn_on_park()
        except Exception as e:
            logger.warning(f"{self._service}: error closing the turn cut short by parking: {e}")

    async def _open(self):
        logger.debug(f"{self._service}: opening the parked connection")
        self._set_state(_ConnectionState.OPENING)
        self._held.owe()
        while True:
            version = self._settings_version
            try:
                await self._service._wake_connection()
            except Exception as e:
                logger.warning(f"{self._service}: could not open the connection: {e}")
                await self._close_connection()
                self._held.forgive()
                self._retry_at = time.monotonic() + self._retry_secs
                self._retry_secs = min(self._retry_secs * 2, _MAX_RETRY_SECS)
                self._set_state(_ConnectionState.PARKED)
                return
            if version == self._settings_version:
                break
            # The settings changed while the connection opened, so it may carry
            # the old ones.
            await self._close_connection()
        self._retry_at = 0.0
        self._retry_secs = _FIRST_RETRY_SECS
        self._connection += 1
        self._stream_restarted = True
        self._set_state(_ConnectionState.OPEN)

    async def _close_connection(self):
        # Callers first set a state that holds new audio, so only a send
        # already under way can still be using the connection.
        try:
            await asyncio.wait_for(self._no_sends.wait(), timeout=_SETTLE_SECS)
        except TimeoutError:
            logger.debug(f"{self._service}: closing the connection during a send")
        try:
            await self._service._park_connection()
        except Exception as e:
            logger.warning(f"{self._service}: error closing the connection: {e}")

    def _set_state(self, state: _ConnectionState):
        self._state = state
        if state is _ConnectionState.OPEN:
            self._opened.set()
        else:
            self._opened.clear()
