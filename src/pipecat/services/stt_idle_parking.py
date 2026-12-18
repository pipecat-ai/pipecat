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
import time
from collections import deque
from dataclasses import dataclass, replace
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
# Longest an EndFrame waits for a reopening connection, so the audio held for
# it is transcribed.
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

    def _is_user_turn_open(self) -> bool: ...

    async def _park_connection(self): ...

    async def _wake_connection(self): ...

    async def _close_turn_on_park(self): ...

    def create_task(self, coroutine, name: str | None = None) -> asyncio.Task: ...

    async def cancel_task(self, task: asyncio.Task, timeout: float | None = None): ...


class _SpeechEnd:
    """Marks where in the held audio the user stopped speaking."""


SPEECH_END = _SpeechEnd()


@dataclass
class HeldAudio:
    """An audio frame held while the connection is not open."""

    frame: InputAudioRawFrame
    direction: FrameDirection


def _frame_secs(frame: InputAudioRawFrame) -> float:
    bytes_per_sec = frame.sample_rate * 2 * max(frame.num_channels, 1)
    return len(frame.audio) / bytes_per_sec if bytes_per_sec else 0.0


class _HeldAudioBuffer:
    """Audio and speech ends held in arrival order, the oldest audio dropped first."""

    def __init__(self):
        self._items: deque[HeldAudio | _SpeechEnd] = deque()
        self._secs = 0.0

    def __bool__(self) -> bool:
        return bool(self._items)

    def append_audio(self, frame: InputAudioRawFrame, direction: FrameDirection, max_secs: float):
        """Hold a frame, then drop the oldest audio past ``max_secs``."""
        self._items.append(HeldAudio(frame, direction))
        self._secs += _frame_secs(frame)
        self.trim(max_secs)

    def append_speech_end(self):
        """Mark that the user stopped speaking after the audio held so far."""
        self._items.append(SPEECH_END)

    def trim(self, max_secs: float):
        """Drop the oldest audio until no more than ``max_secs`` is held."""
        while self._secs > max_secs and self._items:
            oldest = self._items[0]
            if isinstance(oldest, _SpeechEnd):
                self._items.popleft()
                continue
            excess = self._secs - max_secs
            oldest_secs = _frame_secs(oldest.frame)
            if oldest_secs > excess:
                self._items[0] = HeldAudio(self._tail(oldest.frame, excess), oldest.direction)
                self._secs -= oldest_secs - _frame_secs(self._items[0].frame)
                break
            self._items.popleft()
            self._secs -= oldest_secs
        # A speech end with no audio before it ends nothing that is still held.
        while self._items and isinstance(self._items[0], _SpeechEnd):
            self._items.popleft()

    def take(self) -> list[HeldAudio | _SpeechEnd]:
        """Remove and return everything held."""
        items = list(self._items)
        self.clear()
        return items

    def clear(self):
        """Drop everything held."""
        self._items.clear()
        self._secs = 0.0

    def has_speech_onset(self, frame: InputAudioRawFrame) -> bool:
        """Whether the held audio in ``frame``'s format contains the start of speech."""
        pcm = b"".join(
            item.frame.audio
            for item in self._items
            if isinstance(item, HeldAudio)
            and item.frame.sample_rate == frame.sample_rate
            and item.frame.num_channels == frame.num_channels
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


class IdleParkingSupervisor:
    """Owns an STT service's connection and parks it while nobody talks.

    Only the supervisor task opens and closes the connection, one step at a
    time, so two attempts can never overlap. Frame handling reports events
    through the ``note_*`` and ``on_*`` methods, which return at once, and
    reads :attr:`holding_audio` to know whether audio can be sent now.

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
        self._held = _HeldAudioBuffer()
        self._last_activity = time.monotonic()
        self._muted_at: float | None = None
        self._bot_speaking = False
        self._settings_version = 0
        self._reconnect_requested = False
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
        if self._state is _ConnectionState.OPEN:
            return
        reopening = self._state is _ConnectionState.OPENING or (
            self._state is _ConnectionState.PARKED and self._wanted(time.monotonic())
        )
        if not reopening:
            return
        try:
            await asyncio.wait_for(self._opened.wait(), timeout=_DRAIN_TIMEOUT_SECS)
        except TimeoutError:
            logger.debug(f"{self._service}: connection did not reopen before the end")

    def hold(self, frame: InputAudioRawFrame, direction: FrameDirection) -> bool:
        """Hold ``frame`` if the connection is not open.

        Returns:
            True if the frame is held, False if it can be sent now.
        """
        if self._state is _ConnectionState.OPEN:
            return False
        if self._state is _ConnectionState.OPENING:
            self._held.append_audio(frame, direction, _MAX_HELD_SECS)
            return True
        self._held.append_audio(frame, direction, self._params.preroll_secs)
        if (
            self._params.wake_on_speech_onset
            and not self._service.is_muted
            and self._held.has_speech_onset(frame)
        ):
            self.note_activity()
        return True

    def take_held(self) -> tuple[list[HeldAudio | _SpeechEnd], bool]:
        """Take the held audio once the connection is open.

        Returns:
            The held audio and speech ends in order, and whether the connection
            reopened since audio was last sent, so the audio does not continue
            the audio sent before.
        """
        if self._state is not _ConnectionState.OPEN:
            return [], False
        restarted, self._stream_restarted = self._stream_restarted, False
        return self._held.take(), restarted

    def note_activity(self):
        """Report speech or a transcript, which keeps the connection wanted."""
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

        Audio held while muted is dropped, as muted audio is never transcribed.
        """
        self._muted_at = time.monotonic() if muted else None
        if muted and self.holding_audio:
            self._held.clear()
        self._changed.set()

    def on_settings_changed(self):
        """Report a settings change, so a connection opened before it is opened again."""
        self._settings_version += 1
        self._changed.set()

    def request_reconnect(self):
        """Ask for a new connection, made once the user's turn is over."""
        if self._state is _ConnectionState.OPEN:
            self._reconnect_requested = True
        else:
            # A connection that is opening is opened again; a parked one opens
            # with the current settings anyway.
            self._settings_version += 1
        self._changed.set()

    def poke(self):
        """Have the supervisor check the connection now."""
        self._changed.set()

    def _wanted(self, now: float) -> bool:
        service = self._service
        if not service.supports_idle_parking:
            return True
        if service.is_muted and self._muted_at is not None:
            return now - self._muted_at < self._params.mute_secs
        if service._user_speaking or service._is_user_turn_open():
            return True
        window = self._params.idle_secs if self._bot_speaking else self._params.listening_secs
        return now - self._last_activity < window

    def _seconds_until_check(self, now: float) -> float | None:
        state = self._state
        if state is _ConnectionState.PARKED:
            return max(0.0, self._retry_at - now) if self._wanted(now) else None
        if state is not _ConnectionState.OPEN:
            return None
        if self._reconnect_requested:
            return _POLL_SECS
        if not self._service.supports_idle_parking:
            return None
        if self._service.is_muted and self._muted_at is not None:
            return max(0.0, self._muted_at + self._params.mute_secs - now)
        if self._service._user_speaking or self._service._is_user_turn_open():
            return _POLL_SECS
        window = self._params.idle_secs if self._bot_speaking else self._params.listening_secs
        return max(0.0, self._last_activity + window - now)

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
            if self._reconnect_requested and self._service._can_reconnect:
                self._reconnect_requested = False
                self._set_state(_ConnectionState.OPENING)
                await self._close_connection()
                await self._open()
            elif not self._wanted(now):
                await self._park()

    async def _park(self):
        logger.debug(f"{self._service}: parking the idle connection")
        self._set_state(_ConnectionState.PARKING)
        await self._close_connection()
        self._set_state(_ConnectionState.PARKED)
        try:
            await self._service._close_turn_on_park()
        except Exception as e:
            logger.warning(f"{self._service}: error closing the turn cut short by parking: {e}")

    async def _open(self):
        logger.debug(f"{self._service}: opening the parked connection")
        self._set_state(_ConnectionState.OPENING)
        while True:
            version = self._settings_version
            try:
                await self._service._wake_connection()
            except Exception as e:
                logger.warning(f"{self._service}: could not open the connection: {e}")
                await self._close_connection()
                self._held.trim(self._params.preroll_secs)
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
        self._stream_restarted = True
        self._set_state(_ConnectionState.OPEN)

    async def _close_connection(self):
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
