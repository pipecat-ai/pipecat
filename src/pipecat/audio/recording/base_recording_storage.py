#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Interface for where an AudioBufferProcessor's recordings are stored."""

import asyncio
import struct
from abc import abstractmethod
from dataclasses import dataclass

from loguru import logger

from pipecat.utils.asyncio.task_manager import BaseTaskManager
from pipecat.utils.base_object import BaseObject


def wav_header(sample_rate: int, num_channels: int, data_size: int) -> bytes:
    """Build the 44-byte header of a 16-bit PCM WAV file.

    Args:
        sample_rate: Sample rate in Hz.
        num_channels: Number of interleaved channels.
        data_size: Size in bytes of the audio that follows the header.

    Returns:
        The header bytes.
    """
    sample_width = 2
    return struct.pack(
        "<4sI4s4sIHHIIHH4sI",
        b"RIFF",
        36 + data_size,
        b"WAVE",
        b"fmt ",
        16,
        1,
        num_channels,
        sample_rate,
        sample_rate * num_channels * sample_width,
        num_channels * sample_width,
        sample_width * 8,
        b"data",
        data_size,
    )


@dataclass
class _StartRecording:
    sample_rate: int
    num_channels: int


# Markers on the storage queue, between chunks of audio.
_STOP_RECORDING = object()
_END_OF_STORAGE = object()


class BaseRecordingStorage(BaseObject):
    """Where an AudioBufferProcessor's recordings are stored.

    Given to
    :class:`~pipecat.processors.audio.audio_buffer_processor.AudioBufferProcessor`
    as ``storage``. The processor calls :meth:`start_recording`,
    :meth:`write_audio` and :meth:`stop_recording`, which queue the work and
    return at once. A task of the storage's own, created in :meth:`setup`,
    runs the queue in order, calling the subclass's :meth:`_start`,
    :meth:`_write`, :meth:`_finish` and :meth:`_abort`, never two at once.

    A recording is started on its first audio, so a recording without audio
    stores nothing. If storing a recording fails, it is aborted, the rest of
    its audio is dropped and ``on_recording_error`` fires; the next recording
    is stored as usual. :meth:`cleanup` waits up to ``cleanup_timeout_secs``
    for queued recordings, then aborts whatever is left.

    A storage stores one processor's recordings, so each processor needs its
    own instance.

    Event handlers available:

    - on_recording_stored: Called once a recording is stored, with where it
      was stored.
    - on_recording_error: Called when storing a recording fails, with the
      exception.

    Example::

        @storage.event_handler("on_recording_stored")
        async def on_recording_stored(storage, location):
            ...
    """

    def __init__(self, *, cleanup_timeout_secs: float = 60, **kwargs):
        """Initialize the recording storage.

        Args:
            cleanup_timeout_secs: How long :meth:`cleanup` waits for queued
                recordings to be stored before aborting them.
            **kwargs: Additional arguments passed to :class:`BaseObject`.
        """
        super().__init__(**kwargs)
        self._cleanup_timeout_secs = cleanup_timeout_secs
        self._queue: asyncio.Queue[object] = asyncio.Queue()
        self._task: asyncio.Task | None = None
        self._register_event_handler("on_recording_stored")
        self._register_event_handler("on_recording_error")

    async def setup(self, task_manager: BaseTaskManager):
        """Start the task that stores recordings.

        Args:
            task_manager: The task manager to run the task with.

        Raises:
            RuntimeError: If the storage is already set up, which happens when
                processors share this instance.
        """
        if self._task:
            raise RuntimeError(
                f"{self} is already in use; give each AudioBufferProcessor its own instance"
            )
        await super().setup(task_manager)
        self._task = self.create_task(self._store_recordings(), "store_recordings")

    async def cleanup(self):
        """Wait for queued recordings to be stored, then stop.

        Waits up to ``cleanup_timeout_secs``, then aborts whatever is left.
        """
        if self._task:
            self._queue.put_nowait(_END_OF_STORAGE)
            _, pending = await asyncio.wait({self._task}, timeout=self._cleanup_timeout_secs)
            if pending:
                logger.warning(
                    f"{self}: recordings weren't stored within "
                    f"{self._cleanup_timeout_secs}s, aborting"
                )
                await self.cancel_task(self._task)
            self._task = None
            # Whatever a timed-out cleanup left queued belongs to this session.
            self._queue = asyncio.Queue()
        await super().cleanup()

    async def start_recording(self, sample_rate: int, num_channels: int):
        """Queue the start of a new recording.

        Args:
            sample_rate: Sample rate in Hz of the audio that follows.
            num_channels: Number of channels in that audio, interleaved.
        """
        self._queue.put_nowait(_StartRecording(sample_rate, num_channels))

    async def write_audio(self, audio: bytes):
        """Queue the next chunk of the current recording's audio.

        Args:
            audio: 16-bit PCM audio in the format given to :meth:`start_recording`.
        """
        self._queue.put_nowait(audio)

    async def stop_recording(self):
        """Queue the end of the current recording, which is then stored."""
        self._queue.put_nowait(_STOP_RECORDING)

    @abstractmethod
    async def _start(self, sample_rate: int, num_channels: int):
        """Begin a new recording.

        Args:
            sample_rate: Sample rate in Hz of the audio :meth:`_write` will receive.
            num_channels: Number of channels in that audio, interleaved.
        """
        pass

    @abstractmethod
    async def _write(self, audio: bytes):
        """Add the next chunk of audio to the recording.

        Args:
            audio: 16-bit PCM audio in the format given to :meth:`_start`.
        """
        pass

    @abstractmethod
    async def _finish(self) -> str:
        """Complete the recording and make it available.

        Returns:
            Where the recording was stored, such as a URL.
        """
        pass

    @abstractmethod
    async def _abort(self):
        """Discard the recording and release anything held for it.

        Called after another method raised, or when cleanup times out. Must
        not raise itself.
        """
        pass

    async def _store_recordings(self):
        # The format of the current recording, until its first audio starts it.
        pending_start: _StartRecording | None = None
        # Whether the current recording is started, and whether it failed, in
        # which case the rest of its audio is dropped.
        recording = False
        failed = False
        try:
            while (item := await self._queue.get()) is not _END_OF_STORAGE:
                try:
                    if isinstance(item, _StartRecording):
                        pending_start = item
                        failed = False
                    elif item is _STOP_RECORDING:
                        pending_start = None
                        if recording:
                            location = await self._finish()
                            recording = False
                            await self._call_event_handler("on_recording_stored", location)
                    elif isinstance(item, bytes) and not failed:
                        if not recording and pending_start:
                            recording = True
                            await self._start(pending_start.sample_rate, pending_start.num_channels)
                        if recording:
                            await self._write(item)
                except Exception as e:
                    failed = item is not _STOP_RECORDING
                    recording = False
                    await self._abort()
                    await self._call_event_handler("on_recording_error", e)
        except asyncio.CancelledError:
            if recording:
                await self._abort()
            raise
