#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Track protected audio buffered by a peer that acknowledges playback."""

import asyncio
from collections.abc import Awaitable, Callable

from loguru import logger

from pipecat.frames.frames import Frame, PlaybackMarkFrame
from pipecat.serializers.base_serializer import FrameSerializer
from pipecat.transports.base_output import PLAYBACK_MARK_TIMEOUT_SECS, BaseOutputTransport

# Coalesce adjacent writes without waiting for the end of a long utterance.
_MARK_INTERVAL_SECS = 0.1


class ProtectedPlayback:
    """Keep remote clear commands away from unacknowledged protected audio."""

    def __init__(
        self,
        transport: BaseOutputTransport,
        serializer: FrameSerializer,
        write: Callable[[Frame], Awaitable[bool]],
    ):
        """Initialize per-connection tracking.

        Args:
            transport: Output transport that owns the acknowledgment task.
            serializer: Serializer whose peer acknowledges playback marks.
            write: Function that sends a frame to the peer.
        """
        self._transport = transport
        self._serializer = serializer
        self._write = write
        self._lock = asyncio.Lock()
        self._task: asyncio.Task | None = None
        self._written = 0
        self._marked_written = 0
        self._last_write_protected = False
        self._mark: asyncio.Future[None] | None = None
        self._pending_until: float | None = None

    async def write_audio(self, frame: Frame, *, protected: bool) -> bool:
        """Write audio, marking the boundary before ordinary speech.

        Args:
            frame: Audio to send.
            protected: Whether the audio must finish playing through an interruption.

        Returns:
            Whether the audio was sent.
        """
        async with self._lock:
            if not protected and self._last_write_protected:
                self._expire()
                if self._pending_until is not None and self._marked_written != self._written:
                    # Put the mark before ordinary audio so its echo confirms only
                    # the protected tail, even if the peer buffers both kinds.
                    ack = await self._send_mark()
                    if ack is not None:
                        try:
                            await self._stop_tracking()
                        except asyncio.CancelledError:
                            ack.cancel()
                            raise
                        self._mark = ack
                        self._task = self._transport.create_task(
                            self._track(flushed=True), "protected_playback"
                        )
                self._last_write_protected = False
            if not await self._write(frame):
                return False
            if protected:
                self._last_write_protected = True
                self._written += 1
                self._pending_until = asyncio.get_running_loop().time() + PLAYBACK_MARK_TIMEOUT_SECS
                if self._task is None or self._task.done():
                    self._task = self._transport.create_task(self._track(), "protected_playback")
            return True

    async def clear(self, frame: Frame) -> bool:
        """Send a clear unless the peer may still hold protected audio.

        Args:
            frame: Interruption to serialize as a clear.

        Returns:
            Whether the interruption was sent.
        """
        async with self._lock:
            if (
                self._mark is not None
                and self._mark.done()
                and not self._mark.cancelled()
                and self._marked_written == self._written
            ):
                self._pending_until = None
            self._expire()
            if self._pending_until is not None:
                return False
            return await self._write(frame)

    def _expire(self):
        if (
            self._pending_until is not None
            and asyncio.get_running_loop().time() >= self._pending_until
        ):
            self._pending_until = None
            logger.warning(
                f"{self._transport} protected playback was not acknowledged; allowing future clears"
            )

    async def _send_mark(self) -> asyncio.Future[None] | None:
        mark = PlaybackMarkFrame()
        reached = self._serializer.expect_playback_mark(mark.name)
        sent = False
        try:
            sent = await self._write(mark)
        finally:
            if not sent:
                reached.cancel()
        if not sent:
            return None
        self._marked_written = self._written
        return reached

    async def _track(self, *, flushed: bool = False):
        while True:
            if not flushed:
                await asyncio.sleep(_MARK_INTERVAL_SECS)
            async with self._lock:
                self._expire()
                if self._pending_until is None:
                    if self._mark is not None:
                        self._mark.cancel()
                    return
                deadline = self._pending_until
                if flushed:
                    reached = self._mark
                    written = self._marked_written
                    flushed = False
                else:
                    written = self._written
                    reached = self._mark = await self._send_mark()
            acknowledged = False
            try:
                remaining = max(0, deadline - asyncio.get_running_loop().time())
                if reached is not None:
                    await asyncio.wait_for(reached, remaining)
                    acknowledged = True
                else:
                    await asyncio.sleep(remaining)
            except TimeoutError:
                pass
            async with self._lock:
                if acknowledged and written == self._written:
                    self._pending_until = None
                self._expire()
                if self._pending_until is None:
                    return

    async def _stop_tracking(self):
        if self._task:
            await self._transport.cancel_task(self._task)
            self._task = None
        if self._mark is not None:
            self._mark.cancel()
            self._mark = None

    async def reset(self):
        """Drop pending marks when the connection is closed or replaced."""
        async with self._lock:
            await self._stop_tracking()
            self._pending_until = None
            self._last_write_protected = False
