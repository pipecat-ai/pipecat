#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Turn tracking observer for conversation flow monitoring.

This module provides an observer that monitors conversation turns in a pipeline,
tracking when turns start and end based on user and bot speech patterns.
"""

import asyncio

from loguru import logger

from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    CancelFrame,
    EndFrame,
    StartFrame,
    UserStartedSpeakingFrame,
)
from pipecat.observers.base_observer import BaseObserver, FramePushed
from pipecat.utils.deprecation import warn_deprecated


class TurnTrackingObserver(BaseObserver):
    """Observer that tracks conversation turns in a pipeline.

    This observer monitors the flow of conversation by tracking when turns
    start and end based on user and bot speaking patterns. It handles
    interruptions, timeouts, and maintains turn state throughout the pipeline.

    Turn tracking logic:

    - The first turn starts immediately when the pipeline starts (StartFrame)
    - Subsequent turns start when the user starts speaking
    - A turn ends when the bot stops speaking and either:

      - The user starts speaking again
      - A timeout period elapses with no more bot speech

    - When the pipeline ends, the active turn is closed. An ``EndFrame`` is
      queued behind the bot speech before it, so a turn still active when it is
      seen is closed only after that speech has played, when the observer is
      cleaned up. A ``CancelFrame`` closes it at once. Either way the turn
      counts as completed, ending when the bot stopped speaking, if the bot had
      finished speaking; otherwise it counts as interrupted.

    Events:

    - on_turn_started: Triggered when a turn starts, providing the turn number
    - on_turn_ended: Triggered when a turn ends, providing the turn number, the turn's
      duration in seconds, and whether it was interrupted
    """

    def __init__(self, max_frames: int | None = None, turn_end_timeout_secs: float = 2.5, **kwargs):
        """Initialize the turn tracking observer.

        Args:
            max_frames: Unused.

                .. deprecated:: 1.12.0
                    No replacement. The observer receives each frame once.
                    Will be removed in 2.0.0.
            turn_end_timeout_secs: Timeout in seconds after bot stops speaking
                before automatically ending the turn. Defaults to 2.5.
            **kwargs: Additional arguments passed to the parent observer.
        """
        if max_frames is not None:
            warn_deprecated(
                "`TurnTrackingObserver(max_frames=...)` is deprecated since 1.12.0 "
                "and will be removed in 2.0.0. No replacement.",
                stacklevel=2,
            )
        super().__init__(observe_every_push=False, **kwargs)
        self._turn_count = 0
        self._is_turn_active = False
        self._is_bot_speaking = False
        self._has_bot_spoken = False
        self._turn_start_time = 0
        self._bot_stopped_time = 0
        self._pipeline_ending = False
        self._pipeline_end_time = 0
        self._turn_end_timeout_secs = turn_end_timeout_secs
        self._end_turn_timer = None

        self._register_event_handler("on_turn_started")
        self._register_event_handler("on_turn_ended")

    async def on_push_frame(self, data: FramePushed):
        """Process frame events for turn tracking.

        Args:
            data: Frame push event data containing the frame and metadata.
        """
        if isinstance(data.frame, StartFrame):
            # Start the first turn immediately when the pipeline starts
            if self._turn_count == 0:
                await self._start_turn(data)
        elif isinstance(data.frame, UserStartedSpeakingFrame):
            await self._handle_user_started_speaking(data)
        elif isinstance(data.frame, BotStartedSpeakingFrame):
            await self._handle_bot_started_speaking(data)
        # A BotStoppedSpeakingFrame can arrive after a UserStartedSpeakingFrame following an interruption
        # We only want to end the turn if the bot was previously speaking
        elif isinstance(data.frame, BotStoppedSpeakingFrame) and self._is_bot_speaking:
            await self._handle_bot_stopped_speaking(data)
        elif isinstance(data.frame, EndFrame):
            await self._handle_pipeline_end(data)
        elif isinstance(data.frame, CancelFrame):
            await self._handle_pipeline_cancel(data)

    async def cleanup(self):
        """Close a turn left open by an EndFrame and cancel the turn end timer.

        The pipeline can be torn down before this observer receives its
        EndFrame or CancelFrame, and the timer's callback holds the pipeline
        until it fires.
        """
        self._cancel_turn_end_timer()
        if self._pipeline_ending:
            await self._close_turn(self._pipeline_end_time)
        await super().cleanup()

    def _schedule_turn_end(self, data: FramePushed):
        """Schedule turn end with a timeout."""
        # Cancel any existing timer
        self._cancel_turn_end_timer()

        # Create a new timer
        loop = asyncio.get_event_loop()
        timestamp = data.timestamp
        self._end_turn_timer = loop.call_later(
            self._turn_end_timeout_secs,
            lambda: asyncio.create_task(self._end_turn_after_timeout(timestamp)),
        )

    def _cancel_turn_end_timer(self):
        """Cancel the turn end timer if it exists."""
        if self._end_turn_timer:
            self._end_turn_timer.cancel()
            self._end_turn_timer = None

    async def _end_turn_after_timeout(self, timestamp: int):
        """End turn after timeout has expired."""
        if self._is_turn_active and not self._is_bot_speaking:
            logger.trace(f"Turn {self._turn_count} ending due to timeout")
            await self._end_turn(timestamp, was_interrupted=False)
            self._end_turn_timer = None

    async def _handle_user_started_speaking(self, data: FramePushed):
        """Handle user speaking events, including interruptions."""
        if self._is_bot_speaking:
            # Handle interruption - end current turn and start a new one
            self._cancel_turn_end_timer()  # Cancel any pending end turn timer
            await self._end_turn(data.timestamp, was_interrupted=True)
            self._is_bot_speaking = False  # Bot is considered interrupted
            await self._start_turn(data)
        elif self._is_turn_active and self._has_bot_spoken:
            # User started speaking during the turn_end_timeout_secs period after bot speech
            self._cancel_turn_end_timer()  # Cancel any pending end turn timer
            await self._end_turn(data.timestamp, was_interrupted=False)
            await self._start_turn(data)
        elif not self._is_turn_active:
            # Start a new turn after previous one ended
            await self._start_turn(data)
        else:
            # User is speaking within the same turn (before bot has responded)
            logger.trace(f"User is already speaking in Turn {self._turn_count}")

    async def _handle_bot_started_speaking(self, data: FramePushed):
        """Handle bot speaking events."""
        self._is_bot_speaking = True
        self._has_bot_spoken = True
        # Cancel any pending turn end timer when bot starts speaking again
        self._cancel_turn_end_timer()

    async def _handle_bot_stopped_speaking(self, data: FramePushed):
        """Handle bot stopped speaking events."""
        self._is_bot_speaking = False
        self._bot_stopped_time = data.timestamp
        # Schedule turn end with timeout
        # This is needed to handle cases where the bot's speech ends and then resumes
        # This can happen with HTTP TTS services or function calls
        self._schedule_turn_end(data)

    async def _handle_pipeline_end(self, data: FramePushed):
        """Handle the pipeline ending.

        The observer sees the EndFrame when it enters the pipeline, but the
        frames queued ahead of it, such as the bot's goodbye, are still
        processed and played first. So the active turn is not closed here: it
        keeps tracking that speech, and is closed when the observer is cleaned
        up, unless the turn end timeout closes it first.
        """
        self._pipeline_ending = True
        self._pipeline_end_time = data.timestamp

    async def _handle_pipeline_cancel(self, data: FramePushed):
        """Handle pipeline cancellation by closing any active turn at once."""
        self._cancel_turn_end_timer()
        await self._close_turn(data.timestamp)

    async def _close_turn(self, timestamp: int):
        """Close the active turn because the pipeline is ending.

        A turn whose bot speech had finished is completed, and ends when the
        bot stopped speaking, as it would have at the turn end timeout. Any
        other turn is interrupted, and ends at the given time.
        """
        if not self._is_turn_active:
            return
        if self._has_bot_spoken and not self._is_bot_speaking:
            await self._end_turn(self._bot_stopped_time, was_interrupted=False)
        else:
            # A turn started after the EndFrame was seen ends no earlier than it began.
            await self._end_turn(max(timestamp, self._turn_start_time), was_interrupted=True)

    async def _start_turn(self, data: FramePushed):
        """Start a new turn."""
        self._is_turn_active = True
        self._has_bot_spoken = False
        self._turn_count += 1
        self._turn_start_time = data.timestamp
        logger.trace(f"Turn {self._turn_count} started")
        await self._call_event_handler("on_turn_started", self._turn_count)

    async def _end_turn(self, timestamp: int, was_interrupted: bool):
        """End the current turn."""
        if not self._is_turn_active:
            return

        duration = (timestamp - self._turn_start_time) / 1_000_000_000  # Convert to seconds
        self._is_turn_active = False

        status = "interrupted" if was_interrupted else "completed"
        logger.trace(f"Turn {self._turn_count} {status} after {duration:.2f}s")
        await self._call_event_handler("on_turn_ended", self._turn_count, duration, was_interrupted)
