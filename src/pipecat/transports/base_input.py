#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Base input transport implementation for Pipecat.

This module provides the BaseInputTransport class which handles audio and video
input processing.
"""

import asyncio

from loguru import logger

from pipecat.audio.filters.base_audio_filter import BaseAudioFilter
from pipecat.frames.frames import (
    CancelFrame,
    EndFrame,
    FilterControlFrame,
    Frame,
    InputAudioRawFrame,
    InputImageRawFrame,
    InputTransportStartAudioStreamingFrame,
    StartFrame,
    StopFrame,
    SystemFrame,
    UserImageRequestFrame,
)
from pipecat.pipeline.capabilities import BotCapabilities
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor, FrameProcessorSetup
from pipecat.transports.base_transport import TransportParams
from pipecat.utils.deprecation import deprecated
from pipecat.utils.errors import ErrorCategory

AUDIO_INPUT_TIMEOUT_SECS = 0.5


class BaseInputTransport(FrameProcessor):
    """Base class for input transport implementations.

    Handles audio and video input processing including Voice Activity Detection,
    turn analysis, audio filtering, and user interaction management. Supports
    interruption handling and provides hooks for transport-specific implementations.
    """

    def __init__(self, params: TransportParams, **kwargs):
        """Initialize the base input transport.

        Args:
            params: Transport configuration parameters.
            **kwargs: Additional arguments passed to parent class.
        """
        super().__init__(**kwargs)

        self._params = params

        # Input sample rate. It will be initialized during setup.
        self._sample_rate = 0

        # The input audio filter while it works. Cleared when it fails to start
        # or fails while filtering, so audio passes through unfiltered.
        self._audio_in_filter = params.audio_in_filter

        # Track bot speaking state for interruption logic
        self._bot_speaking = False

        # Track user speaking state for interruption logic
        self._user_speaking = False
        # Last time a UserSpeakingFrame was pushed.
        self._user_speaking_frame_time = 0
        # How often a UserSpeakingFrame should be pushed (value should be
        # greater than the audio chunks to have any effect).
        self._user_speaking_frame_period = 0.2

        # Task to process incoming audio (VAD) and push audio frames downstream
        # if passthrough is enabled.
        self._audio_task = None

        # If the transport is stopped with `StopFrame` we might still be
        # receiving frames from the transport but we really don't want to push
        # them downstream until we get another `StartFrame`.
        self._paused = False

        unsupported = [s for s in params.video_in_sources if not self._supports_video_in_source(s)]
        if unsupported:
            logger.warning(
                f"{self}: video_in_sources {unsupported} aren't supported and will be ignored."
            )

    def enable_audio_in_stream_on_start(self, enabled: bool) -> None:
        """Enable or disable audio streaming on transport start.

        Args:
            enabled: Whether to start audio streaming immediately on transport start.
        """
        logger.debug(f"Enabling audio on start. {enabled}")
        self._params.audio_in_stream_on_start = enabled

    @deprecated(
        "`BaseInputTransport.start_audio_in_streaming` is deprecated since 1.4.0 and will be "
        "removed in 2.0.0. Use `InputTransportStartAudioStreamingFrame` instead."
    )
    async def start_audio_in_streaming(self):
        """Start audio input streaming.

        .. deprecated:: 1.4.0
            Push an :class:`~pipecat.frames.frames.InputTransportStartAudioStreamingFrame`
            downstream instead of calling this directly. Subclasses should
            override :meth:`_start_audio_in_streaming`.
            Will be removed in 2.0.0.
        """
        await self._start_audio_in_streaming()

    async def _start_audio_in_streaming(self):
        """Start audio input streaming.

        Override in subclasses to implement transport-specific audio streaming.
        Triggered by an ``InputTransportStartAudioStreamingFrame``.
        """
        pass

    @property
    def sample_rate(self) -> int:
        """Get the current audio sample rate.

        Returns:
            The sample rate in Hz.
        """
        return self._sample_rate

    @property
    def audio_in_filter(self) -> BaseAudioFilter | None:
        """The filter applied to input audio, or None once it has failed."""
        return self._audio_in_filter

    def set_audio_in_filter(self, audio_filter: BaseAudioFilter | None):
        """Set the filter applied to input audio.

        Call it before the transport starts, as the filter is started with the
        transport at the input sample rate.

        Args:
            audio_filter: The filter, or None for no filter.
        """
        # The params hold the filter to stop with the transport, even after it
        # fails and stops being applied.
        self._params.audio_in_filter = audio_filter
        self._audio_in_filter = audio_filter

    async def _answer_image_requests(self, requests: list[UserImageRequestFrame], error: str):
        """Complete image requests that no frame will answer, with an error.

        The function call that made each request would otherwise never finish.

        Args:
            requests: The image requests to complete.
            error: Why no frame will answer them.
        """
        if not requests:
            return
        logger.warning(f"{self}: {error}")
        for request in requests:
            if request.result_callback:
                await request.result_callback({"error": error})

    def _supports_video_in_source(self, video_source: str) -> bool:
        """Whether this transport captures a video source listed in ``video_in_sources``.

        Transports that support ``video_in_sources`` override this. A listed
        source this returns ``False`` for is ignored, with a warning.

        Args:
            video_source: The video source, e.g. ``"camera"`` or ``"screenVideo"``.

        Returns:
            Whether the source is captured as its user connects.
        """
        return False

    @property
    def capabilities(self) -> BotCapabilities:
        """The media this transport receives from the user.

        Returns:
            The ``audio_in``, ``video_in`` and ``screen_in`` capabilities.
            ``screen_in`` is unknown when video input is enabled without
            ``video_in_sources``, since the application then decides which
            sources to capture, and when the transport doesn't capture screen
            shares through ``video_in_sources``.
        """
        if not self._params.video_in_enabled:
            screen_in = False
        elif self._supports_video_in_source("screenVideo") and self._params.video_in_sources:
            screen_in = "screenVideo" in self._params.video_in_sources
        else:
            screen_in = None
        return BotCapabilities(
            audio_in=self._params.audio_in_enabled,
            video_in=self._params.video_in_enabled,
            screen_in=screen_in,
        )

    async def setup(self, setup: FrameProcessorSetup):
        """Set up the transport.

        Args:
            setup: Configuration object containing setup parameters.
        """
        await super().setup(setup)
        self._sample_rate = self._params.audio_in_sample_rate or setup.audio_in_sample_rate

        # Start audio filter. Paired with the stop in cleanup(), which is the
        # only other call guaranteed to happen exactly once.
        if self._audio_in_filter:
            try:
                await self._audio_in_filter.start(self._sample_rate)
            except Exception as e:
                await self._disable_audio_in_filter("Audio input filter failed to start", e)

    async def cleanup(self):
        """Release input transport resources at teardown."""
        await super().cleanup()
        await self._cancel_audio_task()
        if self._params.audio_in_filter:
            await self._params.audio_in_filter.stop()

    async def start(self, frame: StartFrame):
        """Start the input transport and initialize components.

        Args:
            frame: The start frame containing initialization parameters.
        """
        self._paused = False
        self._user_speaking = False

    async def stop(self, frame: EndFrame):
        """Stop the input transport and cleanup resources.

        Args:
            frame: The end frame signaling transport shutdown.
        """
        # Cancel and wait for the audio input task to finish.
        await self._cancel_audio_task()

    async def pause(self, frame: StopFrame):
        """Pause the input transport temporarily.

        Args:
            frame: The stop frame signaling transport pause.
        """
        self._paused = True
        # Cancel task so we clear the queue
        await self._cancel_audio_task()
        # Retart the task
        self._create_audio_task()

    async def cancel(self, frame: CancelFrame):
        """Cancel the input transport and stop all processing.

        Args:
            frame: The cancel frame signaling immediate cancellation.
        """
        # Cancel and wait for the audio input task to finish.
        await self._cancel_audio_task()

    async def set_transport_ready(self, frame: StartFrame):
        """Called when the transport is ready to stream.

        Args:
            frame: The start frame containing initialization parameters.
        """
        # Create audio input queue and task if needed.
        self._create_audio_task()

    async def push_video_frame(self, frame: InputImageRawFrame):
        """Push a video frame downstream if video input is enabled.

        Args:
            frame: The input video frame to process.
        """
        if self._params.video_in_enabled and not self._paused:
            await self.push_frame(frame)

    async def push_audio_frame(self, frame: InputAudioRawFrame):
        """Push an audio frame to the processing queue if audio input is enabled.

        Args:
            frame: The input audio frame to process.
        """
        if self._params.audio_in_enabled and not self._paused:
            await self._audio_in_queue.put(frame)

    #
    # Frame processor
    #

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        """Process incoming frames and handle transport-specific logic.

        Args:
            frame: The frame to process.
            direction: The direction of frame flow in the pipeline.
        """
        await super().process_frame(frame, direction)

        # Specific system frames
        if isinstance(frame, StartFrame):
            # Push StartFrame before start(), because we want StartFrame to be
            # processed by every processor before any other frame is processed.
            await self.push_frame(frame, direction)
            await self.start(frame)
        elif isinstance(frame, CancelFrame):
            await self.cancel(frame)
            await self.push_frame(frame, direction)
        # Audio pushed in from upstream (e.g. by RTVIProcessor) is fed through
        # the same VAD/processing path as audio captured from the source,
        # rather than forwarded as a plain system frame.
        elif isinstance(frame, InputAudioRawFrame):
            await self.push_audio_frame(frame)
        # All other system frames
        elif isinstance(frame, SystemFrame):
            await self.push_frame(frame, direction)
        # Control frames
        elif isinstance(frame, InputTransportStartAudioStreamingFrame):
            await self._start_audio_in_streaming()
        elif isinstance(frame, EndFrame):
            # Push EndFrame before stop(), because stop() waits on the task to
            # finish and the task finishes when EndFrame is processed.
            await self.push_frame(frame, direction)
            await self.stop(frame)
        elif isinstance(frame, StopFrame):
            await self.push_frame(frame, direction)
            await self.pause(frame)
        elif isinstance(frame, FilterControlFrame) and self._audio_in_filter:
            await self._audio_in_filter.process_frame(frame)
        # Other frames
        else:
            await self.push_frame(frame, direction)

    #
    # Audio input
    #

    def _create_audio_task(self):
        """Create the audio processing task if audio input is enabled."""
        if not self._audio_task and self._params.audio_in_enabled:
            self._audio_in_queue = asyncio.Queue()
            self._audio_task = self.create_task(self._audio_task_handler())

    async def _cancel_audio_task(self):
        """Cancel and cleanup the audio processing task."""
        if self._audio_task:
            await self.cancel_task(self._audio_task)
            self._audio_task = None

    async def _disable_audio_in_filter(self, error_msg: str, exception: Exception):
        """Report a failed input filter and pass audio through for the rest of the session."""
        self._audio_in_filter = None
        # A broken filter says nothing about the transport, so the error is
        # reported without a category that would mark the transport unusable.
        await self.push_error(error_msg, exception, category=ErrorCategory.UNKNOWN)

    async def _audio_task_handler(self):
        """Main audio processing task handler."""
        # Skip timeout handling until the first audio frame arrives (e.g. client
        # not yet connected).
        audio_received = False
        while True:
            try:
                frame: InputAudioRawFrame = await asyncio.wait_for(
                    self._audio_in_queue.get(), timeout=AUDIO_INPUT_TIMEOUT_SECS
                )

                # From now on, timeout should warn if there's no audio.
                audio_received = True

                # Filter audio, if an audio filter is available.
                if self._audio_in_filter:
                    try:
                        frame.audio = await self._audio_in_filter.filter(frame.audio)
                    except Exception as e:
                        # frame.audio was not reassigned, so the frame keeps its
                        # original audio. Audio the filter was still holding from
                        # earlier frames (less than one block) is lost.
                        await self._disable_audio_in_filter("Audio input filter failed", e)

                # Skip frames with no audio data (e.g. filter is buffering).
                if not frame.audio:
                    self._audio_in_queue.task_done()
                    continue

                # Push audio downstream if passthrough is set.
                if self._params.audio_in_passthrough:
                    await self.push_frame(frame)

                self._audio_in_queue.task_done()
            except TimeoutError:
                if not audio_received:
                    continue
