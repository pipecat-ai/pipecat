#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Base output transport implementation for Pipecat.

This module provides the BaseOutputTransport class which handles audio and video
output processing, including frame buffering, mixing, timing, and media streaming.
"""

import asyncio
import itertools
import time
from collections import deque
from collections.abc import AsyncGenerator, Mapping
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from loguru import logger
from PIL import Image

from pipecat.audio.dtmf.utils import load_dtmf_audio
from pipecat.audio.mixers.base_audio_mixer import BaseAudioMixer
from pipecat.audio.resamplers.base_audio_resampler import BaseAudioResampler
from pipecat.audio.utils import create_stream_resampler, is_silence, scale_audio
from pipecat.frames.frames import (
    AssistantImageRawFrame,
    BotSpeakingFrame,
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    CancelFrame,
    EndFrame,
    FilterControlFrame,
    Frame,
    HeartbeatFrame,
    InputFrame,
    InterruptionFrame,
    MixerControlFrame,
    OutputAudioRawFrame,
    OutputDTMFFrame,
    OutputDTMFUrgentFrame,
    OutputFrame,
    OutputImageRawFrame,
    OutputTransportMessageFrame,
    OutputTransportMessageUrgentFrame,
    OutputTransportReadyFrame,
    SpeechOutputAudioRawFrame,
    SpriteFrame,
    StartFrame,
    SystemFrame,
    TTSAudioRawFrame,
    TTSStoppedFrame,
    VolumeFrame,
    VolumeGainFrame,
)
from pipecat.pipeline.capabilities import BotCapabilities
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor, FrameProcessorSetup
from pipecat.transports.base_transport import TransportParams
from pipecat.utils.deprecation import deprecated, warn_deprecated
from pipecat.utils.errors import ErrorCategory
from pipecat.utils.frame_queue import FramePriorityQueue, FrameQueue
from pipecat.utils.time import nanoseconds_to_seconds

BOT_VAD_STOP_SECS = 0.35
# Only used as a fallback
BOT_VAD_STOP_FALLBACK_SECS = 3


class BaseOutputTransport(FrameProcessor):
    """Base class for output transport implementations.

    Handles audio and video output processing including frame buffering, audio mixing,
    timing coordination, and media streaming. Supports multiple output destinations
    and provides interruption handling for real-time communication.
    """

    _overrides_write_audio_frame = False
    _overrides_write_video_frame = False
    _overrides_write_transport_frame = False
    _overrides_send_message = False
    _overrides_write_dtmf = False

    def __init__(self, params: TransportParams, **kwargs):
        """Initialize the base output transport.

        Args:
            params: Transport configuration parameters.
            **kwargs: Additional arguments passed to parent class.
        """
        super().__init__(**kwargs)

        self._params = params

        # Output sample rate. It will be initialized during setup.
        self._sample_rate = 0

        # The output audio filter while it works. Cleared when it fails to start
        # or fails while filtering, so audio passes through unfiltered.
        self._audio_out_filter = params.audio_out_filter

        # We write 10ms*CHUNKS of audio at a time (where CHUNKS is the
        # `audio_out_10ms_chunks` parameter). If we receive long audio frames we
        # will chunk them. This helps with interruption handling. It will be
        # initialized during setup.
        self._audio_chunk_size = 0

        # We will have one media sender per output frame destination. This allow
        # us to send multiple streams at the same time if the transport allows
        # it.
        self._media_senders: dict[Any, BaseOutputTransport.MediaSender] = {}

        if params.audio_out_skip_pacing and params.audio_out_mixer:
            raise ValueError("`audio_out_skip_pacing` can't be combined with `audio_out_mixer`")

        if params.video_out_bitrate is not None:
            warn_deprecated(
                "`TransportParams.video_out_bitrate` is deprecated since 1.1.0 and will be "
                "removed in 2.0.0. Use provider-specific settings instead.",
                stacklevel=2,
            )

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        # A subclass that still overrides a deprecated write method gets its
        # frames through it. stacklevel=3 steps past ABCMeta.__new__, which
        # calls this hook, so each warning points at the subclass's definition.
        cls._overrides_write_audio_frame = (
            cls.write_audio_frame is not BaseOutputTransport.write_audio_frame
        )
        if cls._overrides_write_audio_frame:
            warn_deprecated(
                f"`{cls.__name__}.write_audio_frame` is deprecated since 1.19.0 and will be "
                "removed in 2.0.0. Use `write_frame` instead.",
                stacklevel=3,
            )
        cls._overrides_write_video_frame = (
            cls.write_video_frame is not BaseOutputTransport.write_video_frame
        )
        if cls._overrides_write_video_frame:
            warn_deprecated(
                f"`{cls.__name__}.write_video_frame` is deprecated since 1.19.0 and will be "
                "removed in 2.0.0. Use `write_frame` instead.",
                stacklevel=3,
            )
        cls._overrides_write_transport_frame = (
            cls.write_transport_frame is not BaseOutputTransport.write_transport_frame
        )
        if cls._overrides_write_transport_frame:
            warn_deprecated(
                f"`{cls.__name__}.write_transport_frame` is deprecated since 1.19.0 and will "
                "be removed in 2.0.0. Use `write_frame` instead.",
                stacklevel=3,
            )
        cls._overrides_send_message = cls.send_message is not BaseOutputTransport.send_message
        if cls._overrides_send_message:
            warn_deprecated(
                f"`{cls.__name__}.send_message` is deprecated since 1.19.0 and will be removed "
                "in 2.0.0. Use `write_frame` instead.",
                stacklevel=3,
            )
        cls._overrides_write_dtmf = cls.write_dtmf is not BaseOutputTransport.write_dtmf
        if cls._overrides_write_dtmf:
            warn_deprecated(
                f"`{cls.__name__}.write_dtmf` is deprecated since 1.19.0 and will be removed "
                "in 2.0.0. Use `write_frame` instead.",
                stacklevel=3,
            )

    @property
    def sample_rate(self) -> int:
        """Get the current audio sample rate.

        Returns:
            The sample rate in Hz.
        """
        return self._sample_rate

    @property
    def audio_chunk_size(self) -> int:
        """Get the audio chunk size for output processing.

        Returns:
            The size of audio chunks in bytes.
        """
        return self._audio_chunk_size

    @property
    def capabilities(self) -> BotCapabilities:
        """The media this transport sends to the user.

        Returns:
            The ``audio_out`` and ``video_out`` capabilities.
        """
        return BotCapabilities(
            audio_out=self._params.audio_out_enabled, video_out=self._params.video_out_enabled
        )

    async def setup(self, setup: FrameProcessorSetup):
        """Set up the transport.

        Args:
            setup: Configuration object containing setup parameters.
        """
        await super().setup(setup)
        self._sample_rate = self._params.audio_out_sample_rate or setup.audio_out_sample_rate
        if self._params.audio_out_enabled:
            source = "transport params" if self._params.audio_out_sample_rate else "pipeline"
            logger.debug(f"{self}: output audio sample rate {self._sample_rate} Hz (from {source})")

        # We will write 10ms*CHUNKS of audio at a time (where CHUNKS is the
        # `audio_out_10ms_chunks` parameter). If we receive long audio frames we
        # will chunk them. This will help with interruption handling.
        audio_bytes_10ms = int(self._sample_rate / 100) * self._params.audio_out_channels * 2
        self._audio_chunk_size = audio_bytes_10ms * self._params.audio_out_10ms_chunks

        # Start audio filter. Paired with the stop in cleanup(), which is the
        # only other call guaranteed to happen exactly once.
        if self._audio_out_filter:
            try:
                await self._audio_out_filter.start(self._sample_rate)
            except Exception as e:
                await self._disable_audio_out_filter("Audio output filter failed to start", e)

    async def cleanup(self):
        """Release output transport resources at teardown."""
        await super().cleanup()
        for _, sender in self._media_senders.items():
            await sender.cleanup()
        if self._params.audio_out_filter:
            await self._params.audio_out_filter.stop()

    async def _disable_audio_out_filter(self, error_msg: str, exception: Exception):
        """Report a failed output filter and pass audio through for the rest of the session."""
        self._audio_out_filter = None
        # A broken filter says nothing about the transport, so the error is
        # reported without a category that would mark the transport unusable.
        await self.push_error(error_msg, exception, category=ErrorCategory.UNKNOWN)

    async def start(self, frame: StartFrame):
        """Start the output transport.

        Base hook for subclasses, which reach it through ``super()``. The
        transport's own audio configuration is resolved in :meth:`setup`.

        Args:
            frame: The start frame containing initialization parameters.
        """
        pass

    async def stop(self, frame: EndFrame):
        """Stop the output transport and cleanup resources.

        Args:
            frame: The end frame signaling transport shutdown.
        """
        for _, sender in self._media_senders.items():
            await sender.stop(frame)

    async def cancel(self, frame: CancelFrame):
        """Cancel the output transport and stop all processing.

        Args:
            frame: The cancel frame signaling immediate cancellation.
        """
        for _, sender in self._media_senders.items():
            await sender.cancel(frame)

    async def set_transport_ready(self, frame: StartFrame):
        """Called when the transport is ready to stream.

        Args:
            frame: The start frame containing initialization parameters.
        """
        # Register destinations.
        for destination in self._params.audio_out_destinations:
            await self.register_audio_destination(destination)

        for destination in self._params.video_out_destinations:
            await self.register_video_destination(destination)

        # Start default media sender.
        self._media_senders[None] = BaseOutputTransport.MediaSender(
            self,
            destination=None,
            sample_rate=self.sample_rate,
            audio_chunk_size=self.audio_chunk_size,
            params=self._params,
        )
        await self._media_senders[None].start(frame)

        # Media senders already send both audio and video, so make sure we only
        # have one media server per shared name.
        destinations = list(
            set(self._params.audio_out_destinations + self._params.video_out_destinations)
        )

        # Start media senders.
        for destination in destinations:
            self._media_senders[destination] = BaseOutputTransport.MediaSender(
                self,
                destination=destination,
                sample_rate=self.sample_rate,
                audio_chunk_size=self.audio_chunk_size,
                params=self._params,
            )
            await self._media_senders[destination].start(frame)

        # Sending a frame indicating that the output transport is ready and able to receive frames.
        await self.push_frame(OutputTransportReadyFrame(), FrameDirection.UPSTREAM)

    @deprecated(
        "`BaseOutputTransport.send_message` is deprecated since 1.19.0 and will be removed in "
        "2.0.0. Use `write_frame` instead."
    )
    async def send_message(
        self, frame: OutputTransportMessageFrame | OutputTransportMessageUrgentFrame
    ):
        """Send a transport message.

        .. deprecated:: 1.19.0
            Use :meth:`write_frame` instead. Will be removed in 2.0.0.

        Args:
            frame: The transport message frame to send.
        """
        await self.write_frame(frame)

    async def register_video_destination(self, destination: str):
        """Register a video output destination.

        Args:
            destination: The destination identifier to register.
        """
        pass

    async def register_audio_destination(self, destination: str):
        """Register an audio output destination.

        Args:
            destination: The destination identifier to register.
        """
        pass

    async def write_frame(self, frame: Frame) -> bool:
        """Write a frame to the transport.

        Every frame the transport receives arrives here, from either direction,
        except input frames and the frames the transport acts on itself
        (``StartFrame``, ``EndFrame``, ``CancelFrame``, ``InterruptionFrame`` and
        the mixer, filter and volume control frames). Output frames from upstream
        arrive only if they are system frames, such as urgent transport messages
        and DTMF: the others are written in order with the audio going downstream.
        System frames, heartbeats and frames from upstream arrive right away.
        Audio, video and timestamped frames arrive when they are due to play.
        Other frames arrive once the audio queued before them has been sent. The bot
        started, stopped and speaking frames arrive when the transport creates
        them. Transports override this to write the frames they support.

        Args:
            frame: The frame to write.

        Returns:
            Whether the transport wrote the frame. The transport passes an audio
            frame on only if it was written, and warns when native DTMF isn't;
            the result is ignored for other frames. A frame a serializer emits
            no payload for still counts as written; see
            :meth:`FrameSerializer.serialize`.
        """
        return False

    @deprecated(
        "`BaseOutputTransport.write_video_frame` is deprecated since 1.19.0 and will be "
        "removed in 2.0.0. Use `write_frame` instead."
    )
    async def write_video_frame(self, frame: OutputImageRawFrame) -> bool:
        """Write a video frame to the transport.

        .. deprecated:: 1.19.0
            Use :meth:`write_frame` instead. Will be removed in 2.0.0.

        Args:
            frame: The output video frame to write.

        Returns:
            True if the video frame was written successfully, False otherwise.
        """
        return await self.write_frame(frame)

    @deprecated(
        "`BaseOutputTransport.write_audio_frame` is deprecated since 1.19.0 and will be "
        "removed in 2.0.0. Use `write_frame` instead."
    )
    async def write_audio_frame(self, frame: OutputAudioRawFrame) -> bool:
        """Write an audio frame to the transport.

        .. deprecated:: 1.19.0
            Use :meth:`write_frame` instead. Will be removed in 2.0.0.

        Args:
            frame: The output audio frame to write.

        Returns:
            Whether the transport took the frame.
        """
        return await self.write_frame(frame)

    @deprecated(
        "`BaseOutputTransport.write_dtmf` is deprecated since 1.19.0 and will be removed in "
        "2.0.0. Use `OutputDTMFUrgentFrame` instead."
    )
    async def write_dtmf(self, frame: OutputDTMFFrame | OutputDTMFUrgentFrame):
        """Write a DTMF tone using the transport's preferred method.

        .. deprecated:: 1.19.0
            Use :class:`~pipecat.frames.frames.OutputDTMFUrgentFrame` instead. Will be
            removed in 2.0.0.

        Args:
            frame: The DTMF frame to write.
        """
        await self._handle_dtmf_frame(frame)

    @deprecated(
        "`BaseOutputTransport.write_transport_frame` is deprecated since 1.19.0 and will be "
        "removed in 2.0.0. Use `write_frame` instead."
    )
    async def write_transport_frame(self, frame: Frame):
        """Handle a queued frame after preceding audio has been sent.

        .. deprecated:: 1.19.0
            Use :meth:`write_frame` instead. Will be removed in 2.0.0.

        Args:
            frame: The frame to handle.
        """
        await self.write_frame(frame)

    async def _write_frame_or_override(self, frame: Frame) -> bool:
        """Write a frame through the subclass's deprecated override, or write_frame()."""
        is_audio = isinstance(frame, OutputAudioRawFrame)
        is_video = isinstance(frame, OutputImageRawFrame)
        is_message = isinstance(
            frame, (OutputTransportMessageFrame, OutputTransportMessageUrgentFrame)
        )
        if is_audio and self._overrides_write_audio_frame:
            written = await self.write_audio_frame(frame)
        elif is_video and self._overrides_write_video_frame:
            written = await self.write_video_frame(frame)
        elif is_message and self._overrides_send_message:
            await self.send_message(frame)
            written = True
        elif not (is_audio or is_video or is_message) and self._overrides_write_transport_frame:
            await self.write_transport_frame(frame)
            written = True
        else:
            written = await self.write_frame(frame)
        return written

    async def _handle_dtmf_frame(self, frame: OutputDTMFFrame | OutputDTMFUrgentFrame):
        """Write a DTMF frame with native DTMF if the transport has it, or as tones."""
        if self._supports_native_dtmf():
            await self._write_dtmf_native(frame)
        else:
            await self._write_dtmf_audio(frame)

    def _supports_native_dtmf(self) -> bool:
        """Override in transport implementations that support native DTMF.

        Returns:
            True if the transport supports native DTMF, False otherwise.
        """
        return False

    async def _write_dtmf_native(self, frame: OutputDTMFFrame | OutputDTMFUrgentFrame):
        """Write a DTMF frame with the transport's native DTMF, through write_frame()."""
        if not await self.write_frame(frame):
            logger.warning(f"{self} supports native DTMF, but write_frame() didn't write {frame}")

    async def _write_dtmf_audio(self, frame: OutputDTMFFrame | OutputDTMFUrgentFrame):
        """Generate and send audio tones for DTMF.

        Args:
            frame: The DTMF frame to write.
        """
        if not frame.buttons:
            return
        for button in frame.buttons:
            dtmf_audio = await load_dtmf_audio(button, sample_rate=self._sample_rate)
            dtmf_audio_frame = OutputAudioRawFrame(
                audio=dtmf_audio, sample_rate=self._sample_rate, num_channels=1
            )
            await self._write_frame_or_override(dtmf_audio_frame)

    async def send_audio(self, frame: OutputAudioRawFrame):
        """Send an audio frame downstream.

        Args:
            frame: The audio frame to send.
        """
        await self.queue_frame(frame, FrameDirection.DOWNSTREAM)

    async def send_image(self, frame: OutputImageRawFrame | SpriteFrame):
        """Send an image frame downstream.

        Args:
            frame: The image frame to send.
        """
        await self.queue_frame(frame, FrameDirection.DOWNSTREAM)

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

        if isinstance(frame, StartFrame):
            # Push StartFrame before start(), because we want StartFrame to be
            # processed by every processor before any other frame is processed.
            await self.push_frame(frame, direction)
            await self.start(frame)
        elif isinstance(frame, EndFrame):
            await self.stop(frame)
            # Keep pushing EndFrame down so all the pipeline stops nicely.
            await self.push_frame(frame, direction)
        elif isinstance(frame, CancelFrame):
            await self.cancel(frame)
            await self.push_frame(frame, direction)
        elif isinstance(frame, InterruptionFrame):
            await self.push_frame(frame, direction)
            await self._handle_frame(frame)
        elif isinstance(frame, OutputFrame) and isinstance(frame, SystemFrame):
            # Written from either direction, so a processor after the transport
            # can reach it by pushing one upstream. It goes no further.
            await self._handle_frame(frame)
        elif isinstance(frame, InputFrame):
            await self.push_frame(frame, direction)
        elif direction == FrameDirection.UPSTREAM:
            await self.push_frame(frame, direction)
            await self._handle_upstream_frame(frame)
        elif isinstance(frame, (SystemFrame, HeartbeatFrame)):
            # Heartbeats track processor progress independently of audio playout.
            await self.push_frame(frame, direction)
            await self._handle_frame(frame)
        else:
            await self._handle_frame(frame)

    async def _handle_frame(self, frame: Frame):
        """Handle frames by routing them to appropriate media senders."""
        sender = self._media_sender(frame)
        if not sender:
            return

        if isinstance(frame, InterruptionFrame):
            await sender.handle_interruptions(frame)
        elif isinstance(frame, (SystemFrame, HeartbeatFrame)):
            await sender.handle_immediate_frame(frame)
        elif isinstance(frame, OutputAudioRawFrame):
            await sender.handle_audio_frame(frame)
        elif isinstance(frame, (OutputImageRawFrame, SpriteFrame)):
            await sender.handle_image_frame(frame)
            if isinstance(frame, AssistantImageRawFrame):
                # This will push it further, to be handled by the assistant
                # aggregator, say
                await sender.handle_sync_frame(frame)
        elif isinstance(frame, TTSStoppedFrame):
            await sender.handle_tts_stopped(frame)
        elif frame.pts:
            await sender.handle_timed_frame(frame)
        else:
            await sender.handle_sync_frame(frame)

    async def _handle_upstream_frame(self, frame: Frame):
        """Write a frame from upstream right away, ahead of anything queued.

        Output frames and the transport's own mixer, filter and volume control
        frames are not written. An output frame is written in its place among
        the frames going downstream, and an upstream frame has no such place.
        """
        if isinstance(
            frame,
            (OutputFrame, MixerControlFrame, FilterControlFrame, VolumeFrame, VolumeGainFrame),
        ):
            return

        sender = self._media_sender(frame)
        if not sender:
            return

        await sender.handle_immediate_frame(frame)

    def _media_sender(self, frame: Frame) -> "BaseOutputTransport.MediaSender | None":
        """Return the media sender for the frame's destination, if it has one."""
        sender = self._media_senders.get(frame.transport_destination)
        if not sender:
            logger.warning(
                f"{self} destination [{frame.transport_destination}] not registered for frame {frame}"
            )
        return sender

    #
    # Media Sender
    #

    class MediaSender:
        """Handles media streaming for a specific destination.

        Manages audio and video output processing including buffering, timing,
        mixing, and frame delivery for a single output destination.
        """

        def __init__(
            self,
            transport: "BaseOutputTransport",
            *,
            destination: str | None,
            sample_rate: int,
            audio_chunk_size: int,
            params: TransportParams,
        ):
            """Initialize the media sender.

            Args:
                transport: The parent transport instance.
                destination: The destination identifier for this sender.
                sample_rate: The audio sample rate in Hz.
                audio_chunk_size: The size of audio chunks in bytes.
                params: Transport configuration parameters.
            """
            self._transport = transport
            self._destination = destination
            self._sample_rate = sample_rate
            self._audio_chunk_size = audio_chunk_size
            self._params = params

            # This is to resize images. We only need to resize one image at a time.
            self._executor = ThreadPoolExecutor(max_workers=1)

            # Incoming audio waiting to be cut into chunks, as runs of audio that
            # came from frames with the same ``interruptible`` flag, so a chunk
            # keeps the flag of the audio it holds, along with the type and
            # channel count of the frames it was built from (so a flushed
            # partial chunk can be reconstructed as the same kind of frame).
            self._audio_runs: deque[tuple[bytearray, bool]] = deque()
            self._audio_buffer_cls: type[OutputAudioRawFrame] = OutputAudioRawFrame
            self._audio_buffer_channels = params.audio_out_channels

            # Resamples incoming audio to the output sample rate, created when
            # audio first arrives at another rate. Its filter holds back the
            # last few milliseconds it was fed. That held audio can span a
            # change of the ``interruptible`` flag, so the bytes still to come
            # out from earlier runs are kept in order with their flag (None
            # once an interruption has dropped them); anything after them
            # belongs to the run being fed now.
            self._resampler: BaseAudioResampler | None = None
            self._resampler_fed = False
            self._resampler_uninterruptible = False
            self._resampler_runs: deque[list] = deque()

            # The user can provide a single mixer, to be used by the default
            # destination, or a destination/mixer mapping.
            self._mixer: BaseAudioMixer | None = None

            # The output filter belongs to the default destination, like a
            # single mixer.
            self._filter = None if destination else transport._audio_out_filter

            # The output volume (VolumeFrame) and the gain on it (VolumeGainFrame),
            # updated in order with the audio.
            self._volume = params.audio_out_volume
            self._volume_gain = 1.0

            # These are the images that we should send at our desired framerate.
            self._video_images = None

            # Indicates if the bot is currently speaking.
            self._bot_speaking = False
            # Indicates if TTS audio has been received since the last stop.
            self._tts_audio_received = False
            # Last time a BotSpeakingFrame was pushed.
            self._bot_speaking_frame_time = 0
            # How often a BotSpeakingFrame should be pushed (value should be
            # greater than the audio chunks to have any effect).
            self._bot_speaking_frame_period = 0.2
            # Last time the bot actually spoke.
            self._bot_speech_last_time = 0

            self._audio_task: asyncio.Task | None = None
            self._video_task: asyncio.Task | None = None
            self._clock_task: asyncio.Task | None = None

            # Timed frames as (timestamp, counter, frame), ordered by presentation
            # time. It outlives the clock task so an interruption can keep its
            # uninterruptible frames.
            self._clock_queue = FramePriorityQueue(frame_getter=lambda item: item[2])
            # The frame the clock task is waiting to push.
            self._clock_frame: Frame | None = None

            # If timestamps are equal, use this count to preserve the insertion order
            self._clock_queue_counter = itertools.count()

        @property
        def sample_rate(self) -> int:
            """Get the audio sample rate.

            Returns:
                The sample rate in Hz.
            """
            return self._sample_rate

        @property
        def audio_chunk_size(self) -> int:
            """Get the audio chunk size.

            Returns:
                The size of audio chunks in bytes.
            """
            return self._audio_chunk_size

        async def start(self, frame: StartFrame):
            """Start the media sender and initialize components.

            Args:
                frame: The start frame containing initialization parameters.
            """
            self._clear_audio_buffer()

            # Create all tasks.
            self._create_video_task()
            self._create_clock_task()
            self._create_audio_task()

            # Check if we have an audio mixer for our destination.
            if self._params.audio_out_mixer:
                if isinstance(self._params.audio_out_mixer, Mapping):
                    self._mixer = self._params.audio_out_mixer.get(self._destination, None)
                elif not self._destination:
                    # Only use the default mixer if we are the default destination.
                    self._mixer = self._params.audio_out_mixer

            # Start audio mixer.
            if self._mixer:
                await self._mixer.start(self._sample_rate)

        async def stop(self, frame: EndFrame):
            """Stop the media sender and cleanup resources.

            Args:
                frame: The end frame signaling sender shutdown.
            """
            # Let the sink tasks process the queue until they reach this EndFrame.
            await self._clock_queue.put((float("inf"), next(self._clock_queue_counter), frame))
            await self._audio_queue.put(frame)

            # At this point we have enqueued an EndFrame and we need to wait for
            # that EndFrame to be processed by the audio and clock tasks. We
            # also need to wait for these tasks before cancelling the video task
            # because it might be still rendering.
            if self._audio_task:
                await self._audio_task
            if self._clock_task:
                await self._clock_task

            # Stop audio mixer.
            if self._mixer:
                await self._mixer.stop()

            # We can now cancel the video task.
            await self._cancel_video_task()

        async def cancel(self, frame: CancelFrame):
            """Cancel the media sender and stop all processing.

            Args:
                frame: The cancel frame signaling immediate cancellation.
            """
            await self.cleanup()

        async def cleanup(self):
            """Release media sender resources at teardown."""
            try:
                # Since we are cancelling everything it doesn't matter what task we cancel first.
                await self._cancel_audio_task()
                await self._cancel_clock_task()
                await self._cancel_video_task()

                # Stop audio mixer so it doesn't keep generating frames after cancellation.
                if self._mixer:
                    await self._mixer.stop()
            finally:
                self._executor.shutdown(wait=False)

        async def handle_interruptions(self, _: InterruptionFrame):
            """Handle interruption events by restarting tasks and clearing buffers.

            Args:
                _: The start interruption frame (unused).
            """
            # Keep the audio task running but drain all interruptible frames, so
            # the frame being written and the pending uninterruptible ones are
            # still delivered. With a mixer, cancelling the task would also stop
            # mixer-only output during the restart, causing an audible gap in
            # the background audio (made worse by telephony serializers that
            # clear the playout buffer on interruptions).
            self._audio_queue.reset()
            # The same goes for the audio still waiting to fill a chunk, and
            # for the end of interruptible audio still inside the resampler.
            self._audio_runs = deque((audio, flag) for audio, flag in self._audio_runs if flag)
            await self._drop_interruptible_resampler_audio()

            # Likewise, keep the clock task running but drain its interruptible
            # frames, and cancel it if it's waiting to push one.
            self._clock_queue.reset()
            if self._clock_frame and self._clock_frame.interruptible:
                await self._cancel_clock_task()

            await self._cancel_video_task()

            # Create tasks.
            self._create_video_task()
            self._create_clock_task()

            # Let's send a bot stopped speaking if we have to. The bot keeps
            # speaking while there's uninterruptible audio still to play (after
            # the reset, everything left in the queue, the buffer and the
            # resampler is uninterruptible). Audio held in the resampler only
            # plays at the TTSStoppedFrame ending its run, which only TTS audio
            # gets, and which comes for uninterruptible TTS audio.
            tts_audio_held = self._resampler_fed and issubclass(
                self._audio_buffer_cls, TTSAudioRawFrame
            )
            if not (
                self._audio_runs
                or tts_audio_held
                or self._audio_queue.has_frame(OutputAudioRawFrame)
            ):
                await self._bot_stopped_speaking()

        async def handle_immediate_frame(self, frame: Frame):
            """Write a frame right away, ahead of anything queued.

            Args:
                frame: The frame to write.
            """
            await self._write_frame(frame)

        async def handle_audio_frame(self, frame: OutputAudioRawFrame):
            """Handle incoming audio frames by buffering and chunking.

            Args:
                frame: The output audio frame to handle.
            """
            if not self._params.audio_out_enabled:
                return

            uninterruptible = not frame.interruptible

            cls = type(frame)
            self._audio_buffer_cls = cls
            self._audio_buffer_channels = frame.num_channels
            # We might need to resample if incoming audio doesn't match the
            # transport sample rate.
            if frame.sample_rate != self._sample_rate:
                await self._resample(frame, uninterruptible=uninterruptible)
            else:
                self._buffer_audio(frame.audio, uninterruptible=uninterruptible)
            while self._buffered_audio_bytes >= self._audio_chunk_size:
                audio, uninterruptible = self._take_audio_chunk()
                chunk = cls(audio, sample_rate=self._sample_rate, num_channels=frame.num_channels)
                chunk.transport_destination = self._destination
                chunk.interruptible = not uninterruptible
                await self._audio_queue.put(chunk)

        async def handle_image_frame(self, frame: OutputImageRawFrame | SpriteFrame):
            """Handle incoming image frames for video output.

            Args:
                frame: The output image or sprite frame to handle.
            """
            if not self._params.video_out_enabled:
                return

            if isinstance(frame, OutputImageRawFrame) and frame.sync_with_audio:
                # Route through the audio queue so the image is only
                # displayed after all preceding audio has been sent.
                await self._audio_queue.put(frame)
            elif self._params.video_out_is_live and isinstance(frame, OutputImageRawFrame):
                await self._video_queue.put(frame)
            elif isinstance(frame, OutputImageRawFrame):
                await self._set_video_image(frame)
            else:
                await self._set_video_images(frame.images)

        async def handle_timed_frame(self, frame: Frame):
            """Handle frames with presentation timestamps.

            Args:
                frame: The frame with timing information to handle.
            """
            await self._clock_queue.put((frame.pts, next(self._clock_queue_counter), frame))

        async def handle_sync_frame(self, frame: Frame):
            """Handle frames that need synchronized processing.

            Args:
                frame: The frame to handle synchronously.
            """
            await self._audio_queue.put(frame)

        async def handle_tts_stopped(self, frame: TTSStoppedFrame):
            """Queue a TTSStoppedFrame, flushing any trailing buffered audio first.

            `handle_audio_frame` only queues complete `audio_chunk_size` chunks,
            so up to one chunk's worth of trailing audio can still be sitting in
            `_audio_runs`. Queue it now (padded to a full chunk with silence)
            so it plays before the stop frame is handled, instead of being
            discarded when the buffer is cleared in `_bot_stopped_speaking`.

            Args:
                frame: The TTS stopped frame to queue.
            """
            await self._enqueue_flushed_audio_buffer()
            await self._audio_queue.put(frame)

        #
        # Audio handling
        #

        def _create_audio_task(self):
            """Create the audio processing task."""
            if not self._audio_task:
                self._audio_queue = FrameQueue()
                self._audio_task = self._transport.create_task(self._audio_task_handler())

        async def _cancel_audio_task(self):
            """Cancel and cleanup the audio processing task."""
            if self._audio_task:
                await self._transport.cancel_task(self._audio_task)
                self._audio_task = None

        async def _bot_started_speaking(self):
            """Handle bot started speaking event."""
            if self._bot_speaking:
                return

            self._bot_speaking = True

            logger.debug(
                f"Bot{f' [{self._destination}]' if self._destination else ''} started speaking"
            )

            await self._write_and_broadcast(BotStartedSpeakingFrame)

        async def _enqueue_flushed_audio_buffer(self):
            """Queue every bit of audio still held back at the end of a speech run.

            That means both what the resampler is holding in its filter and
            what is left in `_audio_runs`, padded with silence to a full
            chunk. The audio goes out as frames of the same type (e.g.
            `TTSAudioRawFrame`) as the audio it was buffered from, on
            `_audio_queue`, so it takes the normal playback path (write, error
            handling, bot speaking tracking) like any other chunk, in order
            relative to whatever is queued after it (e.g. a TTSStoppedFrame).
            """
            # The resampler holds the tail of the audio it was fed, which
            # belongs at the end of this speech run.
            await self._buffer_resampler_tail()
            await self._enqueue_buffered_audio()

        async def _enqueue_buffered_audio(self):
            """Queue all of `_audio_runs`, padding the last chunk with silence."""
            # The buffer can hold more than a chunk, so send whole chunks
            # first and pad only what's left over.
            while self._buffered_audio_bytes >= self._audio_chunk_size:
                audio, uninterruptible = self._take_audio_chunk()
                await self._enqueue_audio_chunk(audio, uninterruptible)

            if self._audio_runs:
                audio, uninterruptible = self._take_audio_chunk()
                padding = bytes(self._audio_chunk_size - len(audio))
                await self._enqueue_audio_chunk(audio + padding, uninterruptible)

        async def _resample(self, frame: OutputAudioRawFrame, *, uninterruptible: bool):
            """Resample the frame's audio to the output sample rate into the buffer.

            The resampler keeps running when the ``interruptible`` flag
            changes, since ending its stream there would break up continuous
            audio. What it still holds of the earlier run comes out first,
            with that run's flag.
            """
            if not self._resampler:
                destination = f" [{self._destination}]" if self._destination else ""
                logger.debug(
                    f"{self._transport}{destination}: resampling output audio from "
                    f"{frame.sample_rate} Hz to {self._sample_rate} Hz"
                )
                self._resampler = create_stream_resampler()
            if self._resampler_fed and uninterruptible != self._resampler_uninterruptible:
                sample_bytes = 2 * frame.num_channels
                held = round(self._resampler.delay * self._sample_rate) * sample_bytes
                held -= sum(size for size, _ in self._resampler_runs)
                if held > 0:
                    self._resampler_runs.append([held, self._resampler_uninterruptible])
            self._resampler_fed = True
            self._resampler_uninterruptible = uninterruptible
            audio = await self._resampler.resample(
                frame.audio, frame.sample_rate, self._sample_rate
            )
            self._buffer_resampled(audio, uninterruptible=uninterruptible)

        def _buffer_resampled(self, audio: bytes, *, uninterruptible: bool | None):
            """Buffer resampler output, each part with the flag of the run it came from.

            Args:
                audio: The resampler output.
                uninterruptible: The flag of the run being fed, or None to drop
                    what comes from it.
            """
            while audio and self._resampler_runs:
                run = self._resampler_runs[0]
                size = min(run[0], len(audio))
                if run[1] is not None:
                    self._buffer_audio(audio[:size], uninterruptible=run[1])
                audio = audio[size:]
                run[0] -= size
                if not run[0]:
                    self._resampler_runs.popleft()
            if uninterruptible is not None:
                self._buffer_audio(audio, uninterruptible=uninterruptible)

        async def _buffer_resampler_tail(self):
            """Move the audio held in the resampler into the buffer, ending its stream."""
            if not self._resampler or not self._resampler_fed:
                return
            tail = await self._resampler.flush()
            self._buffer_resampled(tail, uninterruptible=self._resampler_uninterruptible)
            self._end_resampler_stream()

        async def _drop_interruptible_resampler_audio(self):
            """Drop the interruptible audio held in the resampler, keeping the rest.

            While uninterruptible audio is being fed, its stream keeps running
            and only the interruptible runs held before it are dropped.
            Otherwise the stream ends here, and the uninterruptible audio fed
            before the interrupted audio is over. If any of it is still to
            play, what the resampler holds of it is queued after it now.
            If not, those last few milliseconds are dropped, since nothing else
            would play them and they would keep the bot speaking.
            """
            if not self._resampler or not self._resampler_fed:
                return
            for run in self._resampler_runs:
                if run[1] is False:
                    run[1] = None
            if self._resampler_uninterruptible:
                return
            tail = await self._resampler.flush()
            if self._audio_runs or self._audio_queue.has_frame(OutputAudioRawFrame):
                self._buffer_resampled(tail, uninterruptible=None)
                await self._enqueue_buffered_audio()
            self._end_resampler_stream()

        async def _reset_resampler(self):
            """Discard the audio held in the resampler."""
            if self._resampler:
                await self._resampler.reset()
            self._end_resampler_stream()

        def _end_resampler_stream(self):
            self._resampler_fed = False
            self._resampler_runs.clear()

        @property
        def _buffered_audio_bytes(self) -> int:
            return sum(len(audio) for audio, _ in self._audio_runs)

        def _buffer_audio(self, audio: bytes, *, uninterruptible: bool):
            """Add output-rate audio to the buffer, noting whether it came from uninterruptible frames."""
            if not audio:
                return
            if self._audio_runs and self._audio_runs[-1][1] == uninterruptible:
                self._audio_runs[-1][0].extend(audio)
            else:
                self._audio_runs.append((bytearray(audio), uninterruptible))

        def _take_audio_chunk(self) -> tuple[bytes, bool]:
            """Cut up to a chunk from the front of the buffer, and whether any of it is uninterruptible."""
            chunk = bytearray()
            uninterruptible = False
            while len(chunk) < self._audio_chunk_size and self._audio_runs:
                audio, run_uninterruptible = self._audio_runs[0]
                uninterruptible = uninterruptible or run_uninterruptible
                needed = self._audio_chunk_size - len(chunk)
                if len(audio) <= needed:
                    chunk.extend(audio)
                    self._audio_runs.popleft()
                else:
                    chunk.extend(audio[:needed])
                    del audio[:needed]
            return bytes(chunk), uninterruptible

        def _clear_audio_buffer(self):
            self._audio_runs.clear()

        async def _enqueue_audio_chunk(self, audio: bytes, uninterruptible: bool):
            """Queue one full chunk of output-rate audio for playback."""
            frame = self._audio_buffer_cls(
                audio,
                sample_rate=self._sample_rate,
                num_channels=self._audio_buffer_channels,
            )
            frame.transport_destination = self._destination
            frame.interruptible = not uninterruptible
            await self._audio_queue.put(frame)

        async def _bot_stopped_speaking(self):
            """Handle bot stopped speaking event."""
            if not self._bot_speaking:
                return

            self._bot_speaking = False
            self._tts_audio_received = False

            # Any remaining leftover here (e.g. from an interruption) is
            # discarded rather than flushed, since it's no longer wanted. The
            # same goes for the audio still inside the resampler, which would
            # otherwise be prepended to whatever the bot says next.
            self._clear_audio_buffer()
            await self._reset_resampler()

            logger.debug(
                f"Bot{f' [{self._destination}]' if self._destination else ''} stopped speaking"
            )

            await self._write_and_broadcast(BotStoppedSpeakingFrame)

        async def _bot_currently_speaking(self):
            """Handle bot speaking event."""
            await self._bot_started_speaking()

            diff_time = time.time() - self._bot_speaking_frame_time
            if diff_time >= self._bot_speaking_frame_period:
                await self._write_and_broadcast(BotSpeakingFrame)
                self._bot_speaking_frame_time = time.time()

            self._bot_speech_last_time = time.time()

        async def _write_and_broadcast(self, frame_cls: type[Frame]):
            """Write a frame for this destination and push it upstream and downstream."""
            downstream_frame = frame_cls()
            downstream_frame.transport_destination = self._destination
            upstream_frame = frame_cls()
            upstream_frame.transport_destination = self._destination
            upstream_frame.broadcast_sibling_id = downstream_frame.id
            downstream_frame.broadcast_sibling_id = upstream_frame.id

            await self._write_frame(downstream_frame)
            await self._transport.push_frame(downstream_frame)
            await self._transport.push_frame(upstream_frame, FrameDirection.UPSTREAM)

        async def _maybe_bot_currently_speaking(self, frame: SpeechOutputAudioRawFrame):
            if not is_silence(frame.audio):
                await self._bot_currently_speaking()
            else:
                silence_duration = time.time() - self._bot_speech_last_time
                if silence_duration > BOT_VAD_STOP_SECS:
                    await self._bot_stopped_speaking()

        async def _handle_bot_speech(self, frame: Frame):
            # TTS case.
            if isinstance(frame, TTSAudioRawFrame):
                # We will only trigger bot stopped speaking based on the TTSStoppedFrame,
                # if we have received audio from TTS
                self._tts_audio_received = True
                await self._bot_currently_speaking()
            # Speech stream case.
            elif isinstance(frame, SpeechOutputAudioRawFrame):
                await self._maybe_bot_currently_speaking(frame)

        async def _handle_frame(self, frame: Frame):
            """Handle various frame types with appropriate processing.

            Args:
                frame: The frame to handle.
            """
            if isinstance(frame, OutputAudioRawFrame):
                await self._handle_bot_speech(frame)
            elif isinstance(frame, OutputImageRawFrame):
                await self._set_video_image(frame)
            elif isinstance(frame, SpriteFrame):
                await self._set_video_images(frame.images)
            elif isinstance(frame, TTSStoppedFrame):
                await self._write_frame(frame)
                # We will only trigger bot stopped speaking based on the TTSStoppedFrame,
                # if we have received audio from TTS
                if self._tts_audio_received:
                    logger.debug("Bot stopped speaking based on TTSStoppedFrame")
                    await self._bot_stopped_speaking()
            elif isinstance(frame, FilterControlFrame):
                if self._filter:
                    await self._filter.process_frame(frame)
            elif isinstance(frame, MixerControlFrame):
                if self._mixer:
                    await self._mixer.process_frame(frame)
            elif isinstance(frame, VolumeFrame):
                self._volume = frame.volume
            elif isinstance(frame, VolumeGainFrame):
                self._volume_gain = frame.gain
            else:
                await self._write_frame(frame)

        async def _write_frame(self, frame: Frame) -> bool:
            """Write a frame to the transport, giving up if the write never returns.

            A client that stops reading is the common way to get there: the
            connection stays up and nothing fails, so the transport has neither
            an error to report nor state to check. That leaves how long the
            write takes as the only signal available.

            Args:
                frame: The frame to write.

            Returns:
                Whether the transport took the frame.
            """
            # Reporting the timeout below costs the transport its usability, so
            # a peer is only written off once however much is still queued.
            if not self._transport.is_usable:
                return False

            timeout = self._params.write_timeout_secs
            try:
                return await asyncio.wait_for(self._route_write(frame), timeout=timeout)
            except TimeoutError as e:
                await self._transport.push_error(
                    f"{self._transport} timed out after {timeout}s writing {frame.name} to the "
                    "transport; the peer has stopped reading",
                    exception=e,
                    force_treat_as_permanent=True,
                )
                return False

        async def _route_write(self, frame: Frame) -> bool:
            """Write a frame through DTMF handling, a deprecated override or write_frame()."""
            is_dtmf = isinstance(frame, (OutputDTMFFrame, OutputDTMFUrgentFrame))
            if is_dtmf and self._transport._overrides_write_dtmf:
                await self._transport.write_dtmf(frame)
                written = True
            elif is_dtmf:
                await self._transport._handle_dtmf_frame(frame)
                written = True
            else:
                written = await self._transport._write_frame_or_override(frame)
            return written

        async def _filter_audio(self, frame: Frame):
            """Run the output filter over a frame taken from the audio queue.

            Args:
                frame: The queued frame. Only audio frames are filtered.
            """
            if self._filter and isinstance(frame, OutputAudioRawFrame):
                try:
                    frame.audio = await self._filter.filter(frame.audio)
                except Exception as e:
                    # frame.audio was not reassigned, so the frame keeps its
                    # original audio. Audio the filter was still holding from
                    # earlier frames (less than one block) is lost.
                    self._filter = None
                    await self._transport._disable_audio_out_filter("Audio output filter failed", e)

        def _apply_volume(self, frame: Frame):
            """Scale an audio frame taken from the audio queue by the volume and its gain."""
            volume = self._volume * self._volume_gain
            if volume != 1.0 and isinstance(frame, OutputAudioRawFrame):
                frame.audio = scale_audio(frame.audio, volume)

        def _next_frame(self) -> AsyncGenerator[Frame, None]:
            """Generate the next frame for audio processing.

            Returns:
                An async generator yielding frames for processing.
            """

            async def without_mixer(vad_stop_secs: float) -> AsyncGenerator[Frame, None]:
                while True:
                    try:
                        frame = await asyncio.wait_for(
                            self._audio_queue.get(), timeout=vad_stop_secs
                        )
                        await self._filter_audio(frame)
                        self._apply_volume(frame)
                        yield frame
                        self._audio_queue.task_done()
                    except TimeoutError:
                        # Fallback: notify the bot stopped speaking upstream if necessary based on timeout.
                        await self._bot_stopped_speaking()

            async def with_mixer(vad_stop_secs: float) -> AsyncGenerator[Frame, None]:
                # Caller below only invokes this when `self._mixer` is set.
                mixer = self._mixer
                assert mixer is not None
                last_frame_time = 0
                silence = b"\x00" * self._audio_chunk_size
                while True:
                    try:
                        frame = self._audio_queue.get_nowait()
                        await self._filter_audio(frame)
                        self._apply_volume(frame)
                        if isinstance(frame, OutputAudioRawFrame):
                            frame.audio = await mixer.mix(frame.audio)
                            last_frame_time = time.time()
                        yield frame
                        self._audio_queue.task_done()
                    except asyncio.QueueEmpty:
                        # Fallback: notify the bot stopped speaking upstream if necessary based on timeout.
                        diff_time = time.time() - last_frame_time
                        if diff_time > vad_stop_secs:
                            await self._bot_stopped_speaking()
                        # Generate an audio frame with only the mixer's part.
                        frame = OutputAudioRawFrame(
                            audio=await mixer.mix(silence),
                            sample_rate=self._sample_rate,
                            num_channels=self._params.audio_out_channels,
                        )
                        yield frame
                        # Allow other asyncio tasks to execute by adding a small sleep
                        # Without this sleep, in task cancellation scenarios, this loop would
                        # continuously return without any delay, leading to 100% CPU utilization
                        # and preventing cancel/stop signals from being processed properly
                        await asyncio.sleep(0)

            if self._mixer:
                return with_mixer(BOT_VAD_STOP_FALLBACK_SECS)
            else:
                return without_mixer(BOT_VAD_STOP_FALLBACK_SECS)

        async def _send_silence(self, secs: int):
            if secs <= 0:
                return

            sample_width = 2
            silence = b"\x00" * self.sample_rate * sample_width * secs
            silence_frame = OutputAudioRawFrame(
                audio=silence, sample_rate=self.sample_rate, num_channels=1
            )
            await self._write_frame(silence_frame)

        async def _audio_task_handler(self):
            """Main audio processing task handler."""
            async for frame in self._next_frame():
                # No need to push EndFrame, it's pushed from process_frame().
                if isinstance(frame, EndFrame):
                    # Send some final silence so words don't cut out.
                    await self._send_silence(self._params.audio_out_end_silence_secs)
                    break

                # Skip frames with no audio data (e.g. filter is buffering).
                if isinstance(frame, OutputAudioRawFrame) and not frame.audio:
                    continue

                # Handle frame.
                await self._handle_frame(frame)

                # If we are not able to write to the transport we shouldn't
                # push downstream.
                push_downstream = True

                # Try to send audio to the transport.
                try:
                    if isinstance(frame, OutputAudioRawFrame):
                        push_downstream = await self._write_frame(frame)
                except Exception as e:
                    logger.error(f"{self} Error writing {frame} to transport: {e}")
                    push_downstream = False

                # If we were able to send to the transport, push the frame
                # downstream in case anyone else needs it.
                if push_downstream:
                    await self._transport.push_frame(frame)

        #
        # Video handling
        #

        def _create_video_task(self):
            """Create the video processing task if video output is enabled."""
            if not self._video_task and self._params.video_out_enabled:
                self._video_queue = asyncio.Queue()
                self._video_task = self._transport.create_task(self._video_task_handler())

        async def _cancel_video_task(self):
            """Cancel and cleanup the video processing task."""
            # Stop video output task.
            if self._video_task:
                await self._transport.cancel_task(self._video_task)
                self._video_task = None

        async def _set_video_image(self, image: OutputImageRawFrame):
            """Set a single video image for cycling output.

            Args:
                image: The image frame to cycle for video output.
            """
            self._video_images = itertools.cycle([image])

        async def _set_video_images(self, images: list[OutputImageRawFrame]):
            """Set multiple video images for cycling output.

            Args:
                images: The list of image frames to cycle for video output.
            """
            self._video_images = itertools.cycle(images)

        async def _video_task_handler(self):
            """Main video processing task handler."""
            self._video_start_time = None
            self._video_frame_index = 0
            self._video_frame_duration = 1 / self._params.video_out_framerate
            self._video_frame_reset = self._video_frame_duration * 5
            while True:
                if self._params.video_out_is_live:
                    await self._video_is_live_handler()
                elif self._video_images:
                    image = next(self._video_images)
                    await self._draw_image(image)
                    await asyncio.sleep(self._video_frame_duration)
                else:
                    await asyncio.sleep(self._video_frame_duration)

        async def _video_is_live_handler(self):
            """Handle live video streaming with frame timing."""
            image = await self._video_queue.get()

            # We get the start time as soon as we get the first image.
            if not self._video_start_time:
                self._video_start_time = time.time()
                self._video_frame_index = 0

            # Calculate how much time we need to wait before rendering next image.
            real_elapsed_time = time.time() - self._video_start_time
            real_render_time = self._video_frame_index * self._video_frame_duration
            delay_time = self._video_frame_duration + real_render_time - real_elapsed_time

            if abs(delay_time) > self._video_frame_reset:
                self._video_start_time = time.time()
                self._video_frame_index = 0
            else:
                # A late image is drawn right away but still takes its slot, so
                # the images after it keep to the frame rate.
                if delay_time > 0:
                    await asyncio.sleep(delay_time)
                self._video_frame_index += 1

            # Render image
            await self._draw_image(image)

            self._video_queue.task_done()

        async def _draw_image(self, frame: OutputImageRawFrame):
            """Draw/render an image frame with resizing if needed.

            Args:
                frame: The image frame to draw.
            """

            def resize_frame(frame: OutputImageRawFrame) -> OutputImageRawFrame:
                # Without a format we can't decode the bytes, so leave the
                # frame as-is and let the transport pass it through unchanged.
                if frame.format is None:
                    return frame

                desired_size = (self._params.video_out_width, self._params.video_out_height)

                # TODO: we should refactor in the future to support dynamic resolutions
                # which is kind of what happens in P2P connections.
                # We need to add support for that inside the DailyTransport
                if frame.size != desired_size:
                    image = Image.frombytes(frame.format, frame.size, frame.image)
                    resized_image = image.resize(desired_size)
                    # logger.warning(f"{frame} does not have the expected size {desired_size}, resizing")
                    frame = OutputImageRawFrame(
                        resized_image.tobytes(), resized_image.size, resized_image.mode
                    )

                return frame

            frame = await self._transport.get_event_loop().run_in_executor(
                self._executor, resize_frame, frame
            )
            await self._write_frame(frame)

        #
        # Clock handling
        #

        def _create_clock_task(self):
            """Create the clock/timing processing task."""
            if not self._clock_task:
                self._clock_task = self._transport.create_task(self._clock_task_handler())

        async def _cancel_clock_task(self):
            """Cancel and cleanup the clock processing task."""
            if self._clock_task:
                await self._transport.cancel_task(self._clock_task)
                self._clock_task = None
                self._clock_frame = None

        async def _clock_task_handler(self):
            """Main clock/timing task handler for timed frame delivery."""
            running = True
            while running:
                timestamp, _, frame = await self._clock_queue.get()

                # If we hit an EndFrame, we can finish right away.
                running = not isinstance(frame, EndFrame)

                # If we have a frame we check it's presentation timestamp. If it
                # has already passed we process it, otherwise we wait until it's
                # time to process it.
                if running:
                    self._clock_frame = frame

                    current_time = self._transport.get_clock().get_time()
                    if timestamp > current_time:
                        wait_time = nanoseconds_to_seconds(timestamp - current_time)
                        await asyncio.sleep(wait_time)

                    await self._write_frame(frame)
                    await self._transport.push_frame(frame)

                    self._clock_frame = None

                self._clock_queue.task_done()
