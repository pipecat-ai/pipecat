#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Audio buffer processor for managing and synchronizing audio streams.

This module provides an AudioBufferProcessor that handles buffering and synchronization
of audio from both user input and bot output sources, with support for various audio
configurations and event-driven processing.
"""

from dataclasses import dataclass

from loguru import logger

from pipecat.audio.recording.base_recording_storage import BaseRecordingStorage
from pipecat.audio.utils import (
    create_stream_resampler,
    interleave_stereo_audio,
    mix_audio,
    mix_channels,
)
from pipecat.frames.frames import (
    AudioBufferStartRecordingFrame,
    AudioBufferStopRecordingFrame,
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    CancelFrame,
    EndFrame,
    Frame,
    InputAudioRawFrame,
    InterruptionFrame,
    OutputAudioRawFrame,
    StartFrame,
    UserMuteStartedFrame,
    UserStartedSpeakingFrame,
    UserStoppedSpeakingFrame,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor, FrameProcessorSetup
from pipecat.utils.deprecation import warn_deprecated
from pipecat.utils.errors import ErrorCategory

# How often audio is handed to storage when no buffer_size is given.
_STORAGE_BUFFER_SECS = 30

# A mid-call save hands over audio only up to this long before now, so frames
# that arrive late can still go in their place.
# Example: a processor before the recorder is busy for 800 ms, so the user's
# frames reach the recorder together at 5000 ms. They belong at 4200-5000 ms.
# That audio is still in the buffer, because the last save ended at 4000 ms.
_SAVE_DELAY_SECS = 1.0

# User audio that falls this far behind the clock starts a new segment at the
# clock: the frames stopped, they did not only arrive late.
# Example: the user mutes for 3 s and no frames arrive. The next frame is 3 s
# behind, so it starts a new segment at the clock, and the 3 s stay as silence.
# A frame that is 100 ms late because of network jitter stays in the segment.
# The value is larger than the jitter that transports deliver and smaller
# than a mute.
_USER_GAP_SECS = 0.5

# User audio ahead of the clock was said earlier and arrived late, so its
# segment moves back to older time. It moves only for this long after the
# segment starts. After that it stays in place.
# Example: a processor before the recorder is busy for 800 ms, so the user's
# frames arrive together. The first frame goes at the clock and the rest go
# after it, 780 ms ahead of the clock. The segment is new, so it moves back
# 780 ms, into the time when the user said that audio. In a segment that is
# 1 minute old, audio ahead of the clock means that the user's clock runs
# fast. Moving that segment would move audio that is already in place.
_USER_MOVE_WINDOW_SECS = 1.0

# Ignore a user segment running ahead of the clock by less than this.
# Example: a frame arrives 1 ms early because of jitter. Moving the segment
# 1 ms back would move audio only because of jitter.
_USER_MOVE_MIN_SECS = 0.002

# A bot frame that arrives within one frame length plus this after the
# scheduled bot audio ends continues it. A later frame starts a new segment at
# the clock.
# Example: a websocket transport sends each 40 ms frame to the client, waits
# 40 ms, and then pushes the frame on, so the client holds one frame more than
# the recorder has seen. When the event loop wakes the transport 35 ms late,
# the client still plays without a gap, and the late frame continues the
# reply. The first frame of the next reply arrives 2 s after the last reply
# ended, so it goes at the clock.
_BOT_JOIN_SECS = 0.03

# A bot frame placed no more than this after its arrival time wasn't queued
# ahead in the transport. A transport that pushes audio after playing it has played it, so
# an interruption doesn't remove it.
# Example: a transport plays a 20 ms frame and then pushes it at 1000 ms. The
# frame goes at 1000-1020 ms. An interruption at 1005 ms removes the bot audio
# after the clock, but this frame stays, because the caller heard it. A
# transport that pushes frames ahead places the frame at 1040 ms or later, so
# the interruption removes it. The value is less than one frame.
_BOT_ON_ARRIVAL_SECS = 0.01

# Events superseded by on_user_turn_audio and on_bot_turn_audio.
_DEPRECATED_TURN_AUDIO_EVENTS = {
    "on_user_turn_audio_data": "on_user_turn_audio",
    "on_bot_turn_audio_data": "on_bot_turn_audio",
}


@dataclass
class TurnAudioData:
    """One speaker's audio for one conversation turn.

    Parameters:
        turn_number: The turn this audio belongs to.
        audio: Everything the speaker said during the turn, as raw PCM, with
            the pauses between their runs of speech left out.
        sample_rate: Sample rate of the audio in Hz.
        num_channels: Number of channels in the audio.
    """

    turn_number: int
    audio: bytes
    sample_rate: int
    num_channels: int


class AudioBufferProcessor(FrameProcessor):
    """Processes and buffers audio frames from both input (user) and output (bot) sources.

    This processor manages audio buffering and synchronization, providing both merged and
    track-specific audio access through event handlers. It supports various audio configurations
    including sample rate conversion and mono/stereo output.

    Events:

    - on_audio_data: Triggered when buffer_size is reached, providing merged audio
    - on_track_audio_data: Triggered when buffer_size is reached, providing separate tracks
    - on_user_turn_audio: Triggered when a turn ends, providing a :class:`TurnAudioData` with
      everything the user said during it
    - on_bot_turn_audio: Triggered when a turn ends, providing a :class:`TurnAudioData` with
      everything the bot said during it
    - on_recording_started: Triggered when recording starts (state transitions to active)
    - on_recording_stopped: Triggered after recording stops and the final audio has been
      emitted
    - on_recording_stored: Triggered once a recording is stored, with where it was stored.
      Only with ``storage``
    - on_user_turn_audio_data: Triggered when the user stops speaking, providing that run of
      speech

      .. deprecated:: 1.8.0
          Use ``on_user_turn_audio`` instead. Will be removed in 2.0.0.

    - on_bot_turn_audio_data: Triggered when the bot stops speaking, providing that run of
      speech

      .. deprecated:: 1.8.0
          Use ``on_bot_turn_audio`` instead. Will be removed in 2.0.0.

    Storage:

    Given a ``storage``, such as
    :class:`~pipecat.audio.recording.s3.S3RecordingStorage`, the processor
    stores each recording while the call runs: from when recording starts
    until it stops, including when the pipeline ends or is cancelled. Audio
    is handed to the storage every ``buffer_size`` bytes, or every 30 seconds
    when ``buffer_size`` is 0, which is also when ``on_audio_data`` and
    ``on_track_audio_data`` fire. Uploads run in the background, so stopping
    doesn't wait for them, and ``on_recording_stored`` fires once each
    recording is stored. Cleanup waits up to the storage's
    ``cleanup_timeout_secs`` (60 by default) for the last one, then aborts
    it. If the storage fails, the recording is discarded and a non-fatal
    error is pushed upstream.

    Audio handling:

    - Mono output (num_channels=1): User and bot audio are mixed
    - Stereo output (num_channels=2): User audio on left, bot audio on right
    - Automatic resampling of incoming audio to match desired sample_rate
    - Audio is placed on the pipeline clock, where it was heard, with silence
      wherever a speaker had nothing to say

    Where audio goes: user audio is placed back to back, sample after sample,
    so frames that arrive a little early or late keep their place. When user
    audio falls well behind the clock (frames stopped, for example during a
    mute) it starts again at the clock. Bot audio is placed when the caller
    hears it: a transport can push frames before playing them, so each bot
    frame goes at the end of the bot audio already scheduled, or at the clock
    if that has run out. Bot audio that never played, because an interruption,
    a ``CancelFrame`` or :meth:`stop_recording` cut it off, is left out.

    The processor must come after ``transport.output()``, where bot audio
    leaves the pipeline.
    """

    # How the recorder places audio
    #
    # Why frame arrival time is not the right place:
    # - Bot frames can reach the recorder before they play. Some transports
    #   push frames ahead of playback, so a reply arrives faster than the
    #   caller hears it.
    # - User frames reach the recorder after they pass every processor before
    #   it (VAD, STT, aggregators, the LLM). A busy processor holds them, and
    #   they then arrive late and together.
    # - Frames arrive with small, uneven delays (jitter).
    # - Bot audio that an interruption cut off never played.
    # So the recorder places audio on the pipeline clock, where it was heard.
    #
    # Timeline:
    # - The pipeline clock is the timeline.
    # - A position is a sample index on the timeline, at the recording's rate.
    # - Each track is a buffer. The buffer holds the audio from _track_start on.
    #
    # Segments:
    # - A segment is a run of one speaker's frames that are written back to
    #   back, each frame directly after the frame before it.
    # - A segment starts at the clock. It ends when the speaker's frames stop.
    #   The next frame then starts a new segment at the clock.
    # - In a normal call, the transport sends user frames all the time, also
    #   during silence. So the user audio is one segment for the whole call.
    #   Each bot reply is one segment, with silence between replies.
    # - Back to back placement keeps frames in place when they arrive a
    #   little early or late (jitter).
    # - When a segment ends, the audio that the resampler still holds is
    #   written at its end. Without this, each segment loses its last few
    #   milliseconds.
    #
    # User audio:
    # 1. The first frame of a segment goes at the clock time minus the frame's
    #    length. Example: a 20 ms frame that arrives at 5000 ms goes at
    #    4980-5000 ms, because the user said it during the 20 ms before it
    #    arrived. It does not go over the previous segment.
    # 2. Each next frame goes directly after the frame before it.
    # 3. When the segment falls more than _USER_GAP_SECS behind the clock, it
    #    ends. The next frame starts a new segment.
    #    Edge case: the user's frames stop, for example when the input
    #    stalls, and the time without frames must stay in the recording.
    # 4. A UserMuteStartedFrame also ends the segment.
    #    Edge case: a mute with no frames. The audio after the mute goes at the
    #    clock, not directly after the audio before the mute.
    # 5. User audio cannot be ahead of the clock: nobody hears speech before
    #    it is said. So if the user segment runs ahead, its frames were said
    #    earlier and arrived late, and the segment moves back to older time.
    #    It moves only while it is new (_USER_MOVE_WINDOW_SECS), and not over
    #    the previous segment or over audio already handed over. Bot audio
    #    ahead of the clock is normal (frames queued to play later), so it
    #    never moves.
    #    Edge case: something before the recorder holds the user's frames, for
    #    example a busy processor, and they then arrive together. The first
    #    frame goes at the clock and the rest go after it, ahead of the clock.
    #    Moving the segment back puts the frames in the time when the user
    #    said them. The same rule moves the recording start earlier for audio
    #    said just before recording started.
    #
    # Bot audio:
    # 1. _bot_playout_end is the end of the bot audio scheduled so far.
    # 2. A bot frame goes at _bot_playout_end. If _bot_playout_end is more than one frame
    #    length plus _BOT_JOIN_SECS before the clock, the segment ends and the
    #    frame goes at the clock.
    #    Edge case: a transport that pushes frames before it plays them. The
    #    frames of a reply arrive faster than they play, and each one goes
    #    where the caller hears it, not where it arrived. Examples: the
    #    websocket transports send each frame to the client one chunk before
    #    they push it on. With audio_out_skip_pacing (Amazon Connect sets it)
    #    a whole reply can arrive seconds before it plays.
    # 3. An InterruptionFrame, a CancelFrame or stop_recording() removes the
    #    bot audio after the clock.
    #    Edge case: the transport drops that audio before it plays it, so the
    #    caller never heard it.
    #
    # Saves:
    # 1. During the call, each save hands over buffer_size bytes per track.
    # 2. Each save ends _SAVE_DELAY_SECS before the clock.
    #    Edge case: user frames that a busy processor held can still go in
    #    their place before that audio is handed over.
    # 3. Both tracks are cut at the same position. Silence fills a track where
    #    no audio was placed, so the two tracks of each save line up.
    # 4. When recording stops, the rest of the audio is handed over.

    def __init__(
        self,
        *,
        sample_rate: int | None = None,
        num_channels: int = 1,
        buffer_size: int = 0,
        enable_turn_audio: bool = False,
        auto_start_recording: bool = False,
        storage: BaseRecordingStorage | None = None,
        **kwargs,
    ):
        """Initialize the audio buffer processor.

        Args:
            sample_rate: Desired output sample rate. If None, uses source rate.
            num_channels: Number of channels (1 for mono, 2 for stereo). Defaults to 1.
            buffer_size: Bytes of audio per track to collect before triggering
                events during the call. Each of these chunks ends a second
                before the time it is handed over, so audio that arrives late
                can still be placed. 0 for no buffering, or 30 seconds of audio
                when ``storage`` is set.
            enable_turn_audio: Whether turn audio event handlers should be triggered.
            auto_start_recording: Whether to start recording automatically when
                the pipeline starts, without requiring a call to
                :meth:`start_recording` or an ``AudioBufferStartRecordingFrame``.
            storage: Where to store each recording while the call runs.
            **kwargs: Additional arguments passed to parent class.
        """
        super().__init__(**kwargs)
        self._init_sample_rate = sample_rate
        self._sample_rate = 0
        self._audio_buffer_size_1s = 0
        self._num_channels = num_channels
        self._buffer_size = buffer_size
        self._enable_turn_audio = enable_turn_audio
        self._auto_start_recording = auto_start_recording
        self._storage = storage
        if storage:
            storage.add_event_handler("on_recording_stored", self._on_recording_stored)
            storage.add_event_handler("on_recording_error", self._on_recording_error)

        # Positions below are sample indexes on the pipeline clock, at the
        # recording's rate: position p is p / sample_rate seconds after the
        # clock started.
        #
        # Both tracks hold the audio not yet handed over, at 16-bit mono.
        self._user_audio_buffer = bytearray()
        self._bot_audio_buffer = bytearray()
        # Position of the first byte of _user_audio_buffer and
        # _bot_audio_buffer; both start here. Audio placed before it has been
        # handed over already, so it is cut off.
        self._track_start = 0

        # A user segment is a run of user frames written back to back.
        # Position where the next user frame goes: the end of the segment.
        self._user_segment_end: int | None = None
        # Position where the segment in progress starts.
        self._user_segment_start = 0
        # Clock position when the segment in progress started, to tell how
        # long it may still move back.
        self._user_segment_started_at = 0
        # End of the segment before this one. The segment in progress never
        # moves back over it.
        self._user_previous_end: int | None = None
        # Whether a segment is in progress, so the next frame continues it and
        # its resampler tail is written when it ends.
        self._user_segment_open = False
        # Whether any audio has been handed over. After that, the recording
        # can't start earlier.
        self._saved = False

        # Position where the last bot frame ends: the clock time when the bot
        # audio queued so far finishes playing. For a paced transport it is
        # about now. For a transport that pushes frames ahead, it is in the
        # future. Between replies it stays at the end of the last reply and
        # falls into the past. The next bot frame goes here, or at the clock if
        # this has passed. It is tracked while not recording too, so frames
        # that come after audio already queued when recording starts go after
        # that audio.
        self._bot_playout_end: int | None = None
        # Whether a bot segment is in progress in the bot track, so its
        # resampler tail is written when it ends.
        self._bot_segment_open = False
        # Length of the last bot frame, which sets how late the next frame can
        # arrive and still continue the segment.
        self._bot_last_frame_samples = 0
        # Whether the last bot frame was placed at the time it arrived or
        # earlier. A transport that pushes audio after playing it has played
        # such a frame, so it stays when unplayed audio is dropped.
        self._bot_last_frame_on_arrival = False

        self._user_speaking = False
        self._bot_speaking = False
        # Audio for the run of speech in progress, folded into the turn buffer
        # once the speaker stops.
        self._user_turn_audio_buffer = bytearray()
        self._bot_turn_audio_buffer = bytearray()
        # Everything each speaker has said so far in the current turn.
        self._user_turn_audio = bytearray()
        self._bot_turn_audio = bytearray()
        self._turn_tracker_attached = False

        self._recording = False

        self._input_resampler = create_stream_resampler()
        self._output_resampler = create_stream_resampler()

        self._register_event_handler("on_audio_data")
        self._register_event_handler("on_track_audio_data")
        self._register_event_handler("on_user_turn_audio_data")
        self._register_event_handler("on_bot_turn_audio_data")
        self._register_event_handler("on_user_turn_audio")
        self._register_event_handler("on_bot_turn_audio")
        self._register_event_handler("on_recording_started")
        self._register_event_handler("on_recording_stopped")
        self._register_event_handler("on_recording_stored")

    def add_event_handler(self, event_name: str, handler):
        """Add an event handler for the specified event.

        Args:
            event_name: The name of the event to handle.
            handler: The function to call when the event occurs.
        """
        replacement = _DEPRECATED_TURN_AUDIO_EVENTS.get(event_name)
        if replacement:
            warn_deprecated(
                f"`{event_name}` is deprecated since 1.8.0 and will be removed in 2.0.0. "
                f"Use `{replacement}` instead.",
                stacklevel=2,
            )
        super().add_event_handler(event_name, handler)

    @property
    def sample_rate(self) -> int:
        """Current sample rate of the audio processor.

        Returns:
            The sample rate in Hz.
        """
        return self._sample_rate

    @property
    def num_channels(self) -> int:
        """Number of channels in the audio output.

        Returns:
            Number of channels (1 for mono, 2 for stereo).
        """
        return self._num_channels

    def has_audio(self) -> bool:
        """Check if either user or bot audio buffers contain data.

        Returns:
            True if either buffer contains audio data.
        """
        return self._buffer_has_audio(self._user_audio_buffer) or self._buffer_has_audio(
            self._bot_audio_buffer
        )

    def merge_audio_buffers(self) -> bytes:
        """Merge user and bot audio buffers into a single audio stream.

        For mono output, audio is mixed. For stereo output, user audio is placed
        on the left channel and bot audio on the right channel.

        Returns:
            Mixed audio data as bytes.
        """
        if self._num_channels == 1:
            return mix_audio(bytes(self._user_audio_buffer), bytes(self._bot_audio_buffer))
        elif self._num_channels == 2:
            return interleave_stereo_audio(
                bytes(self._user_audio_buffer), bytes(self._bot_audio_buffer)
            )
        else:
            return b""

    async def setup(self, setup: FrameProcessorSetup):
        """Set up the processor.

        Args:
            setup: Configuration object containing setup parameters.
        """
        await super().setup(setup)
        self._sample_rate = self._init_sample_rate or setup.audio_out_sample_rate
        self._audio_buffer_size_1s = self._sample_rate * 2
        if self._storage and self._buffer_size == 0:
            # Without a buffer size, audio is emitted only when recording
            # stops, so storage would receive the whole call at once.
            self._buffer_size = self._audio_buffer_size_1s * _STORAGE_BUFFER_SECS
        if self._storage:
            await self._storage.setup(setup.task_manager)

    async def start_recording(self):
        """Start recording audio from both user and bot.

        Initializes recording state, resets audio buffers and triggers the
        ``on_recording_started`` event. Does nothing when recording is already
        active.
        """
        if self._recording:
            return
        self._recording = True
        self._reset_recording()
        self._track_start = self._now_sample()
        self._user_segment_end = None
        self._user_previous_end = None
        self._user_segment_open = False
        self._saved = False
        self._bot_segment_open = False
        await self._input_resampler.reset()
        await self._output_resampler.reset()
        if self._storage:
            await self._storage.start_recording(self._sample_rate, self._num_channels)
        await self._call_event_handler("on_recording_started")

    async def stop_recording(self):
        """Stop recording and trigger final audio data handlers.

        Calls audio handlers with any remaining buffered audio before stopping,
        then triggers the ``on_recording_stopped`` event. Does nothing when
        recording is not active.

        Stops at once, so bot audio still queued in the pipeline or in the
        transport isn't recorded. To stop after queued audio has played, push
        an ``AudioBufferStopRecordingFrame`` instead.
        """
        await self._stop_recording(keep_queued_bot_audio=False)

    async def _stop_recording(self, *, keep_queued_bot_audio: bool):
        """Emit the rest of the recording and stop.

        Args:
            keep_queued_bot_audio: Whether to record bot audio that is scheduled
                but hasn't played yet.
        """
        if not self._recording:
            return
        if not keep_queued_bot_audio:
            await self._drop_unplayed_bot_audio()
        await self._end_user_segment()
        await self._end_bot_segment()
        end = max(self._track_start, self._user_segment_end or 0, self._bot_playout_end or 0)
        await self._emit_audio(end)
        self._reset_recording(clear_turn_audio=False)
        self._recording = False
        if self._storage:
            await self._storage.stop_recording()
        await self._call_event_handler("on_recording_stopped")

    async def cleanup(self):
        """Stop recording, wait for recordings still being stored, and clean up.

        Waits as long as the storage's ``cleanup_timeout_secs``.
        """
        await self.stop_recording()
        if self._storage:
            await self._storage.cleanup()
        await super().cleanup()

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        """Process incoming audio frames and manage audio buffers.

        Args:
            frame: The frame to process.
            direction: The direction of frame flow in the pipeline.
        """
        await super().process_frame(frame, direction)

        if isinstance(frame, StartFrame):
            if self._enable_turn_audio:
                self._attach_turn_tracker()
            if self._auto_start_recording:
                await self.start_recording()

        if isinstance(frame, AudioBufferStartRecordingFrame):
            await self.start_recording()
        elif isinstance(frame, AudioBufferStopRecordingFrame):
            await self._stop_recording(keep_queued_bot_audio=True)

        if isinstance(frame, (InterruptionFrame, CancelFrame)):
            await self._drop_unplayed_bot_audio()

        if self._recording:
            await self._process_recording(frame)
        elif isinstance(frame, OutputAudioRawFrame):
            await self._schedule_bot_frame(frame)

        if isinstance(frame, (CancelFrame, EndFrame)):
            # A CancelFrame has already dropped the bot audio that hasn't played.
            await self._stop_recording(keep_queued_bot_audio=True)

        await self.push_frame(frame, direction)

    async def _process_recording(self, frame: Frame):
        """Process audio frames for recording."""
        if isinstance(frame, UserStartedSpeakingFrame):
            self._user_speaking = True
        elif isinstance(frame, UserStoppedSpeakingFrame):
            self._user_speaking = False
        elif isinstance(frame, BotStartedSpeakingFrame):
            self._bot_speaking = True
        elif isinstance(frame, BotStoppedSpeakingFrame):
            # The run of bot speech has all arrived. End its segment while the
            # bot still counts as speaking, so the resampler's tail goes into
            # this run's turn audio too.
            await self._end_bot_segment()
            self._bot_speaking = False
        elif isinstance(frame, UserMuteStartedFrame):
            # User audio stops for the mute; it comes back as a new segment.
            await self._end_user_segment()

        resampled = None
        if isinstance(frame, InputAudioRawFrame):
            resampled = await self._record_user_frame(frame)
        elif isinstance(frame, OutputAudioRawFrame):
            resampled = await self._record_bot_frame(frame)

        await self._end_finished_segments()
        if self._buffer_size > 0:
            await self._maybe_emit_audio()

        # Process turn recording with preprocessed data.
        if self._enable_turn_audio:
            await self._process_turn_recording(frame, resampled)

    def _now_sample(self) -> int:
        """Return the pipeline clock's time as a sample index at the recording's rate."""
        if not self._sample_rate:
            return 0  # Not set up yet, so no clock.
        return self.get_clock().get_time() * self._sample_rate // 1_000_000_000

    def _samples(self, secs: float) -> int:
        return int(secs * self._sample_rate)

    def _frame_samples(self, frame: InputAudioRawFrame | OutputAudioRawFrame) -> int:
        """Return a frame's length in samples at the recording's rate."""
        samples = len(frame.audio) // (2 * frame.num_channels)
        return samples * self._sample_rate // frame.sample_rate

    def _write_track(self, track: bytearray, position: int, audio: bytes):
        """Write audio at a timeline position.

        Audio that falls before the track starts is cut. When the audio goes
        past the end of the track, silence fills the time between, so the gap
        between two segments is silent.
        """
        # Guard: callers keep positions at or after _track_start. An earlier
        # position would give a negative offset, and the audio would be
        # written near the end of the track instead.
        if position < self._track_start:
            audio = audio[(self._track_start - position) * 2 :]
            position = self._track_start
        if not audio:
            return
        start = (position - self._track_start) * 2
        end = start + len(audio)
        if len(track) < end:
            # Audio past the end of the track: silence fills the time between
            # the track's end and this audio, such as the gap between segments.
            track.extend(b"\x00" * (end - len(track)))
        track[start:end] = audio

    def _clear_track(self, track: bytearray, start: int, end: int):
        """Silence a track between two timeline positions."""
        start = (max(start, self._track_start) - self._track_start) * 2
        end = min((end - self._track_start) * 2, len(track))
        if end > start:
            track[start:end] = b"\x00" * (end - start)

    async def _record_user_frame(self, frame: InputAudioRawFrame) -> bytes:
        """Place a user frame directly after the previous one, or at the clock after a gap."""
        now = self._now_sample()
        samples = self._frame_samples(frame)
        if (
            self._user_segment_open
            and self._user_segment_end is not None
            and now - (self._user_segment_end + samples) > self._samples(_USER_GAP_SECS)
        ):
            await self._end_user_segment()
        if not self._user_segment_open:
            # The frame just arrived, so it ends about now.
            self._user_previous_end = self._user_segment_end
            start = now - samples
            if self._user_previous_end is not None:
                start = max(start, self._user_previous_end)
            self._user_segment_start = self._user_segment_end = start
            self._user_segment_started_at = now
            self._user_segment_open = True
            self._extend_track_start(start)

        # An open segment always has an end.
        assert self._user_segment_end is not None
        resampled = await self._resample_input_audio(frame)
        self._write_track(self._user_audio_buffer, self._user_segment_end, resampled)
        self._user_segment_end += len(resampled) // 2

        # User audio can't be ahead of the clock: the frames that started this
        # segment came in late, for example held by the network and then
        # delivered together. Move the segment back into the time it skipped,
        # but not over the previous segment or audio already handed over, and
        # only while the segment is new: later it would move audio already in
        # place.
        ahead = self._user_segment_end - now
        is_new = now - self._user_segment_started_at <= self._samples(_USER_MOVE_WINDOW_SECS)
        if is_new and ahead > self._samples(_USER_MOVE_MIN_SECS):
            if self._user_previous_end is None:
                self._extend_track_start(self._user_segment_start - ahead)
            limit = self._track_start
            if self._user_previous_end is not None:
                limit = max(limit, self._user_previous_end)
            shift = min(ahead, self._user_segment_start - limit)
            if shift > 0:
                self._move_user_segment(shift)
        return resampled

    def _extend_track_start(self, position: int):
        """Start the recording earlier, to hold user audio said just before it started.

        The first user frames arrive after recording starts but were said
        before, so the recording starts where they do rather than cutting them.
        Once audio has been handed over, the start stays where it is.
        """
        if self._saved or position >= self._track_start:
            return
        padding = b"\x00" * ((self._track_start - position) * 2)
        self._user_audio_buffer[:0] = padding
        self._bot_audio_buffer[:0] = padding
        self._track_start = position

    def _move_user_segment(self, shift: int):
        """Move the user segment in progress back by some samples."""
        assert self._user_segment_end is not None
        start = max(self._user_segment_start, self._track_start)
        offset = (start - self._track_start) * 2
        end = (self._user_segment_end - self._track_start) * 2
        audio = bytes(self._user_audio_buffer[offset:end])
        self._clear_track(self._user_audio_buffer, start, self._user_segment_end)
        self._user_segment_start -= shift
        self._user_segment_end -= shift
        self._write_track(self._user_audio_buffer, start - shift, audio)

    async def _end_user_segment(self):
        """End the user segment, keeping the audio the resampler still holds."""
        if self._user_segment_open and self._user_segment_end is not None:
            tail = await self._input_resampler.flush()
            self._write_track(self._user_audio_buffer, self._user_segment_end, tail)
            self._user_segment_end += len(tail) // 2
            if self._enable_turn_audio:
                self._add_user_turn_audio(tail)
        self._user_segment_open = False

    async def _bot_frame_position(self, frame: OutputAudioRawFrame) -> int:
        """Return where a bot frame plays: after the bot audio scheduled, or now."""
        now = self._now_sample()
        if self._bot_playout_end is None or self._bot_playout_end < now - self._bot_join_samples():
            await self._end_bot_segment()
            self._bot_playout_end = max(now, self._bot_playout_end or 0)
        self._bot_last_frame_on_arrival = self._bot_playout_end - now <= self._samples(
            _BOT_ON_ARRIVAL_SECS
        )
        self._bot_last_frame_samples = self._frame_samples(frame)
        return self._bot_playout_end

    def _bot_join_samples(self) -> int:
        """Return how late a bot frame can arrive and still continue the segment."""
        return self._bot_last_frame_samples + self._samples(_BOT_JOIN_SECS)

    async def _schedule_bot_frame(self, frame: OutputAudioRawFrame):
        """Keep track of bot audio while not recording."""
        position = await self._bot_frame_position(frame)
        self._bot_playout_end = position + self._frame_samples(frame)

    async def _record_bot_frame(self, frame: OutputAudioRawFrame) -> bytes:
        """Place a bot frame where it plays."""
        position = await self._bot_frame_position(frame)
        resampled = await self._resample_output_audio(frame)
        self._write_track(self._bot_audio_buffer, position, resampled)
        self._bot_playout_end = position + len(resampled) // 2
        self._bot_segment_open = True
        return resampled

    async def _end_bot_segment(self):
        """End the bot segment, keeping the audio the resampler still holds."""
        if self._bot_segment_open and self._bot_playout_end is not None:
            tail = await self._output_resampler.flush()
            self._write_track(self._bot_audio_buffer, self._bot_playout_end, tail)
            self._bot_playout_end += len(tail) // 2
            if self._enable_turn_audio:
                self._add_bot_turn_audio(tail)
        self._bot_segment_open = False

    async def _end_finished_segments(self):
        """End segments whose audio has stopped, so their resampler tails are kept."""
        now = self._now_sample()
        if (
            self._bot_segment_open
            and self._bot_playout_end is not None
            and self._bot_playout_end < now - self._bot_join_samples()
        ):
            await self._end_bot_segment()
        if (
            self._user_segment_open
            and self._user_segment_end is not None
            and now - self._user_segment_end > self._samples(_USER_GAP_SECS)
        ):
            await self._end_user_segment()

    async def _drop_unplayed_bot_audio(self):
        """Leave out bot audio scheduled after now: it never played."""
        if self._bot_playout_end is None:
            return
        now = self._now_sample()
        if self._bot_last_frame_on_arrival:
            # The transport pushes audio after playing it, so all the bot audio
            # placed so far has played.
            now = max(now, self._bot_playout_end)
        if self._bot_playout_end > now:
            if self._recording:
                self._clear_track(self._bot_audio_buffer, now, self._bot_playout_end)
            self._bot_playout_end = now
            await self._output_resampler.reset()
            self._bot_segment_open = False
        elif self._recording:
            await self._end_bot_segment()

    async def _process_turn_recording(self, frame: Frame, resampled_audio: bytes | None = None):
        """Process frames for turn-based audio recording."""
        # Speaking state (_user_speaking / _bot_speaking) is maintained by
        # _process_recording so it is always up-to-date here.
        if isinstance(frame, UserStoppedSpeakingFrame):
            await self._call_event_handler(
                "on_user_turn_audio_data", self._user_turn_audio_buffer, self.sample_rate, 1
            )
            self._end_user_run()
        elif isinstance(frame, BotStoppedSpeakingFrame):
            await self._call_event_handler(
                "on_bot_turn_audio_data", self._bot_turn_audio_buffer, self.sample_rate, 1
            )
            self._end_bot_run()

        if isinstance(frame, InputAudioRawFrame) and resampled_audio:
            self._add_user_turn_audio(resampled_audio)
        elif isinstance(frame, OutputAudioRawFrame) and resampled_audio:
            self._add_bot_turn_audio(resampled_audio)

    def _add_user_turn_audio(self, audio: bytes):
        """Add user audio to the run of speech in progress."""
        self._user_turn_audio_buffer.extend(audio)
        # In the case of the user, we need to keep a short buffer of audio
        # since VAD notification of when the user starts speaking comes
        # later.
        if (
            not self._user_speaking
            and len(self._user_turn_audio_buffer) > self._audio_buffer_size_1s
        ):
            discarded = len(self._user_turn_audio_buffer) - self._audio_buffer_size_1s
            self._user_turn_audio_buffer = self._user_turn_audio_buffer[discarded:]

    def _add_bot_turn_audio(self, audio: bytes):
        """Add bot audio to the run of speech in progress, while the bot speaks."""
        if self._bot_speaking:
            self._bot_turn_audio_buffer.extend(audio)

    def _attach_turn_tracker(self):
        """Emit turn audio when the pipeline's turn tracker ends a turn."""
        if self._turn_tracker_attached:
            return

        worker = self.pipeline_worker
        turn_tracker = worker.turn_tracking_observer if worker else None
        if turn_tracker is None:
            logger.warning(
                f"{self}: enable_turn_audio is set but turn tracking is off, so no turn audio "
                "will be reported. Construct the pipeline worker with enable_turn_tracking=True."
            )
            return

        @turn_tracker.event_handler("on_turn_ended")
        async def on_turn_ended(tracker, turn_number: int, duration: float, interrupted: bool):
            await self._emit_turn_audio(turn_number)

        self._turn_tracker_attached = True

    def _end_user_run(self):
        """Fold the user's finished run of speech into the current turn."""
        self._user_turn_audio.extend(self._user_turn_audio_buffer)
        self._user_turn_audio_buffer = bytearray()

    def _end_bot_run(self):
        """Fold the bot's finished run of speech into the current turn."""
        self._bot_turn_audio.extend(self._bot_turn_audio_buffer)
        self._bot_turn_audio_buffer = bytearray()

    async def _emit_turn_audio(self, turn_number: int):
        """Report each speaker's audio for a turn that just ended."""
        # A barge-in ends the turn before the bot stops, so the bot's last run is
        # closed here. Closing the user's would pull the start of their
        # interruption into the turn it interrupted.
        self._end_bot_run()

        user_audio = self._user_turn_audio
        bot_audio = self._bot_turn_audio
        self._user_turn_audio = bytearray()
        self._bot_turn_audio = bytearray()

        if user_audio:
            await self._call_event_handler(
                "on_user_turn_audio",
                TurnAudioData(
                    turn_number=turn_number,
                    audio=bytes(user_audio),
                    sample_rate=self.sample_rate,
                    num_channels=1,
                ),
            )
        if bot_audio:
            await self._call_event_handler(
                "on_bot_turn_audio",
                TurnAudioData(
                    turn_number=turn_number,
                    audio=bytes(bot_audio),
                    sample_rate=self.sample_rate,
                    num_channels=1,
                ),
            )

    async def _maybe_emit_audio(self):
        """Emit audio older than the save delay, ``buffer_size`` bytes at a time."""
        end = self._now_sample() - self._samples(_SAVE_DELAY_SECS)
        # At least one sample, so a buffer_size below two bytes still moves on.
        chunk = max(1, self._buffer_size // 2)
        while end - self._track_start >= chunk:
            await self._emit_audio(self._track_start + chunk)
            self._saved = True

    async def _emit_audio(self, end: int):
        """Emit both tracks up to a timeline position and drop them from the buffers.

        Both tracks are cut at the same position, padded with silence where a
        speaker had nothing to say, so the chunks line up.
        """
        size = max(0, end - self._track_start) * 2
        user_rest = self._user_audio_buffer[size:]
        bot_rest = self._bot_audio_buffer[size:]
        for track in (self._user_audio_buffer, self._bot_audio_buffer):
            del track[size:]
            track.extend(b"\x00" * (size - len(track)))
        await self._call_on_audio_data_handler()
        self._user_audio_buffer = user_rest
        self._bot_audio_buffer = bot_rest
        self._track_start = max(self._track_start, end)

    async def _call_on_audio_data_handler(self):
        """Call the audio data event handlers with buffered audio."""
        if not self._recording:
            return

        if len(self._user_audio_buffer) == 0 and len(self._bot_audio_buffer) == 0:
            return

        # Call original handler with merged audio
        merged_audio = self.merge_audio_buffers()
        if self._storage:
            await self._storage.write_audio(merged_audio)
        await self._call_event_handler(
            "on_audio_data", merged_audio, self._sample_rate, self._num_channels
        )

        # Call new handler with separate tracks
        await self._call_event_handler(
            "on_track_audio_data",
            bytes(self._user_audio_buffer),
            bytes(self._bot_audio_buffer),
            self._sample_rate,
            self._num_channels,
        )

    async def _on_recording_stored(self, storage: BaseRecordingStorage, location: str):
        await self._call_event_handler("on_recording_stored", location)

    async def _on_recording_error(self, storage: BaseRecordingStorage, error: Exception):
        # Only this recording is lost, so the processor stays usable whatever
        # category the exception would get.
        await self.push_error(
            f"Recording storage failed: {error}", error, category=ErrorCategory.UNKNOWN
        )

    def _buffer_has_audio(self, buffer: bytearray) -> bool:
        """Check if a buffer contains audio data."""
        return buffer is not None and len(buffer) > 0

    def _reset_recording(self, clear_turn_audio: bool = True):
        """Reset recording state and buffers."""
        self._reset_all_audio_buffers(clear_turn_audio=clear_turn_audio)

    def _reset_all_audio_buffers(self, clear_turn_audio: bool = True):
        """Reset all audio buffers to empty state."""
        self._reset_primary_audio_buffers()
        if clear_turn_audio:
            self._reset_turn_audio_buffers()

    def _reset_primary_audio_buffers(self):
        """Clear user and bot buffers while preserving turn buffers."""
        self._user_audio_buffer = bytearray()
        self._bot_audio_buffer = bytearray()

    def _reset_turn_audio_buffers(self):
        """Clear user and bot turn buffers while preserving primary buffers and timestamps."""
        self._user_turn_audio_buffer = bytearray()
        self._bot_turn_audio_buffer = bytearray()
        self._user_turn_audio = bytearray()
        self._bot_turn_audio = bytearray()

    async def _resample_input_audio(self, frame: InputAudioRawFrame) -> bytes:
        """Mix the frame down to mono and resample it to the target sample rate."""
        audio = mix_channels(frame.audio, frame.num_channels)
        return await self._input_resampler.resample(audio, frame.sample_rate, self._sample_rate)

    async def _resample_output_audio(self, frame: OutputAudioRawFrame) -> bytes:
        """Mix the frame down to mono and resample it to the target sample rate."""
        audio = mix_channels(frame.audio, frame.num_channels)
        return await self._output_resampler.resample(audio, frame.sample_rate, self._sample_rate)
