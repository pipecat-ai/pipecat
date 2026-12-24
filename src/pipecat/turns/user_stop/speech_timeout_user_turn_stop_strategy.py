#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Speech timeout-based user turn stop strategy."""

import asyncio

from loguru import logger

from pipecat.audio.vad.vad_analyzer import VAD_STOP_SECS
from pipecat.frames.frames import (
    Frame,
    InterimTranscriptionFrame,
    STTMetadataFrame,
    TranscriptionFinalizedFrame,
    TranscriptionFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.processors.frame_processor import FrameProcessorSetup
from pipecat.turns.user_stop.base_user_turn_stop_strategy import BaseUserTurnStopStrategy


class SpeechTimeoutUserTurnStopStrategy(BaseUserTurnStopStrategy):
    """User turn stop strategy using two independent timers after VAD stop.

    After the user stops speaking (detected by VAD), this strategy runs two
    independent timers. The user turn stop is triggered only when both have
    finished and at least one transcript has been received:

    - user_speech_timeout: Policy floor — the window in which the user may
      resume speaking after a pause. Always runs to completion.
    - stt_timeout: Safety net for STT latency — the P99 time for the STT
      service to return a final transcript after VAD stop, adjusted by the
      VAD stop_secs. Short-circuited when the STT service emits a finalized
      transcript (TranscriptionFrame.finalized=True), since finalization
      means STT has nothing more to send.

    A pending interim after VAD stop can delay turn-end by up to one extra
    STT window. An arriving transcript or finalization releases that hold.

    Fallback: when a transcript arrives without a VAD stop event, the
    user_speech_timeout timer measures inactivity since the last transcript
    (rearmed on each transcript). stt_timeout has no meaning here since it
    is defined relative to VAD stop, and STT has already emitted a
    transcript — so the stt wait is marked done immediately.
    """

    def __init__(
        self,
        *,
        user_speech_timeout: float = 0.6,
        wait_for_transcript: bool = True,
        **kwargs,
    ):
        """Initialize the speech timeout-based user turn stop strategy.

        Args:
            user_speech_timeout: Time to wait for the user to potentially
                say more after they pause speaking. Defaults to 0.6 seconds.
            wait_for_transcript: Whether to require at least one transcript
                before triggering end-of-turn. When True (default), turn-end
                fires only after the user-speech timer expires *and* at least
                one transcript has been received. When False, the strategy
                signals turn-end as soon as VAD reports end of speech and the
                user-speech timer has elapsed — independent of transcripts.
                Set this to False when local turn detection is the intended
                driver of the conversation (e.g. with a realtime LLM service
                consuming audio directly), so transcripts are off the latency
                critical path. ``LLMContextAggregatorPair`` flips this for
                you when ``realtime_service_mode=True``.
            **kwargs: Additional keyword arguments.
        """
        super().__init__(**kwargs)
        self._user_speech_timeout = user_speech_timeout
        self._wait_for_transcript = wait_for_transcript
        self._stt_timeout: float = 0.0  # STT P99 latency from STTMetadataFrame
        self._stop_secs: float = 0.0  # VAD stop_secs from VADUserStoppedSpeakingFrame
        self._stop_secs_warned: bool = False

        self._text = ""
        self._vad_user_speaking = False
        self._transcript_finalized = False
        self._interim_pending = False
        self._interim_deadline: float | None = None
        self._vad_stopped: bool = False  # Whether VAD reported a stop this turn

        self._user_speech_timeout_task: asyncio.Task | None = None
        self._stt_timeout_task: asyncio.Task | None = None
        self._user_speech_wait_done: bool = False
        self._stt_wait_done: bool = False

    @property
    def requires_vad(self) -> bool:
        """This strategy decides from VAD frames, so it needs VAD."""
        return True

    @property
    def wait_for_transcript(self) -> bool:
        """Whether transcripts gate end-of-turn signalling."""
        return self._wait_for_transcript

    @wait_for_transcript.setter
    def wait_for_transcript(self, value: bool) -> None:
        self._wait_for_transcript = value

    async def handle_user_turn_started(self):
        """Ready the strategy to detect the end of the turn now starting.

        ``_vad_user_speaking`` is deliberately preserved: it reflects the live
        physical VAD state, not turn-scoped bookkeeping. VAD only re-emits a
        start after a stop, so clearing the flag for a turn that begins while
        the user is still speaking would leave the strategy with no active VAD
        reference, treating any transcript as a standalone utterance.
        """
        await self._reset(clear_vad_user_speaking=False)

    async def handle_user_turn_stopped(self):
        """Clear per-turn state once the turn has ended."""
        await self._reset(clear_vad_user_speaking=True)

    async def _reset(self, *, clear_vad_user_speaking: bool):
        """Clear per-turn state, optionally resetting the live VAD flag."""
        self._text = ""
        if clear_vad_user_speaking:
            self._vad_user_speaking = False
        await self._discard_pending_end_of_turn()

    async def _discard_pending_end_of_turn(self):
        """Drop whatever progress toward an end-of-turn has been made so far.

        Runs at a turn boundary, and whenever VAD reports the user speaking
        again — which makes earlier progress stale mid-turn.
        """
        self._transcript_finalized = False
        self._interim_pending = False
        self._interim_deadline = None
        self._vad_stopped = False
        self._user_speech_wait_done = False
        self._stt_wait_done = False
        await self._cancel_all_tasks()

    async def setup(self, setup: FrameProcessorSetup):
        """Set up the strategy.

        Args:
            setup: Configuration object containing setup parameters.
        """
        await super().setup(setup)

    async def cleanup(self):
        """Cleanup the strategy."""
        await super().cleanup()
        await self._cancel_all_tasks()

    async def process_frame(self, frame: Frame):
        """Process an incoming frame to update strategy state.

        Updates internal transcription text and VAD state. The user end turn
        will be triggered when appropriate based on the collected frames.

        Args:
            frame: The frame to be analyzed.
        """
        if isinstance(frame, STTMetadataFrame):
            self._stt_timeout = frame.ttfs_p99_latency
            self._stop_secs_warned = False
        elif isinstance(frame, VADUserStartedSpeakingFrame):
            logger.debug(f"{self} VADUserStartedSpeakingFrame received")
            await self._handle_vad_user_started_speaking(frame)
        elif isinstance(frame, VADUserStoppedSpeakingFrame):
            logger.debug(f"{self} VADUserStoppedSpeakingFrame received")
            await self._handle_vad_user_stopped_speaking(frame)
        elif isinstance(frame, TranscriptionFrame):
            await self._handle_transcription(frame)
        elif isinstance(frame, TranscriptionFinalizedFrame):
            await self._handle_transcription_finalized()
            # If the other wait is already done too, the turn was waiting on
            # this.
            await self._maybe_report_user_turn_stopped()
        elif isinstance(frame, InterimTranscriptionFrame):
            # An interim means more transcription is still on the way, so an
            # earlier finalized transcript no longer covers all of the user's
            # speech.
            # Without this, a transcript finalized during a pause too short for
            # VAD to report a stop (and thus a new start, which is what normally
            # clears the flag) would leave the flag stale and skip the STT
            # safety net at the next VAD stop while the tail of the utterance is
            # still in flight. This can happen when the STT endpointer finalizes
            # on silences shorter than the VAD stop_secs — e.g. an aggressive
            # STT endpoint or a manually raised stop_secs.
            self._transcript_finalized = False
            self._interim_pending = True

    async def _handle_vad_user_started_speaking(self, _: VADUserStartedSpeakingFrame):
        """Handle when the VAD indicates the user is speaking."""
        self._vad_user_speaking = True
        await self._discard_pending_end_of_turn()

    async def _handle_vad_user_stopped_speaking(self, frame: VADUserStoppedSpeakingFrame):
        """Handle when the VAD indicates the user has stopped speaking."""
        self._vad_user_speaking = False
        self._stop_secs = frame.stop_secs
        self._vad_stopped = True

        if not self._stop_secs_warned:
            if self._stop_secs != VAD_STOP_SECS:
                self._stop_secs_warned = True
                logger.warning(
                    f"{self}: VAD stop_secs ({self._stop_secs}s) differs from the "
                    f"recommended default ({VAD_STOP_SECS}s). Built-in p99 latency "
                    f"values assume stop_secs={VAD_STOP_SECS}. Re-run "
                    f"https://github.com/pipecat-ai/stt-benchmark with your settings "
                    f"and pass the TTFS P99 latency result as ttfs_p99_latency to "
                    f"your STT service."
                )
            if self._stt_timeout > 0 and self._stop_secs >= self._stt_timeout:
                self._stop_secs_warned = True
                logger.warning(
                    f"{self}: VAD stop_secs ({self._stop_secs}s) >= STT p99 latency "
                    f"({self._stt_timeout}s). STT wait timeout collapsed to 0s, which "
                    f"may cause delayed turn detection specified by the "
                    f"user_turn_stop_timeout parameter in the LLMUserAggregatorParams."
                )

        self._stt_wait_done = False
        await self._cancel_stt_timer()

        # user_speech_timeout is the policy floor and always runs. A prior
        # fallback-mode run of the same timer is superseded here.
        await self._restart_user_speech_timer()

        # stt_timeout is a safety net. Short-circuit it if the transcript is
        # already finalized, or if the VAD stop_secs already covered it.
        effective_stt_wait = max(0.0, self._stt_timeout - self._stop_secs)
        self._stt_wait_done = self._transcript_finalized or effective_stt_wait == 0
        initial_stt_wait = 0.0 if self._stt_wait_done else effective_stt_wait
        # Anchor the grace period to the STT wait, even if the speech timer
        # finishes later or more interim frames arrive.
        self._interim_deadline = asyncio.get_running_loop().time() + (
            initial_stt_wait + effective_stt_wait
        )
        if not self._stt_wait_done:
            self._stt_timeout_task = self.task_manager.create_task(
                self._stt_timeout_handler(effective_stt_wait),
                f"{self}::_stt_timeout_handler",
            )

    async def _handle_transcription(self, frame: TranscriptionFrame):
        """Handle user transcription."""
        self._text += frame.text
        if frame.text:
            self._interim_pending = False

        if frame.finalized:
            await self._handle_transcription_finalized()

        # If both waits are already done, the turn was waiting on text —
        # trigger now.
        if self._user_speech_wait_done and self._stt_wait_done:
            await self._maybe_report_user_turn_stopped()
            return

        # Fallback: transcript arrived without a VAD stop. Measure inactivity
        # since the last transcript with the user_speech_timer. stt_timeout
        # has no meaning here (it's defined relative to VAD stop), so mark
        # the stt wait done immediately.
        if not self._vad_user_speaking and not self._vad_stopped:
            self._stt_wait_done = True
            await self._restart_user_speech_timer()

    async def _handle_transcription_finalized(self):
        """Handle the STT confirming that no more transcription is coming.

        The confirmation arrives on the last transcript or, when the text came
        before it, as a ``TranscriptionFinalizedFrame`` of its own.
        """
        self._transcript_finalized = True
        self._interim_pending = False
        # Short-circuit the stt_timeout safety net: STT has told us
        # there's nothing more coming.
        if not self._stt_wait_done:
            self._stt_wait_done = True
            await self._cancel_stt_timer()

    async def _restart_user_speech_timer(self):
        """Cancel any running user_speech timer and start a fresh one."""
        if self._user_speech_timeout_task:
            await self.task_manager.cancel_task(self._user_speech_timeout_task)
            self._user_speech_timeout_task = None
        self._user_speech_wait_done = False
        self._user_speech_timeout_task = self.task_manager.create_task(
            self._user_speech_timeout_handler(self._user_speech_timeout),
            f"{self}::_user_speech_timeout_handler",
        )

    async def _user_speech_timeout_handler(self, timeout: float):
        """Wait user_speech_timeout then attempt to trigger user turn stopped.

        Args:
            timeout: The timeout in seconds to wait.
        """
        try:
            await asyncio.sleep(timeout)
        except asyncio.CancelledError:
            return
        finally:
            self._user_speech_timeout_task = None

        self._user_speech_wait_done = True
        await self._maybe_report_user_turn_stopped()

    async def _stt_timeout_handler(self, timeout: float):
        """Wait stt_timeout then attempt to trigger user turn stopped.

        Args:
            timeout: The timeout in seconds to wait.
        """
        try:
            await asyncio.sleep(timeout)
        except asyncio.CancelledError:
            return

        self._stt_timeout_task = None
        self._stt_wait_done = True
        await self._maybe_report_user_turn_stopped()

    async def _maybe_report_user_turn_stopped(self):
        """Trigger user turn stopped if all required conditions are met.

        Both timers must be done (stt is marked done immediately on the
        fallback path and when finalization short-circuits the safety net),
        the user must not be currently speaking, and — when
        ``wait_for_transcript`` is True — at least one transcript must
        have been received.
        """
        if self._vad_user_speaking:
            return

        if self._wait_for_transcript and not self._text:
            return

        if not (self._user_speech_wait_done and self._stt_wait_done):
            return

        if (
            self._wait_for_transcript
            and self._interim_pending
            and self._interim_deadline is not None
        ):
            remaining = self._interim_deadline - asyncio.get_running_loop().time()
            if remaining > 0:
                if self._stt_timeout_task is None:
                    self._stt_timeout_task = self.task_manager.create_task(
                        self._stt_timeout_handler(remaining), f"{self}::_stt_interim_grace"
                    )
                return

        await self._cancel_stt_timer()
        await self.report_user_turn_stopped()

    async def _cancel_all_tasks(self):
        """Cancel any running timer tasks and clear the handles."""
        if self._user_speech_timeout_task:
            await self.task_manager.cancel_task(self._user_speech_timeout_task)
            self._user_speech_timeout_task = None
        await self._cancel_stt_timer()

    async def _cancel_stt_timer(self):
        task, self._stt_timeout_task = self._stt_timeout_task, None
        if task:
            await self.task_manager.cancel_task(task)
