#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""User turn stop strategy based on turn detection analyzers."""

import asyncio
import time

from loguru import logger

from pipecat.audio.turn.base_turn_analyzer import BaseTurnAnalyzer, EndOfTurnState
from pipecat.audio.vad.vad_analyzer import VAD_STOP_SECS
from pipecat.frames.frames import (
    CancelFrame,
    EndFrame,
    Frame,
    InputAudioRawFrame,
    InterimTranscriptionFrame,
    MetricsFrame,
    SpeechControlParamsFrame,
    StartFrame,
    STTMetadataFrame,
    TranscriptionFinalizedFrame,
    TranscriptionFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.metrics.metrics import MetricsData
from pipecat.processors.frame_processor import FrameProcessorSetup
from pipecat.turns.user_stop.base_user_turn_stop_strategy import BaseUserTurnStopStrategy


class TurnAnalyzerUserTurnStopStrategy(BaseUserTurnStopStrategy):
    """User turn stop strategy that uses a turn detection model to determine if the user is done speaking.

    This strategy feeds audio, VAD, and transcription frames to a turn
    detection model (``BaseTurnAnalyzer``) that predicts when the user has
    finished their turn. Once the model indicates the turn is complete, the
    strategy waits for a final transcription before triggering the end of
    the user's turn.

    For services that support finalization (TranscriptionFrame.finalized=True),
    the turn can be triggered immediately once the finalized transcript is
    received. Otherwise, an STT timeout is used as a fallback: the turn is
    released once ``ttfs_p99_latency`` has elapsed since the end of the user's
    speech (as reported by VAD, discounting its ``stop_secs`` silence window).
    If an interim transcription is still awaiting its transcript when that
    timeout expires, the turn is held for the transcript — but only for one
    extra STT window past the expiry; after that bound the pending interim
    is dropped and the turn releases with the text in hand.
    """

    def __init__(
        self,
        *,
        turn_analyzer: BaseTurnAnalyzer,
        wait_for_transcript: bool = True,
        **kwargs,
    ):
        """Initialize the user turn stop strategy.

        Args:
            turn_analyzer: The turn detection analyzer instance to detect end of user turn.
            wait_for_transcript: Whether to require a transcript before
                triggering end-of-turn. When True (default), turn-end fires
                only after the turn analyzer reports COMPLETE *and* either a
                finalized transcript arrives or the STT safety-net timeout
                elapses with text in hand. When True and an interim is still
                awaiting its transcript at expiry, the hold is bounded by
                one extra STT window past expiry, after which the turn
                releases with the text in hand; the turn controller's
                ``user_turn_stop_timeout`` watchdog remains the backstop.
                When False, the strategy signals
                turn-end as soon as the turn analyzer reports COMPLETE —
                independent of transcripts. Set this to False when local
                turn detection is the intended driver of the conversation
                (e.g. with a realtime LLM service consuming audio directly),
                so transcripts are off the latency critical path.
                ``LLMContextAggregatorPair`` flips this for you when
                ``realtime_service_mode=True``.
            **kwargs: Additional keyword arguments.
        """
        super().__init__(**kwargs)
        self._turn_analyzer = turn_analyzer
        self._wait_for_transcript = wait_for_transcript
        self._stt_timeout: float = 0.0  # STT P99 latency from STTMetadataFrame
        self._stop_secs: float = 0.0  # VAD stop_secs from VADUserStoppedSpeakingFrame

        self._stop_secs_warned: bool = False

        self._text = ""
        self._turn_complete = False
        self._vad_user_speaking = False
        self._vad_stopped: bool = False  # Whether VAD reported a stop this turn
        self._transcript_finalized = False
        self._interim_pending: bool = False
        self._timeout_task: asyncio.Task | None = None
        self._timeout_expired: bool = False
        self._hold_expired: bool = False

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
        """Ready the strategy to detect the end of the turn now starting."""
        await self._reset()

    async def handle_user_turn_stopped(self):
        """Clear the analyzer's buffered speech when the turn ends.

        Beyond the usual per-turn reset, drop the analyzer's buffered speech
        state so a stale silence timer can't fire a phantom end-of-turn after
        an externally-ended turn (for example a forced stop while a mute
        strategy held audio back). The analyzer already clears itself on its
        own COMPLETE, so the clear is a no-op on the normal path; the
        pre-speech buffer refills continuously before the next turn starts.
        """
        await self._reset()
        self._turn_analyzer.clear()

    async def _reset(self):
        """Clear turn-scoped state. Runs at both turn boundaries.

        ``_vad_user_speaking`` is deliberately left alone: whether the user is
        speaking belongs to the user rather than to the turn, and VAD reports it
        only on transitions. Clearing it at a turn start VAD didn't drive — a
        turn begun from a transcript, mid-utterance — would leave it wrong until
        the user next stops.
        """
        await self._discard_pending_end_of_turn()

    async def _discard_pending_end_of_turn(self):
        """Drop any end-of-turn conclusion reached so far.

        Runs at a turn boundary, and whenever VAD reports the user speaking
        again — which makes an earlier conclusion stale mid-turn. The speech
        that follows needs a transcript of its own before the turn can end, so
        the transcript seen so far is dropped too.
        """
        # Self-healing invariant: every release path needs text, and every
        # non-empty transcript (or finalization) clears _interim_pending, so
        # clearing both here cannot strand a turn on a stale interim.
        self._text = ""
        self._turn_complete = False
        self._transcript_finalized = False
        self._interim_pending = False
        self._timeout_expired = False
        self._hold_expired = False
        self._vad_stopped = False
        if self._timeout_task:
            await self.task_manager.cancel_task(self._timeout_task)
            self._timeout_task = None

    async def setup(self, setup: FrameProcessorSetup):
        """Set up the strategy.

        Args:
            setup: Configuration object containing setup parameters.
        """
        await super().setup(setup)
        self._turn_analyzer.set_sample_rate(setup.audio_in_sample_rate)

    async def cleanup(self):
        """Cleanup the strategy."""
        await super().cleanup()
        await self._turn_analyzer.cleanup()
        if self._timeout_task:
            await self.task_manager.cancel_task(self._timeout_task)
            self._timeout_task = None

    async def process_frame(self, frame: Frame):
        """Process an incoming frame to update the turn analyzer and strategy state.

        Args:
            frame: The frame to be analyzed.
        """
        await super().process_frame(frame)

        if isinstance(frame, StartFrame):
            await self._start(frame)
        elif isinstance(frame, (CancelFrame, EndFrame)):
            await self._discard_pending_end_of_turn()
        elif isinstance(frame, STTMetadataFrame):
            self._stt_timeout = frame.ttfs_p99_latency
            self._stop_secs_warned = False
        elif isinstance(frame, VADUserStartedSpeakingFrame):
            await self._handle_vad_user_started_speaking(frame)
        elif isinstance(frame, VADUserStoppedSpeakingFrame):
            await self._handle_vad_user_stopped_speaking(frame)
        elif isinstance(frame, InputAudioRawFrame):
            await self._handle_input_audio(frame)
        elif isinstance(frame, TranscriptionFrame):
            await self._handle_transcription(frame)
        elif isinstance(frame, TranscriptionFinalizedFrame):
            await self._handle_transcription_finalized()
        elif isinstance(frame, InterimTranscriptionFrame):
            # An interim means more transcription is still on the way, so an
            # earlier finalized transcript no longer covers all of the user's
            # speech.
            # Without this, a transcript finalized during a pause too short for
            # VAD to report a stop (and thus a new start, which is what normally
            # clears the flag) would leave the flag stale and trigger the turn
            # immediately at the next VAD stop while the tail of the utterance
            # is still in flight. This can happen when the STT endpointer
            # finalizes on silences shorter than the VAD stop_secs — e.g. an
            # aggressive STT endpoint or a manually raised stop_secs. The
            # interim also marks transcription as still in flight, so the STT
            # safety-net timer must not end the turn while it is unresolved.
            self._transcript_finalized = False
            self._interim_pending = True

    async def _start(self, frame: StartFrame):
        """Process the start frame to configure the turn analyzer."""
        await self.broadcast_frame(SpeechControlParamsFrame, turn_params=self._turn_analyzer.params)

    async def _handle_input_audio(self, frame: InputAudioRawFrame):
        """Handle input audio to check if the turn is completed."""
        state = self._turn_analyzer.append_audio(frame.audio, self._vad_user_speaking)

        # Streaming analyzers (e.g. KrispVivaTurn) detect turn completion
        # frame-by-frame inside append_audio, so COMPLETE is returned here
        # rather than in analyze_end_of_turn. Batch analyzers (BaseSmartTurn)
        # return COMPLETE here only on a silence timeout. In either case we
        # consume and push metrics immediately while they're fresh.
        if state == EndOfTurnState.COMPLETE:
            _, prediction = await self._turn_analyzer.analyze_end_of_turn()
            await self._handle_prediction_result(prediction)
            self._turn_complete = True
            await self._maybe_report_user_turn_stopped()

    async def _handle_vad_user_started_speaking(self, frame: VADUserStartedSpeakingFrame):
        """Handle when the VAD indicates the user is speaking."""
        # Sync Smart Turn pre-speech buffering with VAD start delay
        self._turn_analyzer.update_vad_start_secs(frame.start_secs)
        self._vad_user_speaking = True
        await self._discard_pending_end_of_turn()

    async def _handle_vad_user_stopped_speaking(self, frame: VADUserStoppedSpeakingFrame):
        """Handle when the VAD indicates the user has stopped speaking."""
        self._vad_user_speaking = False
        self._stop_secs = frame.stop_secs
        self._vad_stopped = True

        # The STT p99 budget is measured from when the user actually stopped
        # speaking, which VAD only reports stop_secs later. Anchoring the
        # safety net to that absolute deadline keeps the wait fixed no matter
        # how long end-of-turn analysis (e.g. ML inference) takes before the
        # timer is armed.
        stt_deadline = frame.timestamp - frame.stop_secs + self._stt_timeout

        state, prediction = await self._turn_analyzer.analyze_end_of_turn()
        await self._handle_prediction_result(prediction)

        # The user stopped speaking and the turn is complete, we now need to
        # wait for transcriptions.
        self._turn_complete = state == EndOfTurnState.COMPLETE

        timeout = max(0, stt_deadline - time.time())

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

        if self._timeout_task:
            await self.task_manager.cancel_task(self._timeout_task)
        self._timeout_expired = False
        self._hold_expired = False
        self._timeout_task = self.task_manager.create_task(
            self._timeout_handler(timeout), f"{self}::_timeout_handler"
        )

        # A finalized transcript (or COMPLETE itself, when wait_for_transcript
        # is False) may already have satisfied the trigger conditions while the
        # analyzer was running. The analyzer's verdict is only known now, so
        # re-check here rather than wait out the safety-net timer.
        await self._maybe_report_user_turn_stopped()

    async def _handle_transcription(self, frame: TranscriptionFrame):
        """Handle user transcription."""
        # We don't really care about the content. An empty transcript
        # carries no speech: it neither replaces the text in hand nor
        # resolves a pending interim.
        if frame.text:
            self._text = frame.text
            self._interim_pending = False
        if frame.finalized:
            await self._handle_transcription_finalized()
        elif frame.text and self._timeout_expired and self._turn_complete:
            # The p99 timeout already elapsed without a transcript. Now that
            # we have one, trigger the turn stop immediately. This handles the
            # case where the transcript is slower to arrive than the p99 timeout,
            # trigger the user turn to stop immediately.
            # Cancel a grace-period timer still holding for this transcript,
            # so its expiry cannot report the same turn a second time.
            if self._timeout_task:
                await self.task_manager.cancel_task(self._timeout_task)
                self._timeout_task = None
            await self.report_user_turn_stopped()
            return

        # Fallback: handle transcripts when no VAD stop was received.
        # This handles edge cases where transcripts arrive without VAD firing.
        # In fallback mode, reset timeout on each transcript to wait for inactivity.
        if not self._vad_user_speaking and not self._vad_stopped:
            # Cancel existing fallback timeout if any
            if self._timeout_task:
                await self.task_manager.cancel_task(self._timeout_task)
            # Without VAD/turn analyzer data, assume turn is complete
            self._turn_complete = True
            self._timeout_expired = False
            self._hold_expired = False
            timeout = max(0, self._stt_timeout - self._stop_secs)
            self._timeout_task = self.task_manager.create_task(
                self._timeout_handler(timeout), f"{self}::_timeout_handler"
            )

    async def _handle_transcription_finalized(self):
        """Handle the STT confirming that no more transcription is coming.

        The confirmation arrives on the last transcript or, when the text came
        before it, as a ``TranscriptionFinalizedFrame`` of its own.
        """
        self._transcript_finalized = True
        self._interim_pending = False
        # Trigger immediately if the turn is complete.
        await self._maybe_report_user_turn_stopped()

    async def _handle_prediction_result(self, result: MetricsData | None):
        """Handle a prediction result event from the turn analyzer."""
        if result:
            await self.push_frame(MetricsFrame(data=[result]))

    async def _timeout_handler(self, timeout: float):
        """Wait for the timeout then trigger user turn stopped if conditions met.

        Args:
            timeout: The timeout in seconds to wait.
        """
        try:
            await asyncio.sleep(timeout)
            self._timeout_expired = True
            # Blocked only by a pending interim: hold for one extra STT
            # window anchored at this expiry. Further interims do not
            # re-arm it, so a never-resolving interim cannot starve the turn.
            if (
                self._wait_for_transcript
                and self._text
                and not self._transcript_finalized
                and self._interim_pending
            ):
                logger.debug(
                    f"{self}: STT timeout expired with an interim transcription "
                    f"still pending; holding the turn for one extra STT window "
                    f"({self._stt_timeout}s) for its transcript"
                )
                await asyncio.sleep(self._stt_timeout)
                self._interim_pending = False
                self._hold_expired = True
        except asyncio.CancelledError:
            return
        finally:
            if self._timeout_task is asyncio.current_task():
                self._timeout_task = None

        await self._maybe_report_user_turn_stopped()

    async def _maybe_report_user_turn_stopped(self):
        """Trigger user turn stopped if conditions are met.

        Conditions:
        - Turn analyzer indicates turn is complete
        - When ``wait_for_transcript`` is True (default): we have
          transcription text *and* (a finalized transcript arrived or the
          safety-net timeout elapsed with no interim pending).
        - When ``wait_for_transcript`` is False: fire as soon as the turn
          analyzer reports COMPLETE — independent of transcripts.

        A pending interim holds the timeout path for at most one extra STT
        window past expiry (see ``_timeout_handler``); after that bound the
        pending interim is dropped and this check releases with the text in
        hand. Note an interim landing after this check but before the
        report completes can still split the turn, since the completed
        report cannot be recalled.
        """
        if not self._turn_complete:
            return

        if not self._wait_for_transcript:
            # Turn-end is driven by the analyzer; transcripts are bookkeeping.
            if self._timeout_task:
                await self.task_manager.cancel_task(self._timeout_task)
                self._timeout_task = None
            await self.report_user_turn_stopped()
            return

        if not self._text:
            return

        # For finalized transcripts, trigger immediately
        if self._transcript_finalized and not self._interim_pending:
            # Cancel any remaining timeout since we're triggering now
            if self._timeout_task:
                await self.task_manager.cancel_task(self._timeout_task)
                self._timeout_task = None
            await self.report_user_turn_stopped()
            return

        # For non-finalized, trigger if the safety-net timeout has expired
        # and either no interim is pending or the bounded interim hold has
        # already expired (terminal for this timeout window).
        if self._timeout_expired and (self._hold_expired or not self._interim_pending):
            await self.report_user_turn_stopped()
