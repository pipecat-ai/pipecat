#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Gate that decides which input audio an STT service transcribes.

An :class:`STTAudioGate` sits before the STT service (or before a
``ServiceSwitcher`` of STT services). Every audio frame still flows through
it, so processors after the STT service, such as a VAD in the user
aggregator, turn analyzers and recorders, keep receiving all the audio. The
gate tells the STT service, with an
:class:`~pipecat.frames.frames.STTAudioGatingFrame` ahead of the audio, which
audio not to transcribe:

- while the user is muted (``UserMuteStartedFrame`` / ``UserMuteStoppedFrame``);
- while local VAD reports silence (between ``VADUserStoppedSpeakingFrame`` and
  ``VADUserStartedSpeakingFrame``) outside a user turn. The silence within a
  turn, up to its ``UserStoppedSpeakingFrame``, still reaches the STT service,
  since a service that ends turns itself ends them on that silence.

VAD confirms speech only after ``VADParams.start_secs`` of it, so the gate
keeps the most recent silent audio as pre-roll and releases it to the STT
service in an :class:`~pipecat.frames.frames.STTReleasedAudioFrame` when
speech starts, so the speech onset is transcribed.

What to gate is the application's choice (``gate_silence``, ``gate_muted``).
The STT service states how far it can be gated, in the ``audio_gating`` of the
``STTMetadataFrame`` it broadcasts, and the gate never withholds more: a
segmented service, for example, allows only muted audio to be gated. When that
limits what the application chose, the gate logs a warning. Until the STT
metadata is known, and while no VAD runs, the gate withholds no silence.
"""

from collections import deque

from loguru import logger

from pipecat.audio.vad.vad_analyzer import VADParams
from pipecat.frames.frames import (
    Frame,
    InputAudioRawFrame,
    SpeechControlParamsFrame,
    STTAudioGating,
    STTAudioGatingFrame,
    STTMetadataFrame,
    STTMuteFrame,
    STTReleasedAudioFrame,
    UserMuteStartedFrame,
    UserMuteStoppedFrame,
    UserStartedSpeakingFrame,
    UserStoppedSpeakingFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor


class _PrerollBuffer:
    """The most recent audio frames, covering at least a given duration."""

    def __init__(self):
        self._frames: deque[InputAudioRawFrame] = deque()
        self._duration = 0.0
        self._limit = 0.0

    def __bool__(self) -> bool:
        return bool(self._frames)

    def resize(self, secs: float):
        """Keep at least ``secs`` of audio from now on."""
        self._limit = secs
        self._trim()

    def append(self, frame: InputAudioRawFrame):
        """Add the newest frame, dropping the oldest ones no longer needed."""
        if not frame.audio or frame.sample_rate <= 0:
            return
        self._frames.append(frame)
        self._duration += frame.num_frames / frame.sample_rate
        self._trim()

    def drain(self) -> list[InputAudioRawFrame]:
        """Return the buffered frames, oldest first, and empty the buffer."""
        frames = list(self._frames)
        self.clear()
        return frames

    def clear(self):
        """Discard all buffered frames."""
        self._frames.clear()
        self._duration = 0.0

    def _trim(self):
        # Drop the oldest frames while the rest still cover the limit, so the
        # buffer never falls short of it.
        while self._frames:
            head = self._frames[0]
            head_duration = head.num_frames / head.sample_rate
            # Tolerance for the float sum of chunk durations.
            if self._duration - head_duration < self._limit - 1e-9:
                break
            self._frames.popleft()
            self._duration -= head_duration


class STTAudioGate(FrameProcessor):
    """Withholds silence and muted audio from the STT service after it.

    Place it before the STT service. It follows the VAD the pipeline already
    runs, wherever it is: usually the user aggregator's, which runs by default
    and reports speech from after the STT service, or a ``VADProcessor``
    before the gate. It needs no VAD of its own. While no VAD runs, the gate
    never withholds silence.

    The pre-roll released at speech start covers the VAD start delay plus a
    margin: ``VADParams.start_secs + preroll_margin_secs``, following any VAD
    parameter update, unless ``preroll_secs`` fixes it.

    Example::

        pipeline = Pipeline([
            transport.input(),
            STTAudioGate(),
            stt,
            user_aggregator,  # Its VAD drives the gate.
            ...
        ])
    """

    def __init__(
        self,
        *,
        gate_silence: bool = True,
        gate_muted: bool = True,
        preroll_margin_secs: float = 0.3,
        preroll_secs: float | None = None,
        **kwargs,
    ):
        """Initialize the gate.

        Args:
            gate_silence: Whether to withhold audio while VAD reports silence
                outside a user turn. Defaults to True.
            gate_muted: Whether to withhold audio while the user is muted.
                Defaults to True.
            preroll_margin_secs: Seconds of pre-roll on top of the VAD
                ``start_secs``, covering speech the VAD missed and the delay
                before its frames reach the gate. Defaults to 0.3.
            preroll_secs: Fixed pre-roll in seconds, ignoring the VAD
                parameters and ``preroll_margin_secs``. Defaults to None.
            **kwargs: Additional arguments passed to the parent class.
        """
        super().__init__(**kwargs)
        if preroll_margin_secs < 0:
            raise ValueError("preroll_margin_secs must be >= 0")
        if preroll_secs is not None and preroll_secs < 0:
            raise ValueError("preroll_secs must be >= 0")

        self._gate_silence = gate_silence
        self._gate_muted = gate_muted
        self._preroll_margin_secs = preroll_margin_secs
        self._preroll_secs = preroll_secs

        self._stt_gating = STTAudioGating.NONE
        self._stt_known = False
        self._vad_params: VADParams | None = None
        self._vad_active = False

        self._user_speaking = False
        self._user_turn_open = False
        self._user_muted = False
        self._stt_muted = False

        # What the STT service was last told it may skip, and whether it must
        # be told again: a ServiceSwitcher may have made another service active.
        self._gated: STTAudioGating | None = None
        self._gated_stale = False

        self._preroll = _PrerollBuffer()
        self._preroll.resize(self._preroll_duration())

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        """Tell the STT service which audio not to transcribe, and track gate state.

        Args:
            frame: The frame to process.
            direction: The direction of frame flow in the pipeline.
        """
        await super().process_frame(frame, direction)

        if isinstance(frame, InputAudioRawFrame) and direction == FrameDirection.DOWNSTREAM:
            await self._handle_audio(frame)
        elif isinstance(frame, VADUserStartedSpeakingFrame):
            await self._handle_speech_started()
        elif isinstance(frame, VADUserStoppedSpeakingFrame):
            self._user_speaking = False
        elif isinstance(frame, UserStartedSpeakingFrame):
            self._user_turn_open = True
            # The turn's audio goes to the STT service from here on, so audio
            # kept from before it goes first.
            await self._release_preroll()
        elif isinstance(frame, UserStoppedSpeakingFrame):
            self._user_turn_open = False
        elif isinstance(frame, UserMuteStartedFrame):
            self._user_muted = True
            self._preroll.clear()
        elif isinstance(frame, UserMuteStoppedFrame):
            self._user_muted = False
        elif isinstance(frame, STTMuteFrame):
            # The STT service drops audio while muted, so none of it is kept.
            self._stt_muted = frame.mute
            self._preroll.clear()
        elif isinstance(frame, SpeechControlParamsFrame):
            await self._update_vad(frame)
        elif isinstance(frame, STTMetadataFrame) and direction == FrameDirection.UPSTREAM:
            # Only the metadata of an STT service after the gate describes the
            # service whose audio the gate decides.
            await self._update_stt_metadata(frame)

        await self.push_frame(frame, direction)

    def _gating_silence(self) -> bool:
        return (
            self._gate_silence
            and self._stt_gating == STTAudioGating.FULL
            # Speech is only noticed through VAD frames, so silence is gated
            # only while a VAD runs.
            and self._vad_active
        )

    def _gating_muted(self) -> bool:
        return self._gate_muted and self._stt_gating.allows(STTAudioGating.MUTE)

    def _preroll_duration(self) -> float:
        if self._preroll_secs is not None:
            return self._preroll_secs
        start_secs = self._vad_params.start_secs if self._vad_params else 0.0
        return start_secs + self._preroll_margin_secs

    async def _handle_audio(self, frame: InputAudioRawFrame):
        gated = self._gating_for_audio()
        if gated == STTAudioGating.FULL and not self._stt_muted:
            self._preroll.append(frame)
        if gated != self._gated or self._gated_stale:
            # Sent ahead of the audio it applies to.
            self._gated = gated
            self._gated_stale = False
            await self.push_frame(STTAudioGatingFrame(gated=gated))

    def _gating_for_audio(self) -> STTAudioGating | None:
        if self._user_muted and self._gating_muted():
            return STTAudioGating.MUTE
        if not self._user_speaking and not self._user_turn_open and self._gating_silence():
            return STTAudioGating.FULL
        return None

    async def _handle_speech_started(self):
        # Several VAD sources may report the same speech; act on the first.
        if self._user_speaking:
            return
        self._user_speaking = True
        await self._release_preroll()

    async def _release_preroll(self):
        frames = self._preroll.drain()
        if frames and not (self._user_muted and self._gating_muted()):
            await self.push_frame(STTReleasedAudioFrame(frames=frames))

    async def _update_vad(self, frame: SpeechControlParamsFrame):
        if frame.vad_params is None and frame.vad_active is None:
            return  # Only turn analysis parameters.
        if frame.vad_params is not None:
            self._vad_params = frame.vad_params
            self._preroll.resize(self._preroll_duration())
        self._vad_active = frame.vad_active is not False
        # A VAD that stops, or takes new parameters, starts again from silence
        # without reporting the end of any speech under way.
        self._user_speaking = False
        if not self._gating_silence():
            await self._release_preroll()

    async def _update_stt_metadata(self, frame: STTMetadataFrame):
        gating = frame.audio_gating
        changed = not self._stt_known or gating != self._stt_gating
        self._stt_known = True
        self._stt_gating = gating
        self._gated_stale = True
        if not self._gating_silence():
            # The STT skipped the audio kept so far, and nothing will release it
            # once silence is no longer gated, so release it now: it may hold
            # the start of speech.
            await self._release_preroll()
        if not changed:
            return
        logger.debug(
            f"{self}: {frame.service_name} allows audio gating '{gating}'; "
            f"gating silence: {self._gating_silence()}, gating muted: {self._gating_muted()}"
        )
        not_gated = []
        if self._gate_silence and not gating.allows(STTAudioGating.FULL):
            not_gated.append("silence")
        if self._gate_muted and not gating.allows(STTAudioGating.MUTE):
            not_gated.append("muted audio")
        if not_gated:
            logger.warning(
                f"{self}: {frame.service_name} allows audio gating '{gating}', so its "
                f"{' and '.join(not_gated)} is not gated"
            )
