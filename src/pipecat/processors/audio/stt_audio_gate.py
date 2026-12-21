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
  ``VADUserStartedSpeakingFrame``).

Never within a user turn: the audio up to its ``UserStoppedSpeakingFrame``
still reaches the STT service, since a service that ends turns or utterances
itself ends them on the silence it hears.

VAD confirms speech only after ``VADParams.start_secs`` of it, so the STT
service keeps the most recent gated silence and transcribes it when the gate
stops gating silence, so the speech onset is transcribed. Each service keeps
and gives back only the audio it skipped itself.

What to gate is the application's choice (``gate_silence``, ``gate_muted``).
The STT service states how far it can be gated, in the ``audio_gating`` of the
``STTMetadataFrame`` it broadcasts, and the gate never withholds more: a
segmented service, for example, allows only muted audio to be gated. When that
limits what the application chose, the gate logs a warning. Until the STT
metadata is known, and while no VAD runs, the gate withholds no silence.
"""

from loguru import logger

from pipecat.audio.vad.vad_analyzer import VADParams
from pipecat.frames.frames import (
    Frame,
    SpeechControlParamsFrame,
    STTAudioGating,
    STTAudioGatingFrame,
    STTMetadataFrame,
    UserMuteStartedFrame,
    UserMuteStoppedFrame,
    UserStartedSpeakingFrame,
    UserStoppedSpeakingFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor


class STTAudioGate(FrameProcessor):
    """Withholds silence and muted audio from the STT service after it.

    Place it before the STT service. It follows the VAD the pipeline already
    runs, wherever it is: usually the user aggregator's, which runs by default
    and reports speech from after the STT service, or a ``VADProcessor``
    before the gate. It needs no VAD of its own. While no VAD runs, the gate
    never withholds silence.

    The STT service keeps the latest gated silence and transcribes it once the
    gate stops gating, so the start of speech is not lost. How much it keeps,
    the pre-roll, covers the VAD start delay plus a margin:
    ``VADParams.start_secs + preroll_margin_secs``, following any VAD parameter
    update, unless ``preroll_secs`` fixes it.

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

        # What the STT service was last told, and whether it must be told
        # again: a ServiceSwitcher may have made another service active.
        self._told: tuple[STTAudioGating | None, float] = (None, 0.0)
        self._told_stale = False

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        """Tell the STT service which audio is gated, and track gate state.

        Args:
            frame: The frame to process.
            direction: The direction of frame flow in the pipeline.
        """
        await super().process_frame(frame, direction)

        if isinstance(frame, VADUserStartedSpeakingFrame):
            self._user_speaking = True
        elif isinstance(frame, VADUserStoppedSpeakingFrame):
            self._user_speaking = False
        elif isinstance(frame, UserStartedSpeakingFrame):
            self._user_turn_open = True
        elif isinstance(frame, UserStoppedSpeakingFrame):
            self._user_turn_open = False
        elif isinstance(frame, UserMuteStartedFrame):
            self._user_muted = True
        elif isinstance(frame, UserMuteStoppedFrame):
            self._user_muted = False
        elif isinstance(frame, SpeechControlParamsFrame):
            self._update_vad(frame)
        elif isinstance(frame, STTMetadataFrame) and direction == FrameDirection.UPSTREAM:
            # Only the metadata of an STT service after the gate describes the
            # service whose audio the gate decides.
            self._update_stt_metadata(frame)

        # Sent ahead of the audio it applies to.
        await self._tell_stt()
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

    def _gated(self) -> STTAudioGating | None:
        # Within a user turn the STT service hears everything, so a service
        # that ends turns or utterances on silence still does.
        if self._user_turn_open:
            return None
        if self._user_muted and self._gating_muted():
            return STTAudioGating.MUTE
        if not self._user_speaking and self._gating_silence():
            return STTAudioGating.FULL
        return None

    def _preroll_duration(self) -> float:
        if self._preroll_secs is not None:
            return self._preroll_secs
        start_secs = self._vad_params.start_secs if self._vad_params else 0.0
        return start_secs + self._preroll_margin_secs

    async def _tell_stt(self):
        told = (self._gated(), self._preroll_duration())
        if not self._stt_known or (told == self._told and not self._told_stale):
            return
        self._told = told
        self._told_stale = False
        gated, preroll_secs = told
        await self.push_frame(STTAudioGatingFrame(gated=gated, preroll_secs=preroll_secs))

    def _update_vad(self, frame: SpeechControlParamsFrame):
        if frame.vad_params is not None:
            self._vad_params = frame.vad_params
        if frame.vad_params is not None or frame.vad_active is not None:
            self._vad_active = frame.vad_active is not False
        if frame.vad_active is False:
            # A stopped VAD reports no end to the speech under way.
            self._user_speaking = False

    def _update_stt_metadata(self, frame: STTMetadataFrame):
        gating = frame.audio_gating
        changed = not self._stt_known or gating != self._stt_gating
        self._stt_known = True
        self._stt_gating = gating
        self._told_stale = True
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
