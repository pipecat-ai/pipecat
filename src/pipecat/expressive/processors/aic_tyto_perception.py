#
# Copyright (c) 2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""The processor that gives the LLM the latest ai-coustics Tyto audio quality scores."""

from pathlib import Path

from pipecat.audio.filters.aic_filter import AICFilter
from pipecat.expressive.perception import (
    PerceptionCapabilities,
    PerceptionSignal,
    PerceptionTerm,
    merge_perception,
)
from pipecat.frames.frames import (
    Frame,
    InputAudioRawFrame,
    PerceptionMetadataFrame,
    StartFrame,
    TranscriptionFrame,
)
from pipecat.observers.aic_tyto_observer import (
    DEFAULT_TYTO_MODEL_ID,
    AICAudioQualityScores,
    _TytoAnalysis,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor, FrameProcessorSetup

_DEGRADED = "From 0 to 1, higher is more degraded."


def _signals(degraded_threshold: float) -> dict[str, str]:
    return {
        "risk_score": (
            "How likely speech models are to fail on the user's audio, from all the other "
            f"signals. {_DEGRADED} {degraded_threshold:g} or more is degraded audio."
        ),
        "noise": f"Background noise. {_DEGRADED}",
        "speaker_reverb": f"Distance from the microphone and room echo. {_DEGRADED}",
        "speaker_loudness": (
            "How loud the user speaks, from 0 to 1. A level, not a degradation: higher is louder."
        ),
        "interfering_speech": f"Speech of other people or devices. {_DEGRADED}",
        "packet_loss": f"Dropouts in the audio stream. {_DEGRADED}",
        "codec_degradation": f"Artifacts of a lossy speech codec. {_DEGRADED}",
    }


class AICTytoPerceptionProcessor(FrameProcessor):
    """Gives the LLM the latest ai-coustics Tyto audio quality scores.

    Put it between the STT service and the user aggregator, and turn on
    ``PipelineParams(enable_expressive_conversation=True)``. Each user message
    then starts with the latest scores, such as
    ``([risk_score value=0.42],[noise value=0.61],...)``.

    When :class:`AICFilter` is the transport's ``audio_in_filter``, give the
    same filter as ``audio_filter``, so that Tyto scores the audio before
    enhancement. Do not give that filter to an
    :class:`~pipecat.observers.aic_tyto_observer.AICTytoObserver` too.

    Example::

        aic_filter = AICFilter(license_key=key, model_id="quail-vf-2.3-l-16khz")
        tyto = AICTytoPerceptionProcessor(license_key=key, audio_filter=aic_filter)

        pipeline = Pipeline([transport.input(), stt, tyto, user_aggregator, llm, ...])
        worker = PipelineWorker(
            pipeline, params=PipelineParams(enable_expressive_conversation=True)
        )
    """

    def __init__(
        self,
        *,
        license_key: str,
        model_id: str | None = DEFAULT_TYTO_MODEL_ID,
        model_path: Path | None = None,
        model_download_dir: Path | None = None,
        degraded_threshold: float = 0.3,
        audio_filter: AICFilter | None = None,
        **kwargs,
    ):
        """Initialize the processor.

        Args:
            license_key: ai-coustics SDK license key.
            model_id: Tyto model identifier. Defaults to ``"tyto-1.2-l-16khz"``.
                Ignored if ``model_path`` is set.
            model_path: Optional path to a local ``.aicmodel`` file.
            model_download_dir: Directory for downloaded models. Defaults to
                ``~/.cache/pipecat/aic-models``.
            degraded_threshold: ``risk_score`` value at or above which the LLM
                is told that the audio is degraded. Calibrate it against the
                failures that you see in your application.
            audio_filter: The transport's :class:`AICFilter`. If set, the filter
                feeds the analysis with the audio before enhancement.
            **kwargs: Additional arguments passed to the parent.

        Raises:
            ValueError: If neither ``model_id`` nor ``model_path`` is set, or
                if ``degraded_threshold`` is not between 0.0 and 1.0.
        """
        if not 0.0 <= degraded_threshold <= 1.0:
            raise ValueError("'degraded_threshold' must be between 0.0 and 1.0.")

        super().__init__(**kwargs)
        self._signals = _signals(degraded_threshold)
        self._analysis = _TytoAnalysis(
            self,
            license_key=license_key,
            model_id=model_id,
            model_path=model_path,
            model_download_dir=model_download_dir,
            audio_filter=audio_filter,
            on_result=self._handle_result,
            on_failure=self._handle_failure,
        )
        self._latest: list[PerceptionSignal] | None = None
        self._declared_before: PerceptionCapabilities | None = None

    async def setup(self, setup: FrameProcessorSetup):
        """Load the Tyto model and start a new analysis session.

        Args:
            setup: Configuration object containing setup parameters.
        """
        await super().setup(setup)
        try:
            await self._analysis.start()
        except Exception as e:
            await self.push_error(
                f"{self}: Tyto setup failed: {e}", e, force_treat_as_permanent=True
            )

    async def cleanup(self):
        """End the analysis session and release the model."""
        await self._analysis.close()
        await super().cleanup()

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        """Analyze the user's audio and set the latest scores on each transcription.

        Args:
            frame: The frame to process.
            direction: The direction of frame processing.
        """
        await super().process_frame(frame, direction)

        if isinstance(frame, StartFrame):
            self._latest = None
            # The declaration follows the StartFrame, which must reach every
            # processor before anything else.
            await self.push_frame(frame, direction)
            await self._declare_signals()
        elif isinstance(frame, InputAudioRawFrame):
            self._analysis.handle_audio(frame)
            await self.push_frame(frame, direction)
        elif isinstance(frame, PerceptionMetadataFrame) and direction == FrameDirection.DOWNSTREAM:
            # Declared again with the Tyto signals, which the transcriptions carry too.
            self._declared_before = frame.perception
            await self._declare_signals()
        elif isinstance(frame, TranscriptionFrame):
            if self._latest:
                frame.perception = merge_perception(frame.perception, self._latest)
            await self.push_frame(frame, direction)
        else:
            await self.push_frame(frame, direction)

    async def _handle_result(self, scores: AICAudioQualityScores, audio_secs: float):
        self._latest = [
            PerceptionSignal(name, value=round(getattr(scores, name), 2)) for name in self._signals
        ]

    async def _handle_failure(self, error: Exception):
        self._latest = None
        await self.push_error(
            f"{self}: Tyto analysis failed: {error}", error, force_treat_as_permanent=True
        )

    async def _declare_signals(self):
        """Push the signals the transcriptions can carry, if any."""
        own = PerceptionCapabilities()
        if self.is_usable:
            own.signals = [
                PerceptionTerm(name, description) for name, description in self._signals.items()
            ]
        capabilities = self._declared_before.merge(own) if self._declared_before else own
        if capabilities.signals:
            await self.push_frame(
                PerceptionMetadataFrame(service_name=self.name, perception=capabilities)
            )
