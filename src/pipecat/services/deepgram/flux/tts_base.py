#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Deepgram Flux TTS base class shared across transports (WebSocket, SageMaker, etc.)."""

import asyncio
from abc import abstractmethod
from collections import deque
from collections.abc import AsyncGenerator
from dataclasses import dataclass, field
from time import monotonic
from typing import Any, Literal, cast
from urllib.parse import urlencode

from loguru import logger

from pipecat.frames.frames import (
    CancelFrame,
    EndFrame,
    ErrorFrame,
    Frame,
    InterruptionFrame,
    LLMMessagesTransformFrame,
    PipelineFlushFrame,
    TTSAudioRawFrame,
    TTSStoppedFrame,
    TTSTextFrame,
)
from pipecat.processors.aggregators.llm_context import LLMContextMessage
from pipecat.processors.frame_processor import FrameDirection, FrameProcessorSetup
from pipecat.services.settings import TTSSettings
from pipecat.services.tts_service import TextAggregationMode, TTSService
from pipecat.utils.tracing.service_decorators import traced_tts
from pipecat.utils.types import NOT_GIVEN, NotGiven


@dataclass
class DeepgramFluxTTSSettings(TTSSettings):
    """Settings for Deepgram Flux TTS services.

    The Flux voice is a single ``flux-{voice}-{language}`` identifier (e.g.
    ``flux-alexis-en``), carried by ``voice``. Deepgram's API passes it as
    its ``model`` query parameter, so ``model`` is kept in sync with
    ``voice`` and is not directly settable.

    Parameters:
        speed: Speech-rate multiplier, from 0.5 to 1.5 in steps of 0.05.
            ``None`` leaves Flux at its default rate. Applied to the open
            connection, so a speed change keeps the cross-turn acoustic state.
        expressivity: Expressive range on a calm-to-animated axis. ``None``
            leaves Flux at its default range. Flux fixes expressivity when the
            connection opens, so a change reconnects.
        normalize_volume: Whether Flux levels the loudness of the generated
            speech across voices and turns. ``None`` leaves Flux at its default,
            which normalizes. Fixed when the connection opens, so a change
            reconnects.
    """

    speed: float | None | NotGiven = field(default_factory=lambda: NOT_GIVEN)
    expressivity: Literal[-2, -1, 0, 1, 2] | None | NotGiven = field(
        default_factory=lambda: NOT_GIVEN
    )
    normalize_volume: bool | None | NotGiven = field(default_factory=lambda: NOT_GIVEN)


# Warnings for an Interrupt the server ignored, so no SpeechInterrupted answers it.
_IGNORED_INTERRUPT_WARNINGS = (
    "NO_ACTIVE_SPEECH",
    "NO_AUDIO_GENERATED",
    "INTERRUPT_IN_PROGRESS",
    "INVALID_INTERRUPT_OFFSET",
)

# How long a pipeline flush waits for Flux to say which words of an interrupted
# turn were played. Flux answers in about a network round trip.
_FLUSH_HOLD_TIMEOUT_S = 0.5


@dataclass
class _PlayedContext:
    """The audio context whose audio or text was pushed downstream last.

    Parameters:
        context_id: The context's ID.
        interruptible: Whether an interruption may discard the context.
        prefix: The first words of the context's text, when that text goes into
            the conversation context; they identify the message to correct.
    """

    context_id: str
    interruptible: bool
    prefix: str | None = None


class DeepgramFluxTTSBase(TTSService):
    """Base class for Deepgram Flux TTS services across transports.

    Contains all shared Flux protocol logic (message handling, turn lifecycle,
    metrics, settings). Concrete subclasses implement the transport layer by
    providing ``_transport_send_json``, ``_transport_is_active``, ``_connect``
    and ``_disconnect``.

    Flux keeps acoustic state across turns on a single connection, so prosody
    and pacing stay consistent throughout a conversation.

    Flux's inline pronunciation markup is Early Access and is rejected with a
    fatal ``DATA-0002`` on any connection whose ``speed`` is not 1.0, so
    ``format_pronunciation`` is left at the base implementation and
    :meth:`~pipecat.services.tts_service.TTSService.pronunciation_transform_ipa`
    speaks the words as written. The Aura-2 services take inline pronunciations;
    see https://developers.deepgram.com/docs/tts-voice-controls for which
    controls each model supports.

    Event handlers:

    - on_connected: Called when the connection is established.
    - on_disconnected: Called when the connection is closed.
    - on_connection_error: Called when a connection error occurs.
    """

    Settings = DeepgramFluxTTSSettings
    _settings: Settings

    # Audio is always requested as linear16 (raw PCM), the format Pipecat
    # pipelines use internally.
    SUPPORTED_SAMPLE_RATES = (8000, 16000, 24000, 32000, 44100, 48000)

    # Settings Flux can change on an open connection, via `Configure`. Every
    # other setting is a query parameter, fixed for the life of the connection.
    _CONFIGURE_FIELDS = frozenset({"speed"})

    def __init__(
        self,
        *,
        mip_opt_out: bool | None = None,
        tag: list[str] | None = None,
        text_aggregation_mode: TextAggregationMode = TextAggregationMode.TOKEN,
        settings: Settings,
        **kwargs,
    ):
        """Initialize the Deepgram Flux TTS base service.

        Args:
            mip_opt_out: Opt out of the Deepgram Model Improvement Program. See
                https://dpgr.am/deepgram-mip for pricing impacts before setting to True.
            tag: Tags to label requests for identification during usage reporting.
            text_aggregation_mode: How to aggregate incoming text before synthesis.
                Defaults to ``TextAggregationMode.TOKEN``, streaming LLM tokens
                straight to Flux for the lowest latency.
            settings: Fully resolved settings instance (built by concrete subclass).
            **kwargs: Additional arguments passed to the parent TTSService (e.g.
                ``sample_rate``).
        """
        # Deepgram passes the voice identifier as its `model` query parameter,
        # so keep `model` in sync with `voice` for metrics.
        settings.model = settings.voice

        super().__init__(
            pause_frame_processing=True,
            push_stop_frames=False,
            push_start_frame=True,
            text_aggregation_mode=text_aggregation_mode,
            # Flux never inserts or strips whitespace between Speak messages,
            # so consecutive sentences would otherwise glue together. Applies
            # in sentence mode only; when streaming tokens, the LLM's own
            # whitespace is used as-is.
            append_trailing_space=True,
            settings=settings,
            **kwargs,
        )

        self._mip_opt_out = mip_opt_out
        self._tag = tag or []
        # A turn ID exists before the first Speak, even for a reply with only a tool call.
        self._speaking_contexts: set[str] = set()
        self._interrupt_sent = False
        self._pending_interrupts: deque[str | None] = deque()
        self._held_flush_probes: list[PipelineFlushFrame] = []
        self._flush_hold_task: asyncio.Task | None = None
        self._reset_playback_state()

    def _reset_playback_state(self):
        """Forget the audio played and the interrupts sent on the connection."""
        self._audio_pushed_s = 0.0
        self._playout_ends_at = 0.0
        self._last_interrupt_offset_ms = 0
        self._played: _PlayedContext | None = None
        self._pending_interrupts.clear()

    def can_generate_metrics(self) -> bool:
        """Check if the service can generate metrics.

        Returns:
            True, as Deepgram Flux TTS supports metrics generation.
        """
        return True

    @property
    def supports_processing_metrics(self) -> bool:
        """Whether this service has a meaningful processing-time metric.

        False: ``run_tts`` sends the text and returns, and audio arrives later
        on the receive task, so there is no synthesis inside the measured
        window.
        """
        return False

    # ------------------------------------------------------------------
    # Abstract transport interface — implemented by each concrete subclass
    # ------------------------------------------------------------------

    @abstractmethod
    async def _transport_send_json(self, message: dict):
        """Serialize and send a JSON control message over the transport."""
        pass

    @abstractmethod
    def _transport_is_active(self) -> bool:
        """Return True if the transport connection is currently active."""
        pass

    @abstractmethod
    async def _connect(self):
        """Establish the transport connection."""
        pass

    @abstractmethod
    async def _disconnect(self):
        """Tear down the transport connection."""
        pass

    # ------------------------------------------------------------------
    # Service lifecycle
    # ------------------------------------------------------------------

    async def setup(self, setup: FrameProcessorSetup):
        """Set up the service and connect.

        Args:
            setup: Configuration object containing setup parameters.
        """
        await super().setup(setup)
        await self._connect()

    async def stop(self, frame: EndFrame):
        """Stop the service on a graceful end.

        Args:
            frame: The end frame.
        """
        await super().stop(frame)
        await self._disconnect()

    async def cancel(self, frame: CancelFrame):
        """Cancel the service immediately.

        Disconnecting here is the prompt teardown: the receive loop runs
        independently of the audio-context task, so it keeps reading from Flux
        until the connection is closed.

        Args:
            frame: The cancel frame.
        """
        await super().cancel(frame)
        await self._disconnect()

    async def cleanup(self):
        """Release the connection at teardown."""
        await super().cleanup()
        await self._disconnect()

    # ------------------------------------------------------------------
    # Connection helpers
    # ------------------------------------------------------------------

    def _validate_sample_rate(self):
        """Warn if the pipeline sample rate is one Flux doesn't synthesize."""
        if self.sample_rate not in self.SUPPORTED_SAMPLE_RATES:
            logger.warning(
                f"{self}: sample rate {self.sample_rate} is not supported. "
                f"Supported rates: {self.SUPPORTED_SAMPLE_RATES}."
            )

    def _build_query_string(self) -> str:
        """Build query string from current settings and init-only connection config."""
        params = [
            f"model={self._settings.voice}",
            "encoding=linear16",
            f"sample_rate={self.sample_rate}",
        ]

        if self._settings.speed is not None:
            params.append(f"speed={self._settings.speed}")

        if self._settings.expressivity is not None:
            params.append(f"expressivity={self._settings.expressivity}")

        if self._settings.normalize_volume is not None:
            params.append(f"normalize_volume={str(self._settings.normalize_volume).lower()}")

        if self._mip_opt_out is not None:
            params.append(f"mip_opt_out={str(self._mip_opt_out).lower()}")

        # Add tag parameters (can have multiple)
        for tag_value in self._tag:
            params.append(urlencode({"tag": tag_value}))

        return "&".join(params)

    # ------------------------------------------------------------------
    # Settings
    # ------------------------------------------------------------------

    async def _update_settings(self, delta: TTSSettings) -> dict[str, Any]:
        """Apply a settings delta.

        A speed change is sent to Flux with a ``Configure`` message. Every other
        setting is a query parameter, so a change reconnects.

        Args:
            delta: A :class:`TTSSettings` (or ``Settings``) delta.

        Returns:
            Dict mapping changed field names to their previous values.
        """
        changed = await super()._update_settings(delta)

        # Deepgram uses voice as the model, so keep them in sync for metrics
        if "voice" in changed:
            self._settings.model = self._settings.voice
            self._sync_model_name_to_metrics()

        if changed.keys() - self._CONFIGURE_FIELDS:
            await self._disconnect()
            await self._connect()
        elif changed:
            await self._send_configure()

        return changed

    async def _send_configure(self):
        """Apply the current speed to the open connection with a Configure message."""
        if not self._transport_is_active():
            return

        # Flux's own default is 1.0, so clearing the setting restores that rate
        # explicitly — there is no way to ask Flux to forget a configured speed.
        speed = self._settings.speed if self._settings.speed is not None else 1.0

        try:
            await self._transport_send_json({"type": "Configure", "speed": speed})
        except Exception as e:
            logger.error(f"{self} error sending Configure message: {e}")

    # ------------------------------------------------------------------
    # Turn lifecycle
    # ------------------------------------------------------------------

    async def push_frame(self, frame: Frame, direction: FrameDirection = FrameDirection.DOWNSTREAM):
        """Track the audio and assistant text sent downstream for barge-in.

        A pipeline flush started after an interruption is held here until Flux
        says which words were played and the context is corrected, so whoever
        flushes before running the LLM (e.g. RTVI's ``send-text``) sees only
        the words the user heard.

        Args:
            frame: The frame to push.
            direction: The direction of frame flow in the pipeline.
        """
        if direction == FrameDirection.DOWNSTREAM:
            if isinstance(frame, (TTSAudioRawFrame, TTSTextFrame)) and frame.context_id:
                if not self._played or self._played.context_id != frame.context_id:
                    context = self._tts_contexts.get(frame.context_id)
                    interruptible = context.interruptible if context else True
                    self._played = _PlayedContext(frame.context_id, interruptible)
            if isinstance(frame, TTSAudioRawFrame):
                duration = frame.num_frames / frame.sample_rate
                self._audio_pushed_s += duration
                self._playout_ends_at = max(monotonic(), self._playout_ends_at) + duration
            elif isinstance(frame, TTSTextFrame) and self._played and frame.append_to_context:
                prefix = " ".join(frame.text.split())
                if prefix and not self._played.prefix:
                    self._played.prefix = prefix
            elif (
                isinstance(frame, PipelineFlushFrame)
                and not frame.returning
                and any(self._pending_interrupts)
            ):
                self._hold_flush_probe(frame)
                return
        await super().push_frame(frame, direction)

    def _hold_flush_probe(self, probe: PipelineFlushFrame):
        """Hold a flush probe until Flux's correction is on its way to the context.

        Why: Flux reports no word timestamps, so each sentence reaches the
        context whole, when its audio starts playing. After a barge-in the
        context still holds the words the user never heard, until Flux says
        which were played, about a network round trip later. (Services with
        word timestamps don't need this: their words reach the context only
        as they play, so it is right as soon as the interruption happens.)

        A voice barge-in gives Flux that time: the LLM runs only once the user
        stops talking. Text typed by the user does not. When a client sends
        RTVI ``send-text`` while the bot is speaking, ``RTVIProcessor``:

        1. interrupts the bot,
        2. calls ``PipelineWorker.flush_pipeline()``, which sends a
           ``PipelineFlushFrame`` through the pipeline and returns once it
           comes out the end,
        3. adds the user's text to the context and runs the LLM.

        Without the hold, step 3 runs on the unheard words before Flux answers.

        Holding that frame here until Flux answers, and pushing it right after
        the correction, makes the flush return only once the context holds
        just the words that were played. Only its first trip down is held;
        by its trip back there is nothing left to wait for.
        """
        self._held_flush_probes.append(probe)
        if not self._flush_hold_task:
            self._flush_hold_task = self.create_task(
                self._release_flush_probes_on_timeout(), f"{self}::flush_hold"
            )

    async def _release_flush_probes_on_timeout(self):
        """Let held probes go if Flux hasn't answered in time."""
        await asyncio.sleep(_FLUSH_HOLD_TIMEOUT_S)
        self._flush_hold_task = None
        # A correction this late would land after the turn that needed it.
        self._pending_interrupts = deque(None for _ in self._pending_interrupts)
        await self._release_flush_probes()

    async def _release_flush_probes(self):
        # Taken before awaiting, so a probe held meanwhile waits for its own release.
        probes, self._held_flush_probes = self._held_flush_probes, []
        task, self._flush_hold_task = self._flush_hold_task, None
        if task:
            await self.cancel_task(task)
        for probe in probes:
            await super().push_frame(probe)

    async def _release_settled_flush_probes(self):
        """Let held probes go once Flux has answered every Interrupt that owed a correction."""
        if self._held_flush_probes and not any(self._pending_interrupts):
            await self._release_flush_probes()

    async def on_audio_context_interrupted(self, context_id: str):
        """Cancel the turn on the Flux connection when the user barges in.

        Flux's ``Interrupt`` message ends the active turn without closing the
        connection, so the cross-turn acoustic state survives a barge-in.

        Args:
            context_id: The ID of the audio context that was interrupted.
        """
        self._speaking_contexts.discard(context_id)
        played = self._played
        await self._send_interrupt(
            played.prefix if played and played.context_id == context_id else None
        )
        await super().on_audio_context_interrupted(context_id)

    async def _handle_interruption(self, frame: InterruptionFrame, direction: FrameDirection):
        context_id = self._turn_context_id
        self._interrupt_sent = False
        await super()._handle_interruption(frame, direction)
        # A timed-out turn no longer has a playback context to interrupt.
        if context_id is not None and context_id != self._turn_context_id:
            self._speaking_contexts.discard(context_id)
        # Flux generates faster than real time, so a turn it has finished can
        # still be playing; it still reports which of its words were played.
        # Speech that must not be interrupted is left to play out.
        played = self._played
        if (
            not self._interrupt_sent
            and played
            and played.interruptible
            and self._playback_backlog_s() > 0
        ):
            await self._send_interrupt(played.prefix)

    def _playback_backlog_s(self) -> float:
        return max(0.0, self._playout_ends_at - monotonic())

    async def _send_interrupt(self, spoken_prefix: str | None):
        """Send Interrupt with how much audio has played, to learn which words were heard."""
        self._interrupt_sent = True
        if not self._transport_is_active():
            return
        offset_ms = int((self._audio_pushed_s - self._playback_backlog_s()) * 1000)
        message: dict[str, Any] = {"type": "Interrupt"}
        # Flux ignores a non-advancing offset, but a bare Interrupt still cancels speech.
        advances = offset_ms > self._last_interrupt_offset_ms
        if advances:
            message["playback_offset"] = {"type": "time_ms", "value": offset_ms}
            logger.debug(f"{self}: interrupt with playback offset {offset_ms}ms")
        self._pending_interrupts.append(spoken_prefix if advances else None)
        try:
            await self._transport_send_json(message)
            if advances:
                self._last_interrupt_offset_ms = offset_ms
        except Exception as e:
            self._pending_interrupts.pop()
            logger.error(f"{self} error sending Interrupt message: {e}")

    async def on_audio_context_completed(self, context_id: str):
        """Retire speech ownership when playback and the LLM turn have both ended."""
        # Playback can time out before more audio arrives in the current turn.
        if context_id != self._turn_context_id:
            self._speaking_contexts.discard(context_id)
        await super().on_audio_context_completed(context_id)

    async def on_turn_context_completed(self):
        """Retire speech ownership when the completed turn has no playback context."""
        context_id = self._turn_context_id
        await super().on_turn_context_completed()
        if context_id is not None and not self.audio_context_available(context_id):
            self._speaking_contexts.discard(context_id)

    async def flush_audio(self, context_id: str | None = None):
        """Flush any pending audio synthesis by sending a Flush message.

        This ends the active turn: the server generates any remaining audio
        and reports the turn's ``SpeechMetadata``.
        """
        if self._transport_is_active():
            try:
                await self._transport_send_json({"type": "Flush"})
            except Exception as e:
                logger.error(f"{self} error sending Flush message: {e}")

    @traced_tts
    async def run_tts(self, text: str, context_id: str) -> AsyncGenerator[Frame | None, None]:
        """Generate speech from text using Deepgram Flux.

        Args:
            text: The text to synthesize into speech.
            context_id: The context ID for tracking audio frames.

        Yields:
            Frame: Audio frames containing the synthesized speech, plus start/stop frames.
        """
        try:
            if not self._transport_is_active():
                # Full disconnect/connect cycle: after a server-initiated close
                # (e.g. Flux's one-hour session cap) the transport's receive
                # task has completed but is still set, so a plain _connect()
                # would not restart the receive loop.
                await self._disconnect()
                await self._connect()

                if not self._transport_is_active():
                    yield ErrorFrame(error=f"{self} is not connected")
                    return

            first_speak = context_id not in self._speaking_contexts
            self._speaking_contexts.add(context_id)
            sent = False
            try:
                # The receive task can see this audio before the send returns.
                await self._transport_send_json({"type": "Speak", "text": text})
                sent = True
            finally:
                if first_speak and not sent:
                    self._speaking_contexts.discard(context_id)

            await self.start_tts_usage_metrics(text)

            # The audio frames will be handled by the receive task
            yield None
        except Exception as e:
            yield ErrorFrame(error=f"Unknown error occurred: {e}")

    # ------------------------------------------------------------------
    # Message handling
    # ------------------------------------------------------------------

    async def _handle_audio(self, audio: bytes):
        """Append a chunk of synthesized audio to the active audio context.

        Binary audio carries no speech_id. Use playback order to choose its
        context, and require a Speak for that context. An LLM reply can have a
        turn ID before any text reaches synthesis, including tool-only replies.
        """
        ctx_id = self.get_active_audio_context_id()
        if ctx_id is None or ctx_id not in self._speaking_contexts:
            return
        frame = TTSAudioRawFrame(audio, self.sample_rate, 1, context_id=ctx_id)
        await self.append_to_audio_context(ctx_id, frame)

    async def _handle_speech_interrupted(self, msg: dict[str, Any]):
        """Rebase the playout clock and correct the assistant's interrupted message."""
        prefix = self._pending_interrupts.popleft() if self._pending_interrupts else None
        audio_played_ms = msg.get("audio_played_ms")
        text_spoken = msg.get("text_spoken")
        logger.debug(
            f"{self}: speech interrupted at {audio_played_ms}ms; text_spoken={text_spoken!r}"
        )
        if isinstance(audio_played_ms, (int, float)):
            self._audio_pushed_s = audio_played_ms / 1000
            self._playout_ends_at = 0.0
        if not prefix or not isinstance(text_spoken, str):
            return

        spoken = text_spoken.strip()
        # Flux reports whole words only, so nothing reported doesn't mean
        # nothing was heard (e.g. a long token without spaces partly played).
        if not spoken:
            return

        def transform(messages: list[LLMContextMessage]) -> list[LLMContextMessage]:
            for index in range(len(messages) - 1, -1, -1):
                message = messages[index]
                if not isinstance(message, dict) or message.get("role") != "assistant":
                    continue
                content = message.get("content")
                if not isinstance(content, str):
                    continue
                if " ".join(content.split()).startswith(prefix):
                    replacement = cast(LLMContextMessage, {**message, "content": spoken})
                    return messages[:index] + [replacement] + messages[index + 1 :]
                break
            return messages

        await self.push_frame(LLMMessagesTransformFrame(transform))

    async def _handle_message(self, msg: dict[str, Any]):
        """Handle a JSON control message from Flux."""
        msg_type = msg.get("type")

        if msg_type == "Connected":
            self._reset_playback_state()
            await self._release_flush_probes()
            logger.debug(
                f"{self}: connected (request_id: {msg.get('request_id')}, "
                f"model: {msg.get('model_name')})"
            )
        elif msg_type == "SpeechStarted":
            logger.trace(f"Received SpeechStarted: {msg}")
        elif msg_type == "Flushed":
            # Not end-of-turn: Flux acknowledges the flush and may still send
            # audio afterwards. SpeechMetadata is the definitive end-of-turn
            # signal.
            logger.trace(f"Received Flushed: {msg}")
        elif msg_type == "SpeechMetadata":
            # Sent once per turn after all of its audio.
            logger.debug(
                f"{self}: speech complete (speech_id: {msg.get('speech_id')}, "
                f"duration: {msg.get('audio_duration_ms')}ms, "
                f"billable characters: {msg.get('billable_character_count')})"
            )
            ctx_id = self.get_active_audio_context_id()
            if ctx_id is None or ctx_id not in self._speaking_contexts:
                return
            # A previous turn's completion can still be in flight. An open spoken
            # turn can resume audio after its playback queue drains.
            if ctx_id != self._turn_context_id:
                self._speaking_contexts.discard(ctx_id)
            await self.append_to_audio_context(ctx_id, TTSStoppedFrame(context_id=ctx_id))
            await self.remove_audio_context(ctx_id)
        elif msg_type == "SpeechInterrupted":
            await self._handle_speech_interrupted(msg)
            await self._release_settled_flush_probes()
        elif msg_type == "SessionMetadata":
            logger.debug(f"{self}: session totals: {msg}")
        elif msg_type == "ConfigureSuccess":
            logger.debug(f"{self}: configuration applied: {msg.get('applied')}")
        elif msg_type == "ConfigureFailure":
            # Non-fatal: synthesis continues with the previous configuration, so
            # application code decides what a rejected settings update means for
            # the conversation.
            error_msg = (
                f"{self} configuration rejected {msg.get('code')} "
                f"({msg.get('field')}={msg.get('value')}): "
                f"{msg.get('description', 'Unknown failure')}"
            )
            await self.push_error(error_msg=error_msg)
        elif msg_type == "Warning":
            code = msg.get("code")
            if code in _IGNORED_INTERRUPT_WARNINGS and self._pending_interrupts:
                self._pending_interrupts.popleft()
                await self._release_settled_flush_probes()
            if code == "NO_ACTIVE_SPEECH":
                # Routine: an audio context outlives the turn that filled it, so
                # a barge-in late in playback sends an Interrupt the server has
                # nothing left to cancel.
                logger.trace(f"{self}: no active turn to interrupt")
            else:
                logger.warning(
                    f"{self} warning {code}: {msg.get('description', 'Unknown warning')}"
                )
        elif msg_type == "Error":
            error_msg = f"{self} error {msg.get('code')}: {msg.get('description', 'Unknown error')}"
            logger.error(error_msg)
            await self.push_error(error_msg=error_msg)
        else:
            logger.debug(f"Received unknown message type: {msg}")
