#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""The harness's connection to the bot under test.

:class:`EvalClient` runs the eval pipeline, a Pipecat pipeline acting as an
RTVI client: it waits for the bot to listen, connects, completes the
handshake, sends the user's turns (text, synthesized speech, a recording,
DTMF keys, an image), records the conversation, and tears down. The bot's
output reaches the rest of the harness as events on the stream the client
is given. In a simulation the pipeline also carries the persona LLM, which
answers the bot on its own.
"""

import asyncio
import base64
import mimetypes
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import cast
from urllib.parse import urlsplit

from loguru import logger
from pydantic import BaseModel, Field
from websockets.asyncio.client import ClientConnection
from websockets.exceptions import ConnectionClosed, InvalidHandshake

import pipecat.processors.frameworks.rtvi.models as RTVI
from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.audio.vad.vad_analyzer import VADParams
from pipecat.evals.audio import load_user_audio
from pipecat.evals.client_transport import EvalClientRecorder, EvalClientTransport
from pipecat.evals.events import EvalEventStream
from pipecat.evals.persona import EvalPersona
from pipecat.evals.results import EvalTrace
from pipecat.evals.serializer import (
    EVAL_CANCEL_MESSAGE_TYPE,
    EVAL_CONFIGURE_MESSAGE_TYPE,
    EVAL_CONTEXT_MESSAGE_TYPE,
    EVAL_IMAGE_MESSAGE_TYPE,
    EVAL_SCENARIO_MESSAGE_TYPE,
    EVAL_STT_SAMPLE_RATE,
    EvalClientSerializer,
    EvalConnectionFlags,
)
from pipecat.evals.session import DEFAULT_BOT_READY_TIMEOUT_S, EvalSessionParams
from pipecat.evals.start_url import EvalStartError, is_local_url, is_start_url, start_session
from pipecat.evals.tts import CachingTTSService, tts_sample_rate
from pipecat.frames.frames import (
    DataFrame,
    EndFrame,
    ErrorFrame,
    Frame,
    InputTransportMessageFrame,
    InterruptionFrame,
    LLMConfigureOutputFrame,
    LLMContextFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
    LLMUpdateSettingsFrame,
    OutputTransportMessageUrgentFrame,
    TranscriptionFrame,
    TTSAudioRawFrame,
    TTSSpeakFrame,
    TTSStartedFrame,
    TTSStoppedFrame,
    TTSTextFrame,
    UserTurnCompletionFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.pipeline.capabilities import BotCapabilities
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineParams, PipelineWorker
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    LLMAssistantAggregator,
    LLMUserAggregator,
    LLMUserAggregatorParams,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.services.settings import LLMSettings
from pipecat.services.stt_service import SegmentedSTTService, STTService
from pipecat.transports.websocket.client import WebsocketClientParams
from pipecat.turns.user_turn_strategies import FilterIncompleteUserTurnStrategies
from pipecat.workers.runner import WorkerRunner

# The default, at the name the deprecated ``pipecat.evals.harness`` re-exports.
BOT_READY_TIMEOUT_S = DEFAULT_BOT_READY_TIMEOUT_S
# How long a segment's transcription waits for each other jury ear's transcript of it.
JURY_EAR_TIMEOUT_S = 15.0


def _close_description(websocket: ClientConnection) -> str:
    """How the bot closed the connection, with its close code and reason when it sent them."""
    if websocket.close_code is None:
        return "the bot closed the connection before bot-ready"
    reason = f" {websocket.close_reason}" if websocket.close_reason else ""
    return f"the bot closed the connection before bot-ready ({websocket.close_code}{reason})"


@dataclass
class _BotSegmentTranscriptionFrame(TranscriptionFrame):
    """A transcription of one segment of the bot's speech, with when that audio began.

    Parameters:
        segment_started_at: Monotonic time the segment's speech was first heard.
        jury: The other jury ears' transcripts of the segment, by label;
            ``None`` without a jury or on the segment's later frames.
    """

    segment_started_at: float = 0.0
    jury: dict[str, str] | None = None


@dataclass
class _BotSegmentTranscribedFrame(DataFrame):
    """Closes a segment's transcription run, whatever it yielded.

    Sent after the run's frames, it reaches the sink once the aggregator has
    taken them in, so the sink reports the segment as accounted for only
    then: a transcript that opens a turn of its own has opened it by the time
    this frame passes. Uninterruptible because a transcript that opens a turn
    also raises an interruption, which flushes the queued frames behind it.

    Parameters:
        segment_started_at: Monotonic time the segment's speech was first heard.
        jury: The other jury ears' transcripts of a segment the first ear
            heard nothing in, by label; else ``None``.
    """

    interruptible: bool = field(default=False, init=False)
    segment_started_at: float = 0.0
    jury: dict[str, str] | None = None


class _JuryEar:
    """An extra ear of a transcription jury: an STT that transcribes each segment out of band.

    It sits in the pipeline beside the first ear and segments the bot's speech
    on the same VAD reports, but its transcripts go no further than
    :meth:`heard`: the first ear's transcripts alone make the bot's turns, and
    carry this ear's text for the same segment along (see
    :func:`_tag_bot_segments`).
    """

    def __init__(self, label: str, stt: SegmentedSTTService):
        """Initialize the ear, taking over the STT's transcription runs.

        Args:
            label: The ear's label, its service.
            stt: The ear's segmented STT.
        """
        self.label = label
        self.stt = stt
        self._heard: asyncio.Queue[tuple[int, str]] = asyncio.Queue()
        self._ahead: tuple[int, str] | None = None
        self._segments = 0
        run_stt = stt.run_stt

        async def heard_run_stt(audio: bytes):
            self._segments += 1
            segment = self._segments
            texts: list[str] = []
            try:
                async for frame in run_stt(audio):
                    if isinstance(frame, TranscriptionFrame):
                        # The frame never reaches the service's push_frame, so apply
                        # its configured text transforms (e.g. redaction) here.
                        transform = getattr(stt, "_transform_transcription", None)
                        if transform is not None:
                            await transform(frame)
                        if frame.text.strip():
                            texts.append(frame.text.strip())
                    elif isinstance(frame, ErrorFrame):
                        yield frame
            finally:
                self._heard.put_nowait((segment, " ".join(texts)))

        stt.run_stt = heard_run_stt  # type: ignore[method-assign]

    async def heard(self, segment: int, timeout: float = JURY_EAR_TIMEOUT_S) -> str:
        """The ear's transcript of the ``segment``-th segment, or ``""`` if it gives none in time.

        Args:
            segment: The segment's number, from 1, in the order the VAD ended them.
            timeout: Seconds to wait for the ear's transcript.
        """
        deadline = time.monotonic() + timeout
        while True:
            if self._ahead is not None:
                result, self._ahead = self._ahead, None
            else:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return ""
                try:
                    result = await asyncio.wait_for(self._heard.get(), remaining)
                except TimeoutError:
                    logger.warning(f"jury: {self.label} gave no transcript of segment {segment}")
                    return ""
            number, text = result
            if number == segment:
                return text
            if number > segment:
                self._ahead = result
                return ""


def _tag_bot_segments(
    stt: SegmentedSTTService, starts: "deque[float]", jury: list[_JuryEar] | None = None
) -> None:
    """Have the STT's transcriptions carry when their segment's audio began.

    A segmented STT transcribes each speech segment on its own, in order, once
    the segment ends, and its transcript can land seconds after the audio it
    came from. The gate ahead of it records when each segment began, one entry
    per segment as it ends, and this pairs each transcription run with the
    matching entry, so a transcript is attributed by its audio's time and not
    by its arrival. A run that yields no transcription still takes its entry,
    which keeps the pairing exact, and every run ends with a
    :class:`_BotSegmentTranscribedFrame`, so the sink can tell when nothing
    is left to transcribe.

    With a ``jury``, a run waits for each other ear's transcript of the same
    segment and carries them on its first transcription, or on its closing
    frame when it yields none.

    Args:
        stt: The bot-speech STT in the harness pipeline.
        starts: The gate's record of segment starts, oldest first.
        jury: The other ears of a transcription jury, or ``None``.
    """
    run_stt = stt.run_stt
    segments = 0

    def tagged(frame: Frame | None, started_at: float) -> Frame | None:
        if not isinstance(frame, TranscriptionFrame):
            return frame
        # Every field the frame was built with, so none is dropped.
        return _BotSegmentTranscriptionFrame(
            **{f.name: getattr(frame, f.name) for f in fields(TranscriptionFrame) if f.init},
            segment_started_at=started_at,
        )

    async def tagged_run_stt(audio: bytes):
        nonlocal segments
        segments += 1
        started_at = starts.popleft() if starts else time.monotonic()
        logger.debug(f"bot speech: transcribing a segment ({len(starts)} start(s) left recorded)")
        if not jury:
            try:
                async for frame in run_stt(audio):
                    yield tagged(frame, started_at)
            finally:
                yield _BotSegmentTranscribedFrame(segment_started_at=started_at)
            return

        frames = [tagged(frame, started_at) async for frame in run_stt(audio)]
        heard = {ear.label: await ear.heard(segments) for ear in jury}
        closing = _BotSegmentTranscribedFrame(segment_started_at=started_at)
        first = next((f for f in frames if isinstance(f, _BotSegmentTranscriptionFrame)), None)
        if first is not None:
            first.jury = heard
        else:
            closing.jury = heard
        for frame in frames:
            yield frame
        yield closing

    stt.run_stt = tagged_run_stt  # type: ignore[method-assign]


class _BotSpeechGate(FrameProcessor):
    """Between the bot-speech STT and the turn aggregator: after an interrupting send, only the bot's reply gets through.

    The aggregator's VAD reports the bot's speech segments upstream, past this
    gate, to the STT; the gate notes when each began and, as each ends, hands
    the start to the STT's tagging (see :func:`_tag_bot_segments`) and tells
    the stream a segment awaits transcription. An ordinary send waits for the
    bot's speech to be transcribed first, so nothing of it is in flight. A send
    that talks over the bot cannot wait, and the bot goes on speaking until it
    notices the user: a tagged transcript whose segment began before the bot
    started speaking again is the bot finishing what it was saying, however
    late it lands, and is dropped here so it cannot pass for the reply or be
    folded into it. A turn that sends nothing drops the same way what the bot
    says before it starts speaking again.

    Both need a segmented STT, which transcribes one segment at a time, so the
    client accepts no other.
    """

    def __init__(self, stream: EvalEventStream, trace: EvalTrace, starts: "deque[float]"):
        """Initialize the gate.

        Args:
            stream: The event stream, for when the user's input was sent.
            trace: The run's trace, for what the gate drops.
            starts: Where the start of each ended segment goes, for the STT's
                tagging.
        """
        super().__init__()
        self._stream = stream
        self._trace = trace
        self._starts = starts
        self._segment_started_at: float | None = None

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        if isinstance(frame, VADUserStartedSpeakingFrame):
            logger.debug(f"bot speech: segment began ({direction.name})")
            self._segment_started_at = time.monotonic()
            self._stream.bot_segment_started()
        elif isinstance(frame, VADUserStoppedSpeakingFrame):
            logger.debug(f"bot speech: segment ended ({direction.name})")
            self._starts.append(self._segment_started_at or time.monotonic())
            self._segment_started_at = None
            self._stream.bot_segment_ended()
        elif isinstance(frame, _BotSegmentTranscriptionFrame):
            if self._before_reply(frame.segment_started_at):
                self._trace.log(f"discard: bot speech from before the turn's reply {frame.text!r}")
                return
            if frame.jury:
                self._stream.jury_heard(frame.jury)
        elif isinstance(frame, _BotSegmentTranscribedFrame) and frame.jury:
            if not self._before_reply(frame.segment_started_at):
                self._stream.jury_heard(frame.jury)
        await self.push_frame(frame, direction)

    def _before_reply(self, segment_started_at: float) -> bool:
        """Whether a segment began before the bot's reply to an interrupting send."""
        talked_over_until = self._stream.talked_over_until
        return talked_over_until is not None and segment_started_at < talked_over_until


class _BotFrameSink(FrameProcessor):
    """Where the bot's output stops and the user's turns start.

    The bot's RTVI messages become events on the stream and go no further. The
    user's turns are injected here, past the bot's side of the pipeline, so
    an interruption there cannot drop them.

    Two rules apply. The aggregator's interruption, raised when the bot
    speaks, stops here for a scripted turn (it would flush the user audio
    being sent) and passes for a persona (a caller who hears the bot keep
    talking stops). And the persona answers from here: in text mode it hears
    each finished bot response through the sink, in audio mode the aggregator
    hands it the bot's turn; either way nothing reaches it once it hung up.

    Once the persona has hung up, its LLM no longer marks the bot's turns
    complete. The sink marks the closing turn complete in its place once the
    bot reports it stopped speaking, so a pause between two of the bot's
    sentences doesn't end it.
    """

    def __init__(
        self,
        stream: EvalEventStream,
        *,
        persona: EvalPersona | None = None,
        persona_hears: bool = False,
    ):
        """Initialize the sink.

        Args:
            stream: Where the bot's RTVI messages go as events.
            persona: The simulated caller, else ``None``.
            persona_hears: Whether the persona hears the bot's responses through
                the sink (text mode, with no aggregator to hand it the turn).
        """
        super().__init__()
        self._stream = stream
        self._persona = persona
        self._persona_hears = persona_hears and persona is not None
        # The closing turn's latest inference, marked complete once the bot
        # stopped speaking.
        self._closing_inference: LLMContextFrame | None = None

    async def inject(self, frame: Frame) -> None:
        """Push a user turn into the pipeline, past the bot's side.

        Args:
            frame: The frame to push (a ``TTSSpeakFrame``, or a spoken recording's
                TTS-bracketed frames).
        """
        await self.push_frame(frame)

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        # The bot's side arrives downstream, from the input transport. What
        # travels upstream is the user side's own (a persona's function call, a
        # TTS's lifecycle), not bot output, and passes through as is.
        if direction != FrameDirection.DOWNSTREAM:
            await self.push_frame(frame, direction)
            return
        if isinstance(frame, InputTransportMessageFrame):
            # The bot's RTVI messages become events and stop here. Everything
            # downstream of the sink speaks for the user (a persona LLM, the
            # user TTS, the output) and must never take them as its own input.
            event = self._stream.rtvi_message_to_event(frame.message)
            if event is not None:
                await self._stream.append(event)
                if self._persona_hears and self._persona is not None:
                    await self._answer(self._persona.hear(event))
                await self._maybe_complete_closing_turn()
            return
        # Not one of the bot's RTVI messages, but activity on its side all the same.
        self._stream.touch()
        if isinstance(frame, _BotSegmentTranscribedFrame):
            self._stream.bot_segment_transcribed()
            return
        if isinstance(frame, InterruptionFrame) and self._persona is None:
            return
        elif isinstance(frame, LLMContextFrame):
            # The aggregator handing the persona the bot's turn (audio mode).
            if self._persona is not None and self._persona.hung_up:
                self._closing_inference = frame
                await self._maybe_complete_closing_turn()
                return
            await self._answer(frame)
            return
        await self.push_frame(frame, direction)

    async def _answer(self, frame: LLMContextFrame | None) -> None:
        """Push the frame that has the persona answer, unless there is none or it hung up."""
        if frame is None or self._persona is None or self._persona.hung_up:
            return
        # Noted before the push, so a reply can't finish before it is owed.
        self._stream.persona_asked()
        await self.push_frame(frame)

    async def _maybe_complete_closing_turn(self) -> None:
        """Mark the closing turn complete for the persona once the bot stopped speaking."""
        if self._closing_inference is None or self._stream.bot_speaking:
            return
        frame, self._closing_inference = self._closing_inference, None
        await self.push_frame(
            UserTurnCompletionFrame(kind="complete", context_frame_id=frame.id),
            FrameDirection.UPSTREAM,
        )


# The event the relay appends for each response the persona completes, and the
# one the client appends when the bot ends the call by closing the connection.
PERSONA_TURN_EVENT = "persona_turn"
BOT_ENDED_EVENT = "bot_ended"
# The harness's own pipeline reported an error: a service in it (the persona
# LLM, the user TTS, the bot STT) failed, not the bot.
HARNESS_ERROR_EVENT = "harness_error"


class _PersonaTurnRelay(FrameProcessor):
    """Sends the persona's replies to the bot and reports each one as a turn.

    In text mode a whole reply goes to the bot as one ``send-text``; in audio
    mode the user TTS has already spoken it and this only logs the text. A
    reply with words in it is one ``persona_turn`` event, up to where the
    bot's speech cut it off if it did; a reply that only calls ``end_call``,
    or that the bot's speech cut off before a word went out, is not a turn.

    The persona's ``end_call`` event follows the turn of the reply that made
    the call: in audio mode the reply is still being spoken when the persona
    calls it.
    """

    def __init__(
        self, text_turn_message: Callable[[str], dict], trace: EvalTrace, stream: EvalEventStream
    ):
        """Initialize the relay.

        Args:
            text_turn_message: Builds the RTVI ``send-text`` message for a turn.
            trace: The run's trace.
            stream: Where the persona's turns are counted.
        """
        super().__init__()
        self._text_turn_message = text_turn_message
        self._trace = trace
        self._stream = stream
        self._text: list[str] = []
        # What the persona said in the current response: the one text turn, or
        # the sentences the user TTS spoke.
        self._spoken: list[str] = []
        # Whether a response is on its way to the bot, and the end_call event
        # held until it has gone out.
        self._replying = False
        self._end_call: dict | None = None

    async def end_call(self, event: dict) -> None:
        """Append the persona's ``end_call`` event once the response in progress has gone out.

        Args:
            event: The ``end_call`` event.
        """
        if self._replying:
            self._end_call = event
        else:
            await self._stream.append(event)

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        self._stream.touch()
        if isinstance(frame, LLMFullResponseStartFrame):
            self._text = []
            self._spoken = []
            self._replying = True
        elif isinstance(frame, InterruptionFrame):
            # The bot heard what the user TTS spoke before the cut; a text-mode
            # reply is sent only once it is complete.
            self._text = []
            await self._end_reply()
        elif isinstance(frame, LLMTextFrame) and frame.skip_tts:
            self._text.append(frame.text)
        elif isinstance(frame, LLMFullResponseEndFrame):
            text = "".join(self._text).strip()
            self._text = []
            if frame.skip_tts and text:
                self._trace.log(f"send: {text!r} (persona, text)")
                await self.push_frame(
                    OutputTransportMessageUrgentFrame(message=self._text_turn_message(text))
                )
                self._spoken.append(text)
            await self._end_reply()
        elif isinstance(frame, TTSTextFrame):
            self._trace.log(f"send: {frame.text!r} (persona, audio)")
            self._spoken.append(frame.text)
        await self.push_frame(frame, direction)

    async def _end_reply(self) -> None:
        """Append what went out of the reply as a turn, then the end_call event held for it."""
        self._stream.persona_answered()
        if self._spoken:
            await self._stream.append({"type": PERSONA_TURN_EVENT, "text": " ".join(self._spoken)})
        self._spoken = []
        self._replying = False
        if self._end_call is not None:
            await self._stream.append(self._end_call)
            self._end_call = None


class EvalClientParams(BaseModel):
    """What the scenario asks of the bot; the session derives it from its scenario.

    Parameters:
        bot_audio: Whether the bot speaks; in text mode it is asked to skip TTS
            at connect.
        user_audio: Whether the user's turns reach the bot as audio.
        user_speech: TTS config the user's turns are synthesized with, or
            ``None``; sets the user audio rate.
        capture_bot_audio: Whether the bot forwards its synthesized audio, for
            the ``response`` transcription or a persona that listens.
        capture_bot_images: Whether the bot reports the images it outputs.
        report_level: Function-call report level to ask of the bot, or ``None``
            for its default.
        vad_events: Whether to ask the bot for its raw VAD events.
        marker_events: Whether to ask the bot for the sideband markers its LLM
            emits.
        context: Messages the bot's context starts from, sent right after the
            handshake; empty sends nothing.
        scenario: The scenario's name, sent with ``bot_data``.
        bot_data: The scenario's data for the bot, sent after the context as
            an ``eval-scenario`` message; ``None`` sends nothing.
        trigger_disconnect: Whether the scenario itself asks a bot serving the
            server :class:`~pipecat.evals.transport.EvalTransport` to fire its
            ``on_client_disconnected`` handler when this connection ends; the
            run's :class:`~pipecat.evals.session.EvalSessionParams` can ask too.
    """

    bot_audio: bool = False
    user_audio: bool = False
    user_speech: dict | None = None
    capture_bot_audio: bool = False
    capture_bot_images: bool = False
    report_level: str | None = None
    vad_events: bool = False
    marker_events: bool = False
    context: list[dict] = Field(default_factory=list)
    scenario: str = ""
    bot_data: dict | None = None
    trigger_disconnect: bool = False


class EvalBotUnavailableError(Exception):
    """The bot refused the connection, closed it before ``bot-ready``, or can't carry the run's audio."""

    def __init__(self, kind: str, reason: str):
        """Initialize the error.

        Args:
            kind: The failure kind the run records: ``connect_failed`` when the
                bot refused the connection, ``closed_before_ready`` when it
                closed the connection before ``bot-ready``,
                ``audio_unsupported`` when its ``bot-ready`` reported that its
                transport is off for audio the run uses.
            reason: What happened, with the close code and reason when there
                was one.
        """
        super().__init__(reason)
        self.kind = kind


class EvalClient:
    """The eval pipeline that talks to the bot, and the user's sends into it.

    Built once per run: :meth:`wait_for_bot`, :meth:`start`, :meth:`handshake`,
    the turns (:meth:`send_text`, :meth:`say`, :meth:`play`, :meth:`send_dtmf`,
    :meth:`send_image`), then :meth:`stop`. The pipeline is the same for both
    modalities and both kinds of eval::

        input -> [STT -> speech gate -> user aggregator] -> sink -> [persona LLM]
              -> [user TTS] -> [persona relay] -> output -> [assistant aggregator]

    The bracketed stages exist only in audio mode (the STT, the gate that
    drops transcripts of audio from before a send that talked over the bot,
    the aggregator, the user TTS) or in a simulation (the persona LLM, its
    relay, the
    aggregator that records its replies). The bot's output comes in through
    the input and stops at the sink, as events; the user's turns start at the
    sink and leave through the output. A session builds it, with the params
    its scenario asks for.
    """

    def __init__(
        self,
        bot_url: str,
        *,
        params: EvalClientParams | None = None,
        session_params: EvalSessionParams | None = None,
        stream: EvalEventStream,
        trace: EvalTrace,
        user_tts: CachingTTSService | None = None,
        bot_stt: STTService | None = None,
        bot_jury: dict[str, STTService] | None = None,
        persona: EvalPersona | None = None,
    ):
        """Initialize the client.

        Args:
            bot_url: WebSocket URL of the bot's eval transport.
            params: What the scenario asks of the bot; ``None`` asks nothing
                beyond a text-mode conversation.
            session_params: How the run behaves: the connect timeout, the
                recording, and the teardown are the client's part of it.
                ``None`` for the defaults.
            stream: Where the bot's output is appended as events.
            trace: The run's trace.
            user_tts: The :class:`~pipecat.evals.tts.CachingTTSService` that
                synthesizes spoken user turns, or ``None`` for text mode.
            bot_stt: The :class:`SegmentedSTTService` that transcribes the bot's
                audio into the ``response`` event, or ``None`` when unused.
            bot_jury: A transcription jury, every ear by label in order; the
                first is ``bot_stt``, whose transcripts make the bot's turns,
                and each ``response`` carries every ear's transcript under
                ``ears``. ``None`` for a single ear.
            persona: A simulation's :class:`~pipecat.evals.persona.EvalPersona`,
                whose LLM rides in the pipeline and whose context the
                aggregators keep up to date with both sides of the conversation;
                ``None`` for a scripted scenario.

        Raises:
            ValueError: If ``bot_stt`` is not a :class:`SegmentedSTTService`.
        """
        # Only a segmented STT's transcripts can be traced to when their audio
        # began, which is how _BotSpeechGate tells the speech the user talked
        # over from the bot's reply.
        for stt in [bot_stt, *(bot_jury or {}).values()]:
            if stt is not None and not isinstance(stt, SegmentedSTTService):
                raise ValueError(
                    f"The bot's speech must be transcribed by a SegmentedSTTService, and "
                    f"{type(stt).__name__} is not one. Use the built-in moonshine or whisper, "
                    "or have judge.transcription's factory return a SegmentedSTTService, such "
                    "as DeepgramSegmentedSTTService, or pass one as bot_stt."
                )
        if bot_jury:
            bot_stt = next(iter(bot_jury.values()))
            stream.configure_jury(list(bot_jury))
        self._bot_url = bot_url
        self._stream = stream
        self._trace = trace
        self._params = params or EvalClientParams()
        self._session_params = session_params or EvalSessionParams()
        self._user_tts = user_tts
        self._bot_stt = bot_stt
        self._bot_jury = bot_jury if bot_jury and len(bot_jury) > 1 else None
        self._persona = persona
        # The aggregator that turns the bot's transcribed speech into turns
        # (audio mode), kept so a send that talks over the bot can drop what
        # it holds of the bot's speech from before the send.
        self._bot_turns: LLMUserAggregator | None = None

        # The eval pipeline's worker (built by start()) and the runner task driving it.
        self._worker: PipelineWorker | None = None
        # Set once stop() begins: a disconnect from then on is our own teardown.
        self._stopping = False
        # A session-start bot URL, resolved once per run into the session's
        # WebSocket URL and the headers its connection sends.
        self._resolved_url: str | None = None
        self._start_headers: dict[str, str] = {}
        # Where the user's turns enter the pipeline (built with the processors).
        self._sink: _BotFrameSink | None = None
        # What sends the persona's replies to the bot (built with the processors).
        self._relay: _PersonaTurnRelay | None = None
        self._run_task: asyncio.Task | None = None
        # Records the conversation audio (bot + user) when record_path is set and
        # the scenario is audio mode; fed raw audio by the transport, written on stop().
        self._recorder: EvalClientRecorder | None = None
        # Set once the handshake is over: by the bot's bot-ready, or by the bot
        # refusing or closing the connection first, which leaves _refusal set.
        # handshake() waits on it.
        self._handshake_over = asyncio.Event()
        self._refusal: EvalBotUnavailableError | None = None
        self._next_id = 0

    @property
    def has_user_tts(self) -> bool:
        """Whether text user turns are spoken to the bot rather than sent as text."""
        return self._user_tts is not None

    @property
    def sends_user_audio(self) -> bool:
        """Whether the user's side streams audio to the bot (the output is enabled)."""
        return self._user_tts is not None or self._params.user_audio

    async def wait_for_bot(self) -> None:
        """Wait until the bot accepts connections.

        Retries a plain TCP connect until the bot is listening, and stops short of
        the WebSocket handshake on purpose: a full connection would make the bot
        greet, and that connection would then be thrown away.

        Raises:
            OSError: The last connect error, when the bot never accepted within
                the connect timeout, or an :class:`~pipecat.evals.start_url.EvalStartError`
                when a session-start bot URL could not be resolved.
            TimeoutError: When the timeout passed without a single attempt failing.
        """
        await self._resolve_start_url()
        u = urlsplit(self._resolved_url or self._bot_url)
        host, port = u.hostname or "localhost", u.port or (443 if u.scheme == "wss" else 80)
        deadline = time.monotonic() + self._session_params.connect_timeout_s
        connect_error: Exception | None = None
        while time.monotonic() < deadline:
            try:
                _reader, writer = await asyncio.open_connection(host, port)
            except OSError as e:  # not accepting connections yet
                connect_error = e
                await asyncio.sleep(0.25)
                continue
            writer.close()
            try:
                await writer.wait_closed()
            except OSError:
                pass
            return
        raise connect_error or TimeoutError("timed out")

    async def _resolve_start_url(self) -> None:
        """Resolve a session-start bot URL, once: its wsUrl and the connection's headers."""
        if not is_start_url(self._bot_url) or self._resolved_url is not None:
            return
        url, headers = await start_session(
            self._bot_url,
            self._session_params.bot_start_key,
            body=self._session_params.bot_start_body,
        )
        if self._session_params.bot_headers and url.startswith("ws://") and not is_local_url(url):
            raise EvalStartError(
                f"{self._bot_url} answered with remote {url}: the configured Authorization "
                "header would be sent in cleartext; the endpoint must return wss://"
            )
        self._trace.log(f"start: {self._bot_url} -> {url}")
        self._resolved_url, self._start_headers = url, headers

    async def start(self) -> None:
        """Build the eval pipeline and start running it, which connects to the bot."""
        await self._resolve_start_url()
        transport = self._transport()
        pipeline = Pipeline(self._processors(transport))
        self._worker = PipelineWorker(
            pipeline,
            params=self._pipeline_params(),
            enable_rtvi=False,
            cancel_on_idle_timeout=False,
        )

        bot_connection = (transport.input(), transport.output())

        @self._worker.event_handler("on_pipeline_error")
        async def _on_pipeline_error(_worker, frame):
            # An error before bot-ready ends the handshake. The transport connects
            # to the bot as it starts, so a refused connection (an HTTP 403 for a
            # spent token, nothing listening) surfaces here. Any other error is the
            # harness's: a service failing, such as the caller's voice refused by
            # its provider, or a bug in the harness's own transport code.
            if frame.processor in bot_connection and isinstance(
                frame.exception, (InvalidHandshake, OSError, ConnectionClosed)
            ):
                self._refuse("connect_failed", str(frame.exception))
            else:
                self._refuse("error", str(frame.error))
            self._stream.harness_failed(str(frame.error))
            await self._stream.append({"type": HARNESS_ERROR_EVENT, "text": str(frame.error)})

        # Before the pipeline runs, so the persona is configured before it can
        # hear the bot, which may greet as soon as the input transport starts.
        if self._persona is not None:
            await self._configure_persona(self._persona.instruction)

        runner = WorkerRunner()
        await runner.add_workers(self._worker)
        self._run_task = asyncio.create_task(runner.run())

    async def handshake(self) -> None:
        """Wait for ``bot-ready``, then send what the scenario asks of the bot and its context.

        A bot that never says ready is not a usable eval target, so this raises
        instead of sending turns to a half-started bot.

        Raises:
            EvalBotUnavailableError: If the bot refuses the connection, closes
                it before sending ``bot-ready``, or reports that its transport
                is off for audio the run uses.
            TimeoutError: If the bot never sends ``bot-ready``.
        """
        # The transport sends client-ready on connect and fires on_bot_ready when
        # the bot answers; our handler sets _handshake_over.
        timeout_s = self._session_params.bot_ready_timeout_s
        try:
            await asyncio.wait_for(self._handshake_over.wait(), timeout=timeout_s)
        except TimeoutError:
            raise TimeoutError(f"bot-ready not received within {int(timeout_s * 1000)}ms") from None
        if self._refusal is not None:
            raise self._refusal

        # Ask the bot's RTVIObserver to expose what this scenario needs, for the
        # duration of this eval only (bots keep their defaults; only the eval
        # transport understands this): raise the function-call report level if it
        # asserts on call name/args, and enable raw VAD speaking events and LLM
        # markers if it uses them.
        config: dict = {}
        if self._params.report_level is not None:
            config["function_call_report_level"] = {"*": self._params.report_level}
        if self._params.vad_events:
            config["vad_user_speaking"] = True
        if self._params.marker_events:
            config["llm_markers"] = True
        if config:
            await self._send_eval(EVAL_CONFIGURE_MESSAGE_TYPE, config)

        # Only send the eval-context when the scenario provides starting context.
        # An implicit empty one would race with bot startup flows (e.g. a greeting
        # added in on_client_connected), wiping the bot's context right after it
        # set it up.
        if self._params.context:
            await self._send_eval(EVAL_CONTEXT_MESSAGE_TYPE, {"messages": self._params.context})

        if self._params.bot_data is not None:
            await self._send_eval(
                EVAL_SCENARIO_MESSAGE_TYPE,
                {"scenario": self._params.scenario, "bot_data": self._params.bot_data},
            )

    async def stop(self) -> None:
        """Save the recording, end the bot's session, and end the pipeline."""
        self._stopping = True
        # Write the recording first: the recorder is harness-owned and fed raw
        # audio by the transport, so nothing below clears it, but writing here
        # lands it even if the teardown raises.
        await self._write_recording()
        # End the bot's session whatever its disconnect handler does, so it
        # doesn't wait out its pipeline's idle timeout.
        await self._send_cancel()
        if self._worker is None or self._run_task is None:
            return
        # End the worker (which disconnects the transport), falling back to
        # cancel if it doesn't wind down cleanly.
        try:
            await self._worker.queue_frame(EndFrame())
            await asyncio.wait_for(self._run_task, timeout=5.0)
        except (TimeoutError, asyncio.CancelledError, Exception):
            self._run_task.cancel()
            try:
                await self._run_task
            except (asyncio.CancelledError, Exception):
                pass

    async def send(self, message: RTVI.Message) -> None:
        """Send an RTVI client message to the bot through the transport pipeline.

        Args:
            message: The message to send.
        """
        assert self._worker is not None  # pipeline built before any send
        await self._worker.queue_frame(
            OutputTransportMessageUrgentFrame(message=message.model_dump())
        )

    async def send_text(self, text: str) -> None:
        """Send a text user turn via the RTVI ``send-text`` message.

        Args:
            text: The user's turn.
        """
        await self._drop_bot_speech_if_talking_over()
        await self.send(RTVI.Message(**self._text_turn_message(text)))

    async def send_dtmf(self, keys: str) -> None:
        """Send a DTMF keypress turn as one RTVI ``dtmf`` message.

        The bot handles the keys the way it handles a phone keypad.

        Args:
            keys: The keys to press, in order.
        """
        await self._drop_bot_speech_if_talking_over()
        await self.send(self._message("dtmf", {"buttons": list(keys)}))

    async def send_image(self, image_path: str) -> None:
        """Register an image for the current turn.

        The bot's eval transport serves it back when the bot asks for a user
        image. The file is sent as is.

        Args:
            image_path: Path to the image file.
        """
        path = Path(image_path)
        encoded = base64.b64encode(path.read_bytes()).decode("ascii")
        mime = mimetypes.guess_type(path.name)[0] or "image/jpeg"
        self._trace.log(f"send: image {path.name} ({mime})")
        await self._send_eval(EVAL_IMAGE_MESSAGE_TYPE, {"image": encoded, "format": mime})

    async def say(self, text: str) -> None:
        """Speak ``text`` as the user.

        The user TTS synthesizes it (cached) and the output paces it to the bot
        as live audio.

        Args:
            text: What the user says.
        """
        assert self._sink is not None  # pipeline built before any send
        await self._drop_bot_speech_if_talking_over()
        await self._sink.inject(TTSSpeakFrame(text))

    async def say_with_pauses(self, parts: list[str | int]) -> None:
        """Speak the user's text with real silence between its parts.

        Each text is synthesized by the user TTS (cached), and the turn goes out
        like a recording: one stretch of audio, paced to the bot and recorded.

        Args:
            parts: Text to speak, or the milliseconds of silence between texts.
        """
        assert self._sink is not None  # pipeline built before any send
        assert self._user_tts is not None  # pauses need a voice to speak them
        await self._drop_bot_speech_if_talking_over()
        sample_rate = self._user_tts.sample_rate
        pcm = bytearray()
        for part in parts:
            if isinstance(part, str):
                pcm.extend(await self._user_tts.synthesize(part))
            else:
                pcm.extend(b"\x00\x00" * (sample_rate * part // 1000))
        for frame in (
            TTSStartedFrame(),
            TTSAudioRawFrame(audio=bytes(pcm), sample_rate=sample_rate, num_channels=1),
            TTSStoppedFrame(),
        ):
            await self._sink.inject(frame)

    async def play(self, path: str) -> None:
        """Play a recording to the bot as the user's turn, instead of synthesizing one.

        It goes out like a spoken turn: resampled to the user audio rate, paced
        to the bot, and recorded.

        Args:
            path: Path to the audio file.
        """
        assert self._sink is not None  # pipeline built before any send
        await self._drop_bot_speech_if_talking_over()
        pcm, sample_rate = await load_user_audio(path)
        for frame in (
            TTSStartedFrame(),
            TTSAudioRawFrame(audio=pcm, sample_rate=sample_rate, num_channels=1),
            TTSStoppedFrame(),
        ):
            await self._sink.inject(frame)

    async def _drop_bot_speech_if_talking_over(self) -> None:
        """Before a send that talks over the bot, drop its speech held in an open turn.

        An ordinary send waits for the bot's speech to be transcribed and
        closed into a turn. A send over a speaking bot cannot, and the bot's
        turn open at that moment holds transcripts of what it said before the
        send; left there, they would close into a turn after the bot's LLM has
        restarted and pass for the reply. The transcripts still with the STT
        are dropped by the gate as they land (see :class:`_BotSpeechGate`).
        """
        if self._bot_turns is None or not self._stream.bot_speaking:
            return
        self._trace.log("discard: bot speech held in its open turn before the interrupting send")
        await self._bot_turns.reset()
        self._stream.drop_jury_heard()

    async def hang_up(self) -> None:
        """End the persona's part of the conversation: it answers nothing more."""
        assert self._persona is not None
        self._persona.hang_up()

    async def cut_off_persona(self) -> None:
        """Cancel a reply the persona's LLM is still writing, so none of it reaches the bot."""
        assert self._sink is not None  # pipeline built before the persona replies
        if self._stream.persona_asked_at is not None:
            await self._sink.inject(InterruptionFrame())

    async def report_end_call(self, event: dict) -> None:
        """Append the persona's ``end_call`` event once the reply that made the call has gone out.

        Args:
            event: The ``end_call`` event.
        """
        assert self._relay is not None  # pipeline built before the persona replies
        await self._relay.end_call(event)

    async def _configure_persona(self, instruction: str) -> None:
        """Give the persona LLM its instruction, and say whether its replies are spoken or sent as text."""
        assert self._sink is not None  # pipeline built before the persona is configured
        await self._sink.inject(
            LLMUpdateSettingsFrame(delta=LLMSettings(system_instruction=instruction))
        )
        await self._sink.inject(LLMConfigureOutputFrame(skip_tts=not self._params.user_audio))

    def _check_audio_support(self, capabilities: BotCapabilities | None) -> None:
        """Refuse the run if the bot reports its transport is off for audio the run uses.

        A transport that drops the caller's audio, or never sends the bot's,
        would otherwise pass for a bot ignoring the caller and use up the run's
        turn budget. A bot that reports nothing (``None``) runs unchecked.
        """
        if self._session_params.audio_support_check == "off" or capabilities is None:
            return
        off = []
        if self.sends_user_audio and capabilities.audio_in is False:
            off.append("receive the caller's audio (audio_in_enabled)")
        if self._params.bot_audio and capabilities.audio_out is False:
            off.append("send its audio (audio_out_enabled)")
        if off:
            self._refuse(
                "audio_unsupported", f"The bot's eval transport is set not to {' or '.join(off)}"
            )

    def _refuse(self, kind: str, reason: str) -> None:
        """End the handshake with a refusal, unless it is already over."""
        if not self._handshake_over.is_set():
            self._refusal = EvalBotUnavailableError(kind, reason)
            # A bot can greet as the run is torn down; the persona mustn't answer it.
            if self._persona is not None:
                self._persona.hang_up()
            self._handshake_over.set()

    def _connection_flags(self) -> EvalConnectionFlags:
        """What this connection asks of the bot.

        ``skip_tts`` in text mode, ``capture_bot_audio`` when the harness needs
        the bot's audio, ``capture_bot_images`` when it needs the bot's images.
        """
        return EvalConnectionFlags(
            skip_tts=not self._params.bot_audio,
            # Forward the bot's audio when something listens to it (the response
            # transcription, a persona) or when recording an audio run.
            capture_bot_audio=self._params.capture_bot_audio
            or bool(self._record_path and self._params.bot_audio),
            capture_bot_images=self._params.capture_bot_images,
        )

    def _connect_url(self) -> str:
        """The bot's URL with this connection's eval flags as query params.

        The flags, and ``trigger_disconnect`` when the run asks for it, for a
        bot serving the eval transport's WebSocket server.
        """
        connection = self._connection_flags()
        flags = []
        if connection.skip_tts:
            flags.append("skip_tts=true")
        if connection.capture_bot_audio:
            flags.append("capture_bot_audio=true")
        if connection.capture_bot_images:
            flags.append("capture_bot_images=true")
        if self._session_params.trigger_disconnect or self._params.trigger_disconnect:
            flags.append("trigger_disconnect=true")
        url = self._resolved_url or self._bot_url
        if not flags:
            return url
        sep = "&" if "?" in url else "?"
        return f"{url}{sep}{'&'.join(flags)}"

    @property
    def _record_path(self) -> str | None:
        """Where the run records the conversation, or ``None``."""
        return self._session_params.record_path

    @property
    def _user_audio_rate(self) -> int:
        """The rate the user's audio is synthesized at; 0 in text mode."""
        return tts_sample_rate(self._params.user_speech) if self._params.user_speech else 0

    def _transport(self) -> EvalClientTransport:
        """The transport to the bot, with the recorder when the run records, and its two handlers."""
        params = WebsocketClientParams(
            audio_in_enabled=self._params.bot_audio,
            audio_out_enabled=self.sends_user_audio,
            audio_in_sample_rate=EVAL_STT_SAMPLE_RATE if self._params.bot_audio else 0,
            audio_out_sample_rate=self._user_audio_rate,
            serializer=EvalClientSerializer(),
            # A resolved session's token header wins over a configured one.
            additional_headers={**(self._session_params.bot_headers or {}), **self._start_headers}
            or None,
        )
        # The recorder is fed the raw audio by both edges; the paced streams
        # would make the recording stutter.
        if self._record_path and self._params.bot_audio:
            self._recorder = EvalClientRecorder(self._user_audio_rate or EVAL_STT_SAMPLE_RATE)
        transport = EvalClientTransport(
            self._connect_url(), params, flags=self._connection_flags(), recorder=self._recorder
        )

        @transport.event_handler("on_bot_ready")
        async def _on_bot_ready(_transport):
            self._check_audio_support(_transport.bot_capabilities)
            self._handshake_over.set()

        @transport.event_handler("on_disconnected")
        async def _on_disconnected(_transport, websocket):
            # The bot ended the call by closing the connection; our own teardown
            # closes it too, and that is not the bot's doing.
            if self._stopping:
                return
            # Before bot-ready a close is a refusal, such as Pipecat Cloud's
            # bot-starter turning away a session over the agent's limit.
            self._refuse("closed_before_ready", _close_description(websocket))
            self._stream.bot_ended()
            # The persona has nobody left to answer, so the sink marks the bot's
            # last turn complete in its place.
            if self._persona is not None:
                self._persona.hang_up()
            await self._stream.append({"type": BOT_ENDED_EVENT})

        return transport

    def _processors(self, transport: EvalClientTransport) -> list:
        """The pipeline's processors: inbound from the bot, the sink, outbound to the bot.

        The STT and the turn aggregator exist in audio mode; the persona LLM, its
        relay, and the assistant aggregator in a simulation.
        """
        # The context the aggregators keep: the persona's in a simulation, else a
        # throwaway that only gives the user aggregator somewhere to put turns.
        persona, user_tts, bot_stt = self._persona, self._user_tts, self._bot_stt
        context = persona.context if persona is not None else LLMContext()
        # With no STT there is no aggregator to hand the persona the bot's turns;
        # it hears them through the sink instead.
        self._sink = _BotFrameSink(self._stream, persona=persona, persona_hears=bot_stt is None)

        inbound: list = [transport.input()]
        if bot_stt is not None:
            starts: deque[float] = deque()
            # A jury's other ears hear the same audio and VAD reports, upstream of the first.
            jury = [
                _JuryEar(label, cast(SegmentedSTTService, stt))
                for label, stt in list((self._bot_jury or {}).items())[1:]
            ]
            _tag_bot_segments(cast(SegmentedSTTService, bot_stt), starts, jury=jury)
            self._bot_turns = self._bot_turn_aggregator(context, persona=persona is not None)
            inbound += [ear.stt for ear in jury]
            inbound += [bot_stt, _BotSpeechGate(self._stream, self._trace, starts), self._bot_turns]

        speech = [user_tts] if user_tts is not None else []
        if persona is None:
            outbound: list = [*speech, transport.output()]
        else:
            self._relay = _PersonaTurnRelay(self._text_turn_message, self._trace, self._stream)
            outbound = [
                persona.llm,
                *speech,
                self._relay,
                transport.output(),
                LLMAssistantAggregator(context),
            ]
        return inbound + [self._sink] + outbound

    def _bot_turn_aggregator(self, context: LLMContext, *, persona: bool) -> LLMUserAggregator:
        """The aggregator that cuts the bot's transcribed speech into turns (audio mode).

        Its turn hooks give the stream the timing of the bot's replies, and its
        finished turn is the persona's next user message.

        Args:
            context: The context the aggregator writes the bot's turns to.
            persona: Whether a persona answers the bot's turns (a simulation).
                Its LLM then also judges whether the bot finished what it was
                saying: smart turn hears a finished turn at the end of every
                sentence the bot's TTS speaks, and the persona waits for the
                rest of a reply that reads unfinished. Once it hangs up, the
                bot's report that it stopped speaking decides instead (see
                ``_BotFrameSink``).
        """
        strategies = FilterIncompleteUserTurnStrategies() if persona else None
        aggregator = LLMUserAggregator(
            context,
            params=LLMUserAggregatorParams(
                vad_analyzer=SileroVADAnalyzer(params=VADParams(stop_secs=0.4)),
                user_turn_strategies=strategies,
            ),
        )

        # The aggregator consumes the STT's TranscriptionFrames to build the
        # bot's turn, so the response comes from the aggregated turn text here
        # (not from a frame at the sink). Transcripts of audio from before an
        # interrupting send never reach it (see _BotSpeechGate); the stream
        # marks a turn stale until the bot's LLM has answered the send (see
        # EvalEventStream.bot_turn_stopped).
        @aggregator.event_handler("on_user_turn_started")
        async def _on_user_turn_started(_aggregator, _strategy):
            self._stream.bot_turn_started()

        @aggregator.event_handler("on_user_turn_stopped")
        async def _on_user_turn_stopped(_aggregator, _strategy, message):
            await self._stream.bot_turn_stopped(message.content or "")

        return aggregator

    def _pipeline_params(self) -> PipelineParams:
        """The StartFrame's rates: the bot STT reads the input rate, the user TTS produces the output rate.

        They come from the scenario so the user TTS synthesizes at the
        configured rate; in text mode the STT rate is a placeholder.
        """
        return PipelineParams(
            audio_in_sample_rate=EVAL_STT_SAMPLE_RATE,
            audio_out_sample_rate=self._user_audio_rate or EVAL_STT_SAMPLE_RATE,
        )

    def _message(self, message_type: str, data: dict) -> RTVI.Message:
        """One RTVI client message, numbered in order of creation."""
        self._next_id += 1
        return RTVI.Message(type=message_type, id=str(self._next_id), data=data)

    async def _send_eval(self, eval_type: str, data: dict) -> None:
        """Send one of the eval transport's own messages, in the ``client-message`` envelope."""
        await self.send(self._message("client-message", {"t": eval_type, "d": data}))

    def _text_turn_message(self, text: str) -> dict:
        """The RTVI ``send-text`` message for a user turn, as a dict.

        The bot answers right away, and speaks the answer only in audio mode.
        """
        data = RTVI.SendTextData(
            content=text,
            options=RTVI.SendTextOptions(
                run_immediately=True, audio_response=self._params.bot_audio
            ),
        )
        return self._message("send-text", data.model_dump()).model_dump()

    async def _send_cancel(self) -> None:
        """Ask the bot to cancel its pipeline, ending its session.

        Best-effort: the connection may already be gone.
        """
        try:
            await self._send_eval(EVAL_CANCEL_MESSAGE_TYPE, {})
        except Exception:
            pass

    async def _write_recording(self) -> None:
        """Write the recorded conversation audio (bot + user) to ``record_path``."""
        if self._recorder is None or not self._record_path or not self._recorder.has_audio():
            return
        if await self._recorder.write(self._record_path):
            self._trace.log(f"recording saved: {self._record_path}")
