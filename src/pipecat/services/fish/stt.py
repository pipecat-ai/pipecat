#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Fish Audio realtime speech-to-text service."""

import asyncio
import re
from collections import deque
from collections.abc import AsyncGenerator, Container
from dataclasses import dataclass, field
from typing import Any, Literal

from loguru import logger
from websockets.protocol import State

from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    Frame,
    InterimTranscriptionFrame,
    InterruptionFrame,
    LLMMarkerResponseFrame,
    ProposedUserStartedSpeakingFrame,
    ProposedUserStoppedSpeakingFrame,
    ServiceSwitcherRequestMetadataFrame,
    STTMetadataFrame,
    TranscriptionFrame,
    TranscriptionSpeaker,
    UserBackchannelFrame,
    UserStoppedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessorSetup
from pipecat.services.fish._user_agent import USER_AGENT
from pipecat.services.settings import STTSettings
from pipecat.services.stt_latency import FISH_TTFS_P99
from pipecat.services.stt_service import WebsocketSTTService
from pipecat.transcriptions.language import Language
from pipecat.turns.eager_end_of_turn_mixin import EagerEndOfTurnSTTServiceMixin
from pipecat.turns.user_stop import ExternalUserTurnStopStrategy
from pipecat.turns.user_turn_strategies import ExternalUserTurnStrategies
from pipecat.utils.errors import ErrorCategory
from pipecat.utils.time import time_now_iso8601
from pipecat.utils.tracing.service_decorators import traced_stt
from pipecat.utils.types import NOT_GIVEN, NotGiven

try:
    import ormsgpack
except ModuleNotFoundError as e:
    logger.error(f"Exception: {e}")
    logger.error('In order to use Fish Audio, you need to `uv add "pipecat-ai[fish]"`.')
    raise ImportError(f"Missing module: {e}") from e


# Fish Audio refuses a session whose conversation history is over these.
_MAX_HISTORY_ITEMS = 32
_MAX_HISTORY_CHARS = 2000

# Speaker tags in diarized text, such as "<|speaker:0|>".
_SPEAKER_TAG = re.compile(r"<\|speaker:(\d+)\|>")


@dataclass
class FishAudioSTTSettings(STTSettings):
    """Settings for FishAudioSTTService.

    ``None`` leaves a setting to Fish Audio. Updating ``text_format``,
    ``primary_speaker`` or ``diarization_mode`` to ``None`` applies from the next
    connection on.

    Parameters:
        language: The language to expect, so accented speech is transcribed in
            it. Fish Audio detects the language when it's ``None``. Leave it
            ``None`` for a language Fish Audio takes no hint for, such as
            Swedish or Finnish: it refuses the session otherwise.
            ``transcribe-stream-2`` only.
        keyterms: Names, products and jargon to recognize. Up to 100 terms of
            up to 32 characters.
        text_format: How numbers, amounts and times are written: ``"written"``
            (digits and symbols, Fish Audio's default) or ``"spoken"`` (words).
            ``transcribe-stream-2`` only.
        verbatim: Whether to keep fillers and false starts, such as "um". Fish
            Audio keeps them by default. ``transcribe-stream-2`` only.
        primary_speaker: Whether to transcribe only the person speaking to the
            bot, leaving out voices in the background. Interim transcripts
            still include them. ``transcribe-stream-2`` only.
        diarize: Whether to tell speakers apart. Off unless ``True``. Each
            contiguous speaker run of a final transcript is pushed as its own
            frame, with that speaker as ``speaker.label``. Interim transcripts
            are not labelled.
        diarization_mode: ``"standard"`` (Fish Audio's default) or ``"pro"``,
            which costs extra. Applies with ``diarize``. ``transcribe-stream-2``
            only.
        speaker_format: Optional format string for diarized speaker runs. Use
            ``{speaker}`` for the speaker label, ``{text}`` for the transcript
            text, and ``{speaker_number}`` for the speaker's order of first
            appearance in the session (``1``, ``2``, ...), e.g.
            ``"{speaker}: {text}"``. If ``None``, transcript text is not
            modified. Applied locally.
    """

    keyterms: list[str] | None | NotGiven = field(default_factory=lambda: NOT_GIVEN)
    text_format: Literal["written", "spoken"] | None | NotGiven = field(
        default_factory=lambda: NOT_GIVEN
    )
    verbatim: bool | None | NotGiven = field(default_factory=lambda: NOT_GIVEN)
    primary_speaker: bool | None | NotGiven = field(default_factory=lambda: NOT_GIVEN)
    diarize: bool | None | NotGiven = field(default_factory=lambda: NOT_GIVEN)
    diarization_mode: Literal["standard", "pro"] | None | NotGiven = field(
        default_factory=lambda: NOT_GIVEN
    )
    speaker_format: str | None | NotGiven = field(default_factory=lambda: NOT_GIVEN)


@dataclass
class _Turn:
    """The turn Fish Audio has open, from ``speech_start`` to ``committed``.

    Parameters:
        taken: Whether Fish Audio judged that the user is taking the turn.
        started: Whether the turn has started in the pipeline.
        text: The transcript so far.
    """

    taken: bool = False
    started: bool = False
    text: str = ""


class FishAudioSTTService(EagerEndOfTurnSTTServiceMixin, WebsocketSTTService):
    """Speech-to-text service using Fish Audio's realtime ASR.

    Fish Audio transcribes the audio turn by turn. It decides when the user has
    finished speaking, and which sounds are not the user taking the turn, such
    as noise or other people talking. The service recommends turn strategies
    that follow those decisions, so the pipeline needs no local VAD or turn
    analyzer:

    - A :class:`ProposedUserStartedSpeakingFrame` once the user has taken the
      turn and said a word. Sounds without words, such as a laugh, don't
      interrupt the bot.
    - An :class:`InterimTranscriptionFrame` for each draft of the user's turn.
    - A final :class:`TranscriptionFrame`, followed by a
      :class:`ProposedUserStoppedSpeakingFrame`, when Fish Audio commits the
      turn.
    - A :class:`UserBackchannelFrame` for an acknowledgment, such as "mm-hm",
      while the bot is speaking or about to answer. The bot goes on.

    Speech that Fish Audio judges isn't meant for the bot is an aside: somebody
    else in the room, a TV, or at times the user from far away. It doesn't
    interrupt the bot and pushes no frames. ``on_aside`` gives its transcript to
    an application that wants to show it, add it to the context or answer it.
    Without echo cancellation, the bot's own voice can be an aside too.

    To answer an aside, queue an :class:`LLMMessagesAppendFrame` with
    ``run_llm=True`` on the LLM service, where it waits for a reply in progress.
    Queued on the worker, it runs the LLM without that reply, and the bot may
    answer the user's last turn again.

    With ``enable_eager_end_of_turn``, Fish Audio's predicted end of turn is
    pushed as an :class:`EagerTranscriptionFrame` and withdrawn if the user goes
    on, so a response can be prepared ahead of the commit.

    With ``vad_force_turn_endpoint``, the pipeline's own turn strategies decide
    instead, and each VAD stop asks Fish Audio for the final transcript. Anybody
    the VAD hears is then taken as the user, so ``on_aside`` rarely fires.

    The bot's replies are sent to Fish Audio as conversation context, which
    helps it recognize names and follow-ups. A new session starts with the
    conversation so far.

    Acknowledgments depend on the TTS service reporting when its audio ends. With
    one that relies on ``stop_frame_timeout_s`` for that, the bot still counts as
    speaking for up to a few seconds after a short reply, and a short answer in
    that time, such as "yes", can go unanswered. A reply that takes more than 2
    seconds to start doesn't count as speaking until its audio plays, so an
    acknowledgment before then is a turn.

    A bot that produces no audio, such as one that answers only in text or not at
    all, counts as speaking for up to 2 seconds after each user turn, unless an
    :class:`LLMMarkerResponseFrame` of kind ``"silent"`` reports that the LLM
    chose to say nothing.

    A new ``model`` or ``verbatim`` setting reconnects. Other settings are updated
    on the open session, from the user's next turn on.

    Event handlers available (in addition to the base events):

    - on_aside(service, transcript): Somebody said something that isn't meant
      for the bot
    - on_eager_end_of_turn(service, transcript): Fish Audio predicted the end of
      the user's turn (with ``enable_eager_end_of_turn``)
    - on_turn_resumed(service): The user went on after a predicted end of turn

    Example::

        stt = FishAudioSTTService(
            api_key=os.environ["FISH_API_KEY"],
            settings=FishAudioSTTService.Settings(keyterms=["Pipecat"]),
        )

        # Let the bot know what was said, without answering it.
        @stt.event_handler("on_aside")
        async def on_aside(service, transcript):
            note = {"role": "developer", "content": f"Said in the background: {transcript}"}
            await worker.queue_frame(LLMMessagesAppendFrame(messages=[note], run_llm=False))
    """

    Settings = FishAudioSTTSettings
    _settings: Settings

    # Seconds to wait for the server to commit the open turn when disconnecting.
    _DRAIN_TIMEOUT = 2.0
    # Seconds without audio after which Fish Audio is sent as much silence.
    _AUDIO_GAP_TIMEOUT = 1.0
    # Seconds of silence after which Fish Audio has ended any turn.
    _CLOSING_SILENCE = 3.0
    # Seconds to count the bot as speaking while its reply is on the way. Fish
    # Audio asks for a longer wait to count as a pause.
    _REPLY_WAIT_TIMEOUT = 2.0

    def __init__(
        self,
        *,
        api_key: str,
        url: str = "wss://api.fish.audio/v1/asr/realtime",
        sample_rate: int | None = None,
        should_interrupt: bool = True,
        enable_eager_end_of_turn: bool = False,
        vad_force_turn_endpoint: bool = False,
        connection_timeout: float = 10.0,
        settings: Settings | None = None,
        ttfs_p99_latency: float | None = FISH_TTFS_P99,
        **kwargs,
    ):
        """Initialize the Fish Audio STT service.

        Args:
            api_key: Fish Audio API key.
            url: URL of the realtime ASR WebSocket.
            sample_rate: Audio sample rate in Hz. If None, uses the input sample
                rate from the start frame. Fish Audio accepts 8000, 12000,
                16000, 22050, 24000, 32000, 44100 and 48000.
            should_interrupt: Whether to interrupt the bot when the user takes
                the turn. Passed along to the user turn strategies this service
                recommends; a user-supplied ``user_turn_strategies`` overrides
                it. Ignored with ``vad_force_turn_endpoint=True``.
            enable_eager_end_of_turn: Whether to answer Fish Audio's predicted
                end of turn ahead of the committed one, so the gap between the
                two is spent generating a response rather than waiting. Off by
                default: it spends an inference on every prediction, including
                the ones Fish Audio withdraws.
            vad_force_turn_endpoint: Whether the pipeline's user turn strategies
                decide when user turns end, instead of Fish Audio. Each
                ``VADUserStoppedSpeakingFrame`` then ends Fish Audio's open
                turn. Defaults to False.
            connection_timeout: Seconds to wait for Fish Audio to start a session
                after the handshake before treating the connection as failed.
                Defaults to 10.0.
            settings: Runtime-updatable settings overriding defaults. The model
                defaults to ``"transcribe-stream-2"``.
            ttfs_p99_latency: P99 latency from speech end to final transcript in
                seconds. Only reported with ``vad_force_turn_endpoint=True``.
            **kwargs: Additional arguments passed to WebsocketSTTService.

        Raises:
            ValueError: If ``enable_eager_end_of_turn`` and
                ``vad_force_turn_endpoint`` are both set.
        """
        if vad_force_turn_endpoint and enable_eager_end_of_turn:
            raise ValueError(
                "enable_eager_end_of_turn is not supported with vad_force_turn_endpoint=True, "
                "where the pipeline's user turn strategies decide when the turn ends"
            )

        default_settings = self.Settings(
            model="transcribe-stream-2",
            language=None,
            keyterms=None,
            text_format=None,
            verbatim=None,
            primary_speaker=None,
            diarize=None,
            diarization_mode=None,
            speaker_format=None,
        )
        if settings is not None:
            default_settings.apply_update(settings)

        super().__init__(
            sample_rate=sample_rate,
            enable_eager_end_of_turn=enable_eager_end_of_turn,
            settings=default_settings,
            ttfs_p99_latency=ttfs_p99_latency,
            keepalive_timeout=self._AUDIO_GAP_TIMEOUT,
            keepalive_interval=self._AUDIO_GAP_TIMEOUT / 2,
            **kwargs,
        )

        self._api_key = api_key
        self._url = url
        self._should_interrupt = should_interrupt
        self._vad_force_turn_endpoint = vad_force_turn_endpoint
        self._connection_timeout = connection_timeout

        self._receive_task: asyncio.Task | None = None
        self._reconnect_task: asyncio.Task | None = None
        self._session_started = asyncio.Event()
        # The previous values of the settings each unanswered update changed,
        # restored if Fish Audio refuses the update.
        self._unanswered_updates: deque[dict[str, Any]] = deque()
        self._turn: _Turn | None = None
        # Whether the last turn to end has words for the bot to answer.
        self._turn_has_words = False
        self._bot_speaking = False
        # Runs while a reply is on the way and none of its audio has played.
        self._reply_wait_task: asyncio.Task | None = None
        # What Fish Audio was last told: the bot is speaking or about to.
        self._agent_speaking = False
        # The latest of the conversation, which each new session starts with.
        self._history: deque[dict[str, str]] = deque(maxlen=_MAX_HISTORY_ITEMS)

        self._register_event_handler("on_aside")
        self._register_event_handler("on_eager_end_of_turn")
        self._register_event_handler("on_turn_resumed")

    def can_generate_metrics(self) -> bool:
        """Check if the service can generate metrics.

        Returns:
            True, as Fish Audio STT supports metrics generation.
        """
        return True

    @property
    def supports_ttfs(self) -> bool:
        """Whether TTFS applies: only when VAD, not Fish Audio, marks the end of speech."""
        return self._vad_force_turn_endpoint

    def service_metadata_frame(self) -> STTMetadataFrame:
        """Recommend turn strategies that leave turn detection to Fish Audio.

        With ``enable_eager_end_of_turn``, the recommendation also answers the
        predicted end of turn. Applied unless the user passed their own
        ``user_turn_strategies``. Nothing is recommended with
        ``vad_force_turn_endpoint=True``.
        """
        frame = super().service_metadata_frame()
        if self._vad_force_turn_endpoint:
            return frame
        strategies = self.eager_user_turn_strategies(
            enable_interruptions=self._should_interrupt
        ) or ExternalUserTurnStrategies(enable_interruptions=self._should_interrupt)
        for strategy in strategies.stop or []:
            # The transcript comes before the end of the turn, so a turn that
            # ends without one has none to wait for.
            if isinstance(strategy, ExternalUserTurnStopStrategy):
                strategy.wait_for_transcript = False
        frame.user_turn_strategies = strategies
        return frame

    async def setup(self, setup: FrameProcessorSetup):
        """Set up the service and connect.

        Args:
            setup: Configuration object containing setup parameters.
        """
        await super().setup(setup)
        await self._connect()

    async def cleanup(self):
        """Clean up the service, no longer waiting for a reply."""
        await self._stop_reply_wait()
        await super().cleanup()

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        """Process frames, telling Fish Audio when the bot speaks or is about to.

        With ``vad_force_turn_endpoint``, each VAD stop ends the open turn.

        Args:
            frame: The frame to process.
            direction: The direction of frame processing.
        """
        await super().process_frame(frame, direction)

        if self._vad_force_turn_endpoint:
            if isinstance(frame, VADUserStoppedSpeakingFrame):
                if self._turn:
                    self.request_finalize()
                # Fish Audio may have a turn open that it hasn't reported yet. It
                # ignores a finalize otherwise.
                await self._send({"type": "finalize"})
        elif isinstance(frame, UserStoppedSpeakingFrame):
            # The pipeline answers the turn from here on, and releases a reply
            # prepared on a predicted end of turn.
            if self._turn_has_words:
                self._turn_has_words = False
                await self._start_reply_wait()
        elif isinstance(frame, InterruptionFrame):
            # A reply that is playing ends with a BotStoppedSpeakingFrame.
            await self._stop_reply_wait()
        elif isinstance(frame, LLMMarkerResponseFrame) and frame.kind == "silent":
            # The LLM chose to say nothing, so no audio is coming.
            await self._stop_reply_wait()
        elif isinstance(frame, BotStartedSpeakingFrame):
            self._bot_speaking = True
            await self._stop_reply_wait()
        elif isinstance(frame, BotStoppedSpeakingFrame):
            self._bot_speaking = False
        elif isinstance(frame, ServiceSwitcherRequestMetadataFrame):
            # A service that has just been switched to may have missed the bot stopping.
            self._bot_speaking = False
            await self._stop_reply_wait()
        await self._update_agent_speaking()

    async def _start_reply_wait(self):
        """Count the bot as speaking until its reply plays, for a limited time.

        A reply the LLM leaves unspoken ends the wait. Nothing reports a bot that
        answers only in text or not at all, so the wait ends by itself.
        """
        previous = self._reply_wait_task
        self._reply_wait_task = self.create_task(self._reply_wait_handler(), "reply_wait")
        if previous:
            await self.cancel_task(previous)

    async def _stop_reply_wait(self):
        if self._reply_wait_task:
            task, self._reply_wait_task = self._reply_wait_task, None
            await self.cancel_task(task)

    async def _reply_wait_handler(self):
        await asyncio.sleep(self._REPLY_WAIT_TIMEOUT)
        self._reply_wait_task = None
        await self._update_agent_speaking()

    async def _update_agent_speaking(self):
        """Tell Fish Audio when the bot starts or stops speaking, the wait for its reply included.

        An acknowledgment in that time isn't an interruption.
        """
        speaking = self._bot_speaking or self._reply_wait_task is not None
        if speaking == self._agent_speaking:
            return
        self._agent_speaking = speaking
        await self._send({"type": "agent_speaking", "speaking": speaking})

    async def run_stt(self, audio: bytes) -> AsyncGenerator[Frame | None, None]:
        """Send audio to Fish Audio.

        Audio that arrives while the connection is down is dropped; the receive
        loop reconnects in the background.

        Args:
            audio: Raw 16-bit mono PCM audio bytes.

        Yields:
            None, as transcripts are pushed by the receive task.
        """
        await self._send({"type": "audio", "data": audio})
        yield None

    async def _send_keepalive(self, silence: bytes):
        """Fill in for missing audio during a turn, as when the user mutes.

        An idle connection needs no keepalive messages.

        Args:
            silence: Silent PCM audio bytes (unused, as shorter than the gap).
        """
        await self._send_silence(self._AUDIO_GAP_TIMEOUT)

    async def _send_silence(self, seconds: float):
        """Send silence if a turn is open, for Fish Audio to hear its end in.

        A ``finalize`` would end the turn as the user's, even if it was somebody
        else talking.
        """
        if not self._turn:
            return
        silence = b"\x00\x00" * int(self.send_sample_rate * seconds)
        await self._send({"type": "audio", "data": silence})
        # This is audio submitted to the service, so it counts toward usage.
        self._record_stt_audio_usage(silence)

    async def _process_assistant_turn(self, text: str) -> None:
        """Send the bot's reply as conversation context.

        Fish Audio adds the user's turns to the context itself.
        """
        item = self._add_to_history("assistant", text)
        await self._send({"type": "context_add", "items": [item]})

    def _add_to_history(self, role: str, text: str) -> dict[str, str]:
        item = {"role": role, "text": text[-_MAX_HISTORY_CHARS:]}
        self._history.append(item)
        return item

    async def _update_settings(self, delta: STTSettings) -> dict[str, Any]:
        """Apply a settings delta, updating the open session.

        A session keeps its model and ``verbatim``, so a new one reconnects, as
        does a change after Fish Audio refused the configuration. Settings Fish Audio refuses
        go back to their previous values (see ``_handle_configured``).
        """
        was_usable = self.is_usable
        changed = await super()._update_settings(delta)
        if changed and not was_usable:
            # There's no turn to wait for.
            await self._reconnect()
        elif changed.keys() & {"model", "verbatim"}:
            await self._request_reconnect()
        elif self._websocket:
            # Fish Audio doesn't know speaker_format, so it can't refuse it.
            update = {name: old for name, old in changed.items() if name != "speaker_format"}
            if update:
                self._unanswered_updates.append(update)
                await self._send({"type": "configure", **self._session_settings(update)})
        return changed

    def _session_settings(self, names: Container[str]) -> dict[str, Any]:
        """The named settings, as ``config`` and ``configure`` messages take them."""
        settings = self._settings
        results: dict[str, Any] = {}
        if "diarize" in names:
            results["diarize"] = bool(settings.diarize)
        # transcribe-stream-1 refuses these, so they're sent only when set.
        for name in ("text_format", "verbatim", "primary_speaker", "diarization_mode"):
            value = getattr(settings, name)
            if name in names and value is not None:
                results[name] = value
        message: dict[str, Any] = {"results": results}
        if "language" in names:
            message["language_hints"] = [settings.language] if settings.language else []
        if "keyterms" in names:
            message["context"] = {"terms": settings.keyterms or []}
        return message

    async def _handle_configured(self, data: dict[str, Any]):
        previous = self._unanswered_updates.popleft()
        if data.get("ok"):
            return
        for name, value in previous.items():
            later = [update for update in self._unanswered_updates if name in update]
            if later:
                # A later update replaced the refused value. If it's refused
                # too, the setting goes back to the value before both.
                later[0][name] = value
            else:
                setattr(self._settings, name, value)
        await self.push_error(
            error_msg=f"Fish Audio STT refused a settings update: {data.get('message')}"
        )

    async def _connect(self):
        """Connect and start the receive loop.

        The receive loop starts even when the connection fails: with no socket
        it goes straight to its reconnect path, which retries the connect.
        """
        await super()._connect()
        await self._connect_websocket()
        if not self._receive_task:
            self._receive_task = self.create_task(self._receive_task_handler(self._report_error))

    async def _disconnect(self):
        """Disconnect once Fish Audio has committed the open turn."""
        await super()._disconnect()
        self._need_reconnect = False
        # A reconnect disconnects too, in the reconnect task itself.
        if self._reconnect_task and self._reconnect_task is not asyncio.current_task():
            await self.cancel_task(self._reconnect_task)
            self._reconnect_task = None
        if self._receive_task:
            if self._session_started.is_set():
                # The server commits the open turn and closes the connection,
                # which ends the receive loop.
                await self._send_silence(self._CLOSING_SILENCE)
                await self._send({"type": "audio_done"})
                await asyncio.wait([self._receive_task], timeout=self._DRAIN_TIMEOUT)
                await self.emit_stt_usage_metrics()
            await self.cancel_task(self._receive_task)
            self._receive_task = None
        await self._disconnect_websocket()

    async def _connect_websocket(self):
        """Open a connection and send the session's configuration."""
        try:
            if self._websocket and self._websocket.state is State.OPEN:
                return
            logger.debug(f"{self}: Connecting to Fish Audio STT")
            headers = {"Authorization": f"Bearer {self._api_key}"}
            if self._settings.model:
                headers["model"] = self._settings.model
            config = self._session_settings(self._settings.given_fields())
            config["type"] = "config"
            config["audio"] = {
                "format": "pcm_s16le",
                "sample_rate": self.send_sample_rate,
                "channels": 1,
            }
            config["results"]["drafts"] = True
            config["results"]["tag_audio_events"] = False
            config["turn_detection"] = {"mode": "auto", "eager": self.eager_end_of_turn_enabled}
            config["context"]["history"] = list(self._history)
            message = ormsgpack.packb(config)
            websocket = await self._websocket_connect(
                self._url, additional_headers=headers, user_agent_header=USER_AGENT
            )
            await websocket.send(message)
            # Published only once configured, so no audio is sent ahead of the
            # configuration.
            self._websocket = websocket
            # A new session starts as if the bot weren't speaking.
            if self._agent_speaking:
                await self._send({"type": "agent_speaking", "speaking": True})
        except Exception as e:
            self._websocket = None
            await self.push_error(
                error_msg=f"Unable to connect to Fish Audio STT: {e}", exception=e
            )
            await self._call_event_handler("on_connection_error", f"{e}")

    async def _disconnect_websocket(self):
        """Close the connection and reset the session's state."""
        self._session_started.clear()
        self._unanswered_updates.clear()
        try:
            if self._websocket:
                logger.debug(f"{self}: Disconnecting from Fish Audio STT")
                await self._websocket.close()
        except Exception as e:
            logger.warning(f"{self} error closing websocket: {e}")
        finally:
            self._websocket = None
            await self._call_event_handler("on_disconnected")

    async def _send(self, message: dict[str, Any]):
        """Send a message, unless the connection is down."""
        websocket = self._websocket
        if not websocket or websocket.state is not State.OPEN:
            return
        try:
            await websocket.send(ormsgpack.packb(message))
        except Exception as e:
            logger.warning(f"{self} failed to send {message['type']}: {e}")

    async def _receive_messages(self):
        """Wait for the session to start, then handle its messages."""
        if not self._websocket:
            raise Exception("Websocket not connected")
        messages = aiter(self._websocket)
        confirmed = await self._receive_until_confirmed(
            messages, self._session_started, self._process_message, self._connection_timeout
        )
        if not confirmed:
            return
        await self._call_event_handler("on_connected")
        try:
            async for message in messages:
                await self._process_message(message)
        finally:
            await self._end_turn_cut_short()

    async def _process_message(self, message: str | bytes):
        if not isinstance(message, bytes):
            logger.warning(f"{self} received a text message: {message}")
            return
        data = ormsgpack.unpackb(message)
        match data["type"]:
            case "session_started":
                self._handle_session_started(data)
            case "speech_start":
                self._turn = _Turn()
            case "user_turn_taken":
                await self._handle_user_turn_taken()
            case "draft":
                await self._handle_draft(data)
            case "eager_end_of_turn":
                await self._handle_eager_end_of_turn(data)
            case "turn_resumed":
                await self._handle_turn_resumed()
            case "committed":
                await self._handle_committed(data)
            case "configured":
                await self._handle_configured(data)
            case "error":
                await self._handle_error(data)

    def _handle_session_started(self, data: dict[str, Any]):
        model = data["config"]["model"]
        logger.info(f"{self}: Session started ({model=}, request_id={data.get('request_id')})")
        if model != self._settings.model:
            # Fish Audio serves its default model for a name it doesn't know.
            logger.warning(
                f"{self}: Fish Audio is serving {model}, not the requested {self._settings.model}"
            )
        self._session_started.set()

    async def _handle_error(self, data: dict[str, Any]):
        error_type = data.get("error_type")
        category = None
        if error_type in ("invalid_config", "unsupported_audio"):
            # A new session would be refused for the same reason.
            category = ErrorCategory.INVALID_REQUEST
        await self.push_error(
            error_msg=(
                f"Fish Audio STT error {error_type}: {data.get('message')} "
                f"(request_id={data.get('request_id')})"
            ),
            category=category,
        )

    async def _handle_user_turn_taken(self):
        if self._turn:
            self._turn.taken = True
            await self._maybe_start_user_turn(self._turn)

    async def _handle_draft(self, data: dict[str, Any]):
        if not self._turn:
            return
        self._turn.text = self._plain_text(data["text"])
        await self._maybe_start_user_turn(self._turn)
        if self._turn.started and self._turn.text:
            await self.push_frame(
                InterimTranscriptionFrame(
                    self._turn.text,
                    self._user_id,
                    time_now_iso8601(),
                    self._language_of(data),
                    result=data,
                )
            )

    async def _handle_eager_end_of_turn(self, data: dict[str, Any]):
        if not self._turn:
            return
        self._turn.text = self._plain_text(data["text"])
        await self._maybe_start_user_turn(self._turn)
        if self._turn.started and self._turn.text:
            # The final transcript's text, which the predicted one is compared to.
            transcript = self._formatted_text(data["text"])
            await self._push_eager_end_of_turn(
                transcript,
                user_id=self._user_id,
                language=self._language_of(data),
                result=data,
            )
            await self._call_event_handler("on_eager_end_of_turn", transcript)

    async def _handle_turn_resumed(self):
        if self.eager_end_of_turn_pending:
            await self._cancel_eager_end_of_turn()
            await self._call_event_handler("on_turn_resumed")

    async def _maybe_start_user_turn(self, turn: _Turn):
        """Start the user's turn once they have taken it and said a word."""
        if turn.started or not turn.taken or not turn.text:
            return
        logger.debug(f"{self}: User started speaking")
        turn.started = True
        if not self._vad_force_turn_endpoint:
            # A new model reconnects once the turn ends.
            self._can_reconnect = False
            await self.broadcast_frame(ProposedUserStartedSpeakingFrame)

    async def _handle_committed(self, data: dict[str, Any]):
        """Push the final transcript of a user's turn, and end the turn."""
        turn = self._turn or _Turn()
        self._turn = None
        self._clear_eager_end_of_turn()
        # Whatever ended the turn, no more text is coming for it.
        self.confirm_finalize()

        turn.text = self._plain_text(data["text"])
        turn.taken = data.get("user_turn", True)
        await self._maybe_start_user_turn(turn)

        if turn.taken and turn.text:
            language = self._language_of(data)
            # Report usage before the transcription frame so tracing can attach
            # it to the STT span the frame closes.
            await self.emit_stt_usage_metrics()
            await self._push_transcription_runs(
                self._final_runs(data["text"]),
                language=language,
                result=data,
                finalized=not self._vad_force_turn_endpoint,
            )
            await self._handle_transcription(turn.text, True, language)
            self._add_to_history("user", turn.text)
        else:
            await self._push_transcription_finalized()
            if turn.text:
                await self._handle_other_speech(data, turn.text)

        await self._end_user_turn(turn)

    async def _handle_other_speech(self, data: dict[str, Any], text: str):
        """Report speech that isn't the user's turn: an acknowledgment or an aside."""
        if data.get("turn_kind") == "backchannel":
            await self.push_frame(UserBackchannelFrame(text, self._user_id, time_now_iso8601()))
            return
        transcript = self._formatted_text(data["text"])
        logger.debug(f"{self}: Aside: [{transcript}]")
        await self._call_event_handler("on_aside", transcript)

    async def _end_turn_cut_short(self):
        """End a turn whose connection closed before Fish Audio committed it.

        The transcript so far is pushed unfinalized. What the user says on a new
        connection is a new turn.
        """
        turn = self._turn
        self._turn = None
        if not turn or not turn.started:
            return
        logger.debug(f"{self}: Connection closed mid-turn, ending the turn")
        self._clear_eager_end_of_turn()
        if turn.text:
            await self.emit_stt_usage_metrics()
            await self.push_frame(TranscriptionFrame(turn.text, self._user_id, time_now_iso8601()))
            self._add_to_history("user", turn.text)
        await self._end_user_turn(turn)

    async def _end_user_turn(self, turn: _Turn):
        if not turn.started:
            return
        logger.debug(f"{self}: User stopped speaking")
        self._turn_has_words = turn.taken and bool(turn.text)
        if not self._vad_force_turn_endpoint:
            self._can_reconnect = True
            await self.broadcast_frame(ProposedUserStoppedSpeakingFrame)
            if self._need_reconnect:
                # In its own task, as it cancels the receive task this runs in.
                self._reconnect_task = self.create_task(
                    self._maybe_reconnect_on_user_stopped_speaking(), name="reconnect"
                )

    def _plain_text(self, text: str) -> str:
        """The text without speaker tags."""
        untagged = _SPEAKER_TAG.sub(" ", text)
        return " ".join(untagged.split())

    def _final_runs(self, text: str) -> list[tuple[TranscriptionSpeaker | None, str]]:
        """Split a final transcript into ``(speaker, formatted text)`` runs.

        Diarized text reads ``<|speaker:0|>Hello. <|speaker:1|>Hi.``
        """
        # What's before the first tag, then a label and its text for each tag.
        _, *tagged = _SPEAKER_TAG.split(text)
        labels = tagged[0::2]
        texts = [self._plain_text(part) for part in tagged[1::2]]
        words = [(part, label) for part, label in zip(texts, labels, strict=True) if part]
        return self._diarized_runs(self._plain_text(text), words or None)

    def _formatted_text(self, text: str) -> str:
        """A final transcript's text, with ``speaker_format`` applied to its runs."""
        runs = self._final_runs(text)
        return " ".join(run_text for _, run_text in runs)

    def _language_of(self, data: dict[str, Any]) -> Language | None:
        """The language detected in a message, or the one to expect if it has none."""
        code = data.get("language_code") or self._settings.language
        if not code:
            return None
        try:
            return Language(code)
        except ValueError:
            return None

    @traced_stt
    async def _handle_transcription(
        self, transcript: str, is_final: bool, language: Language | None = None
    ):
        """Record a transcription event for tracing."""
        pass
