#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Soniox Omnio speech-to-speech service over the Interactions WebSocket.

Omnio listens, decides when to speak, speaks, calls tools and handles being
talked over by itself. The pipeline streams the user's audio in and plays
Omnio's outputs out; there is no client-side turn detection, STT or TTS.
"""

import asyncio
import base64
import json
import re
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, NamedTuple

from loguru import logger
from websockets.asyncio.client import connect as websocket_connect
from websockets.exceptions import ConnectionClosed

from pipecat.adapters.llm.services.soniox_omnio_adapter import (
    SonioxOmnioLLMAdapter,
    SonioxOmnioLLMInvocationParams,
)
from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    CancelFrame,
    EndFrame,
    Frame,
    FunctionCallCancelFrame,
    FunctionCallResultFrame,
    InputAudioRawFrame,
    InputTextRawFrame,
    InterimTranscriptionFrame,
    InterruptionFrame,
    LLMContextFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMMessagesAppendFrame,
    LLMServiceMetadataFrame,
    LLMSetToolsFrame,
    LLMTextFrame,
    ProposedUserStartedSpeakingFrame,
    ProposedUserStoppedSpeakingFrame,
    TextType,
    TranscriptionFrame,
    TTSAudioRawFrame,
    TTSStartedFrame,
    TTSStoppedFrame,
    TTSTextFrame,
)
from pipecat.processors.aggregators import async_tool_messages
from pipecat.processors.aggregators.llm_context import (
    LLMContext,
    LLMContextMessage,
    LLMSpecificMessage,
    standard_message_text,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessorSetup
from pipecat.services.llm_service import FunctionCallFromLLM, LLMService, LLMWithBackendRole
from pipecat.services.settings import LLMSettings
from pipecat.services.soniox.errors import classify_error_code
from pipecat.services.soniox.omnio.frames import (
    SonioxOmnioEventFrame,
    SonioxOmnioPlaybackFrame,
    SonioxOmnioStateFrame,
)
from pipecat.services.soniox.omnio.playback import PlaybackTracker
from pipecat.services.soniox.stt import language_to_soniox_language
from pipecat.transcriptions.language import Language
from pipecat.turns.user_start import ExternalUserTurnStartStrategy
from pipecat.turns.user_stop import ExternalUserTurnStopStrategy
from pipecat.turns.user_turn_strategies import UserTurnStrategies
from pipecat.utils.string import UNSPACED_SCRIPT_CHAR_RE
from pipecat.utils.time import time_now_iso8601
from pipecat.utils.types import NOT_GIVEN, NotGiven, assert_given

from . import events

DEFAULT_MODEL = "omnio-v1"

AUDIO_FORMAT = "pcm_s16le"
MAX_AUDIO_MESSAGE_BYTES = 65536
STOP_TIMEOUT_SECS = 3.0

# Text up to its last word end: a space, or a character of a script written without spaces.
_WHOLE_WORDS_RE = re.compile(rf".*(?:\s|{UNSPACED_SCRIPT_CHAR_RE.pattern})", re.DOTALL)


def _prepare_language_hints(language_hints: list[Language] | None) -> list[str] | None:
    if language_hints is None:
        return None
    # Regional variants share a Soniox code; keep each code once, in order.
    return list(dict.fromkeys(language_to_soniox_language(lang) for lang in language_hints))


class _TypedText(NamedTuple):
    """A ``user_text`` sent to Omnio whose ``user_input`` is still to come.

    Parameters:
        text: The text sent.
        in_context: Whether the context already records it.
    """

    text: str
    in_context: bool


def _take_texts(text: str, typed: list[_TypedText]) -> str:
    """Remove the typed texts found in ``text`` from ``typed``.

    Returns:
        ``text`` without the typed texts the context already records.
    """
    for item in list(typed):
        if item.text in text:
            typed.remove(item)
            if item.in_context:
                text = text.replace(item.text, "", 1)
    return text


class _OutputStage(Enum):
    """Where an output is: each stage follows the one before, and any can be cancelled."""

    SEEN = "seen"  # A message about it arrived, but not its agent_output_start.
    STARTED = "started"  # Waiting for the outputs before it to play out.
    RELEASED = "released"  # Its frames go into the pipeline.
    CANCELLED = "cancelled"


@dataclass
class _OutputState:
    """One of Omnio's outputs, from its first message until its ``done`` is sent.

    Parameters:
        index: The output's index.
        stage: Where the output is.
        ended: Whether its ``agent_output_end`` arrived; it can arrive at any stage.
        buffered: Frames held back until the output is released.
        text: The text shown so far.
        partial_word: The unfinished word that ended the last audio chunk.
        audio_s: Seconds of audio pushed.
        reported_s: The last position reported.
    """

    index: int
    stage: _OutputStage = _OutputStage.SEEN
    ended: bool = False
    buffered: list[Frame] = field(default_factory=list)
    text: str = ""
    partial_word: str = ""
    audio_s: float = 0.0
    reported_s: float = 0.0


@dataclass
class SonioxOmnioLLMSettings(LLMSettings):
    """Settings for SonioxOmnioLLMService.

    Every field is sent once, in ``create``: the interaction cannot change
    them afterwards. The model and voice have defaults here; other unset
    fields are left to the server's.

    Parameters:
        voice: The voice Omnio speaks with.
        speed: Speech rate, 0.7 to 1.3.
        language_hints: Languages the user is expected to speak.
        initial_language: The language Omnio starts in.
        single_language: Whether to keep the whole interaction in one language.
        timezone: IANA time zone of the user.
        recognition_context: Domain, names and terms the user may say.
        voice_isolation_enabled: Whether to hear only the user.
        opening: Who speaks first (``{"mode": "user" | "agent", "text": ...}``).
            Unset, a trailing developer message in the context makes Omnio
            speak first, following it.
        typing_enabled: Whether typed user text is accepted.
        user_events_enabled: Whether user events are accepted.
        system_events_enabled: Whether system events are accepted.
        max_duration_ms: Longest time the interaction can stay connected.
        client_reference_id: Identifier the client chooses for the interaction.
        initial_state: Application state as the interaction starts.
        tool_timeout_secs: How long Omnio waits for each function tool's result.
    """

    voice: str | NotGiven = field(default_factory=lambda: NOT_GIVEN)
    speed: float | None | NotGiven = field(default_factory=lambda: NOT_GIVEN)
    language_hints: list[Language] | None | NotGiven = field(default_factory=lambda: NOT_GIVEN)
    initial_language: Language | None | NotGiven = field(default_factory=lambda: NOT_GIVEN)
    single_language: bool | None | NotGiven = field(default_factory=lambda: NOT_GIVEN)
    timezone: str | None | NotGiven = field(default_factory=lambda: NOT_GIVEN)
    recognition_context: dict[str, Any] | None | NotGiven = field(default_factory=lambda: NOT_GIVEN)
    voice_isolation_enabled: bool | None | NotGiven = field(default_factory=lambda: NOT_GIVEN)
    opening: dict[str, Any] | None | NotGiven = field(default_factory=lambda: NOT_GIVEN)
    typing_enabled: bool | None | NotGiven = field(default_factory=lambda: NOT_GIVEN)
    user_events_enabled: bool | None | NotGiven = field(default_factory=lambda: NOT_GIVEN)
    system_events_enabled: bool | None | NotGiven = field(default_factory=lambda: NOT_GIVEN)
    max_duration_ms: int | None | NotGiven = field(default_factory=lambda: NOT_GIVEN)
    client_reference_id: str | None | NotGiven = field(default_factory=lambda: NOT_GIVEN)
    initial_state: dict[str, str | None] | None | NotGiven = field(
        default_factory=lambda: NOT_GIVEN
    )
    tool_timeout_secs: int | None | NotGiven = field(default_factory=lambda: NOT_GIVEN)


class SonioxOmnioLLMService(LLMService[SonioxOmnioLLMAdapter]):
    """Soniox Omnio speech-to-speech service.

    Omnio hears the user's audio itself, so the pipeline needs no VAD or STT::

        transport.input() -> user_aggregator -> llm
        -> transport.output() -> assistant_aggregator

    The interaction starts on the first ``LLMContextFrame``, so queue an
    ``LLMRunFrame`` when the client connects; input audio before then is
    dropped.

    The first words Omnio hears of the user (``user_hearing``) propose the
    start of a user turn, and go upstream as interim transcriptions. The
    ``user_input`` that follows proposes its end, with the transcript. Typed
    text is heard and taken in the same way, but text sent from the context,
    which already holds it, proposes no turn. Omnio may hear words it never
    takes as input, such as a backchannel while it speaks; it then clears what
    it heard, and that closes the turn. A turn still open when Omnio's next
    output starts is closed then. The user aggregator resolves the proposals
    with the external turn strategies the service recommends in its metadata:
    no interruptions, and a turn ends on Omnio's proposal without waiting for a
    transcript, since one that Omnio dropped has none. Omnio decides when the
    user's turn ends and when it stops talking for the user, so don't add user
    mute strategies or turn interruptions on.

    The user talking over Omnio doesn't cancel function calls: Omnio cancels a
    call only when it times out or the interaction ends. An
    ``InterruptionFrame`` the app pushes cancels calls registered with
    ``cancel_on_interruption=True``.

    Typed text, including an RTVI client's, and appended user messages need
    ``typing_enabled``, and appended system or developer messages
    ``system_events_enabled``; Omnio rejects them otherwise.

    Event handlers available:

    - on_interaction_ready: Called with the interaction ID when the interaction starts.
    - on_interaction_ended: Called with the reason and message when the interaction ends.
    - on_agent_output_start: Called with the output's index when Omnio starts an
      output; an app that reports playback itself tracks outputs by it.

    Example::

        @llm.event_handler("on_interaction_ready")
        async def on_interaction_ready(service, interaction_id):
            ...
    """

    Settings = SonioxOmnioLLMSettings
    _settings: Settings

    adapter_class = SonioxOmnioLLMAdapter

    def __init__(
        self,
        *,
        api_key: str,
        base_url: str = "wss://interactions-rt.soniox.com/v1/interactions-websocket",
        settings: Settings | None = None,
        playout_delay_secs: float = 0.3,
        auto_playback_reports: bool = True,
        **kwargs,
    ):
        """Initialize the Soniox Omnio service.

        Args:
            api_key: Soniox API key.
            base_url: Interactions WebSocket URL.
            settings: Interaction settings, sent in ``create``.
            playout_delay_secs: How long audio takes from the output transport
                to the listener's ear. Subtracted from the position reports the
                service makes itself.
            auto_playback_reports: Whether the service reports how much of each
                output the listener heard, from a clock it starts when the
                output transport starts speaking. When False, the app reports
                with ``SonioxOmnioPlaybackFrame``; an output the app never
                reports ``done`` keeps Omnio's turn open and holds its next
                output back.
            **kwargs: Additional arguments passed to the parent LLMService.
        """
        default_settings = self.Settings(
            model=DEFAULT_MODEL,
            system_instruction=None,
            temperature=None,
            max_tokens=None,
            top_p=None,
            top_k=None,
            frequency_penalty=None,
            presence_penalty=None,
            seed=None,
            filter_incomplete_user_turns=False,
            user_turn_completion_config=None,
            voice="Emma",
            speed=None,
            language_hints=None,
            initial_language=None,
            single_language=None,
            timezone=None,
            recognition_context=None,
            voice_isolation_enabled=None,
            opening=None,
            typing_enabled=None,
            user_events_enabled=None,
            system_events_enabled=None,
            max_duration_ms=None,
            client_reference_id=None,
            initial_state=None,
            tool_timeout_secs=None,
        )
        if settings is not None:
            default_settings.apply_update(settings)

        super().__init__(settings=default_settings, **kwargs)

        self.api_key = api_key
        self.base_url = base_url
        self._tracker = (
            PlaybackTracker(playout_delay_secs=playout_delay_secs, clock=time.monotonic)
            if auto_playback_reports
            else None
        )

        self._websocket = None
        self._connect_task = None
        self._receive_task = None
        self._playback_task = None
        self._disconnecting = False
        self._stopping = False

        self._in_sample_rate = 0
        self._out_sample_rate = 0
        self._context: LLMContext | None = None
        self._interaction_id: str | None = None
        self._ready = False
        self._ended = asyncio.Event()
        self._error_received = False
        self._warned_audio_dropped = False
        self._warned_playback_frame = False
        self._user_turn_open = False
        # The context's last message when last seen, to find messages added since.
        self._last_context_message: LLMContextMessage | None = None
        # Texts Omnio has that the context may still record: transcripts pushed
        # and messages appended past the user aggregator.
        self._known_texts: list[str] = []
        # User texts sent, in order, whose user_input is still to come.
        self._typed_texts: list[_TypedText] = []
        # Messages from frames that arrived before the interaction was ready.
        self._pending_events: list[events.ClientEvent] = []
        self._open_function_calls: set[str] = set()

        self._outputs: dict[int, _OutputState] = {}
        # Messages about outputs up to this index, once they are gone, are stragglers.
        self._newest_finished_index = -1
        self._last_cancel_at = 0.0
        # Keeps an output's frames in order while it is released from another task.
        self._output_lock = asyncio.Lock()

        self._register_event_handler("on_interaction_ready")
        self._register_event_handler("on_interaction_ended")
        self._register_event_handler("on_agent_output_start")

    #
    # service properties
    #

    @property
    def accepts_intermediate_function_call_results(self) -> bool:
        """Omnio takes one result per tool call."""
        return False

    def llm_with_backend_role_objection(self, role: LLMWithBackendRole) -> str | None:
        """Decline both roles: Omnio reads the whole context only when the interaction starts.

        Args:
            role: The role the service is being asked to take.

        Returns:
            The reason.
        """
        return (
            f"{self.__class__.__name__} cannot be an LLMWithBackend {role}: Omnio takes the "
            "conversation only when the interaction starts, so assistant messages and tool "
            "results added to the context later never reach it"
        )

    def service_metadata_frame(self) -> LLMServiceMetadataFrame:
        """Recommend external turn strategies, resolved from Omnio's user turns.

        The stop strategy doesn't wait for a transcript: the transcript of a
        turn always comes before its proposed end, and a turn Omnio dropped
        has none.

        The frame's ``kind`` is left as a cascade LLM's on purpose: for a
        realtime service the aggregators defer the user-message write until
        the assistant responds, and that would place tool calls ahead of the
        user message that caused them.
        """
        return LLMServiceMetadataFrame(
            service_name=self.name,
            user_turn_strategies=UserTurnStrategies(
                start=[ExternalUserTurnStartStrategy(enable_interruptions=False)],
                stop=[ExternalUserTurnStopStrategy(wait_for_transcript=False)],
            ),
        )

    #
    # lifecycle
    #

    async def setup(self, setup: FrameProcessorSetup):
        """Set up the service. The connection waits for the first context.

        Args:
            setup: Configuration object containing setup parameters.
        """
        await super().setup(setup)
        self._in_sample_rate = setup.audio_in_sample_rate
        self._out_sample_rate = setup.audio_out_sample_rate

    async def stop(self, frame: EndFrame):
        """Send ``stop``, wait for ``interaction_ended``, then close.

        An output Omnio is still sending is cut off.

        Args:
            frame: The end frame triggering service shutdown.
        """
        await super().stop(frame)
        if self._ready:
            self._stopping = True
            await self.send_client_event(events.StopEvent())
            try:
                await asyncio.wait_for(self._ended.wait(), timeout=STOP_TIMEOUT_SECS)
            except TimeoutError:
                logger.warning(f"{self}: timed out waiting for interaction_ended")
        await self._disconnect()

    async def cancel(self, frame: CancelFrame):
        """Close the connection at once.

        Args:
            frame: The cancel frame triggering service cancellation.
        """
        await super().cancel(frame)
        await self._disconnect()

    async def cleanup(self):
        """Release tasks and the connection."""
        await super().cleanup()
        await self._disconnect()

    async def _update_settings(self, delta):
        """Keep the new settings and warn: the interaction can't change them."""
        changed = await super()._update_settings(delta)
        self._warn_unhandled_updated_settings(changed)
        return changed

    def _sync_registered_tool_handlers(self, tools: Any) -> None:
        """Register the first context's tools only: Omnio keeps calling those."""
        if self._context is None:
            super()._sync_registered_tool_handlers(tools)

    #
    # frame processing
    #

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        """Route pipeline frames to Omnio.

        - first ``LLMContextFrame``: connect and send ``create``; later ones: send
          the user, system and developer messages added since
        - ``InputAudioRawFrame``: binary audio
        - ``InputTextRawFrame``: ``user_text``; the frame stops here
        - ``LLMMessagesAppendFrame``: user messages as ``user_text``, the rest as ``event``
        - ``SonioxOmnioEventFrame`` / ``SonioxOmnioStateFrame``: ``event`` / ``state``
        - app ``InterruptionFrame``: ``stop_agent_output``
        - ``LLMSetToolsFrame``: warn, the tools are fixed
        - upstream ``BotStartedSpeakingFrame`` / ``BotStoppedSpeakingFrame``: the playback clock
        - ``SonioxOmnioPlaybackFrame``: ``position``, when the app reports playback

        Args:
            frame: The frame to process.
            direction: The direction of frame flow in the pipeline.
        """
        await super().process_frame(frame, direction)

        if isinstance(frame, LLMContextFrame):
            await self._handle_context(frame.context)
        elif isinstance(frame, InputAudioRawFrame):
            await self._send_user_audio(frame)
        elif isinstance(frame, InputTextRawFrame):
            await self._send_user_text(frame.text, in_context=False)
            # Not pushed on: the assistant aggregator records any text frame
            # but a transcription, so it would record the typed text as the bot's.
            return
        elif isinstance(frame, LLMMessagesAppendFrame):
            await self._handle_messages_append(frame)
        elif isinstance(frame, SonioxOmnioEventFrame):
            await self._send_event(frame)
        elif isinstance(frame, SonioxOmnioStateFrame):
            await self._send_state(frame)
        elif isinstance(frame, LLMSetToolsFrame):
            logger.warning(f"{self}: ignoring new tools: Omnio fixes its tools at create")
        elif isinstance(frame, BotStartedSpeakingFrame) and direction == FrameDirection.UPSTREAM:
            if self._tracker:
                self._tracker.on_bot_started_speaking()
        elif isinstance(frame, BotStoppedSpeakingFrame) and direction == FrameDirection.UPSTREAM:
            if self._tracker:
                self._tracker.on_bot_stopped_speaking()
        elif isinstance(frame, SonioxOmnioPlaybackFrame):
            await self._handle_playback_frame(frame)
            return
        elif isinstance(frame, InterruptionFrame):
            # Pushed first: the outputs dropped below have had their audio flushed by it.
            await self.push_frame(frame, direction)
            await self._handle_interruption()
            return

        await self.push_frame(frame, direction)

    async def push_frame(self, frame: Frame, direction: FrameDirection = FrameDirection.DOWNSTREAM):
        """Push a frame, sending function call results and cancels on as ``tool_result``.

        Function call results and cancellations are broadcast by the base
        service; the downstream copy is answered to Omnio here, and goes on to
        the assistant aggregator, which records it in the context.

        Args:
            frame: The frame to push.
            direction: The direction of frame pushing.
        """
        if direction == FrameDirection.DOWNSTREAM:
            if isinstance(frame, FunctionCallResultFrame):
                await self._handle_function_call_result(frame)
            elif isinstance(frame, FunctionCallCancelFrame):
                await self._handle_function_call_cancel(frame)
        await super().push_frame(frame, direction)

    def _is_stale_frame(self, frame: Frame, direction: FrameDirection) -> bool:
        """Keep every context frame, even one an interruption overtook.

        The first context opens the interaction (see :meth:`_handle_context`),
        so dropping it would leave the interaction unstarted. This service
        leaves ``kind`` as ``LLMServiceKind.CASCADE`` on purpose (see
        :meth:`service_metadata_frame`), so it opts out of the base check here.
        """
        return False

    async def _handle_context(self, context: LLMContext):
        """Open the interaction from the first context; send messages added to later ones.

        The connection opens in a task, so an interruption can't cancel it half
        way and frames don't wait on the handshake. Omnio closes a connection
        that gets no ``create`` within 10 seconds, so it opens only now.

        The aggregators record appended messages, such as an RTVI client's
        ``send-text``, instead of passing them on, so they are sent from here:
        user messages as ``user_text``, system and developer messages as
        ``event``. Messages Omnio already has are skipped. When the last
        message seen is gone, the context was trimmed or replaced: only its
        last message is sent, as Omnio keeps its own conversation.
        """
        first = self._context is None
        self._context = context
        messages = context.get_messages()
        last_seen = self._last_context_message
        self._last_context_message = messages[-1] if messages else None
        if first:
            self._connect_task = self.create_task(self._connect(), f"{self}::_connect")
            return
        new_start = 0
        if last_seen is not None:
            # By identity: a message can repeat an earlier one's text.
            new_start = next((i for i, m in enumerate(messages, 1) if m is last_seen), None)
            if new_start is None:
                logger.warning(
                    f"{self}: context messages were removed or replaced: Omnio keeps its own "
                    "conversation and takes only the last message"
                )
                new_start = len(messages) - 1
        for message in messages[new_start:]:
            if isinstance(message, LLMSpecificMessage):
                continue
            if async_tool_messages.parse_message(message) is not None:
                continue
            text = standard_message_text(message).strip()
            if not text or self._take_known_text(text):
                continue
            role = message.get("role")
            if role == "user":
                await self._send_user_text(text, in_context=True)
            elif role == "developer" or (role == "system" and message is not messages[0]):
                # A leading system message is the instructions, fixed at create.
                await self._send_when_ready(events.EventReportEvent(content=text, source="system"))

    def _take_known_text(self, text: str) -> bool:
        """Whether a context message holds only known texts, which are then forgotten."""
        for i, known in enumerate(self._known_texts):
            text = text.removeprefix(known).lstrip()
            if not text:
                del self._known_texts[: i + 1]
                return True
        return False

    async def _send_user_audio(self, frame: InputAudioRawFrame):
        """Send the user's audio as binary messages of at most 64 KiB."""
        if not self._ready:
            if not self._warned_audio_dropped:
                self._warned_audio_dropped = True
                logger.debug(
                    f"{self}: dropping input audio until the interaction is ready "
                    "(it starts on the first LLMContextFrame, such as from an LLMRunFrame)"
                )
            return
        audio = frame.audio
        for i in range(0, len(audio), MAX_AUDIO_MESSAGE_BYTES):
            await self._ws_send(audio[i : i + MAX_AUDIO_MESSAGE_BYTES])

    async def _handle_playback_frame(self, frame: SonioxOmnioPlaybackFrame):
        """Report the app's playback, unless the service reports by itself."""
        if self._tracker:
            if not self._warned_playback_frame:
                self._warned_playback_frame = True
                logger.warning(
                    f"{self}: ignoring SonioxOmnioPlaybackFrame: "
                    "the service reports playback itself (auto_playback_reports=True)"
                )
            return
        await self._report_position(frame.output_index, frame.played_secs, frame.done)

    async def _handle_messages_append(self, frame: LLMMessagesAppendFrame):
        """Put appended messages into the interaction as Omnio's own messages.

        A user message goes in as ``user_text``, which Omnio answers as typed
        input; any other message as a system ``event``. Behind a context
        aggregator the append never reaches here: the aggregator records it in
        the context, and it goes from there (see :meth:`_handle_context`).
        """
        for message in frame.messages:
            text = standard_message_text(message)
            if not text:
                continue
            self._known_texts.append(text.strip())
            role = message.get("role") if isinstance(message, dict) else None
            if role == "user":
                await self._send_user_text(text, in_context=True)
            else:
                await self._send_when_ready(events.EventReportEvent(content=text, source="system"))

    async def _send_event(self, frame: SonioxOmnioEventFrame):
        """Send an ``event`` message."""
        await self._send_when_ready(
            events.EventReportEvent(
                content=frame.content,
                source=frame.source,
                allow_interrupting_user=frame.allow_interrupting_user,
            )
        )

    async def _send_state(self, frame: SonioxOmnioStateFrame):
        """Send a ``state`` message."""
        await self._send_when_ready(events.StateEvent(name=frame.state_name, content=frame.content))

    async def _send_when_ready(self, event: events.ClientEvent):
        """Send a client message, or hold it until the interaction is ready."""
        if not self._ready:
            self._pending_events.append(event)
            return
        await self.send_client_event(event)

    async def _send_user_text(self, text: str, *, in_context: bool):
        """Send a ``user_text`` message, remembered until Omnio takes or rejects it."""
        self._typed_texts.append(_TypedText(text.strip(), in_context))
        await self._send_when_ready(events.UserTextEvent(text=text))

    async def _stop_agent_output(self):
        """Send ``stop_agent_output``: the app stopped Omnio's speech."""
        await self.send_client_event(events.StopAgentOutputEvent())

    async def _handle_interruption(self):
        """Stop Omnio's outputs: the interruption has already flushed their audio.

        Omnio cancels its queued outputs too, so they are dropped here rather
        than released. Each output gets its final report now; Omnio's cancels
        for them come later and are ignored.
        """
        if not self._ready:
            return
        await self._stop_agent_output()
        async with self._output_lock:
            outputs = [
                o for _, o in sorted(self._outputs.items()) if o.stage != _OutputStage.CANCELLED
            ]
            for output in outputs:
                await self._drop_output(output)
        for output in outputs:
            await self._send_final_report(output)

    #
    # connection
    #

    async def send_client_event(self, event: events.ClientEvent):
        """Send a client message as JSON.

        Args:
            event: The client event to send.
        """
        await self._ws_send(json.dumps(event.to_payload()))

    async def _connect(self):
        """Open the WebSocket and send ``create`` with the settings, tools and history."""
        assert self._context is not None
        params = await self.get_llm_adapter().get_llm_invocation_params(
            self._context, system_instruction=assert_given(self._settings.system_instruction)
        )
        instructions = params["instructions"]
        if not instructions:
            await self.push_error(
                error_msg="Omnio needs instructions: a leading system message in the context, "
                "or settings.system_instruction",
                force_treat_as_permanent=True,
            )
            return
        try:
            self._websocket = await websocket_connect(
                uri=self.base_url,
                additional_headers={"Authorization": f"Bearer {self.api_key}"},
            )
            self._receive_task = self.create_task(self._receive_task_handler())
        except Exception as e:
            self._websocket = None
            await self.push_error(
                error_msg=f"Error connecting: {e}", exception=e, force_treat_as_permanent=True
            )
            return
        await self.send_client_event(self._create_event(params, instructions))

    def _create_event(
        self, params: SonioxOmnioLLMInvocationParams, instructions: str
    ) -> events.CreateEvent:
        s = self._settings
        history = params["history"]
        initial_language = assert_given(s.initial_language)
        opening = assert_given(s.opening)
        # A trailing developer message is the app asking the bot to open the
        # conversation; it stays in the history as the instruction.
        last = history[-1] if history else {}
        if opening is None and last.get("type") == "event" and last.get("source") == "system":
            opening = {"mode": "agent"}
        tools = params["tools"]
        timeout = assert_given(s.tool_timeout_secs)
        if timeout is not None:
            tools = [{**tool, "timeout_seconds": timeout} for tool in tools]
        return events.CreateEvent(
            model=assert_given(s.model) or DEFAULT_MODEL,
            voice=assert_given(s.voice),
            instructions=instructions,
            speed=assert_given(s.speed),
            language_hints=_prepare_language_hints(assert_given(s.language_hints)),
            initial_language=language_to_soniox_language(initial_language)
            if initial_language
            else None,
            single_language=assert_given(s.single_language),
            timezone=assert_given(s.timezone),
            recognition_context=assert_given(s.recognition_context),
            voice_isolation_enabled=assert_given(s.voice_isolation_enabled),
            opening=opening,
            tools=tools or None,
            typing_enabled=assert_given(s.typing_enabled),
            user_events_enabled=assert_given(s.user_events_enabled),
            system_events_enabled=assert_given(s.system_events_enabled),
            input_audio_format=AUDIO_FORMAT,
            input_sample_rate=self._in_sample_rate,
            output_audio_format=AUDIO_FORMAT,
            output_sample_rate=self._out_sample_rate,
            max_duration_ms=assert_given(s.max_duration_ms),
            return_timestamps=True,
            client_reference_id=assert_given(s.client_reference_id),
            history=history or None,
            initial_state=assert_given(s.initial_state),
        )

    async def _disconnect(self):
        """Close the WebSocket and stop the receive and playback tasks."""
        try:
            self._disconnecting = True
            self._ready = False
            if self._connect_task:
                await self.cancel_task(self._connect_task)
                self._connect_task = None
            if self._websocket:
                await self._websocket.close()
                self._websocket = None
            if self._receive_task:
                await self.cancel_task(self._receive_task, timeout=1.0)
                self._receive_task = None
            if self._playback_task:
                await self.cancel_task(self._playback_task)
                self._playback_task = None
            self._pending_events.clear()
            self._open_function_calls.clear()
            self._user_turn_open = False
            self._known_texts.clear()
            self._typed_texts.clear()
        except Exception as e:
            await self.push_error(error_msg=f"Error disconnecting: {e}", exception=e)
        finally:
            self._disconnecting = False

    async def _ws_send(self, message: str | bytes):
        try:
            if not self._disconnecting and self._websocket:
                await self._websocket.send(message)
        except ConnectionClosed:
            # The receive task reports it, once.
            return
        except Exception as e:
            if self._disconnecting or not self._websocket:
                return
            await self.push_error(
                error_msg=f"Error sending: {e}", exception=e, force_treat_as_permanent=True
            )

    async def _receive_task_handler(self):
        """Parse and handle each server message."""
        assert self._websocket is not None
        try:
            async for message in self._websocket:
                try:
                    evt = events.parse_server_event(message)
                except ValueError as e:
                    logger.warning(f"{self}: ignoring unparseable server message: {e}")
                    continue
                await self._handle_server_event(evt)
            # The loop ends without an exception on a normal close.
            if not self._disconnecting and not self._ended.is_set() and not self._error_received:
                await self.push_error(
                    error_msg="Connection closed before the interaction ended",
                    force_treat_as_permanent=True,
                )
        except ConnectionClosed as e:
            if not self._disconnecting:
                await self.push_error(
                    error_msg=f"Connection closed: {e}",
                    exception=e,
                    force_treat_as_permanent=True,
                )
        finally:
            # No interaction_ended can come now, so stop() needn't wait for it.
            self._ended.set()

    async def _handle_server_event(self, evt: events.ServerEvent):
        """Dispatch a server message to its handler."""
        if isinstance(evt, events.InteractionReadyEvent):
            await self._handle_evt_interaction_ready(evt)
        elif isinstance(evt, events.InteractionEndedEvent):
            await self._handle_evt_interaction_ended(evt)
        elif isinstance(evt, events.ErrorEvent):
            await self._handle_evt_error(evt)
        elif isinstance(evt, events.RejectedEvent):
            await self._handle_evt_rejected(evt)
        elif isinstance(evt, events.UserHearingEvent):
            await self._handle_evt_user_hearing(evt)
        elif isinstance(evt, events.UserInputEvent):
            await self._handle_evt_user_input(evt)
        elif isinstance(evt, events.AgentOutputStartEvent):
            await self._handle_evt_agent_output_start(evt)
        elif isinstance(evt, events.AgentOutputTextEvent):
            await self._handle_evt_agent_output_text(evt)
        elif isinstance(evt, events.AgentOutputAudioEvent):
            await self._handle_evt_agent_output_audio(evt)
        elif isinstance(evt, events.AgentOutputTextEndEvent):
            await self._handle_evt_agent_output_text_end(evt)
        elif isinstance(evt, events.AgentOutputEndEvent):
            await self._handle_evt_agent_output_end(evt)
        elif isinstance(evt, events.AgentOutputCancelEvent):
            await self._handle_evt_agent_output_cancel(evt)
        elif isinstance(evt, events.ToolCallEvent):
            await self._handle_evt_tool_call(evt)
        elif isinstance(evt, events.ToolCancelEvent):
            await self._handle_evt_tool_cancel(evt)
        elif isinstance(evt, events.UnknownServerEvent):
            logger.debug(f"{self}: ignoring unknown server event {evt.type}")
        else:
            logger.debug(f"{self}: {evt.type}")

    #
    # interaction
    #

    async def _handle_evt_interaction_ready(self, evt: events.InteractionReadyEvent):
        """Start sending audio, frames and playback reports; call ``on_interaction_ready``."""
        self._interaction_id = evt.interaction_id
        self._out_sample_rate = evt.output_sample_rate or self._out_sample_rate
        # Before _ready, so a frame that arrives during a send joins the queue behind it.
        while self._pending_events:
            await self.send_client_event(self._pending_events.pop(0))
        self._ready = True
        self._playback_task = self.create_task(self._playback_task_handler())
        logger.info(f"{self}: interaction {evt.interaction_id} ready")
        await self._call_event_handler("on_interaction_ready", evt.interaction_id)

    async def _handle_evt_interaction_ended(self, evt: events.InteractionEndedEvent):
        """Call ``on_interaction_ended`` and close the connection."""
        self._ready = False
        self._ended.set()
        logger.info(f"{self}: interaction {self._interaction_id} ended: {evt.reason}")
        if evt.reason != "client_stop" and not self._error_received:
            await self.push_error(
                error_msg=f"Omnio interaction ended: {evt.reason} {evt.message or ''}".strip(),
                force_treat_as_permanent=True,
            )
        if self._playback_task:
            await self.cancel_task(self._playback_task)
            self._playback_task = None
        await self._call_event_handler("on_interaction_ended", evt.reason, evt.message)
        # The server keeps the socket open for a while after interaction_ended.
        if self._websocket:
            await self._websocket.close()
            self._websocket = None

    async def _handle_evt_error(self, evt: events.ErrorEvent):
        """Push an ``ErrorFrame``; fatal errors end the interaction."""
        self._error_received = True
        details = f"{evt.error_code} {evt.error_type}: {evt.error_message}"
        if evt.validation_errors:
            details += f" {evt.validation_errors}"
        await self.push_error(
            error_msg=f"Omnio error {details} (interaction {evt.request_id})",
            category=classify_error_code(evt.error_code),
            force_treat_as_permanent=True,
        )

    async def _handle_evt_rejected(self, evt: events.RejectedEvent):
        """Warn about a message the server refused."""
        logger.warning(f"{self}: {evt.type}: {evt.reason}: {evt.message}")
        # The rejection doesn't name its text: Omnio rejects a text as it
        # receives it, so it is the one sent last.
        if evt.type == "user_text_rejected" and self._typed_texts:
            self._typed_texts.pop()

    #
    # user
    #

    async def _handle_evt_user_hearing(self, evt: events.UserHearingEvent):
        """Open a user turn on the first words heard; push them as interim transcriptions.

        Empty, it closes the turn: Omnio dropped what it heard.
        """
        text = evt.final + evt.nonfinal
        if not text.strip():
            await self._close_user_turn()
            return
        # Omnio hears typed text too, before its user_input; text sent from the
        # context is already shown and recorded.
        text = _take_texts(text, list(self._typed_texts))
        if not text.strip():
            return
        if not self._user_turn_open:
            self._user_turn_open = True
            await self.broadcast_frame(ProposedUserStartedSpeakingFrame)
        await self.push_frame(
            InterimTranscriptionFrame(text, "", time_now_iso8601(), result=evt),
            FrameDirection.UPSTREAM,
        )

    async def _handle_evt_user_input(self, evt: events.UserInputEvent):
        """Close the user turn with what the user said, opening one if none is open."""
        text = evt.text
        if evt.typed:
            # One typed input can join several texts, and speech. The context
            # already holds the texts sent from it.
            text = _take_texts(text, self._typed_texts)
        if not text.strip():
            await self._close_user_turn()
            return
        if not self._user_turn_open:
            await self.broadcast_frame(ProposedUserStartedSpeakingFrame)
        self._user_turn_open = False
        self._known_texts.append(text.strip())
        await self.push_frame(
            TranscriptionFrame(text, "", time_now_iso8601(), result=evt),
            FrameDirection.UPSTREAM,
        )
        await self.broadcast_frame(ProposedUserStoppedSpeakingFrame)

    async def _close_user_turn(self):
        """Close a user turn Omnio heard but took no input from."""
        if self._user_turn_open:
            self._user_turn_open = False
            await self.broadcast_frame(ProposedUserStoppedSpeakingFrame)

    #
    # agent outputs
    #

    async def _handle_evt_agent_output_start(self, evt: events.AgentOutputStartEvent):
        """Open the output; release it into the pipeline when no other output is playing."""
        await self._close_user_turn()
        output = self._find_output(evt.output_index, create=True)
        if output:
            output.stage = _OutputStage.STARTED
            await self._call_event_handler("on_agent_output_start", evt.output_index)
            await self._release_next()

    async def _handle_evt_agent_output_text(self, evt: events.AgentOutputTextEvent):
        """Push the text chunk for display."""
        output = self._find_output(evt.output_index, create=True)
        if output:
            await self._push_text(output, evt.text)

    async def _handle_evt_agent_output_audio(self, evt: events.AgentOutputAudioEvent):
        """Push the audio, then the text spoken in it, or buffer them until the output is released.

        The output transport passes the text on once the audio before it has
        played, so on an interruption the assistant aggregator records only
        the words played.
        """
        output = self._find_output(evt.output_index, create=True)
        if not output:
            return
        frames: list[Frame] = []
        audio = base64.b64decode(evt.audio)
        if audio:
            frames.append(TTSAudioRawFrame(audio, self._out_sample_rate, 1))
        if evt.timestamps and evt.timestamps.characters:
            # Chunks split words: the unfinished word goes out with the next
            # chunk's text, so clients that show each frame apart see whole words.
            text = output.partial_word + "".join(evt.timestamps.characters)
            whole_words = _WHOLE_WORDS_RE.match(text)
            if whole_words:
                frames.append(self._spoken_text_frame(whole_words[0]))
                text = text[whole_words.end() :]
            output.partial_word = text
        await self._emit(output, *frames)

    def _spoken_text_frame(self, text: str) -> TTSTextFrame:
        frame = TTSTextFrame(text, text_type=TextType.SENTENCE)
        frame.includes_inter_frame_spaces = True
        return frame

    async def _handle_evt_agent_output_text_end(self, evt: events.AgentOutputTextEndEvent):
        """Push the output's complete text for display when no chunk carried it."""
        output = self._find_output(evt.output_index)
        if output and not output.text:
            await self._push_text(output, evt.text)

    async def _handle_evt_agent_output_end(self, evt: events.AgentOutputEndEvent):
        """Mark the output's audio complete; it finishes when it has played out."""
        output = self._find_output(evt.output_index)
        if output and not output.ended:
            output.ended = True
            frames: list[Frame] = [TTSStoppedFrame(), LLMFullResponseEndFrame()]
            if output.partial_word:
                frames.insert(0, self._spoken_text_frame(output.partial_word))
                output.partial_word = ""
            await self._emit(output, *frames)

    async def _handle_evt_agent_output_cancel(self, evt: events.AgentOutputCancelEvent):
        """Flush the output from the pipeline and send its final report.

        Cancels of the outputs queued behind it can follow, so the next one, if
        any is left, is released by the playback task a moment later.

        While the interaction stops, the pipeline plays its audio out instead
        and no report is sent.
        """
        output = self._find_output(evt.output_index, create=True)
        if not output:
            return
        logger.debug(f"{self}: output {output.index} cancelled: {evt.cause}")
        async with self._output_lock:
            playing = output.stage == _OutputStage.RELEASED and not (
                self._tracker and self._tracker.is_played_out(output.index)
            )
            if playing and not self._stopping:
                # First, so the transport drops the audio and the assistant
                # aggregator writes what was played before the output ends.
                await self.broadcast_interruption()
            await self._drop_output(output)
        if self._stopping:
            return
        self._last_cancel_at = time.monotonic()
        await self._send_final_report(output)

    async def _drop_output(self, output: _OutputState):
        """Cancel an output: drop its held frames and end it in the pipeline."""
        released = output.stage == _OutputStage.RELEASED
        output.stage = _OutputStage.CANCELLED
        output.buffered.clear()
        if released and not output.ended:
            await self.push_frame(TTSStoppedFrame())
            await self.push_frame(LLMFullResponseEndFrame())

    async def _send_final_report(self, output: _OutputState):
        """Send a cancelled output's ``done``: the tracker's position, or the app's last report."""
        if self._tracker:
            # None when the output already played out: its pending done still comes.
            report = self._tracker.cancel_output(output.index)
            if report:
                await self._report_position(output.index, report.played_s, True)
        else:
            await self._report_position(output.index, output.reported_s, True)

    def _find_output(self, output_index: int, *, create: bool = False) -> _OutputState | None:
        """Return the output, opening it if asked; None if unknown, finished or cancelled."""
        output = self._outputs.get(output_index)
        if output is None and create and output_index > self._newest_finished_index:
            output = self._outputs[output_index] = _OutputState(output_index)
        if output is None or output.stage == _OutputStage.CANCELLED:
            logger.debug(f"{self}: dropping a message about output {output_index}")
            return None
        return output

    async def _push_text(self, output: _OutputState, text: str):
        output.text += text
        # RTVI relies on LLMTextFrames for its "bot-llm-text" event, but the
        # assistant aggregator records the TTSTextFrames that come with the
        # audio, so the LLMTextFrame must not also be appended to the context.
        llm_text_frame = LLMTextFrame(text)
        llm_text_frame.append_to_context = False
        await self._emit(output, llm_text_frame)

    async def _emit(self, output: _OutputState, *frames: Frame):
        """Push an output's frames, or hold them until the output is released."""
        async with self._output_lock:
            if output.stage == _OutputStage.CANCELLED:
                return
            if output.stage == _OutputStage.RELEASED:
                for frame in frames:
                    await self._push_output_frame(output, frame)
            else:
                output.buffered.extend(frames)

    async def _push_output_frame(self, output: _OutputState, frame: Frame):
        """Push one of an output's frames, counting its audio for the reports."""
        if isinstance(frame, TTSAudioRawFrame):
            secs = len(frame.audio) / 2 / frame.sample_rate
            output.audio_s += secs
            if self._tracker:
                self._tracker.add_audio(output.index, secs)
        await self.push_frame(frame)
        if isinstance(frame, LLMFullResponseEndFrame) and self._tracker:
            self._tracker.end_output(output.index)

    async def _release_next(self):
        """Release the lowest started output once every output before it has played out.

        An output has played out when its ``done`` is sent or, with automatic
        reports, is waiting for the playout delay.
        """
        async with self._output_lock:
            for index in sorted(self._outputs):
                output = self._outputs[index]
                if output.stage == _OutputStage.CANCELLED:
                    continue
                if output.stage != _OutputStage.RELEASED:
                    if output.stage == _OutputStage.STARTED:
                        await self._release_output(index)
                    return
                if not (self._tracker and self._tracker.is_played_out(index)):
                    return

    async def _release_output(self, output_index: int):
        """Push an output's start frames and buffered frames into the pipeline."""
        output = self._outputs[output_index]
        output.stage = _OutputStage.RELEASED
        if self._tracker:
            self._tracker.start_output(output_index)
        await self.push_frame(LLMFullResponseStartFrame())
        await self.push_frame(TTSStartedFrame())
        for frame in output.buffered:
            await self._push_output_frame(output, frame)
        output.buffered.clear()

    async def _report_position(self, output_index: int, played_s: float, done: bool):
        """Send a ``position`` report; every report, automatic or from the app, comes here.

        Reports only grow and never pass the audio pushed so far; each output
        gets one ``done``, after which the next output may be released. A
        ``done`` before the output has ended counts as progress only. Reports on
        outputs that aren't in the pipeline are dropped.
        """
        output = self._outputs.get(output_index)
        if not output or output.stage not in (_OutputStage.RELEASED, _OutputStage.CANCELLED):
            logger.debug(f"{self}: dropping a position report for output {output_index}")
            return
        cancelled = output.stage == _OutputStage.CANCELLED
        done = done and (output.ended or cancelled)
        played_s = min(played_s, output.audio_s)
        if done:
            played_s = max(played_s, output.reported_s)
            del self._outputs[output_index]
            self._newest_finished_index = max(self._newest_finished_index, output_index)
        elif played_s <= output.reported_s:
            return
        output.reported_s = played_s
        await self._send_position(output_index, played_s, done)
        if done and not cancelled:
            await self._release_next()

    async def _send_position(self, output_index: int, played_s: float, done: bool):
        """Send a ``position`` report."""
        await self.send_client_event(
            events.PositionEvent(output_index=output_index, played_s=played_s, done=done)
        )

    async def _playback_task_handler(self):
        """Every 100 ms, send the tracker's reports and release the next output."""
        while True:
            await asyncio.sleep(0.1)
            if self._tracker:
                for report in self._tracker.poll():
                    await self._report_position(report.output_index, report.played_s, report.done)
            if time.monotonic() - self._last_cancel_at >= 0.1:
                await self._release_next()

    #
    # tools
    #

    async def _handle_evt_tool_call(self, evt: events.ToolCallEvent):
        """Run the function through the pipeline's registered handlers."""
        try:
            arguments = json.loads(evt.arguments) if evt.arguments else {}
        except json.JSONDecodeError as e:
            await self.push_error(
                error_msg=f"Invalid arguments for function call {evt.name}: {e}", exception=e
            )
            await self._send_tool_result(evt.call_id, error=f"Invalid JSON arguments: {e}")
            return
        self._open_function_calls.add(evt.call_id)
        await self.run_function_calls(
            [
                FunctionCallFromLLM(
                    context=self._context,
                    tool_call_id=evt.call_id,
                    function_name=evt.name,
                    arguments=arguments,
                )
            ]
        )

    async def _handle_evt_tool_cancel(self, evt: events.ToolCancelEvent):
        """Cancel the running function call; Omnio takes no result for it now."""
        self._open_function_calls.discard(evt.call_id)
        await self.cancel_function_call(evt.call_id, reason="Omnio cancelled it")

    async def _handle_function_call_result(self, frame: FunctionCallResultFrame):
        """Send the function's result as ``tool_result``."""
        if frame.tool_call_id not in self._open_function_calls:
            return
        is_final = frame.properties.is_final if frame.properties else True
        if not is_final:
            logger.warning(
                f"{self}: Omnio takes one result per tool call; dropping intermediate "
                f"result for {frame.function_name}:{frame.tool_call_id}"
            )
            return
        if frame.error:
            # The handler raised: the result is a message saying so.
            await self._send_tool_result(frame.tool_call_id, error=frame.result)
            return
        # Same encoding the assistant aggregator records in the context.
        result = (
            json.dumps(frame.result, ensure_ascii=False)
            if frame.result is not None
            else "COMPLETED"
        )
        await self._send_tool_result(frame.tool_call_id, result=result)

    async def _handle_function_call_cancel(self, frame: FunctionCallCancelFrame):
        """Send a cancelled call as a ``tool_result`` error."""
        if frame.tool_call_id not in self._open_function_calls:
            return
        await self._send_tool_result(
            frame.tool_call_id,
            error="The function call was cancelled before it produced a result.",
        )

    async def _send_tool_result(
        self, call_id: str, *, result: str | None = None, error: str | None = None
    ):
        """Answer a tool call with ``tool_result``; the call takes no other answer."""
        self._open_function_calls.discard(call_id)
        await self.send_client_event(
            events.ToolResultEvent(call_id=call_id, result=result, error=error)
        )
