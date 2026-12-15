#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Meta Muse Realtime Voice speech-to-speech service.

Muse Realtime Voice runs the whole voice loop on Meta's side: turn detection,
speech recognition, the model and speech synthesis, over a WebSocket. Its
events are described in :mod:`pipecat.services.meta.realtime.events`.
"""

import asyncio
import base64
import json
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Literal

from loguru import logger
from websockets.asyncio.client import ClientConnection
from websockets.asyncio.client import connect as websocket_connect
from websockets.exceptions import ConnectionClosed

from pipecat import version as pipecat_version
from pipecat.adapters.llm.services.meta_realtime_adapter import MetaRealtimeLLMAdapter
from pipecat.audio.utils import create_stream_resampler
from pipecat.frames.frames import (
    CancelFrame,
    EndFrame,
    Frame,
    FunctionCallCancelFrame,
    FunctionCallFromLLM,
    FunctionCallResultFrame,
    InputAudioRawFrame,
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
    TranscriptionFrame,
    TTSAudioRawFrame,
    TTSStartedFrame,
    TTSStoppedFrame,
    TTSTextFrame,
    UserStoppedSpeakingFrame,
)
from pipecat.metrics.metrics import LLMTokenUsage
from pipecat.processors.aggregators.llm_context import LLMContext, standard_message_text
from pipecat.processors.frame_processor import FrameDirection
from pipecat.services.llm_service import LLMService
from pipecat.services.meta.realtime import events
from pipecat.services.settings import LLMSettings
from pipecat.services.websocket_service import WS_CLOSE_TIMEOUT
from pipecat.turns.user_turn_strategies import ExternalUserTurnStrategies
from pipecat.utils.errors import ErrorCategory
from pipecat.utils.network import QuickFailureTracker, exponential_backoff_time
from pipecat.utils.text.base_text_aggregator import TextType
from pipecat.utils.time import time_now_iso8601
from pipecat.utils.tracing.service_decorators import traced_realtime_llm
from pipecat.utils.types import NOT_GIVEN, NotGiven, assert_given, is_given

META_REALTIME_WS_URL = "wss://api.meta.ai/v1/voice/realtime"
META_REALTIME_MODEL = "muse-realtime-voice-1.0"

# The function a CLIENT delegation runs.
CLIENT_DELEGATE_FUNCTION = "delegate"

# The instructions a session gets when none are set: the server replies, and
# takes preseeded history, only in a session that has instructions.
DEFAULT_INSTRUCTIONS = (
    "You are a helpful, friendly voice assistant. Keep replies brief and natural."
)

# Developer instructions sent ahead of a reply asked for with no new turn: the
# server takes a reply request only when something is new since its last turn,
# and a reply into an empty conversation is told that nothing came before.
CONTINUE_INSTRUCTION = "Respond now, continuing the conversation naturally."

START_INSTRUCTION = (
    "This is the start of a new conversation, and nothing has been said yet. "
    "Greet the user briefly. Don't refer to anything earlier."
)

# How long to wait for session.created once the handshake is sent.
_HANDSHAKE_TIMEOUT_SECS = 30.0

# A session that fails to open, or closes sooner than the tracker's stable
# duration after opening, is retried after a backoff that doubles each time,
# and the service gives up after the tracker's three failures in a row. A
# session that closes after running for longer (one that reached its time
# limit, say) is replaced at once.
_RETRY_MIN_WAIT_SECS = 1.0
_RETRY_MAX_WAIT_SECS = 4.0

# The user's audio that arrives while a session opens is held and sent at once
# when it opens, up to this much of the latest audio: the server closes a
# session whose audio arrives much faster than real time.
_PENDING_AUDIO_SECS = 1.0
_PENDING_AUDIO_BYTES = int(events.SAMPLE_RATE * 2 * _PENDING_AUDIO_SECS)
_MAX_APPEND_BYTES = 16384

# The server drops a client that sends nothing for about two minutes, without
# a close frame. When no user audio has been sent for this long, silence goes
# instead, in real time, until the user's audio resumes.
_IDLE_SILENCE_AFTER_SECS = 30.0
_SILENCE_CHUNK_SECS = 0.1

# What a CLIENT delegation's backend can do when the delegate function doesn't say.
_DEFAULT_CLIENT_CAPABILITY = "Look up information and take actions on the user's behalf."

# Settings that shape the session, which a change replaces.
_SESSION_FIELDS = frozenset(
    {
        "model",
        "system_instruction",
        "max_tokens",
        "voice",
        "turn_detection",
        "endpointing_delay_ms",
        "delegation",
        "responses_model",
        "reasoning_effort",
        "backend_description",
        "delegation_instructions",
        "web_search",
        "extensions",
    }
)


@dataclass
class MetaRealtimeLLMSettings(LLMSettings):
    """Settings for :class:`MetaRealtimeLLMService`.

    A Muse Realtime Voice session keeps the configuration it opened with, so
    changing any of these, or ``model``, ``system_instruction`` or
    ``max_tokens``, opens a new session with the conversation so far
    preseeded into it.

    Parameters:
        voice: Output voice, by its ID in the voice list in the docs, for
            example ``"rain"``. ``None`` uses the server's default voice. The
            server checks the ID and refuses an unknown one.
        turn_detection: ``"native_vad"`` (the default): the server detects the
            end of the user's turn and replies on its own, and its speech
            events drive Pipecat's user-turn frames. ``"manual_endpointing"``:
            Pipecat's turn strategies end turns; each
            ``UserStoppedSpeakingFrame`` commits the user's audio and asks for
            a reply once the server has transcribed the turn. A turn in which
            the server heard no speech isn't committed, and gets no reply.
        endpointing_delay_ms: How long the server waits after the user stops
            speaking before it ends the turn: 200, 400, 600, 800, 1000 or
            1500. ``native_vad`` only. ``None`` uses the server's default.
        delegation: How the context's functions reach the voice model.
            ``"auto"`` (the default): RESPONSES delegation when the context
            has functions, or CLIENT delegation when its only function is
            named ``delegate``. ``"responses"`` or ``"client"`` chooses one,
            and ``None`` turns delegation off.
        responses_model: The RESPONSES backend model. ``None`` uses the
            server's default. The server calls it with the service's key,
            which needs access to it.
        reasoning_effort: The backend model's reasoning effort, for example
            ``"low"``.
        backend_description: CLIENT delegation only: what the backend can do,
            one capability per line, for the delegation instructions the
            session gets. ``None`` uses the ``delegate`` function's
            description.
        delegation_instructions: The session's delegation instructions, sent
            as given when delegating, in either mode. ``None`` sends ones
            built from ``backend_description`` with CLIENT delegation, and
            none with RESPONSES delegation, whose server writes them from the
            functions.
        web_search: Let the RESPONSES backend answer from the web with the
            server's built-in ``web_search`` tool, which the Muse model runs
            itself, so no function of yours is called. With ``"auto"``
            delegation it turns on RESPONSES delegation even when the context
            has no functions. It has no effect with CLIENT delegation, or with
            delegation off.
    """

    voice: str | None | NotGiven = field(default_factory=lambda: NOT_GIVEN)
    turn_detection: Literal["native_vad", "manual_endpointing"] | NotGiven = field(
        default_factory=lambda: NOT_GIVEN
    )
    endpointing_delay_ms: int | None | NotGiven = field(default_factory=lambda: NOT_GIVEN)
    delegation: Literal["auto", "responses", "client"] | None | NotGiven = field(
        default_factory=lambda: NOT_GIVEN
    )
    responses_model: str | None | NotGiven = field(default_factory=lambda: NOT_GIVEN)
    reasoning_effort: str | None | NotGiven = field(default_factory=lambda: NOT_GIVEN)
    backend_description: str | None | NotGiven = field(default_factory=lambda: NOT_GIVEN)
    delegation_instructions: str | None | NotGiven = field(default_factory=lambda: NOT_GIVEN)
    web_search: bool | NotGiven = field(default_factory=lambda: NOT_GIVEN)


def _validate_settings(settings: LLMSettings) -> None:
    """Check the settings' given values the server would refuse.

    Raises:
        ValueError: If a value is out of range.
    """
    delay = getattr(settings, "endpointing_delay_ms", NOT_GIVEN)
    if is_given(delay) and delay is not None and delay not in events.ENDPOINTING_DELAYS_MS:
        raise ValueError(
            f"endpointing_delay_ms must be one of {events.ENDPOINTING_DELAYS_MS}, not {delay}"
        )
    turn_detection = getattr(settings, "turn_detection", NOT_GIVEN)
    if is_given(turn_detection) and turn_detection not in ("native_vad", "manual_endpointing"):
        raise ValueError(
            f"turn_detection must be 'native_vad' or 'manual_endpointing', not {turn_detection!r}"
        )
    web_search = getattr(settings, "web_search", NOT_GIVEN)
    if is_given(web_search) and not isinstance(web_search, bool):
        raise ValueError(f"web_search must be True or False, not {web_search!r}")
    delegation = getattr(settings, "delegation", NOT_GIVEN)
    if is_given(delegation) and delegation not in ("auto", "responses", "client", None):
        raise ValueError(
            f"delegation must be 'auto', 'responses', 'client' or None, not {delegation!r}"
        )
    for name, limit in (
        ("system_instruction", events.MAX_INSTRUCTIONS_CHARS),
        ("delegation_instructions", events.MAX_DELEGATION_INSTRUCTIONS_CHARS),
        ("backend_description", events.MAX_DELEGATION_INSTRUCTIONS_CHARS),
    ):
        value = getattr(settings, name, NOT_GIVEN)
        if is_given(value) and value and len(value) > limit:
            raise ValueError(f"{name} is limited to {limit} characters, not {len(value)}")


def _delegation_instructions(capabilities: list[str]) -> str:
    """Delegation instructions in the format the API documents, one capability per line."""
    lines = "\n".join(capabilities)
    return f"## Delegated Backend Capabilities\n\nThe backend can use these tools:\n{lines}"


def _bare_key(api_key: str) -> str:
    """The API key without a leading ``Bearer ``: the handshake takes the key itself."""
    key = api_key.strip()
    if key[:7].casefold() == "bearer ":
        key = key[7:].strip()
    return key


def _reply_nudge(last_item_role: str | None) -> str | None:
    """The developer instruction a reply needs first, given the newest item's role, if any."""
    if last_item_role is None:
        return START_INSTRUCTION
    if last_item_role == "assistant":
        return CONTINUE_INSTRUCTION
    return None


def _result_text(result: Any) -> str:
    """A function's result as text: the server takes no empty result."""
    if result is None or result == "":
        return "COMPLETED"
    if isinstance(result, str):
        return result
    return json.dumps(result, ensure_ascii=False)


@dataclass
class _SessionFailure:
    """Why a session didn't open.

    Parameters:
        message: What happened.
        exception: The exception, if one was raised.
        category: Why it failed, when known.
        refused: Whether the server refused the session's key or settings,
            which a retry can't change.
    """

    message: str
    exception: Exception | None = None
    category: ErrorCategory | None = None
    refused: bool = False


@traced_realtime_llm
class MetaRealtimeLLMService(LLMService[MetaRealtimeLLMAdapter]):
    """Meta's Muse Realtime Voice speech-to-speech service.

    Replaces speech-to-text, the LLM and text-to-speech in a pipeline: the
    user's audio goes to Muse Realtime Voice and the bot's audio comes back,
    with transcripts of both. Use it with
    :class:`~pipecat.processors.aggregators.llm_response_universal.LLMContextAggregatorPair`,
    and queue an :class:`~pipecat.frames.frames.LLMRunFrame` to have the bot
    speak first.

    A session keeps the configuration it opens with: the system instruction
    (or :data:`DEFAULT_INSTRUCTIONS`, since a session needs some), the
    context's functions and, as preseeded history, the context's turns. The
    delegation backend answers only a user turn that is new in the session, so
    when a restored conversation's last turn is the user's, that turn can't be
    delegated: the voice model answers it on its own, or says it couldn't. The
    service opens the session when the first context frame arrives, or the
    first user audio if that comes sooner. It opens a new one, with the
    conversation so far preseeded, when the instructions, functions or
    settings change, and when the server ends a session.

    The server takes a reply request only when something is new since its
    last turn, so a reply asked for right after one is preceded by the
    developer instruction :data:`CONTINUE_INSTRUCTION`, and a reply into an
    empty conversation by :data:`START_INSTRUCTION`.

    The context's functions run through delegation. By default they go to the
    server's backend model (RESPONSES delegation), which calls them; their
    results go back to the backend and the voice model speaks the answer. A
    context whose only function is named ``delegate`` gets CLIENT delegation
    instead: when the voice model hands off a request, ``delegate`` is called
    with the user's last transcript as ``request``, and the voice model
    answers with its result. A ``delegate`` call that an interruption cancels
    is settled without a reply.

    The voice model receives the system instruction as given, or
    :data:`DEFAULT_INSTRUCTIONS` when there is none. It delegates only the
    requests its delegation instructions say the backend handles. With CLIENT
    delegation the session gets them in the format the API documents, listing
    what ``backend_description``, or else the ``delegate`` function's
    description, says the backend can do. With RESPONSES delegation the server
    writes them from the functions' names and descriptions. Set
    ``delegation_instructions`` to send your own in either mode.

    The server drops a session that receives nothing for about two minutes,
    so after 30 seconds with no user audio (input paused, say) the service
    sends silence in real time until the user's audio resumes.

    With ``turn_detection="native_vad"`` (the default), the server detects
    turns and handles barge-in itself, so the pipeline needs no VAD analyzer.
    The server trims an interrupted reply in its conversation on its own.

    Muse Realtime Voice takes the user's turns as speech and takes no user or
    assistant text during a session. An
    :class:`~pipecat.frames.frames.LLMMessagesAppendFrame`'s system and
    developer messages go to the session as developer instructions as it
    arrives; with ``run_llm=True``, the voice model replies to them. Its user
    and assistant messages stay in the context and reach the server with the
    next session's preseeded history. A typed user message that asks for a
    reply (``run_llm=True``) gets a non-fatal error instead of a reply. A
    later ``LLMRunFrame`` starts no reply.

    A rejected API key or session is a permanent error. A session that fails
    to open, or that the server closes right after opening, is retried with
    backoff, and the service gives up, with a permanent error, after three
    failures in a row.

    Example::

        llm = MetaRealtimeLLMService(
            api_key=os.getenv("MODEL_API_KEY"),
            settings=MetaRealtimeLLMService.Settings(
                system_instruction="You are a helpful assistant.",
            ),
        )
    """

    Settings = MetaRealtimeLLMSettings
    _settings: Settings

    adapter_class = MetaRealtimeLLMAdapter

    def __init__(
        self,
        *,
        api_key: str | None = None,
        access_token: str | None = None,
        url: str = META_REALTIME_WS_URL,
        settings: Settings | None = None,
        start_audio_paused: bool = False,
        **kwargs,
    ):
        """Initialize the Muse Realtime Voice service.

        Args:
            api_key: Meta Model API key. It goes in the handshake's
                ``authorization.access_token`` in its bare ``LLM|<app>|<secret>``
                form, as the API documents it; a leading ``Bearer `` is stripped.
            access_token: A credential sent exactly as given as the handshake's
                ``authorization.access_token``, such as a shared secret issued
                for your account. Takes precedence over ``api_key``.
            url: WebSocket endpoint URL. Defaults to
                ``wss://api.meta.ai/v1/voice/realtime``.
            settings: Runtime-updatable settings overriding the defaults.
            start_audio_paused: Whether to start with the user's audio not sent
                to the server.
            **kwargs: Additional arguments passed to
                :class:`~pipecat.services.llm_service.LLMService`.

        Raises:
            ValueError: If neither ``api_key`` nor ``access_token`` is given, or
                if ``endpointing_delay_ms``, ``turn_detection`` or ``delegation``
                is out of range.
        """
        if not api_key and not access_token:
            raise ValueError("MetaRealtimeLLMService needs an api_key or an access_token")
        default_settings = self.Settings(
            model=META_REALTIME_MODEL,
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
            voice=None,
            turn_detection="native_vad",
            endpointing_delay_ms=None,
            delegation="auto",
            responses_model=None,
            reasoning_effort=None,
            backend_description=None,
            delegation_instructions=None,
            web_search=False,
        )
        if settings is not None:
            default_settings.apply_update(settings)
        _validate_settings(default_settings)

        super().__init__(settings=default_settings, **kwargs)

        self._api_key = api_key
        self._access_token = access_token
        self._url = url
        self._audio_input_paused = start_audio_paused
        self._resampler = create_stream_resampler()
        self._context: LLMContext | None = None

        self._websocket: ClientConnection | None = None
        self._receive_task: asyncio.Task | None = None
        self._connect_task: asyncio.Task | None = None
        # Sends silence while no user audio flows (see _IDLE_SILENCE_AFTER_SECS).
        self._idle_task: asyncio.Task | None = None
        self._last_user_audio_at = 0.0
        # The handshake the open session was opened with, and whether a
        # context had arrived by then.
        self._session_handshake: events.HandshakeRequest | None = None
        self._session_has_context = False
        self._session_opened_at = 0.0
        self._session_failures = QuickFailureTracker()
        self._disconnecting = False
        # Set once the pipeline ends: no more sessions open.
        self._closing = False

        # Held until a session opens.
        self._pending_audio = bytearray()
        self._response_pending = False

        # From response.create, or response.created, until response.done.
        self._response_active = False
        # From response.create until response.created: an error meanwhile
        # refuses the reply.
        self._response_requested = False
        self._response_id: str | None = None
        # The role of the conversation's newest item, None while it is empty.
        self._last_item_role: str | None = None
        # Whether the server has heard speech since the last push-to-talk
        # commit: a turn to commit.
        self._user_turn_open = False
        # A committed push-to-talk turn awaits its final transcript: the server
        # takes a response.create for the turn only after it.
        self._reply_on_transcript = False
        # A reply was asked for while one was running.
        self._response_owed = False
        # Appended messages that no reply has taken in yet.
        self._messages_awaiting_response = False
        self._response_start_pushed = False
        self._tts_started = False
        # Replies an interruption cancelled, whose audio still arriving is dropped.
        self._interrupted_response_ids: set[str] = set()
        self._cancel_next_response = False
        # The response.cancel events sent, so the error the server answers one
        # with when its reply had already ended can be told apart.
        self._cancel_event_ids: deque[str] = deque(maxlen=8)
        # The latest user turn's transcript: its deltas so far, then the final
        # one. The voice model can hand a request off before the final one
        # arrives.
        self._last_user_transcript = ""
        self._transcript_item_id: str | None = None
        self._transcript_deltas: list[str] = []

        # CLIENT delegations awaiting the delegate function's result.
        self._client_delegations: set[str] = set()
        # RESPONSES delegation: each unanswered call's delegation, the
        # delegations whose step is still announcing calls (until its
        # delegation.response.done), the delegations with results since the
        # last delegation.response.create, and those results with their
        # delegations. Results are held until the step runs, then go back
        # together in the order of the calls (_call_numbers).
        self._call_delegations: dict[str, str] = {}
        self._announcing_delegations: set[str] = set()
        self._answered_delegations: set[str] = set()
        self._held_results: dict[str, tuple[str, events.FunctionCallOutput]] = {}
        self._call_numbers: dict[str, int] = {}
        self._calls_made = 0

    def can_generate_metrics(self) -> bool:
        """Check if the service can generate usage metrics.

        Returns:
            True if metrics generation is supported.
        """
        return True

    @property
    def accepts_intermediate_function_call_results(self) -> bool:
        """The server takes one result per delegated call, so intermediate results are dropped.

        Returns:
            False.
        """
        return False

    def service_metadata_frame(self) -> LLMServiceMetadataFrame:
        """Realtime service; recommends external turn strategies when the server detects turns."""
        emits_turn_frames = not self._manual_endpointing()
        self._warn_if_realtime_service_emits_no_turn_frames(emits_turn_frames)
        return LLMServiceMetadataFrame(
            service_name=self.name,
            is_realtime_service=True,
            user_turn_strategies=ExternalUserTurnStrategies() if emits_turn_frames else None,
        )

    def set_audio_input_paused(self, paused: bool):
        """Set whether the user's audio is sent to the server.

        Args:
            paused: True to stop sending the user's audio, False to resume.
        """
        self._audio_input_paused = paused

    async def reset_conversation(self):
        """Replace the session with a new one, seeded from the context.

        The server holds the conversation for the life of a session; the new session
        starts with the context's turns as its history, so clear the context
        first to start over. It can't be called from the service's receive
        task.
        """
        logger.debug(f"{self}: resetting the conversation")
        self._session_failures.reset()
        await self._reconnect()

    #
    # lifecycle
    #

    async def stop(self, frame: EndFrame):
        """Stop the service and close the session.

        Args:
            frame: The end frame.
        """
        await super().stop(frame)
        self._closing = True
        await self._disconnect()

    async def cancel(self, frame: CancelFrame):
        """Cancel the service and close the session.

        Args:
            frame: The cancel frame.
        """
        await super().cancel(frame)
        self._closing = True
        await self._disconnect()

    async def cleanup(self):
        """Release the service's resources at teardown."""
        await super().cleanup()
        self._closing = True
        await self._disconnect()

    async def _update_settings(self, delta: Settings) -> dict[str, Any]:
        """Apply a settings delta, opening a new session if the session's settings changed.

        A delta with a value the server would refuse is ignored, with an error.
        """
        try:
            _validate_settings(delta)
        except ValueError as e:
            await self.push_error(
                error_msg=f"Ignoring the settings update: {e}", category=ErrorCategory.APPLICATION
            )
            return {}
        changed = await super()._update_settings(delta)
        if changed:
            # New settings get a fresh set of attempts.
            self._session_failures.reset()
        if changed.keys() & _SESSION_FIELDS:
            await self._update_session()
        self._warn_unhandled_updated_settings(changed.keys() - _SESSION_FIELDS)
        return changed

    #
    # frame processing
    #

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        """Process incoming frames from the pipeline.

        Args:
            frame: The frame to process.
            direction: The direction of frame flow in the pipeline.
        """
        await super().process_frame(frame, direction)

        if isinstance(frame, LLMContextFrame):
            await self._handle_context(frame.context, direction)
        elif isinstance(frame, InputAudioRawFrame):
            if not self._audio_input_paused:
                await self._send_user_audio(frame)
        elif isinstance(frame, InterruptionFrame):
            await self._interrupt_response()
        elif isinstance(frame, UserStoppedSpeakingFrame):
            await self._commit_user_turn()
        elif isinstance(frame, LLMMessagesAppendFrame):
            await self._add_appended_messages(frame)
        elif isinstance(frame, LLMSetToolsFrame):
            # A realtime session gets no context frame per turn, so the
            # registered handlers follow the new tools here.
            self._sync_registered_tool_handlers(frame.tools)
            await self._update_session()

        await self.push_frame(frame, direction)

    async def push_frame(self, frame: Frame, direction: FrameDirection = FrameDirection.DOWNSTREAM):
        """Push a frame, sending function call outcomes to the server on the way.

        Function call results and cancellations are broadcast by the base
        service; the downstream copy is observed here and sent to the server.

        Args:
            frame: The frame to push.
            direction: The direction of frame pushing.
        """
        if direction == FrameDirection.DOWNSTREAM:
            if isinstance(frame, FunctionCallResultFrame):
                await self._send_function_call_result(frame)
            elif isinstance(frame, FunctionCallCancelFrame):
                # Only a call that timed out asks for a reply; an interruption doesn't.
                await self._answer_call(frame.tool_call_id, "CANCELLED", reply=frame.run_llm)
        await super().push_frame(frame, direction)

    async def _handle_context(self, context: LLMContext, direction: FrameDirection):
        first = self._context is None
        self._context = context
        # A session that user audio opened before the first context needs the
        # context's instructions, functions and history.
        await self._update_session()
        # The first context makes the bot speak first. After that, a context
        # frame travelling upstream comes from the assistant aggregator, asking
        # for a reply to what was appended since the last one.
        if first or (direction == FrameDirection.UPSTREAM and self._messages_awaiting_response):
            await self._create_response()

    async def _send_user_audio(self, frame: InputAudioRawFrame):
        if not self._start_session():
            return
        audio = frame.audio
        if frame.sample_rate != events.SAMPLE_RATE:
            audio = await self._resampler.resample(audio, frame.sample_rate, events.SAMPLE_RATE)
        if not audio:
            return
        self._last_user_audio_at = time.monotonic()
        if self._websocket is None:
            # Held until the session opens.
            self._pending_audio.extend(audio)
            del self._pending_audio[: max(0, len(self._pending_audio) - _PENDING_AUDIO_BYTES)]
            return
        if self._pending_audio:
            # Queued behind the held audio still being sent, so it all reaches
            # the server in order.
            self._pending_audio.extend(audio)
            return
        await self._append_audio(audio)

    async def _append_audio(self, audio: bytes):
        for start in range(0, len(audio), _MAX_APPEND_BYTES):
            chunk = base64.b64encode(audio[start : start + _MAX_APPEND_BYTES]).decode("utf-8")
            await self._send(events.InputAudioBufferAppendEvent(audio=chunk))

    async def _idle_task_handler(self, websocket: ClientConnection):
        """Send silence in real time while the session gets no user audio.

        Silence holds no speech, so it starts no turn: with push-to-talk, a
        turn is committed only once the server has heard speech in it.
        """
        silence = b"\x00\x00" * int(events.SAMPLE_RATE * _SILENCE_CHUNK_SECS)
        chunk = base64.b64encode(silence).decode("utf-8")
        while self._websocket is websocket:
            idle = time.monotonic() - self._last_user_audio_at
            if idle < _IDLE_SILENCE_AFTER_SECS:
                await asyncio.sleep(max(_SILENCE_CHUNK_SECS, _IDLE_SILENCE_AFTER_SECS - idle))
                continue
            await self._send(events.InputAudioBufferAppendEvent(audio=chunk))
            await asyncio.sleep(_SILENCE_CHUNK_SECS)

    async def _stop_idle_silence(self):
        if self._idle_task:
            await self.cancel_task(self._idle_task)
            self._idle_task = None

    async def _interrupt_response(self):
        # Whatever the interrupted reply was going to say is moot, and so is a
        # reply owed behind it: the user's turn makes one of its own.
        self._response_owed = False
        if self._response_active:
            if self._response_id is not None:
                self._interrupted_response_ids.add(self._response_id)
            else:
                # Asked for, but not started yet.
                self._cancel_next_response = True
            await self._send_cancel(self._response_id)
        await self.stop_all_metrics()
        await self._end_response()

    async def _send_cancel(self, response_id: str | None):
        cancel = events.ResponseCancelEvent(response_id=response_id)
        self._cancel_event_ids.append(cancel.event_id)
        await self._send(cancel)

    async def _commit_user_turn(self):
        # With native_vad the server ends turns itself.
        if not self._manual_endpointing() or self._websocket is None:
            return
        if not self._user_turn_open:
            # The server takes a commit only after speech_started for the turn.
            logger.debug(
                f"{self}: the server heard no speech in the user's turn; not committing it"
            )
            return
        self._user_turn_open = False
        self._reply_on_transcript = True
        await self._send(events.InputAudioBufferCommitEvent())

    async def _add_appended_messages(self, frame: LLMMessagesAppendFrame):
        """Send an append's system and developer messages as developer instructions.

        The server takes no user or assistant text during a session, so those
        messages aren't sent: the aggregator records them in the context, and
        the next session's preseeded history carries them. A typed user
        message that asks for a reply gets a non-fatal error instead.

        Whether the voice model replies to the instructions is the aggregator's
        call: an append that asks to run comes back as the context frame the
        assistant aggregator pushes upstream (see :meth:`_handle_context`).
        With no session open, nothing is sent: the next session's history
        comes from the context.
        """
        typed_user_turn = False
        for message in frame.messages:
            role = message.get("role") if isinstance(message, dict) else None
            if role == "user" or role == "assistant":
                typed_user_turn = typed_user_turn or role == "user"
                continue
            text = self._item_text(standard_message_text(message))
            if not text:
                continue
            await self._send_item(events.ConversationItem.instruction(text))
            self._messages_awaiting_response = True
        if typed_user_turn and frame.run_llm:
            # The reply would answer a turn the server never received.
            self._messages_awaiting_response = False
            await self.push_error(
                error_msg=(
                    "Muse Realtime Voice takes the user's turns as speech, so it doesn't "
                    "reply to a typed user message. The message stays in the context for "
                    "the next session."
                ),
                category=ErrorCategory.APPLICATION,
            )

    async def _send_item(self, item: events.ConversationItem):
        if self._websocket is None:
            return
        await self._send(events.ConversationItemCreateEvent(item=item))
        self._last_item_role = item.role

    def _item_text(self, text: str) -> str:
        """The text, cut to what one conversation item takes (the server allows 1,024 tokens)."""
        if len(text) <= events.MAX_ITEM_TEXT_CHARS:
            return text
        logger.warning(
            f"{self}: cutting a {len(text)}-character message to the "
            f"{events.MAX_ITEM_TEXT_CHARS} characters a conversation item takes"
        )
        return text[: events.MAX_ITEM_TEXT_CHARS]

    async def _create_response(self):
        if self._websocket is None:
            self._response_pending = self._start_session()
            return
        if self._response_active:
            # The server refuses a reply asked for while another is running.
            self._response_owed = True
            return
        # A reply with no new turn since the last one gets a developer instruction first.
        nudge = _reply_nudge(self._last_item_role)
        if nudge:
            await self._send_item(events.ConversationItem.instruction(nudge))
        self._response_active = True
        self._response_requested = True
        await self._send(events.ResponseCreateEvent())
        await self._push_response_start()
        await self.start_processing_metrics()
        await self.start_ttfb_metrics()

    async def _push_response_start(self):
        if not self._response_start_pushed:
            self._response_start_pushed = True
            await self.push_frame(LLMFullResponseStartFrame())

    async def _end_response(self):
        """Close the reply frames that are open."""
        if self._tts_started:
            self._tts_started = False
            await self.push_frame(TTSStoppedFrame())
        if self._response_start_pushed:
            self._response_start_pushed = False
            await self.push_frame(LLMFullResponseEndFrame())

    #
    # function calls
    #

    async def _send_function_call_result(self, frame: FunctionCallResultFrame):
        is_final = frame.properties.is_final if frame.properties else True
        if not is_final:
            logger.warning(
                f"{self}: the server takes one result per delegated call; dropping the intermediate "
                f"result for {frame.function_name}"
            )
            return
        properties = frame.properties
        run_llm = (
            properties.run_llm
            if properties is not None and properties.run_llm is not None
            else frame.run_llm
        )
        await self._answer_call(
            frame.tool_call_id, _result_text(frame.result), reply=run_llm is not False
        )

    async def _answer_call(self, call_id: str, text: str, *, reply: bool = True):
        """Give the server a delegated call's result.

        Args:
            call_id: The CLIENT delegation or RESPONSES function call it answers.
            text: The result.
            reply: Whether the voice model speaks a CLIENT delegation's result. A RESPONSES
                delegation's backend takes every result and answers once it
                has them all.
        """
        if call_id in self._client_delegations:
            self._client_delegations.discard(call_id)
            item = events.ConversationItem.delegation_output(call_id, self._item_text(text))
            await self._send_item(item)
            if reply:
                # The server takes this one even while a reply is running.
                await self._send(events.ResponseCreateEvent())
            return
        delegation_id = self._call_delegations.pop(call_id, None)
        if delegation_id is None:
            # The session or delegation the call came from has ended.
            logger.debug(f"{self}: no open delegation for call {call_id}")
            return
        output = events.FunctionCallOutput(call_id=call_id, output=events.TextValue(value=text))
        self._held_results[call_id] = (delegation_id, output)
        self._answered_delegations.add(delegation_id)
        await self._step_delegations()

    async def _step_delegations(self):
        """Run the backend's next step once the delegations it steps have all their results.

        ``delegation.response.create`` steps every delegation with a result
        since the last one and gives each of their unanswered calls a
        placeholder, so it waits until those delegations' calls are all
        announced and answered.
        """
        if not self._answered_delegations:
            return
        waiting = self._announcing_delegations.union(self._call_delegations.values())
        if not self._answered_delegations.isdisjoint(waiting):
            return
        self._answered_delegations.clear()
        # The server pairs outputs with calls in the order they arrive, so they go in call order.
        held = sorted(self._held_results.items(), key=lambda kv: self._call_numbers.get(kv[0], 0))
        self._held_results.clear()
        for call_id, (_, output) in held:
            self._call_numbers.pop(call_id, None)
            await self._send(events.DelegationItemCreateEvent(item=output))
        await self._send(events.DelegationResponseCreateEvent())

    async def _run_delegated_call(self, call_id: str, name: str, arguments: dict[str, Any]):
        await self.run_function_calls(
            [
                FunctionCallFromLLM(
                    function_name=name,
                    tool_call_id=call_id,
                    arguments=arguments,
                    context=self._context,
                )
            ]
        )

    #
    # the session
    #

    def _manual_endpointing(self) -> bool:
        return self._settings.turn_detection == "manual_endpointing"

    def _delegation_type(
        self, tools: list[dict[str, Any]]
    ) -> Literal["CLIENT", "RESPONSES"] | None:
        mode = assert_given(self._settings.delegation)
        if mode == "auto":
            names = [tool.get("name") for tool in tools]
            if not names:
                # The built-in web search needs RESPONSES delegation, functions or not.
                return "RESPONSES" if assert_given(self._settings.web_search) else None
            return "CLIENT" if names == [CLIENT_DELEGATE_FUNCTION] else "RESPONSES"
        if mode == "responses":
            return "RESPONSES"
        if mode == "client":
            return "CLIENT"
        return None

    def _session_delegation_instructions(
        self, delegation: Literal["CLIENT", "RESPONSES"] | None, tools: list[dict[str, Any]]
    ) -> str | None:
        """The delegation instructions setting, or for CLIENT delegation, built ones."""
        if delegation is None:
            return None
        given = assert_given(self._settings.delegation_instructions)
        if given:
            return given
        if delegation == "RESPONSES":
            # The server writes them from the backend's functions.
            return None
        # CLIENT delegation needs them, or the voice model doesn't delegate.
        description = assert_given(self._settings.backend_description)
        if description:
            lines = [line.strip() for line in description.splitlines() if line.strip()]
            capabilities = [line if line.startswith(("-", "*")) else f"- {line}" for line in lines]
        else:
            delegate = next((t for t in tools if t.get("name") == CLIENT_DELEGATE_FUNCTION), {})
            what = " ".join((delegate.get("description") or "").split())
            capabilities = [f"- `{CLIENT_DELEGATE_FUNCTION}`: {what or _DEFAULT_CLIENT_CAPABILITY}"]
        instructions = _delegation_instructions(capabilities)
        if len(instructions) > events.MAX_DELEGATION_INSTRUCTIONS_CHARS:
            logger.warning(
                f"{self}: cutting the delegation instructions to "
                f"{events.MAX_DELEGATION_INSTRUCTIONS_CHARS} characters"
            )
            instructions = instructions[: events.MAX_DELEGATION_INSTRUCTIONS_CHARS]
        return instructions

    def _delegation_config(
        self, delegation: Literal["CLIENT", "RESPONSES"] | None, tools: list[dict[str, Any]]
    ) -> events.Delegation | None:
        web_search = assert_given(self._settings.web_search)
        if delegation != "RESPONSES" and web_search:
            logger.warning(
                f"{self}: web_search needs server-side (RESPONSES) delegation, so it's off "
                f"for this session"
            )
        if delegation is None:
            return None
        if delegation == "CLIENT":
            return events.Delegation(type="CLIENT")
        effort = assert_given(self._settings.reasoning_effort)
        backend_tools = [t for t in tools if t.get("name") != CLIENT_DELEGATE_FUNCTION]
        if web_search:
            backend_tools.append({"type": "web_search"})
        responses = events.ResponsesDelegation(
            model=assert_given(self._settings.responses_model),
            tools=backend_tools or None,
            reasoning=events.Reasoning(effort=effort) if effort else None,
        )
        if not responses.model_dump(exclude_none=True):
            responses = None
        return events.Delegation(type="RESPONSES", responses=responses)

    async def _build_handshake(self) -> events.HandshakeRequest:
        """The handshake that opens a session for the current context and settings."""
        s = self._settings
        params = await self.get_llm_adapter().get_llm_invocation_params(
            self._context or LLMContext(),
            system_instruction=assert_given(s.system_instruction),
        )
        tools = params["tools"]
        delegation = self._delegation_type(tools)
        manual = self._manual_endpointing()
        vad_settings = events.VadSettings(
            type="manual_endpointing" if manual else "native_vad",
            endpointing_delay_ms=None if manual else assert_given(s.endpointing_delay_ms),
        )
        return events.HandshakeRequest(
            model=assert_given(s.model) or META_REALTIME_MODEL,
            session=events.SessionConfig(
                audio=events.AudioConfig(
                    input=events.AudioInput(
                        turn_detection=events.TurnDetection(
                            # With locally driven turns, the service asks for
                            # each reply.
                            create_response=not manual,
                            vad_settings=vad_settings,
                        )
                    ),
                    output=events.AudioOutput(voice=assert_given(s.voice)),
                ),
                # A session needs instructions (see DEFAULT_INSTRUCTIONS).
                instructions=params["system_instruction"] or DEFAULT_INSTRUCTIONS,
                delegation_instructions=self._session_delegation_instructions(delegation, tools),
                max_output_tokens=assert_given(s.max_tokens),
                delegation=self._delegation_config(delegation, tools),
                preseeded_history=params["preseeded_history"] or None,
            ),
            authorization=events.Authorization(
                access_token=self._access_token or _bare_key(self._api_key or "")
            ),
        )

    @staticmethod
    def _session_key(handshake: events.HandshakeRequest, *, with_history: bool) -> dict[str, Any]:
        """What a session is opened with, to tell whether a change needs a new one."""
        key = handshake.model_dump(exclude={"authorization"}, exclude_none=True)
        if not with_history:
            key["session"].pop("preseeded_history", None)
        return key

    async def _session_outdated(
        self, handshake: events.HandshakeRequest, *, with_history: bool
    ) -> bool:
        """Whether the context or settings now need a session other than ``handshake`` opens."""
        current = await self._build_handshake()
        return self._session_key(current, with_history=with_history) != self._session_key(
            handshake, with_history=with_history
        )

    async def _update_session(self):
        """Open a new session if the context or settings changed what the open one needs.

        Changes to the conversation alone don't, since the session keeps its
        own; but a session opened before any context arrived lacks the
        context's history too.
        """
        if self._websocket is None or self._session_handshake is None:
            # A session that is opening is checked once it opens.
            return
        if not await self._session_outdated(
            self._session_handshake, with_history=not self._session_has_context
        ):
            self._session_has_context = self._context is not None
            return
        logger.info(f"{self}: the session's configuration changed; opening a new session")
        await self._reconnect()

    def _start_session(self, delay: float = 0.0) -> bool:
        """Start opening a session, unless one is open or opening.

        Args:
            delay: How long to wait before connecting.

        Returns:
            Whether a session is open or opening.
        """
        if self._websocket is not None or self._connect_task is not None:
            return True
        if self._closing or self._disconnecting or not self.is_usable:
            return False
        self._connect_task = self.create_task(self._connect_task_handler(delay), "connect")
        return True

    def _retry_delay(self) -> float:
        return exponential_backoff_time(
            self._session_failures.count,
            min_wait=_RETRY_MIN_WAIT_SECS,
            max_wait=_RETRY_MAX_WAIT_SECS,
        )

    async def _connect_task_handler(self, delay: float):
        """Open a session, retrying with backoff until one opens or the service gives up."""
        try:
            while True:
                if delay:
                    await asyncio.sleep(delay)
                built_with_context = self._context is not None
                handshake = await self._build_handshake()
                opened = await self._open_session(handshake)
                if isinstance(opened, _SessionFailure):
                    retry_delay = await self._report_session_failure(opened)
                    if retry_delay is None:
                        return
                    delay = retry_delay
                    continue
                if await self._session_outdated(handshake, with_history=not built_with_context):
                    # The context or settings changed while the session opened.
                    await self._close_quietly(opened)
                    delay = 0.0
                    continue
                await self._start_receiving(opened, handshake)
                return
        finally:
            self._connect_task = None

    async def _report_session_failure(self, failure: _SessionFailure) -> float | None:
        """Report a session that didn't open.

        Returns:
            How long to wait before trying again, or None to stop trying.
        """
        if failure.refused:
            await self.push_error(
                error_msg=failure.message,
                exception=failure.exception,
                category=failure.category,
                force_treat_as_permanent=True,
            )
            return None
        result = self._session_failures.record(0.0)
        if result.should_give_up:
            await self.push_error(
                error_msg=f"{failure.message} (giving up after "
                f"{self._session_failures.count} failures in a row)",
                exception=failure.exception,
                category=failure.category,
                force_treat_as_permanent=True,
            )
            return None
        await self.push_error(
            error_msg=failure.message, exception=failure.exception, category=failure.category
        )
        if not self.is_usable:
            # The error's category is a permanent one (an HTTP 401, say).
            return None
        delay = self._retry_delay()
        logger.warning(f"{self}: opening a Muse Realtime Voice session in {delay:.1f}s")
        return delay

    async def _open_session(
        self, handshake: events.HandshakeRequest
    ) -> ClientConnection | _SessionFailure:
        """Connect and send the handshake.

        Returns:
            The connection, once the session is open, or why it didn't open.
        """
        try:
            websocket = await websocket_connect(
                self._url,
                additional_headers={
                    "User-Agent": f"Meta/1.0 (integration=Pipecat/{pipecat_version()})"
                },
                max_size=None,
                close_timeout=WS_CLOSE_TIMEOUT,
            )
        except Exception as e:
            return _SessionFailure(f"Unable to connect to Muse Realtime Voice: {e}", e)

        wire = handshake.to_wire()
        # The key travels in the handshake, so a rejected key is answered with
        # an error event instead of a refused HTTP upgrade.
        try:
            await websocket.send(json.dumps(wire))
            first = events.parse_server_event(
                await asyncio.wait_for(websocket.recv(), _HANDSHAKE_TIMEOUT_SECS)
            )
        except asyncio.CancelledError:
            websocket.transport.abort()
            raise
        except ConnectionClosed as e:
            if e.rcvd is not None and e.rcvd.code == events.CLOSE_POLICY_VIOLATION:
                return _SessionFailure(
                    f"Muse Realtime Voice refused the session: {e}",
                    e,
                    ErrorCategory.AUTHENTICATION,
                    refused=True,
                )
            return _SessionFailure(f"Muse Realtime Voice closed the connection: {e}", e)
        except Exception as e:
            await self._close_quietly(websocket)
            return _SessionFailure(f"Muse Realtime Voice didn't open the session: {e}", e)

        if not isinstance(first, events.SessionCreatedEvent):
            await self._close_quietly(websocket)
            return self._session_refusal(first)
        return websocket

    async def _start_receiving(
        self, websocket: ClientConnection, handshake: events.HandshakeRequest
    ):
        """Make an open session the service's, and send what waited for it."""
        self._websocket = websocket
        self._session_handshake = handshake
        self._session_has_context = self._context is not None
        self._session_opened_at = time.monotonic()
        # The whole history is preseeded. The delegation backend answers only a
        # user turn that is new in the session, so a preseeded last user turn
        # can't be delegated: the voice model answers it on its own, or says it
        # couldn't.
        history = handshake.session.preseeded_history or []
        self._last_item_role = history[-1].role if history else None
        self._receive_task = self.create_task(self._receive_task_handler(websocket), "receive")
        self._last_user_audio_at = time.monotonic()
        self._idle_task = self.create_task(self._idle_task_handler(websocket), "idle-silence")
        logger.debug(f"{self}: connected to Muse Realtime Voice")

        if self._response_pending:
            self._response_pending = False
            await self._create_response()
        # Audio arriving meanwhile queues behind what is held (see _send_user_audio).
        while self._pending_audio and self._websocket is websocket:
            chunk = bytes(self._pending_audio[:_MAX_APPEND_BYTES])
            await self._append_audio(chunk)
            del self._pending_audio[: len(chunk)]

    @staticmethod
    def _session_refusal(first: events.ServerEvent | None) -> _SessionFailure:
        """Why the server answered the handshake with something other than session.created."""
        if not isinstance(first, events.ErrorEvent):
            what = first.type if first is not None else "an unrecognized frame"
            return _SessionFailure(
                f"Muse Realtime Voice answered the handshake with {what}",
                category=ErrorCategory.SERVER,
            )
        error = first.error
        message = f"Muse Realtime Voice refused the session ({error.type}: {error.message})"
        if (error.param or "").startswith("authorization"):
            return _SessionFailure(message, category=ErrorCategory.AUTHENTICATION, refused=True)
        if error.type == "invalid_request_error":
            return _SessionFailure(message, category=ErrorCategory.INVALID_REQUEST, refused=True)
        return _SessionFailure(message, category=ErrorCategory.SERVER)

    @staticmethod
    async def _close_quietly(websocket: ClientConnection):
        try:
            await websocket.close()
        except Exception:
            pass

    async def _disconnect(self):
        self._disconnecting = True
        try:
            await self.stop_all_metrics()
            if self._connect_task:
                await self.cancel_task(self._connect_task)
                self._connect_task = None
            websocket, self._websocket = self._websocket, None
            await self._stop_idle_silence()
            if websocket:
                await self._close_quietly(websocket)
            if self._receive_task:
                await self.cancel_task(self._receive_task)
                self._receive_task = None
        except Exception as e:
            logger.debug(f"{self}: error while disconnecting: {e}")
        finally:
            self._reset_session_state()
            if self._closing:
                self._pending_audio.clear()
                self._response_pending = False
            self._disconnecting = False

    async def _reconnect(self):
        """Close the session and start opening a new one, with the conversation so far."""
        await self._end_response()
        await self._disconnect()
        self._start_session()

    def _reset_session_state(self):
        """Forget what only the session that ended knew."""
        self._session_handshake = None
        self._user_turn_open = False
        self._reply_on_transcript = False
        self._response_active = False
        self._response_requested = False
        self._response_id = None
        self._response_owed = False
        self._cancel_next_response = False
        self._interrupted_response_ids.clear()
        self._cancel_event_ids.clear()
        self._client_delegations.clear()
        self._call_delegations.clear()
        self._announcing_delegations.clear()
        self._answered_delegations.clear()
        self._held_results.clear()
        self._call_numbers.clear()

    async def _send(self, event: events.ClientEvent):
        websocket = self._websocket
        if websocket is None or self._disconnecting:
            return
        try:
            await websocket.send(json.dumps(event.to_wire()))
        except ConnectionClosed:
            # The receive loop sees the close and opens a new session.
            pass
        except Exception as e:
            await self.push_error(error_msg=f"Muse Realtime Voice send failed: {e}", exception=e)

    async def _receive_task_handler(self, websocket: ClientConnection):
        try:
            async for message in websocket:
                try:
                    event = events.parse_server_event(message)
                except events.MalformedEventError as e:
                    # The event and error types only: the values can be transcript text.
                    logger.warning(
                        f"{self}: ignoring a malformed {e.event_type} event ({e.error_type})"
                    )
                    continue
                if event is None:
                    continue
                try:
                    await self._handle_server_event(event)
                except Exception as e:
                    # One event going wrong doesn't end the session. The traceback,
                    # which can show the event's values, is logged at debug level.
                    logger.error(
                        f"{self}: error handling a {event.type} event ({type(e).__name__})"
                    )
                    logger.opt(exception=e).debug(f"{self}: {event.type} handler traceback")
        except ConnectionClosed:
            pass
        if websocket is self._websocket and not self._disconnecting:
            await self._handle_session_closed(websocket)

    async def _handle_session_closed(self, websocket: ClientConnection):
        """Replace a session that the server closed."""
        self._websocket = None
        self._receive_task = None
        await self._stop_idle_silence()
        await self._end_response()
        await self.stop_all_metrics()
        self._reset_session_state()

        closed = f"{websocket.close_code} {websocket.close_reason}".strip()
        result = self._session_failures.record(time.monotonic() - self._session_opened_at)
        if result.should_give_up:
            await self.push_error(
                error_msg=f"Muse Realtime Voice closed {self._session_failures.count} sessions "
                f"in a row right after opening them ({closed})",
                category=ErrorCategory.SERVER,
                force_treat_as_permanent=True,
            )
            return
        delay = self._retry_delay() if result.is_quick_failure else 0.0
        logger.warning(
            f"{self}: Muse Realtime Voice closed the session ({closed}); opening a new one"
            + (f" in {delay:.1f}s" if delay else "")
        )
        self._start_session(delay)

    #
    # server events
    #

    async def _handle_server_event(self, event: events.ServerEvent):
        if isinstance(event, events.InputAudioBufferSpeechStartedEvent):
            self._user_turn_open = True
            if not self._manual_endpointing():
                await self.broadcast_frame(ProposedUserStartedSpeakingFrame)
        elif isinstance(event, events.InputAudioBufferSpeechStoppedEvent):
            if not self._manual_endpointing():
                await self.start_ttfb_metrics()
                await self.start_processing_metrics()
                await self.broadcast_frame(ProposedUserStoppedSpeakingFrame)
        elif isinstance(event, events.InputAudioTranscriptionDeltaEvent):
            if event.delta:
                self._add_transcript_delta(event)
                await self.push_frame(
                    InterimTranscriptionFrame(event.delta, "", time_now_iso8601(), result=event),
                    FrameDirection.UPSTREAM,
                )
        elif isinstance(event, events.InputAudioTranscriptionCompletedEvent):
            # The server pads the transcript with spaces.
            transcript = event.transcript.strip()
            self._transcript_item_id, self._transcript_deltas = None, []
            if transcript:
                self._last_user_transcript = transcript
                await self.push_frame(
                    TranscriptionFrame(transcript, "", time_now_iso8601(), result=event),
                    FrameDirection.UPSTREAM,
                )
            if self._reply_on_transcript:
                self._reply_on_transcript = False
                self._last_item_role = "user"
                await self._create_response()
        elif isinstance(event, events.InputAudioTranscriptionFailedEvent):
            self._transcript_item_id, self._transcript_deltas = None, []
            # A reply would answer a turn the server didn't hear.
            self._reply_on_transcript = False
            logger.warning(
                f"{self}: the server couldn't transcribe the user's turn: "
                f"{event.error.message or 'no details'}"
            )
        elif isinstance(event, events.ConversationItemAddedEvent):
            if event.item.role:
                self._last_item_role = event.item.role
        elif isinstance(event, events.ResponseCreatedEvent):
            await self._handle_response_created(event)
        elif isinstance(event, events.ResponseOutputAudioDeltaEvent):
            await self._handle_audio_delta(event)
        elif isinstance(event, events.ResponseOutputAudioTranscriptDeltaEvent):
            if event.delta and not self._interrupted(event.response_id):
                await self._push_output_transcript(event.delta)
        elif isinstance(event, events.ResponseDoneEvent):
            await self._handle_response_done(event)
        elif isinstance(event, events.DelegationToolCallEvent):
            await self._handle_delegation_tool_call(event)
        elif isinstance(event, events.ConversationDelegationCreatedEvent):
            await self._handle_delegation_created(event)
        elif isinstance(event, events.DelegationResponseDoneEvent):
            await self._handle_delegation_response_done(event)
        elif isinstance(event, events.SafetyViolationEvent):
            logger.warning(
                f"{self}: a Muse Realtime Voice safety check blocked the {event.violation_type}"
            )
        elif isinstance(event, events.ErrorEvent):
            await self._handle_error_event(event)

    async def _handle_response_created(self, event: events.ResponseCreatedEvent):
        self._response_active = True
        self._response_requested = False
        self._response_id = event.response.id
        # The reply takes in everything appended before it.
        self._messages_awaiting_response = False
        if self._cancel_next_response:
            # The reply an interruption cancelled before it started. The cancel
            # may have reached the server before the reply did, so it goes again.
            self._cancel_next_response = False
            if event.response.id:
                self._interrupted_response_ids.add(event.response.id)
                await self._send_cancel(event.response.id)
            return
        await self._push_response_start()

    def _interrupted(self, response_id: str | None) -> bool:
        """Whether an event belongs to a reply that an interruption cancelled."""
        response_id = response_id or self._response_id
        return response_id is not None and response_id in self._interrupted_response_ids

    async def _handle_audio_delta(self, event: events.ResponseOutputAudioDeltaEvent):
        if self._interrupted(event.response_id):
            return
        audio = event.audio
        if not audio:
            return
        await self.stop_ttfb_metrics()
        await self._push_response_start()
        if not self._tts_started:
            self._tts_started = True
            await self.push_frame(TTSStartedFrame())
        await self.push_frame(
            TTSAudioRawFrame(audio=audio, sample_rate=events.SAMPLE_RATE, num_channels=1)
        )

    async def _push_output_transcript(self, text: str):
        # RTVI's bot-llm-text event reads LLMTextFrames; this one isn't
        # appended to the context, where the TTSTextFrame puts the reply.
        llm_text_frame = LLMTextFrame(text)
        llm_text_frame.append_to_context = False
        await self.push_frame(llm_text_frame)
        tts_text_frame = TTSTextFrame(text, text_type=TextType.SENTENCE)
        tts_text_frame.includes_inter_frame_spaces = True
        await self.push_frame(tts_text_frame)

    async def _handle_response_done(self, event: events.ResponseDoneEvent):
        response = event.response
        self._response_active = False
        self._response_id = None
        if response.id:
            self._interrupted_response_ids.discard(response.id)
        usage = response.usage
        if usage is not None and usage.total_tokens:
            await self.start_llm_usage_metrics(
                LLMTokenUsage(
                    prompt_tokens=usage.input_tokens or 0,
                    completion_tokens=usage.output_tokens or 0,
                    total_tokens=usage.total_tokens,
                )
            )
        await self.stop_processing_metrics()
        await self._end_response()
        if response.status == "failed":
            details = response.status_details
            error = details.error if details else None
            await self.push_error(
                error_msg=f"Muse Realtime Voice reply failed: "
                f"{error.message if error else 'no details'}"
            )
        if self._response_owed:
            self._response_owed = False
            await self._create_response()

    def _add_transcript_delta(self, event: events.InputAudioTranscriptionDeltaEvent):
        if event.item_id != self._transcript_item_id:
            self._transcript_item_id, self._transcript_deltas = event.item_id, []
        self._transcript_deltas.append(event.delta)
        self._last_user_transcript = "".join(self._transcript_deltas).strip()

    async def _handle_delegation_created(self, event: events.ConversationDelegationCreatedEvent):
        handshake = self._session_handshake
        delegation = handshake.session.delegation if handshake else None
        if delegation is None or delegation.type != "CLIENT":
            # With RESPONSES delegation the event only reports the handoff:
            # the backend calls the functions it needs itself.
            return
        self._client_delegations.add(event.delegation_id)
        await self._run_delegated_call(
            event.delegation_id,
            CLIENT_DELEGATE_FUNCTION,
            {"request": self._last_user_transcript},
        )

    async def _handle_delegation_response_done(self, event: events.DelegationResponseDoneEvent):
        delegation_id = event.delegation_id
        self._announcing_delegations.discard(delegation_id)
        if event.status != "completed" or event.output_text:
            # The delegation is over, so the results of calls it left open have
            # nowhere to go.
            for call_id, owner in list(self._call_delegations.items()):
                if owner == delegation_id:
                    del self._call_delegations[call_id]
                    self._call_numbers.pop(call_id, None)
            for call_id, (owner, _) in list(self._held_results.items()):
                if owner == delegation_id:
                    del self._held_results[call_id]
                    self._call_numbers.pop(call_id, None)
            self._answered_delegations.discard(delegation_id)
        if event.status == "failed":
            message = event.error.message if event.error else "no details"
            await self.push_error(error_msg=f"Muse Realtime Voice delegation failed: {message}")
        await self._step_delegations()

    async def _handle_delegation_tool_call(self, event: events.DelegationToolCallEvent):
        self._call_delegations[event.call_id] = event.delegation_id
        self._announcing_delegations.add(event.delegation_id)
        self._calls_made += 1
        self._call_numbers[event.call_id] = self._calls_made
        try:
            arguments = json.loads(event.arguments or "{}")
        except json.JSONDecodeError:
            arguments = None
        if not isinstance(arguments, dict):
            logger.warning(f"{self}: {event.name} was called with arguments that aren't an object")
            arguments = {}
        await self._run_delegated_call(event.call_id, event.name, arguments)

    def _refuses_cancel(self, error: events.RealtimeError) -> bool:
        """Whether an error answers a response.cancel sent after the reply ended."""
        if error.event_id:
            return error.event_id in self._cancel_event_ids
        # The server doesn't always name the event an error is about.
        return bool(self._cancel_event_ids) and "cancel" in error.message.lower()

    async def _handle_error_event(self, event: events.ErrorEvent):
        error = event.error
        if self._refuses_cancel(error):
            # The reply had already ended when the cancel arrived.
            logger.debug(f"{self}: {error.message}")
            return
        if self._response_requested:
            # The server refused the reply asked for, so none is coming: close the
            # frames opened for it, and stop holding replies behind it.
            self._response_requested = False
            self._response_active = False
            self._response_owed = False
            self._cancel_next_response = False
            await self.stop_all_metrics()
            await self._end_response()
        await self.push_error(
            error_msg=f"Muse Realtime Voice error ({error.type}): {error.message}"
        )
