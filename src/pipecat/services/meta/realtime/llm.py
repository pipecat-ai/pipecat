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
import re
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Literal, cast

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
    FunctionCallFromLLM,
    FunctionCallResultFrame,
    InputAudioRawFrame,
    InterimTranscriptionFrame,
    InterruptionFrame,
    LLMContextFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMServiceKind,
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
from pipecat.processors.aggregators.llm_context import (
    LLMContext,
    LLMContextMessage,
    LLMStandardMessage,
    standard_message_text,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessorSetup
from pipecat.services.llm_service import LLMService, LLMWithBackendRole
from pipecat.services.meta.realtime import events
from pipecat.services.realtime_context_sync import RealtimeContextSync
from pipecat.services.settings import LLMSettings
from pipecat.services.websocket_service import WS_CLOSE_TIMEOUT
from pipecat.turns.user_turn_strategies import ExternalUserTurnStrategies
from pipecat.utils.errors import ErrorCategory
from pipecat.utils.network import QuickFailureTracker, exponential_backoff_time
from pipecat.utils.text.base_text_aggregator import TextType
from pipecat.utils.time import time_now_iso8601
from pipecat.utils.tracing.service_decorators import traced_realtime_llm
from pipecat.utils.types import NOT_GIVEN, NotGiven, assert_given, is_given
from pipecat.workers.llm.backend_llm_worker import (
    BackendError,
    BackendIdle,
    BackendLLMWorker,
    BackendOutput,
    BackendToolCall,
    _BackendSession,
    _render_transcript_request,
)

META_REALTIME_WS_URL = "wss://api.meta.ai/v1/voice/realtime"
META_REALTIME_MODEL = "muse-realtime-voice-1.0"

# The instructions a session gets when none are set: the server replies, and
# takes preseeded history, only in a session that has instructions.
DEFAULT_INSTRUCTIONS = (
    "You are a helpful, friendly voice assistant. Keep replies brief and natural."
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

#: How long a client delegation waits for the session with the backend to open.
BACKEND_ATTACH_TIMEOUT_SECS = 5.0

# One conversation item takes 1,024 tokens of text. A backend's output is split
# into items measured against a lower budget, since what counts them is an estimate.
_MAX_ITEM_TOKENS = 900

# Settings that shape the session, which a change replaces.
_SESSION_FIELDS = frozenset(
    {
        "model",
        "system_instruction",
        "max_tokens",
        "voice",
        "endpointing_delay_ms",
        "delegation_instructions",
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
            example ``"rain"``. ``None`` uses the server's default voice.
        endpointing_delay_ms: How long the server waits after the user stops
            speaking before it ends the turn: 200, 400, 600, 800, 1000 or
            1500. ``native_vad`` turn detection only. ``None`` uses the
            server's default.
        delegation_instructions: What the backend can do, which tells the voice
            model which requests to hand off and which to answer itself. The
            API documents this format, one line per capability::

                ## Delegated Backend Capabilities

                The backend can use these tools:
                - `get_weather`: Get the current weather for a city.

            ``None`` leaves them to the server: with Responses delegation it
            writes them from the functions' names and descriptions, and with
            client delegation, which can't show it the backend's tools, it
            uses a general default that leans toward delegating. Unused when
            the session has no delegation.
    """

    voice: str | None | NotGiven = field(default_factory=lambda: NOT_GIVEN)
    endpointing_delay_ms: int | None | NotGiven = field(default_factory=lambda: NOT_GIVEN)
    delegation_instructions: str | None | NotGiven = field(default_factory=lambda: NOT_GIVEN)


@dataclass
class ResponsesDelegation:
    """Responses delegation: Meta hosts the backend model the voice model delegates to.

    The backend calls the functions in the pipeline's ``LLMContext``, which run
    here with the handlers registered for them, and the voice model speaks its
    answer. A field left unset leaves the choice to the server.

    Parameters:
        model: The backend model, for example ``"muse-ember-1.1"``. ``None``
            uses the server's default, which can change. The server calls it
            with the service's key, which needs access to it.
        instructions: The backend model's instructions.
        reasoning_effort: The backend model's reasoning effort, for example
            ``"low"``.
        web_search: Whether the backend may also answer from the web, with the
            server's built-in web search, which it runs itself.
        parallel_tool_calls: Whether the backend may call several functions at
            once.
        max_tool_calls_per_answer: The most function calls one delegation
            makes.
    """

    model: str | None = None
    instructions: str | None = None
    reasoning_effort: str | None = None
    web_search: bool = False
    parallel_tool_calls: bool | None = None
    max_tool_calls_per_answer: int | None = None


@dataclass
class ClientDelegation:
    """Client delegation: a Pipecat worker is the backend the voice model delegates to.

    The server names no task when the voice model hands a request off: each
    delegation is put to the backend as a message carrying the conversation's
    transcript since the previous delegation, and the backend works out the
    request from it. The service attaches to the backend for each session and
    takes delegations one at a time: the next waits until the backend reports
    it has nothing left to do, since they share one backend conversation.

    What comes back goes to the voice model according to each output's
    ``prefers_spoken`` flag: what the backend wants heard is the delegation's
    result, for the voice model to tell the user, and the rest is a developer
    instruction, which the voice model keeps in mind without speaking.

    The server can't see the backend's tools, so list what the backend can do
    in ``Settings.delegation_instructions``.

    Parameters:
        backend: The worker that runs delegated work — normally a
            :class:`~pipecat.workers.llm.backend_llm_worker.BackendLLMWorker`
            wrapping any LLM service, or the name of one registered elsewhere
            (in the app, or in another process on a shared bus). A worker
            given here is registered as a child of the pipeline worker at
            setup, so the pipeline must run under a ``WorkerRunner``.
        timeout_secs: How long a delegation may take before it is abandoned.
    """

    backend: BackendLLMWorker | str
    timeout_secs: float = 120.0


@dataclass
class _DelegationInProgress:
    """A client delegation the backend is working on.

    Parameters:
        id: The delegation's id, which its results name.
        answered: Whether the backend has sent a spoken output for it yet.
        timeout_task: The task that abandons it if the backend takes too long.
    """

    id: str
    answered: bool = False
    timeout_task: asyncio.Task | None = None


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
    instruction = getattr(settings, "system_instruction", NOT_GIVEN)
    if is_given(instruction) and instruction and len(instruction) > events.MAX_INSTRUCTIONS_CHARS:
        raise ValueError(
            f"system_instruction is limited to {events.MAX_INSTRUCTIONS_CHARS} characters, "
            f"not {len(instruction)}"
        )
    instructions = getattr(settings, "delegation_instructions", NOT_GIVEN)
    if (
        is_given(instructions)
        and instructions
        and len(instructions) > events.MAX_DELEGATION_INSTRUCTIONS_CHARS
    ):
        raise ValueError(
            "delegation_instructions is limited to "
            f"{events.MAX_DELEGATION_INSTRUCTIONS_CHARS} characters, not {len(instructions)}"
        )


def _bare_key(api_key: str) -> str:
    """The API key without a leading ``Bearer ``: the handshake takes the key itself."""
    key = api_key.strip()
    if key[:7].casefold() == "bearer ":
        key = key[7:].strip()
    return key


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
    and queue an :class:`~pipecat.frames.frames.LLMRunFrame` to start the
    conversation: the first context frame opens the session, and user audio
    before then is dropped. The bot speaks first when the context ends with a
    user turn or a developer message, and otherwise waits for the user.

    A session keeps the configuration it opens with: the system instruction
    (or :data:`DEFAULT_INSTRUCTIONS`, since a session needs some), the
    context's functions and, as preseeded history, the context's turns. The
    delegation backend answers only a user turn that is new in the session, so
    when a restored conversation's last turn is the user's, that turn can't be
    delegated: the voice model answers it on its own, or says it couldn't. The
    service opens a new session, with the conversation so far preseeded, when
    the instructions, functions or settings change, and when the server ends
    a session.

    The voice model doesn't call functions itself: it hands requests that
    need tools or reasoning to a backend, selected with ``delegation``:

    - :class:`ResponsesDelegation` — Meta hosts the backend model. Its
      function calls run here, with the handlers registered for the
      pipeline context's functions; their results go back to the backend, and
      the voice model speaks its answer.
    - :class:`ClientDelegation` — a
      :class:`~pipecat.workers.llm.backend_llm_worker.BackendLLMWorker`
      running any Pipecat LLM service is the backend, with its own context
      and tools. The voice model doesn't share its conversation with the
      backend, so the service sends the transcript since the previous
      delegation with each request. The backend keeps working when the user
      interrupts.
    - Not given — Meta's backend on the server's default model, for the
      context's functions. With no functions, the session has no delegation.
    - ``None`` — no delegation: the voice model answers everything itself, and
      the context's functions aren't used.

    The voice model receives the system instruction as given, or
    :data:`DEFAULT_INSTRUCTIONS` when there is none. It delegates the requests
    its delegation instructions say the backend handles: set them with
    ``Settings.delegation_instructions``, or leave them to the server, which
    writes them from the functions with Responses delegation and uses a
    general default with client delegation.

    The server drops a session that receives nothing for about two minutes,
    so after 30 seconds with no user audio (input paused, say) the service
    sends silence in real time until the user's audio resumes.

    With ``turn_detection="native_vad"`` (the default), the server detects
    turns and handles barge-in itself, so the pipeline needs no VAD analyzer.
    The server trims an interrupted reply in its conversation on its own.

    Context edits: the model answers from the provider's own conversation, so
    this service applies an ``LLMMessagesAppendFrame``, an
    ``LLMMessagesUpdateFrame`` or an ``LLMMessagesTransformFrame`` there as
    well as to the ``LLMContext``. Muse Realtime Voice only adds to the end
    of a session's conversation, and takes system and developer messages
    there, as developer instructions. It takes the user's turns as speech and
    no user or assistant text. So an edit that adds a user or an assistant
    message, removes a message or adds one anywhere but the end changes the
    ``LLMContext`` only, and reaches the server with the next session's
    preseeded history.
    ``docs/architecture/realtime-context-edits/README.md`` has the details for
    every realtime service.

    A later ``LLMRunFrame`` starts no reply.

    A rejected API key or session is a permanent error. A session that fails
    to open, or that the server closes right after opening, is retried with
    backoff, and the service gives up, with a permanent error, after three
    failures in a row.

    Event handlers available:

    - on_delegation_created: Called with the
      :class:`~pipecat.services.meta.realtime.events.ConversationDelegationCreatedEvent`
      when the voice model hands a request off, in either delegation mode.

    Example::

        llm = MetaRealtimeLLMService(
            api_key=os.getenv("META_API_KEY"),
            settings=MetaRealtimeLLMService.Settings(
                system_instruction="You are a helpful assistant.",
            ),
        )
    """

    Settings = MetaRealtimeLLMSettings
    ResponsesDelegation = ResponsesDelegation
    ClientDelegation = ClientDelegation
    _settings: Settings

    adapter_class = MetaRealtimeLLMAdapter

    def __init__(
        self,
        *,
        api_key: str,
        url: str = META_REALTIME_WS_URL,
        settings: Settings | None = None,
        delegation: ResponsesDelegation | ClientDelegation | None | NotGiven = NOT_GIVEN,
        turn_detection: Literal["native_vad", "manual_endpointing"] = "native_vad",
        start_audio_paused: bool = False,
        **kwargs,
    ):
        """Initialize the Muse Realtime Voice service.

        Args:
            api_key: Meta Model API key. It goes in the handshake's
                ``authorization.access_token`` in its bare ``LLM|<app>|<secret>``
                form, as the API documents it; a leading ``Bearer `` is stripped.
            url: WebSocket endpoint URL. Defaults to
                ``wss://api.meta.ai/v1/voice/realtime``.
            settings: Runtime-updatable settings overriding the defaults.
            delegation: Where the voice model's delegated work runs. Not given:
                Meta's backend on the server's default model, for the
                context's functions. ``None`` turns delegation off.
            turn_detection: Who ends the user's turns, fixed for the service's
                life since it decides how the pipeline is built.
                ``"native_vad"``: the server detects the end of the user's
                turn and replies on its own, and its speech events drive
                Pipecat's user-turn frames, so the pipeline needs no VAD
                analyzer. ``"manual_endpointing"``: Pipecat's turn strategies
                end turns, from a VAD analyzer on the user aggregator; each
                ``UserStoppedSpeakingFrame`` commits the user's audio and asks
                for a reply once the server has transcribed the turn. A turn in
                which the server heard no speech isn't committed, and gets no
                reply.
            start_audio_paused: Whether to start with the user's audio not sent
                to the server.
            **kwargs: Additional arguments passed to
                :class:`~pipecat.services.llm_service.LLMService`.

        Raises:
            ValueError: If ``endpointing_delay_ms``, ``turn_detection``,
                ``system_instruction`` or ``delegation_instructions`` is out of
                range.
        """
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
            endpointing_delay_ms=None,
            delegation_instructions=None,
        )
        if settings is not None:
            default_settings.apply_update(settings)
        _validate_settings(default_settings)
        if turn_detection not in ("native_vad", "manual_endpointing"):
            raise ValueError(
                "turn_detection must be 'native_vad' or 'manual_endpointing', "
                f"not {turn_detection!r}"
            )

        super().__init__(settings=default_settings, **kwargs)

        self._api_key = api_key
        self._url = url
        self._delegation = delegation
        self._turn_detection = turn_detection
        self._audio_input_paused = start_audio_paused
        self._resampler = create_stream_resampler()
        # The delegation backend answers a function call's result by itself.
        # The server takes developer instructions during a session, and no
        # user or assistant text.
        self._context_sync = RealtimeContextSync(
            service_name=self.name,
            function_call_results_trigger_response=True,
            cannot_add_roles={"user", "assistant"},
        )
        self._context_sync.add_event_handler("on_seed_session", self._on_context_sync_seed_session)
        self._context_sync.add_event_handler(
            "on_append_messages", self._on_context_sync_append_messages
        )
        self._context_sync.add_event_handler(
            "on_request_response", self._on_context_sync_request_response
        )
        self._context_sync.add_event_handler(
            "on_send_function_call_result", self._on_context_sync_send_function_call_result
        )
        self._context_sync.add_event_handler(
            "on_cancel_function_call", self._on_context_sync_cancel_function_call
        )

        self._websocket: ClientConnection | None = None
        self._receive_task: asyncio.Task | None = None
        self._connect_task: asyncio.Task | None = None
        # Sends silence while no user audio flows (see _IDLE_SILENCE_AFTER_SECS).
        self._idle_task: asyncio.Task | None = None
        self._last_user_audio_at = 0.0
        # The handshake the open session was opened with.
        self._session_handshake: events.HandshakeRequest | None = None
        # The next session to open starts the conversation from the context
        # (see _start_receiving): the first one, or one reset_conversation opens.
        self._session_opens_conversation = False
        self._session_opened_at = 0.0
        self._session_failures = QuickFailureTracker()
        self._disconnecting = False
        # Set once the pipeline ends: no more sessions open.
        self._closing = False

        # Held until a session opens.
        self._pending_audio = bytearray()
        self._pending_instructions: list[LLMContextMessage] = []
        self._response_pending = False

        # From response.create, or response.created, until response.done.
        self._response_active = False
        # From response.create until response.created: an error meanwhile
        # refuses the reply.
        self._response_requested = False
        self._response_id: str | None = None
        # Whether the server has heard speech since the last push-to-talk
        # commit: a turn to commit.
        self._user_turn_open = False
        # A committed push-to-talk turn awaits its final transcript: the server
        # takes a response.create for the turn only after it.
        self._reply_on_transcript = False
        # A reply was asked for while one was running.
        self._response_owed = False
        self._response_start_pushed = False
        self._tts_started = False
        # Replies an interruption cancelled, whose audio still arriving is dropped.
        self._interrupted_response_ids: set[str] = set()
        self._cancel_next_response = False
        # The response.cancel events sent, so the error the server answers one
        # with when its reply had already ended can be told apart.
        self._cancel_event_ids: deque[str] = deque(maxlen=8)
        # Whether the warnings that the context's functions, or the delegation
        # instructions, go unused without delegation have been logged.
        self._warned_functions_unused = False
        self._warned_delegation_instructions_unused = False
        self._warned_audio_dropped = False

        # Client delegation: the conversation not yet sent to the backend,
        # whether the backend has had a delegation before, the session with
        # it, the delegation it is working on and the ones waiting their turn.
        self._transcript_fragments: list[dict[str, str]] = []
        self._delegated_before = False
        self._backend_session: _BackendSession | None = None
        self._backend_session_task: asyncio.Task | None = None
        # Set while the session with the backend is open, so a delegation
        # that starts just after attaching waits for it.
        self._backend_attached = asyncio.Event()
        self._current_delegation: _DelegationInProgress | None = None
        self._queued_delegations: deque[tuple[str, str]] = deque()

        # Responses delegation: each unanswered call's delegation, the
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

        self._register_event_handler("on_delegation_created")

    @property
    def _context(self) -> LLMContext | None:
        """The ``LLMContext`` the pipeline records the conversation in.

        Known once the first context frame arrives. To read the conversation,
        use the context sync's ``current_context``.
        """
        return self._context_sync.recorded_context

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

    def llm_with_backend_role_objection(self, role: LLMWithBackendRole) -> str | None:
        """Decline both roles: this service is a frontend with a backend of its own.

        Args:
            role: The role the service is being asked to take.

        Returns:
            The reason, naming what to use instead.
        """
        return (
            f"{self.__class__.__name__} cannot be an LLMWithBackend {role}: it is already a "
            "frontend with a backend of its own. Give it a delegation instead — "
            "MetaRealtimeLLMService.ClientDelegation for a backend worker, or "
            "MetaRealtimeLLMService.ResponsesDelegation for Meta's own."
        )

    def service_metadata_frame(self) -> LLMServiceMetadataFrame:
        """Realtime service; recommends external turn strategies when the server detects turns."""
        emits_turn_frames = not self._manual_endpointing()
        self._warn_if_realtime_service_emits_no_turn_frames(emits_turn_frames)
        return LLMServiceMetadataFrame(
            service_name=self.name,
            kind=LLMServiceKind.REALTIME,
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
        first to start over. The bot speaks first in the new session when the
        context ends with a user turn or a developer message. It can't be
        called from the service's receive task.
        """
        logger.debug(f"{self}: resetting the conversation")
        self._session_failures.reset()
        self._session_opens_conversation = True
        await self._reconnect()

    #
    # lifecycle
    #

    async def setup(self, setup: FrameProcessorSetup):
        """Set up the service and register the client-delegation backend.

        Args:
            setup: Configuration object containing setup parameters.
        """
        await super().setup(setup)
        if isinstance(self._delegation, ClientDelegation):
            if isinstance(self._delegation.backend, BackendLLMWorker):
                # A child of the pipeline worker: ended and cancelled with it.
                await self.pipeline_worker.add_workers(self._delegation.backend)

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
        await self._detach_backend()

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

        await self._context_sync.handle_frame(frame, direction)

        if isinstance(frame, LLMContextFrame):
            # The context may bring a change to the session's configuration.
            await self._update_session()
        elif isinstance(frame, InputAudioRawFrame):
            if not self._audio_input_paused:
                await self._send_user_audio(frame)
        elif isinstance(frame, InterruptionFrame):
            await self._interrupt_response()
        elif isinstance(frame, UserStoppedSpeakingFrame):
            await self._commit_user_turn()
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
        if not self._keeps_from_context_sync(frame, direction):
            await self._context_sync.handle_pushed_frame(frame, direction)
        await super().push_frame(frame, direction)

    def _keeps_from_context_sync(self, frame: Frame, direction: FrameDirection) -> bool:
        """Whether a function call's frame stays out of its delegation.

        An intermediate result is dropped: the server takes one result per
        delegated call.
        """
        if direction != FrameDirection.DOWNSTREAM or not isinstance(frame, FunctionCallResultFrame):
            return False
        is_final = frame.properties.is_final if frame.properties else True
        if not is_final:
            logger.warning(
                f"{self}: the server takes one result per delegated call; dropping the "
                f"intermediate result for {frame.function_name}"
            )
        return not is_final

    async def _on_context_sync_seed_session(self, context_sync: RealtimeContextSync):
        """Open the first session from its first context, as the context sync asks."""
        self._session_opens_conversation = True
        self._start_session()

    async def _on_context_sync_request_response(self, context_sync: RealtimeContextSync):
        """Ask for the reply the context sync asks for.

        The context frame that asks may bring a change to the session's
        configuration, which needs a new session before the reply.
        """
        await self._update_session()
        await self._create_response()

    async def _send_user_audio(self, frame: InputAudioRawFrame):
        if not self._start_session():
            if self._context is None and not self._warned_audio_dropped:
                self._warned_audio_dropped = True
                logger.debug(f"{self}: dropping input audio until the first context arrives")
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

    async def _on_context_sync_append_messages(
        self,
        context_sync: RealtimeContextSync,
        messages: list[LLMContextMessage],
        run_llm: bool | None,
    ):
        """Send messages to the session as developer instructions, as the context sync asks.

        While a session is open, the context sync hands this service system
        and developer messages only. With no session open, nothing is sent:
        the next session's preseeded history comes from the context sync's
        current context, which holds the messages. A session that is opening
        may have been built without them, so they are held until it opens,
        unless a user or an assistant message came with them.
        """
        if self._websocket is None:
            if self._connect_task is not None and not any(
                isinstance(m, dict) and m.get("role") in ("user", "assistant") for m in messages
            ):
                self._pending_instructions.extend(messages)
            return
        if self._pending_instructions:
            # The held instructions are still being sent: these go after them.
            self._pending_instructions.extend(messages)
            return
        for message in messages:
            text = self._item_text(standard_message_text(message))
            if text:
                await self._send_item(events.ConversationItem.instruction(text))

    async def _send_item(self, item: events.ConversationItem):
        if self._websocket is None:
            return
        await self._send(events.ConversationItemCreateEvent(item=item))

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
        if self._websocket is None or self._pending_instructions:
            self._response_pending = self._start_session()
            return
        if self._response_active:
            # The server refuses a reply asked for while another is running.
            self._response_owed = True
            return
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

    async def _on_context_sync_send_function_call_result(
        self,
        context_sync: RealtimeContextSync,
        tool_call_id: str,
        result: str,
        is_final: bool,
        run_llm: bool,
    ):
        """Give the Responses backend a function call's result, as the context sync asks."""
        await self._answer_call(tool_call_id, result)

    async def _on_context_sync_cancel_function_call(
        self, context_sync: RealtimeContextSync, tool_call_id: str, run_llm: bool
    ):
        """Answer a cancelled call with ``"CANCELLED"``, as the context sync asks."""
        await self._answer_call(tool_call_id, "CANCELLED")

    async def _answer_call(self, call_id: str, text: str):
        """Give the Responses backend a function call's result.

        The backend takes every result of a step and answers once it has them
        all (see :meth:`_step_delegations`).

        Args:
            call_id: The function call it answers.
            text: The result.
        """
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
    # client delegation
    #

    def _remember_fragment(self, role: Literal["user", "assistant"], delta: str):
        """Keep a transcript fragment for the next client delegation.

        Consecutive fragments from the same speaker are joined as they arrive,
        giving the backend whole utterances to read. Deltas carry their own
        leading spaces, so they concatenate into the original text unaltered.
        """
        if not isinstance(self._delegation, ClientDelegation):
            return
        fragments = self._transcript_fragments
        if fragments and fragments[-1]["role"] == role:
            fragments[-1]["content"] += delta
        elif delta.strip():
            fragments.append({"role": role, "content": delta.lstrip()})

    def _take_transcript(self) -> list[LLMStandardMessage]:
        """Take the conversation recorded since the previous delegation."""
        taken, self._transcript_fragments = self._transcript_fragments, []
        return [
            cast(LLMStandardMessage, {"role": f["role"], "content": f["content"].strip()})
            for f in taken
            if f["content"].strip()
        ]

    async def _run_backend_session(self):
        """Hold the session with the backend, passing what it produces to the voice model."""
        config = self._delegation
        assert isinstance(config, ClientDelegation)
        backend_name = config.backend if isinstance(config.backend, str) else config.backend.name
        try:
            async with _BackendSession(
                self.pipeline_worker, backend_name, timeout_secs=config.timeout_secs
            ) as session:
                self._backend_session = session
                self._backend_attached.set()
                async for event in session:
                    await self._on_backend_event(event)
                if not session.detached:
                    logger.warning(f"{self}: backend '{backend_name}' went away")
        except asyncio.CancelledError:
            raise
        except Exception as e:
            logger.error(f"{self}: the session with backend '{backend_name}' failed: {e}")
        finally:
            self._backend_attached.clear()
            self._backend_session = None

    async def _on_backend_event(
        self, event: BackendOutput | BackendToolCall | BackendIdle | BackendError
    ):
        current = self._current_delegation
        if isinstance(event, BackendToolCall):
            # Reported to clients as ExternalFunctionCall frames.
            await self.push_frame(event.to_frame())
        elif isinstance(event, BackendOutput):
            if not event.text:
                return
            if current is not None and event.prefers_spoken:
                current.answered = True
            await self._send_delegation_output(
                current.id if current else None, event.text, spoken=event.prefers_spoken
            )
        elif isinstance(event, BackendError):
            if current is not None:
                logger.warning(f"{self}: delegation {current.id} failed: {event.error}")
                await self._send_delegation_output(
                    current.id, "The delegated work could not be completed.", spoken=True
                )
                await self.push_error(error_msg=f"Delegation {current.id} failed: {event.error}")
                await self._finish_delegation()
        elif isinstance(event, BackendIdle):
            if current is not None:
                if not current.answered:
                    # The voice model has told the user it's on it, so a run
                    # that produced nothing spoken still gets a word back.
                    logger.warning(f"{self}: delegation {current.id} produced no spoken output")
                    await self._send_delegation_output(
                        current.id, "The delegated work finished without an answer.", spoken=True
                    )
                await self._finish_delegation()

    async def _start_delegation(self, delegation_id: str, request: str):
        config = self._delegation
        assert isinstance(config, ClientDelegation)
        current = self._current_delegation = _DelegationInProgress(id=delegation_id)
        current.timeout_task = self.create_task(
            self._delegation_timeout(current, config.timeout_secs),
            f"delegation_timeout:{delegation_id}",
        )
        try:
            async with asyncio.timeout(BACKEND_ATTACH_TIMEOUT_SECS):
                await self._backend_attached.wait()
            session = self._backend_session
            if session is None:
                raise RuntimeError("the backend is not attached")
            await session.send(request)
        except Exception as e:
            logger.warning(f"{self}: delegation {delegation_id} failed: {e}")
            await self._send_delegation_output(
                delegation_id, "The delegated work could not be completed.", spoken=True
            )
            await self.push_error(error_msg=f"Delegation {delegation_id} failed: {e}", exception=e)
            await self._finish_delegation()

    async def _finish_delegation(self):
        """Close the delegation in progress and start the next one waiting, if any."""
        current = self._current_delegation
        self._current_delegation = None
        if current is not None and current.timeout_task is not None:
            if current.timeout_task is not asyncio.current_task():
                await self.cancel_task(current.timeout_task)
            current.timeout_task = None
        if self._queued_delegations:
            delegation_id, request = self._queued_delegations.popleft()
            await self._start_delegation(delegation_id, request)

    async def _delegation_timeout(self, current: _DelegationInProgress, timeout_secs: float):
        await asyncio.sleep(timeout_secs)
        if self._current_delegation is not current:
            return
        logger.warning(f"{self}: delegation {current.id} timed out; abandoning it")
        current.timeout_task = None
        # The backend may still be at work on it. Detaching stops that work, so
        # none of it is reported under a later delegation.
        await self._detach_backend()
        await self._attach_backend()
        await self._send_delegation_output(
            current.id, "The delegated work could not be completed.", spoken=True
        )
        await self._finish_delegation()

    async def _abandon_delegations(self):
        """Drop the delegation in progress and the ones waiting: the session they belong to is over.

        The backend is detached, which stops its work; the next session
        attaches again.
        """
        self._queued_delegations.clear()
        current = self._current_delegation
        self._current_delegation = None
        if current is not None and current.timeout_task is not None:
            await self.cancel_task(current.timeout_task)
            current.timeout_task = None
        await self._detach_backend()

    async def _attach_backend(self):
        """Open the session with the backend, when client delegation is configured and none is open."""
        if isinstance(self._delegation, ClientDelegation) and self._backend_session_task is None:
            self._backend_session_task = self.create_task(
                self._run_backend_session(), "backend_session"
            )

    async def _detach_backend(self):
        """Close the session with the backend, which stops its work."""
        if self._backend_session_task is not None:
            await self.cancel_task(self._backend_session_task)
            self._backend_session_task = None

    async def _send_delegation_output(self, delegation_id: str | None, text: str, *, spoken: bool):
        """Give the voice model what the backend produced, for it to tell the user or keep in mind.

        What the backend wants heard is the delegation's result, followed by a
        request for the reply that tells the user; the rest goes as developer
        instructions, which the voice model keeps in mind without speaking.
        Text longer than one item takes is split at sentence boundaries.
        """
        chunks = _chunk_text(text, _MAX_ITEM_TOKENS)
        if not chunks:
            return
        if spoken and delegation_id is not None:
            for chunk in chunks:
                await self._send_item(
                    events.ConversationItem.delegation_output(delegation_id, chunk)
                )
            # The server takes this one even while a reply is running: the
            # reply with the result follows it.
            await self._send(events.ResponseCreateEvent())
            return
        for chunk in chunks:
            await self._send_item(events.ConversationItem.instruction(chunk))
        if spoken:
            # Output that belongs to no delegation is said as a reply of its own.
            await self._create_response()

    #
    # the session
    #

    def _manual_endpointing(self) -> bool:
        return self._turn_detection == "manual_endpointing"

    def _session_delegation(
        self, tools: list[dict[str, Any]]
    ) -> ResponsesDelegation | ClientDelegation | None:
        """The delegation a session gets, given the context's functions."""
        if is_given(self._delegation):
            if self._delegation is None and tools and not self._warned_functions_unused:
                self._warned_functions_unused = True
                logger.warning(
                    f"{self}: delegation is off, so the context's functions are unused: the "
                    "voice model calls functions only through a delegation backend"
                )
            return self._delegation
        # Not given: Meta's backend, on the server's default model, for the functions.
        return ResponsesDelegation() if tools else None

    def _session_delegation_instructions(
        self, delegation: ResponsesDelegation | ClientDelegation | None
    ) -> str | None:
        """The delegation instructions set, if the session delegates."""
        instructions = assert_given(self._settings.delegation_instructions)
        if delegation is None and instructions:
            if not self._warned_delegation_instructions_unused:
                self._warned_delegation_instructions_unused = True
                logger.warning(
                    f"{self}: the session has no delegation, so delegation_instructions is unused"
                )
            return None
        return instructions

    @staticmethod
    def _delegation_config(
        delegation: ResponsesDelegation | ClientDelegation | None, tools: list[dict[str, Any]]
    ) -> events.Delegation | None:
        if delegation is None:
            return None
        if isinstance(delegation, ClientDelegation):
            return events.Delegation(type="CLIENT")
        backend_tools = list(tools)
        if delegation.web_search:
            backend_tools.append({"type": "web_search"})
        effort = delegation.reasoning_effort
        responses = events.ResponsesDelegation(
            model=delegation.model,
            instructions=delegation.instructions,
            tools=backend_tools or None,
            parallel_tool_calls=delegation.parallel_tool_calls,
            max_tool_calls_per_answer=delegation.max_tool_calls_per_answer,
            reasoning=events.Reasoning(effort=effort) if effort else None,
        )
        if not responses.model_dump(exclude_none=True):
            responses = None
        return events.Delegation(type="RESPONSES", responses=responses)

    async def _build_handshake(self) -> events.HandshakeRequest:
        """The handshake that opens a session for the current context and settings."""
        s = self._settings
        params = await self.get_llm_adapter().get_llm_invocation_params(
            self._context_sync.current_context or LLMContext(),
            system_instruction=assert_given(s.system_instruction),
        )
        tools = params["tools"]
        delegation = self._session_delegation(tools)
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
                delegation_instructions=self._session_delegation_instructions(delegation),
                max_output_tokens=assert_given(s.max_tokens),
                delegation=self._delegation_config(delegation, tools),
                preseeded_history=params["preseeded_history"] or None,
            ),
            authorization=events.Authorization(access_token=_bare_key(self._api_key)),
        )

    @staticmethod
    def _session_key(handshake: events.HandshakeRequest) -> dict[str, Any]:
        """What a session is opened with, apart from its history: a change to it needs a new one."""
        key = handshake.model_dump(exclude={"authorization"}, exclude_none=True)
        key["session"].pop("preseeded_history", None)
        return key

    async def _session_outdated(self, handshake: events.HandshakeRequest) -> bool:
        """Whether the context or settings now need a session other than ``handshake`` opens."""
        current = await self._build_handshake()
        return self._session_key(current) != self._session_key(handshake)

    async def _update_session(self):
        """Open a new session if the context or settings changed what the open one needs.

        Changes to the conversation alone don't, since the session keeps its own.
        """
        if self._websocket is None or self._session_handshake is None:
            # A session that is opening is checked once it opens.
            return
        if not await self._session_outdated(self._session_handshake):
            return
        logger.info(f"{self}: the session's configuration changed; opening a new session")
        await self._reconnect()

    def _start_session(self, delay: float = 0.0) -> bool:
        """Start opening a session, unless one is open or opening, or no context has arrived yet.

        Args:
            delay: How long to wait before connecting.

        Returns:
            Whether a session is open or opening.
        """
        if self._websocket is not None or self._connect_task is not None:
            return True
        if self._context is None or self._closing or self._disconnecting or not self.is_usable:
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
                # The handshake's preseeded history holds the instructions held so far.
                self._pending_instructions.clear()
                handshake = await self._build_handshake()
                opened = await self._open_session(handshake)
                if isinstance(opened, _SessionFailure):
                    retry_delay = await self._report_session_failure(opened)
                    if retry_delay is None:
                        return
                    delay = retry_delay
                    continue
                if await self._session_outdated(handshake):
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
        # The handshake's preseeded history set the conversation up.
        self._context_sync.conversation_set_up()
        # After the set-up, so the context sync checks the roles of what is appended meanwhile.
        while self._pending_instructions:
            message = self._pending_instructions[0]
            context = self._context_sync.current_context or LLMContext()
            # An update or a transform may have taken it out of the context since.
            if any(m is message for m in context.get_messages()):
                text = self._item_text(standard_message_text(message))
                if text:
                    await self._send_item(events.ConversationItem.instruction(text))
            del self._pending_instructions[0]
        self._session_opened_at = time.monotonic()
        # The whole history is preseeded. The delegation backend answers only a
        # user turn that is new in the session, so a preseeded last user turn
        # can't be delegated: the voice model answers it on its own, or says it
        # couldn't.
        history = handshake.session.preseeded_history or []
        if self._session_opens_conversation:
            self._session_opens_conversation = False
            # As with OpenAI Live, the bot opens the conversation when it ends
            # with something to answer.
            if history and history[-1].role in ("user", "developer"):
                self._response_pending = True
        self._receive_task = self.create_task(self._receive_task_handler(websocket), "receive")
        await self._attach_backend()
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
            await self._abandon_delegations()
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
        self._context_sync.session_ended()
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
        await self._abandon_delegations()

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
                self._remember_fragment("user", event.delta)
                await self.push_frame(
                    InterimTranscriptionFrame(event.delta, "", time_now_iso8601(), result=event),
                    FrameDirection.UPSTREAM,
                )
        elif isinstance(event, events.InputAudioTranscriptionCompletedEvent):
            # The server pads the transcript with spaces.
            transcript = event.transcript.strip()
            if transcript:
                await self.push_frame(
                    TranscriptionFrame(transcript, "", time_now_iso8601(), result=event),
                    FrameDirection.UPSTREAM,
                )
            if self._reply_on_transcript:
                self._reply_on_transcript = False
                await self._create_response()
        elif isinstance(event, events.InputAudioTranscriptionFailedEvent):
            # A reply would answer a turn the server didn't hear.
            self._reply_on_transcript = False
            logger.warning(
                f"{self}: the server couldn't transcribe the user's turn: "
                f"{event.error.message or 'no details'}"
            )
        elif isinstance(event, events.ResponseCreatedEvent):
            await self._handle_response_created(event)
        elif isinstance(event, events.ResponseOutputAudioDeltaEvent):
            await self._handle_audio_delta(event)
        elif isinstance(event, events.ResponseOutputAudioTranscriptDeltaEvent):
            if event.delta and not self._interrupted(event.response_id):
                self._remember_fragment("assistant", event.delta)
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
        self._context_sync.response_started()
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

    async def _handle_delegation_created(self, event: events.ConversationDelegationCreatedEvent):
        logger.debug(f"{self}: delegation {event.delegation_id} created")
        await self._call_event_handler("on_delegation_created", event)
        if not isinstance(self._delegation, ClientDelegation):
            # With Responses delegation the event only reports the handoff:
            # the backend calls the functions it needs itself.
            return
        # The backend is handed the conversation since the last delegation
        # and works out the request from it. The transcript is taken now, so
        # a delegation that waits its turn still reads what prompted it.
        request = _render_transcript_request(
            self._take_transcript(), first=not self._delegated_before
        )
        self._delegated_before = True
        if self._current_delegation is None:
            await self._start_delegation(event.delegation_id, request)
        else:
            logger.debug(
                f"{self}: delegation {event.delegation_id} waits for the backend to finish"
            )
            self._queued_delegations.append((event.delegation_id, request))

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


# Chinese and Japanese end sentences with full-width marks and write no space
# after them, so those are boundaries on their own.
_CJK_SENTENCE_ENDINGS = "。！？"
_SENTENCE_BOUNDARY = re.compile(rf"(?<=[.!?])\s+|(?<=[{_CJK_SENTENCE_ENDINGS}])\s*|\n+")


def _estimated_tokens(text: str) -> int:
    """Estimate how many tokens a piece of text costs.

    A byte-pair encoding packs about four characters of ASCII into a token.
    Other scripts cost more per character — CJK runs close to one token each —
    so anything outside ASCII is counted whole.
    """
    return (_token_quarters(text) + 3) // 4


def _token_quarters(text: str) -> int:
    """Return a text's cost in quarter-tokens: one for an ASCII character, four for any other."""
    return sum(1 if char.isascii() else 4 for char in text)


def _split_at_token_limit(text: str, token_limit: int) -> tuple[str, str]:
    """Split off the longest prefix of ``text`` that fits ``token_limit``.

    The cut lands on the last space within the limit, so words stay whole.
    """
    budget = token_limit * 4
    end = len(text)
    cost = 0
    for index, char in enumerate(text):
        cost += _token_quarters(char)
        if cost > budget:
            end = max(index, 1)
            break
    space = text.rfind(" ", 0, end)
    if space > 0:
        end = space
    return text[:end].strip(), text[end:].strip()


def _chunk_text(text: str, token_limit: int) -> list[str]:
    """Split text into chunks of at most ``token_limit`` estimated tokens.

    Chunks break on sentence boundaries; a sentence longer than the limit is
    split at a space.
    """
    text = text.strip()
    if not text:
        return []
    if _estimated_tokens(text) <= token_limit:
        return [text]

    chunks: list[str] = []
    current = ""

    def flush():
        nonlocal current
        if current:
            chunks.append(current)
            current = ""

    for piece in _SENTENCE_BOUNDARY.split(text):
        piece = piece.strip()
        while _estimated_tokens(piece) > token_limit:
            head, piece = _split_at_token_limit(piece, token_limit)
            flush()
            chunks.append(head)
        if not piece:
            continue
        # Rejoin with the space a Latin sentence break consumed; CJK sentences
        # were never separated by one.
        separator = "" if current.endswith(tuple(_CJK_SENTENCE_ENDINGS)) else " "
        if current and _estimated_tokens(f"{current}{separator}{piece}") > token_limit:
            flush()
        current = f"{current}{separator}{piece}".strip()
    flush()
    return chunks
