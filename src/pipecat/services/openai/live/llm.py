#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""OpenAI Live LLM service: full-duplex speech-to-speech over WebSocket."""

import asyncio
import base64
import json
import re
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Literal, cast

from loguru import logger
from openai._types import NotGiven as OpenAINotGiven
from websockets.asyncio.client import connect as websocket_connect
from websockets.exceptions import ConnectionClosed

from pipecat.adapters.llm.services.open_ai_live_adapter import (
    OpenAILiveLLMAdapter,
    OpenAILiveLLMInvocationParams,
)
from pipecat.audio.utils import create_stream_resampler
from pipecat.frames.frames import (
    CancelFrame,
    EndFrame,
    Frame,
    FunctionCallCancelFrame,
    FunctionCallResultFrame,
    InputAudioRawFrame,
    InterimTranscriptionFrame,
    LLMContextFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMServiceMetadataFrame,
    LLMSetToolsFrame,
    LLMTextFrame,
    ProposedUserStartedSpeakingFrame,
    ProposedUserStoppedSpeakingFrame,
    SpeechOutputAudioRawFrame,
    TextType,
    TranscriptionFrame,
    TTSStartedFrame,
    TTSStoppedFrame,
    TTSTextFrame,
    UserMuteStartedFrame,
    UserMuteStoppedFrame,
)
from pipecat.metrics.metrics import LLMTokenUsage
from pipecat.processors.aggregators.llm_context import LLMContext, LLMStandardMessage
from pipecat.processors.frame_processor import FrameDirection, FrameProcessorSetup
from pipecat.services.llm_service import FunctionCallFromLLM, LLMService, LLMWithBackendRole
from pipecat.services.openai._constants import OPENAI_SAMPLE_RATE
from pipecat.services.openai.responses.llm import (
    OpenAIResponsesLLMSettings,
    OpenAIResponsesReasoningConfig,
)
from pipecat.services.settings import LLMSettings
from pipecat.turns.user_turn_strategies import ExternalUserTurnStrategies
from pipecat.utils.deprecation import warn_deprecated
from pipecat.utils.time import time_now_iso8601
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

from . import events

DEFAULT_MODEL = "gpt-live-1.1"
SILENCE_INTERVAL_SECS = 0.02

# Quiet time that ends a speaker's turn. The API emits transcript fragments on
# 200 ms frame boundaries, so this has to clear ordinary gaps within speech.
TURN_GAP_SECS = 0.8

# The server drains delegation and output work for at most 10 seconds after
# `session.close` before emitting `session.closed`.
SESSION_CLOSE_TIMEOUT_SECS = 10.0

#: How long a delegation waits for the session with the backend to open.
BACKEND_ATTACH_TIMEOUT_SECS = 5.0

# Each context append takes one text part of at most 500 tokens. Chunks are
# measured against a lower budget, since what counts them is an estimate.
MAX_CONTEXT_APPEND_TOKENS = 450

# Correlation key for a wrapped event whose envelope carries no delegation id.
_UNCORRELATED_DELEGATION = "uncorrelated"


@dataclass
class OpenAILiveLLMSettings(LLMSettings):
    """Settings for OpenAILiveLLMService.

    Parameters:
        voice: Output voice name (for example ``marin`` or ``cedar``). ``None``
            leaves the choice to the API. Cannot be changed once the session
            has started.
        speech_eagerness: How readily the model starts speaking during a
            pause: ``low`` gives the user more time to continue, ``high``
            replies sooner. ``None`` leaves the choice to the API, which
            defaults to ``medium``. Cannot be changed once the session has
            started.
        store: Whether the API keeps the session.

            .. deprecated:: 1.19.0
                Use ``OpenAILiveLLMService(store=...)`` instead. Will be removed
                in 2.0.0.
    """

    voice: str | None | NotGiven = field(default_factory=lambda: NOT_GIVEN)
    speech_eagerness: Literal["low", "medium", "high"] | None | NotGiven = field(
        default_factory=lambda: NOT_GIVEN
    )
    store: bool | None | NotGiven = field(default_factory=lambda: NOT_GIVEN)


@dataclass
class _TurnGrouper:
    """One speaker's in-progress turn, assembled from timed transcript fragments.

    Parameters:
        gap_secs: Quiet time that ends the turn.
        text: Fragments accumulated so far.
        open: Whether a turn is currently open.
        timer: The task that closes the turn once ``gap_secs`` elapses.
        lock: Held while the turn opens or closes. The timer runs in its own
            task, so this is what keeps one turn's end frames from landing
            among the next turn's start frames.
    """

    gap_secs: float
    text: str = ""
    open: bool = False
    timer: asyncio.Task | None = None
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)


@dataclass
class _LiveDelegation:
    """A client delegation in progress: what to correlate the backend's outputs with.

    Parameters:
        id: The delegation's id, which the appends carry.
        answered: Whether the backend has sent a spoken output for it yet;
            its notes do not count.
        timeout_task: The task that abandons it if the backend takes too long.
    """

    id: str
    answered: bool = False
    timeout_task: asyncio.Task | None = None


@dataclass
class ResponsesDelegation:
    """Responses delegation: OpenAI hosts the backend model the live model delegates to.

    Hosted tools run server-side; function calls are executed by this service
    with the handlers registered for the tools in the pipeline's ``LLMContext``
    (which is also where the backend model's ``tools`` and ``tool_choice``
    come from).

    Parameters:
        settings: Request settings for the backend model — the same object
            :class:`~pipecat.services.openai.responses.llm.OpenAIResponsesLLMService`
            takes. ``model`` is required. ``system_instruction`` becomes the
            backend's ``instructions``, ``max_completion_tokens`` its
            ``max_output_tokens``, ``reasoning`` is sent when configured (the
            server default applies otherwise) and ``extra`` is merged into the
            delegation configuration. Fields the Live API doesn't accept for a
            delegated model (``temperature``, ``top_p``, the penalties, ``seed``,
            ``top_k``, ``max_tokens``, and the user-turn-completion fields) are
            dropped with a warning.
        service_tier: Responses API service tier for delegated requests
            (``auto``, ``default``, ``flex`` or ``priority``).
    """

    settings: OpenAIResponsesLLMSettings
    service_tier: str | None = None


@dataclass
class ClientDelegation:
    """Client delegation: a Pipecat worker is the backend the live model delegates to.

    A delegation names no task: the live model signals only that it is handing
    work over. Each one is put to the backend as a message carrying the
    transcript fragments since the previous delegation, and the backend works
    out the request from them. The service attaches to the backend for its
    life and takes delegations one at a time: the next waits until the backend
    reports it has nothing left to do, since they share one backend
    conversation.

    What comes back is appended to the live session according to each output's
    ``prefers_spoken`` flag: what it wants heard goes as commentary, for the
    model to relay in its own words, and the rest as thinking — silent context
    it can draw on if the conversation turns that way.

    Parameters:
        backend: The worker that runs delegated work — normally a
            :class:`~pipecat.workers.llm.backend_llm_worker.BackendLLMWorker`
            wrapping any LLM service, or the name of one registered elsewhere
            (in the app, or in another process on a shared bus). A worker
            given here is registered as a child of the pipeline worker at
            setup, so the pipeline must run under a ``WorkerRunner``.
        timeout_secs: How long a delegation may take before it is
            abandoned.
    """

    backend: BackendLLMWorker | str
    timeout_secs: float = 120.0


class OpenAILiveLLMService(LLMService[OpenAILiveLLMAdapter]):
    """OpenAI Live LLM service: full-duplex speech-to-speech over WebSocket.

    The live model (``gpt-live-1.1``) listens and speaks at the same time. It
    decides on its own when to answer, when to stop talking when the user
    speaks over it, and when to *delegate* work — search, reasoning, tool use
    — to a backend text model while the conversation continues. In the
    frontend/backend terms used throughout, the live model is the *frontend* (the
    conversational model) and the delegated-to model is the *backend*. There
    is no client-side turn detection or response triggering: the pipeline
    streams audio in and plays audio out.

    Delegation modes, selected with ``delegation``:

    - :class:`ResponsesDelegation` — OpenAI hosts the backend (Responses API)
      model. Function calls it makes are executed here with the handlers
      registered for the pipeline context's tools; results go back to the API
      as soon as they are available.
    - :class:`ClientDelegation` — a
      :class:`~pipecat.workers.llm.backend_llm_worker.BackendLLMWorker` running
      any Pipecat LLM service is the backend. The model does not share its
      conversation with the backend, so the service ships the transcript turns
      since the previous delegation along with each request.
    - ``None`` — client delegation mode with no backend configured; delegated
      requests are declined.

    Turn frames: the service proposes user turn boundaries from the API's
    projected transcript turns, and the recommended
    ``ExternalUserTurnStrategies(enable_interruptions=False)`` resolve them
    into ``UserStartedSpeakingFrame`` / ``UserStoppedSpeakingFrame`` **without
    broadcasting interruptions**: the model handles being talked over itself,
    and a delegation keeps running when that happens (the model is
    expected to disregard results the conversation has moved past). As a
    consequence every tool behaves as ``cancel_on_interruption=False``; use
    ``cancellable_by_llm=True`` for tools the model should be able to cancel on
    request.

    The context aggregators record both sides of the conversation from the
    transcript frames. Unlike the Realtime services, this one is not flagged
    as a realtime service for the aggregators: the service closes a user turn
    itself once the speaker falls quiet and pushes its final transcript then,
    so the user aggregator writes each user turn to the context as it ends —
    before any tool calls it triggers — rather than when the assistant starts
    to respond.

    The session starts on the first ``LLMContextFrame`` (typically queued as an
    ``LLMRunFrame``): the context's leading system message (or
    ``Settings.system_instruction``) becomes the model's instructions and the
    remaining text messages seed the session as prior conversation.

    Event handlers available:

    - on_session_started: Called with the session resource once the session is
      ready for audio.
    - on_delegation_created: Called with the delegation item when the model
      delegates work.

    Example::

        llm = OpenAILiveLLMService(
            api_key=os.environ["OPENAI_API_KEY"],
            settings=OpenAILiveLLMService.Settings(system_instruction="..."),
            delegation=OpenAILiveLLMService.ResponsesDelegation(
                settings=OpenAIResponsesLLMService.Settings(model="gpt-5.4-mini"),
            ),
        )
    """

    Settings = OpenAILiveLLMSettings
    ResponsesDelegation = ResponsesDelegation
    ClientDelegation = ClientDelegation
    _settings: Settings

    adapter_class = OpenAILiveLLMAdapter

    def __init__(
        self,
        *,
        api_key: str,
        base_url: str = "wss://api.openai.com/v1/live/sessions",
        settings: Settings | None = None,
        delegation: ResponsesDelegation | ClientDelegation | None = None,
        store: bool | None = None,
        safety_identifier: str | None = None,
        **kwargs,
    ):
        """Initialize the OpenAI Live LLM service.

        Args:
            api_key: OpenAI project API key.
            base_url: WebSocket base URL of the Live API.
            settings: Runtime-updatable settings. ``model``, ``voice``,
                ``speech_eagerness`` and ``system_instruction`` are fixed once
                the session has started.
            delegation: Where the model's delegated work runs. ``None`` selects
                client delegation with no backend configured.
            store: Whether the API keeps the session, making it available for
                30 days as a stereo recording from
                ``GET /v1/live/sessions/{id}/content`` and as a source a later
                session can fork from. ``None`` leaves it to the API, which
                defaults to ``False``; ``True`` requires a project whose data
                policy permits persistence.
            safety_identifier: Stable identifier for the end user the session
                serves, which OpenAI uses for safety monitoring and abuse
                detection. ``None`` sends none.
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
            voice=None,
            speech_eagerness=None,
            store=None,
        )
        changed = default_settings.apply_update(settings) if settings is not None else {}

        if isinstance(delegation, ResponsesDelegation):
            backend_model = delegation.settings.model
            if not is_given(backend_model) or not backend_model:
                raise ValueError("ResponsesDelegation.settings.model is required")

        # The live model is fixed for the session's lifetime, so it is
        # resolved once, here.
        session_model = assert_given(default_settings.model)
        if not session_model:
            raise ValueError("settings.model is required")

        super().__init__(settings=default_settings, **kwargs)

        self.api_key = api_key
        self.base_url = base_url
        self._session_model = session_model
        self._delegation = delegation
        self._store = store
        self._safety_identifier = safety_identifier
        self._apply_deprecated_store(changed)

        self._websocket = None
        self._receive_task = None
        self._disconnecting = False

        self._context: LLMContext | None = None
        self._needs_session_config = True
        self._session_started = False
        self._user_muted = False
        self._silence_task: asyncio.Task | None = None
        self._session_closed_event = asyncio.Event()
        self._sent_tools_snapshot: str | None = None
        # Whether a session has started on the current connection. Until one
        # has, an error indicates that the session failed to start. Unlike
        # _session_started, this is not cleared on session close (which helps
        # us avoid treating errors during shutdown as session start failures).
        # It is cleared on disconnect, so the next connection is judged afresh.
        self._session_started_on_connection = False

        self._resampler = create_stream_resampler()
        self._warned_audio_dropped = False

        # Turns assembled from transcript fragments, one per direction: in
        # full duplex the user and the model can be speaking at once.
        self._user_turn = _TurnGrouper(gap_secs=TURN_GAP_SECS)
        self._assistant_turn = _TurnGrouper(gap_secs=TURN_GAP_SECS)

        # A trailing developer message asking the model to open the conversation.
        self._opening_instruction: str | None = None

        # Responses delegation: calls awaiting an output, by call id, and the
        # responses they belong to, by response id.
        self._open_function_calls: dict[str, str] = {}
        self._pending_responses: dict[str, _PendingResponse] = {}

        # Client delegation: the conversation not yet sent to the backend,
        # whether the backend has run before, the session with it, the
        # delegation it is working on and the ones waiting their turn.
        self._transcript_fragments: list[dict[str, str]] = []
        self._delegated_before = False
        self._backend_session: _BackendSession | None = None
        self._backend_session_task: asyncio.Task | None = None
        # Set while the session with the backend is open, so a delegation
        # that starts just after attaching waits for it.
        self._backend_attached = asyncio.Event()
        self._current_delegation: _LiveDelegation | None = None
        self._queued_delegations: deque[tuple[events.DelegationMetadata, str]] = deque()

        self._register_event_handler("on_session_started")
        self._register_event_handler("on_delegation_created")

    def can_generate_metrics(self) -> bool:
        """Check if the service can generate usage metrics.

        Returns:
            True if metrics generation is supported.
        """
        return True

    @property
    def accepts_intermediate_function_call_results(self) -> bool:
        """The Live API takes one output per function call, so intermediate results are dropped."""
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
            "OpenAILiveLLMService.ClientDelegation for a backend worker, or "
            "OpenAILiveLLMService.ResponsesDelegation for OpenAI's own."
        )

    def service_metadata_frame(self) -> LLMServiceMetadataFrame:
        """Recommend external turn strategies, resolved from the API's projected turns.

        The frame's ``kind`` is left as a cascade LLM's on purpose: for a
        realtime service the aggregators defer the user-message write until
        the assistant responds, to absorb late transcripts, and here that
        would place a delegation's tool calls ahead of the user message that
        caused them.
        """
        return LLMServiceMetadataFrame(
            service_name=self.name,
            user_turn_strategies=ExternalUserTurnStrategies(enable_interruptions=False),
        )

    #
    # lifecycle
    #

    async def setup(self, setup: FrameProcessorSetup):
        """Set up the service, register the client-delegation backend, and connect.

        Args:
            setup: Configuration object containing setup parameters.
        """
        await super().setup(setup)
        if isinstance(self._delegation, ClientDelegation):
            if isinstance(self._delegation.backend, BackendLLMWorker):
                # A child of the pipeline worker: ended and cancelled with it.
                await self.pipeline_worker.add_workers(self._delegation.backend)
        await self._connect()

    async def cleanup(self):
        """Release resources at teardown."""
        await super().cleanup()
        await self._disconnect()
        await self._detach_backend()

    async def stop(self, frame: EndFrame):
        """Close the session gracefully and disconnect.

        Args:
            frame: The end frame triggering service shutdown.
        """
        await super().stop(frame)
        await self._close_open_turns()
        await self._close_session()
        await self._disconnect()

    async def cancel(self, frame: CancelFrame):
        """Disconnect immediately.

        Args:
            frame: The cancel frame triggering service cancellation.
        """
        await super().cancel(frame)
        await self._disconnect()

    async def _update_settings(self, delta):
        """Apply a settings delta.

        The API fixes the session's settings when it starts, so a change is
        stored and reaches the API on the next session (see
        :meth:`reset_conversation`).
        """
        changed = await super()._update_settings(delta)
        self._apply_deprecated_store(changed)
        self._warn_unhandled_updated_settings(changed)
        return changed

    def _apply_deprecated_store(self, changed: dict[str, Any]):
        """Take ``store`` from the deprecated ``Settings.store``, when it changed."""
        if "store" in changed:
            warn_deprecated(
                "`OpenAILiveLLMService.Settings.store` is deprecated since 1.19.0 and will be "
                "removed in 2.0.0. Use `OpenAILiveLLMService(store=...)` instead.",
                stacklevel=3,
            )
            self._store = assert_given(self._settings.store)

    async def reset_conversation(self):
        """Start a new session seeded from the current context.

        The Live API only takes conversation history at session start, so
        replacing the context (for example to restore a saved conversation)
        means dropping the session and opening a new one configured from the
        context as it is now. The old session is abandoned rather than closed
        gracefully: a graceful close waits for its in-flight delegations to
        drain, and their results belong to the conversation being replaced.
        Must not be called from the receive task.
        """
        logger.debug(f"{self}: resetting conversation")
        # Close out turns the old session was in the middle of, so the
        # aggregator records what was said and the response frames stay
        # balanced for the new session's turns.
        await self._close_open_turns()
        await self._disconnect()
        self._needs_session_config = True
        await self._connect()
        if self._context is not None:
            await self._send_session_config()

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
            await self._handle_context(frame.context)
        elif isinstance(frame, UserMuteStartedFrame):
            self._user_muted = True
            self._start_silence()
        elif isinstance(frame, UserMuteStoppedFrame):
            self._user_muted = False
            await self._stop_silence()
        elif isinstance(frame, InputAudioRawFrame):
            await self._send_user_audio(frame)
        elif isinstance(frame, LLMSetToolsFrame):
            # Continuous session: no fresh context frame per turn, so sync the
            # registered tool handlers to the new tool set here (the base service
            # only does this on LLMContextFrame).
            self._sync_registered_tool_handlers(frame.tools)
            await self._maybe_send_tools_update()

        await self.push_frame(frame, direction)

    async def push_frame(self, frame: Frame, direction: FrameDirection = FrameDirection.DOWNSTREAM):
        """Push a frame, delivering function call outcomes to the API on the way.

        Function call results and cancellations are broadcast by the base
        service; the downstream copy is observed here and answered to the
        backend model immediately. The frames continue to the assistant
        aggregator, which records them in the context.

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

    async def _handle_context(self, context: LLMContext):
        """Take the context, configuring the session from the first one.

        A later context carries messages the aggregators recorded from this
        session's own transcripts, tool results (delivered to the API as they
        are produced, see :meth:`push_frame`), or messages the app appended.
        None of it reaches the API: user and assistant messages can't be told
        apart from the transcript recordings. Newly appended system/developer
        messages can only come from the app (the aggregators add user,
        assistant and tool messages, and async-tool envelopes that
        ``async_tool_messages.parse_message`` identifies), so a future diff
        could forward those as ``session.context.append(channel="developer")``
        unambiguously.
        """
        self._context = context
        if self._needs_session_config:
            await self._send_session_config()

    #
    # session configuration
    #

    async def _invocation_params(self) -> OpenAILiveLLMInvocationParams:
        assert self._context is not None
        return await self.get_llm_adapter().get_llm_invocation_params(
            self._context,
            system_instruction=assert_given(self._settings.system_instruction),
        )

    async def _send_session_config(self):
        """Send ``session.start``, the first message on the socket."""
        params = await self._invocation_params()
        history = params["input"]
        # A trailing developer message is the app asking the bot to open the
        # conversation. The startup history is not the place for it: it is
        # delivered as commentary once the session starts, which is how
        # the API asks the model to speak first.
        self._opening_instruction = _trailing_developer_text(history)
        if self._opening_instruction:
            history = history[:-1]

        # The API fixes the model at session start, so it is read here: a
        # change applied mid-session takes effect on the next one.
        self._session_model = assert_given(self._settings.model) or self._session_model

        voice = assert_given(self._settings.voice)
        session = events.SessionConfig(
            model=self._session_model,
            instructions=params["instructions"],
            audio=(
                events.AudioConfig(output=events.AudioOutputConfig(voice=voice)) if voice else None
            ),
            delegation=self._delegation_config(params["tools"], params["tool_choice"]),
            input=history or None,
            speech_eagerness=assert_given(self._settings.speech_eagerness),
            store=self._store,
            safety_identifier=self._safety_identifier,
        )
        self._sent_tools_snapshot = self._tools_snapshot(params)
        self._needs_session_config = False
        logger.debug(
            f"{self}: starting session with {len(history)} prior messages "
            f"and {session.delegation.type if session.delegation else 'client'} delegation"
        )
        await self.send_client_event(events.SessionStartEvent(session=session))

    def _delegation_config(
        self, tools: list[dict[str, Any]], tool_choice: Any | None
    ) -> events.ClientDelegationConfig | events.ResponsesDelegationConfig:
        if isinstance(self._delegation, ResponsesDelegation):
            responses = _responses_delegation_config(self._delegation)
            if tools:
                responses["tools"] = tools
            if tool_choice is not None:
                responses["tool_choice"] = tool_choice
            return events.ResponsesDelegationConfig(responses=responses)
        return events.ClientDelegationConfig()

    async def _maybe_send_tools_update(self):
        """Send a sparse ``session.update`` when the backend model's tools changed."""
        if not (
            self._session_started
            and self._context is not None
            and isinstance(self._delegation, ResponsesDelegation)
        ):
            return
        params = await self._invocation_params()
        snapshot = self._tools_snapshot(params)
        if snapshot == self._sent_tools_snapshot:
            return
        self._sent_tools_snapshot = snapshot
        responses: dict[str, Any] = {"tools": params["tools"]}
        if params["tool_choice"] is not None:
            responses["tool_choice"] = params["tool_choice"]
        await self.send_client_event(
            events.SessionUpdateEvent(
                session=events.SessionUpdateConfig(
                    delegation=events.ResponsesDelegationConfig(responses=responses)
                )
            )
        )

    @staticmethod
    def _tools_snapshot(params: OpenAILiveLLMInvocationParams) -> str:
        return json.dumps(
            {"tools": params["tools"], "tool_choice": params["tool_choice"]},
            sort_keys=True,
            default=str,
        )

    #
    # websocket communication
    #

    async def send_client_event(self, event: events.ClientEvent):
        """Send a client event to the Live API.

        Args:
            event: The client event to send.
        """
        await self._ws_send(event.to_payload())

    async def _connect(self):
        await self._attach_backend()
        try:
            if self._websocket:
                return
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

    async def _disconnect(self):
        # `_disconnecting` gates every outgoing event, so it is cleared in a
        # finally: a teardown that fails part-way still leaves the service able
        # to speak on its next session.
        try:
            self._disconnecting = True
            self._session_started = False
            self._session_started_on_connection = False
            await self._stop_silence()
            await self.stop_all_metrics()
            if self._websocket:
                await self._websocket.close()
                self._websocket = None
            if self._receive_task:
                await self.cancel_task(self._receive_task, timeout=1.0)
                self._receive_task = None
            await self._abandon_delegations()
            self._transcript_fragments.clear()
            self._delegated_before = False
            self._sent_tools_snapshot = None
            self._open_function_calls.clear()
            self._pending_responses.clear()
        except Exception as e:
            await self.push_error(error_msg=f"Error disconnecting: {e}", exception=e)
        finally:
            self._disconnecting = False

    async def _close_session(self):
        """Ask the server to shut down gracefully and wait for ``session.closed``."""
        if not self._websocket or not self._session_started:
            return
        self._session_closed_event.clear()
        self._session_started = False
        await self._stop_silence()
        await self.send_client_event(events.SessionCloseEvent())
        try:
            await asyncio.wait_for(
                self._session_closed_event.wait(), timeout=SESSION_CLOSE_TIMEOUT_SECS
            )
        except TimeoutError:
            logger.warning(f"{self}: timed out waiting for session.closed")

    async def _ws_send(self, message: dict[str, Any]):
        try:
            if not self._disconnecting and self._websocket:
                await self._websocket.send(json.dumps(message))
        except Exception as e:
            if self._disconnecting or not self._websocket:
                return
            await self.push_error(
                error_msg=f"Error sending client event: {e}",
                exception=e,
                force_treat_as_permanent=True,
            )

    #
    # inbound server event handling
    #

    async def _receive_task_handler(self):
        assert self._websocket is not None
        try:
            async for message in self._websocket:
                try:
                    evt = events.parse_server_event(message)
                except ValueError as e:
                    logger.warning(f"{self}: ignoring unparseable server event: {e}")
                    continue
                await self._handle_server_event(evt)
        except ConnectionClosed as e:
            if not self._disconnecting:
                await self.push_error(
                    error_msg=f"Connection closed: {e}",
                    exception=e,
                    force_treat_as_permanent=True,
                )
        finally:
            await self._stop_silence()

    async def _handle_server_event(self, evt: events.ServerEvent):
        if isinstance(evt, events.SessionStartedEvent):
            await self._handle_evt_session_started(evt)
        elif isinstance(evt, events.OutputAudioDeltaEvent):
            await self._handle_evt_audio_delta(evt)
        elif isinstance(evt, events.TranscriptDeltaEvent):
            await self._handle_evt_transcript_delta(evt)
        elif isinstance(evt, events.SessionDelegationCreatedEvent):
            await self._handle_evt_delegation_created(evt)
        elif isinstance(evt, events.ResponseEventEnvelope):
            await self._handle_evt_response(evt)
        elif isinstance(evt, events.SessionUsageUpdatedEvent):
            await self._report_usage(evt.usage)
        elif isinstance(evt, events.SessionClosedEvent):
            await self._handle_evt_session_closed(evt)
        elif isinstance(evt, events.ErrorEvent):
            await self._handle_evt_error(evt)
        elif isinstance(evt, events.SessionUpdatedEvent):
            logger.debug(f"{self}: session updated")
        elif isinstance(evt, events.UnknownServerEvent):
            logger.debug(f"{self}: ignoring unknown server event {evt.type}")
        else:
            logger.debug(f"{self}: {evt.type}")

    async def _handle_evt_session_started(self, evt: events.SessionStartedEvent):
        self._session_started = True
        self._session_started_on_connection = True
        self._start_silence()
        logger.info(
            f"{self}: session {evt.session.id} started. The live model handles being "
            "interrupted by itself; no InterruptionFrame is broadcast, so tools run to "
            "completion regardless of cancel_on_interruption."
        )
        # The API takes a session update only once the session has started, so
        # tools that changed while it was starting are sent now.
        await self._maybe_send_tools_update()
        await self._call_event_handler("on_session_started", evt.session)
        if self._opening_instruction:
            # Speakable context is how the API asks the model to open the
            # conversation; the model paraphrases rather than reads it out.
            instruction, self._opening_instruction = self._opening_instruction, None
            await self._send_context_append(None, instruction, spoken=True)

    async def _handle_evt_session_closed(self, evt: events.SessionClosedEvent):
        logger.debug(f"{self}: session closed ({evt.reason})")
        if evt.usage:
            await self._report_usage(evt.usage)
        self._session_started = False
        await self._stop_silence()
        self._session_closed_event.set()

    async def _handle_evt_error(self, evt: events.ErrorEvent):
        error = evt.error
        details = f"{error.type or 'error'}/{error.code or 'unknown'}: {error.message}"
        if error.param:
            details += f" (param: {error.param})"
        if not self._session_started_on_connection:
            # No session has started on this connection, so this one will not.
            await self.push_error(
                error_msg=f"Session startup failed: {details}", force_treat_as_permanent=True
            )
        else:
            await self.push_error(error_msg=details)

    #
    # audio
    #

    def _start_silence(self):
        if self._receive_task and self._receive_task.done():
            return
        if self._user_muted and self._session_started and self._silence_task is None:
            self._silence_task = self.create_task(self._send_silence())

    async def _stop_silence(self):
        if self._silence_task:
            task, self._silence_task = self._silence_task, None
            await self.cancel_task(task)

    async def _send_silence(self):
        # The aggregator drops muted audio, but Live needs input even to speak first.
        samples = int(OPENAI_SAMPLE_RATE * SILENCE_INTERVAL_SECS)
        silence = base64.b64encode(bytes(samples * 2)).decode("utf-8")
        loop = asyncio.get_running_loop()
        deadline = loop.time()
        while True:
            await self.send_client_event(events.InputAudioAppendEvent(audio=silence))
            deadline = max(deadline + SILENCE_INTERVAL_SECS, loop.time())
            await asyncio.sleep(deadline - loop.time())

    async def _send_user_audio(self, frame: InputAudioRawFrame):
        if self._user_muted:
            return
        if not self._session_started:
            if not self._warned_audio_dropped:
                self._warned_audio_dropped = True
                logger.debug(f"{self}: dropping input audio until the session has started")
            return
        audio = frame.audio
        if frame.sample_rate != OPENAI_SAMPLE_RATE:
            audio = await self._resampler.resample(audio, frame.sample_rate, OPENAI_SAMPLE_RATE)
        if not audio:
            return
        payload = base64.b64encode(audio).decode("utf-8")
        await self.send_client_event(events.InputAudioAppendEvent(audio=payload))

    async def _handle_evt_audio_delta(self, evt: events.OutputAudioDeltaEvent):
        # The model streams output continuously at real-time pace, silence
        # included, so this is a speech stream rather than TTS output: the
        # output transport derives BotStarted/StoppedSpeakingFrame from the
        # audio itself instead of from TTSStarted/StoppedFrame.
        await self.push_frame(
            SpeechOutputAudioRawFrame(
                audio=base64.b64decode(evt.delta),
                sample_rate=OPENAI_SAMPLE_RATE,
                num_channels=1,
            )
        )

    #
    # transcript turns
    #

    async def _handle_evt_transcript_delta(self, evt: events.TranscriptDeltaEvent):
        if not evt.delta:
            return
        role = evt.role
        # The delegation ledger keeps fragments as they arrive: the backend is
        # better served by the recent role-labelled sequence than by waiting
        # for a turn that may never be declared final.
        self._remember_fragment(role, evt.delta)

        turn = self._user_turn if role == "user" else self._assistant_turn
        async with turn.lock:
            if not turn.open:
                turn.open = True
                turn.text = ""
                await self._open_turn(role)
            turn.text += evt.delta
            await self._append_turn(role, evt.delta, turn.text, evt)
            await self._restart_turn_timer(role, turn)

    async def _restart_turn_timer(self, role: str, turn: "_TurnGrouper"):
        if turn.timer is not None:
            await self.cancel_task(turn.timer)
        turn.timer = self.create_task(self._close_turn_after_gap(role, turn), f"turn-gap:{role}")

    async def _close_turn_after_gap(self, role: str, turn: "_TurnGrouper"):
        await asyncio.sleep(turn.gap_secs)
        async with turn.lock:
            # Running inside the turn's own timer, so the timer must not cancel itself.
            turn.timer = None
            await self._end_turn(role)

    async def _close_turn(self, role: str):
        """Close an open turn, if any, emitting its end frames."""
        turn = self._user_turn if role == "user" else self._assistant_turn
        async with turn.lock:
            if turn.timer is not None:
                await self.cancel_task(turn.timer)
                turn.timer = None
            await self._end_turn(role)

    async def _end_turn(self, role: str):
        """Emit an open turn's end frames, with the turn's lock held."""
        turn = self._user_turn if role == "user" else self._assistant_turn
        if not turn.open:
            return
        turn.open = False
        text, turn.text = turn.text, ""
        if role == "user":
            if text.strip():
                await self.push_frame(
                    TranscriptionFrame(text, "", time_now_iso8601()),
                    FrameDirection.UPSTREAM,
                )
            await self.broadcast_frame(ProposedUserStoppedSpeakingFrame)
        else:
            await self.push_frame(TTSStoppedFrame())
            await self.push_frame(LLMFullResponseEndFrame())

    async def _close_open_turns(self):
        """Close both directions, so response frames stay balanced across sessions."""
        await self._close_turn("user")
        await self._close_turn("assistant")

    async def _open_turn(self, role: str):
        if role == "user":
            await self.broadcast_frame(ProposedUserStartedSpeakingFrame)
        else:
            await self.push_frame(LLMFullResponseStartFrame())
            await self.push_frame(TTSStartedFrame())

    async def _append_turn(self, role: str, delta: str, accumulated: str, evt: events.ServerEvent):
        if role == "user":
            await self._push_interim_transcription(accumulated, evt)
        else:
            await self._push_assistant_text(delta)

    def _remember_fragment(self, role: Literal["user", "assistant"], delta: str):
        """Keep a transcript fragment for the next client delegation.

        Fragments land on frame boundaries, so consecutive ones from the same
        speaker are joined back up as they arrive, giving the backend whole
        utterances to read. Deltas carry their own leading spaces, so they
        concatenate into the original text unaltered.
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

    async def _push_assistant_text(self, text: str):
        if not text:
            return
        # RTVI relies on LLMTextFrames for its "bot-llm-text" event, but the
        # assistant aggregator records the TTSTextFrame, so the LLMTextFrame
        # must not also be appended to the context.
        llm_text_frame = LLMTextFrame(text)
        llm_text_frame.append_to_context = False
        await self.push_frame(llm_text_frame)

        tts_text_frame = TTSTextFrame(text, text_type=TextType.SENTENCE)
        tts_text_frame.includes_inter_frame_spaces = True
        await self.push_frame(tts_text_frame)

    async def _push_interim_transcription(self, transcript: str, evt: events.ServerEvent):
        if not transcript.strip():
            return
        await self.push_frame(
            InterimTranscriptionFrame(transcript, "", time_now_iso8601(), result=evt),
            FrameDirection.UPSTREAM,
        )

    #
    # delegation
    #

    async def _handle_evt_delegation_created(self, evt: events.SessionDelegationCreatedEvent):
        delegation = evt.delegation
        logger.debug(f"{self}: delegation {delegation.id} created (target={delegation.target})")
        await self._call_event_handler("on_delegation_created", delegation)
        if delegation.target == "client":
            await self._handle_client_delegation(delegation)

    async def _handle_client_delegation(self, delegation: events.DelegationMetadata):
        if not isinstance(self._delegation, ClientDelegation):
            logger.warning(
                f"{self}: the model delegated work but no backend is configured to handle "
                "client delegations; declining"
            )
            await self._send_context_append(
                delegation.id,
                "No backend is available to handle delegated work in this session.",
                spoken=True,
            )
            return
        # The backend is handed the conversation since the last delegation
        # and works out the request from it. The transcript is taken now, so
        # a delegation that waits its turn still reads what prompted it.
        request = _render_transcript_request(
            self._take_transcript(), first=not self._delegated_before
        )
        self._delegated_before = True
        if self._current_delegation is None:
            await self._start_delegation(delegation, request)
        else:
            logger.debug(f"{self}: delegation {delegation.id} waits for the backend to finish")
            self._queued_delegations.append((delegation, request))

    async def _run_backend_session(self):
        """Hold the session with the backend, appending what it produces to the live session."""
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
            # Reported to clients as ExternalFunctionCall frames, as the
            # Responses-delegation backend's calls are.
            await self.push_frame(event.to_frame())
        elif isinstance(event, BackendOutput):
            if not event.text:
                return
            if current is not None and event.prefers_spoken:
                current.answered = True
            await self._send_context_append(
                current.id if current else None, event.text, spoken=event.prefers_spoken
            )
        elif isinstance(event, BackendError):
            if current is not None:
                logger.warning(f"{self}: delegation {current.id} failed: {event.error}")
                await self._send_context_append(
                    current.id, "The delegated work could not be completed.", spoken=True
                )
                await self.push_error(error_msg=f"Delegation {current.id} failed: {event.error}")
                await self._finish_delegation()
        elif isinstance(event, BackendIdle):
            if current is not None:
                if not current.answered:
                    # The live model holds the conversation until the delegation
                    # says something, so a run that produced nothing spoken
                    # still gets a word back.
                    logger.warning(f"{self}: delegation {current.id} produced no spoken output")
                    await self._send_context_append(
                        current.id, "The delegated work finished without an answer.", spoken=True
                    )
                await self._finish_delegation()

    async def _start_delegation(self, delegation: events.DelegationMetadata, request: str):
        config = self._delegation
        assert isinstance(config, ClientDelegation)
        current = self._current_delegation = _LiveDelegation(id=delegation.id)
        current.timeout_task = self.create_task(
            self._delegation_timeout(current, config.timeout_secs),
            f"{self}::delegation_timeout:{delegation.id}",
        )
        try:
            async with asyncio.timeout(BACKEND_ATTACH_TIMEOUT_SECS):
                await self._backend_attached.wait()
            session = self._backend_session
            if session is None:
                raise RuntimeError("the backend is not attached")
            await session.send(request)
        except Exception as e:
            logger.warning(f"{self}: delegation {delegation.id} failed: {e}")
            await self._send_context_append(
                delegation.id, "The delegated work could not be completed.", spoken=True
            )
            await self.push_error(error_msg=f"Delegation {delegation.id} failed: {e}", exception=e)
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
            delegation, request = self._queued_delegations.popleft()
            await self._start_delegation(delegation, request)

    async def _delegation_timeout(self, current: "_LiveDelegation", timeout_secs: float):
        await asyncio.sleep(timeout_secs)
        if self._current_delegation is not current:
            return
        logger.warning(f"{self}: delegation {current.id} timed out; abandoning it")
        current.timeout_task = None
        # The backend may still be at work on it. Detaching stops that work, so
        # none of it is reported under a later delegation.
        await self._detach_backend()
        await self._attach_backend()
        await self._send_context_append(
            current.id, "The delegated work could not be completed.", spoken=True
        )
        await self._finish_delegation()

    async def _abandon_delegations(self):
        """Drop the delegation in progress and the ones waiting: the session they belong to is over.

        The backend is detached, which stops its work; the next connection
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
                self._run_backend_session(), f"{self}::backend_session"
            )

    async def _detach_backend(self):
        """Close the session with the backend, which stops its work."""
        if self._backend_session_task is not None:
            await self.cancel_task(self._backend_session_task)
            self._backend_session_task = None

    async def _send_context_append(self, delegation_id: str | None, text: str, *, spoken: bool):
        """Append text to the live session, for it to speak or to keep to itself.

        The API's two channels are named for what the live model does with the
        text: commentary is paraphrased aloud, thinking joins its private
        reasoning. That vantage is the model's own, which is why what arrives
        from a backend is flagged ``prefers_spoken`` instead — ordinary prose can
        go unspoken without being anything like a thought.
        """
        channel = "commentary" if spoken else "thinking"
        for chunk in _chunk_text(text, MAX_CONTEXT_APPEND_TOKENS):
            logger.debug(f"{self}: delegation {delegation_id} {channel} context: {chunk!r}")
            event_class = (
                events.SessionCommentaryAppendEvent if spoken else events.SessionThinkingAppendEvent
            )
            await self.send_client_event(event_class(delegation_id=delegation_id, content=chunk))

    #
    # Responses delegation
    #

    async def _handle_evt_response(self, evt: events.ResponseEventEnvelope):
        """Dispatch a wrapped Responses lifecycle event by its own type."""
        inner_type = evt.inner_type
        if inner_type == "response.created":
            self._track_response(evt)
        elif inner_type == "response.output_item.done":
            await self._handle_response_output_item_done(evt)
        elif inner_type in ("response.completed", "response.incomplete", "response.failed"):
            await self._handle_response_finished(evt)
        else:
            logger.trace(f"{self}: {inner_type or evt.type}")

    def _track_response(self, evt: events.ResponseEventEnvelope) -> str:
        """Remember a delegated response so its function calls can be collected.

        Returns:
            The response's correlation key.
        """
        key = _correlation_key(evt)
        self._pending_responses.setdefault(key, _PendingResponse())
        return key

    async def _handle_response_output_item_done(self, evt: events.ResponseEventEnvelope):
        item = events.ResponseOutputItem.model_validate(evt.event.get("item") or {})
        if item.type != "function_call":
            return
        if item.status != "completed":
            logger.debug(f"{self}: ignoring {item.status} function call item")
            return
        if not item.call_id or not item.name:
            logger.warning(f"{self}: function call item without call_id or name: {item}")
            return
        if item.call_id in self._open_function_calls:
            logger.warning(f"{self}: function call {item.call_id} already in progress, skipping")
            return

        try:
            arguments = json.loads(item.arguments) if item.arguments else {}
        except json.JSONDecodeError as e:
            await self.push_error(
                error_msg=f"Invalid arguments for function call {item.name}: {e}", exception=e
            )
            return

        key = self._track_response(evt)
        pending = self._pending_responses[key]
        pending.call_ids.add(item.call_id)
        pending.had_calls = True
        self._open_function_calls[item.call_id] = key
        await self.run_function_calls(
            [
                FunctionCallFromLLM(
                    context=self._context,
                    tool_call_id=item.call_id,
                    function_name=item.name,
                    arguments=arguments,
                )
            ]
        )

    async def _handle_response_finished(self, evt: events.ResponseEventEnvelope):
        """Note that a response emitted all of its output items.

        The lifecycle snapshot's ``output`` is empty even here, so the calls
        collected from the individual item events are what has to be answered.
        """
        if evt.inner_type == "response.completed":
            await self._report_backend_usage(evt.event.get("response") or {})
        elif evt.inner_type in ("response.failed", "response.incomplete"):
            response = evt.event.get("response") or {}
            error = response.get("error") or response.get("incomplete_details") or {}
            message = (
                error.get("message") or error.get("reason") if isinstance(error, dict) else None
            )
            await self.push_error(
                error_msg=f"Delegated response {evt.inner_type.removeprefix('response.')}: "
                f"{message or response.get('status', 'unknown')}"
            )
        key = _correlation_key(evt)
        pending = self._pending_responses.get(key)
        if pending is None:
            return
        pending.finished = True
        await self._maybe_continue_response(key)

    async def _maybe_continue_response(self, key: str):
        """Continue a response once every function call it made has been answered."""
        pending = self._pending_responses.get(key)
        if pending is None or not pending.finished or not pending.had_calls or pending.call_ids:
            return
        del self._pending_responses[key]
        logger.debug(f"{self}: continuing delegated work for {key}")
        await self.send_client_event(events.ResponseCreateEvent())

    async def _handle_function_call_result(self, frame: FunctionCallResultFrame):
        if frame.tool_call_id not in self._open_function_calls:
            return
        is_final = frame.properties.is_final if frame.properties else True
        if not is_final:
            logger.warning(
                f"{self}: the Live API accepts one output per function call; dropping "
                f"intermediate result for {frame.function_name}:{frame.tool_call_id}"
            )
            return
        # Same encoding the assistant aggregator records in the context.
        output = (
            json.dumps(frame.result, ensure_ascii=False)
            if frame.result is not None
            else "COMPLETED"
        )
        await self._send_function_call_output(frame.tool_call_id, output)

    async def _handle_function_call_cancel(self, frame: FunctionCallCancelFrame):
        if frame.tool_call_id not in self._open_function_calls:
            return
        await self._send_function_call_output(
            frame.tool_call_id,
            json.dumps({"error": "The function call was cancelled before it produced a result."}),
        )

    async def _send_function_call_output(self, call_id: str, output: str):
        """Queue one function result, and continue the response once all are in."""
        key = self._open_function_calls.pop(call_id, "")
        logger.debug(f"{self}: sending function call output for {call_id}")
        await self.send_client_event(
            events.ResponseItemCreateEvent(
                item=events.FunctionCallOutputItem(call_id=call_id, output=output)
            )
        )
        pending = self._pending_responses.get(key)
        if pending is not None:
            pending.call_ids.discard(call_id)
        await self._maybe_continue_response(key)

    #
    # usage metrics
    #

    async def _report_usage(self, usage: events.Usage):
        """Log the session's cumulative live audio duration.

        The live model's usage is reported as seconds rather than tokens.
        Token metrics come from the backend model instead, on the nested
        Responses completion events.
        """
        if usage.seconds is not None:
            logger.debug(f"{self}: live audio usage: {usage.seconds:.1f}s (cumulative)")

    async def _report_backend_usage(self, response: dict[str, Any]):
        """Report the backend model's token usage from a completed delegated response."""
        usage = response.get("usage")
        if not isinstance(usage, dict):
            return
        details = usage.get("input_tokens_details") or {}
        output_details = usage.get("output_tokens_details") or {}
        tokens = LLMTokenUsage(
            prompt_tokens=usage.get("input_tokens") or 0,
            completion_tokens=usage.get("output_tokens") or 0,
            total_tokens=usage.get("total_tokens") or 0,
            cache_read_input_tokens=details.get("cached_tokens") or 0,
            reasoning_tokens=output_details.get("reasoning_tokens") or 0,
        )
        if tokens.total_tokens > 0:
            await self.start_llm_usage_metrics(tokens)


@dataclass
class _PendingResponse:
    """A delegated Responses run whose function calls we are collecting.

    Parameters:
        call_ids: Calls still awaiting an output.
        had_calls: Whether the response asked for any function call at all.
        finished: Whether the response emitted all of its output items.
    """

    call_ids: set[str] = field(default_factory=set)
    had_calls: bool = False
    finished: bool = False


def _correlation_key(evt: events.ResponseEventEnvelope) -> str:
    """Identify the delegated work a wrapped Responses event belongs to.

    The envelope's ``delegation_id`` is the correlator every wrapped event
    carries; the Responses events inside do not all name their response. An
    envelope without one falls back to a shared key, which keeps a single
    delegated response's events together.
    """
    return evt.delegation_id or _UNCORRELATED_DELEGATION


def _trailing_developer_text(items: list[events.InputItem]) -> str | None:
    """Return the text of a trailing developer message, if the history ends with one."""
    if not items or items[-1].role != "developer":
        return None
    return "\n".join(part.text for part in items[-1].content if part.text).strip() or None


def _responses_delegation_config(delegation: ResponsesDelegation) -> dict[str, Any]:
    """Build ``delegation.responses`` from the nested Responses settings.

    Mirrors how ``OpenAIResponsesLLMService`` builds a request from the same
    settings, minus what the Live API owns for a delegated model.
    """
    settings = delegation.settings

    def is_set(value: Any) -> bool:
        return is_given(value) and value is not None and not isinstance(value, OpenAINotGiven)

    config: dict[str, Any] = {"model": settings.model}
    if is_set(settings.system_instruction):
        config["instructions"] = settings.system_instruction
    if isinstance(settings.max_completion_tokens, int):
        config["max_output_tokens"] = settings.max_completion_tokens
    if isinstance(settings.reasoning, OpenAIResponsesReasoningConfig):
        config["reasoning"] = settings.reasoning.model_dump(exclude_none=True)
    if delegation.service_tier is not None:
        config["service_tier"] = delegation.service_tier

    unsupported = [
        name
        for name in (
            "temperature",
            "top_p",
            "frequency_penalty",
            "presence_penalty",
            "seed",
            "top_k",
            "max_tokens",
            "user_turn_completion_config",
        )
        if is_set(getattr(settings, name))
    ]
    if is_set(settings.filter_incomplete_user_turns) and settings.filter_incomplete_user_turns:
        unsupported.append("filter_incomplete_user_turns")
    if unsupported:
        logger.warning(
            f"Dropping Responses settings the OpenAI Live API doesn't accept for a delegated "
            f"model: {unsupported}"
        )

    config.update(settings.extra)
    return config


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
