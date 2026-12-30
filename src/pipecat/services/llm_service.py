#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Base classes for Large Language Model services with function calling support."""

from __future__ import annotations

import asyncio
import json
import uuid
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import (
    TYPE_CHECKING,
    Any,
    Generic,
    Literal,
    Protocol,
    cast,
)

from loguru import logger
from typing_extensions import TypeVar
from websockets.exceptions import ConnectionClosed
from websockets.protocol import State

from pipecat.adapters.llm.base_llm_adapter import BaseLLMAdapter
from pipecat.adapters.llm.schemas.direct_function import DirectFunction, DirectFunctionWrapper
from pipecat.adapters.llm.schemas.tools_schema import ToolsSchema
from pipecat.expressive.expression import ExpressionCapabilities
from pipecat.expressive.instructions import (
    expression_instructions,
    expression_policy_warning,
)
from pipecat.expressive.perception import PerceptionCapabilities
from pipecat.expressive.policy import ExpressionPolicy
from pipecat.frames.frames import (
    BackgroundWorkFinishedFrame,
    BackgroundWorkStartedFrame,
    CancelFrame,
    ClientFunctionCallResultFrame,
    EndFrame,
    ErrorFrame,
    ExpressionMetadataFrame,
    Frame,
    FunctionCallCancelFrame,
    FunctionCallFromLLM,
    FunctionCallInProgressFrame,
    FunctionCallResultFrame,
    FunctionCallResultProperties,
    FunctionCallsStartedFrame,
    InterruptionFrame,
    LLMCancelFunctionCallsFrame,
    LLMConfigureOutputFrame,
    LLMContextFrame,
    LLMContextSummaryRequestFrame,
    LLMContextSummaryResultFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMServiceMetadataFrame,
    LLMTextFrame,
    LLMUpdateSettingsFrame,
    PerceptionMetadataFrame,
    ServiceMetadataFrame,
    StartFrame,
    TTSMetadataFrame,
    UserTurnResponseCancelFrame,
)
from pipecat.processors.aggregators.llm_context import (
    NOT_GIVEN,
    LLMContext,
    LLMSpecificMessage,
    is_given,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessorSetup
from pipecat.services.ai_service import AIService
from pipecat.services.async_tool_llm_extension import AsyncToolLLMExtension
from pipecat.services.base_llm_extension import BaseLLMExtension, LLMExtensionTool
from pipecat.services.settings import LLMSettings
from pipecat.services.websocket_service import WebsocketService
from pipecat.turns.speculation_gate import SpeculationGate
from pipecat.turns.user_stop.llm_turn_completion.llm_extension import LLMTurnCompletionLLMExtension
from pipecat.turns.user_turn_completion import UserTurnCompletionConfig
from pipecat.utils.context.llm_context_summarization import (
    DEFAULT_SUMMARIZATION_TIMEOUT,
    LLMContextSummarizationUtil,
)
from pipecat.utils.deprecation import deprecated, warn_deprecated
from pipecat.utils.errors import ErrorCategory
from pipecat.utils.file_resolver import FileResolver
from pipecat.utils.log_config import _get_llm_context_log_mode, _LLMContextLogMode
from pipecat.utils.text.speakers import speaker_instructions
from pipecat.utils.types import assert_given

if TYPE_CHECKING:
    from pipecat.pipeline.worker import PipelineWorker
    from pipecat.workers.runner import WorkerRunner


# Type alias for a callable that handles LLM function calls.
FunctionCallHandler = Callable[["FunctionCallParams"], Awaitable[None]]

# Type alias for a callable that settles a client function call with the
# client's answer (see `LLMService.register_client_function`).
ClientFunctionResultHandler = Callable[["FunctionCallParams", Any], Awaitable[None]]


# The two roles a service can fill in an
# `~pipecat.pipeline.llm_with_backend.LLMWithBackend`: the conversational
# frontend, or the LLM inside the backend worker.
LLMWithBackendRole = Literal["frontend", "backend"]


# Type alias for a callback function that handles the result of an LLM function call.
class FunctionCallResultCallback(Protocol):
    """Protocol for function call result callbacks.

    Used for both final results and intermediate updates. Pass
    ``properties=FunctionCallResultProperties(is_final=False)`` to send an
    intermediate update (only valid for async function calls registered with
    ``cancel_on_interruption=False``).
    """

    async def __call__(
        self, result: Any, *, properties: FunctionCallResultProperties | None = None
    ) -> None:
        """Call the result callback.

        Args:
            result: The result of the function call, or an intermediate update.
            properties: Optional properties. Set ``is_final=False`` to send an
                intermediate update instead of the final result.
        """
        ...


@dataclass
class FunctionCallParams:
    """Parameters for a function call.

    Parameters:
        function_name: The name of the function being called.
        tool_call_id: A unique identifier for the function call.
        arguments: The arguments for the function.
        llm: The LLMService instance being used.
        pipeline_worker: The worker running the pipeline this call was made
            from. Carries worker-scoped state, most notably
            ``pipeline_worker.app_resources``.
        context: The LLM context.
        result_callback: Callback to deliver the result of the function call.
            For async function calls (``cancel_on_interruption=False``), call
            it with ``properties=FunctionCallResultProperties(is_final=False)``
            to push intermediate updates before the final result. A handler
            that is cancelled (by an interruption, a timeout, or the LLM) can
            catch its ``asyncio.CancelledError`` and call it before re-raising
            to report how far it got, such as whether its request had already
            been sent; the report settles the cancelled call in place of a
            notice that its outcome is unknown. A handler still unwinding
            ``LLMService.FUNCTION_CALL_CANCEL_TIMEOUT_SECS`` (1 second) after
            the cancellation is cancelled again and the call settled without
            its report, and a report it makes later is rejected, so the
            report should say what the handler already knows rather than
            await a slow lookup.
        app_resources: The application-defined resources passed to
            ``PipelineWorker(..., app_resources=...)``. Same object — passed by
            reference, not a copy. Use it to share DB handles, clients, state,
            feature flags, etc. across all of a session's tool handlers.
        worker_runner: The runner hosting ``pipeline_worker``. Use it to reach
            another worker on the runner by name, e.g.
            ``params.worker_runner.get_worker("ui-jobs")``. Always set for a
            call made from a running pipeline; None only when these params
            were built by hand.
    """

    function_name: str
    tool_call_id: str
    arguments: Mapping[str, Any]
    # `LLMService[Any]` so any concrete subclass (regardless of how — or
    # whether — it parameterizes the adapter type) can be assigned here.
    # Plain `LLMService` would invoke the TypeVar default and pyright would
    # treat it invariantly, rejecting `LLMService[XAdapter]` at the call
    # sites that build FunctionCallParams.
    llm: LLMService[Any]
    pipeline_worker: PipelineWorker
    context: LLMContext
    result_callback: FunctionCallResultCallback
    app_resources: Any = None
    worker_runner: WorkerRunner | None = None

    @property
    @deprecated(
        "`FunctionCallParams.tool_resources` is deprecated since 1.2.0 and will be removed in "
        "2.0.0. Use `app_resources` instead."
    )
    def tool_resources(self) -> Any:
        """Deprecated alias for :attr:`app_resources`.

        .. deprecated:: 1.2.0
            Use :attr:`app_resources` instead. ``tool_resources``.
            Will be removed in 2.0.0.
        """
        return self.app_resources


@dataclass
class FunctionCallRegistryItem:
    """Internal record of a registered function-call handler.

    Created by the service when a function is registered — directly via
    ``register_function`` / ``register_direct_function``, or automatically from a
    direct function advertised in an ``LLMContext`` / ``LLMSetToolsFrame``.
    Application code doesn't construct these.

    Parameters:
        function_name: The name of the function (None for catch-all handler).
        handler: The handler for processing function call parameters.
        cancel_on_interruption: Whether to cancel the call on interruption.
            When ``False`` the call is treated as asynchronous: the LLM
            continues the conversation immediately without waiting for the
            result, and the result is injected later via a developer message.
        timeout_secs: Optional per-tool timeout in seconds. Overrides the global
            ``function_call_timeout_secs`` for this specific function. A call
            that runs past it is cancelled.
        cancellable_by_llm: Whether the LLM may cancel this call while it runs. Only
            meaningful on an async call (``cancel_on_interruption=False``), since
            a synchronous one holds the LLM until it returns.
        auto_registered: True only for a direct function that was auto-registered
            from an advertised tool set (listed in an ``LLMContext`` or
            ``LLMSetToolsFrame``). False for every explicitly registered handler —
            direct or non-direct — and for the catch-all and built-in handlers.
        client_function: Whether the client executes the function (registered
            with ``register_client_function``).
    """

    function_name: str | None
    handler: FunctionCallHandler | DirectFunctionWrapper
    cancel_on_interruption: bool
    timeout_secs: float | None = None
    cancellable_by_llm: bool = False
    auto_registered: bool = False
    client_function: bool = False


@dataclass
class FunctionCallRunnerItem:
    """Internal function call entry for the function call runner.

    The runner executes function calls in order.

    Parameters:
        registry_item: The registry item containing handler information.
        function_name: The name of the function.
        tool_call_id: A unique identifier for the function call.
        arguments: The arguments for the function.
        context: The LLM context.
        run_llm: Optional flag to control LLM execution after function call.
        group_id: Shared identifier for all function calls from the same LLM
            response batch. Used to trigger the LLM exactly once when the last
            call in the group completes.
        settled: Whether the call has already reached a terminal state — a
            final result, a timeout, or a cancellation. Results reported after
            that are rejected, since the rest of the pipeline has stopped
            tracking the call.
        cancelling: Whether the call has been settled as cancelled but the
            cancellation hasn't been broadcast yet. A final result the handler
            reports in that window is kept in ``cancelled_result``.
        cancelled_result: What the handler reported while being cancelled,
            carried by the ``FunctionCallCancelFrame`` that settles the call.
        in_progress_sent: Whether the call's in-progress frame has been
            broadcast. A call cancelled before then has it broadcast ahead of
            the cancel, so the aggregator always has a call to settle.
        result_delivered: Whether the handler has reported its final result.
            Such a call is over for the pipeline and is no longer cancelled,
            even while its handler is still running.
    """

    registry_item: FunctionCallRegistryItem
    function_name: str
    tool_call_id: str
    arguments: Mapping[str, Any]
    context: LLMContext
    run_llm: bool | None = None
    group_id: str | None = None
    settled: bool = False
    cancelling: bool = False
    cancelled_result: Any = None
    in_progress_sent: bool = False
    result_delivered: bool = False


# `default=BaseLLMAdapter` (PEP 696) so that unparameterized subclasses
# (e.g. third-party `class MyService(LLMService):` with no bracket) get
# `TAdapter = BaseLLMAdapter` instead of `Unknown` at type-check time —
# matching the pre-generic behavior of `get_llm_adapter()`.
TAdapter = TypeVar("TAdapter", bound=BaseLLMAdapter, default=BaseLLMAdapter)
TExtension = TypeVar("TExtension", bound=BaseLLMExtension)


class LLMService(AIService, Generic[TAdapter]):
    """Base class for all LLM services.

    Handles function calling registration and execution with support for both
    parallel and sequential execution modes. Provides event handlers for
    completion timeouts and function call lifecycle events.

    LLM extensions (:class:`~pipecat.services.base_llm_extension.BaseLLMExtension`)
    are pluggable features or behaviors of the service. An application
    attaches its own with ``extensions=``, a component that has the service
    in hand with :meth:`add_extension`, and a settings update with
    ``extensions`` in its delta. Each can add to the system instruction,
    watch the frames the service processes, filter what the service pushes,
    and push frames of its own.

    The service supports the following event handlers:

    - on_completion_timeout: Called when an LLM completion timeout occurs
    - on_function_calls_started: Called when function calls are received and
      execution is about to start. Built-in tools (e.g. a ``cancel_<name>`` tool)
      are excluded from this event.
    - on_function_calls_cancelled: Called after one or more async tool calls are
      cancelled.

    Example::

        @task.event_handler("on_completion_timeout")
        async def on_completion_timeout(service):
            logger.warning("LLM completion timed out")

        @task.event_handler("on_function_calls_started")
        async def on_function_calls_started(service, function_calls: List[FunctionCallFromLLM]):
            logger.info(f"Starting {len(function_calls)} function calls")

        @task.event_handler("on_function_calls_cancelled")
        async def on_function_calls_cancelled(service, function_calls: List[FunctionCallFromLLM]):
            logger.info(f"Cancelled {len(function_calls)} function calls")
    """

    _settings: LLMSettings
    _adapter: TAdapter

    # Subclasses should set this to a more specific adapter when necessary.
    # ``None`` selects OpenAILLMAdapter, which aligns with most LLM
    # implementations; it is resolved at construction rather than named here so
    # that importing an LLM service doesn't pull in the OpenAI SDK.
    adapter_class: type[BaseLLMAdapter] | None = None

    # Returned to the LLM as the tool result when an unavailable function is
    # called. Deliberately neutral about future availability so the LLM can
    # pick the function up again if it returns (e.g. via the
    # ``add_tool_change_messages`` activation message, or silently on a
    # later inference). ``{function_name}`` is substituted at runtime.
    MISSING_FUNCTION_CALL_MESSAGE_TEMPLATE = (
        "The function `{function_name}` is not currently available."
    )

    # Returned to the LLM as the tool result when a handler raises. It names the
    # function as the thing that failed. The exception itself is deliberately
    # left out.
    FUNCTION_CALL_ERROR_MESSAGE_TEMPLATE = (
        "The function `{function_name}` failed and returned no result."
    )

    # How long a cancelled function call's handler has to finish unwinding. A
    # report it makes in that time settles the call. A handler still unwinding
    # after it is cancelled again, and the call is settled without its report.
    # A longer wait would hold up the interruption or timeout that cancelled
    # the call.
    FUNCTION_CALL_CANCEL_TIMEOUT_SECS: float = 1.0

    supports_response_schema: bool = False
    """Whether the provider can enforce a response schema in ``run_inference()``.

    Services whose provider can set this to ``True``. When only some of its
    models can, they also override :meth:`model_supports_response_schema`.
    """

    def __init__(
        self,
        run_in_parallel: bool = True,
        group_parallel_tools: bool = True,
        function_call_timeout_secs: float | None = None,
        enable_async_tool_cancellation: bool = False,
        settings: LLMSettings | None = None,
        file_resolver: FileResolver | None = None,
        **kwargs,
    ):
        """Initialize the LLM service.

        Args:
            run_in_parallel: Whether the function calls of one LLM response run
                at the same time (True) or one after another (False). Defaults to
                True.
            group_parallel_tools: Whether the function calls of one LLM response
                are grouped, so inference runs once, after every call in the
                group has completed. This applies whether the calls run at the
                same time or one after another (see ``run_in_parallel``). When
                False, each function call result runs inference as it arrives.
                Defaults to True.
            function_call_timeout_secs: Optional timeout in seconds for function calls.
                A call that runs past it is cancelled: its handler is thrown an
                ``asyncio.CancelledError``, the call is settled as cancelled, and
                inference runs so the LLM can report that it didn't complete.
            enable_async_tool_cancellation: When True, treats every async function
                (``cancel_on_interruption=False``) as cancellable by the LLM.
                Defaults to False.

                .. deprecated:: 1.8.0
                    Use ``cancellable_by_llm=True`` on the tools that should be
                    cancellable instead. Will be removed in 2.0.0. Whether a tool
                    runs long enough to be stopped at all, and whether the model
                    can be trusted to decide its result is unwanted, are per-tool
                    questions rather than ones answered for every tool at once.
            settings: The runtime-updatable settings for the LLM service.
            file_resolver: Resolves file URLs in the context that this provider
                can't fetch itself (see
                :class:`~pipecat.utils.file_resolver.FileResolver`). Pass one
                configured with a ``file_storage`` to resolve uploaded-file
                URLs (``FileResolver(file_storage=runner_args.file_storage)``
                when a runner hosts the bot), and share one instance across
                services that may consume the same files (e.g. services
                switched between mid-session) so downloads are reused.
                Defaults to a resolver that
                handles ``data:`` and ``http(s)`` URLs only.
            **kwargs: Additional arguments passed to the parent AIService.

        Raises:
            InvalidEnvVarValueError: If ``PIPECAT_LOG_LLM_CONTEXT`` is set to an
                unknown mode.
        """
        super().__init__(
            settings=settings
            # Here in case subclass doesn't implement more specific settings
            # (which hopefully should be rare)
            or LLMSettings(),
            **kwargs,
        )
        # Filled in here rather than in every service's default settings, since
        # only the services with thinking defaults read it.
        if not is_given(self._settings.use_provider_thinking_default):
            self._settings.use_provider_thinking_default = False
        # Validated here so a bad value stops the bot at startup; otherwise it
        # would surface on the first inference, and only with DEBUG enabled.
        _get_llm_context_log_mode()
        self._run_in_parallel = run_in_parallel
        self._group_parallel_tools = group_parallel_tools
        self._function_call_timeout_secs = function_call_timeout_secs
        self._file_resolver = file_resolver or FileResolver()
        if enable_async_tool_cancellation:
            warn_deprecated(
                "`enable_async_tool_cancellation` is deprecated since 1.8.0 and will be "
                "removed in 2.0.0. Use `cancellable_by_llm=True` on the tools that should be "
                "cancellable instead.",
                stacklevel=3,
            )
        self._enable_async_tool_cancellation: bool = enable_async_tool_cancellation
        self._reports_ttfat: bool | None = None
        self._logged_thinking_default_model: str | None = None
        # Holds a speculative response until its turn is confirmed. Frames are
        # routed through it on the way out, in `push_frame`.
        self._speculation_gate = SpeculationGate(name=f"{self}::SpeculationGate")
        self._warn_turn_completion_settings_are_strategy_owned()
        # The extensions' built-in tools currently advertised, by name.
        self._extension_tool_names: set[str] = set()
        # Those of them whose calls are announced when they start.
        self._announced_extension_tool_names: set[str] = set()
        # The user's base system instruction, without composed addons. Captured
        # here and refreshed when the user changes ``system_instruction`` at
        # runtime; ``_compose_system_instruction`` always rebuilds the effective
        # instruction from this plus any appended / addon instructions.
        base_si = self._settings.system_instruction
        self._base_system_instruction: str | None = base_si if isinstance(base_si, str) else None
        self._appended_system_instructions: list[str] = []
        # The instruction as last composed, so a recomposition that changes
        # nothing (every tool sync recomposes) is not logged again.
        self._composed_system_instruction: str | None = None
        # The speakers the TTS service downstream voices, from its latest
        # TTSMetadataFrame, when it voices several: the LLM is taught to tag
        # each line with its speaker.
        self._tts_speakers: list[str] | None = None
        # With expressive conversation on, the expression the TTS service
        # downstream performs, from its latest TTSMetadataFrame, and the
        # signals perceived of how the user spoke, from the latest
        # PerceptionMetadataFrame, and the pipeline's policy on which tags to
        # offer and when. A tagger after the LLM, announced by an
        # ExpressionMetadataFrame, writes the tags instead, so the LLM
        # is taught none.
        self._expressive = False
        self._tagged_after_llm = False
        self._tts_expression: ExpressionCapabilities | None = None
        self._perception: PerceptionCapabilities | None = None
        self._expression_policy: ExpressionPolicy | None = None
        # The last warning about the policy, so it isn't repeated.
        self._policy_warning: str | None = None
        # `adapter_class` is typed as `type[BaseLLMAdapter]` so subclasses
        # don't need to spell out the generic parameter just to subclass
        # (backward compatibility for 3rd-party providers outside this repo).
        # Cast to TAdapter to keep `_adapter` and `get_llm_adapter()` precisely
        # typed for callers that opt into `LLMService[XAdapter]`.
        self._adapter = cast(TAdapter, self._resolve_adapter_class()())
        # The adapter reads the resolver's caches during every conversion —
        # invocation params and logging alike.
        self._adapter.file_resolver = self._file_resolver
        self._functions: dict[str | None, FunctionCallRegistryItem] = {}
        # Cleanup callables carried by registered tool handlers, awaited at
        # service teardown (see _record_tool_cleanup).
        self._tool_cleanups: list[Callable[[], Awaitable[None]]] = []
        # Names we've already warned about for a redundant manual registration
        # (an explicit register_function call for a tool whose advertised
        # FunctionSchema already carries a handler), so the warning fires once
        # rather than on every context frame.
        self._redundant_registration_warned: set[str] = set()
        # Names explicitly unregistered (via unregister_function /
        # unregister_direct_function) that auto-registration must not re-register
        # while they're still advertised — otherwise a standalone unregister would
        # be undone by the next context frame. Cleared when the name is registered
        # again or stops being advertised (see _sync_registered_tool_handlers).
        self._explicitly_unregistered_function_names: set[str | None] = set()
        self._function_call_tasks: dict[asyncio.Task | None, FunctionCallRunnerItem] = {}
        # Client function calls waiting for the client's answer, by tool call id.
        self._client_function_calls: dict[str, asyncio.Future] = {}
        self._sequential_runner_task: asyncio.Task | None = None
        self._skip_tts: bool | None = None
        self._summary_task: asyncio.Task | None = None
        # Filled in here rather than in every service's default settings.
        if not is_given(self._settings.extensions):
            self._settings.extensions = []
        # The settings hold the extensions; this is them in order, from the
        # one "closest" to the service to the one "farthest" from it.
        self._extensions: list[BaseLLMExtension] = []
        # The latest metadata frame of each kind the service has processed,
        # handed to an extension attached later: a system frame such as a
        # PerceptionMetadataFrame can pass before the settings update that
        # attaches the extension that reads it.
        self._metadata_frames: dict[type[Frame], ServiceMetadataFrame] = {}
        # The settings' initial entries take the path a delta's do: a callable
        # builds an extension, and each attaches in turn.
        initial = assert_given(self._settings.extensions)
        self._settings.extensions = []
        self._sort_extensions()
        # Every service has one: it contributes nothing until an async tool is registered.
        self._attach_extension(AsyncToolLLMExtension())
        for entry in initial:
            self._attach_extension(entry() if callable(entry) else entry)
        # Whether the one-time realtime-service "no turn frames" warning has
        # fired (see _warn_if_realtime_service_emits_no_turn_frames).
        self._warned_realtime_service_no_turn_frames: bool = False

        self._register_event_handler("on_function_calls_started")
        self._register_event_handler("on_function_calls_cancelled")
        self._register_event_handler("on_completion_timeout")

    @classmethod
    def _resolve_adapter_class(cls) -> type[BaseLLMAdapter]:
        """Return the adapter class to instantiate for this service."""
        if cls.adapter_class is not None:
            return cls.adapter_class

        from pipecat.adapters.llm.services.open_ai_adapter import OpenAILLMAdapter

        return OpenAILLMAdapter

    def get_llm_adapter(self) -> TAdapter:
        """Get the LLM adapter instance.

        Returns:
            The adapter instance used for LLM communication.
        """
        return self._adapter

    def create_llm_specific_message(self, message: Any) -> LLMSpecificMessage:
        """Create an LLM-specific message (as opposed to a standard message) for use in an LLMContext.

        Args:
            message: The message content.

        Returns:
            A LLMSpecificMessage instance.
        """
        return self.get_llm_adapter().create_llm_specific_message(message)

    def _log_llm_response(self, context: LLMContext) -> None:
        """Log that the service is generating a response from the given context.

        The context is included unless the LLM context log mode is ``off``.

        Args:
            context: The context sent with the request.
        """
        self._log_llm_event("Generating LLM response", context)

    def _log_llm_conversation_setup(self, context: LLMContext) -> None:
        """Log that a realtime service is seeding its server-side conversation.

        Realtime services upload the context once per session (and again
        after a reset), then send only new items. The context is included
        unless the LLM context log mode is ``off``.

        Args:
            context: The context being uploaded.
        """
        self._log_llm_event("Setting up LLM conversation", context)

    def _log_llm_event(self, event: str, context: LLMContext) -> None:
        # Built only if a sink accepts DEBUG. depth=2 attributes the line to
        # the service that called the _log_* method, so loguru filters by
        # module still apply.
        def render() -> str:
            if _get_llm_context_log_mode() == _LLMContextLogMode.OFF:
                return f"{self}: {event}"
            messages = self.get_llm_adapter().get_messages_for_logging(context)
            return f"{self}: {event} {messages}"

        logger.opt(lazy=True, depth=2).debug("{}", render)

    async def run_inference(
        self,
        context: LLMContext,
        max_tokens: int | None = None,
        system_instruction: str | None = None,
        response_schema: dict[str, Any] | None = None,
    ) -> str | None:
        """Run a one-shot, out-of-band (i.e. out-of-pipeline) inference with the given LLM context.

        Must be implemented by subclasses.

        Args:
            context: The LLM context containing conversation history.
            max_tokens: Optional maximum number of tokens to generate. If provided,
                overrides the service's default max_tokens/max_completion_tokens setting.
            system_instruction: Optional system instruction to use for this inference.
                If provided, overrides any system instruction in the context.
            response_schema: Optional JSON schema the reply must follow. Services
                that can have the provider enforce it return JSON text matching
                the schema. When the service or its current model cannot
                enforce one (see :attr:`supports_response_schema`), the schema
                is ignored with a warning. The schema must satisfy the
                strictest provider in use: every object lists all its
                properties as required and sets ``additionalProperties`` to
                false.

        Returns:
            The LLM's response as a string, or None if no response is generated.
        """
        raise NotImplementedError(f"run_inference() not supported by {self.__class__.__name__}")

    def _check_response_schema(
        self, response_schema: dict[str, Any] | None
    ) -> dict[str, Any] | None:
        """The schema to send, or None with a warning if it cannot be enforced."""
        if response_schema is None:
            return None
        if not self.supports_response_schema:
            logger.warning(f"{self}: response_schema is not supported and is ignored")
            return None
        if not self.model_supports_response_schema(self._settings.model or ""):
            logger.warning(
                f"{self}: response_schema is not supported by model {self._settings.model} "
                "and is ignored"
            )
            return None
        return response_schema

    @staticmethod
    def model_supports_response_schema(model: str) -> bool:
        """Whether a model can enforce a response schema, on a provider that can.

        Args:
            model: The model name.
        """
        return True

    @property
    def reports_ttfat(self) -> bool:
        """Whether this service reports time-to-first-answer-token.

        Speech-to-speech services answer in audio, which has no answer token to
        measure to, so only text-answering services report it. Derived from
        :meth:`service_metadata_frame` and cached, since it is read once per
        streamed token.

        Returns:
            True if this service reports TTFAT.
        """
        if self._reports_ttfat is None:
            self._reports_ttfat = not self.service_metadata_frame().kind.answers_in_audio
        return self._reports_ttfat

    @property
    def accepts_intermediate_function_call_results(self) -> bool:
        """Whether this service delivers a tool's intermediate results to the model.

        An intermediate result is one reported with
        ``FunctionCallResultProperties(is_final=False)`` while the call keeps
        running. A text service passes them on as context messages. A
        speech-to-speech service has to map them onto whatever second channel
        its provider offers, and not all of them have one.

        Returns:
            True if intermediate results reach the model.
        """
        return True

    def llm_with_backend_role_objection(self, role: LLMWithBackendRole) -> str | None:
        """Why this service can't take the given role in an ``LLMWithBackend``, if it can't.

        The composite raises with what this returns, so the objection says what
        to do instead. Services that work in both roles, which is nearly all of
        them, say nothing.

        Args:
            role: The role the service is being asked to take.

        Returns:
            The reason, or None when the service can take the role.
        """
        return None

    def _apply_thinking_default(
        self,
        params: dict[str, Any],
        model: str,
        default: dict[str, dict[str, Any]] | None,
        *,
        can_think: bool,
        provider: str,
        settings_fields: str,
    ):
        """Send a model the thinking default its service lists, and log it once per model.

        Services that send each model its lowest thinking setting call this when
        the request configures no thinking of its own. With
        ``use_provider_thinking_default`` set, the service sends no default. The
        first request for each model logs the setting sent, or that the model
        runs at the provider's default, warning when it has no default.

        Args:
            params: The request params, updated in place. Each field of
                ``default`` is merged into the dict already there, if any.
            model: The model the request is for.
            default: The request fields to send, or None if the service lists no
                default for the model.
            can_think: Whether the model can think, which decides whether a
                model with no default is warned about.
            provider: The provider's name, for the log lines.
            settings_fields: The settings fields that configure thinking, as the
                log lines name them, such as ``"`thinking`"``.
        """
        provider_default = assert_given(self._settings.use_provider_thinking_default)
        if default is not None and not provider_default:
            for field, value in default.items():
                params[field] = {**params.get(field, {}), **value}
        if model == self._logged_thinking_default_model:
            return
        self._logged_thinking_default_model = model
        settings_class = f"{type(self).__name__}.Settings"
        if provider_default:
            if can_think:
                logger.debug(
                    f"{self}: use_provider_thinking_default is set, so {model} runs at {provider}'s "
                    f"default thinking. To change it, set {settings_fields} in {settings_class}."
                )
        elif default is not None:
            setting = ", ".join(f"{field}={value!r}" for field, value in default.items())
            logger.info(
                f"{self}: sending {setting} to {model}, Pipecat's low-latency thinking "
                "default for it. If your bot needs multistep reasoning, set "
                f"{settings_fields} in {settings_class}."
            )
        elif can_think:
            logger.warning(
                f"{self}: Pipecat has no thinking default for {model}, so it runs at "
                f"{provider}'s default, which can think before replying and slow responses. "
                f"For the fastest responses, set {settings_fields} in {settings_class} to the "
                f"lowest setting {model} supports."
            )

    def service_metadata_frame(self) -> LLMServiceMetadataFrame:
        """The metadata frame this LLM service broadcasts at start.

        The base returns a plain frame, for a cascade LLM. Realtime
        (speech-to-speech) subclasses override this to set
        ``kind=LLMServiceKind.REALTIME`` and, when their turns are
        provider-driven, recommend ``ExternalUserTurnStrategies`` via
        ``user_turn_strategies``. A subclass that hears the user's audio
        itself and is otherwise a cascade LLM sets
        ``kind=LLMServiceKind.AUDIO_INPUT``.
        """
        return LLMServiceMetadataFrame(service_name=self.name)

    def _warn_if_realtime_service_emits_no_turn_frames(self, emits_turn_frames: bool) -> None:
        """Warn (once) when a realtime service won't emit its own turn frames.

        Realtime services call this from ``service_metadata_frame()`` at the point
        they determine whether their turns are provider-driven. When they aren't,
        downstream processors that expect ``UserStarted/StoppedSpeakingFrame``
        (e.g. RTVI) may need local VAD/turn detection.
        """
        if emits_turn_frames or self._warned_realtime_service_no_turn_frames:
            return
        self._warned_realtime_service_no_turn_frames = True
        logger.warning(
            f"{self} is not emitting turn frames "
            "(UserStartedSpeakingFrame/UserStoppedSpeakingFrame) — this service "
            "either doesn't support them or isn't configured to emit them. A "
            "couple of things to keep in mind:\n"
            "  - Other processors in the pipeline (e.g. RTVI) may expect "
            "turn frames. You can enable local VAD/turn detection by "
            "setting a vad_analyzer in LLMUserAggregatorParams.\n"
            "  - Be aware that local turns may NOT perfectly align with "
            'the "ground truth" of server-decided turns, so they should '
            "be thought of as APPROXIMATE (unless, of course, you've "
            "also configured local turn detection to *drive* the "
            "realtime service's turns, e.g. by setting "
            "vad=GeminiVADParams(disabled=True))."
        )

    async def start(self, frame: StartFrame):
        """Start the LLM service.

        Args:
            frame: The start frame.
        """
        await super().start(frame)
        if not self._run_in_parallel:
            await self._create_sequential_runner_task()
        # A realtime service can run a tool it was configured with before the
        # first context frame reaches it, so the handlers of its own tools are
        # registered up front. Context frames re-sync them from then on.
        self._sync_registered_tool_handlers(None)

    async def stop(self, frame: EndFrame):
        """Stop the LLM service.

        Args:
            frame: The end frame.
        """
        await super().stop(frame)
        if not self._run_in_parallel:
            await self._cancel_sequential_runner_task()
        await self._cancel_summary_task()

    async def cancel(self, frame: CancelFrame):
        """Cancel the LLM service.

        Args:
            frame: The cancel frame.
        """
        await super().cancel(frame)
        if not self._run_in_parallel:
            await self._cancel_sequential_runner_task()
        await self._cancel_summary_task()

    async def cleanup(self):
        """Release LLM service resources at teardown.

        Besides this service's own tasks, runs any cleanup callables carried by
        registered tool handlers (e.g. closing an MCP client's connection).
        """
        await super().cleanup()
        if not self._run_in_parallel:
            await self._cancel_sequential_runner_task()
        await self._cancel_summary_task()
        await self._cancel_all_function_call_tasks()
        await self._run_tool_cleanups()
        for extension in self._extensions:
            await self._unwire_extension(extension)

    def _warn_turn_completion_settings_are_strategy_owned(self):
        """Warn that the turn-completion settings belong to the user turn strategy.

        Construction is the one place these settings can only have come from
        application code: the strategy configures the service over an
        ``LLMUpdateSettingsFrame`` once the pipeline is running.
        """
        replacements = {
            "filter_incomplete_user_turns": (
                "`user_turn_strategies=FilterIncompleteUserTurnStrategies()`"
            ),
            "user_turn_completion_config": "`FilterIncompleteUserTurnStrategies(config=...)`",
        }
        for name, replacement in replacements.items():
            if not getattr(self._settings, name, None):
                continue
            warn_deprecated(
                f"`{type(self._settings).__name__}.{name}` is deprecated since 1.7.0 and "
                f"will be removed in 2.0.0. Use {replacement} instead. "
                "It has no effect here.",
                stacklevel=4,
            )

    async def setup(self, setup: FrameProcessorSetup):
        """Set up the service.

        Args:
            setup: Configuration object containing setup parameters.
        """
        await super().setup(setup)
        self._expressive = setup.enable_expressive_conversation
        self._expression_policy = setup.expression_policy
        for extension in self._extensions:
            await self._wire_extension(extension)
        # The extensions' tools are advertised, and the instruction composed
        # with them, from the start: a service that connects at setup sends
        # the model everything known at construction.
        self._sync_extension_tools()
        self._compose_system_instruction()

    def add_extension(self, extension: BaseLLMExtension):
        """Attach an LLM extension to the service, before the service is set up.

        For a component that has the service in hand after construction, such
        as a worker that owns it; an application attaches its extensions in
        the service's settings (``settings=...Settings(extensions=[...])``). A
        running service takes an extension over an ``LLMUpdateSettingsFrame``
        with it in the delta.

        Args:
            extension: The extension to attach.

        Raises:
            RuntimeError: If the service is already set up.
        """
        if self._setup:
            raise RuntimeError(
                f"{self} is set up; a running service takes an extension over an "
                "LLMUpdateSettingsFrame"
            )
        self._attach_extension(extension)

    def get_extension(self, extension_type: type[TExtension]) -> TExtension | None:
        """Get the attached extension of a class.

        Args:
            extension_type: The extension's class, exactly: a subclass is an
                extension of its own.

        Returns:
            The extension, or None if none of that class is attached.
        """
        return next((e for e in self._extensions if type(e) is extension_type), None)

    def _attach_extension(self, extension: BaseLLMExtension):
        """Add an extension to the settings, in its place by order, and its instruction to the composition.

        Raises:
            ValueError: If an extension of the same class is attached already.
        """
        extensions = assert_given(self._settings.extensions)
        if extension in extensions:
            return
        if self.get_extension(type(extension)):
            raise ValueError(
                f"{self} already has a {type(extension).__name__}, and holds one extension of "
                "each class. If you need a parameterized extension twice, make a subclass for it."
            )
        extensions.append(extension)
        self._sort_extensions()
        self._compose_system_instruction()

    async def _detach_extension(self, extension: BaseLLMExtension):
        """Remove an extension from the settings, and from the running service."""
        assert_given(self._settings.extensions).remove(extension)
        self._sort_extensions()
        if self._setup:
            await self._unwire_extension(extension)
        self._compose_system_instruction()

    def _sort_extensions(self):
        extensions = cast(list[BaseLLMExtension], assert_given(self._settings.extensions))
        self._extensions = sorted(extensions, key=lambda extension: extension.order)

    async def _wire_extension(self, extension: BaseLLMExtension):
        """Set an extension up and take its frames, as the user turn controller does its strategies.

        Raises:
            ValueError: If another service already holds the extension.
        """
        assert self._setup is not None
        if (other := extension.attached_service) is not None and other is not self:
            raise ValueError(
                f"{extension} belongs to {other} already, and an extension belongs to one "
                "service. A settings update that reaches several services should carry a callable "
                "that builds an extension for each."
            )
        await extension.setup(self._setup)
        extension.add_event_handler("on_push_frame", self._on_extension_push_frame)
        extension.add_event_handler("on_broadcast_frame", self._on_extension_broadcast_frame)
        extension.add_event_handler("on_run_function_calls", self._on_extension_run_function_calls)
        extension.add_event_handler("on_queue_frame", self._on_extension_queue_frame)
        extension.add_event_handler(
            "on_cancel_inference_in_progress", self._on_extension_cancel_inference_in_progress
        )
        for metadata in self._metadata_frames.values():
            await extension.process_frame(metadata, FrameDirection.DOWNSTREAM)

    async def _unwire_extension(self, extension: BaseLLMExtension):
        extension.remove_event_handler("on_push_frame", self._on_extension_push_frame)
        extension.remove_event_handler("on_broadcast_frame", self._on_extension_broadcast_frame)
        extension.remove_event_handler(
            "on_run_function_calls", self._on_extension_run_function_calls
        )
        extension.remove_event_handler("on_queue_frame", self._on_extension_queue_frame)
        extension.remove_event_handler(
            "on_cancel_inference_in_progress", self._on_extension_cancel_inference_in_progress
        )
        await extension.cleanup()

    def _extensions_outside(self, extension: BaseLLMExtension) -> list[BaseLLMExtension]:
        """The extensions "farther" from the service than the given one, "closest" first."""
        return self._extensions[self._extensions.index(extension) + 1 :]

    async def _on_extension_push_frame(
        self,
        extension: BaseLLMExtension,
        frame: Frame,
        direction: FrameDirection = FrameDirection.DOWNSTREAM,
    ):
        await self._push_through_extensions(frame, direction, self._extensions_outside(extension))

    async def _on_extension_broadcast_frame(
        self, extension: BaseLLMExtension, frame_cls: type[Frame], **kwargs
    ):
        downstream_frame = frame_cls(**kwargs)
        upstream_frame = frame_cls(**kwargs)
        downstream_frame.broadcast_sibling_id = upstream_frame.id
        upstream_frame.broadcast_sibling_id = downstream_frame.id
        outside = self._extensions_outside(extension)
        await self._push_through_extensions(downstream_frame, FrameDirection.DOWNSTREAM, outside)
        await self._push_through_extensions(upstream_frame, FrameDirection.UPSTREAM, outside)

    async def _on_extension_run_function_calls(
        self, extension: BaseLLMExtension, function_calls: Sequence[FunctionCallFromLLM]
    ):
        await self._run_function_calls_through_extensions(
            function_calls, self._extensions_outside(extension)
        )

    async def _on_extension_queue_frame(
        self,
        extension: BaseLLMExtension,
        frame: Frame,
        direction: FrameDirection = FrameDirection.DOWNSTREAM,
    ):
        await self.queue_frame(frame, direction)

    async def _on_extension_cancel_inference_in_progress(
        self, extension: BaseLLMExtension, context_frame: LLMContextFrame
    ):
        await self._cancel_frame_in_progress(context_frame)

    def _handle_tts_metadata(self, frame: TTSMetadataFrame):
        """Teach the speakers the TTS service voices, and the expression it performs.

        The expression only with expressive conversation on.
        """
        self._tts_speakers = frame.speakers
        if self._expressive:
            self._tts_expression = frame.expression
            self._warn_about_policy()
        self._compose_system_instruction()

    def _warn_about_policy(self):
        """Warn about what the policy asks for that the TTS service can't perform.

        Each warning is given once, until what is left out changes, so a switch
        to a service with the same gap doesn't repeat it.
        """
        if self._tagged_after_llm:
            return
        warning = expression_policy_warning(self._tts_expression, self._expression_policy)
        if warning and warning != self._policy_warning:
            logger.warning(f"{self}: {warning}")
        self._policy_warning = warning

    def set_system_instruction(self, instruction: str | None) -> None:
        """Set the user's prompt on a service whose pipeline isn't running yet.

        For code that is handed an LLM service and configures it before frames
        can reach it. Does the work of an
        :class:`~pipecat.frames.frames.LLMUpdateSettingsFrame` whose delta sets
        ``system_instruction``; once the pipeline runs, use that frame. Text
        from :meth:`append_system_instruction` still composes after the prompt.

        Args:
            instruction: The prompt, in place of the one the service has, or
                None for no prompt.
        """
        # apply_update() also reaches settings that keep their own copy of the
        # prompt, such as a realtime service's session properties.
        self._settings.apply_update(type(self._settings)(system_instruction=instruction))
        self._base_system_instruction = instruction
        self._compose_system_instruction()

    def append_system_instruction(self, instruction: str) -> None:
        """Append durable text to the system instruction, preserving the user's prompt.

        The text is composed onto the end of the system instruction (joined
        with a blank line) and re-applied on every inference, so it survives
        context-message resets (e.g. ``LLMMessagesUpdateFrame(messages=[])``).
        Intended for framework components that own an LLM and need to add
        standard guidance to a user-provided prompt — for example, ``UIWorker``
        appends the UI wire-format guide. Appended instructions compose after
        the user's base prompt and alongside the turn-completion and
        async-tool-cancellation instructions.

        Args:
            instruction: The instruction text to append.
        """
        self._appended_system_instructions.append(instruction)
        self._compose_system_instruction()

    def _compose_system_instruction(self):
        """Rebuild ``system_instruction`` from the base prompt and all active addons.

        Joins the user's base system instruction (the single source of truth,
        captured at construction and refreshed on runtime ``system_instruction``
        updates) with any appended instructions (e.g. the ``UIWorker`` prompt
        guide), the speaker tags, when the TTS service voices several speakers,
        how to read perception and the expression tags the TTS service
        performs (with expressive conversation on), and what each LLM
        extension contributes, in extension order. Safe to call repeatedly — it always
        rebuilds from the base, so it never compounds, and it logs the result
        only when it differs from the previous composition.
        """
        base = self._base_system_instruction
        parts = [base] if base else []
        parts.extend(self._appended_system_instructions)
        if self._tts_speakers:
            parts.append(speaker_instructions(self._tts_speakers))
        expression = expression_instructions(
            None if self._tagged_after_llm else self._tts_expression,
            self._expression_policy,
            perception=self._perception,
        )
        if expression:
            parts.append(expression)
        parts.extend(
            instruction
            for extension in self._extensions
            if (instruction := extension.system_instruction)
        )
        composed = "\n\n".join(p for p in parts if p) or None
        self._settings.system_instruction = composed
        if composed != self._composed_system_instruction:
            self._composed_system_instruction = composed
            logger.debug(f"{self}: System instruction composed: {composed}")

    async def _update_settings(self, delta: LLMSettings) -> dict[str, Any]:
        """Apply a settings delta, attaching the extensions it adds.

        Args:
            delta: An LLM settings delta.

        Returns:
            Dict mapping changed field names to their previous values.
        """
        changed = await super()._update_settings(delta)

        if "system_instruction" in changed:
            # The user replaced the base prompt; re-snapshot it before anything
            # composes, so composition rebuilds the effective instruction from
            # the new value.
            base_si = self._settings.system_instruction
            self._base_system_instruction = base_si if isinstance(base_si, str) else None

        if "extensions" in changed:
            # The extensions the delta built are attached one by one, as the
            # constructor's and add_extension()'s are.
            held = cast(list[BaseLLMExtension], changed["extensions"])
            store = cast(list[BaseLLMExtension], assert_given(self._settings.extensions))
            built = [e for e in store if e not in held]
            self._settings.extensions = list(held)
            for extension in built:
                self._attach_extension(extension)
                if self._setup:
                    await self._wire_extension(extension)

        if "filter_incomplete_user_turns" in changed:
            warn_deprecated(
                "`LLMSettings.filter_incomplete_user_turns` is deprecated since 1.7.0 and will "
                "be removed in 2.0.0. Use `user_turn_strategies=FilterIncompleteUserTurnStrategies()` "
                "instead.",
                stacklevel=2,
            )
            extension = self.get_extension(LLMTurnCompletionLLMExtension)
            if self._settings.filter_incomplete_user_turns and not extension:
                config = self._settings.user_turn_completion_config
                extension = LLMTurnCompletionLLMExtension(config if is_given(config) else None)
                self._attach_extension(extension)
                if self._setup:
                    await self._wire_extension(extension)
            elif not self._settings.filter_incomplete_user_turns and extension:
                await self._detach_extension(extension)

        if "user_turn_completion_config" in changed:
            warn_deprecated(
                "`LLMSettings.user_turn_completion_config` is deprecated since 1.7.0 and will "
                "be removed in 2.0.0. Use `FilterIncompleteUserTurnStrategies(config=...)` "
                "instead.",
                stacklevel=2,
            )
            if extension := self.get_extension(LLMTurnCompletionLLMExtension):
                config = assert_given(self._settings.user_turn_completion_config)
                extension.config = config or UserTurnCompletionConfig()

        # Any of these fields changes the composed instruction; rebuild it.
        if changed.keys() & {
            "extensions",
            "filter_incomplete_user_turns",
            "system_instruction",
            "user_turn_completion_config",
        }:
            self._compose_system_instruction()

        return changed

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        """Process a frame.

        Args:
            frame: The frame to process.
            direction: The direction of frame processing.
        """
        await super().process_frame(frame, direction)

        if isinstance(frame, ServiceMetadataFrame):
            self._metadata_frames[type(frame)] = frame
        # The extensions are layers around the service, and an incoming frame
        # goes through them from the outside in: the one "farthest" from the
        # service processes it first. Each one has then seen the frame before
        # it filters anything produced in reaction to it.
        for extension in reversed(self._extensions):
            await extension.process_frame(frame, direction)

        if isinstance(frame, InterruptionFrame):
            await self._handle_interruptions(frame)
        elif isinstance(frame, UserTurnResponseCancelFrame):
            await self._handle_user_turn_response_cancel(frame)
        elif isinstance(frame, LLMConfigureOutputFrame):
            self._skip_tts = frame.skip_tts
        elif isinstance(frame, LLMUpdateSettingsFrame):
            if frame.service is not None and frame.service is not self:
                await self.push_frame(frame, direction)
            elif frame.delta is not None:
                await self._update_settings(frame.delta)
            elif frame.settings:
                # Backward-compatible path: convert legacy dict to settings object.
                warn_deprecated(
                    "`LLMUpdateSettingsFrame(settings={...})` is deprecated since 0.0.104 and "
                    "will be removed in 2.0.0. Use "
                    "`LLMUpdateSettingsFrame(delta=LLMSettings(...))` instead.",
                    stacklevel=2,
                )
                delta = type(self._settings).from_mapping(frame.settings)
                await self._update_settings(delta)
        elif isinstance(frame, LLMContextSummaryRequestFrame):
            await self._handle_summary_request(frame)
        elif isinstance(frame, ClientFunctionCallResultFrame):
            self._handle_client_function_call_result(frame)
        elif isinstance(frame, LLMCancelFunctionCallsFrame):
            tool_call_ids = set(frame.tool_call_ids)
            await self._cancel_function_call_tasks(
                lambda item: item.tool_call_id in tool_call_ids, reason=frame.reason
            )
        elif isinstance(frame, TTSMetadataFrame):
            self._handle_tts_metadata(frame)
        elif isinstance(frame, PerceptionMetadataFrame) and self._expressive:
            self._perception = frame.perception
            self._compose_system_instruction()
        elif isinstance(frame, ExpressionMetadataFrame) and self._expressive:
            self._tagged_after_llm = True
            self._compose_system_instruction()

        if isinstance(frame, LLMContextFrame):
            # Runs before the subclass starts the completion, so the gate knows
            # what this inference answers before any of its frames arrive.
            self._speculation_gate.begin_speculation(frame.speculation)

            # Sync the registered handlers with the tools advertised in the
            # context: register any newly advertised handler, drop the ones we
            # auto-registered that are no longer advertised. The context carries
            # the current tool set on every inference, so this is the single place
            # tool changes take effect for text LLMs.
            #
            # Realtime (speech-to-speech) services run continuously and don't get a
            # fresh context frame per turn, so they additionally call
            # _sync_registered_tool_handlers on their own LLMSetToolsFrame
            # handling.
            self._sync_registered_tool_handlers(frame.context.tools)

    async def push_frame(self, frame: Frame, direction: FrameDirection = FrameDirection.DOWNSTREAM):
        """Pushes a frame, through the service's extensions.

        Each extension filters the frame in turn, from the one "closest" to
        the service to the one "farthest" from it; what one returns goes on
        through the extensions "farther" from the service than it. Frames go
        out in the order the extensions produce them: each frame an extension
        returns goes through the rest of the chain and out before the next
        one.

        Args:
            frame: The frame to push.
            direction: The direction of frame pushing.
        """
        await self._push_through_extensions(frame, direction, self._extensions)

    async def _push_through_extensions(
        self, frame: Frame, direction: FrameDirection, extensions: list[BaseLLMExtension]
    ):
        """Run a frame through the given extensions and push what comes out.

        The extensions filter it in the order given: the one "closest" to the
        service first.
        """
        if not extensions:
            await self._push_past_extensions(frame, direction)
            return
        first, rest = extensions[0], extensions[1:]
        for filtered in await first.filter_push_frame(frame, direction):
            await self._push_through_extensions(filtered, direction, rest)

    async def _push_past_extensions(self, frame: Frame, direction: FrameDirection):
        """Push a frame out of the service: the last step of every push.

        No extension filters the frame from here. It has already gone through
        any and all extensions that need to filter it.
        """
        if isinstance(frame, (LLMTextFrame, LLMFullResponseStartFrame, LLMFullResponseEndFrame)):
            if self._skip_tts is not None:
                frame.skip_tts = self._skip_tts

        # The speculation gate decides synchronously, so its verdict can't be
        # torn by another task pushing at the same time. Everything it hands
        # back is pushed past it — routing that back through here would
        # re-gate it.
        emitted = self._speculation_gate.process(frame, direction)
        for gated_frame, gated_direction in emitted:
            await super().push_frame(gated_frame, gated_direction)

    async def _push_llm_text(self, text: str):
        """Push text the LLM produced, recording the time to its first token.

        Args:
            text: The text content from the LLM to push.
        """
        # Measured before the extensions filter the text, which can hold it
        # back or drop it entirely — neither says anything about how fast the
        # model answered.
        if self.reports_ttfat:
            await self.stop_ttfat_metrics()

        await self.push_frame(LLMTextFrame(text))

    async def _handle_interruptions(self, _: InterruptionFrame):
        for function_name, entry in self._functions.items():
            if entry.cancel_on_interruption:
                await self._cancel_function_call(function_name)

    async def _handle_user_turn_response_cancel(self, frame: UserTurnResponseCancelFrame):
        """Stop generating a response whose user turn turned out to be unfinished.

        The tokens are wasted either way; stopping keeps us from paying for the
        rest of them. Unlike an interruption this leaves the turn open — the bot
        never spoke, and the user is still mid-turn.
        """
        # Runs before the frame reaches the gate, which is what clears the
        # speculation, so this still sees the one being withdrawn.
        if not self._speculation_gate.is_speculating:
            return

        logger.debug(f"{self}: eager end of turn withdrawn, stopping the speculative inference")
        await self._start_interruption()
        await self.stop_all_metrics()

    async def _handle_summary_request(self, frame: LLMContextSummaryRequestFrame):
        """Handle context summarization request from aggregator.

        Processes a summarization request by generating a compressed summary
        of conversation history. Uses the adapter to format the summary
        according to the provider's requirements. Broadcasts the result back
        to the aggregator for context reconstruction.

        Args:
            frame: The summary request frame containing context and parameters.
        """
        logger.debug(f"{self}: Processing summarization request {frame.request_id}")

        # Create a background task to generate the summary without blocking
        self._summary_task = self.create_task(self._generate_summary_task(frame))

    async def _generate_summary_task(self, frame: LLMContextSummaryRequestFrame):
        """Background task to generate summary without blocking the pipeline.

        Args:
            frame: The summary request frame containing context and parameters.
        """
        summary = ""
        last_index = -1
        error = None

        timeout = frame.summarization_timeout or DEFAULT_SUMMARIZATION_TIMEOUT

        try:
            summary, last_index = await asyncio.wait_for(
                self._generate_summary(frame),
                timeout=timeout,
            )
        except TimeoutError:
            await self.push_error(error_msg=f"Context summarization timed out after {timeout}s")
        except Exception as e:
            error = f"Error generating context summary: {e}"
            await self.push_error(error, exception=e)

        await self.broadcast_frame(
            LLMContextSummaryResultFrame,
            request_id=frame.request_id,
            summary=summary,
            last_summarized_index=last_index,
            error=error,
        )

        self._summary_task = None

    async def _generate_summary(self, frame: LLMContextSummaryRequestFrame) -> tuple[str, int]:
        """Generate a compressed summary of conversation context.

        Uses the message selection logic to identify which messages
        to summarize, formats them as a transcript, and invokes the LLM to
        generate a concise summary. The summary is formatted according to the
        LLM provider's requirements using the adapter.

        Args:
            frame: The summary request frame containing context and configuration.

        Returns:
            Tuple of (formatted summary message, last_summarized_index).

        Raises:
            RuntimeError: If there are no messages to summarize, the service doesn't
                support run_inference(), or the LLM returns an empty summary.

        Note:
            Requires the service to implement run_inference() method for
            synchronous LLM calls.
        """
        # Get messages to summarize using utility method
        result = LLMContextSummarizationUtil.get_messages_to_summarize(
            frame.context, frame.min_messages_to_keep
        )

        if not result.messages:
            logger.debug(f"{self}: No messages to summarize")
            raise RuntimeError("No messages to summarize")

        logger.debug(
            f"{self}: Generating summary for {len(result.messages)} messages "
            f"(index 0 to {result.last_summarized_index}), "
            f"target_context_tokens={frame.target_context_tokens}"
        )

        # Create summary context
        transcript = LLMContextSummarizationUtil.format_messages_for_summary(result.messages)
        summary_context = LLMContext(
            messages=[{"role": "user", "content": f"Conversation history:\n{transcript}"}]
        )

        # Generate summary using run_inference
        # This will be overridden by each LLM service implementation
        try:
            summary_text = await self.run_inference(
                summary_context,
                max_tokens=frame.target_context_tokens,
                system_instruction=frame.summarization_prompt,
            )
        except NotImplementedError:
            raise RuntimeError(
                f"LLM service {self.__class__.__name__} does not implement run_inference"
            )

        if not summary_text:
            raise RuntimeError("LLM returned empty summary")

        summary_text = summary_text.strip()
        logger.info(
            f"{self}: Generated summary of {len(summary_text)} characters "
            f"for {len(result.messages)} messages"
        )

        return summary_text, result.last_summarized_index

    def register_function(
        self,
        function_name: str | None,
        handler: Any,
        *,
        cancel_on_interruption: bool | None = None,
        timeout_secs: float | None = None,
        cancellable_by_llm: bool | None = None,
    ):
        """Register a function handler for LLM function calls.

        Call options resolve with the precedence **explicit argument >
        ``@tool_options`` decorator > default**. ``None`` (the default) means
        "not provided" — the option falls back to the ``@tool_options`` value on
        the handler, then to the documented default.

        Args:
            function_name: The name of the function to handle. Use None to handle
                all function calls with a catch-all handler.
            handler: The function handler. Should accept a single FunctionCallParams
                parameter.
            cancel_on_interruption: Whether to cancel this function call when an
                interruption occurs. When ``False`` the call is treated as
                asynchronous: the LLM continues the conversation immediately
                without waiting for the result, and the result is injected later
                via a developer message. Defaults to ``None`` (fall back to the
                ``@tool_options`` decorator value, then to True). A speech-to-speech
                service takes intermediate results (reported via
                ``FunctionCallResultProperties(is_final=False)``) on whatever
                second channel its provider offers; one that can't says so with
                ``accepts_intermediate_function_call_results`` and drops them
                with a warning.
            timeout_secs: Optional per-tool timeout in seconds, overriding the
                global ``function_call_timeout_secs``. A call that runs past it is
                cancelled: the handler is thrown an ``asyncio.CancelledError``, the
                call is settled as cancelled, and inference runs so the LLM can
                report that it didn't complete. The deadline covers the handler's
                execution as a whole, so reporting an intermediate result neither
                clears it nor restarts it. Defaults to ``None`` (fall back to
                the ``@tool_options`` decorator value, then to the global timeout).
            cancellable_by_llm: Whether the LLM may cancel this call while it runs,
                through the ``cancel_<name>`` tool advertised alongside it. Pair it with
                ``cancel_on_interruption=False``; a synchronous call holds the LLM
                until it returns, so there is no moment at which it could ask for
                the call to stop. Defaults to ``None`` (fall back to the
                ``@tool_options`` decorator value, then to False).
        """
        if function_name in self._extension_tool_names:
            raise ValueError(
                f"'{function_name}' is a reserved built-in tool name and cannot be "
                "registered by user code."
            )
        # Explicitly registering a handler clears any standalone-unregister
        # suppression for its name.
        self._explicitly_unregistered_function_names.discard(function_name)
        # Registering a function with the function_name set to None will run
        # that handler for all functions
        resolved_cancel_on_interruption = self._resolve_tool_option(
            function_name,
            cancel_on_interruption,
            handler,
            "_pipecat_cancel_on_interruption",
            default=True,
        )
        self._functions[function_name] = FunctionCallRegistryItem(
            function_name=function_name,
            handler=handler,
            cancel_on_interruption=resolved_cancel_on_interruption,
            timeout_secs=self._resolve_tool_option(
                function_name, timeout_secs, handler, "_pipecat_timeout_secs", default=None
            ),
            cancellable_by_llm=self._resolve_cancellable_by_llm(
                function_name, cancellable_by_llm, handler, resolved_cancel_on_interruption
            ),
        )
        self._record_tool_cleanup(handler)

    def _record_tool_cleanup(self, handler: Any) -> None:
        """Track cleanup work a registered tool handler asks to run at teardown.

        A handler backed by a resource that outlives the call — an MCP server
        connection, for instance — can carry a zero-argument async callable
        under ``_pipecat_cleanup``. It is awaited when this service is cleaned
        up, the hook the pipeline guarantees to run at teardown, so the resource
        is released without the developer wiring teardown manually. Handlers
        sharing a resource carry the same callable, recorded once.

        Cleanups are kept for the service's lifetime even if their handlers are
        later unregistered: the resource may outlive any one tool's
        advertisement, and cleanups are expected to be idempotent.
        """
        cleanup = getattr(handler, "_pipecat_cleanup", None)
        if cleanup is None or cleanup in self._tool_cleanups:
            return
        self._tool_cleanups.append(cleanup)

    async def _run_tool_cleanups(self) -> None:
        """Run recorded tool cleanups; errors are logged, not raised."""
        cleanups, self._tool_cleanups = self._tool_cleanups, []
        for cleanup in cleanups:
            try:
                await cleanup()
            except Exception as e:
                logger.error(f"{self} error running tool cleanup {cleanup}: {e}")

    def register_client_function(
        self,
        function_name: str | None,
        *,
        result_handler: ClientFunctionResultHandler | None = None,
        run_llm: bool | None = None,
        cancel_on_interruption: bool | None = None,
        timeout_secs: float | None = None,
    ):
        """Register a function that the client executes.

        Use this when the state a tool acts on lives in the client (a game, a
        native app, a page) rather than somewhere the server can reach. The
        tool is advertised to the LLM the usual way, but instead of running a
        handler here, the service marks the call's
        :class:`~pipecat.frames.frames.FunctionCallInProgressFrame` with
        ``client_function`` and waits for a
        :class:`~pipecat.frames.frames.ClientFunctionCallResultFrame` with the
        same ``tool_call_id``. With RTVI, the client receives the call as
        ``llm-function-call-in-progress`` with its name and arguments, whatever
        ``RTVIObserverParams.function_call_report_level`` says, and answers
        with ``llm-function-call-result``.

        Only calls to functions registered here can be answered by the client;
        a client result for any other call is ignored.

        By default the client's answer becomes the call's result as is. Pass a
        ``result_handler`` to check or transform it first: it receives the
        call's parameters and the client's answer, and settles the call with
        ``params.result_callback``, as a server-side handler would. An
        exception it raises settles the call as failed, like one raised by
        any handler.

        Example::

            async def check_location(params: FunctionCallParams, result: Any):
                if not isinstance(result, dict) or "city" not in result:
                    result = {"error": "The client didn't return a location."}
                await params.result_callback(result)

            llm.register_client_function("get_location", result_handler=check_location)

        A client function behaves like any other registered function: a
        synchronous call holds the LLM until the client answers, interruptions
        and timeouts cancel it, and a result arriving after the call settled is
        ignored.

        Args:
            function_name: The name of the function. Use None for a catch-all
                that sends every function call without its own handler to the
                client.
            result_handler: Settles the call with the client's answer, in place
                of using the answer as the result. Defaults to ``None``.
            run_llm: Whether to run the LLM after the client's answer settles
                the call, as ``FunctionCallResultProperties.run_llm``. A
                ``result_handler`` sets it in the properties it passes to
                ``params.result_callback`` instead. Defaults to ``None`` (decided
                as for any function call result).
            cancel_on_interruption: Whether an interruption cancels the call.
                Same meaning as in :meth:`register_function`: ``False`` makes
                the call asynchronous. Defaults to ``None`` (True).
            timeout_secs: How long to wait for the client, overriding the
                global ``function_call_timeout_secs``. Defaults to ``None``.

        Raises:
            ValueError: If both ``result_handler`` and ``run_llm`` are given.
        """
        if result_handler is not None and run_llm is not None:
            raise ValueError(
                "register_client_function() takes result_handler or run_llm, not both: a"
                " result_handler sets run_llm in the properties it passes to result_callback."
            )

        async def handler(params: FunctionCallParams):
            # Registered when the call's in-progress frame went out, so an
            # answer arriving before this handler starts isn't lost.
            result = await self._client_function_calls[params.tool_call_id]
            if result_handler is not None:
                await result_handler(params, result)
            elif run_llm is not None:
                await params.result_callback(
                    result, properties=FunctionCallResultProperties(run_llm=run_llm)
                )
            else:
                await params.result_callback(result)

        self.register_function(
            function_name,
            handler,
            cancel_on_interruption=cancel_on_interruption,
            timeout_secs=timeout_secs,
        )
        self._functions[function_name].client_function = True

    def _awaits_client_function_result(self, tool_call_id: str) -> bool:
        """Whether a client function call with this id is waiting for the client's answer."""
        future = self._client_function_calls.get(tool_call_id)
        return future is not None and not future.done()

    def _handle_client_function_call_result(self, frame: ClientFunctionCallResultFrame):
        if not self._awaits_client_function_result(frame.tool_call_id):
            logger.warning(
                f"{self} Ignoring client result for function call [{frame.tool_call_id}]: no"
                " client function call is waiting for it. It may have timed out or been"
                " cancelled, or it isn't registered with register_client_function()."
            )
            return
        self._client_function_calls[frame.tool_call_id].set_result(frame.result)

    @deprecated(
        "`LLMService.register_direct_function` is deprecated since 1.4.0 and will be removed in "
        "2.0.0. Use `LLMContext(tools=[...])` instead."
    )
    def register_direct_function(
        self,
        handler: DirectFunction,
        *,
        cancel_on_interruption: bool | None = None,
        timeout_secs: float | None = None,
    ):
        """Register a direct function handler for LLM function calls.

        .. deprecated:: 1.4.0
            Direct functions are now registered automatically. List them in
            ``LLMContext(tools=[...])`` for tools available at session start, or
            push an :class:`LLMSetToolsFrame` to change tools mid-session.
            Will be removed in 2.0.0.

        Direct functions have their metadata automatically extracted from their
        signature and docstring, eliminating the need for accompanying
        configurations (as FunctionSchemas or in provider-specific formats).

        Call options resolve with the precedence **explicit argument >
        ``@tool_options`` decorator > default**. ``None`` (the default) means
        "not provided" — the option falls back to the decorator value, then the
        documented default.

        Args:
            handler: The direct function to register. Must follow DirectFunction protocol.
            cancel_on_interruption: Whether to cancel this function call when an
                interruption occurs. When ``False`` the call is treated as
                asynchronous: the LLM continues the conversation immediately
                without waiting for the result, and the result is injected later
                via a developer message. Defaults to ``None`` (fall back to the
                ``@tool_options`` decorator value, then to True). A speech-to-speech
                service takes intermediate results (reported via
                ``FunctionCallResultProperties(is_final=False)``) on whatever
                second channel its provider offers; one that can't says so with
                ``accepts_intermediate_function_call_results`` and drops them
                with a warning.
            timeout_secs: Optional per-tool timeout in seconds, overriding the
                global ``function_call_timeout_secs``. A call that runs past it is
                cancelled: the handler is thrown an ``asyncio.CancelledError``, the
                call is settled as cancelled, and inference runs so the LLM can
                report that it didn't complete. The deadline covers the handler's
                execution as a whole, so reporting an intermediate result neither
                clears it nor restarts it. Defaults to ``None`` (fall back to
                the ``@tool_options`` decorator value, then to the global timeout).
        """
        self._register_direct_function(
            handler,
            cancel_on_interruption=cancel_on_interruption,
            timeout_secs=timeout_secs,
        )

    def _register_direct_function(
        self,
        handler: DirectFunction,
        *,
        cancel_on_interruption: bool | None = None,
        timeout_secs: float | None = None,
        cancellable_by_llm: bool | None = None,
    ):
        """Register a direct function handler.

        Shared core behind automatic registration (from an ``LLMContext`` or
        ``LLMSetToolsFrame``). Call options resolve by precedence:
        explicit argument > ``@tool_options`` decorator > default.

        Args:
            handler: The direct function to register.
            cancel_on_interruption: Explicit override, or ``None`` to use the
                decorator value (then the True default).
            timeout_secs: Explicit override, or ``None`` to use the decorator
                value (then the None default, i.e. the global timeout).
            cancellable_by_llm: Explicit override, or ``None`` to use the decorator
                value (then the False default).
        """
        wrapper = DirectFunctionWrapper(handler)
        if wrapper.name in self._extension_tool_names:
            raise ValueError(
                f"'{wrapper.name}' is a reserved built-in tool name and cannot be "
                "registered by user code."
            )
        cancel_on_interruption = cast(
            bool,
            self._resolve_tool_option(
                wrapper.name,
                cancel_on_interruption,
                handler,
                "_pipecat_cancel_on_interruption",
                default=True,
            ),
        )
        timeout_secs = self._resolve_tool_option(
            wrapper.name,
            timeout_secs,
            handler,
            "_pipecat_timeout_secs",
            default=None,
        )
        # Explicitly registering a handler clears any standalone-unregister
        # suppression for its name. (Auto-registration skips suppressed names
        # before reaching this method, so this only fires for explicit calls.)
        self._explicitly_unregistered_function_names.discard(wrapper.name)
        # The new entry defaults to auto_registered=False, so a handler registered
        # through this method is treated as explicit and is never auto-pruned.
        self._functions[wrapper.name] = FunctionCallRegistryItem(
            function_name=wrapper.name,
            handler=wrapper,
            cancel_on_interruption=cancel_on_interruption,
            timeout_secs=timeout_secs,
            cancellable_by_llm=self._resolve_cancellable_by_llm(
                wrapper.name, cancellable_by_llm, handler, cancel_on_interruption
            ),
        )

    def _resolve_cancellable_by_llm(
        self,
        function_name: str | None,
        explicit: bool | None,
        handler: Any,
        cancel_on_interruption: bool,
    ) -> bool:
        """Resolve whether the LLM may cancel a tool's calls.

        Args:
            function_name: The tool's name, for the warning below.
            explicit: The value passed to the register call, or None if omitted.
            handler: The handler, which may carry a ``@tool_options`` value.
            cancel_on_interruption: The tool's interruption behaviour, already
                resolved by the caller — resolving it again here would read past
                whatever the caller was told explicitly.

        Returns:
            Whether the LLM may cancel this tool's calls.
        """
        resolved = self._resolve_tool_option(
            function_name, explicit, handler, "_pipecat_cancellable_by_llm", default=False
        )
        if not resolved and not (
            self._enable_async_tool_cancellation and not cancel_on_interruption
        ):
            return False
        if cancel_on_interruption:
            # A synchronous call holds the LLM until it returns, so it is never
            # running at a moment the LLM could ask to cancel it.
            logger.warning(
                f"{self}: '{function_name}' sets cancellable_by_llm=True with "
                "cancel_on_interruption=True. The LLM cannot cancel a synchronous "
                "call; pair it with cancel_on_interruption=False."
            )
            return False
        return True

    def _resolve_tool_option(
        self, function_name: str | None, explicit: Any, handler: Any, attr: str, *, default: Any
    ) -> Any:
        """Resolve a tool call option by precedence: explicit > decorator > default.

        An explicit ``None`` is treated as "not provided" and falls back to the
        decorator value, then the default — so ``None`` can't be passed to force a
        default past a decorator value (an intentionally unsupported niche; set
        ``function_call_timeout_secs`` on the service for that).

        Args:
            function_name: The tool's name, for logging.
            explicit: The value passed to ``register_direct_function``, or ``None``
                if the caller omitted it.
            handler: The direct function, which may carry decorator-set options.
            attr: The decorator attribute to read (e.g. ``_pipecat_timeout_secs``).
            default: The value to use when neither an explicit argument nor a
                decorator value is present.

        Returns:
            The resolved option value.
        """
        decorated = getattr(handler, attr, None)
        if explicit is not None:
            if decorated is not None and decorated != explicit:
                logger.debug(
                    f"{self}: '{function_name}' registered with explicit "
                    f"{attr.removeprefix('_pipecat_')}={explicit!r}, overriding the "
                    f"decorator value {decorated!r}."
                )
            return explicit
        return decorated if decorated is not None else default

    def _advertised_handler_changed(self, item: FunctionCallRegistryItem, new_handler: Any) -> bool:
        """Whether an advertised handler differs from the one already registered.

        Normalizes a ``DirectFunctionWrapper`` to its underlying ``.function`` on
        both sides, then compares by identity. Flows reuses one closure per node
        across repeated context frames (no change) but builds a fresh closure on
        transition (a real change), so identity is the right test.

        Args:
            item: The currently registered entry.
            new_handler: The advertised handler — a raw callable or a
                ``DirectFunctionWrapper``.

        Returns:
            True if ``new_handler`` is a different callable than ``item`` holds.
        """
        current = (
            item.handler.function
            if isinstance(item.handler, DirectFunctionWrapper)
            else item.handler
        )
        new = (
            new_handler.function if isinstance(new_handler, DirectFunctionWrapper) else new_handler
        )
        return current is not new

    def _register_advertised_tool_handlers(self, tools: Any) -> None:
        """Register handlers for any tools in the given set that carry one.

        A tool carries a handler when it's advertised as a direct function or as
        a ``FunctionSchema`` with a ``handler`` set; either way the handler is
        registered automatically, so no ``register_function`` call is needed. A
        ``FunctionSchema`` without a handler is advertise-only and registers
        nothing.

        Accepts whatever ``LLMContext`` accepts for tools — a ``ToolsSchema``, a
        plain list of direct functions / ``FunctionSchema`` objects, or
        ``NOT_GIVEN`` — normalizing as needed.

        Explicit ``register_function`` registrations are always left untouched,
        so explicit registration wins. An auto-registered entry (from a previous
        advertised set) is rebound when the new set carries a *different* handler
        for the same name — so a re-declared per-node handler takes effect — and
        left untouched when the handler is unchanged, so repeated frames don't
        churn.

        Args:
            tools: The tools to scan for handlers.
        """
        # A context's ``tools`` may be ``None`` (rather than ``NOT_GIVEN``) — e.g.
        # from realtime services or stand-in contexts in tests. is_given(None) is
        # True and the normalizer rejects None, so guard it explicitly.
        if tools is None:
            return
        normalized = LLMContext._normalize_and_validate_tools(tools)
        if not is_given(normalized):
            return

        # Register direct functions.
        for wrapper in normalized.direct_functions:
            existing = self._functions.get(wrapper.name)
            if existing is not None:
                # An auto-registered entry whose advertised handler changed is
                # rebound to the new handler. Explicit registrations and unchanged
                # handlers are left untouched, so explicit wins and repeated frames
                # don't churn.
                if existing.auto_registered and self._advertised_handler_changed(
                    existing, wrapper.function
                ):
                    self._register_direct_function(wrapper.function)
                    self._functions[wrapper.name].auto_registered = True
                    logger.debug(
                        f"{self}: rebound advertised direct function '{wrapper.name}' "
                        "to its new handler"
                    )
                continue
            if wrapper.name in self._explicitly_unregistered_function_names:
                # Explicitly unregistered while still advertised — leave it gone so
                # calls hit the missing-handler recovery path.
                continue
            self._register_direct_function(wrapper.function)
            # Mark the entry as advertised-tool-set-managed so it can be pruned on a
            # later sync that stops advertising it. Explicit registrations are
            # handled above and keep their default auto_registered=False, so they
            # are never pruned.
            self._functions[wrapper.name].auto_registered = True
            logger.debug(
                f"{self}: auto-registered handler for advertised direct function '{wrapper.name}'"
            )

        # Register the handlers that FunctionSchemas carry. A schema handler
        # registers like any classic handler — register_function reads its
        # @tool_options off the handler — only marked auto_registered so it's
        # pruned when no longer advertised.
        for schema in normalized.standard_tools:
            if schema.handler is None:
                continue
            existing = self._functions.get(schema.name)
            if existing is not None:
                # Rebind an auto-registered entry whose advertised handler changed;
                # otherwise leave it (explicit wins, unchanged handlers don't churn)
                # and warn if a manual registration shadows a handler-carrying schema.
                if existing.auto_registered and self._advertised_handler_changed(
                    existing, schema.handler
                ):
                    self.register_function(schema.name, schema.handler)
                    self._functions[schema.name].auto_registered = True
                    logger.debug(
                        f"{self}: rebound advertised FunctionSchema '{schema.name}' "
                        "to its new handler"
                    )
                else:
                    self._warn_if_redundant_manual_registration(schema.name)
                continue
            if schema.name in self._explicitly_unregistered_function_names:
                continue
            self.register_function(schema.name, schema.handler)
            self._functions[schema.name].auto_registered = True
            logger.debug(
                f"{self}: auto-registered handler for advertised FunctionSchema '{schema.name}'"
            )

    def _warn_if_redundant_manual_registration(self, function_name: str) -> None:
        """Warn that a manual registration is unnecessary, once per function.

        Fires when a tool is registered explicitly via ``register_function`` yet
        its advertised ``FunctionSchema`` already carries a handler — the schema
        alone would register it. An auto-registered entry (e.g. from a same-named
        direct function) is not a manual registration and is left silent.

        Args:
            function_name: The name shared by the manual registration and the
                handler-carrying schema. Must already be registered.
        """
        if self._functions[function_name].auto_registered:
            return
        if function_name in self._redundant_registration_warned:
            return
        self._redundant_registration_warned.add(function_name)
        logger.warning(
            f"{self}: '{function_name}' is registered with register_function() but its "
            "advertised FunctionSchema already carries a handler. The manual registration "
            "step is unnecessary when the handler is on the FunctionSchema."
        )

    def _service_tools(self) -> ToolsSchema | list[Any] | None:
        """Return the service's own configured tools, if any.

        Used by the auto-registration mechanism. Tools normally reach a service
        through the ``LLMContext`` on each inference. Some services (the realtime
        services) also accept tools configured directly on the service (e.g. via a
        constructor argument) as an alternative; they override this to return those
        tools verbatim, in whatever form they hold them — a ``ToolsSchema`` or a
        provider-native tool list. When the context advertises no tools,
        :meth:`_sync_registered_tool_handlers` normalizes the result and registers
        handlers for any standard tools it contains; provider-native tools carry no
        handlers, so they contribute nothing to register.

        Note:
            A service that overrides this **must follow the auto-registration
            mechanism's preference rules: context tools, then service-configured
            tools**.

        Returns:
            The service's configured tools verbatim (e.g. a ``ToolsSchema`` or a
            provider-native tool list), or ``None`` when there are none (the
            default).
        """
        return None

    def _sync_registered_tool_handlers(self, tools: Any) -> None:
        """Sync the registered handlers with the handlers advertised in ``tools``.

        Registers handlers for any tools the set advertises with one (direct
        functions, or ``FunctionSchema`` objects carrying a ``handler``), then
        drops the handlers we auto-registered for tools it no longer advertises —
        so the registry matches what the LLM can see.

        This is the single path for keeping handlers in step with the advertised
        tools. The base service runs it on every ``LLMContextFrame`` (the context
        carries the current tool set on each inference). Realtime services that
        support runtime tool changes also call it from their own ``LLMSetToolsFrame``
        handling, since they run continuously and don't get a context frame per turn.
        When the context advertises no tools, handlers fall back to
        :meth:`_service_tools` (the service's own configured tools).

        Explicit registrations (``register_function`` / ``register_direct_function``),
        the catch-all handler, and built-in tools are never pruned.

        Args:
            tools: The advertised tool set (a ``ToolsSchema``, a plain list, or
                ``None`` / ``NOT_GIVEN`` for "no tools").
        """
        # None and an empty list both mean "no tools advertised" (the normalizer
        # collapses an empty set to NOT_GIVEN), in which case every auto-registered
        # handler is pruned.
        normalized = (
            LLMContext._normalize_and_validate_tools(tools) if tools is not None else NOT_GIVEN
        )
        # No context tools? Fall back to the service's own configured tools.
        # Those may be provider-native (already formatted, carrying no handlers);
        # only standard tools (gathered into a ToolsSchema) contribute handlers.
        if not is_given(normalized):
            service_tools = self._service_tools()
            if service_tools is not None:
                service_tools = LLMContext._normalize_and_validate_tools(
                    service_tools, allow_provider_tools=True
                )
                if isinstance(service_tools, ToolsSchema):
                    normalized = service_tools
        self._register_advertised_tool_handlers(normalized)
        advertised: set[str | None] = set()
        if is_given(normalized):
            advertised |= {wrapper.name for wrapper in normalized.direct_functions}
            advertised |= {s.name for s in normalized.standard_tools if s.handler is not None}
        self._unregister_unadvertised_tool_handlers(advertised)
        # A standalone unregister only suppresses re-registration while the tool is
        # still advertised. Once it leaves the advertised set, drop the suppression
        # so re-advertising it (a later tool-set change) registers it afresh.
        self._explicitly_unregistered_function_names &= advertised

        # What the registry holds decides what the extensions add, tools and
        # instructions both, and it is settled only here: tools advertised on a
        # context frame register during this sync, a manual registration never
        # goes through that path at all, and a context can advertise nothing.
        self._sync_extension_tools()
        self._compose_system_instruction()

    def _unregister_unadvertised_tool_handlers(self, advertised: set[str | None]) -> None:
        """Drop auto-registered handlers for tools no longer advertised.

        Only entries with ``auto_registered=True`` are eligible; explicit
        registrations, the catch-all handler, and built-in tools are untouched.

        Args:
            advertised: Names of handler-carrying tools in the new advertised set.
        """
        stale = [
            name
            for name, item in self._functions.items()
            if item.auto_registered and name not in advertised
        ]
        for name in stale:
            del self._functions[name]

    def unregister_function(self, function_name: str | None):
        """Remove a registered function handler.

        Note:
            This removes the handler but does not stop advertising the tool to
            the LLM. To remove a tool, push an ``LLMSetToolsFrame`` without it.
            That also drops a handler that came with the tool definition (a
            direct function, or a ``FunctionSchema`` with a ``handler``). A
            handler added with :meth:`register_function` needs this call too,
            made after the updated tool set takes effect, since removing the
            handler of a still-advertised tool leaves the LLM able to call a
            handler that's gone.

        Args:
            function_name: The name of the function handler to remove.
        """
        del self._functions[function_name]
        # Remember the explicit removal so auto-registration doesn't bring the
        # handler back on the next context frame while the tool is still advertised.
        self._explicitly_unregistered_function_names.add(function_name)

    @deprecated(
        "`LLMService.unregister_direct_function` is deprecated since 1.4.0 and will be removed in "
        "2.0.0. Use `LLMSetToolsFrame` instead."
    )
    def unregister_direct_function(self, handler: Any):
        """Remove a registered direct function handler.

        .. deprecated:: 1.4.0
            Direct-function handlers are now managed automatically. To stop
            advertising a tool, push an :class:`LLMSetToolsFrame` with the updated tool
            set — the service unregisters the handler for any direct function no
            longer listed. Will be removed in 2.0.0.

        Note:
            This removes the handler but does not stop advertising the tool to
            the LLM. To remove a tool cleanly, prefer an ``LLMSetToolsFrame`` with
            the updated tool set — that both stops advertising it and avoids the
            LLM trying to call a tool that's no longer there.

        Args:
            handler: The direct function handler to remove.
        """
        self._unregister_direct_function(handler)

    def _unregister_direct_function(self, handler: Any):
        """Remove a registered direct function handler (internal; no warning).

        Args:
            handler: The direct function handler to remove.
        """
        wrapper = DirectFunctionWrapper(handler)
        del self._functions[wrapper.name]
        # Remember the explicit removal so auto-registration doesn't bring the
        # handler back on the next context frame while the tool is still advertised.
        self._explicitly_unregistered_function_names.add(wrapper.name)
        # Note: no need to remove start callback here, as direct functions don't support start callbacks.

    def has_function(self, function_name: str):
        """Check if a function handler is registered.

        Args:
            function_name: The name of the function to check.

        Returns:
            True if the function is registered or if a catch-all handler (None)
            is registered.
        """
        if None in self._functions.keys():
            return True
        return function_name in self._functions.keys()

    def _function_is_async(self, function_name: str) -> bool:
        """Whether the named function was registered with cancel_on_interruption=False.

        Mirrors the registry-lookup pattern in :meth:`run_function_calls`:
        a name-specific entry takes precedence; if there isn't one, fall
        back to the ``None``-keyed catch-all entry. Returns ``False`` if
        no entry matches.
        """
        item = self._functions.get(function_name)
        if item is None:
            item = self._functions.get(None)
        return item is not None and not item.cancel_on_interruption

    async def run_function_calls(self, function_calls: Sequence[FunctionCallFromLLM]):
        """Execute a sequence of function calls from the LLM.

        Triggers the on_function_calls_started event and executes functions
        either in parallel or sequentially based on the run_in_parallel setting.
        The service's extensions filter the calls first.

        Args:
            function_calls: The function calls to execute.
        """
        await self._run_function_calls_through_extensions(function_calls, self._extensions)

    async def _run_function_calls_through_extensions(
        self, function_calls: Sequence[FunctionCallFromLLM], extensions: list[BaseLLMExtension]
    ):
        """Run function calls through the given extensions and run the ones that come out.

        The extensions filter them in the order given, as they do an outgoing
        frame: the one "closest" to the service first.
        """
        for extension in extensions:
            if not function_calls:
                return
            function_calls = await extension.filter_function_calls(function_calls)
        await self._run_function_calls_past_extensions(function_calls)

    async def _run_function_calls_past_extensions(
        self, function_calls: Sequence[FunctionCallFromLLM]
    ):
        """Run function calls: the last step for every call the service runs.

        No extension filters the calls from here. They have already gone
        through any and all extensions that need to filter them.
        """
        if not function_calls:
            return

        if self._speculation_gate.is_speculating:
            # Tools run inside the service, so no downstream gate can undo their
            # side effects if the speculation is discarded. Withdraw it instead;
            # the inference that follows the committed transcript runs the call.
            # A turn confirmed before the call was reached leaves nothing
            # pending, and the call runs as an ordinary one.
            logger.debug(f"{self}: speculative inference wants a tool call, cancelling it")
            await self.broadcast_frame(UserTurnResponseCancelFrame)
            return

        # Exclude the built-in tools that are internal mechanism — they should
        # not be surfaced to user-facing event handlers or frames. An
        # extension's tool is one unless it asks for its calls to be announced.
        internal = self._extension_tool_names - self._announced_extension_tool_names
        user_visible_calls = [fc for fc in function_calls if fc.function_name not in internal]

        # When group_parallel_tools is True all calls share a group_id so the
        # aggregator triggers the LLM exactly once after the last one completes.
        # When False, group_id is None and each result triggers inference independently.
        group_id = str(uuid.uuid4()) if self._group_parallel_tools else None

        # The frame tells the aggregator each call's group ahead of its
        # in-progress frame. Internal calls are left out of it, so the aggregator
        # doesn't hold a group's inference for an internal call that hasn't
        # started yet; one LLM response rarely mixes an internal call with others.
        if user_visible_calls:
            await self._call_event_handler("on_function_calls_started", user_visible_calls)
            await self.broadcast_frame(
                FunctionCallsStartedFrame, function_calls=user_visible_calls, group_id=group_id
            )

        runner_items = []
        for function_call in function_calls:
            if function_call.function_name in self._functions.keys():
                item = self._functions[function_call.function_name]
            elif None in self._functions.keys():
                item = self._functions[None]
            else:
                self._log_missing_function_call(function_call.function_name, function_call.context)
                item = self._build_missing_function_call_registry_item(function_call.function_name)

            runner_items.append(
                FunctionCallRunnerItem(
                    registry_item=item,
                    function_name=function_call.function_name,
                    tool_call_id=function_call.tool_call_id,
                    arguments=function_call.arguments,
                    context=function_call.context,
                    group_id=group_id,
                )
            )

        if self._run_in_parallel:
            await self._run_parallel_function_calls(runner_items)
        else:
            await self._run_sequential_function_calls(runner_items)

    async def _create_sequential_runner_task(self):
        if not self._sequential_runner_task:
            self._sequential_runner_queue = asyncio.Queue()
            self._sequential_runner_task = self.create_task(self._sequential_runner_handler())

    async def _cancel_sequential_runner_task(self):
        if self._sequential_runner_task:
            await self.cancel_task(self._sequential_runner_task)
            self._sequential_runner_task = None

    async def _cancel_summary_task(self):
        if self._summary_task:
            await self.cancel_task(self._summary_task)
            self._summary_task = None

    async def _cancel_all_function_call_tasks(self):
        # Snapshot first: cancel_task awaits, during which done callbacks may
        # mutate _function_call_tasks.
        for task in list(self._function_call_tasks.keys()):
            if task:
                task.remove_done_callback(self._function_call_task_finished)
                await self.cancel_task(task)
        self._function_call_tasks.clear()

    async def _sequential_runner_handler(self):
        while True:
            runner_item = await self._sequential_runner_queue.get()
            task = self.create_task(self._run_function_call(runner_item))
            self._function_call_tasks[task] = runner_item
            # Since we run tasks sequentially we don't need to call
            # task.add_done_callback(self._function_call_task_finished).
            try:
                # Wait on the task rather than awaiting it directly: a function
                # call cancelled from elsewhere (interruption, timeout) must not
                # tear down the runner along with it.
                await asyncio.wait({task})
            finally:
                # Waiting doesn't hand cancellation down the way awaiting the
                # task would, so a runner going away has to cancel the call it
                # was running itself.
                if not task.done():
                    await self.cancel_task(task)
                # The canceller may already have dropped the entry.
                self._function_call_tasks.pop(task, None)

    async def _run_parallel_function_calls(self, runner_items: Sequence[FunctionCallRunnerItem]):
        tasks = []
        for runner_item in runner_items:
            task = self.create_task(self._run_function_call(runner_item))
            tasks.append(task)
            self._function_call_tasks[task] = runner_item
            task.add_done_callback(self._function_call_task_finished)

    async def _run_sequential_function_calls(self, runner_items: Sequence[FunctionCallRunnerItem]):
        # Enqueue all function calls for background execution.
        for runner_item in runner_items:
            await self._sequential_runner_queue.put(runner_item)

    async def _broadcast_function_call_in_progress(
        self, runner_item: FunctionCallRunnerItem, item: FunctionCallRegistryItem
    ):
        """Tell the pipeline a function call is running.

        The in-progress frame lets the assistant aggregator add the call to the
        context. An async call is also background work: the pipeline is told
        when it starts and when it settles.

        Args:
            runner_item: The function call that is running.
            item: The registry item the call runs with.
        """
        runner_item.in_progress_sent = True
        if item.client_function:
            self._client_function_calls[runner_item.tool_call_id] = (
                asyncio.get_running_loop().create_future()
            )
        await self.broadcast_frame(
            FunctionCallInProgressFrame,
            function_name=runner_item.function_name,
            tool_call_id=runner_item.tool_call_id,
            arguments=runner_item.arguments,
            cancel_on_interruption=item.cancel_on_interruption,
            group_id=runner_item.group_id,
            client_function=item.client_function,
        )
        if not item.cancel_on_interruption:
            await self.broadcast_frame(BackgroundWorkStartedFrame, work_id=runner_item.tool_call_id)

    async def _run_function_call(self, runner_item: FunctionCallRunnerItem):
        # Re-resolve the registry item at execution time. The function may have
        # been unregistered between queuing and execution, in which case we
        # fall back to the missing-function handler so the call still terminates
        # with a normal tool result.
        if runner_item.function_name in self._functions.keys():
            item = self._functions[runner_item.function_name]
        elif None in self._functions.keys():
            item = self._functions[None]
        elif runner_item.registry_item.handler == self._missing_function_call_handler:
            item = runner_item.registry_item
        else:
            # Function was unregistered between queue and execution; the
            # registry-item-handler check above already covered the
            # missing-from-the-start case.
            logger.warning(
                f"{self}: '{runner_item.function_name}' was just unregistered "
                f"between queueing and execution."
            )
            item = self._build_missing_function_call_registry_item(runner_item.function_name)

        logger.debug(
            f"{self} Calling function [{runner_item.function_name}:{runner_item.tool_call_id}] with arguments {runner_item.arguments}"
        )

        await self._broadcast_function_call_in_progress(runner_item, item)
        async_call = not item.cancel_on_interruption

        timeout_task: asyncio.Task | None = None
        # Set when the handler raises, so the result settling the call on its
        # behalf can say what went wrong.
        call_error: str | None = None

        # Single callback for both intermediate updates and final results.
        # Pass properties=FunctionCallResultProperties(is_final=False) for updates.
        async def function_call_result_callback(
            result: Any, *, properties: FunctionCallResultProperties | None = None
        ):
            nonlocal timeout_task

            is_final = properties.is_final if properties else True
            if not is_final and item.cancel_on_interruption:
                logger.warning(
                    f"{self} result_callback called with is_final=False on sync function call"
                    f" [{runner_item.function_name}:{runner_item.tool_call_id}]."
                    " Intermediate updates are only valid for async function calls"
                    " (cancel_on_interruption=False)."
                )
                return

            # A handler being cancelled can still say how far it got: its
            # report settles the call in place of a notice that the outcome is
            # unknown.
            if runner_item.cancelling and is_final:
                # None is reported by a handler that returns nothing, and settles
                # a call as "COMPLETED", as it does one that wasn't cancelled.
                runner_item.cancelled_result = "COMPLETED" if result is None else result
                return

            # A handler can outlive its call and still hold this callback, so
            # late results are rejected here rather than broadcast for the
            # aggregator to drop.
            if runner_item.settled:
                logger.warning(
                    f"{self} Ignoring result for function call"
                    f" [{runner_item.function_name}:{runner_item.tool_call_id}]: the call has"
                    " already finished (it reported a result, timed out, or was cancelled)."
                )
                return

            if is_final:
                runner_item.settled = True
                runner_item.result_delivered = True
                # Only a final result settles the call, so only a final result
                # clears the deadline. An intermediate update must leave it
                # armed — otherwise a progress report permanently unbounds a
                # hanging async tool.
                if timeout_task and not timeout_task.done():
                    await self.cancel_task(timeout_task)

            await self.broadcast_frame(
                FunctionCallResultFrame,
                function_name=runner_item.function_name,
                tool_call_id=runner_item.tool_call_id,
                arguments=runner_item.arguments,
                result=result,
                run_llm=runner_item.run_llm,
                properties=properties,
                error=call_error,
            )
            if is_final and async_call:
                await self.broadcast_frame(
                    BackgroundWorkFinishedFrame, work_id=runner_item.tool_call_id
                )

        # Start a timeout task for deferred function calls
        async def timeout_handler():
            effective_timeout = item.timeout_secs or self._function_call_timeout_secs
            # This task is only started when one of the two is set.
            assert effective_timeout is not None
            await asyncio.sleep(effective_timeout)
            logger.warning(
                f"{self} Function call [{runner_item.function_name}:{runner_item.tool_call_id}] timed out after {effective_timeout} seconds and is being cancelled."
                f" You can increase this timeout by passing `timeout_secs` to `register_function()`,"
                f" or set a global default via `function_call_timeout_secs` on the LLM constructor."
            )
            # Settle the call before cancelling, so a result racing in while the
            # handler unwinds settles it as cancelled instead of being broadcast.
            runner_item.settled = True
            runner_item.cancelling = True
            # Cancelling goes through a detached task because it awaits the
            # function call task this handler runs inside of.
            self.create_task(self._timeout_function_call(runner_item))

        if item.timeout_secs or self._function_call_timeout_secs:
            timeout_task = self.create_task(timeout_handler())

        try:
            if isinstance(item.handler, DirectFunctionWrapper):
                # Handler is a DirectFunctionWrapper
                await item.handler.invoke(
                    args=runner_item.arguments,
                    params=FunctionCallParams(
                        function_name=runner_item.function_name,
                        tool_call_id=runner_item.tool_call_id,
                        arguments=runner_item.arguments,
                        llm=self,
                        pipeline_worker=self.pipeline_worker,
                        context=runner_item.context,
                        result_callback=function_call_result_callback,
                        app_resources=self.pipeline_worker.app_resources,
                        worker_runner=self.pipeline_worker.worker_runner,
                    ),
                )
            else:
                # Handler is a FunctionCallHandler
                params = FunctionCallParams(
                    function_name=runner_item.function_name,
                    tool_call_id=runner_item.tool_call_id,
                    arguments=runner_item.arguments,
                    llm=self,
                    pipeline_worker=self.pipeline_worker,
                    context=runner_item.context,
                    result_callback=function_call_result_callback,
                    app_resources=self.pipeline_worker.app_resources,
                    worker_runner=self.pipeline_worker.worker_runner,
                )
                await item.handler(params)
        except asyncio.CancelledError:
            # Backstop for cancellation that doesn't run through
            # _cancel_function_call_tasks, e.g. teardown.
            runner_item.settled = True
            raise
        except Exception as e:
            error_message = f"Error executing function call [{runner_item.function_name}]: {e}"
            # Pushing the error with category "APPLICATION" since the failure came
            # from the application's function handler code.
            await self.push_error(
                error_msg=error_message,
                exception=e,
                category=ErrorCategory.APPLICATION,
            )
            # A handler that raised will never report, so settle the call on its
            # behalf. A call being cancelled is settled by its cancellation,
            # with whatever the handler reported before raising.
            call_error = f"{type(e).__name__}: {e}"
            if not runner_item.cancelling:
                await function_call_result_callback(
                    self.FUNCTION_CALL_ERROR_MESSAGE_TEMPLATE.format(
                        function_name=runner_item.function_name
                    )
                )
        finally:
            self._client_function_calls.pop(runner_item.tool_call_id, None)
            if timeout_task and not timeout_task.done():
                await self.cancel_task(timeout_task)

    def _build_missing_function_call_registry_item(
        self, function_name: str
    ) -> FunctionCallRegistryItem:
        """Build a registry item that routes to the missing-function handler."""
        return FunctionCallRegistryItem(
            function_name=function_name,
            handler=self._missing_function_call_handler,
            cancel_on_interruption=True,
        )

    async def _missing_function_call_handler(self, params: FunctionCallParams):
        """Return a terminal tool result when the LLM calls an unknown function."""
        await params.result_callback(
            self.MISSING_FUNCTION_CALL_MESSAGE_TEMPLATE.format(function_name=params.function_name)
        )

    @staticmethod
    def _advertised_tool_names(context) -> set[str]:
        """Return the set of standard-tool names currently advertised to the LLM.

        Custom (LLM-specific) tools are not included, since they have no
        consistent name field across adapters.
        """
        tools = context.tools if context is not None else None
        if tools is None or not is_given(tools):
            return set()
        return {t.name for t in tools.standard_tools}

    def _log_missing_function_call(self, function_name: str, context) -> None:
        """Log an appropriate message when a tool is called with no handler.

        Distinguishes two cases:

        - **Developer error:** the tool is advertised to the LLM but no handler
          was wired up (a ``FunctionSchema`` must've been provided with neither
          ``handler`` nor accompanying ``register_function`` call). Logged at
          error level since this almost always indicates a bug.
        - **Hallucination:** the tool is not in the currently advertised tool
          set. Logged at warning level since this is model behavior the
          application can do little about beyond returning a terminal result.
        """
        if function_name in self._advertised_tool_names(context):
            logger.error(
                f"{self}: tool '{function_name}' is advertised to the LLM but has "
                f"no handler — set FunctionSchema.handler (recommended) or call "
                f"register_function()."
            )
        else:
            logger.warning(
                f"{self}: LLM called '{function_name}', which is not in the "
                f"currently advertised tool set."
            )

    def _sync_extension_tools(self) -> None:
        """Match the built-in tools to what the extensions add, given the registered tools.

        Reconciled from a single reading of the registry: a tool an extension
        no longer returns is withdrawn, one it newly returns is registered and
        advertised, and a name a user's own tool already has is left to it.
        """
        wanted: dict[str, LLMExtensionTool] = {}
        for extension in self._extensions:
            for tool in extension.builtin_tools(self._functions):
                wanted[tool.schema.name] = tool

        for stale in self._extension_tool_names - set(wanted):
            self._adapter.builtin_tools.pop(stale, None)
            self._functions.pop(stale, None)
            self._extension_tool_names.discard(stale)
            self._announced_extension_tool_names.discard(stale)

        for name, tool in wanted.items():
            if name in self._extension_tool_names or name in self._functions:
                continue
            assert tool.schema.handler is not None, f"{name} carries no handler"
            self._adapter.builtin_tools[name] = tool.schema
            self._functions[name] = FunctionCallRegistryItem(
                function_name=name,
                handler=tool.schema.handler,
                cancel_on_interruption=tool.cancel_on_interruption,
            )
            self._extension_tool_names.add(name)
            if tool.announce_call_start:
                self._announced_extension_tool_names.add(name)

    async def _cancel_function_call_tasks(
        self,
        predicate: Callable[[FunctionCallRunnerItem], bool],
        *,
        reason: str,
        run_llm: bool = False,
    ) -> list[FunctionCallFromLLM]:
        """Cancel the in-flight function calls selected by a predicate.

        Cancelling a call delivers ``asyncio.CancelledError`` to its handler so
        cancel-aware handlers run their cleanup, broadcasts a
        ``FunctionCallCancelFrame`` so the rest of the pipeline can settle the
        call, and notifies application code via ``on_function_calls_cancelled``.

        Args:
            predicate: Selects which in-flight calls to cancel.
            reason: Short description of what triggered the cancellation,
                included in the log messages.
            run_llm: Whether inference should run once the cancelled calls are
                settled in the context.

        Returns:
            The function calls that were cancelled.
        """
        cancelled_tasks = set()
        cancelled_items = []
        # Snapshot first: cancel_task awaits, during which done callbacks may
        # mutate _function_call_tasks.
        for task, runner_item in list(self._function_call_tasks.items()):
            # A call that reported its final result is over for the pipeline,
            # though its handler may still be running (e.g. cleaning up).
            if runner_item.result_delivered or not predicate(runner_item):
                continue

            name = runner_item.function_name
            tool_call_id = runner_item.tool_call_id

            logger.debug(f"{self} Cancelling function call [{name}:{tool_call_id}] ({reason})...")

            # Settle before cancelling: a handler that catches its
            # CancelledError and reports a result while unwinding must not be
            # able to reopen a call the pipeline has stopped tracking. Its
            # report is carried by the cancellation instead.
            runner_item.settled = True
            runner_item.cancelling = True

            if task:
                # We remove the callback because we are going to cancel the
                # task next, otherwise we will be removing it from the set
                # while we are iterating.
                task.remove_done_callback(self._function_call_task_finished)
                try:
                    await self._cancel_function_call_task(task)
                except asyncio.CancelledError:
                    # The call won't be settled as cancelled, so a report the
                    # handler makes from here on is rejected as late.
                    runner_item.cancelling = False
                    raise
                cancelled_tasks.add(task)

            cancelled_items.append(
                await self._broadcast_function_call_cancelled(runner_item, run_llm=run_llm)
            )
            logger.debug(f"{self} Function call [{name}:{tool_call_id}] has been cancelled")

        # Remove all cancelled tasks from our set.
        for task in cancelled_tasks:
            self._function_call_task_finished(task)

        if cancelled_items:
            await self._call_event_handler("on_function_calls_cancelled", cancelled_items)

        return cancelled_items

    async def _cancel_function_call_task(self, task: asyncio.Task):
        """Cancel a function call's task, waiting for it to unwind for a bounded time.

        A handler still unwinding after ``FUNCTION_CALL_CANCEL_TIMEOUT_SECS`` is
        cancelled again and no longer waited on, so a handler that catches its
        cancellation can't hold up the interruption or timeout that cancelled
        it. The task manager forgets the task once it finishes.

        Args:
            task: The task running the function call's handler.
        """
        if task is asyncio.current_task():
            # A handler cancelling its own call: the task manager logs and
            # ignores it, since a task can't wait for itself.
            await self.cancel_task(task)
            return
        task.cancel()
        done, _ = await asyncio.wait({task}, timeout=self.FUNCTION_CALL_CANCEL_TIMEOUT_SECS)
        if not done:
            logger.warning(
                f"{self} Function call task {task.get_name()} still unwinding"
                f" {self.FUNCTION_CALL_CANCEL_TIMEOUT_SECS}s after being cancelled;"
                " cancelling it again and settling the call without its report."
            )
            task.cancel()

    async def _broadcast_function_call_cancelled(
        self, runner_item: FunctionCallRunnerItem, *, run_llm: bool = False
    ) -> FunctionCallFromLLM:
        """Settle a cancelled function call downstream.

        Args:
            runner_item: The function call that was cancelled.
            run_llm: Whether inference should run once the call is settled in
                the context.

        Returns:
            The cancelled call, described for ``on_function_calls_cancelled``.
        """
        # A call cancelled before it started still announces itself, so the
        # aggregator, which settles a cancel against the call's in-progress
        # frame, isn't left waiting for one that never comes.
        if not runner_item.in_progress_sent:
            await self._broadcast_function_call_in_progress(runner_item, runner_item.registry_item)
        # Anything the handler reports from here on is too late to settle the
        # call, and is rejected like any other late result.
        runner_item.cancelling = False
        await self.broadcast_frame(
            FunctionCallCancelFrame,
            function_name=runner_item.function_name,
            tool_call_id=runner_item.tool_call_id,
            run_llm=run_llm,
            result=runner_item.cancelled_result,
        )
        # A call cancelled before its task started never reaches the task's
        # cleanup, so its client answer is forgotten here.
        self._client_function_calls.pop(runner_item.tool_call_id, None)
        if not runner_item.registry_item.cancel_on_interruption:
            await self.broadcast_frame(
                BackgroundWorkFinishedFrame, work_id=runner_item.tool_call_id
            )
        return FunctionCallFromLLM(
            function_name=runner_item.function_name,
            tool_call_id=runner_item.tool_call_id,
            arguments=runner_item.arguments,
            context=runner_item.context,
        )

    async def _timeout_function_call(self, runner_item: FunctionCallRunnerItem):
        """Cancel a function call that ran past its deadline.

        The handler usually still owns the call and is cancelled outright. If it
        happened to finish while the timeout was being processed its task is
        already gone and there is nothing left to cancel, but the deadline has
        settled the call, so its result is carried by the cancellation rather
        than broadcast — the pipeline is told the call is over regardless, or it
        waits on a result that can never arrive.

        A deadline is the one cancellation nothing else follows up on, so it
        asks for inference: without it the LLM never learns the call is over and
        the user is left waiting on an answer that never comes.

        Args:
            runner_item: The function call that timed out.
        """
        try:
            cancelled = await self._cancel_function_call_tasks(
                lambda item: item.tool_call_id == runner_item.tool_call_id,
                reason="timeout",
                run_llm=True,
            )
        except asyncio.CancelledError:
            # The call won't be settled as cancelled, so a report the handler
            # makes from here on is rejected as late.
            runner_item.cancelling = False
            raise
        if cancelled:
            return

        item = await self._broadcast_function_call_cancelled(runner_item, run_llm=True)
        await self._call_event_handler("on_function_calls_cancelled", [item])

    async def cancel_function_calls(
        self, *, reason: str = "cancelled"
    ) -> list[FunctionCallFromLLM]:
        """Cancel every function call in flight, whether or not it survives interruptions.

        Each handler is thrown ``asyncio.CancelledError``, the call is settled
        downstream as cancelled, and ``on_function_calls_cancelled`` fires. No
        inference runs for the cancellations.

        Args:
            reason: What triggered the cancellation, for the logs.

        Returns:
            The calls that were cancelled.
        """
        return await self._cancel_function_call_tasks(lambda item: True, reason=reason)

    def running_function_calls(self) -> list[FunctionCallRunnerItem]:
        """The function calls in flight.

        For a tool handler that acts on calls in progress, such as an
        extension's cancel tool.

        Returns:
            Each call's runner item: its name, ``tool_call_id``, arguments and
            registry item.
        """
        return list(self._function_call_tasks.values())

    async def cancel_function_call(self, tool_call_id: str, *, reason: str = "cancelled"):
        """Cancel the function call in flight with the given ``tool_call_id``.

        Its handler is thrown ``asyncio.CancelledError``, the call is settled
        downstream as cancelled, and ``on_function_calls_cancelled`` fires.

        Does the work of :class:`~pipecat.frames.frames.LLMCancelFunctionCallsFrame`,
        for code that holds the service.

        Args:
            tool_call_id: The call to cancel.
            reason: What triggered the cancellation, for the logs.
        """
        await self._cancel_function_call_tasks(
            lambda item: item.tool_call_id == tool_call_id, reason=reason
        )

    async def _cancel_function_call(self, function_name: str | None):
        await self._cancel_function_call_tasks(
            lambda item: item.registry_item.function_name == function_name,
            reason="interruption",
        )

    def _function_call_task_finished(self, task: asyncio.Task):
        if task in self._function_call_tasks:
            del self._function_call_tasks[task]


# ---------------------------------------------------------------------------
# WebSocket LLM service base
# ---------------------------------------------------------------------------


class WebsocketReconnectedError(Exception):
    """Raised by ``_ws_send``/``_ws_recv`` after a transparent reconnection.

    Signals that the WebSocket connection was lost and automatically
    re-established.  The current inference should be restarted — any
    connection-local state on the server (e.g. cached responses) is gone.
    """

    pass


class WebsocketLLMService(LLMService[TAdapter], WebsocketService, Generic[TAdapter]):
    """Base class for websocket-based LLM services.

    Each LLM inference is a discrete request/response exchange: send one
    request, receive events inline until a terminal event, then wait for
    the next frame to trigger an inference.  This contrasts with
    ``WebsocketTTSService`` / ``WebsocketSTTService`` which stream data
    continuously via a background receive loop
    (``_receive_task_handler``).  This class does **not** start a
    background receive loop.

    Provides connection lifecycle management (connect on start, disconnect
    on stop/cancel), automatic reconnection with exponential backoff, and
    three helpers for running each inference:

    1. ``_ensure_connected()`` — verify the websocket is alive, reconnect
       with exponential backoff if not.
    2. ``_ws_send(message)`` — send the inference request as JSON.
    3. ``_ws_recv()`` — receive and parse response events one at a time
       until the caller sees a terminal event.

    ``_ws_send`` and ``_ws_recv`` catch ``ConnectionClosed`` transparently,
    auto-reconnect via ``_try_reconnect``, and raise
    ``WebsocketReconnectedError`` so callers know the inference must be
    restarted.  If reconnection fails, the original ``ConnectionClosed``
    propagates.

    Subclasses must implement:
        ``_connect_websocket()``: Establish the websocket connection.
        ``_disconnect_websocket()``: Close the websocket and clean up.

    Event handlers:
        on_connection_error: Called when a websocket connection error occurs.

    Example::

        @llm.event_handler("on_connection_error")
        async def on_connection_error(llm: LLMService, error: str):
            logger.error(f"LLM connection error: {error}")
    """

    def __init__(self, *, reconnect_on_error: bool = True, **kwargs):
        """Initialize the Websocket LLM service.

        Args:
            reconnect_on_error: Whether to automatically reconnect on websocket errors.
            **kwargs: Additional arguments passed to parent classes.
        """
        # pyright stumbles here because the TypeVar default makes
        # `LLMService` resolve to `LLMService[BaseLLMAdapter]` invariantly,
        # while `self` is `WebsocketLLMService[TAdapter]` for an arbitrary
        # TAdapter. The runtime call is fine — generics are erased.
        LLMService.__init__(self, **kwargs)  # pyright: ignore[reportArgumentType]
        WebsocketService.__init__(self, reconnect_on_error=reconnect_on_error, **kwargs)
        self._register_event_handler("on_connection_error")

    # -- lifecycle ------------------------------------------------------------

    async def _connect(self):
        """Connect: reset flags and establish the websocket."""
        await super()._connect()
        await self._connect_websocket()

    async def _disconnect(self):
        """Disconnect: set flags and close the websocket."""
        await super()._disconnect()
        await self._disconnect_websocket()

    async def setup(self, setup: FrameProcessorSetup):
        """Set up the service and connect.

        Args:
            setup: Configuration object containing setup parameters.
        """
        await super().setup(setup)
        await self._connect()

    async def stop(self, frame: EndFrame):
        """Stop the service and close WebSocket connection.

        Args:
            frame: The end frame triggering service shutdown.
        """
        await super().stop(frame)
        await self._disconnect()

    async def cancel(self, frame: CancelFrame):
        """Cancel the service and close WebSocket connection.

        Args:
            frame: The cancel frame triggering service cancellation.
        """
        await super().cancel(frame)
        await self._disconnect()

    # -- per-inference helpers ------------------------------------------------

    async def _ws_send(self, message: dict):
        """Send a JSON message over the websocket.

        Guards against sends during intentional disconnect.  If the send
        fails with ``ConnectionClosed``, attempts to reconnect and raises
        ``WebsocketReconnectedError`` on success so the caller can restart
        the inference.  If reconnection fails, the original
        ``ConnectionClosed`` propagates.

        Args:
            message: The message dict to serialize and send.
        """
        if self._disconnecting or not self._websocket:
            return
        try:
            await self._websocket.send(json.dumps(message))
        except ConnectionClosed:
            if self._disconnecting:
                return
            success = await self._try_reconnect(report_error=self._report_error)
            if success:
                raise WebsocketReconnectedError()
            raise

    async def _ws_recv(self) -> dict:
        """Receive and parse a JSON message from the websocket.

        If the receive fails with ``ConnectionClosed``, attempts to
        reconnect and raises ``WebsocketReconnectedError`` on success.
        If reconnection fails, the original ``ConnectionClosed``
        propagates.

        Returns:
            The parsed JSON message as a dict.
        """
        # Should never happen — `_ensure_connected` (which callers must invoke
        # first) raises ConnectionError if it can't establish a websocket.
        # Match that contract here.
        if self._websocket is None:
            raise ConnectionError(f"{self} _ws_recv called without a websocket")
        try:
            raw = await self._websocket.recv()
            return json.loads(raw)
        except ConnectionClosed:
            if self._disconnecting:
                raise
            success = await self._try_reconnect(report_error=self._report_error)
            if success:
                raise WebsocketReconnectedError()
            raise

    async def _ensure_connected(self):
        """Ensure the websocket is connected, reconnecting if needed.

        Uses ``_try_reconnect`` with exponential backoff.

        Raises:
            ConnectionError: If the connection could not be established.
        """
        if self._websocket and self._websocket.state is not State.CLOSED:
            return
        success = await self._try_reconnect(report_error=self._report_error)
        if not success:
            raise ConnectionError(f"{self} failed to establish WebSocket connection")

    # -- WebsocketService interface -------------------------------------------

    async def _receive_messages(self):
        """Not used — messages are received inline during each inference.

        This satisfies the ``WebsocketService`` abstract method but is never
        called because ``_receive_task_handler`` is never started.
        """
        raise NotImplementedError(
            "WebsocketLLMService receives messages inline during inference, "
            "not via a continuous background loop"
        )

    async def _report_error(self, error: ErrorFrame, force_treat_as_permanent: bool = False):
        await self._call_event_handler("on_connection_error", error.error)
        await self.push_error_frame(error, force_treat_as_permanent=force_treat_as_permanent)
