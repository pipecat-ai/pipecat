#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""LLM switcher for switching between different LLMs at runtime, with different switching strategies."""

from collections import deque
from dataclasses import replace
from typing import Any, cast

from loguru import logger

from pipecat.adapters.llm.schemas.direct_function import DirectFunction
from pipecat.frames.frames import (
    CancelFrame,
    ClientFunctionCallResultFrame,
    EndFrame,
    Frame,
    FunctionCallsStartedFrame,
    InterruptionFrame,
    LLMCancelFunctionCallsFrame,
    LLMContextFrame,
    LLMFullResponseEndFrame,
    LLMTextFrame,
    OutputAudioRawFrame,
    UserTurnResponseCancelFrame,
)
from pipecat.pipeline.service_switcher import (
    ServiceSwitcher,
    ServiceSwitcherStrategyManual,
    StrategyType,
)
from pipecat.pipeline.service_switcher_request_tracker import (
    _ServiceSwitcherRequest,
    _ServiceSwitcherRequestTracker,
)
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.services.llm_service import LLMService
from pipecat.utils.deprecation import deprecated


class LLMSwitcher(ServiceSwitcher[StrategyType]):
    """A pipeline that switches between different LLMs at runtime.

    With ``retry_on_failover``, a request the failed LLM hadn't answered yet is
    sent again to the LLM the switcher fails over to, so the user's turn still
    gets a reply.

    Example::

        llm_switcher = LLMSwitcher(llms=[openai_llm, anthropic_llm])

        # Fail over to the backup, and have it answer the request that failed.
        llm_switcher = LLMSwitcher(
            llms=[primary_llm, backup_llm],
            strategy_type=ServiceSwitcherStrategyFailover,
            retry_on_failover=True,
        )
    """

    def __init__(
        self,
        llms: list[LLMService],
        strategy_type: type[StrategyType] = ServiceSwitcherStrategyManual,
        *,
        retry_on_failover: bool = False,
    ):
        """Initialize the service switcher with a list of LLMs and a switching strategy.

        Args:
            llms: List of LLM services to switch between.
            strategy_type: The strategy class to use for switching between LLMs.
                Defaults to ``ServiceSwitcherStrategyManual``.
            retry_on_failover: Whether to send a request again to the LLM the
                switcher fails over to, when the LLM that failed hadn't produced
                text, audio or a tool call for it yet. A request with a
                response under way isn't sent again, since the user may
                already have heard part of it or a tool may have run. The
                retry waits until the failed LLM is done with the request,
                with no time limit; if that LLM is stuck, the user speaking
                again drops the retry and the next turn goes to the new LLM.
                A speculative inference isn't retried: the turn that confirms
                it doesn't run inference again, so a failure during a
                speculative inference leaves that turn unanswered.
        """
        super().__init__(cast(list[FrameProcessor], llms), strategy_type)
        self._retry_on_failover = retry_on_failover
        self._requests = _ServiceSwitcherRequestTracker(self.strategy)
        # Ids of the cancel requests handed to inactive LLMs, which go no
        # further than the switcher.
        self._inactive_llm_cancels: deque[int] = deque(maxlen=100)

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        """Process a frame, syncing context tool handlers on all member LLMs.

        On an ``LLMContextFrame``, the handlers advertised in the context are
        synced on every member LLM — active or not — so that tools listed via
        ``LLMContext(tools=[...])`` keep working across service switches.

        This is needed because member LLMs sit behind per-branch filters: only the
        active LLM receives the context frame and would otherwise sync its handlers,
        leaving inactive LLMs out of step with the advertised tools.

        With ``retry_on_failover``, it also keeps the request being answered,
        until an interruption or the end of the pipeline makes it outdated.

        A client's answer to a client function call goes to the LLM that made
        the call, which may no longer be the active one if the switcher failed
        over while the call waited for the client.

        A request to cancel function calls also goes to each inactive LLM
        running one of them, since a call keeps running on the LLM that made it
        when the switcher moves to another.

        Args:
            frame: The frame to process.
            direction: The direction of frame flow.
        """
        if isinstance(frame, ClientFunctionCallResultFrame):
            caller = next(
                (
                    llm
                    for llm in self.llms
                    if llm._awaits_client_function_result(frame.tool_call_id)
                ),
                None,
            )
            if caller is not None and caller is not self.active_llm:
                await caller.queue_frame(frame, direction)
                return
        if self._retry_on_failover:
            if self._requests.should_drop_retry(frame):
                return
            self._update_tracked_request(frame, direction)
        await super().process_frame(frame, direction)
        if isinstance(frame, LLMContextFrame):
            self._sync_registered_tool_handlers(frame.context.tools)
        elif isinstance(frame, LLMCancelFunctionCallsFrame):
            await self._cancel_inactive_function_calls(frame, direction)

    async def _cancel_inactive_function_calls(
        self, frame: LLMCancelFunctionCallsFrame, direction: FrameDirection
    ):
        """Hand a cancel request to the inactive LLMs running the calls it lists.

        The active LLM receives the request through its branch.
        """
        for llm in self.llms:
            if llm is self.active_llm:
                continue
            running = {call.tool_call_id for call in llm.running_function_calls()}
            if running.isdisjoint(frame.tool_call_ids):
                continue
            request = replace(frame)
            self._inactive_llm_cancels.append(request.id)
            await llm.queue_frame(request, direction)

    async def push_frame(self, frame: Frame, direction: FrameDirection = FrameDirection.DOWNSTREAM):
        """Push a frame out of the switcher, retrying a failed request when enabled.

        With ``retry_on_failover``, an error that fails the switcher over from
        the LLM answering a request it hadn't answered yet sends that request
        to the new active LLM. A frame queued behind the request on the failed
        LLM holds the retry until that LLM is done with the request, so the
        end of its response doesn't reach the context aggregators after the
        new response has started.

        Args:
            frame: The frame to push.
            direction: The direction of frame flow.
        """
        if (
            isinstance(frame, LLMCancelFunctionCallsFrame)
            and frame.id in self._inactive_llm_cancels
        ):
            return

        if not self._retry_on_failover:
            await super().push_frame(frame, direction)
            return

        # The failed LLM is done with the request: send it to the new active LLM.
        if self._requests.is_failed_service_finished(frame):
            if request := self._requests.request_to_retry(frame):
                await self._resend_request(request)
            return

        if direction == FrameDirection.DOWNSTREAM and self._is_llm_answer(frame):
            self._requests.mark_request_answered()

        # When the frame is an error from the active LLM, the switcher fails over here.
        await super().push_frame(frame, direction)

        # If this error failed the request, wait for the failed LLM to finish it.
        if failed := self._requests.find_failed_request(frame):
            await self._requests.wait_until_failed_service_finishes(failed)

    def _update_tracked_request(self, frame: Frame, direction: FrameDirection):
        if isinstance(
            frame, (InterruptionFrame, UserTurnResponseCancelFrame, EndFrame, CancelFrame)
        ):
            self._requests.forget_request()
        elif isinstance(frame, LLMContextFrame):
            # Speculative inferences aren't retried. Confirming one doesn't run
            # inference again, so a failed speculation leaves the turn unanswered.
            if frame.speculation:
                self._requests.forget_request()
            else:
                self._requests.track_request(frame, direction)

    @staticmethod
    def _is_llm_answer(frame: Frame) -> bool:
        """Whether a frame from the LLM answers the request it is working on."""
        # An LLM's own text is an LLMTextFrame; another TextFrame is one it
        # only passed along.
        if isinstance(frame, LLMTextFrame):
            return bool(frame.text)
        return isinstance(
            frame, (FunctionCallsStartedFrame, OutputAudioRawFrame, LLMFullResponseEndFrame)
        )

    async def _resend_request(self, request: _ServiceSwitcherRequest):
        context = cast(LLMContextFrame, request.frame).context
        logger.debug(f"{self}: sending the failed request again, to {self.active_llm}")
        retry = LLMContextFrame(context=context)
        self._requests.remember_retry(retry, request)
        await self.queue_frame(retry, request.direction)

    def _sync_registered_tool_handlers(self, tools) -> None:
        """Sync the context's tool handlers on every member LLM.

        Args:
            tools: The advertised tools whose handlers should be synced on all
                member LLMs.
        """
        for llm in self.llms:
            llm._sync_registered_tool_handlers(tools)

    @property
    def llms(self) -> list[LLMService]:
        """Get the list of LLMs managed by this switcher.

        Returns:
            List of LLM services managed by this switcher.
        """
        return cast(list[LLMService], self.services)

    @property
    def active_llm(self) -> LLMService:
        """Get the currently active LLM.

        Returns:
            The currently active LLM service, or None if no LLM is active.
        """
        return cast(LLMService, self.strategy.active_service)

    async def run_inference(self, context: LLMContext, **kwargs) -> str | None:
        """Run a one-shot, out-of-band (i.e. out-of-pipeline) inference with the given LLM context, using the currently active LLM.

        Args:
            context: The LLM context containing conversation history.
            **kwargs: Additional arguments forwarded to the active LLM's run_inference
                (e.g. max_tokens, system_instruction).

        Returns:
            The LLM's response as a string, or None if no response is generated.
        """
        if self.active_llm:
            return await self.active_llm.run_inference(context=context, **kwargs)
        return None

    def register_function(
        self,
        function_name: str | None,
        handler: Any,
        *,
        cancel_on_interruption: bool | None = None,
        timeout_secs: float | None = None,
        cancellable_by_llm: bool | None = None,
    ):
        """Register a function handler for LLM function calls, on all LLMs, active or not.

        Args:
            function_name: The name of the function to handle. Use None to handle
                all function calls with a catch-all handler.
            handler: The function handler. Should accept a single FunctionCallParams
                parameter.
            cancel_on_interruption: Whether to cancel this function call when an
                interruption occurs. Defaults to ``None`` (fall back to the
                ``@tool_options`` decorator value on the handler, then to True).
            timeout_secs: Optional timeout in seconds for the function call.
            cancellable_by_llm: Whether the LLM may cancel this call while it runs,
                through the ``cancel_<name>`` tool advertised alongside it. Pair it
                with ``cancel_on_interruption=False``. Defaults to ``None`` (fall
                back to the ``@tool_options`` decorator value, then to False).
        """
        for llm in self.llms:
            llm.register_function(
                function_name=function_name,
                handler=handler,
                cancel_on_interruption=cancel_on_interruption,
                timeout_secs=timeout_secs,
                cancellable_by_llm=cancellable_by_llm,
            )

    @deprecated(
        "`LLMSwitcher.register_direct_function` is deprecated since 1.4.0 and will be removed "
        "in 2.0.0. Use `LLMContext(tools=[...])` instead."
    )
    def register_direct_function(
        self,
        handler: DirectFunction,
        *,
        cancel_on_interruption: bool | None = None,
        timeout_secs: float | None = None,
    ):
        """Register a direct function handler for LLM function calls, on all LLMs, active or not.

        .. deprecated:: 1.4.0
            Use :class:`LLMContext` with ``tools=[...]`` instead. Direct functions
            listed in the context are registered on every member LLM automatically
            — at session start, or push an :class:`LLMSetToolsFrame` to change tools
            mid-session. Will be removed in 2.0.0.

        Args:
            handler: The direct function to register. Must follow DirectFunction protocol.
            cancel_on_interruption: Whether to cancel this function call when an
                interruption occurs. Defaults to ``None`` (fall back to the
                ``@tool_options`` decorator value on the handler, then to True).
            timeout_secs: Optional timeout in seconds for the function call.
        """
        for llm in self.llms:
            llm._register_direct_function(
                handler=handler,
                cancel_on_interruption=cancel_on_interruption,
                timeout_secs=timeout_secs,
            )
