#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Context sync for realtime (speech-to-speech) LLM services."""

from __future__ import annotations

from typing import cast

from pipecat.frames.frames import (
    FunctionCallCancelFrame,
    FunctionCallResultFrame,
    LLMMessagesAppendFrame,
)
from pipecat.processors.aggregators import async_tool_messages
from pipecat.processors.aggregators.llm_context import LLMContext, LLMSpecificMessage
from pipecat.processors.frame_processor import FrameDirection
from pipecat.utils.base_object import BaseObject


class RealtimeContextSync(BaseObject):
    """Keeps a realtime provider's copy of the conversation in sync with ours.

    Background: a realtime provider keeps its own copy of the conversation,
    which it updates by itself as the user and the model speak. That gives our
    ``LLMContext`` a different job than it has in a cascade pipeline:

    - In a cascade pipeline, a frame such as ``LLMMessagesAppendFrame`` or
      ``FunctionCallResultFrame`` first changes the ``LLMContext``. An
      ``LLMContextFrame`` then carries the context to the LLM, which learns
      of the change when it next runs.
    - In a realtime pipeline, the ``LLMContext`` is a record the aggregators
      write after the fact, in the order things were said. The provider can
      answer from its own copy at any moment, so a change has to reach the
      provider right away, before the aggregators record it.

    That's where this class comes in: it keeps the provider's copy in sync,
    taking each change to the provider as the frame carrying it passes
    through the service.

    Where that matters:

    - The app appends a message while the bot is speaking. For example,
      :class:`~pipecat.pipeline.llm_with_backend.LLMWithBackend` appends the
      backend LLM's result when the backend finishes. The assistant
      aggregator records the message once the bot finishes speaking, but the
      user may speak before then, and the model needs the message to answer
      them.
    - A function returns a result. The assistant aggregator sits after the
      output transport, so it records the result only once the bot's queued
      speech has played. The provider needs the result as soon as the
      function returns.
    - The app appends a message without asking the model to answer. Nothing
      pushes a context frame for it, so a service that only read context
      frames would never receive it.

    Reading each change from its own frame also saves the service from
    guessing. A context frame doesn't say which messages the provider already
    heard as speech and which ones the app added. An
    ``LLMMessagesAppendFrame`` holds only what the app added.

    How a service uses this class: the service creates one and hands it each
    frame that changes the conversation, as the frame passes:

    - ``LLMContextFrame`` and ``LLMMessagesAppendFrame``, from
      ``process_frame``.
    - Its own ``FunctionCallResultFrame`` and ``FunctionCallCancelFrame``
      travelling downstream, from ``push_frame``.

    The service then passes the frame on. The assistant aggregator records
    the change in the ``LLMContext`` and decides when the model answers it.

    When the model answers a change: delivering a change and asking for a
    response to it are separate steps. This class delivers the change right
    away. When the change asks for a response, as an
    ``LLMMessagesAppendFrame`` with ``run_llm=True`` or a
    ``FunctionCallResultFrame`` does, the assistant aggregator decides when
    to ask for it, as it does in a cascade pipeline: when the frame reaches
    it, it pushes an ``LLMContextFrame`` upstream. In a realtime pipeline the
    provider already has the change by then, so that frame just means
    "respond now", and this class fires ``on_request_response``.

    The assistant aggregator's timing applies as usual:

    - It asks once for changes that arrive together.
    - It doesn't ask while the user is speaking.
    - It sits after the output transport, so a frame reaches it only after
      the bot has played the speech queued ahead of it. To have the model
      answer now, interrupt the bot first.

    What the service does: this class decides what each frame means for the
    provider's conversation. It leaves the provider-specific part, the actual
    sending, to the service, which it asks to act through the events below.
    The service's handler finishes before the frame travels on. The service
    checks that its session can take a change before it hands the frame over,
    so this class treats every frame it receives as delivered.

    Events triggered:

      - `on_seed_session`: The first context arrived. The service starts the
        session from it.
      - `on_append_messages`: The app appended messages. The service adds them
        to the provider's conversation without asking for an answer.
      - `on_send_function_call_result`: One of the service's function calls
        produced a result, intermediate or final. The service sends it.
      - `on_settle_function_call`: The context holds a result the service
        never sent, or the app cancelled the call. The service sends that
        result so the provider stops waiting on the call.
      - `on_request_response`: The assistant aggregator asked for a response.
        The service asks the provider for one.

    Example::

        context_sync = RealtimeContextSync()

        @context_sync.event_handler("on_append_messages")
        async def on_append_messages(context_sync, messages, run_llm):
            ...
    """

    def __init__(self, **kwargs):
        """Initialize the context sync.

        Args:
            **kwargs: Additional arguments passed to the parent class.
        """
        super().__init__(**kwargs)
        self._context: LLMContext | None = None
        # The ids of the function calls the provider has a final result or a
        # cancellation for.
        self._settled_function_calls: set[str] = set()
        self._has_unanswered_content = False
        self._register_event_handler("on_seed_session", sync=True)
        self._register_event_handler("on_append_messages", sync=True)
        self._register_event_handler("on_send_function_call_result", sync=True)
        self._register_event_handler("on_settle_function_call", sync=True)
        self._register_event_handler("on_request_response", sync=True)

    @property
    def context(self) -> LLMContext | None:
        """The context the session runs on, known once the first context frame arrives."""
        return self._context

    @property
    def has_unanswered_content(self) -> bool:
        """Whether the provider holds content it hasn't answered yet."""
        return self._has_unanswered_content

    def response_started(self):
        """Record that the provider started a response.

        The response answers everything the provider holds, so the provider
        has no unanswered content.
        """
        self._has_unanswered_content = False

    def session_ended(self):
        """Forget the settled function calls: a new session knows none of their ids."""
        self._settled_function_calls = set()

    async def handle_context(self, context: LLMContext, direction: FrameDirection):
        """Seed the session from its first context, or request a response.

        A context frame travelling upstream comes from the assistant
        aggregator, which is asking the model to answer what the provider has
        received since its last response.

        Args:
            context: The context the frame carries.
            direction: The direction the frame is travelling.
        """
        seeding = self._context is None
        self._context = context
        if seeding:
            await self.settle_context_function_calls(send_new_results=False)
            await self._call_event_handler("on_seed_session")
            return
        await self.settle_context_function_calls(send_new_results=True)
        if direction == FrameDirection.UPSTREAM and self._has_unanswered_content:
            await self._call_event_handler("on_request_response")

    async def handle_messages_append(self, frame: LLMMessagesAppendFrame):
        """Add appended messages to the provider's conversation, without asking for an answer.

        If the append asks to run, the assistant aggregator pushes a context
        frame upstream when it is the model's turn, and :meth:`handle_context`
        requests the response then.

        Args:
            frame: The append passing through the service.
        """
        await self._call_event_handler("on_append_messages", frame.messages, frame.run_llm)
        self._has_unanswered_content = True

    async def handle_function_call_result(self, frame: FunctionCallResultFrame):
        """Send the provider a result from one of the service's function calls.

        A final result settles the call. An intermediate result leaves it open
        for the results that follow.

        Args:
            frame: The result the service is pushing downstream.
        """
        await self._call_event_handler("on_send_function_call_result", frame)
        if frame.properties is None or frame.properties.is_final:
            self._settled_function_calls.add(frame.tool_call_id)
        self._has_unanswered_content = True

    async def handle_function_call_cancel(self, frame: FunctionCallCancelFrame):
        """Tell the provider a function call was cancelled, so it stops waiting for a result.

        Args:
            frame: The cancellation the service is pushing downstream.
        """
        await self._call_event_handler("on_settle_function_call", frame.tool_call_id, "CANCELLED")
        self._settled_function_calls.add(frame.tool_call_id)

    async def settle_context_function_calls(self, *, send_new_results: bool):
        """Settle every function call that has a result in the context.

        :meth:`handle_function_call_result` sends most results as their frames
        pass. This method covers the rest: results already in the context when
        a session starts, and results that reached the context without their
        frame passing through this class.

        Args:
            send_new_results: Whether to send the results it finds. False when
                a session starts, because the session's opening context
                already includes them.
        """
        assert self._context is not None

        for message in self._context.get_messages():
            # LLMSpecificMessages are opaque provider-specific payloads, not
            # standard tool-result messages.
            if isinstance(message, LLMSpecificMessage):
                continue

            # Async-tool messages live alongside regular tool messages in the
            # context. Only a final result settles a call. The provider issued
            # the call itself, so a "started" message needs nothing, and
            # handle_function_call_result already sent any intermediate result.
            async_payload = async_tool_messages.parse_message(message)
            if async_payload is not None:
                if async_payload.kind == "final":
                    await self._settle_function_call(
                        async_payload.tool_call_id, async_payload.result, send=send_new_results
                    )
                continue

            if message.get("role") == "tool" and message.get("content") != "IN_PROGRESS":
                tool_call_id = message.get("tool_call_id")
                if tool_call_id:
                    await self._settle_function_call(
                        tool_call_id,
                        cast(str | None, message.get("content")),
                        send=send_new_results,
                    )

    async def _settle_function_call(self, tool_call_id: str, result: str | None, *, send: bool):
        if tool_call_id in self._settled_function_calls:
            return
        if send:
            self._has_unanswered_content = True
            await self._call_event_handler("on_settle_function_call", tool_call_id, result)
        self._settled_function_calls.add(tool_call_id)
