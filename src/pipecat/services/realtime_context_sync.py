#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Context sync for realtime (speech-to-speech) LLM services."""

from __future__ import annotations

import copy
import json
from collections.abc import Collection

from loguru import logger

from pipecat.frames.frames import (
    Frame,
    FunctionCallCancelFrame,
    FunctionCallResultFrame,
    LLMContextFrame,
    LLMContextRealtimeAttachFrame,
    LLMContextRealtimeMessageWrittenFrame,
    LLMMessagesAppendFrame,
    LLMMessagesTransformFrame,
    LLMMessagesUpdateFrame,
)
from pipecat.processors.aggregators import async_tool_messages
from pipecat.processors.aggregators.llm_context import (
    LLMContext,
    LLMContextMessage,
    LLMSpecificMessage,
)
from pipecat.processors.aggregators.llm_context_realtime_patch import (
    LLMContextRealtimePatch,
    LLMContextRealtimePatchInsertion,
)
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

    How a service uses this class: the service creates one and hands it
    every frame, and this class acts on the ones that change the
    conversation:

    - From ``process_frame``, the service hands over each frame it processes
      (:meth:`handle_frame`). This class acts on ``LLMContextFrame``,
      ``LLMMessagesAppendFrame``, ``LLMMessagesUpdateFrame`` and
      ``LLMMessagesTransformFrame``, and on the two frames described below
      that the aggregators send it, ``LLMContextRealtimeAttachFrame`` and
      ``LLMContextRealtimeMessageWrittenFrame``.
    - From ``push_frame``, the service hands over each frame it pushes
      (:meth:`handle_pushed_frame`). This class acts on the service's own
      ``FunctionCallResultFrame`` and ``FunctionCallCancelFrame`` travelling
      downstream.

    The service then passes the frame on. The assistant aggregator records
    the change in the ``LLMContext`` and decides when the model answers it.

    A context frame after the first one brings the provider no messages:
    this class reads it as a request for a response. So a message that code
    writes straight into the ``LLMContext``, a function call's result
    included, doesn't reach the provider.

    How the ``LLMContext`` catches up: for an ``LLMMessagesAppendFrame``, an
    ``LLMMessagesUpdateFrame`` or an ``LLMMessagesTransformFrame``, this class
    works out which messages the frame removes and adds, and puts that on the
    frame as an
    :class:`~pipecat.processors.aggregators.llm_context_realtime_patch.LLMContextRealtimePatch`.
    The assistant aggregator applies the patch when the frame reaches it.
    Until then the ``LLMContext`` is behind, so this class works out each
    change from the ``LLMContext`` plus the patches the context has yet to
    apply. Each change then acts on the result of the changes before it, as
    it does in a cascade pipeline. For example, with the context at
    ``[A, B]`` and the bot in the middle of a reply ``R``:

    - An update to ``[X]`` passes the service. Its patch removes ``A`` and
      ``B`` and adds ``X``.
    - An update to ``[Y]`` passes next. This class works it out from ``[X]``,
      so its patch removes ``X`` and adds ``Y``.
    - The bot finishes, and the assistant aggregator records ``R`` and then
      applies both patches. The context ends as ``[Y, R]``.

    :attr:`current_context` gives the service the same view, the
    ``LLMContext`` plus the patches it has yet to apply, to read the
    conversation from when it sets up a session.

    Before the session is seeded: the service starts its session from the
    first ``LLMContextFrame``, which is what seeds it, and an update or a
    transform can pass the service before that. The user aggregator sends
    the context ahead of time, in an ``LLMContextRealtimeAttachFrame``,
    when the service announces itself. The service hands that frame over
    too, and until the session is seeded this class works each change out
    from the context it brought.

    A frame that carries a patch can't be dropped by an interruption: the
    conversation already has its change, and the ``LLMContext`` still needs
    it. This class handles such a frame once. A frame pushed upstream from
    after the service passes the service on its way up and again when the
    user aggregator sends it back down, and its patch says it has already
    been handled.

    Making an update or a transform at the provider: once the service has set
    up the provider's conversation (:meth:`conversation_set_up`), this class
    also makes the patch's removals and insertions there. A provider's
    conversation is a list of items, called provider items here. Each has an
    id, and the provider removes and inserts items by id. So the service tells
    this class the id of each provider item it creates and the context
    messages that item stands for (:meth:`record_provider_item`), and this
    class turns a patch into ``on_delete_provider_item`` and
    ``on_insert_message`` events.

    What the user and the bot said is in provider items the provider creates,
    and an LLM aggregator writes it to the context later. The service puts
    each item's id on the transcripts and the text it pushes
    (``TextFrame.llm_provider_item_id``), and the aggregator that writes a
    message from them sends back an ``LLMContextRealtimeMessageWrittenFrame``
    naming the message and its items.

    The id travels on the text because the aggregators decide how text becomes
    messages. Several transcripts can become one message, and one reply can be
    written as two messages when something arrives in the middle of it, such
    as an image from the user. A message's items are the ones named by the
    text it was written from, however that text was divided. A processor
    between the service and an aggregator that builds new text frames from the
    service's has to carry the id across, as ``TTSService`` does for the text
    it speaks.

    The service also reports the item for something the user said as soon as
    the provider creates it (:meth:`record_user_speech_provider_item`),
    because an edit can arrive before the turn's message is written. One that
    removes the conversation's last message, as a reset does, deletes that
    item too.

    The messages of a function call are written to the context by the
    assistant aggregator, so the service can't name them when it records the
    call's provider items. It records those items by the call's id
    (:meth:`record_function_call_provider_item`), and this class finds the
    call's messages in the conversation by that id. A call's messages are
    removed at the provider together or not at all. A service that gives the
    messages of a function call items of their own when a frame adds them
    records those items the same way.

    A patch is made at the provider whole or not at all. Before sending
    anything, this class checks that it knows an item for every message the
    patch removes and for every message it inserts after, and that the
    service handles the events. If it can't make the whole patch, it sends
    nothing and logs a warning that the provider's conversation is unchanged.
    The ``LLMContext`` gets the whole patch either way. A service whose
    provider can't remove or insert items handles neither event. Such a
    service still gets the messages a patch adds at the end of the
    conversation, through ``on_append_messages``.

    Some context messages have no provider item. A service makes none for a
    message with no text, for example, and the provider never gets the
    messages of a patch that changed the ``LLMContext`` only. This class notes
    both: the messages the service has handled and recorded no item for, and
    the messages such a patch added. Removing one changes nothing at the
    provider, and a message added after one goes after the item before it.
    Messages that a patch adds on either side of such a message go after that
    same item, in the context's order. Any other message this class knows no
    item for, such as one that code wrote straight into the ``LLMContext``, is
    different: its item may exist, so a patch that touches it isn't made.

    A system message at the start of the context is a deprecated way to give
    a session its instructions, which ``system_instruction`` on the LLM
    service sets. So a system message that a patch puts at the start of the
    context gets no provider item: the rest of the patch is made, and this
    class logs a warning that the provider doesn't get the message.

    Some providers change other items when an item between them is deleted. A
    service with such a provider says so when it creates this class
    (``removes_from_end_only=True``). This class then makes a patch's removals
    at the provider only when they are the last messages of the conversation,
    and deletes their items last to first, so no deleted item has a later one.
    It goes by the messages it knows: an item it has no message for, such as
    a reply still being spoken, can still follow an item it deletes.

    Some providers insert an item after another one and have no way to put an
    item first. A service with such a provider says so when it creates this
    class (``inserts_after_an_item_only=True``). A patch that adds a message
    ahead of every item the conversation keeps then changes the
    ``LLMContext`` only. While the conversation holds no items its start is
    also its end, and the service adds the message there.

    Some providers can't add a message in every role once a session has
    started. One that takes text from the user's side only gets a system or
    developer message as a user message from its service, and an assistant
    message sent that way would read as the user's words. A service with such
    a provider names the roles the provider can't add when it creates this
    class (``cannot_add_roles={"assistant"}``). Once the provider's
    conversation is set up, an append, an update or a transform that adds a
    message in one of those roles changes the ``LLMContext`` only, and this
    class logs a warning that says so.

    A transform runs on a copy of the messages. That lets this class see a
    message the transform changed in place, and keeps the ``LLMContext`` as
    it is until the assistant aggregator applies the patch. So a transform
    that picks out a message by checking for a particular object won't find
    it, and each transform copies every message once.

    When the model answers a change: delivering a change and asking for a
    response to it are separate steps. This class delivers the change right
    away. When the change asks for a response, as an
    ``LLMMessagesAppendFrame`` with ``run_llm=True`` or a
    ``FunctionCallResultFrame`` does, the assistant aggregator decides when
    to ask for it, as it does in a cascade pipeline: when the frame reaches
    it, it pushes an ``LLMContextFrame`` upstream. In a realtime pipeline the
    provider already has the change by then, so that frame just means
    "respond now", and this class fires ``on_request_response``. A change
    that the provider doesn't take, and that changes the ``LLMContext`` only,
    leaves the provider nothing new to answer, so this class asks for no
    response to it.

    The assistant aggregator's timing applies as usual:

    - It asks once for changes that arrive together.
    - It doesn't ask while the user is speaking.
    - It sits after the output transport, so a frame reaches it only after
      the bot has played the speech queued ahead of it. To have the model
      answer now, interrupt the bot first.

    Some providers answer a function call result by themselves, without being
    asked. A service with such a provider says so when it creates this class
    (``function_call_results_trigger_response=True``), and a result then leaves
    nothing for ``on_request_response`` to ask about.

    What the service does: this class decides what each frame means for the
    provider's conversation. It leaves the provider-specific part, the actual
    sending, to the service, which it asks to act through the events below.
    The service's handler finishes before the frame travels on. The service
    hands over every frame it sees, whatever state its session is in, and its
    handler sends what the session can take. A session that isn't set up yet
    starts from :attr:`current_context`, which holds the change.

    Event handlers available:

      - `on_seed_session`: The first context arrived. The service starts the
        session from :attr:`current_context`.
      - `on_append_messages`: The app appended messages, or an update or a
        transform added messages at the end of the conversation and the
        service handles no `on_insert_message`. The service adds them to the
        end of the provider's conversation without asking for an answer.
      - `on_send_function_call_result`: One of the service's function calls
        produced a result. The service sends it. The handler gets the call's
        id, the result as a string, whether the result is final or an
        intermediate one, and whether the result asks the model to respond.
      - `on_cancel_function_call`: One of the service's function calls was
        cancelled. The service tells the provider, so that it stops waiting
        for a result. The handler gets the call's id and whether the
        cancellation asks the model to respond, which only a call cancelled
        by its own timeout does.
      - `on_request_response`: The assistant aggregator asked for a response.
        The service asks the provider for one.
      - `on_delete_provider_item`: An update or a transform removed the
        messages a provider item stands for. The service deletes the item
        from the provider's conversation. A function call whose items are
        deleted gets no `on_send_function_call_result` or
        `on_cancel_function_call` until an item is recorded for it again,
        unless ``deleted_function_calls_need_results`` is True.
      - `on_insert_message`: An update or a transform inserted a message. The
        service creates a provider item for it after the item whose id it is
        given, or at the start of the conversation when that id is None, and
        records the new item with :meth:`record_provider_item`.

    Example::

        context_sync = RealtimeContextSync(service_name=self.name)

        @context_sync.event_handler("on_append_messages")
        async def on_append_messages(context_sync, messages, run_llm):
            ...
    """

    def __init__(
        self,
        *,
        service_name: str,
        function_call_results_trigger_response: bool = False,
        removes_from_end_only: bool = False,
        inserts_after_an_item_only: bool = False,
        cannot_add_roles: Collection[str] = (),
        deleted_function_calls_need_results: bool = False,
        **kwargs,
    ):
        """Initialize the context sync.

        Args:
            service_name: The name of the service, which the warnings this
                class logs open with.
            function_call_results_trigger_response: Whether the provider
                starts a response by itself when it receives a function call
                result. When False, a result is unanswered content, which
                the provider answers once the service requests a response.
            removes_from_end_only: Whether the provider's conversation can
                only lose its last items safely. When True, an update or a
                transform that removes a message from anywhere else changes
                the context only.
            inserts_after_an_item_only: Whether the provider can only insert
                an item after another one. When True, an update or a
                transform that adds a message ahead of every item the
                conversation keeps changes the context only.
            cannot_add_roles: The roles of the messages the provider's
                conversation can't gain once it is set up, such as
                ``{"assistant"}``. An append, an update or a transform that
                adds a message in one of them changes the context only.
            deleted_function_calls_need_results: Whether the provider still
                needs the result of a function call whose items an edit
                deleted. When False, such a call gets neither its result nor
                its cancellation.
            **kwargs: Additional arguments passed to the parent class.
        """
        super().__init__(**kwargs)
        self._service_name = service_name
        self._function_call_results_trigger_response = function_call_results_trigger_response
        self._removes_from_end_only = removes_from_end_only
        self._inserts_after_an_item_only = inserts_after_an_item_only
        self._cannot_add_roles = frozenset(cannot_add_roles)
        self._deleted_function_calls_need_results = deleted_function_calls_need_results
        self._context: LLMContext | None = None
        # The context as an LLMContextRealtimeAttachFrame brought it, to work
        # out a change that passes before the session is seeded.
        self._attached_context: LLMContext | None = None
        self._has_unanswered_content = False
        # The patches this class put on frames that the context has yet to
        # apply, oldest first.
        self._unapplied_patches: list[LLMContextRealtimePatch] = []
        # Whether the provider holds the conversation, for an update or a
        # transform to change.
        self._conversation_set_up = False
        # What each provider item stands for, by item id, in the order the
        # service recorded them: context messages, or the id of the function
        # call whose messages it stands for. An item for something the user
        # said stands for no message until an aggregator writes the turn.
        self._provider_items: dict[str, list[LLMContextMessage] | str] = {}
        # The items for something the user said that an update deleted before
        # an aggregator wrote the turn's message.
        self._deleted_user_speech_item_ids: set[str] = set()
        self._deleted_function_call_ids: set[str] = set()
        # The context messages known to have no provider item: the ones the
        # service has handled and recorded none for, and the ones a patch
        # added to the context only.
        self._messages_without_provider_item: list[LLMContextMessage] = []
        self._register_event_handler("on_seed_session", sync=True)
        self._register_event_handler("on_append_messages", sync=True)
        self._register_event_handler("on_send_function_call_result", sync=True)
        self._register_event_handler("on_cancel_function_call", sync=True)
        self._register_event_handler("on_request_response", sync=True)
        self._register_event_handler("on_delete_provider_item", sync=True)
        self._register_event_handler("on_insert_message", sync=True)

    @property
    def recorded_context(self) -> LLMContext | None:
        """The ``LLMContext`` the pipeline records the conversation in.

        Known once the first context frame arrives. It trails this service:
        the assistant aggregator applies a context edit when the edit's frame
        reaches it, after the speech queued ahead of the frame has played.
        """
        return self._context

    @property
    def current_context(self) -> LLMContext | None:
        """The context, ahead of the record by the edits this service has already handled.

        Read the conversation from here, for example to set up a session.
        Each read returns a new ``LLMContext``, so write to
        :attr:`recorded_context`.
        """
        if self._context is None:
            return None
        return LLMContext(
            messages=self._current_messages(self._context),
            tools=self._context.tools,
            tool_choice=self._context.tool_choice,
        )

    @property
    def has_unanswered_content(self) -> bool:
        """Whether the provider holds content it hasn't answered yet."""
        return self._has_unanswered_content

    @property
    def conversation_is_set_up(self) -> bool:
        """Whether the provider holds the conversation, so the service can make changes to it."""
        return self._conversation_set_up

    def response_started(self):
        """Record that the provider started a response.

        The response answers everything the provider holds, so the provider
        has no unanswered content.
        """
        self._has_unanswered_content = False

    def conversation_set_up(self):
        """Record that the service has set up the provider's conversation.

        The service calls this once it has sent the provider the messages of
        :attr:`current_context`. From then on, this class makes each update
        and transform in the provider's conversation.
        """
        self._conversation_set_up = True
        if self._context is not None:
            self._note_messages_without_provider_item(self._current_messages(self._context))

    def session_ended(self):
        """Forget what belonged to the session: a new session has none of its ids or items."""
        self._conversation_set_up = False
        self._provider_items = {}
        self._deleted_user_speech_item_ids = set()
        self._deleted_function_call_ids = set()
        self._messages_without_provider_item = []

    def record_provider_item(self, item_id: str, message: LLMContextMessage):
        """Record a context message a provider item stands for.

        A provider item is an item of the provider's conversation. The service
        calls this for each context message it creates one from, and an item
        stands for every message recorded for it. This class reads the record
        to make an update or a transform at the provider.

        Args:
            item_id: The provider's id for the item.
            message: A message the item stands for.
        """
        messages = self._provider_items.get(item_id)
        self._provider_items[item_id] = [
            *(messages if isinstance(messages, list) else []),
            message,
        ]

    def record_function_call_provider_item(self, item_id: str, tool_call_id: str):
        """Record a provider item that belongs to a function call.

        The service calls this for each provider item of a function call the
        model makes: the call itself and each of its results. The item stands
        for the call's messages in the context, which carry the call's id.

        Args:
            item_id: The provider's id for the item.
            tool_call_id: The id of the function call.
        """
        self._provider_items[item_id] = tool_call_id
        self._deleted_function_call_ids.discard(tool_call_id)

    def record_user_speech_provider_item(self, item_id: str):
        """Record a provider item for something the user said, ahead of the turn's message.

        The provider creates the item when the user stops speaking. An
        aggregator writes the turn's message to the context later, once the
        transcript has arrived, and an
        ``LLMContextRealtimeMessageWrittenFrame`` then says which message the
        item stands for. A service whose provider deletes items calls this
        when the provider reports the item. An ``LLMMessagesUpdateFrame`` or an
        ``LLMMessagesTransformFrame`` that arrives in between deletes the item
        when it removes the conversation's last message, which the item
        follows. An edit that keeps the last message leaves the item.

        The case this is for: a function call's handler resets the context,
        and the model made the call the moment the user asked, without
        speaking first. The user's request is an item at the provider and no
        message in the context yet. If the reset left it there, the model
        would read the request again after the reset and make the same call
        again, in a loop.

        Args:
            item_id: The provider's id for the item.
        """
        self._provider_items.setdefault(item_id, [])

    async def handle_frame(self, frame: Frame, direction: FrameDirection):
        """Act on a frame the service is processing, if it changes the conversation.

        The service calls this from its ``process_frame()`` for every frame,
        after ``super().process_frame()`` and before it pushes the frame on.

        Args:
            frame: The frame the service is processing.
            direction: The direction the frame is travelling.
        """
        if isinstance(frame, LLMContextFrame):
            await self._handle_context(frame.context, direction)
        elif isinstance(frame, LLMContextRealtimeAttachFrame):
            self._handle_attached_context(frame)
        elif isinstance(frame, LLMContextRealtimeMessageWrittenFrame):
            self._handle_message_written(frame)
        elif isinstance(frame, LLMMessagesAppendFrame):
            await self._handle_messages_append(frame)
        elif isinstance(frame, LLMMessagesUpdateFrame):
            await self._handle_messages_update(frame)
        elif isinstance(frame, LLMMessagesTransformFrame):
            await self._handle_messages_transform(frame)

    async def handle_pushed_frame(self, frame: Frame, direction: FrameDirection):
        """Act on a frame the service is pushing, if it is a function call's outcome.

        The service calls this from its ``push_frame()`` for every frame,
        before ``super().push_frame()``. The base service broadcasts a
        function call's result or cancellation in both directions, and this
        acts on the copy travelling downstream.

        Args:
            frame: The frame the service is pushing.
            direction: The direction the frame is travelling.
        """
        if direction != FrameDirection.DOWNSTREAM:
            return
        if isinstance(frame, FunctionCallResultFrame):
            await self._handle_function_call_result(frame)
        elif isinstance(frame, FunctionCallCancelFrame):
            await self._handle_function_call_cancel(frame)

    def _handle_message_written(self, frame: LLMContextRealtimeMessageWrittenFrame):
        """Record the provider items a message was written from.

        An LLM aggregator writes what the user or the bot said to the context
        after the provider has the items for it, and pushes this frame to say
        which items those are. A provider item stands for every message
        written from it.

        A message written from items that an update has deleted (see
        :meth:`record_user_speech_provider_item`) is noted as one with no
        provider item.

        Args:
            frame: The frame from the aggregator that wrote the message.
        """
        deleted_item_ids = self._deleted_user_speech_item_ids.intersection(frame.provider_item_ids)
        for item_id in frame.provider_item_ids:
            if item_id not in deleted_item_ids:
                self.record_provider_item(item_id, frame.message)
        if deleted_item_ids:
            self._deleted_user_speech_item_ids -= deleted_item_ids
            if len(deleted_item_ids) == len(set(frame.provider_item_ids)):
                self._messages_without_provider_item.append(frame.message)

    def _handle_attached_context(self, frame: LLMContextRealtimeAttachFrame):
        """Keep the context the user aggregator sends ahead of the session's first context frame.

        Until the session is seeded, :meth:`_handle_messages_update` and
        :meth:`_handle_messages_transform` work each change out from it.

        Args:
            frame: The frame passing through the service.
        """
        self._attached_context = frame.context

    async def _handle_context(self, context: LLMContext, direction: FrameDirection):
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
            await self._call_event_handler("on_seed_session")
            return
        if direction == FrameDirection.UPSTREAM and self._has_unanswered_content:
            await self._call_event_handler("on_request_response")

    async def _handle_messages_append(self, frame: LLMMessagesAppendFrame):
        """Add appended messages to the provider's conversation, without asking for an answer.

        If the append asks to run, the assistant aggregator pushes a context
        frame upstream when it is the model's turn, and :meth:`_handle_context`
        requests the response then.

        Args:
            frame: The append passing through the service.
        """
        if frame.realtime_patch is not None:
            # Handled on an earlier pass through the service.
            return
        self._attach_patch(frame, LLMContextRealtimePatch(appends=frame.messages))
        try:
            self._check_provider_takes(frame.messages)
        except _ConversationEditError as e:
            self._warn_context_only(frame, e)
        else:
            await self._append_messages(frame.messages, frame.run_llm)
            self._has_unanswered_content = True

    async def _handle_messages_update(self, frame: LLMMessagesUpdateFrame):
        """Work out which messages an update removes and adds, for the context to apply.

        Before the session is seeded, the change is worked out from the
        context an ``LLMContextRealtimeAttachFrame`` brought. A service that
        has received neither context has no conversation to work the change
        out from, and the frame travels on without a patch.

        Args:
            frame: The update passing through the service.
        """
        context = self._context or self._attached_context
        if frame.realtime_patch is not None or context is None:
            return
        messages = self._current_messages(context)
        patch = LLMContextRealtimePatch.from_diff(messages, frame.messages)
        self._attach_patch(frame, patch)
        if await self._edit_conversation(frame, patch, messages):
            self._has_unanswered_content = True

    async def _handle_messages_transform(self, frame: LLMMessagesTransformFrame):
        """Work out which messages a transform removes and adds, for the context to apply.

        Before the session is seeded, the change is worked out from the
        context an ``LLMContextRealtimeAttachFrame`` brought. A service that
        has received neither context has no conversation to work the change
        out from, and the frame travels on without a patch.

        Args:
            frame: The transform passing through the service.
        """
        context = self._context or self._attached_context
        if frame.realtime_patch is not None or context is None:
            return
        messages = self._current_messages(context)
        new_messages = frame.transform(copy.deepcopy(messages))
        patch = LLMContextRealtimePatch.from_diff(messages, new_messages)
        self._attach_patch(frame, patch)
        if await self._edit_conversation(frame, patch, messages):
            self._has_unanswered_content = True

    async def _handle_function_call_result(self, frame: FunctionCallResultFrame):
        """Send the provider a result from one of the service's function calls.

        Args:
            frame: The result the service is pushing downstream.
        """
        if frame.tool_call_id in self._deleted_function_call_ids:
            return
        properties = frame.properties
        result = (
            json.dumps(frame.result, ensure_ascii=False)
            if frame.result is not None
            else "COMPLETED"
        )
        is_final = properties.is_final if properties else True
        run_llm = properties.run_llm if properties else None
        if run_llm is None:
            run_llm = frame.run_llm if frame.run_llm is not None else True
        await self._call_event_handler(
            "on_send_function_call_result", frame.tool_call_id, result, is_final, run_llm
        )
        if not self._function_call_results_trigger_response:
            self._has_unanswered_content = True

    async def _handle_function_call_cancel(self, frame: FunctionCallCancelFrame):
        """Tell the provider a function call was cancelled, so it stops waiting for a result.

        A cancellation is content for the model to answer, as a result is. A
        call cancelled by its own timeout asks the LLM to run, so that the
        model can tell the user the call didn't complete.

        Args:
            frame: The cancellation the service is pushing downstream.
        """
        if frame.tool_call_id in self._deleted_function_call_ids:
            return
        if not self._function_call_results_trigger_response:
            self._has_unanswered_content = True
        await self._call_event_handler("on_cancel_function_call", frame.tool_call_id, frame.run_llm)

    def _attach_patch(
        self,
        frame: LLMMessagesAppendFrame | LLMMessagesUpdateFrame | LLMMessagesTransformFrame,
        patch: LLMContextRealtimePatch,
    ):
        frame.realtime_patch = patch
        # The frame has to reach the assistant aggregator, or the context
        # never gets the change.
        frame.interruptible = False
        self._unapplied_patches.append(patch)

    def _current_messages(self, context: LLMContext) -> list[LLMContextMessage]:
        """List a context's messages with the patches it has yet to apply."""
        self._unapplied_patches = [
            patch
            for patch in self._unapplied_patches
            if not context.has_applied_realtime_patch(patch)
        ]
        messages = list(context.get_messages())
        for patch in self._unapplied_patches:
            patch.apply(messages)
        return messages

    async def _edit_conversation(
        self,
        frame: LLMMessagesUpdateFrame | LLMMessagesTransformFrame,
        patch: LLMContextRealtimePatch,
        messages: list[LLMContextMessage],
    ) -> bool:
        """Make a patch in the provider's conversation, whole or not at all.

        Args:
            frame: The update or transform the patch is for.
            patch: The patch.
            messages: The conversation's messages before the patch.

        Returns:
            Whether the provider's conversation has the patch's change, or will
            have it once the service sets the conversation up. False when the
            patch changes the context only.
        """
        if not self._conversation_set_up:
            # The service sets the conversation up from current_context, which
            # holds the patch's change.
            return True

        kept_messages = [m for m in messages if not _holds(patch.removals, m)]
        # A system message the patch puts at the start of the context gets no
        # provider item: `system_instruction` on the LLM service is what sets
        # a session's instructions.
        opening_system_message = _opening_system_message(patch)
        insertions = [
            LLMContextRealtimePatchInsertion(
                after=insertion.after,
                messages=[m for m in insertion.messages if m is not opening_system_message],
            )
            for insertion in patch.insertions
        ]
        insertions = [insertion for insertion in insertions if insertion.messages]
        appended_messages: list[LLMContextMessage] = []
        if not self._has_handler("on_insert_message"):
            # A service that inserts nothing still takes the messages the
            # patch adds at the end of the conversation, as appended ones.
            end_insertion = _insertion_at_end(insertions, kept_messages)
            if end_insertion is not None:
                insertions = [i for i in insertions if i is not end_insertion]
                appended_messages = end_insertion.messages

        item_messages = self._item_messages_in(messages)
        try:
            self._check_provider_takes(
                [message for insertion in patch.insertions for message in insertion.messages]
            )
            item_ids = self._items_to_delete(patch, messages, kept_messages, item_messages)
            user_speech_item_ids: list[str] = []
            if messages and not _holds(kept_messages, messages[-1]):
                # What the user said that the context has yet to record
                # follows the conversation's last message. An edit that
                # removes that message deletes it too: after a reset from a
                # function call's handler, the model mustn't find the request
                # that asked for the reset still there. An edit that keeps the
                # last message, such as one that adds a note after it, keeps
                # what follows it. These are the conversation's newest items,
                # so they go first.
                user_speech_item_ids = [
                    item_id
                    for item_id, stands_for in self._provider_items.items()
                    if stands_for == []
                ][::-1]
                item_ids = [*user_speech_item_ids, *item_ids]
            previous_item_ids = [
                self._item_to_insert_after(insertion.after, kept_messages, item_messages)
                for insertion in insertions
            ]
            if (
                self._inserts_after_an_item_only
                and None in previous_item_ids
                and any(item_id not in item_ids for item_id in self._provider_items)
            ):
                raise _ConversationEditError(
                    "this service can't add messages at the start of the provider's conversation"
                )
        except _ConversationEditError as e:
            self._warn_context_only(frame, e)
            # The context gets the messages the patch adds, and the provider
            # doesn't.
            added_messages = [
                message for insertion in patch.insertions for message in insertion.messages
            ]
            self._messages_without_provider_item.extend(added_messages)
            return False
        finally:
            # The context loses the patch's removals either way.
            self._messages_without_provider_item = [
                message
                for message in self._messages_without_provider_item
                if not _holds(patch.removals, message)
            ]

        if opening_system_message is not None:
            self._warn_opening_system_message_not_sent(frame)
            self._messages_without_provider_item.append(opening_system_message)

        for item_id in item_ids:
            await self._call_event_handler("on_delete_provider_item", item_id)
            stands_for = self._provider_items.pop(item_id)
            if isinstance(stands_for, str) and not self._deleted_function_calls_need_results:
                self._deleted_function_call_ids.add(stands_for)
        self._deleted_user_speech_item_ids.update(user_speech_item_ids)
        # Where the messages inserted after each item end. Two insertions on
        # either side of a message the service made no item for are both to
        # follow the item before that message. The second one follows the
        # first one's last item, so the provider gets them in the context's
        # order.
        end_of_insertions_after: dict[str | None, str | None] = {}
        for insertion, insert_after_item_id in zip(insertions, previous_item_ids):
            previous_item_id = end_of_insertions_after.get(
                insert_after_item_id, insert_after_item_id
            )
            for message in insertion.messages:
                await self._call_event_handler("on_insert_message", message, previous_item_id)
                # The next message of the group follows this one's item. A
                # message the service made no item for leaves the place as it is.
                item_id = self._item_recorded_for(message)
                if item_id is None:
                    self._messages_without_provider_item.append(message)
                previous_item_id = item_id or previous_item_id
            end_of_insertions_after[insert_after_item_id] = previous_item_id
        if appended_messages:
            await self._append_messages(appended_messages, frame.run_llm)
        return True

    async def _append_messages(self, messages: list[LLMContextMessage], run_llm: bool | None):
        """Have the service add messages to the end of the provider's conversation."""
        await self._call_event_handler("on_append_messages", messages, run_llm)
        if self._conversation_set_up:
            self._note_messages_without_provider_item(messages)

    def _note_messages_without_provider_item(self, messages: list[LLMContextMessage]):
        """Note which of the messages the service has just handled it recorded no item for."""
        item_messages = self._item_messages_in(messages)
        self._messages_without_provider_item.extend(
            message for message in messages if not item_messages.items_of(message)
        )

    def _check_provider_takes(self, messages: list[LLMContextMessage]):
        """Check that the provider's conversation can gain messages a frame adds.

        Before the conversation is set up there is nothing to check: the
        service sets it up from :attr:`current_context`, each message in its
        own role.

        Args:
            messages: The messages the frame adds.

        Raises:
            _ConversationEditError: If the provider's conversation can't gain
                one of them.
        """
        if not self._conversation_set_up:
            return
        for message in messages:
            role = None if isinstance(message, LLMSpecificMessage) else message.get("role")
            if role in self._cannot_add_roles:
                article = "an" if role == "assistant" else "a"
                raise _ConversationEditError(
                    f"this service can't add {article} {role} message to the provider's "
                    "conversation"
                )

    def _warn_opening_system_message_not_sent(
        self, frame: LLMMessagesUpdateFrame | LLMMessagesTransformFrame
    ):
        logger.warning(
            f"{self._service_name}: {frame.name} puts a system message at the start of the "
            "context, which the provider doesn't get. A system message at the start of the "
            "context is deprecated: set a session's instructions with `system_instruction` "
            "on the LLM service."
        )

    def _warn_context_only(
        self,
        frame: LLMMessagesAppendFrame | LLMMessagesUpdateFrame | LLMMessagesTransformFrame,
        reason: _ConversationEditError,
    ):
        logger.warning(
            f"{self._service_name}: {frame.name} changes the context only: {reason}. The provider's "
            "conversation is unchanged, so the model still has the earlier messages."
        )

    def _item_messages_in(self, messages: list[LLMContextMessage]) -> _ItemMessages:
        """Map each provider item to the messages of a conversation it stands for.

        Args:
            messages: The conversation's messages.

        Returns:
            The messages by item id, in the order the service recorded the
            items. A function call's item stands for the messages that carry
            the call's id, and for none while the context has yet to record
            the call.
        """
        return _ItemMessages(
            {
                item_id: (
                    [m for m in messages if stands_for in _function_call_ids(m)]
                    if isinstance(stands_for, str)
                    else stands_for
                )
                for item_id, stands_for in self._provider_items.items()
            }
        )

    def _item_recorded_for(self, message: LLMContextMessage) -> str | None:
        """Find the item the service last recorded as standing for a message."""
        function_call_ids = _function_call_ids(message)
        for item_id, stands_for in reversed(self._provider_items.items()):
            if isinstance(stands_for, str):
                if stands_for in function_call_ids:
                    return item_id
            elif _holds(stands_for, message):
                return item_id
        return None

    def _items_to_delete(
        self,
        patch: LLMContextRealtimePatch,
        messages: list[LLMContextMessage],
        kept_messages: list[LLMContextMessage],
        item_messages: _ItemMessages,
    ) -> list[str]:
        """List the items that stand for the messages a patch removes, in the order to delete them.

        Args:
            patch: The patch.
            messages: The conversation's messages before the patch.
            kept_messages: The conversation's messages that the patch keeps.
            item_messages: The messages each provider item stands for.

        Raises:
            _ConversationEditError: If the provider's conversation can't lose
                exactly those messages.
        """
        if not patch.removals:
            return []
        if not self._has_handler("on_delete_provider_item"):
            raise _ConversationEditError("this service can't remove messages at the provider")

        if self._removes_from_end_only and any(
            _holds(kept_messages, m) for m in messages[len(kept_messages) :]
        ):
            raise _ConversationEditError(
                "this service can only remove messages from the end of the provider's conversation"
            )

        item_ids: list[str] = []
        for message in patch.removals:
            message_item_ids = item_messages.items_of(message)
            if not message_item_ids:
                if _holds(self._messages_without_provider_item, message):
                    continue
                raise _ConversationEditError(
                    "it removes a message whose item at the provider isn't known"
                )
            for item_id in message_item_ids:
                if item_id in item_ids:
                    continue
                if any(_holds(kept_messages, other) for other in item_messages.by_item[item_id]):
                    if isinstance(self._provider_items[item_id], str):
                        raise _ConversationEditError(
                            "it removes some of a function call's messages and keeps others, "
                            "and a call's messages go together at the provider"
                        )
                    raise _ConversationEditError(
                        "it removes a message that shares an item at the provider with "
                        "messages it keeps"
                    )
                item_ids.append(item_id)
        return item_ids[::-1] if self._removes_from_end_only else item_ids

    def _item_to_insert_after(
        self,
        after: LLMContextMessage | None,
        kept_messages: list[LLMContextMessage],
        item_messages: _ItemMessages,
    ) -> str | None:
        """Find the item an insertion's messages follow. None is the start of the conversation.

        Args:
            after: The message the insertion follows, or None for the start.
            kept_messages: The conversation's messages that the patch keeps.
            item_messages: The messages each provider item stands for.

        Raises:
            _ConversationEditError: If the provider's conversation can't gain
                messages at that place.
        """
        if not self._has_handler("on_insert_message"):
            raise _ConversationEditError(
                "this service can only add messages at the end of the provider's conversation"
            )
        # A message the service made no item for holds no place at the
        # provider, so what follows it follows the message before it.
        while after is not None and _holds(self._messages_without_provider_item, after):
            index = next(i for i, message in enumerate(kept_messages) if message is after)
            after = kept_messages[index - 1] if index else None
        if after is None:
            return None

        item_ids = item_messages.items_of(after)
        if not item_ids:
            raise _ConversationEditError(
                "it inserts after a message whose item at the provider isn't known"
            )
        item_id = item_ids[-1]
        if item_messages.by_item[item_id][-1] is not after:
            raise _ConversationEditError(
                "it inserts between messages that share an item at the provider"
            )
        return item_id

    def _has_handler(self, event_name: str) -> bool:
        return bool(self._event_handlers[event_name].handlers)


class _ConversationEditError(Exception):
    """Why a patch can't be made in the provider's conversation."""


def _insertion_at_end(
    insertions: list[LLMContextRealtimePatchInsertion], kept_messages: list[LLMContextMessage]
) -> LLMContextRealtimePatchInsertion | None:
    """Find the insertion that adds messages at the end of a conversation.

    Args:
        insertions: A patch's insertions.
        kept_messages: The conversation's messages that the patch keeps.

    Returns:
        The insertion that follows the last message the patch keeps, or that
        goes into a conversation the patch leaves empty. None if the patch
        adds nothing there.
    """
    last_kept_message = kept_messages[-1] if kept_messages else None
    return next(
        (insertion for insertion in insertions if insertion.after is last_kept_message),
        None,
    )


def _opening_system_message(patch: LLMContextRealtimePatch) -> LLMContextMessage | None:
    """Find the system message a patch puts at the start of the context, if it puts one there."""
    for insertion in patch.insertions:
        if insertion.after is None and insertion.messages:
            first = insertion.messages[0]
            if not isinstance(first, LLMSpecificMessage) and first.get("role") == "system":
                return first
    return None


class _ItemMessages:
    """The messages of a conversation that each provider item stands for, looked up either way.

    A patch can remove every message of a long conversation, and each removal
    needs its message's items, so the lookup by message is built once.
    """

    def __init__(self, by_item: dict[str, list[LLMContextMessage]]):
        """Initialize the lookup.

        Args:
            by_item: The messages each item stands for, by item id, in the
                order the service recorded the items.
        """
        self.by_item = by_item
        # Keyed by the message object's id: equal messages that are other
        # objects are different messages.
        self._item_ids_by_message: dict[int, list[str]] = {}
        for item_id, messages in by_item.items():
            for message in messages:
                item_ids = self._item_ids_by_message.setdefault(id(message), [])
                if item_id not in item_ids:
                    item_ids.append(item_id)

    def items_of(self, message: LLMContextMessage) -> list[str]:
        """List the ids of the provider items that stand for a message, oldest first."""
        return self._item_ids_by_message.get(id(message), [])


def _function_call_ids(message: LLMContextMessage) -> set[str]:
    """List the ids of the function calls a message belongs to.

    A message belongs to a call as the assistant message that makes it, as
    the tool message that answers it, or as an async-tool message about it.
    """
    if isinstance(message, LLMSpecificMessage):
        return set()
    tool_call_ids = {tool_call["id"] for tool_call in message.get("tool_calls") or []}
    tool_call_id = message.get("tool_call_id")
    if tool_call_id:
        tool_call_ids.add(tool_call_id)
    async_payload = async_tool_messages.parse_message(message)
    if async_payload is not None:
        tool_call_ids.add(async_payload.tool_call_id)
    return tool_call_ids


def _holds(messages: list[LLMContextMessage], message: LLMContextMessage) -> bool:
    """Whether a list holds a message object. Equal messages that are other objects don't count."""
    return any(candidate is message for candidate in messages)
