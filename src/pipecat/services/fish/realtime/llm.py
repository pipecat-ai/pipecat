#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Fish Audio Realtime speech-to-speech service.

The Realtime API runs one model that listens, thinks and speaks. Its events
follow the OpenAI Realtime protocol, so :class:`FishAudioRealtimeLLMService`
builds on :class:`~pipecat.services.openai.realtime.llm.OpenAIRealtimeLLMService`.

See https://docs.fish.audio/api-reference/endpoint/websocket/realtime
"""

import asyncio
import re
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Literal

from loguru import logger
from websockets.exceptions import ConnectionClosed, InvalidStatus

from pipecat.frames.frames import (
    EndFrame,
    Frame,
    InputAudioRawFrame,
    InputImageRawFrame,
    LLMContextFrame,
    LLMContextRealtimeAttachFrame,
    LLMFullResponseEndFrame,
    LLMTextFrame,
    STTMetadataFrame,
    TextType,
    TTSStoppedFrame,
    TTSTextFrame,
)
from pipecat.processors.aggregators.llm_context import LLMContext, LLMContextMessage
from pipecat.processors.frame_processor import FrameDirection
from pipecat.services.fish._user_agent import USER_AGENT
from pipecat.services.openai.realtime import events
from pipecat.services.openai.realtime.llm import OpenAIRealtimeLLMService
from pipecat.services.realtime_context_sync import RealtimeContextSync
from pipecat.transcriptions.language import Language
from pipecat.utils.types import NOT_GIVEN, NotGiven, assert_given

# What the HTTP status of a refused connection means.
_REFUSALS = {
    401: "the API key is missing or invalid",
    402: "the account is out of API credit, or the API key reached its spend limit",
    403: "the API key does not have access",
    429: "the account is at its limit of concurrent requests",
}

# The settings of this service that a session update carries to a running session.
_LIVE_SETTINGS = {"voice", "language", "thinking"}

# How fast a voice reads, in characters of text per second of audio. A Chinese,
# Japanese or Korean character takes about as long to say as three letters, and
# counts as three.
_SPOKEN_CHARS_PER_SEC = 16

# Thai and Lao, Burmese, Khmer, Japanese and Chinese have no spaces between words.
_UNSPACED = r"\u0e00-\u0eff\u1000-\u109f\u1780-\u17ff\u3040-\u30ff\u3400-\u9fff"

# One character of those, or one word with the space after it.
_WORDS = re.compile(rf"[{_UNSPACED}]|[^\s{_UNSPACED}]+\s*|\s+")

# The prefix of the event id that names the item a delete event is for, so that
# an error the server answers with can be matched to it.
_DELETE_EVENT_PREFIX = "delete_"

# Reconnects in a row after the connection fails or closes. The count starts again
# once a session has completed a response.
_MAX_RECONNECTS = 3
_RECONNECT_BACKOFF_SECS = 0.5  # doubled for each reconnect in a row

# How long after a reply starts to expect the transcript of what it answers. About
# 96% arrive in this time.
_TRANSCRIPT_WAIT_SECS = 0.4

# How long the end of the pipeline waits for the agent to finish speaking.
_END_FRAME_TIMEOUT_SECS = 30


def _spoken_length(text: str) -> int:
    """Count the characters of a text by how long they take to say."""
    length = 0
    for character in text:
        length += 3 if character >= "\u3000" else 1
    return length


def _refusal_message(refusal: InvalidStatus) -> str:
    """Say why the server refused a connection."""
    response = refusal.response
    status = response.status_code
    reason = _REFUSALS.get(status) or response.reason_phrase
    code = response.headers.get("X-Fish-Error-Code")
    if code:
        reason = f"{reason} ({code})"
    return f"Fish Audio refused the connection with HTTP {status}: {reason}"


def _in_spoken_order(messages: list[LLMContextMessage]) -> list[LLMContextMessage]:
    """Put function calls behind what was said before their results came.

    The ``LLMContext`` can record the calls first, because they arrive before the
    transcript of the user's request and before the end of what the agent says
    while they run. A session set up in that order can take the request for a new
    one, and call the functions again.
    """
    ordered: list[LLMContextMessage] = []
    calls: list[LLMContextMessage] = []
    last_role = None
    roles = []
    for message in messages:
        fields = message if isinstance(message, dict) else {}
        role = fields.get("role")
        is_call = role == "tool" or fields.get("tool_calls")
        roles.append("call" if is_call else role)
    for index, message in enumerate(messages):
        role = roles[index]
        if role == "call":
            calls.append(message)
            continue
        is_request = role == "user" and last_role != "user"
        # Of two messages in a row, the second is the agent's reply to the results.
        is_filler = roles[index : index + 2] == ["assistant", "assistant"]
        if not is_request and not is_filler:
            ordered.extend(calls)
            calls = []
        ordered.append(message)
        last_role = role
    return ordered + calls


@dataclass
class FishAudioRealtimeLLMSettings(OpenAIRealtimeLLMService.Settings):
    """Settings for :class:`FishAudioRealtimeLLMService`.

    These ``session_properties`` apply to the Realtime API:

    - ``output_modalities``: ``["audio"]`` (the default), or ``["text"]`` for
      replies in text that a TTS service in the pipeline speaks.
    - ``audio.input.turn_detection``: ``SemanticTurnDetection`` sets how eagerly
      the agent takes its turn; ``False`` leaves turns to the pipeline. With
      ``create_response=False``, the app asks for each reply with
      ``LLMMessagesAppendFrame([], run_llm=True)``; an ``LLMRunFrame`` only starts
      the conversation. With ``interrupt_response=False``, also give the user
      aggregator ``ExternalUserTurnStrategies(enable_interruptions=False)``, or the
      pipeline drops part of what the agent goes on to say.
    - ``audio.input.transcription``: transcripts of what the user says, which the
      ``LLMContext`` records. On unless set to ``None``. Only ``language``, a
      hint, is used.
    - ``tools`` and ``tool_choice`` (``"auto"`` or ``"none"``).

    Leave the audio formats unset: the service sends and receives 24 kHz PCM.

    Every setting but ``model`` and ``clock`` can change during a session.

    Parameters:
        voice: ID of a Fish Audio voice. ``None`` leaves the server's default.
            Once a session has a voice it can change to another, not back to
            the default.
        language: BCP-47 tag of the language the agent speaks, such as ``en``
            or ``es-MX``. ``None`` detects the language of each sentence. The model
            chooses its words from the instructions, so name the language there too.
        thinking: Whether the model thinks before it answers. Defaults to True,
            which Fish Audio strongly recommends: the model starts while the user
            is still speaking, so it adds little latency.
        clock: How the session keeps time: ``"wall"`` (the default) follows real
            time, ``"input"`` the audio received, for tests that send recorded
            audio faster than real time.
    """

    voice: str | None | NotGiven = field(default_factory=lambda: NOT_GIVEN)
    language: Language | str | None | NotGiven = field(default_factory=lambda: NOT_GIVEN)
    thinking: bool | NotGiven = field(default_factory=lambda: NOT_GIVEN)
    clock: Literal["wall", "input"] | NotGiven = field(default_factory=lambda: NOT_GIVEN)


class FishAudioRealtimeLLMService(OpenAIRealtimeLLMService):
    """Fish Audio Realtime speech-to-speech service.

    One model hears the user, thinks and speaks, in place of speech-to-text, the
    LLM and text-to-speech. Function calling, interruptions, transcripts and
    metrics work as for
    :class:`~pipecat.services.openai.realtime.llm.OpenAIRealtimeLLMService`.
    The model takes audio and text, no images or video.

    Queue an ``LLMRunFrame`` to have the agent speak first. When the user speaks
    first instead, the agent has the tools of the ``LLMContext``, but not the
    messages already in it.

    While a function runs, the agent tells the user on its own that it is still
    working on it. It takes in an intermediate result right away, but can speak
    about it only once the function's final result is in. The API waits up to 120
    seconds for a result, then ends the turn with an error. A result with
    ``run_llm=False`` lets the agent finish what it is saying, and keeps it from
    replying to the result. The model can call a function before it has said
    anything, and the user then gets no answer. If an earlier result in the turn
    asked for a reply, the agent speaks once more, and can repeat itself. A function
    that ends the call after the agent has said goodbye should return
    ``run_llm=False``, or the agent speaks again.

    A user who talks while a function runs cancels it. Register a function that has
    to finish, such as a booking, with ``cancel_on_interruption=False``.

    The API sends a reply's text ahead of its audio, without word timing. The
    service holds the text and pushes each word when the audio that speaks it
    has arrived, at an estimated reading speed, so that the ``LLMContext`` of an
    interrupted reply ends close to what the user heard.

    An ``EndFrame`` waits for up to 30 seconds while the agent finishes what it is
    saying, or replies to a function's result. Then it closes the session.

    If the connection fails or closes, the service reconnects and sets the new
    session up with the conversation so far. What the user says until then is
    lost. If reconnecting fails, it pushes a permanent error.

    Context edits: the model answers from the provider's own conversation, so
    this service applies an ``LLMMessagesAppendFrame``, an
    ``LLMMessagesUpdateFrame`` or an ``LLMMessagesTransformFrame`` there as
    well as to the ``LLMContext``.
    ``docs/architecture/realtime-context-edits/README.md`` has the details for
    every realtime service.

    Example::

        llm = FishAudioRealtimeLLMService(
            api_key=os.getenv("FISH_API_KEY"),
            settings=FishAudioRealtimeLLMService.Settings(
                system_instruction="You are a helpful assistant.",
                voice="2321552f1b0d4120b89e59a108bfa9d7",
            ),
        )
    """

    Settings = FishAudioRealtimeLLMSettings
    _settings: Settings

    def __init__(
        self,
        *,
        api_key: str,
        base_url: str = "wss://api.fish.audio/v1/realtime",
        settings: Settings | None = None,
        **kwargs,
    ):
        """Initialize the Fish Audio Realtime service.

        Args:
            api_key: Fish Audio API key.
            base_url: Realtime API WebSocket URL.
            settings: Session settings. Defaults to the ``realtime-1-mini`` model
                and the server's default voice.
            **kwargs: Additional arguments passed to the parent
                :class:`~pipecat.services.openai.realtime.llm.OpenAIRealtimeLLMService`.
        """
        default_settings = self.Settings(
            model="realtime-1-mini",
            session_properties=events.SessionProperties(),
            voice=None,
            language=None,
            thinking=True,
            clock="wall",
        )
        if settings is not None:
            default_settings.apply_update(settings)
        super().__init__(api_key=api_key, base_url=base_url, settings=default_settings, **kwargs)

        # The server adds every new item at the end of the conversation. Without
        # this handler, the context sync hands over what an update or a transform
        # adds there as appended messages.
        self._context_sync.remove_event_handler(
            "on_insert_message", self._on_context_sync_insert_message
        )

        # Whether to go on reading events when the base class has stopped.
        self._resume_reading = False
        # The current reply's words whose audio hasn't arrived yet, each with the
        # id of its item, and the length of the text before them.
        self._unspoken_words: deque[tuple[str, str]] = deque()
        self._spoken_chars = 0
        # Whether the server is making a response. `_response_active` is also set
        # after a request for one, which the server can ignore.
        self._response_in_progress = False
        # Whether the response in progress was told to stop. The API can still
        # report it as completed, with audio for only part of its text.
        self._response_cancelled = False
        # Whether the user has spoken since the agent did.
        self._user_spoke_up = False
        # Whether the app or the user has started the conversation.
        self._conversation_started = False
        # The function calls whose results the agent waits for. It goes on by
        # itself once it has them all.
        self._awaited_calls: set[str] = set()
        # What to answer awaited calls with once the agent has stopped speaking,
        # because the agent isn't to reply to it.
        self._quiet_outcomes: dict[str, str] = {}
        # Whether the agent is to speak when it goes on: a result asked for a
        # reply, or the app did while the agent waited.
        self._reply_owed = False
        # Whether the response in progress is the reply that is owed. One that waits
        # for a call or makes one may only say "One more second."
        self._response_is_reply = False
        # Whether the agent was cancelled as it went on, because no reply was
        # owed. Until the API reports a response as cancelled, or the user's next
        # turn has ended, the ones it reports were cut short too.
        self._reply_unwanted = False
        # Items the server wouldn't delete while a response was using them.
        self._items_to_delete: list[str] = []
        self._reconnects = 0
        # Set when a reply that an EndFrame may be waiting for is over.
        self._reply_over = asyncio.Event()
        # Whether an EndFrame waits for the agent.
        self._ending = False

    async def retrieve_conversation_item(self, item_id: str):
        """Raise an error: the API has no way to read an item back.

        Args:
            item_id: The ID of the conversation item to retrieve.

        Raises:
            NotImplementedError: Always.
        """
        raise NotImplementedError("The Fish Audio Realtime API can't retrieve conversation items")

    async def broadcast_service_metadata(self):
        """Broadcast this service's metadata and how long its transcripts take.

        The user aggregator writes the user's message to the ``LLMContext`` that
        long after the reply to it starts. A reply interrupted sooner is written
        ahead of the message it answers.
        """
        await super().broadcast_service_metadata()
        if self._transcription() is None:
            return
        await self.broadcast_frame(
            STTMetadataFrame, service_name=self.name, ttfs_p99_latency=_TRANSCRIPT_WAIT_SECS
        )

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        """Process a frame. An ``EndFrame`` waits for the agent to finish speaking.

        Args:
            frame: The frame to process.
            direction: The direction of frame flow in the pipeline.
        """
        if isinstance(frame, EndFrame):
            await self._wait_for_reply_to_end()
        if isinstance(frame, LLMContextRealtimeAttachFrame) and self._context is None:
            # A user who speaks first is answered ahead of the first context frame.
            # The context sync takes the context from this frame, for its tools.
            self._sync_registered_tool_handlers(frame.context.tools)
            await self._context_sync.handle_frame(LLMContextFrame(frame.context), direction)
        await super().process_frame(frame, direction)
        if isinstance(frame, LLMContextFrame) and not self._conversation_started:
            # The app asks the agent to speak first.
            await self._create_response()

    async def _wait_for_reply_to_end(self):
        self._ending = True
        # Audio arrives as it is due to play, so closing the connection cuts it off.
        try:
            async with asyncio.timeout(_END_FRAME_TIMEOUT_SECS):
                while self._response_in_progress or self._reply_owed:
                    self._reply_over.clear()
                    await self._reply_over.wait()
        except TimeoutError:
            logger.warning(f"{self}: ending the session before the agent has finished speaking")

    #
    # connection
    #

    async def _auth_headers(self) -> dict[str, str]:
        """Return the headers that authenticate the connection and name Pipecat."""
        return {**await super()._auth_headers(), "User-Agent": USER_AGENT}

    async def _connect(self):
        await super()._connect()
        if not self._websocket and self.is_usable:
            retries = self._reconnect("the connection failed")
            self._receive_task = self.create_task(retries)

    async def push_error(self, error_msg: str, exception: Exception | None = None, **kwargs):
        """Push an error. For a refused connection, it says why Fish Audio refused it.

        Args:
            error_msg: Descriptive message explaining the error condition.
            exception: The exception that caused the error, if any.
            **kwargs: Additional arguments passed to the parent method.
        """
        if isinstance(exception, InvalidStatus):
            error_msg = _refusal_message(exception)
        await super().push_error(error_msg, exception, **kwargs)

    async def _disconnect(self):
        await super()._disconnect()
        self._forget_session()

    async def _receive_task_handler(self):
        try:
            await self._read_events()
            reason = "the server closed the connection"
        except ConnectionClosed as e:
            reason = str(e)
        if self._disconnecting:
            return
        logger.warning(f"{self}: session ended ({reason}); reconnecting")
        await self._end_session()
        await self._reconnect(reason)

    async def _read_events(self):
        """Read the server's events until the connection closes.

        The base class stops at an event it can't read and after an error. The
        session goes on after both.
        """
        self._resume_reading = True
        while self._resume_reading and self._websocket:
            self._resume_reading = False
            try:
                await super()._receive_task_handler()
            except ConnectionClosed:
                raise
            except Exception as e:
                logger.exception(f"{self}: skipping a server event: {e}")
                self._resume_reading = True

    async def _end_session(self):
        """Settle what the session that ended left open."""
        self._websocket = None
        self._api_session_ready = False
        reply_interrupted = self._response_active
        running_calls = self._awaited_calls - self._quiet_outcomes.keys()
        # What the base class forgets as it disconnects.
        self._context_sync.session_ended()
        self._open_function_calls = set()
        self._response_active = False
        self._response_create_owed = False
        self._forget_session()
        if self._current_audio_response:
            self._current_audio_response = None
            await self.push_frame(TTSStoppedFrame())
        if reply_interrupted:
            await self.push_frame(LLMFullResponseEndFrame())
            # The new session is asked for the reply again. While a function runs,
            # its result asks: the model would call the function a second time.
            # Without a context there is no conversation to reply to yet.
            has_context = self._context is not None
            self._run_llm_when_api_session_ready = has_context and not running_calls
        self._current_assistant_response = None
        self._llm_needs_conversation_setup = True
        await self.stop_all_metrics()

    def _forget_session(self):
        """Forget what belongs to a session that is over."""
        self._forget_unspoken_text()
        self._response_in_progress = False
        self._response_cancelled = False
        self._end_turn()
        self._quiet_outcomes = {}
        self._items_to_delete = []

    async def _reconnect(self, reason: str):
        while self._reconnects < _MAX_RECONNECTS:
            await asyncio.sleep(_RECONNECT_BACKOFF_SECS * 2**self._reconnects)
            self._reconnects += 1
            await super()._connect()
            if self._websocket:
                return
            if not self.is_usable:
                # Refused for good, which the error from connecting says.
                return
        await self.push_error(
            error_msg=f"Fish Audio is unreachable after {_MAX_RECONNECTS} retries: {reason}",
            force_treat_as_permanent=True,
        )

    async def _handle_evt_session_updated(self, evt):
        # A new session gets the conversation so far.
        context = self._context_sync.current_context
        if context and self._conversation_started and self._llm_needs_conversation_setup:
            await self._send_context_items(context)
            self._llm_needs_conversation_setup = False
        await super()._handle_evt_session_updated(evt)

    async def _on_context_sync_seed_session(self, context_sync: RealtimeContextSync):
        # The context's messages wait for the start of the conversation (see
        # process_frame). The app can add to them until then.
        await self._send_session_update()

    async def _send_context_items(self, context: LLMContext):
        messages = _in_spoken_order(context.get_messages())
        await super()._send_context_items(
            LLMContext(messages, tools=context.tools, tool_choice=context.tool_choice)
        )

    #
    # client events
    #

    async def _update_settings(self, delta):
        changed = await super()._update_settings(delta)
        sent = bool(changed.keys() & {"session_properties", "system_instruction"})
        if changed.keys() & _LIVE_SETTINGS and not sent:
            await self._send_session_update()
        return changed

    def _warn_unhandled_updated_settings(self, unhandled):
        super()._warn_unhandled_updated_settings(set(unhandled) - _LIVE_SETTINGS)

    async def send_client_event(self, event: events.ClientEvent):
        """Send a client event to the Realtime API.

        Args:
            event: The client event to send.
        """
        if isinstance(event, events.ResponseCancelEvent):
            self._response_cancelled = self._response_in_progress
        if not isinstance(event, events.SessionUpdateEvent):
            await super().send_client_event(event)
            return
        payload = event.model_dump(exclude_none=True)
        self._add_fish_settings(payload["session"])
        await self._ws_send(payload)

    def _add_fish_settings(self, session: dict[str, Any]):
        """Add the settings the OpenAI session has no field for to a session update."""
        language = assert_given(self._settings.language)
        session["fish"] = {
            "language": language or "auto",
            "thinking": assert_given(self._settings.thinking),
            "clock": assert_given(self._settings.clock),
        }
        audio = session.setdefault("audio", {})
        audio_input = audio.setdefault("input", {})
        audio_input["transcription"] = self._transcription()
        voice = assert_given(self._settings.voice)
        if voice:
            audio_output = audio.setdefault("output", {})
            audio_output["voice"] = voice

    def _transcription(self) -> dict[str, Any] | None:
        """The transcription settings to send: on unless turned off explicitly."""
        audio = assert_given(self._settings.session_properties).audio
        audio_input = audio.input if audio else None
        if not audio_input or "transcription" not in audio_input.model_fields_set:
            return {}
        transcription = audio_input.transcription
        if transcription is None:
            return None
        if transcription.language:
            return {"language": transcription.language}
        return {}

    async def _send_user_audio(self, frame: InputAudioRawFrame):
        # The first audio fixes settings such as the clock, so it waits for them.
        if self._api_session_ready:
            await super()._send_user_audio(frame)

    async def _send_user_video(self, frame: InputImageRawFrame):
        # The model takes no images.
        pass

    async def _on_context_sync_delete_provider_item(
        self, context_sync: RealtimeContextSync, item_id: str
    ):
        await self._delete_item(item_id)

    async def _on_context_sync_send_function_call_result(
        self,
        context_sync: RealtimeContextSync,
        tool_call_id: str,
        result: str,
        is_final: bool,
        run_llm: bool,
    ):
        if self._ending:
            # The agent can call the function that ends the call with each goodbye.
            run_llm = False
        if is_final and not run_llm and self._speaks_while_waiting_for(tool_call_id):
            self._quiet_outcomes[tool_call_id] = result
            return
        await super()._on_context_sync_send_function_call_result(
            context_sync, tool_call_id, result, is_final, run_llm
        )
        if is_final:
            await self._settle_call(tool_call_id, run_llm)

    async def _on_context_sync_cancel_function_call(
        self, context_sync: RealtimeContextSync, tool_call_id: str, run_llm: bool
    ):
        if not run_llm and self._speaks_while_waiting_for(tool_call_id):
            self._quiet_outcomes[tool_call_id] = "CANCELLED"
            return
        await super()._on_context_sync_cancel_function_call(context_sync, tool_call_id, run_llm)
        await self._settle_call(tool_call_id, run_llm)

    def _speaks_while_waiting_for(self, tool_call_id: str) -> bool:
        """Whether cancelling the reply to a call now would cut off what the agent is saying."""
        return self._response_in_progress and tool_call_id in self._awaited_calls

    async def _send_quiet_outcomes(self):
        outcomes = self._quiet_outcomes
        self._quiet_outcomes = {}
        for tool_call_id, outcome in outcomes.items():
            await self._send_tool_result(tool_call_id, outcome)
            await self._settle_call(tool_call_id, run_llm=False)

    async def _settle_call(self, tool_call_id: str, run_llm: bool):
        """Cancel the agent as it goes on after its last awaited call, if it owes no reply."""
        if tool_call_id not in self._awaited_calls:
            return
        self._awaited_calls.remove(tool_call_id)
        if run_llm:
            self._reply_owed = True
        if self._awaited_calls or self._reply_owed:
            return
        self._reply_unwanted = True
        await self.send_client_event(events.ResponseCancelEvent())

    def _end_turn(self):
        """Forget what the agent was going to go on with."""
        self._awaited_calls.clear()
        self._reply_owed = False
        self._reply_unwanted = False
        self._reply_over.set()

    async def _create_response(self):
        self._conversation_started = True
        if self._awaited_calls:
            # The server ignores the request, and has the agent go on by itself.
            self._reply_owed = True
        await super()._create_response()

    async def _delete_item(self, item_id: str):
        await self.send_client_event(
            events.ConversationItemDeleteEvent(
                item_id=item_id, event_id=f"{_DELETE_EVENT_PREFIX}{item_id}"
            )
        )

    #
    # server events and interruptions
    #

    async def _handle_evt_speech_started(self, evt):
        self._user_spoke_up = True
        await super()._handle_evt_speech_started(evt)

    async def _handle_interruption(self):
        # The server stops the agent when the user speaks. After a short "Yes." it
        # can have begun the next reply by the time a cancel arrives. A reply that
        # something else interrupts goes on unless it is cancelled.
        user_spoke_up = self._user_spoke_up
        self._user_spoke_up = False
        if not user_spoke_up and not self._is_turn_detection_disabled():
            await self.send_client_event(events.ResponseCancelEvent())
        self._end_turn()
        self._forget_unspoken_text()
        await super()._handle_interruption()

    async def _handle_bot_stopped_speaking(self):
        # The end of a response ends its audio (see _handle_evt_response_done):
        # by the time it has played, the next response can be speaking.
        pass

    async def _handle_evt_error(self, evt):
        # The server closes the connection when it can't go on.
        self._resume_reading = True
        error = evt.error
        if error.code == "item_delete_in_progress" and error.event_id:
            logger.debug(f"{self} {error.message} Deleting it once the response is done.")
            self._items_to_delete.append(error.event_id.removeprefix(_DELETE_EVENT_PREFIX))
            return
        # With its settings refused, the session never starts.
        settings_refused = error.code == "session_too_large" and not self._api_session_ready
        await self.push_error(
            error_msg=f"Fish Audio error ({error.code}): {error.message}",
            force_treat_as_permanent=settings_refused,
        )

    async def _handle_evt_function_call_arguments_done(self, evt):
        self._awaited_calls.add(evt.call_id)
        if not self._ending:
            self._response_is_reply = False
        await super()._handle_evt_function_call_arguments_done(evt)

    async def _handle_evt_conversation_item_added(self, evt):
        sent_by_service = evt.item.id in self._messages_added_manually
        if evt.item.role == "user" and not sent_by_service:
            # Replies from here on are to what the user said, not to a result.
            self._reply_unwanted = False
        await super()._handle_evt_conversation_item_added(evt)

    async def _handle_evt_response_created(self, evt):
        self._response_in_progress = True
        self._response_is_reply = not self._awaited_calls
        if not self._conversation_started:
            # The user spoke first. The conversation goes on from there.
            self._conversation_started = True
            self._llm_needs_conversation_setup = False
            self._context_sync.conversation_set_up()
        if self._reply_unwanted:
            # It is cancelled, so it answers nothing that was asked for meanwhile.
            self._response_active = True
            return
        await super()._handle_evt_response_created(evt)

    async def _handle_evt_response_done(self, evt):
        status = evt.response.status
        cut_short = self._response_cancelled or self._reply_unwanted
        if status == "completed":
            self._reconnects = 0  # the session works
            if not cut_short:
                await self._push_unspoken_text()
            if self._response_is_reply:
                self._reply_owed = False
        if status in ("cancelled", "failed"):
            # The agent's turn is over, as when the user interrupts it while a
            # function runs, or when a result takes too long.
            self._end_turn()
        self._response_in_progress = False
        self._response_cancelled = False
        self._forget_unspoken_text()
        # Ahead of a response that is owed, which their cancel would stop too.
        await self._send_quiet_outcomes()
        await super()._handle_evt_response_done(evt)
        # The next response's audio can arrive before this one's has played.
        self._current_audio_response = None

        items_to_delete = self._items_to_delete
        self._items_to_delete = []
        for item_id in items_to_delete:
            await self._delete_item(item_id)
        self._reply_over.set()

    #
    # what the user has heard of a reply
    #

    async def _push_output_transcript_text_frames(self, text: str, item_id: str):
        # RTVI reports this frame as the reply's text. It stays out of the context.
        frame = LLMTextFrame(text)
        frame.append_to_context = False
        frame.llm_provider_item_id = item_id
        await self.push_frame(frame)
        # The text arrives ahead of the audio that speaks it.
        for word in _WORDS.findall(text):
            self._unspoken_words.append((word, item_id))

    async def _push_spoken_text(self, text: str, item_id: str):
        frame = TTSTextFrame(text, text_type=TextType.SENTENCE)
        frame.includes_inter_frame_spaces = True
        frame.llm_provider_item_id = item_id
        await self.push_frame(frame)

    async def _handle_evt_audio_delta(self, evt):
        if self._response_cancelled:
            # The server sends audio until the cancel arrives.
            return
        self._user_spoke_up = False
        await super()._handle_evt_audio_delta(evt)
        if not self._current_audio_response:
            return
        audio_ms = self._calculate_audio_duration_ms(self._current_audio_response.total_size)
        await self._push_text_spoken_by(audio_ms / 1000)

    async def _push_text_spoken_by(self, audio_secs: float):
        """Push the words that a reply's audio so far, of this length, speaks."""
        spoken_chars = audio_secs * _SPOKEN_CHARS_PER_SEC
        while self._unspoken_words:
            word, item_id = self._unspoken_words[0]
            word_end = self._spoken_chars + _spoken_length(word)
            if word_end > spoken_chars:
                return
            self._unspoken_words.popleft()
            self._spoken_chars = word_end
            await self._push_spoken_text(word, item_id)

    async def _push_unspoken_text(self):
        """Push the rest of a reply that has been spoken to its end."""
        # An interruption empties the queue from another task.
        while self._unspoken_words:
            word, item_id = self._unspoken_words.popleft()
            await self._push_spoken_text(word, item_id)

    def _forget_unspoken_text(self):
        self._unspoken_words.clear()
        self._spoken_chars = 0
