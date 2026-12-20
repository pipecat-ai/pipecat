#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Wire models for Meta's Muse Realtime Voice WebSocket API.

The first text frame a client sends is the handshake
(:class:`HandshakeRequest`): the model, the whole session configuration and
the API key. There is no ``session.update``: a session keeps the configuration
it opened with. Every later event, in both directions, travels in an
envelope that repeats its type and carries its payload in ``message``::

    {"event_id": "...", "type": "input_audio_buffer.append",
     "message": {"type": "input_audio_buffer.append", "audio": "<base64 PCM16>"}}

Audio is mono PCM16 at 24 kHz, base64-encoded. The server closes a session
with 1000 when it ends normally, 1008 for a refused handshake or a session
that reached its time limit, and 1011 when it fails.
"""

import base64
import binascii
import json
import uuid
from typing import Any, Literal

from pydantic import BaseModel, Field, ValidationError, field_validator

SAMPLE_RATE = 24000
"""The only sample rate the server takes and returns."""

ENDPOINTING_DELAYS_MS = (200, 400, 600, 800, 1000, 1500)
"""The end-of-turn delays ``native_vad`` accepts."""

# The server counts limits in tokens, about four characters each in English;
# the character limits below leave room for text that takes more tokens.

MAX_INSTRUCTIONS_CHARS = 40_000
"""The longest ``instructions`` sent: the server takes 16,384 tokens."""

MAX_DELEGATION_INSTRUCTIONS_CHARS = 12_000
"""The longest ``delegation_instructions`` sent: the server takes 4,096 tokens."""

MAX_HISTORY_CHARS = 24_000
"""The most text ``preseeded_history`` holds, all turns together: the server takes 8,192 tokens."""

MAX_ITEM_TEXT_CHARS = 3_500
"""The most text one ``conversation.item.create`` item holds: the server takes 1,024 tokens.

3,500 characters keeps English text under that. Token-dense text (JSON, code, numbers) can still go
over, and the server then refuses the item.
"""

CLOSE_POLICY_VIOLATION = 1008
"""The close code for a refused handshake, or a session that reached its time limit."""

#
# session configuration (the handshake)
#


class AudioFormat(BaseModel):
    """Audio encoding for one direction of the session.

    Parameters:
        type: Always ``"audio/pcm"``: mono, signed 16-bit little-endian PCM.
        rate: Sample rate in Hz, always 24000.
    """

    type: Literal["audio/pcm"] = "audio/pcm"
    rate: Literal[24000] = SAMPLE_RATE


class VadSettings(BaseModel):
    """How the end of the user's turn is decided.

    Parameters:
        type: ``"native_vad"``: the server decides. ``"manual_endpointing"``:
            the client commits the user's audio to end the turn.
        endpointing_delay_ms: How long the server waits after the user stops
            speaking before it ends the turn, one of
            :data:`ENDPOINTING_DELAYS_MS`. ``native_vad`` only.
    """

    type: Literal["native_vad", "manual_endpointing"] = "native_vad"
    endpointing_delay_ms: int | None = None


class TurnDetection(BaseModel):
    """Turn detection for the user's audio.

    Parameters:
        create_response: Whether the voice model replies on its own when a turn ends.
        vad_settings: How the end of a turn is decided.
    """

    create_response: bool = True
    vad_settings: VadSettings = Field(default_factory=VadSettings)


class AudioInput(BaseModel):
    """The user's audio.

    Parameters:
        format: Input audio encoding.
        turn_detection: Turn detection settings.
    """

    format: AudioFormat = Field(default_factory=AudioFormat)
    turn_detection: TurnDetection = Field(default_factory=TurnDetection)


class AudioOutput(BaseModel):
    """The bot's audio.

    Parameters:
        format: Output audio encoding.
        voice: Voice ID, for example ``"rain"``. ``None`` uses the server's
            default voice.
    """

    format: AudioFormat = Field(default_factory=AudioFormat)
    voice: str | None = None


class AudioConfig(BaseModel):
    """Audio settings for both directions.

    Parameters:
        input: The user's audio.
        output: The bot's audio.
    """

    input: AudioInput = Field(default_factory=AudioInput)
    output: AudioOutput = Field(default_factory=AudioOutput)


class Reasoning(BaseModel):
    """Reasoning settings for the delegation backend.

    Parameters:
        effort: Reasoning effort, for example ``"low"``.
    """

    effort: str


class ResponsesDelegation(BaseModel):
    """The backend model that RESPONSES delegation hands requests to.

    Parameters:
        model: Backend model. ``None`` uses the server's default.
        instructions: Instructions for the backend model.
        tools: Functions the backend may call: ``{"type": "function", "name",
            "description", "parameters"}``, with ``parameters`` a JSON Schema
            object, which Meta's Model API validates. ``{"type":
            "web_search"}`` adds the server's built-in web search, which the
            backend runs itself.
        parallel_tool_calls: Whether the backend may call several functions
            at once.
        max_tool_calls_per_answer: The most function calls one delegation
            makes.
        reasoning: The backend's reasoning settings.
    """

    model: str | None = None
    instructions: str | None = None
    tools: list[dict[str, Any]] | None = None
    parallel_tool_calls: bool | None = None
    max_tool_calls_per_answer: int | None = None
    reasoning: Reasoning | None = None


class Delegation(BaseModel):
    """How the voice model hands off requests it can't answer itself.

    Parameters:
        type: ``"RESPONSES"``: a backend model on the server takes the
            request and calls the client's functions as it needs them
            (``delegation.tool_call``). ``"CLIENT"``: the client takes the
            request (``conversation.delegation.created``) and returns the
            result as a ``delegation_output`` item.
        responses: The backend model's settings, for ``"RESPONSES"``.
    """

    type: Literal["CLIENT", "RESPONSES"]
    responses: ResponsesDelegation | None = None


class HistoryEntry(BaseModel):
    """A turn of earlier conversation the session starts with.

    Parameters:
        role: Who said it: ``"user"``, ``"assistant"`` or ``"developer"``.
        text: What was said.
    """

    role: Literal["user", "assistant", "developer"]
    text: str


class SessionConfig(BaseModel):
    """The configuration a session keeps for its whole life.

    Parameters:
        audio: Audio settings.
        instructions: Instructions for the voice model, added to Meta's own
            system prompt.
        delegation_instructions: What the backend can do, so the voice model
            knows which requests to delegate. ``None`` leaves them to the
            server: with RESPONSES delegation it writes them from the
            backend's tools, and with CLIENT delegation it uses a general
            default. Only meaningful with ``delegation``.
        max_output_tokens: Output token cap per response.
        delegation: Delegation settings. ``None`` turns delegation off.
        preseeded_history: Earlier conversation, oldest first, at most
            :data:`MAX_HISTORY_CHARS` of text.
    """

    audio: AudioConfig = Field(default_factory=AudioConfig)
    instructions: str | None = None
    delegation_instructions: str | None = None
    max_output_tokens: int | None = None
    delegation: Delegation | None = None
    preseeded_history: list[HistoryEntry] | None = None


class Authorization(BaseModel):
    """The credential that opens a session.

    Parameters:
        access_token: The Meta Model API key, bare (``LLM|<app>|<secret>``). Left out of the
            model's ``repr``, so the key isn't logged.
    """

    access_token: str = Field(repr=False)


class HandshakeRequest(BaseModel):
    """The first frame of a connection, which opens the session.

    Parameters:
        model: Voice model ID.
        session: The session's configuration.
        authorization: The credential.
    """

    model: str
    session: SessionConfig
    authorization: Authorization

    def to_wire(self) -> dict[str, Any]:
        """The handshake as sent, with unset fields omitted."""
        return self.model_dump(exclude_none=True)


#
# client events
#


class ItemContent(BaseModel):
    """A text part of a conversation item.

    Parameters:
        type: Always ``"input_text"``.
        text: The text.
    """

    type: Literal["input_text"] = "input_text"
    text: str


class ConversationItem(BaseModel):
    """An item the client adds to the conversation.

    The server takes no user or assistant text items: the user's turns arrive
    as speech, and earlier turns go in the handshake's preseeded history.

    Parameters:
        type: ``"instruction"`` for developer steering, ``"commentary"`` for a
            CLIENT delegation's result.
        role: ``"developer"`` or ``"delegation_output"``, matching ``type``.
        delegation_id: The delegation a ``delegation_output`` answers.
        content: The item's text.
    """

    type: Literal["instruction", "commentary"]
    role: Literal["developer", "delegation_output"]
    delegation_id: str | None = None
    content: list[ItemContent]

    @classmethod
    def instruction(cls, text: str) -> "ConversationItem":
        """Developer steering, which persists across turns and is never spoken.

        Args:
            text: The instruction.
        """
        return cls(type="instruction", role="developer", content=[ItemContent(text=text)])

    @classmethod
    def delegation_output(cls, delegation_id: str, text: str) -> "ConversationItem":
        """The result of a CLIENT delegation.

        Args:
            delegation_id: The delegation it answers.
            text: The result.
        """
        return cls(
            type="commentary",
            role="delegation_output",
            delegation_id=delegation_id,
            content=[ItemContent(text=text)],
        )


class TextValue(BaseModel):
    """A text value.

    Parameters:
        type: Always ``"text"``.
        value: The text.
    """

    type: Literal["text"] = "text"
    value: str


class FunctionCallOutput(BaseModel):
    """The result of a function the RESPONSES backend called.

    Parameters:
        type: Always ``"function_call_output"``.
        call_id: The call it answers.
        output: The result.
    """

    type: Literal["function_call_output"] = "function_call_output"
    call_id: str
    output: TextValue


class ClientEvent(BaseModel):
    """Base class for events the client sends.

    Parameters:
        event_id: Unique identifier for the event, generated if not given.
            Errors the event causes name it.
        type: The event type.
    """

    event_id: str = Field(default_factory=lambda: f"evt_{uuid.uuid4().hex}")
    type: str

    def to_wire(self) -> dict[str, Any]:
        """The event in its envelope, with unset fields omitted."""
        message = self.model_dump(exclude={"event_id"}, exclude_none=True)
        return {"event_id": self.event_id, "type": self.type, "message": message}


class InputAudioBufferAppendEvent(ClientEvent):
    """Append the user's audio.

    Parameters:
        type: Always ``"input_audio_buffer.append"``.
        audio: Base64-encoded mono PCM16 at 24 kHz.
    """

    type: Literal["input_audio_buffer.append"] = "input_audio_buffer.append"
    audio: str


class InputAudioBufferCommitEvent(ClientEvent):
    """End the user's turn. ``manual_endpointing`` only.

    Parameters:
        type: Always ``"input_audio_buffer.commit"``.
    """

    type: Literal["input_audio_buffer.commit"] = "input_audio_buffer.commit"


class ResponseCreateEvent(ClientEvent):
    """Ask for a reply.

    The server refuses it while a reply is being generated or cancelled,
    except right after a CLIENT delegation's result.

    Parameters:
        type: Always ``"response.create"``.
    """

    type: Literal["response.create"] = "response.create"


class ResponseCancelEvent(ClientEvent):
    """Cancel the reply in progress.

    Parameters:
        type: Always ``"response.cancel"``.
        response_id: The reply to cancel.
    """

    type: Literal["response.cancel"] = "response.cancel"
    response_id: str | None = None


class ConversationItemCreateEvent(ClientEvent):
    """Add an item to the conversation.

    Parameters:
        type: Always ``"conversation.item.create"``.
        item: The item.
    """

    type: Literal["conversation.item.create"] = "conversation.item.create"
    item: ConversationItem


class DelegationItemCreateEvent(ClientEvent):
    """Give the RESPONSES backend a function's result.

    Parameters:
        type: Always ``"delegation.item.create"``.
        item: The result.
    """

    type: Literal["delegation.item.create"] = "delegation.item.create"
    item: FunctionCallOutput


class DelegationResponseCreateEvent(ClientEvent):
    """Run the RESPONSES backend's next step, once its function calls are answered.

    The step covers every delegation with a function result since the last
    ``delegation.response.create``, and a call of theirs still unanswered gets
    a placeholder result. It names no delegation: the server matches the
    results to their calls.

    Parameters:
        type: Always ``"delegation.response.create"``.
    """

    type: Literal["delegation.response.create"] = "delegation.response.create"


#
# server events
#


class RealtimeError(BaseModel):
    """Error details.

    Parameters:
        type: Error type, such as ``"invalid_request_error"`` or
            ``"server_error"``.
        message: Human-readable description.
        code: Specific error code, if any.
        param: The field the error is about, if any.
        event_id: The client event that caused the error, if any.
    """

    type: str = "server_error"
    message: str = ""
    code: str | int | None = None
    param: str | None = None
    event_id: str | None = None


class Usage(BaseModel):
    """Token usage.

    Parameters:
        total_tokens: Total tokens.
        input_tokens: Input tokens, when reported.
        output_tokens: Output tokens, when reported.
    """

    total_tokens: int | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None


class ResponseStatusDetails(BaseModel):
    """Why a reply ended the way it did.

    Parameters:
        type: The status, repeated.
        reason: For example ``"turn_detected"``, ``"client_cancelled"`` or
            ``"max_output_tokens"``.
        error: The error, for a failed reply.
    """

    type: str | None = None
    reason: str | None = None
    error: RealtimeError | None = None


class Response(BaseModel):
    """A reply.

    Parameters:
        id: Unique identifier for the reply.
        status: ``"in_progress"``, ``"completed"``, ``"cancelled"``,
            ``"incomplete"`` or ``"failed"``.
        status_details: Why it ended the way it did.
        usage: Token usage, once it is done.
    """

    id: str | None = None
    status: str | None = None
    status_details: ResponseStatusDetails | None = None
    usage: Usage | None = None


class ServerConversationItem(BaseModel):
    """A conversation item, as the server reports it.

    Parameters:
        id: Unique identifier for the item.
        type: Item type, such as ``"message"``.
        role: Who the item is from: ``"user"``, ``"assistant"``,
            ``"developer"`` or ``"delegation_output"``.
    """

    id: str | None = None
    type: str | None = None
    role: str | None = None


class ServerEvent(BaseModel):
    """Base class for events the server sends.

    Parameters:
        event_id: Unique identifier for the event.
        type: The event type.
    """

    event_id: str = ""
    type: str


class ErrorEvent(ServerEvent):
    """An error. Sent instead of ``session.created`` for a refused handshake.

    Parameters:
        type: Always ``"error"``.
        error: Error details.
    """

    type: Literal["error"]
    error: RealtimeError = Field(default_factory=RealtimeError)


class SessionCreatedEvent(ServerEvent):
    """The session is open.

    Parameters:
        type: Always ``"session.created"``.
        session: The session's configuration as the server holds it.
    """

    type: Literal["session.created"]
    session: dict[str, Any] = Field(default_factory=dict)


class InputAudioBufferSpeechStartedEvent(ServerEvent):
    """The user started speaking.

    Parameters:
        type: Always ``"input_audio_buffer.speech_started"``.
        item_id: The user turn the speech belongs to.
        audio_start_ms: When the speech started, in the session's audio.
    """

    type: Literal["input_audio_buffer.speech_started"]
    item_id: str | None = None
    audio_start_ms: int = 0


class InputAudioBufferSpeechStoppedEvent(ServerEvent):
    """The user stopped speaking.

    Parameters:
        type: Always ``"input_audio_buffer.speech_stopped"``.
        item_id: The user turn the speech belongs to.
        audio_end_ms: When the speech ended, in the session's audio.
    """

    type: Literal["input_audio_buffer.speech_stopped"]
    item_id: str | None = None
    audio_end_ms: int = 0


class InputAudioTranscriptionDeltaEvent(ServerEvent):
    """More of the user's transcript.

    Parameters:
        type: Always ``"conversation.item.input_audio_transcription.delta"``.
        item_id: The user turn.
        delta: Text to append to the turn's transcript so far.
    """

    type: Literal["conversation.item.input_audio_transcription.delta"]
    item_id: str | None = None
    delta: str = ""


class InputAudioTranscriptionCompletedEvent(ServerEvent):
    """The user's transcript for a turn.

    Parameters:
        type: Always ``"conversation.item.input_audio_transcription.completed"``.
        item_id: The user turn.
        transcript: The whole transcript.
    """

    type: Literal["conversation.item.input_audio_transcription.completed"]
    item_id: str | None = None
    transcript: str = ""


class InputAudioTranscriptionFailedEvent(ServerEvent):
    """The user's turn couldn't be transcribed.

    Parameters:
        type: Always ``"conversation.item.input_audio_transcription.failed"``.
        item_id: The user turn.
        error: What went wrong.
    """

    type: Literal["conversation.item.input_audio_transcription.failed"]
    item_id: str | None = None
    error: RealtimeError = Field(default_factory=RealtimeError)


class ConversationItemAddedEvent(ServerEvent):
    """An item joined the conversation: a user turn, a reply, or an item the client created.

    Parameters:
        type: Always ``"conversation.item.added"``.
        item: The item.
        previous_item_id: The item before it.
    """

    type: Literal["conversation.item.added"]
    item: ServerConversationItem = Field(default_factory=ServerConversationItem)
    previous_item_id: str | None = None


class ResponseCreatedEvent(ServerEvent):
    """A reply started.

    Parameters:
        type: Always ``"response.created"``.
        response: The reply.
    """

    type: Literal["response.created"]
    response: Response = Field(default_factory=Response)


class ResponseOutputAudioDeltaEvent(ServerEvent):
    """More of the reply's audio.

    Parameters:
        type: Always ``"response.output_audio.delta"``.
        response_id: The reply.
        item_id: The reply's output item.
        delta: Base64-encoded mono PCM16 at 24 kHz.
    """

    type: Literal["response.output_audio.delta"]
    response_id: str | None = None
    item_id: str | None = None
    delta: str = ""

    @property
    def audio(self) -> bytes:
        """The decoded audio, empty if ``delta`` isn't valid base64."""
        try:
            return base64.b64decode(self.delta)
        except (binascii.Error, ValueError):
            return b""


class ResponseOutputAudioTranscriptDeltaEvent(ServerEvent):
    """More of the transcript of the reply's audio.

    Parameters:
        type: Always ``"response.output_audio_transcript.delta"``.
        response_id: The reply.
        item_id: The reply's output item.
        delta: Text to append to the transcript so far.
    """

    type: Literal["response.output_audio_transcript.delta"]
    response_id: str | None = None
    item_id: str | None = None
    delta: str = ""


class ResponseDoneEvent(ServerEvent):
    """A reply ended: it completed, or was cancelled, cut short or failed.

    Parameters:
        type: Always ``"response.done"``.
        response: The reply.
    """

    type: Literal["response.done"]
    response: Response = Field(default_factory=Response)


class ConversationDelegationCreatedEvent(ServerEvent):
    """The voice model handed a request off.

    With CLIENT delegation the client takes the request. With RESPONSES
    delegation the event is information only: the backend takes it.

    Parameters:
        type: Always ``"conversation.delegation.created"``.
        delegation_id: The delegation, which its result names.
    """

    type: Literal["conversation.delegation.created"]
    delegation_id: str = ""


class DelegationToolCallEvent(ServerEvent):
    """The RESPONSES backend called a function.

    Parameters:
        type: Always ``"delegation.tool_call"``.
        delegation_id: The delegation the call is part of.
        call_id: The call, which its result names.
        name: The function's name.
        arguments: The arguments, as a JSON object string.
    """

    type: Literal["delegation.tool_call"]
    delegation_id: str = ""
    call_id: str = ""
    name: str = ""
    arguments: str = "{}"

    @field_validator("arguments", mode="before")
    @classmethod
    def _arguments_as_json(cls, value: Any) -> Any:
        if isinstance(value, dict | list):
            return json.dumps(value)
        return "{}" if value is None else value


class DelegationResponseDoneEvent(ServerEvent):
    """A step of a RESPONSES delegation ended.

    A completed step either called functions, announced before this as
    ``delegation.tool_call`` events, or answered in ``output_text``, which
    ends the delegation. A step that failed on a Model API error leaves the
    delegation open; any other failure ends it.

    Parameters:
        type: Always ``"delegation.response.done"``.
        delegation_id: The delegation.
        status: ``"completed"``, ``"superseded"``, ``"cancelled"`` or
            ``"failed"``.
        output_text: What the backend answered, when it answered.
        error: The error, for a failed step.
        usage: The backend's token usage.
    """

    type: Literal["delegation.response.done"]
    delegation_id: str = ""
    status: str = "completed"
    output_text: str | None = None
    error: RealtimeError | None = None
    usage: Usage | None = None


class SafetyViolationEvent(ServerEvent):
    """A safety check blocked the user's input or the reply.

    Parameters:
        type: Always ``"safety_violation"``.
        violation_type: ``"PROMPT"`` or ``"RESPONSE"``.
    """

    type: Literal["safety_violation"]
    violation_type: str = ""


class MalformedEventError(ValueError):
    """A server event of a known type whose fields don't validate.

    Its message names the event type and the type of the validation error,
    never the fields' values, which can hold transcript text.
    """

    def __init__(self, event_type: str, error_type: str):
        """Initialize the error.

        Args:
            event_type: The event's type.
            error_type: The type of the validation error.
        """
        super().__init__(f"malformed {event_type} event ({error_type})")
        self.event_type = event_type
        self.error_type = error_type


_server_event_types: dict[str, type[ServerEvent]] = {
    "error": ErrorEvent,
    "session.created": SessionCreatedEvent,
    "input_audio_buffer.speech_started": InputAudioBufferSpeechStartedEvent,
    "input_audio_buffer.speech_stopped": InputAudioBufferSpeechStoppedEvent,
    "conversation.item.input_audio_transcription.delta": InputAudioTranscriptionDeltaEvent,
    "conversation.item.input_audio_transcription.completed": InputAudioTranscriptionCompletedEvent,
    "conversation.item.input_audio_transcription.failed": InputAudioTranscriptionFailedEvent,
    "conversation.item.added": ConversationItemAddedEvent,
    "response.created": ResponseCreatedEvent,
    "response.output_audio.delta": ResponseOutputAudioDeltaEvent,
    "response.output_audio_transcript.delta": ResponseOutputAudioTranscriptDeltaEvent,
    "response.done": ResponseDoneEvent,
    "conversation.delegation.created": ConversationDelegationCreatedEvent,
    "delegation.tool_call": DelegationToolCallEvent,
    "delegation.response.done": DelegationResponseDoneEvent,
    "safety_violation": SafetyViolationEvent,
}


def parse_server_event(raw: str | bytes) -> ServerEvent | None:
    """Parse one frame from the server.

    The envelope's ``type`` names the event. An envelope whose ``message`` is
    missing or not an object parses with the event's defaults.

    Args:
        raw: The frame.

    Returns:
        The event, or ``None`` for a binary frame, one that isn't a JSON
        object, or an event type with no model here.

    Raises:
        MalformedEventError: If a known event's fields don't validate.
    """
    if not isinstance(raw, str):
        return None
    try:
        envelope = json.loads(raw)
    except ValueError:
        return None
    if not isinstance(envelope, dict):
        return None
    message = envelope.get("message")
    if not isinstance(message, dict):
        message = {}
    event_type = envelope.get("type") or message.get("type")
    if not isinstance(event_type, str):
        return None
    model = _server_event_types.get(event_type)
    if model is None:
        return None
    event_id = envelope.get("event_id")
    try:
        return model.model_validate(
            {
                **message,
                "type": event_type,
                "event_id": event_id if isinstance(event_id, str) else "",
            }
        )
    except ValidationError as e:
        # Raised without the validation error, whose text quotes the values.
        raise MalformedEventError(event_type, type(e).__name__) from None
