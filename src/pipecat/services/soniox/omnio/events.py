#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Message models for the Soniox Omnio Interactions WebSocket API.

The client opens an interaction with ``create``, streams the user's audio as
binary frames, plays Omnio's outputs and reports how much of each the user has
heard with ``position``. Everything else is JSON in both directions.

Server messages are parsed leniently: unrecognised fields are kept, and
message types this module doesn't model become :class:`UnknownServerEvent`
rather than errors, so an addition to the API doesn't break the receive loop.

See https://docs.soniox.com/api-reference/interactions/websocket-api
"""

import json
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict

#
# client events
#


class ClientEvent(BaseModel):
    """Base class for messages sent to the Interactions API."""

    def to_payload(self) -> dict[str, Any]:
        """Render the message as the JSON payload to send.

        Unset optional fields are omitted, so the server applies its defaults.

        Returns:
            The payload.
        """
        return self.model_dump(exclude_none=True)


class CreateEvent(ClientEvent):
    """Opens an interaction. The first message on the socket.

    Parameters:
        type: Message type, always "create".
        model: The interaction model.
        voice: The voice Omnio speaks with.
        instructions: The instructions that define Omnio for the application.
        speed: Speech rate, 0.7 to 1.3.
        language_hints: Languages the user is expected to speak.
        initial_language: The language Omnio starts in.
        single_language: Whether to keep the whole interaction in one language.
        timezone: IANA time zone of the user.
        recognition_context: Domain, names and terms the user may say.
        voice_isolation_enabled: Whether to hear only the user.
        opening: Who speaks first (``{"mode": "user" | "agent", "text": ...}``).
        tools: Tool definitions.
        typing_enabled: Whether ``user_text`` messages are accepted.
        user_events_enabled: Whether ``event`` messages with source ``user`` are accepted.
        system_events_enabled: Whether ``event`` messages with source ``system`` are accepted.
        input_audio_format: Encoding of the audio the client sends.
        input_sample_rate: Sample rate of the audio the client sends.
        output_audio_format: Encoding of Omnio's audio.
        output_sample_rate: Sample rate of Omnio's audio.
        max_duration_ms: Longest time the interaction can stay connected.
        client_reference_id: Identifier the client chooses for the interaction.
        return_timestamps: Whether Omnio's audio carries the timing of its characters.
        history: Earlier conversation items, in transcript form.
        initial_state: Application state as the interaction starts.
    """

    type: Literal["create"] = "create"
    model: str
    voice: str
    instructions: str
    speed: float | None = None
    language_hints: list[str] | None = None
    initial_language: str | None = None
    single_language: bool | None = None
    timezone: str | None = None
    recognition_context: dict[str, Any] | None = None
    voice_isolation_enabled: bool | None = None
    opening: dict[str, Any] | None = None
    tools: list[dict[str, Any]] | None = None
    typing_enabled: bool | None = None
    user_events_enabled: bool | None = None
    system_events_enabled: bool | None = None
    input_audio_format: str | None = None
    input_sample_rate: int | None = None
    output_audio_format: str | None = None
    output_sample_rate: int | None = None
    max_duration_ms: int | None = None
    return_timestamps: bool | None = None
    client_reference_id: str | None = None
    history: list[dict[str, Any]] | None = None
    initial_state: dict[str, str | None] | None = None


class PositionEvent(ClientEvent):
    """Reports how much of an output the user has heard.

    Parameters:
        type: Message type, always "position".
        output_index: The output reported on.
        played_s: Seconds of the output heard, from its start.
        done: Whether the user has heard the output to its end, or it was cancelled.
    """

    type: Literal["position"] = "position"
    output_index: int
    played_s: float
    done: bool


class UserTextEvent(ClientEvent):
    """Text the user typed.

    Parameters:
        type: Message type, always "user_text".
        text: The text.
    """

    type: Literal["user_text"] = "user_text"
    text: str


class EventReportEvent(ClientEvent):
    """An ``event`` message: something the user did besides speaking, or that happened elsewhere.

    Parameters:
        type: Message type, always "event".
        content: What happened.
        source: ``user`` or ``system``.
        allow_interrupting_user: Whether Omnio may act on it while the user speaks.
    """

    type: Literal["event"] = "event"
    content: str
    source: Literal["user", "system"]
    allow_interrupting_user: bool | None = None


class StateEvent(ClientEvent):
    """Sets one named part of the application state.

    Parameters:
        type: Message type, always "state".
        name: The state's name.
        content: Its value, or ``None`` when that part of the application is gone.
    """

    type: Literal["state"] = "state"
    name: str
    content: str | None

    def to_payload(self) -> dict[str, Any]:
        """Render the message, keeping ``content`` even when it is ``None``.

        Returns:
            The payload.
        """
        return {**super().to_payload(), "content": self.content}


class ToolResultEvent(ClientEvent):
    """Answers a ``tool_call`` with its output or the reason it failed.

    Parameters:
        type: Message type, always "tool_result".
        call_id: The call answered.
        result: The tool's output.
        error: Why the call failed.
    """

    type: Literal["tool_result"] = "tool_result"
    call_id: str
    result: str | None = None
    error: str | None = None


class StopAgentOutputEvent(ClientEvent):
    """Stops the output Omnio is speaking.

    Parameters:
        type: Message type, always "stop_agent_output".
    """

    type: Literal["stop_agent_output"] = "stop_agent_output"


class StopEvent(ClientEvent):
    """Ends the interaction.

    Parameters:
        type: Message type, always "stop".
    """

    type: Literal["stop"] = "stop"


#
# server events
#


class ServerEvent(BaseModel):
    """Base class for messages received from the Interactions API.

    Unknown fields are retained so messages keep parsing as the API grows.

    Parameters:
        type: The message type.
    """

    model_config = ConfigDict(extra="allow")

    type: str


class InteractionReadyEvent(ServerEvent):
    """The interaction is created and takes audio.

    Parameters:
        type: Message type, always "interaction_ready".
        interaction_id: The interaction's ID.
        output_sample_rate: Sample rate of Omnio's audio.
    """

    type: Literal["interaction_ready"]
    interaction_id: str | None = None
    output_sample_rate: int | None = None


class InteractionEndedEvent(ServerEvent):
    """The interaction ended.

    Parameters:
        type: Message type, always "interaction_ended".
        reason: Why it ended.
        message: Details, when there are any.
    """

    type: Literal["interaction_ended"]
    reason: str
    message: str | None = None


class ErrorEvent(ServerEvent):
    """An error that ends the interaction.

    Parameters:
        type: Message type, always "error".
        error_code: HTTP-style status code.
        error_type: Machine-readable error type.
        error_message: Human-readable description.
        request_id: The interaction ID, when there is one.
        validation_errors: Per-field details of a rejected ``create``.
    """

    type: Literal["error"]
    error_code: int | None = None
    error_type: str | None = None
    error_message: str | None = None
    request_id: str | None = None
    validation_errors: list[dict[str, Any]] | None = None


class RejectedEvent(ServerEvent):
    """A client message the server refused; the interaction continues.

    Parameters:
        type: ``message_rejected``, ``user_text_rejected``, ``event_rejected``
            or ``state_rejected``.
        reason: Why it was refused.
        message: Human-readable description.
    """

    type: Literal["message_rejected", "user_text_rejected", "event_rejected", "state_rejected"]
    reason: str | None = None
    message: str | None = None


class UserHearingEvent(ServerEvent):
    """What Omnio is hearing of the user's current speech.

    Parameters:
        type: Message type, always "user_hearing".
        final: Text that won't change.
        nonfinal: Text that may still change.
    """

    type: Literal["user_hearing"]
    final: str = ""
    nonfinal: str = ""


class UserInputEvent(ServerEvent):
    """The user's words that Omnio took in, spoken or typed.

    Parameters:
        type: Message type, always "user_input".
        text: The words.
        typed: Whether the user typed them.
    """

    type: Literal["user_input"]
    text: str
    typed: bool = False


class EventRecordedEvent(ServerEvent):
    """An ``event`` the client sent has entered the conversation.

    Parameters:
        type: Message type, always "event_recorded".
        content: The event's content.
        source: ``user`` or ``system``.
    """

    type: Literal["event_recorded"]
    content: str
    source: str


class AgentOutputStartEvent(ServerEvent):
    """Omnio begins an output.

    Parameters:
        type: Message type, always "agent_output_start".
        output_index: The output, numbered in increasing order on the connection.
    """

    type: Literal["agent_output_start"]
    output_index: int


class AgentOutputTextEvent(ServerEvent):
    """A chunk of an output's text.

    Parameters:
        type: Message type, always "agent_output_text".
        output_index: The output, numbered in increasing order on the connection.
        text: The chunk.
    """

    type: Literal["agent_output_text"]
    output_index: int
    text: str


class AudioTimestamps(BaseModel):
    """The timing of the characters spoken in one chunk of an output's audio.

    Parameters:
        characters: The characters, in speaking order.
        character_start_times_seconds: When each character starts, from the output's start.
        character_end_times_seconds: When each character ends, from the output's start.
    """

    characters: list[str]
    character_start_times_seconds: list[float]
    character_end_times_seconds: list[float]


class AgentOutputAudioEvent(ServerEvent):
    """A chunk of an output's audio.

    Parameters:
        type: Message type, always "agent_output_audio".
        output_index: The output, numbered in increasing order on the connection.
        audio: Base64-encoded audio; empty when the message carries only timestamps.
        timestamps: The characters spoken in the chunk, when ``return_timestamps`` is set.
    """

    type: Literal["agent_output_audio"]
    output_index: int
    audio: str = ""
    timestamps: AudioTimestamps | None = None


class AgentOutputTextEndEvent(ServerEvent):
    """The output's whole text.

    Parameters:
        type: Message type, always "agent_output_text_end".
        output_index: The output, numbered in increasing order on the connection.
        text: The text, which replaces the chunks.
    """

    type: Literal["agent_output_text_end"]
    output_index: int
    text: str


class AgentOutputEndEvent(ServerEvent):
    """The output's last audio was sent.

    Parameters:
        type: Message type, always "agent_output_end".
        output_index: The output, numbered in increasing order on the connection.
    """

    type: Literal["agent_output_end"]
    output_index: int


class AgentOutputCancelEvent(ServerEvent):
    """The output is cancelled; its unplayed audio must be dropped.

    Parameters:
        type: Message type, always "agent_output_cancel".
        output_index: The output, numbered in increasing order on the connection.
        cause: Who stopped it, for display only.
    """

    type: Literal["agent_output_cancel"]
    output_index: int
    cause: str | None = None


class AgentOutputHeardEvent(ServerEvent):
    """What the user heard of a cancelled output. The last message about it.

    Parameters:
        type: Message type, always "agent_output_heard".
        output_index: The output, numbered in increasing order on the connection.
        text: The heard text; empty when the user heard none of it.
    """

    type: Literal["agent_output_heard"]
    output_index: int
    text: str


class ToolCallEvent(ServerEvent):
    """Omnio calls a function tool, which the client runs.

    Parameters:
        type: Message type, always "tool_call".
        call_id: The call's ID.
        name: The tool's name.
        arguments: The arguments, as JSON text.
    """

    type: Literal["tool_call"]
    call_id: str
    name: str
    arguments: str


class ToolCancelEvent(ServerEvent):
    """A function call timed out or the interaction is ending.

    Parameters:
        type: Message type, always "tool_cancel".
        call_id: The call's ID.
    """

    type: Literal["tool_cancel"]
    call_id: str


class ToolProgressEvent(ServerEvent):
    """Progress of a tool call of any kind, for display.

    Parameters:
        type: ``tool_start``, ``tool_pending`` or ``tool_result``.
        call_id: The call's ID.
    """

    type: Literal["tool_start", "tool_pending", "tool_result"]
    call_id: str | None = None


class UnknownServerEvent(ServerEvent):
    """A server message this module doesn't model; its fields are retained as extras."""


_server_event_types: dict[str, type[ServerEvent]] = {
    "interaction_ready": InteractionReadyEvent,
    "interaction_ended": InteractionEndedEvent,
    "error": ErrorEvent,
    "message_rejected": RejectedEvent,
    "user_text_rejected": RejectedEvent,
    "event_rejected": RejectedEvent,
    "state_rejected": RejectedEvent,
    "user_hearing": UserHearingEvent,
    "user_input": UserInputEvent,
    "event_recorded": EventRecordedEvent,
    "agent_output_start": AgentOutputStartEvent,
    "agent_output_text": AgentOutputTextEvent,
    "agent_output_audio": AgentOutputAudioEvent,
    "agent_output_text_end": AgentOutputTextEndEvent,
    "agent_output_end": AgentOutputEndEvent,
    "agent_output_cancel": AgentOutputCancelEvent,
    "agent_output_heard": AgentOutputHeardEvent,
    "tool_call": ToolCallEvent,
    "tool_cancel": ToolCancelEvent,
    "tool_start": ToolProgressEvent,
    "tool_pending": ToolProgressEvent,
    "tool_result": ToolProgressEvent,
}


def parse_server_event(message: str | bytes) -> ServerEvent:
    """Parse a server message from its JSON text.

    Message types this module doesn't model become :class:`UnknownServerEvent`.

    Args:
        message: The JSON text of one server message, as ``str`` or UTF-8 ``bytes``.

    Returns:
        The parsed message.

    Raises:
        ValueError: If the text isn't a JSON object with a string ``type``, or
            a modeled message fails validation.
    """
    try:
        data = json.loads(message)
    except json.JSONDecodeError as e:
        raise ValueError(f"Invalid server message JSON: {e}") from e
    if not isinstance(data, dict) or not isinstance(data.get("type"), str):
        raise ValueError(f"Server message is not an object with a string type: {message!r}")

    event_type = data["type"]
    model = _server_event_types.get(event_type, UnknownServerEvent)
    try:
        return model.model_validate(data)
    except Exception as e:
        raise ValueError(f"Invalid {event_type} server message: {e}") from e
