#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Event models for the Gemini Live Interactions API (WebSocket transport).

The Live Interactions API serves Google's ``gemini-live-1`` and
``gemini-live-duplex-1`` models. An interaction is created with
``POST /v1beta/interactions``; a client then attaches to it over
``wss://generativelanguage.googleapis.com/v1beta/interactions/live`` with an
``interaction.connect`` event, streams audio (and optionally video) in, and
receives audio, transcripts and function calls out. Every event carries an
``event_type``; the server may batch several events into one frame as
``{"events": [...]}``.

Server events are parsed leniently: unrecognised fields are kept, and event
types this module doesn't model become :class:`UnknownServerEvent` rather than
errors, so an addition to the API doesn't break the receive loop.

See https://aistudio.google.com/docs/live-api/live-interactions
"""

import json
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict

#
# client events
#


class ClientEvent(BaseModel):
    """Base class for events sent to the Live Interactions API."""

    event_type: str

    def to_payload(self) -> dict[str, Any]:
        """Render the event as the JSON payload to send.

        Unset optional fields are omitted.

        Returns:
            The payload.
        """
        return self.model_dump(exclude_none=True)


class ConnectEvent(ClientEvent):
    """Attach this WebSocket to an existing interaction. The first message on a socket.

    Parameters:
        event_type: Always "interaction.connect".
        id: The interaction's id, from ``POST /interactions``.
    """

    event_type: Literal["interaction.connect"] = "interaction.connect"
    id: str


class InputAudioAppendEvent(ClientEvent):
    """Append 16 kHz, 16-bit mono PCM audio.

    Parameters:
        event_type: Always "input.audio.append".
        data: Base64-encoded PCM bytes.
    """

    event_type: Literal["input.audio.append"] = "input.audio.append"
    data: str


class InputVideoAppendEvent(ClientEvent):
    """Append one video frame. The API takes about one frame per second.

    Parameters:
        event_type: Always "input.video.append".
        mime_type: The frame's encoding, e.g. "image/jpeg".
        data: Base64-encoded image bytes.
        stream_id: Optional name of the video stream the frame belongs to.
    """

    event_type: Literal["input.video.append"] = "input.video.append"
    mime_type: str
    data: str
    stream_id: str | None = None


class FunctionResultEvent(ClientEvent):
    """Answer a ``function_call`` event.

    Parameters:
        event_type: Always "function_result".
        call_id: The ``call_id`` of the function call being answered.
        name: The function's name.
        is_error: Whether the result reports a failure.
        result: The function's result.
    """

    event_type: Literal["function_result"] = "function_result"
    call_id: str
    name: str
    is_error: bool = False
    result: Any = None


class CompleteEvent(ClientEvent):
    """Ask the server to end the interaction; it answers with ``interaction.completed``.

    Parameters:
        event_type: Always "interaction.complete".
    """

    event_type: Literal["interaction.complete"] = "interaction.complete"


#
# server events
#


class ServerEvent(BaseModel):
    """Base class for events received from the Live Interactions API.

    Unknown fields are retained so events keep parsing as the API grows.

    Parameters:
        event_type: The event type.
    """

    model_config = ConfigDict(extra="allow")

    event_type: str


class OutputAudioAppendEvent(ServerEvent):
    """A chunk of model audio: 24 kHz, 16-bit mono PCM unless ``mime_type`` says otherwise.

    Parameters:
        event_type: Always "output.audio.append".
        data: Base64-encoded audio bytes.
        mime_type: The audio's encoding, e.g. "audio/pcm;rate=24000".
        stream_id: The output stream the chunk belongs to.
    """

    event_type: Literal["output.audio.append"]
    data: str | None = None
    mime_type: str | None = None
    stream_id: str | None = None


class TranscriptStartEvent(ServerEvent):
    """A new transcript begins, of the user's speech or the model's.

    Parameters:
        event_type: Always "output.transcript.start".
        transcript_id: Identifies the transcript's later deltas and stop.
        source: Whose speech it transcribes: "user" or "model".
    """

    event_type: Literal["output.transcript.start"]
    transcript_id: str | None = None
    source: str | None = None


class TranscriptDeltaEvent(ServerEvent):
    """Text for a transcript.

    Parameters:
        event_type: Always "output.transcript.delta".
        transcript_id: The transcript the text belongs to.
        text: The text.
        transcription_type: "interim" (may still change) or "final".
    """

    event_type: Literal["output.transcript.delta"]
    transcript_id: str | None = None
    text: str | None = None
    transcription_type: str | None = None


class TranscriptStopEvent(ServerEvent):
    """A transcript ends.

    Parameters:
        event_type: Always "output.transcript.stop".
        transcript_id: The transcript that ended.
    """

    event_type: Literal["output.transcript.stop"]
    transcript_id: str | None = None


class FunctionCallEvent(ServerEvent):
    """The model calls a client-side function.

    Parameters:
        event_type: Always "function_call".
        call_id: Identifies the call; the result must carry it.
        name: The function's name.
        arguments: The function's arguments.
    """

    event_type: Literal["function_call"]
    call_id: str | None = None
    name: str | None = None
    arguments: dict[str, Any] | None = None


class ErrorDetails(BaseModel):
    """Error details.

    Parameters:
        code: The error code.
        message: A human-readable message.
    """

    model_config = ConfigDict(extra="allow")

    code: Any = None
    message: str | None = None


class ErrorEvent(ServerEvent):
    """An error reported by the server.

    Parameters:
        event_type: Always "error".
        error: The error details.
    """

    event_type: Literal["error"]
    error: ErrorDetails | None = None


class StatusUpdateEvent(ServerEvent):
    """The interaction's status changed, or a periodic usage report.

    Parameters:
        event_type: Always "interaction.status_update".
        status: E.g. "in_progress", "requires_action", "idle", "completed",
            "failed" or "cancelled".
        usage: Cumulative usage, when reported.
    """

    event_type: Literal["interaction.status_update"]
    status: str | None = None
    usage: dict[str, Any] | None = None


class TerminalEvent(ServerEvent):
    """The interaction ended: "interaction.completed" or "interaction.cancelled".

    Parameters:
        event_type: The terminal event's type.
        status: The interaction's final status.
        usage: Final cumulative usage, when reported.
    """

    status: str | None = None
    usage: dict[str, Any] | None = None


class UnknownServerEvent(ServerEvent):
    """A server event this module doesn't model; its fields are retained as extras."""


#: Events after which the interaction accepts no more input.
TERMINAL_EVENT_TYPES = frozenset({"interaction.completed", "interaction.cancelled"})

_server_event_types: dict[str, type[ServerEvent]] = {
    "output.audio.append": OutputAudioAppendEvent,
    "output.transcript.start": TranscriptStartEvent,
    "output.transcript.delta": TranscriptDeltaEvent,
    "output.transcript.stop": TranscriptStopEvent,
    "function_call": FunctionCallEvent,
    "error": ErrorEvent,
    "interaction.status_update": StatusUpdateEvent,
    "interaction.completed": TerminalEvent,
    "interaction.cancelled": TerminalEvent,
}


def parse_server_events(message: str | bytes) -> list[ServerEvent]:
    """Parse one server frame into its events, in wire order.

    A frame holds one event, or several as ``{"events": [...]}``. Event types
    this module doesn't model become :class:`UnknownServerEvent`.

    Args:
        message: The JSON text of one server frame, as ``str`` or UTF-8 ``bytes``.

    Returns:
        The parsed events.

    Raises:
        ValueError: If the text isn't JSON, holds an item that isn't an object
            with a string ``event_type``, or a modeled event fails validation.
    """
    try:
        data = json.loads(message)
    except json.JSONDecodeError as e:
        raise ValueError(f"Invalid server event JSON: {e}") from e
    items = data["events"] if isinstance(data, dict) and "events" in data else [data]
    if not isinstance(items, list):
        raise ValueError(f"Server frame's events is not a list: {message!r}")
    parsed: list[ServerEvent] = []
    for item in items:
        if not isinstance(item, dict) or not isinstance(item.get("event_type"), str):
            raise ValueError(f"Server event is not an object with a string event_type: {item}")
        event_type = item["event_type"]
        model = _server_event_types.get(event_type, UnknownServerEvent)
        try:
            parsed.append(model.model_validate(item))
        except Exception as e:
            raise ValueError(f"Invalid {event_type} server event: {e}") from e
    return parsed
