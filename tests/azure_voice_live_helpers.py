#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""A fake Voice Live connection for the Azure Voice Live tests."""

import asyncio
import base64
import json
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

from pipecat.frames.frames import ErrorFrame, Frame, LLMContextFrame
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.frame_processor import FrameDirection
from pipecat.services.azure.voice_live import events
from pipecat.services.azure.voice_live.llm import AzureVoiceLiveLLMService
from pipecat.utils.asyncio.task_manager import TaskManager
from tests.frame_processor_helpers import frame_processor_setup

RESPONSE_ID = "resp_1"
ITEM_ID = "msg_1"

SESSION_CREATED = {"type": "session.created", "event_id": "ev_session", "session": {}}
SESSION_UPDATED = {"type": "session.updated", "event_id": "ev_session_updated", "session": {}}


def response_created(response_id: str = RESPONSE_ID) -> dict[str, Any]:
    return {"type": "response.created", "event_id": "ev_created", "response": {"id": response_id}}


def response_done(status: str = "completed", response_id: str = RESPONSE_ID) -> dict[str, Any]:
    return {
        "type": "response.done",
        "event_id": "ev_done",
        "response": {
            "object": "realtime.response",
            "id": response_id,
            "status": status,
            "status_details": None,
            "output": [],
        },
    }


def audio_delta(
    payload: bytes = b"\x00\x01\x02\x03", *, item_id: str = ITEM_ID, response_id: str = RESPONSE_ID
) -> dict[str, Any]:
    return {
        "type": "response.audio.delta",
        "event_id": "ev_audio",
        "response_id": response_id,
        "item_id": item_id,
        "output_index": 0,
        "content_index": 0,
        "delta": base64.b64encode(payload).decode(),
    }


def audio_done(item_id: str = ITEM_ID) -> dict[str, Any]:
    return {
        "type": "response.audio.done",
        "event_id": "ev_audio_done",
        "response_id": RESPONSE_ID,
        "item_id": item_id,
        "output_index": 0,
        "content_index": 0,
    }


def assistant_item_added() -> dict[str, Any]:
    return {
        "type": "response.output_item.added",
        "event_id": "ev_item",
        "response_id": RESPONSE_ID,
        "output_index": 0,
        "item": {
            "id": ITEM_ID,
            "object": "realtime.item",
            "type": "message",
            "status": "incomplete",
            "role": "assistant",
            "content": [],
        },
    }


def transcription_completed(transcript: str, item_id: str = "item_u") -> dict[str, Any]:
    return {
        "type": "conversation.item.input_audio_transcription.completed",
        "event_id": "ev_transcription",
        "item_id": item_id,
        "content_index": 0,
        "transcript": transcript,
    }


class FakeVoiceLiveSocket:
    """An open Voice Live connection that records what is sent and receives what a test feeds.

    ``feed()`` returns once the service has handled the events and is waiting
    for the next one.
    """

    def __init__(self):
        self.sent: list[dict[str, Any]] = []
        self.send_error: Exception | None = None
        self.close_error: Exception | None = None
        self._events: asyncio.Queue[str | Exception | None] = asyncio.Queue()
        self._idle = asyncio.Event()

    async def feed(self, *events: dict[str, Any]):
        """Hand the service server events and wait until it has handled them."""
        for event in events:
            self._idle.clear()
            self._events.put_nowait(json.dumps(event))
            await asyncio.wait_for(self._idle.wait(), timeout=5)

    def end(self, error: Exception | None = None):
        """End the connection from the server's side, with an error if given."""
        self._events.put_nowait(error)

    def of_type(self, event_type: str) -> list[dict[str, Any]]:
        """The client events sent of one type, such as ``response.create``."""
        return [e for e in self.sent if e["type"] == event_type]

    def kinds(self) -> list[str]:
        """The type of every client event sent."""
        return [e["type"] for e in self.sent]

    def user_texts(self) -> list[str]:
        """The text of every user message item sent."""
        texts = []
        for event in self.of_type("conversation.item.create"):
            if event["item"].get("role") == "user":
                texts.extend(c["text"] for c in event["item"].get("content", []) if c.get("text"))
        return texts

    def tool_outputs(self) -> list[tuple[str, str]]:
        """The ``(call_id, output)`` of every tool result sent."""
        return [
            (e["item"]["call_id"], e["item"]["output"])
            for e in self.of_type("conversation.item.create")
            if e["item"]["type"] == "function_call_output"
        ]

    async def send(self, message: str):
        if self.send_error:
            raise self.send_error
        self.sent.append(json.loads(message))

    async def close(self):
        if self.close_error:
            raise self.close_error
        self._events.put_nowait(None)
        # A real close waits for the closing handshake.
        await asyncio.sleep(0)

    def __aiter__(self):
        return self

    async def __anext__(self) -> str:
        if self._events.empty():
            self._idle.set()
        event = await self._events.get()
        if event is None:
            raise StopAsyncIteration
        if isinstance(event, Exception):
            raise event
        return event


class VoiceLive:
    """A service connected to fake Voice Live connections, with the frames it pushes."""

    def __init__(self, service: AzureVoiceLiveLLMService):
        self.service = service
        self.sockets: list[FakeVoiceLiveSocket] = []
        self.connections: list[tuple[str, dict[str, str]]] = []
        self.connect_error: Exception | None = None
        self.frames: list[Frame] = []

    @property
    def socket(self) -> FakeVoiceLiveSocket:
        """The most recent connection."""
        return self.sockets[-1]

    @property
    def errors(self) -> list[ErrorFrame]:
        return self.of_types(ErrorFrame)

    def of_types(self, *types: type) -> list[Any]:
        """The frames pushed of the given types."""
        return [f for f in self.frames if isinstance(f, types)]

    async def connect(self, uri: str, additional_headers: dict[str, str]):
        self.connections.append((uri, additional_headers))
        if self.connect_error:
            raise self.connect_error
        self.sockets.append(FakeVoiceLiveSocket())
        return self.socket

    async def send(self, frame: Frame, direction: FrameDirection = FrameDirection.DOWNSTREAM):
        """Process a frame in the service."""
        await self.service.process_frame(frame, direction)

    async def start_conversation(self, context: LLMContext):
        """Hand the service its first context and let the response it asks for finish.

        Clears what was sent and pushed so far.
        """
        await self.send(LLMContextFrame(context=context))
        await self.socket.feed(response_created("resp_0"), response_done(response_id="resp_0"))
        self.socket.sent.clear()
        self.frames.clear()

    async def wait_for(self, condition: Callable[[], bool]):
        """Wait until a condition holds, such as a background task having run."""
        async with asyncio.timeout(5):
            while not condition():
                await asyncio.sleep(0.01)


def voice_live_service(
    session: events.SessionProperties | None = None, **kwargs: Any
) -> AzureVoiceLiveLLMService:
    """Build a service with a test key, optionally with its session properties."""
    kwargs.setdefault("api_key", "test-key")
    kwargs.setdefault("endpoint", "https://my-resource.services.ai.azure.com")
    if session is not None:
        kwargs["settings"] = AzureVoiceLiveLLMService.Settings(session_properties=session)
    return AzureVoiceLiveLLMService(**kwargs)


@asynccontextmanager
async def connected(
    service: AzureVoiceLiveLLMService,
    *,
    session_ready: bool = True,
    connect_error: Exception | None = None,
    **setup_kwargs: Any,
) -> AsyncIterator[VoiceLive]:
    """Set a service up against fake Voice Live connections.

    Args:
        service: The service to set up.
        session_ready: Whether to report the session configured, so the
            service can create responses.
        connect_error: An error every connection attempt raises.
        **setup_kwargs: Any ``FrameProcessorSetup`` field, such as sample rates.
    """
    live = VoiceLive(service)
    live.connect_error = connect_error

    @service.event_handler("on_before_push_frame")
    async def on_before_push_frame(processor, frame):
        live.frames.append(frame)

    task_manager = TaskManager()
    # A function call reads its resources from the pipeline worker.
    setup_kwargs.setdefault(
        "pipeline_worker", SimpleNamespace(app_resources=None, worker_runner=None)
    )
    with patch("pipecat.services.azure.voice_live.llm.websocket_connect", live.connect):
        await service.setup(frame_processor_setup(task_manager, **setup_kwargs))
        try:
            if session_ready and live.sockets:
                await live.socket.feed(SESSION_UPDATED)
            yield live
        finally:
            for socket in live.sockets:
                socket.close_error = None
            await service.cleanup()
            for task in list(task_manager.current_tasks()):
                await task_manager.cancel_task(task)


def session_properties(service: AzureVoiceLiveLLMService) -> events.SessionProperties:
    """The session properties a service holds in its settings."""
    settings = service.settings
    assert isinstance(settings, AzureVoiceLiveLLMService.Settings)
    props = settings.session_properties
    assert isinstance(props, events.SessionProperties)
    return props
