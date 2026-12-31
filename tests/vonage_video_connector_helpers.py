#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""A fake Vonage Video Connector for running the Vonage transport without a session.

Importing this module installs a fake ``vonage_video_connector`` package, with
models shaped like the connector's, so the transport imports whether or not the
connector is installed. Import the transport's classes from here, so the fake is
in place first.

``FakeVonageVideoClient`` stands in for the connector's ``VonageVideoClient``: it
records every call and fires the connector's callbacks from another thread, as
the connector does. ``VonageClientRun`` runs a ``VonageClient`` on it and records
what a listener hears. ``VonageCall`` runs a ``VonageVideoConnectorTransport`` in
a pipeline, recording the frames it pushes and the events it emits.
"""

import asyncio
import contextlib
import sys
import threading
import types
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass
from datetime import datetime
from typing import Any
from unittest.mock import patch

from pipecat.frames.frames import EndFrame, ErrorFrame, Frame, PipelineFlushFrame
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineWorker, WorkerParams
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.utils.asyncio.task_manager import TaskManager
from tests.frame_processor_helpers import frame_processor_setup

APPLICATION_ID = "test-app-id"
SESSION_ID = "test-session-id"
TOKEN = "test-token"

WAIT_TIMEOUT_SECS = 5

# Where the transport's client builds the connector's client.
SDK_CLIENT = "pipecat.transports.vonage.client.vonage_video.VonageVideoClient"


async def wait_until(predicate: Callable[[], Any], what: str):
    """Wait for ``predicate`` to hold, failing the test if it doesn't in time."""
    try:
        async with asyncio.timeout(WAIT_TIMEOUT_SECS):
            while not predicate():
                await asyncio.sleep(0.01)
    except TimeoutError:
        raise AssertionError(f"timed out waiting for {what}") from None


#
# The connector's models
#


@dataclass(frozen=True)
class Session:
    id: str


@dataclass(frozen=True)
class Connection:
    id: str
    creation_time: datetime
    data: str = ""


@dataclass(frozen=True)
class Stream:
    id: str
    connection: Connection


@dataclass(frozen=True)
class Subscriber:
    stream: Stream


@dataclass(frozen=True)
class Publisher:
    stream: Stream


@dataclass(frozen=True)
class AudioData:
    sample_buffer: memoryview
    sample_rate: int
    number_of_channels: int
    number_of_frames: int


@dataclass(frozen=True)
class CaptionsData:
    text: str
    is_final: bool


@dataclass(frozen=True)
class VideoResolution:
    width: int = 640
    height: int = 480


@dataclass(frozen=True)
class VideoFrame:
    frame_buffer: memoryview
    resolution: VideoResolution
    format: str = "YUV420P"


@dataclass(frozen=True)
class SessionAudioSettings:
    sample_rate: int = 48000
    number_of_channels: int = 2


@dataclass(frozen=True)
class SessionVideoPublisherSettings:
    resolution: VideoResolution
    fps: int = 30
    format: str = "YUV420P"


@dataclass(frozen=True)
class SessionAVSettings:
    audio_publisher: SessionAudioSettings | None = None
    audio_subscribers_mix: SessionAudioSettings | None = None
    video_publisher: SessionVideoPublisherSettings | None = None


@dataclass(frozen=True)
class LoggingSettings:
    level: str = "WARN"


@dataclass(frozen=True)
class SessionSettings:
    enable_migration: bool = False
    av: SessionAVSettings | None = None
    logging: LoggingSettings | None = None


@dataclass(frozen=True)
class PublisherAudioSettings:
    enable_stereo_mode: bool = True
    enable_opus_dtx: bool = False


@dataclass(frozen=True)
class PublisherSettings:
    name: str
    has_audio: bool
    has_video: bool
    enable_captions: bool = False
    audio_settings: PublisherAudioSettings | None = None


@dataclass(frozen=True)
class SubscriberVideoSettings:
    preferred_resolution: VideoResolution | None = None
    preferred_framerate: int | None = None


@dataclass(frozen=True)
class SubscriberSettings:
    subscribe_to_audio: bool = True
    subscribe_to_video: bool = True
    subscribe_to_captions: bool = False
    video_settings: SubscriberVideoSettings | None = None


CONNECTION = Connection(id="connection", creation_time=datetime(2026, 1, 1), data="user-data")

PUBLISHER_STREAM = Stream(id="publisher-stream", connection=CONNECTION)


def participant_stream(stream_id: str, data: str = "user-data") -> Stream:
    """A participant's stream, with ``data`` as its connection data."""
    return Stream(id=stream_id, connection=Connection(stream_id, datetime(2026, 1, 1), data))


#
# The connector's client
#


@dataclass
class Call:
    """A call the transport made on the connector's client."""

    name: str
    args: tuple
    kwargs: dict
    thread: threading.Thread


class FakeVonageVideoClient:
    """Stands in for the connector's ``VonageVideoClient``.

    Every call is recorded. ``connect()`` and ``subscribe()`` return
    ``connect_result`` and ``subscribe_result``. When ``connect()`` succeeds the
    session connects and becomes ready for audio, when ``subscribe()`` succeeds
    the subscriber connects, and ``publish()`` creates the publisher's stream,
    each from another thread. A call named in ``held`` gets none of those
    callbacks, and a call named in ``blocked`` doesn't return until
    ``release()``.
    """

    def __init__(self):
        self.calls: list[Call] = []
        self.connect_result = True
        self.subscribe_result = True
        self.held: set[str] = set()
        self.blocked: set[str] = set()
        self.session = Session(id="")
        self.session_callbacks: dict[str, Callable] = {}
        self.publisher_callbacks: dict[str, Callable] = {}
        self.subscribers: dict[str, Subscriber] = {}
        self.subscriber_callbacks: dict[str, dict[str, Callable]] = {}
        self.threads: list[threading.Thread] = []
        self.released = threading.Event()

    def connect(self, application_id: str, session_id: str, token: str, **kwargs) -> bool:
        self.record("connect", application_id, session_id, token, **kwargs)
        self.session = Session(id=session_id)
        self.session_callbacks = kwargs
        if self.connect_result and "connect" not in self.held:
            self.later("on_connected_cb", "on_ready_for_audio_cb")
        return self.connect_result

    def disconnect(self) -> bool:
        self.record("disconnect")
        return True

    def publish(self, settings: PublisherSettings, **kwargs) -> bool:
        self.record("publish", settings, **kwargs)
        self.publisher_callbacks = kwargs
        if "publish" not in self.held:
            self.later("on_stream_created_cb", publisher=True)
        return True

    def unpublish(self) -> bool:
        self.record("unpublish")
        return True

    def subscribe(self, stream: Stream, **kwargs) -> bool:
        self.record("subscribe", stream, **kwargs)
        self.subscribers[stream.id] = Subscriber(stream=stream)
        self.subscriber_callbacks[stream.id] = kwargs
        if self.subscribe_result and "subscribe" not in self.held:
            self.later("on_connected_cb", stream_id=stream.id)
        return self.subscribe_result

    def unsubscribe(self, stream: Stream) -> bool:
        self.record("unsubscribe", stream)
        return True

    def add_audio(self, audio_data: AudioData) -> bool:
        self.record("add_audio", audio_data)
        return True

    def add_video(self, video_frame: VideoFrame) -> bool:
        self.record("add_video", video_frame)
        return True

    def clear_media_buffers(self) -> bool:
        self.record("clear_media_buffers")
        return True

    def calls_to(self, name: str) -> list[Call]:
        """The calls the transport made to ``name``, in order."""
        return [call for call in self.calls if call.name == name]

    def subscriber(self, stream_id: str) -> Subscriber:
        """The subscriber the connector made for ``stream_id``."""
        return self.subscribers[stream_id]

    def release(self):
        """Let blocked calls return."""
        self.released.set()

    async def fire(self, name: str, *args, stream_id: str | None = None, publisher: bool = False):
        """Fire a callback from another thread, as the connector does.

        The session's callback by default, the publisher's, or the subscriber
        to ``stream_id``'s. The session, publisher or subscriber goes first.
        """
        await asyncio.to_thread(
            self.fire_now, name, *args, stream_id=stream_id, publisher=publisher
        )

    def fire_now(self, name: str, *args, stream_id: str | None = None, publisher: bool = False):
        """Fire a callback on the calling thread, as from inside a connector call."""
        if stream_id is not None:
            callback = self.subscriber_callbacks[stream_id][name]
            callback(self.subscribers[stream_id], *args)
        elif publisher:
            self.publisher_callbacks[name](Publisher(stream=PUBLISHER_STREAM), *args)
        else:
            self.session_callbacks[name](self.session, *args)

    async def idle(self):
        """Wait until the callbacks fired on their own have all been made."""
        for thread in self.threads:
            await asyncio.to_thread(thread.join)

    def record(self, name: str, *args, **kwargs):
        """Record a call, and block it if it is blocked."""
        self.calls.append(Call(name, args, kwargs, threading.current_thread()))
        if name in self.blocked:
            self.released.wait(WAIT_TIMEOUT_SECS * 2)

    def later(self, *names: str, stream_id: str | None = None, publisher: bool = False):
        """Fire the ``names`` callbacks, in order, from another thread."""

        def fire():
            for name in names:
                self.fire_now(name, stream_id=stream_id, publisher=publisher)

        thread = threading.Thread(target=fire)
        self.threads.append(thread)
        thread.start()


def install_fake_connector():
    """Install a fake ``vonage_video_connector`` package in place of the connector."""
    connector = types.ModuleType("vonage_video_connector")
    models = types.ModuleType("vonage_video_connector.models")
    for model in (
        AudioData,
        CaptionsData,
        Connection,
        LoggingSettings,
        Publisher,
        PublisherAudioSettings,
        PublisherSettings,
        Session,
        SessionAudioSettings,
        SessionAVSettings,
        SessionSettings,
        SessionVideoPublisherSettings,
        Stream,
        Subscriber,
        SubscriberSettings,
        SubscriberVideoSettings,
        VideoFrame,
        VideoResolution,
    ):
        setattr(models, model.__name__, model)
    connector.models = models
    connector.VonageVideoClient = FakeVonageVideoClient
    sys.modules["vonage_video_connector"] = connector
    sys.modules["vonage_video_connector.models"] = models


install_fake_connector()

from pipecat.transports.vonage.client import (
    VonageClient,
    VonageClientListener,
)
from pipecat.transports.vonage.video_connector import (
    AudioInFrameSource,
    SubscribeSettings,
    VonageException,
    VonageVideoConnectorInputTransport,
    VonageVideoConnectorOutputTransport,
    VonageVideoConnectorTransport,
    VonageVideoConnectorTransportParams,
)

__all__ = [
    "AudioInFrameSource",
    "SubscribeSettings",
    "VonageClient",
    "VonageClientListener",
    "VonageException",
    "VonageVideoConnectorInputTransport",
    "VonageVideoConnectorOutputTransport",
    "VonageVideoConnectorTransport",
    "VonageVideoConnectorTransportParams",
]

LISTENER_CALLBACKS = (
    "on_connected",
    "on_disconnected",
    "on_error",
    "on_audio_in",
    "on_stream_received",
    "on_stream_dropped",
    "on_subscriber_connected",
    "on_subscriber_disconnected",
    "on_audio_in_per_subscriber",
    "on_video_in",
    "on_caption_text_in",
)

SETTLE = "settle-"


class ListenerRecorder:
    """Records every callback a ``VonageClientListener`` gets, but settle markers."""

    def __init__(self):
        self.events: list[tuple[str, tuple]] = []
        self.settled: set[str] = set()
        callbacks = {name: self.recorder(name) for name in LISTENER_CALLBACKS}
        self.listener = VonageClientListener(**callbacks)

    def recorder(self, name: str) -> Callable:
        """A listener callback that records ``name`` with its arguments."""

        async def record(*args):
            if name == "on_stream_dropped" and args[1].id.startswith(SETTLE):
                self.settled.add(args[1].id)
            else:
                self.events.append((name, args))

        return record

    def recorded(self, name: str) -> list[tuple]:
        """The arguments of each ``name`` callback, in order."""
        return [args for event, args in self.events if event == name]

    def names(self) -> list[str]:
        """The callbacks recorded, in order."""
        return [event for event, _ in self.events]


class VonageClientRun:
    """Runs a ``VonageClient`` on a ``FakeVonageVideoClient``.

    A ``ListenerRecorder`` is added as the client's first listener.

    Args:
        **params: ``VonageVideoConnectorTransportParams`` fields.
    """

    def __init__(self, **params):
        self.sdk = FakeVonageVideoClient()
        with patch(SDK_CLIENT, return_value=self.sdk):
            self.client = VonageClient(
                APPLICATION_ID, SESSION_ID, TOKEN, VonageVideoConnectorTransportParams(**params)
            )
        self.heard = ListenerRecorder()
        self.client.add_listener(self.heard.listener)

    async def settle(self):
        """Wait until the client has handled every session callback fired so far.

        Callbacks the connector fires in answer to the handled ones are waited
        for as well.
        """
        threads = -1
        while threads != len(self.sdk.threads):
            threads = len(self.sdk.threads)
            await self.sdk.idle()
            await self.handled_marker()

    async def handled_marker(self):
        """Fire a marker session callback and wait until the client has handled it."""
        marker = participant_stream(f"{SETTLE}{len(self.heard.settled)}")
        await self.sdk.fire("on_stream_dropped_cb", marker)
        await wait_until(lambda: marker.id in self.heard.settled, "the callbacks to be handled")

    @contextlib.asynccontextmanager
    async def running(self) -> AsyncIterator["VonageClientRun"]:
        """Set the client up, and clean it up on the way out."""
        await self.client.setup(frame_processor_setup(TaskManager()))
        try:
            yield self
        finally:
            self.sdk.release()
            await self.sdk.idle()
            await self.client.cleanup()


class FrameCollector(FrameProcessor):
    """Records the frames that pass through it in one direction, but flush probes."""

    def __init__(self, direction: FrameDirection):
        super().__init__()
        self.direction = direction
        self.frames: list[Frame] = []

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        if direction == self.direction and not isinstance(frame, PipelineFlushFrame):
            self.frames.append(frame)
        await self.push_frame(frame, direction)

    def of_type(self, frame_type: type[Frame]) -> list:
        return [f for f in self.frames if isinstance(f, frame_type)]


class VonageCall:
    """Runs a ``VonageVideoConnectorTransport`` on a ``FakeVonageVideoClient`` in a pipeline.

    The pipeline is the transport's input, a collector of the frames it pushes
    downstream, ``processors`` and the transport's output, behind a collector of
    the frames pushed upstream.

    Args:
        processors: Processors to place between the input and the output.
        worker_kwargs: Arguments for the ``PipelineWorker``.
        **params: ``VonageVideoConnectorTransportParams`` fields.
    """

    def __init__(
        self,
        *,
        processors: list[FrameProcessor] | None = None,
        worker_kwargs: dict | None = None,
        **params,
    ):
        self.sdk = FakeVonageVideoClient()
        with patch(SDK_CLIENT, return_value=self.sdk):
            self.transport = VonageVideoConnectorTransport(
                APPLICATION_ID, SESSION_ID, TOKEN, VonageVideoConnectorTransportParams(**params)
            )
        self.upstream = FrameCollector(FrameDirection.UPSTREAM)
        self.downstream = FrameCollector(FrameDirection.DOWNSTREAM)
        worker_kwargs = {
            "enable_rtvi": False,
            "cancel_on_idle_timeout": False,
            **(worker_kwargs or {}),
        }
        self.worker = PipelineWorker(
            Pipeline(
                [
                    self.upstream,
                    self.transport.input(),
                    self.downstream,
                    *(processors or []),
                    self.transport.output(),
                ]
            ),
            **worker_kwargs,
        )
        self.events: list[tuple[str, tuple]] = []
        self.run_task: asyncio.Task | None = None

    @property
    def output(self) -> VonageVideoConnectorOutputTransport:
        output = self.transport.output()
        assert isinstance(output, VonageVideoConnectorOutputTransport)
        return output

    def record(self, *names: str):
        """Record the transport's ``names`` events, with their arguments, in ``events``."""
        for name in names:

            async def handler(transport, *args, name=name):
                self.events.append((name, args))

            self.transport.add_event_handler(name, handler)

    def recorded(self, name: str) -> list[tuple]:
        """The arguments of each recorded ``name`` event."""
        return [args for event, args in self.events if event == name]

    def errors(self) -> list[str]:
        """The errors pushed upstream."""
        return [frame.error for frame in self.upstream.of_type(ErrorFrame)]

    async def send(self, *frames: Frame):
        """Queue frames and wait until the pipeline has processed them."""
        for frame in frames:
            await self.worker.queue_frame(frame)
        assert await self.worker.flush_pipeline(), "the pipeline did not drain"

    async def end(self):
        """End the pipeline, which leaves the session, and wait for it to finish."""
        assert self.run_task
        await self.sdk.idle()
        await self.worker.queue_frame(EndFrame())
        await asyncio.wait_for(self.run_task, WAIT_TIMEOUT_SECS)

    @contextlib.asynccontextmanager
    async def running(self) -> AsyncIterator["VonageCall"]:
        """Run the pipeline in the background, cancelling it on the way out."""
        started = asyncio.Event()

        @self.worker.event_handler("on_pipeline_started")
        async def on_pipeline_started(worker, frame):
            started.set()

        self.run_task = asyncio.create_task(
            self.worker.run(WorkerParams(task_manager=TaskManager()))
        )
        try:
            await asyncio.wait_for(started.wait(), WAIT_TIMEOUT_SECS)
            yield self
        finally:
            self.sdk.release()
            await self.sdk.idle()
            if not self.run_task.done():
                await self.worker.cancel()
            await self.run_task
