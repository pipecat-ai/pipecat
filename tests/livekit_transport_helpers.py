#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""A fake LiveKit SDK for running LiveKitTransport without a LiveKit server.

``FakeRtc`` stands in for ``livekit.rtc`` in the transport module: its room,
audio and video sources, local tracks and media streams are fakes that record
what the transport does with them, and everything else is LiveKit's own.
``FakeRoom`` fires the room's events through LiveKit's ``EventEmitter``, as the
real room does from its event loop. ``LiveKitCall`` runs a ``LiveKitTransport``
on it in a pipeline, recording the frames the transport pushes and the events it
emits.
"""

import asyncio
import contextlib
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import numpy as np
from livekit import rtc

from pipecat.frames.frames import (
    EndFrame,
    ErrorFrame,
    Frame,
    PipelineFlushFrame,
    UserImageRequestFrame,
)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineWorker, WorkerParams
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.transports.livekit.transport import (
    LiveKitParams,
    LiveKitTransport,
    LiveKitTransportClient,
)
from pipecat.utils.asyncio.task_manager import TaskManager

URL = "wss://test.livekit.cloud"
TOKEN = "test-token"
ROOM_NAME = "test-room"
BOT_IDENTITY = "bot"

WAIT_TIMEOUT_SECS = 5

# The transport's events, all recorded by ``LiveKitCall``.
TRANSPORT_EVENTS = (
    "on_connected",
    "on_disconnected",
    "on_before_disconnect",
    "on_participant_connected",
    "on_participant_disconnected",
    "on_participant_left",
    "on_client_connected",
    "on_client_disconnected",
    "on_first_participant_joined",
    "on_audio_track_subscribed",
    "on_audio_track_unsubscribed",
    "on_video_track_subscribed",
    "on_video_track_unsubscribed",
    "on_app_message",
    "on_data_received",
    "on_dtmf_event",
    "on_active_speaker_changed",
)

SETTLE_PREFIX = b"settle-"


async def wait_until(predicate: Callable[[], Any], what: str):
    """Wait for ``predicate`` to hold, failing the test if it doesn't in time."""
    try:
        async with asyncio.timeout(WAIT_TIMEOUT_SECS):
            while not predicate():
                await asyncio.sleep(0.01)
    except TimeoutError:
        raise AssertionError(f"timed out waiting for {what}") from None


def pcm(value: int, ms: int, sample_rate: int = 48000) -> bytes:
    """Constant-valued 16-bit mono PCM."""
    return np.full(sample_rate * ms // 1000, value, dtype=np.int16).tobytes()


def samples(audio: bytes) -> np.ndarray:
    """The 16-bit samples of PCM audio."""
    return np.frombuffer(audio, dtype=np.int16)


def audio_event(audio: bytes, sample_rate: int = 48000) -> rtc.AudioFrameEvent:
    """A LiveKit audio frame event carrying 16-bit mono PCM."""
    frame = rtc.AudioFrame(audio, sample_rate, 1, len(audio) // 2)
    return rtc.AudioFrameEvent(frame=frame)


def video_event(width: int = 2, height: int = 2) -> rtc.VideoFrameEvent:
    """A LiveKit I420 video frame event, the format remote tracks deliver."""
    size = width * height + 2 * ((width + 1) // 2) * ((height + 1) // 2)
    frame = rtc.VideoFrame(width, height, rtc.VideoBufferType.I420, bytes(size))
    return rtc.VideoFrameEvent(
        frame=frame, timestamp_us=0, rotation=rtc.VideoRotation.VIDEO_ROTATION_0
    )


@dataclass
class Call:
    """A call the transport made on the room or its local participant."""

    name: str
    args: tuple
    kwargs: dict


@dataclass
class FakeTrack:
    """A remote or local track."""

    sid: str
    kind: int
    name: str = ""
    source: Any = None


@dataclass
class FakePublication:
    """A remote participant's track publication, recording ``set_subscribed()`` calls."""

    sid: str
    kind: int
    source: int = rtc.TrackSource.SOURCE_UNKNOWN
    muted: bool = False
    subscribed: list[bool] = field(default_factory=list)

    def set_subscribed(self, subscribed: bool):
        self.subscribed.append(subscribed)


@dataclass
class FakeParticipant:
    """A remote participant."""

    identity: str
    sid: str = ""
    name: str = ""
    metadata: str = ""
    track_publications: dict[str, FakePublication] = field(default_factory=dict)


class FakeLocalParticipant:
    """The bot's own participant, recording its calls on the room."""

    def __init__(self, room: "FakeRoom"):
        self.room = room
        self.identity = BOT_IDENTITY

    async def publish_track(self, track: FakeTrack, options: rtc.TrackPublishOptions):
        await self.room.request("publish_track", track, options)

    async def publish_data(self, data: bytes, **kwargs):
        await self.room.request("publish_data", data, **kwargs)

    async def publish_dtmf(self, **kwargs):
        await self.room.request("publish_dtmf", **kwargs)

    async def set_metadata(self, metadata: str):
        await self.room.request("set_metadata", metadata)


class FakeRoom(rtc.EventEmitter):
    """Stands in for ``rtc.Room``.

    Every call the transport makes on the room or its local participant is
    recorded, after letting other tasks run as a request to LiveKit would. A
    call fails with the next error given to ``fail()`` and fires the
    events set with ``fire_during()`` first. Disconnecting a connected room
    fires ``"disconnected"``, as LiveKit's room does.
    """

    def __init__(self):
        super().__init__()
        self.local_participant = FakeLocalParticipant(self)
        self.remote_participants: dict[str, FakeParticipant] = {}
        self.connected = False
        self.calls: list[Call] = []
        self.failures: dict[str, list[BaseException | None]] = {}
        self.events: dict[str, list[tuple]] = {}

    def calls_to(self, name: str) -> list[Call]:
        """The calls the transport made to ``name``, in order."""
        return [call for call in self.calls if call.name == name]

    def fail(self, name: str, *errors: BaseException | None):
        """Fail the next calls to ``name`` with ``errors``, one each; None succeeds."""
        self.failures.setdefault(name, []).extend(errors)

    def fire_during(self, name: str, event: str, *args):
        """Fire ``event`` during the next call to ``name``."""
        self.events.setdefault(name, []).append((event, *args))

    async def request(self, name: str, *args, **kwargs):
        """Record a call, fire the events set for it and fail it if told to, yielding like LiveKit."""
        await asyncio.sleep(0)
        self.calls.append(Call(name, args, kwargs))
        for event, *event_args in self.events.pop(name, []):
            self.emit(event, *event_args)
        await asyncio.sleep(0)
        if self.failures.get(name):
            error = self.failures[name].pop(0)
            if error:
                raise error

    async def connect(self, url: str, token: str, options: rtc.RoomOptions | None = None):
        await self.request("connect", url, token, options=options)
        self.connected = True

    async def disconnect(self):
        await self.request("disconnect")
        if not self.connected:
            return
        self.connected = False
        self.emit("disconnected", rtc.DisconnectReason.CLIENT_INITIATED)


class FakeAudioSource:
    """Stands in for ``rtc.AudioSource``, keeping the frames captured."""

    def __init__(self, sample_rate: int, num_channels: int, queue_size_ms: int = 1000):
        self.sample_rate = sample_rate
        self.num_channels = num_channels
        self.queue_size_ms = queue_size_ms
        self.frames: list[rtc.AudioFrame] = []
        self.cleared = 0
        self.closed = False

    async def capture_frame(self, frame: rtc.AudioFrame):
        self.frames.append(frame)

    def clear_queue(self):
        self.cleared += 1

    async def aclose(self):
        self.closed = True


class FakeVideoSource:
    """Stands in for ``rtc.VideoSource``, keeping the frames captured."""

    def __init__(self, width: int, height: int):
        self.width = width
        self.height = height
        self.frames: list[rtc.VideoFrame] = []
        self.closed = False

    def capture_frame(self, frame: rtc.VideoFrame):
        self.frames.append(frame)

    async def aclose(self):
        self.closed = True


class FakeStream:
    """Stands in for ``rtc.AudioStream`` and ``rtc.VideoStream`` on a remote track.

    It yields the events given to ``send()`` until it is closed. With
    ``aclose_error`` set, closing fails and leaves the stream open.
    """

    def __init__(self, track: FakeTrack):
        self.track = track
        self.queue: asyncio.Queue[Any] = asyncio.Queue()
        self.closed = False
        self.aclose_error: BaseException | None = None

    def __aiter__(self) -> "FakeStream":
        return self

    async def __anext__(self):
        event = await self.queue.get()
        if event is None:
            raise StopAsyncIteration
        return event

    async def send(self, *events):
        """Deliver ``events`` and wait until the transport has read them."""
        for event in events:
            self.queue.put_nowait(event)
        try:
            async with asyncio.timeout(WAIT_TIMEOUT_SECS):
                while not self.queue.empty():
                    await asyncio.sleep(0)
        except TimeoutError:
            raise AssertionError(
                f"timed out waiting for track {self.track.sid} to be read"
            ) from None

    async def aclose(self):
        self.closed = True
        if self.aclose_error:
            raise self.aclose_error
        self.queue.put_nowait(None)


class FakeRtc:
    """Stands in for ``livekit.rtc`` in the transport module.

    The room is ``room``, and the sources and streams the transport creates
    are kept in order. Everything else is LiveKit's own.

    Args:
        room: The room the transport gets.
    """

    def __init__(self, room: FakeRoom):
        self.room = room
        self.audio_sources: list[FakeAudioSource] = []
        self.video_sources: list[FakeVideoSource] = []
        self.audio_streams: list[FakeStream] = []
        self.video_streams: list[FakeStream] = []
        self.AudioSource = self.create_audio_source
        self.VideoSource = self.create_video_source
        self.LocalAudioTrack = SimpleNamespace(create_audio_track=self.create_audio_track)
        self.LocalVideoTrack = SimpleNamespace(create_video_track=self.create_video_track)
        self.AudioStream = self.create_audio_stream
        self.VideoStream = self.create_video_stream

    def __getattr__(self, name: str):
        return getattr(rtc, name)

    def Room(self, **kwargs) -> FakeRoom:
        return self.room

    def create_audio_source(self, *args, **kwargs) -> FakeAudioSource:
        self.audio_sources.append(FakeAudioSource(*args, **kwargs))
        return self.audio_sources[-1]

    def create_video_source(self, width: int, height: int) -> FakeVideoSource:
        self.video_sources.append(FakeVideoSource(width, height))
        return self.video_sources[-1]

    def create_audio_track(self, name: str, source: FakeAudioSource) -> FakeTrack:
        return FakeTrack(f"local-{name}", rtc.TrackKind.KIND_AUDIO, name, source)

    def create_video_track(self, name: str, source: FakeVideoSource) -> FakeTrack:
        return FakeTrack(f"local-{name}", rtc.TrackKind.KIND_VIDEO, name, source)

    def create_audio_stream(self, track: FakeTrack, **kwargs) -> FakeStream:
        self.audio_streams.append(FakeStream(track))
        return self.audio_streams[-1]

    def create_video_stream(self, track: FakeTrack, **kwargs) -> FakeStream:
        self.video_streams.append(FakeStream(track))
        return self.video_streams[-1]

    def audio_stream(self, track: FakeTrack) -> FakeStream:
        """The latest audio stream the transport opened on ``track``."""
        return [stream for stream in self.audio_streams if stream.track is track][-1]

    def video_stream(self, track: FakeTrack) -> FakeStream:
        """The latest video stream the transport opened on ``track``."""
        return [stream for stream in self.video_streams if stream.track is track][-1]


class FakeClock:
    """A ``time`` module whose ``monotonic()`` moves only when told to."""

    def __init__(self):
        self.now = 1000.0

    def monotonic(self) -> float:
        return self.now

    def advance(self, secs: float):
        self.now += secs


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


@dataclass
class Subscription:
    """A remote track the room told the transport it subscribed to."""

    track: FakeTrack
    publication: FakePublication
    participant: FakeParticipant


class LiveKitCall:
    """Runs a ``LiveKitTransport`` on a ``FakeRoom`` in a pipeline.

    The pipeline is the transport's input, a collector of the frames it pushes
    downstream and the transport's output, behind a collector of the frames
    pushed upstream. While it runs, the video sampler's clock is a
    ``FakeClock`` and the transport's connection retries don't wait.

    Args:
        **params: ``LiveKitParams`` fields.
    """

    def __init__(self, **params):
        self.room = FakeRoom()
        self.rtc = FakeRtc(self.room)
        self.clock = FakeClock()
        self.retry_waits: list[float] = []
        self.transport = LiveKitTransport(URL, TOKEN, ROOM_NAME, params=LiveKitParams(**params))
        self.upstream = FrameCollector(FrameDirection.UPSTREAM)
        self.downstream = FrameCollector(FrameDirection.DOWNSTREAM)
        self.worker = PipelineWorker(
            Pipeline(
                [
                    self.upstream,
                    self.transport.input(),
                    self.downstream,
                    self.transport.output(),
                ]
            ),
            enable_rtvi=False,
            cancel_on_idle_timeout=False,
        )
        self.events: list[tuple[str, tuple]] = []
        self.settled: set[bytes] = set()
        self.participants: dict[str, FakeParticipant] = {}
        self.track_count = 0
        self.run_task: asyncio.Task | None = None
        for name in TRANSPORT_EVENTS:
            self.transport.add_event_handler(name, self.recorder(name))

    def recorder(self, name: str):
        """A transport event handler that records ``name`` events."""

        async def handler(transport, *args):
            if name == "on_data_received" and args[0].startswith(SETTLE_PREFIX):
                self.settled.add(args[0])
                return
            self.events.append((name, args))

        return handler

    def recorded(self, name: str) -> list[tuple]:
        """The arguments of each recorded ``name`` event."""
        return [args for event, args in self.events if event == name]

    def errors(self) -> list[str]:
        """The errors pushed upstream."""
        return [frame.error for frame in self.upstream.of_type(ErrorFrame)]

    def participant(self, identity: str) -> FakeParticipant:
        """The remote participant with ``identity``, the same object each time."""
        if identity not in self.participants:
            self.participants[identity] = FakeParticipant(identity, sid=f"PA_{identity}")
        return self.participants[identity]

    def fire(self, event: str, *args):
        """Fire a room event, as LiveKit's room does on its event loop."""
        self.room.emit(event, *args)

    async def subscribe(
        self,
        identity: str,
        kind: int = rtc.TrackKind.KIND_AUDIO,
        source: int = rtc.TrackSource.SOURCE_UNKNOWN,
    ) -> Subscription:
        """Subscribe the transport to a new track, waiting until it handled it."""
        self.track_count += 1
        sid = f"TR_{self.track_count}"
        track = FakeTrack(sid=sid, kind=kind)
        publication = FakePublication(sid=sid, kind=kind, source=source)
        participant = self.participant(identity)
        participant.track_publications[sid] = publication
        event = (
            "on_audio_track_subscribed"
            if kind == rtc.TrackKind.KIND_AUDIO
            else "on_video_track_subscribed"
        )
        count = len(self.recorded(event))
        self.fire("track_subscribed", track, publication, participant)
        await wait_until(lambda: len(self.recorded(event)) > count, event)
        return Subscription(track, publication, participant)

    def join(self, identity: str):
        """Have a participant join the room."""
        participant = self.participant(identity)
        self.room.remote_participants[identity] = participant
        self.fire("participant_connected", participant)

    def leave(self, identity: str):
        """Have a participant leave the room."""
        participant = self.room.remote_participants.pop(identity, self.participant(identity))
        self.fire("participant_disconnected", participant)

    def unsubscribe(self, subscription: Subscription):
        """Tell the transport a track was unsubscribed."""
        self.fire(
            "track_unsubscribed",
            subscription.track,
            subscription.publication,
            subscription.participant,
        )

    def send_data(self, data: bytes, sender: str | None):
        """Deliver a data packet, from ``sender`` or, with None, from a server SDK."""
        participant = self.participant(sender) if sender else None
        packet = rtc.DataPacket(
            data=data, kind=rtc.DataPacketKind.KIND_RELIABLE, participant=participant
        )
        self.fire("data_received", packet)

    async def settle(self):
        """Wait until the transport has handled the room events fired so far."""
        marker = SETTLE_PREFIX + str(len(self.settled)).encode()
        self.send_data(marker, None)
        await wait_until(lambda: marker in self.settled, "the room events to be handled")

    async def request_image(self, user_id: str, video_source: str | None = None, **kwargs):
        """Send an image request, returning the results its callback gets."""
        results: list[dict] = []

        async def result_callback(result):
            results.append(result)

        await self.send(
            UserImageRequestFrame(
                user_id=user_id,
                video_source=video_source,
                result_callback=result_callback,
                **kwargs,
            )
        )
        return results

    async def send(self, *frames: Frame):
        """Queue frames and wait until the pipeline has processed them."""
        for frame in frames:
            await self.worker.queue_frame(frame)
        assert await self.worker.flush_pipeline(), "the pipeline did not drain"

    async def end(self):
        """End the pipeline, which leaves the room, and wait for it to finish."""
        assert self.run_task
        await self.worker.queue_frame(EndFrame())
        await asyncio.wait_for(self.run_task, WAIT_TIMEOUT_SECS)

    async def retry_wait(self, secs: float):
        """Stands in for the connection retries' waits, letting other tasks run as a wait would."""
        self.retry_waits.append(secs)
        await asyncio.sleep(0)

    @contextlib.contextmanager
    def faked(self):
        """Patch the fakes in for LiveKit's SDK, the sampler clock and retry waits."""
        with (
            patch("pipecat.transports.livekit.transport.rtc", self.rtc),
            patch("pipecat.transports.video_in_sampler.time", self.clock),
            patch.object(LiveKitTransportClient.connect.retry, "sleep", self.retry_wait),
        ):
            yield

    @contextlib.asynccontextmanager
    async def running(self) -> AsyncIterator["LiveKitCall"]:
        """Run the pipeline in the background, cancelling it on the way out."""
        started = asyncio.Event()

        @self.worker.event_handler("on_pipeline_started")
        async def on_pipeline_started(worker, frame):
            started.set()

        with self.faked():
            self.run_task = asyncio.create_task(
                self.worker.run(WorkerParams(task_manager=TaskManager()))
            )
            try:
                await asyncio.wait_for(started.wait(), WAIT_TIMEOUT_SECS)
                yield self
            finally:
                if not self.run_task.done():
                    await self.worker.cancel()
                await self.run_task
