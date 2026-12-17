#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#
"""Vonage Video Connector client."""

import asyncio
import itertools
import threading
from collections.abc import Awaitable, Callable, Coroutine
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from datetime import datetime, timedelta
from enum import StrEnum
from typing import Any, TypeVar

import numpy as np
from loguru import logger
from pydantic import BaseModel

from pipecat.audio.resamplers.base_audio_resampler import BaseAudioResampler
from pipecat.audio.utils import create_stream_resampler
from pipecat.frames.frames import (
    InputAudioRawFrame,
    InterimTranscriptionFrame,
    OutputAudioRawFrame,
    OutputImageRawFrame,
    TranscriptionFrame,
    UserAudioRawFrame,
    UserImageRawFrame,
)
from pipecat.processors.frame_processor import FrameProcessorSetup
from pipecat.transports.base_transport import TransportParams
from pipecat.transports.vonage.utils import (
    AudioProps,
    ImageFormat,
    check_audio_data,
    image_colorspace_conversion,
    process_audio,
)
from pipecat.utils.asyncio.task_manager import BaseTaskManager
from pipecat.utils.shared import acquires, releases
from pipecat.utils.time import time_now_iso8601

try:
    import vonage_video_connector as vonage_video
    from vonage_video_connector.models import (
        AudioData,
        CaptionsData,
        Connection,
        LoggingSettings,
        Publisher,
        PublisherAudioSettings,
        PublisherSettings,
        SessionAudioSettings,
        SessionAVSettings,
        SessionSettings,
        SessionVideoPublisherSettings,
        SubscriberSettings,
        SubscriberVideoSettings,
        VideoFrame,
        VideoResolution,
    )

    # the following "as" imports help to make explicit the re-exporting of these types and avoid type checking warnings
    # when re-importing these types from this module
    from vonage_video_connector.models import (
        Session as Session,
    )
    from vonage_video_connector.models import (
        Stream as Stream,
    )
    from vonage_video_connector.models import (
        Subscriber as Subscriber,
    )
except ModuleNotFoundError as e:
    logger.error(f"Exception: {e}")
    logger.error(
        'In order to use Vonage Video Connector, you need to `uv add "pipecat-ai[vonage-video-connector]"`.'
    )
    raise ImportError(f"Missing module: {e}") from e


class AudioInFrameSource(StrEnum):
    """Select which incoming audio source frames the transport emits.

    - ``INDIVIDUAL`` emits a ``UserAudioRawFrame`` for each subscribed participant.
    - ``MIXED`` emits the session-wide mixed ``InputAudioRawFrame``.
    - ``BOTH`` emits individual and mixed audio frames.
    """

    INDIVIDUAL = "individual"
    MIXED = "mixed"
    BOTH = "both"


class VonageVideoConnectorTransportParams(TransportParams):
    """Parameters for the Vonage Video Connector transport.

    Parameters:
        publisher_name: Name of the publisher stream.
        publisher_enable_opus_dtx: Whether to enable OPUS DTX for publisher audio.
        publisher_enable_captions: Whether the published stream allows live captions.
        session_enable_migration: Whether to enable session migration.
        audio_in_auto_subscribe: Whether to automatically subscribe to audio streams.
        audio_in_frame_source: Audio source frames to emit: individual, mixed, or both.
            Defaults to mixed.
        video_in_auto_subscribe: Whether to automatically subscribe to video streams.
        captions_in_auto_subscribe: Whether to automatically subscribe to captions streams.
        video_in_preferred_width: Preferred width for video input capture.
        video_in_preferred_height: Preferred height for video input capture.
        video_in_preferred_framerate: Preferred framerate for video input capture.
        clear_buffers_on_interruption: Whether to clear media buffers when an interruption frame is received.
        captions_in_enabled: Whether to enable captions input.
    """

    publisher_name: str = "Bot"
    publisher_enable_opus_dtx: bool = False
    publisher_enable_captions: bool = False
    session_enable_migration: bool = False
    audio_in_auto_subscribe: bool = True
    audio_in_frame_source: AudioInFrameSource = AudioInFrameSource.MIXED
    video_in_auto_subscribe: bool = False
    video_connector_log_level: str = "INFO"
    video_in_preferred_resolution: tuple[int, int] | None = None
    video_in_preferred_framerate: int | None = None
    clear_buffers_on_interruption: bool = True
    captions_in_enabled: bool = False
    captions_in_auto_subscribe: bool = False


class SubscribeSettings(BaseModel):
    """Parameters for stream input subscription.

    Parameters:
        subscribe_to_audio: Whether to subscribe to audio.
        subscribe_to_video: Whether to subscribe to video.
        subscribe_to_captions: Whether to subscribe to captions.
        preferred_resolution: Preferred resolution for video subscription.
        preferred_framerate: Preferred framerate for video subscription.
    """

    subscribe_to_audio: bool = True
    subscribe_to_video: bool = False
    subscribe_to_captions: bool = False
    preferred_resolution: tuple[int, int] | None = None
    preferred_framerate: int | None = None


class VonageException(Exception):
    """Exception raised when a Vonage transport operation fails or encounters an error."""

    pass


async def async_noop(*args: Any, **kwargs: Any) -> None:
    """No operation async function."""
    pass


@dataclass
class VonageClientListener:
    """Listener for Vonage client events.

    Parameters:
        on_connected: Async callback when session is connected.
        on_disconnected: Async callback when session is disconnected.
        on_error: Async callback for session errors.
        on_audio_in: Async callback for incoming mixed audio data (session-level).
        on_stream_received: Async callback when a stream is received.
        on_stream_dropped: Async callback when a stream is dropped.
        on_subscriber_connected: Async callback when a subscriber connects.
        on_subscriber_disconnected: Async callback when a subscriber disconnects.
        on_caption_text_in: Async callback when a subscriber receives caption text.
        on_audio_in_per_subscriber: Async callback for processed per-subscriber audio frames.
        on_video_in: Async callback for processed per-subscriber video frames.
    """

    on_connected: Callable[[Session], Awaitable[None]] = async_noop
    on_disconnected: Callable[[Session], Awaitable[None]] = async_noop
    on_error: Callable[[Session, str, int], Awaitable[None]] = async_noop
    on_audio_in: Callable[[Session, InputAudioRawFrame], Awaitable[None]] = async_noop
    on_stream_received: Callable[[Session, Stream], Awaitable[None]] = async_noop
    on_stream_dropped: Callable[[Session, Stream], Awaitable[None]] = async_noop
    on_subscriber_connected: Callable[[Subscriber], Awaitable[None]] = async_noop
    on_subscriber_disconnected: Callable[[Subscriber], Awaitable[None]] = async_noop
    on_audio_in_per_subscriber: Callable[[Subscriber, UserAudioRawFrame], Awaitable[None]] = (
        async_noop
    )
    on_video_in: Callable[[Subscriber, UserImageRawFrame], Awaitable[None]] = async_noop
    on_caption_text_in: Callable[
        [Subscriber, TranscriptionFrame | InterimTranscriptionFrame], Awaitable[None]
    ] = async_noop


# the following StrEnum's don't use auto() to use the right capitalization


class VonageImageFormat(StrEnum):
    """Enum for Vonage image formats."""

    YUV420P = "YUV420P"
    RGB24 = "RGB24"
    ARGB32 = "ARGB32"


class PipecatImageFormat(StrEnum):
    """Enum for Pipecat image formats."""

    RGB = "RGB"
    RGBA = "RGBA"
    YCbCr = "YCbCr"


PIPECAT_TO_STANDARD_FORMAT_MAP: dict[PipecatImageFormat, ImageFormat] = {
    PipecatImageFormat.YCbCr: ImageFormat.PACKED_YUV444,
    PipecatImageFormat.RGB: ImageFormat.RGB,
    PipecatImageFormat.RGBA: ImageFormat.RGBA,
}

VONAGE_TO_STANDARD_FORMAT_MAP: dict[VonageImageFormat, ImageFormat] = {
    VonageImageFormat.YUV420P: ImageFormat.PLANAR_YUV420,
    VonageImageFormat.RGB24: ImageFormat.BGR,
    VonageImageFormat.ARGB32: ImageFormat.BGRA,
}

VONAGE_TO_PIPECAT_ANALOG_FORMAT_MAP: dict[VonageImageFormat, PipecatImageFormat] = {
    VonageImageFormat.YUV420P: PipecatImageFormat.YCbCr,
    VonageImageFormat.RGB24: PipecatImageFormat.RGB,
    VonageImageFormat.ARGB32: PipecatImageFormat.RGBA,
}

PIPECAT_TO_VONAGE_ANALOG_FORMAT_MAP: dict[PipecatImageFormat, VonageImageFormat] = {
    v: k for k, v in VONAGE_TO_PIPECAT_ANALOG_FORMAT_MAP.items()
}


VIDEO_CONNECTOR_TIMEOUT: timedelta = timedelta(seconds=30)
DEFAULT_SAMPLE_RATE: int = 48000

AUDIO_QUEUE_MAXSIZE: int = 500
VIDEO_QUEUE_MAXSIZE: int = 50

TA = TypeVar("TA", InputAudioRawFrame, OutputAudioRawFrame)
TE = TypeVar("TE", bound=StrEnum)
SimpleCoroutine = Coroutine[Any, Any, None]

DUMMY_CONNECTION = Connection(id="", creation_time=datetime.min)


def _to_enum(value: str | None, enum_cls: type[TE]) -> TE | None:
    """Convert a string value to the specified StrEnum type, returning None if invalid."""
    try:
        return enum_cls(value or "")
    except ValueError:
        return None


class VonageClient:
    """Client for managing a Vonage Video session.

    Handles connection, publishing, subscribing, and event callbacks for a Vonage Video session.
    """

    def __init__(
        self,
        application_id: str,
        session_id: str,
        token: str,
        params: VonageVideoConnectorTransportParams,
    ):
        """Initialize the Vonage client.

        Args:
            application_id: The Vonage Video application ID.
            session_id: The session ID to connect to.
            token: The authentication token for the session.
            params: Parameters to configure the Vonage client.
        """
        self._client = vonage_video.VonageVideoClient()
        self._application_id: str = application_id
        self._session_id: str = session_id
        self._token: str = token
        self._params = params.model_copy(
            # make sure we have auto-subscribe only if the respective media is enabled
            update={
                "audio_in_auto_subscribe": params.audio_in_auto_subscribe
                and params.audio_in_enabled,
                "video_in_auto_subscribe": params.video_in_auto_subscribe
                and params.video_in_enabled,
                "captions_in_auto_subscribe": params.captions_in_auto_subscribe
                and params.captions_in_enabled,
            }
        )
        # having these two settings separately to make them non-optional
        self._audio_in_sample_rate = params.audio_in_sample_rate or DEFAULT_SAMPLE_RATE
        self._audio_out_sample_rate = params.audio_out_sample_rate or DEFAULT_SAMPLE_RATE

        self._connected: bool = False
        self._connection_counter: int = 0
        self._connecting_future: asyncio.Future[None] | None = None
        self._disconnecting_future: asyncio.Future[None] | None = None

        self._listener_id_gen: itertools.count[int] = itertools.count()
        self._listeners: dict[int, VonageClientListener] = {}

        self._publisher: Publisher | None = None
        self._session = Session(id=session_id)

        # Session-level mixed audio gets its own resampler
        self._resampler = create_stream_resampler()
        # Per-subscriber resamplers — stream resamplers are stateful so each
        # audio source needs its own instance to avoid interleaved-state corruption.
        self._subscriber_resamplers: dict[str, BaseAudioResampler] = {}

        self._task_manager: BaseTaskManager | None = None
        self._loop_thread_id = threading.get_ident()
        self._event_queue: asyncio.Queue[SimpleCoroutine] | None = None
        self._event_task: asyncio.Task[None] | None = None
        self._audio_queue: asyncio.Queue[SimpleCoroutine] | None = None
        self._audio_task: asyncio.Task[None] | None = None
        self._video_queue: asyncio.Queue[SimpleCoroutine] | None = None
        self._video_task: asyncio.Task[None] | None = None

        # used for blocking calls to connect and disconnect
        self._executor = ThreadPoolExecutor(max_workers=1)

        self._session_streams: dict[str, Stream] = {}
        self._session_subscriptions: dict[str, SubscribeSettings] = {}
        out_pipecat_format = _to_enum(params.video_out_color_format or "RGB", PipecatImageFormat)
        if out_pipecat_format is None:
            raise VonageException(
                f"Unsupported Pipecat output color format: {params.video_out_color_format}"
            )
        self._out_pipecat_format: PipecatImageFormat = out_pipecat_format
        self._video_out_color_format_vonage: VonageImageFormat = (
            PIPECAT_TO_VONAGE_ANALOG_FORMAT_MAP[self._out_pipecat_format]
        )
        self._video_out_color_format: ImageFormat = VONAGE_TO_STANDARD_FORMAT_MAP[
            self._video_out_color_format_vonage
        ]

    @property
    def _wants_mixed_audio(self) -> bool:
        """Whether the session mixed audio callback should be registered."""
        return self._params.audio_in_enabled and self._params.audio_in_frame_source in (
            AudioInFrameSource.MIXED,
            AudioInFrameSource.BOTH,
        )

    @property
    def _wants_individual_audio(self) -> bool:
        """Whether the per-subscriber audio callback should be registered."""
        return self._params.audio_in_enabled and self._params.audio_in_frame_source in (
            AudioInFrameSource.INDIVIDUAL,
            AudioInFrameSource.BOTH,
        )

    @acquires("client")
    async def setup(self, setup: FrameProcessorSetup) -> None:
        """Setup the client with task manager and event queues.

        Args:
            setup: The frame processor setup configuration.
        """
        self._task_manager = setup.task_manager

        if self._params.audio_in_sample_rate is None:
            self._audio_in_sample_rate = setup.audio_in_sample_rate
        if self._params.audio_out_sample_rate is None:
            self._audio_out_sample_rate = setup.audio_out_sample_rate

        # tasks from the generic event queue should allow concurrent processing as they
        # may await on new events posted to the same queue
        self._event_queue = asyncio.Queue()
        self._event_task = self._task_manager.create_task(
            self._sdk_cb_to_loop_task_handler(self._event_queue, allow_concurrent=True),
            "event_callback_task",
        )
        # audio and video tasks should be processed one at a time
        self._audio_queue = asyncio.Queue(maxsize=AUDIO_QUEUE_MAXSIZE)
        self._audio_task = self._task_manager.create_task(
            self._sdk_cb_to_loop_task_handler(self._audio_queue, allow_concurrent=False),
            "audio_callback_task",
        )
        self._video_queue = asyncio.Queue(maxsize=VIDEO_QUEUE_MAXSIZE)
        self._video_task = self._task_manager.create_task(
            self._sdk_cb_to_loop_task_handler(self._video_queue, allow_concurrent=False),
            "video_callback_task",
        )

    async def cleanup(self) -> None:
        """Cleanup the client, disconnecting if necessary."""
        try:
            if self._connected:
                await self.disconnect()

            if self._event_task and self._task_manager:
                await self._task_manager.cancel_task(self._event_task)
                self._event_task = None
            if self._audio_task and self._task_manager:
                await self._task_manager.cancel_task(self._audio_task)
                self._audio_task = None
            if self._video_task and self._task_manager:
                await self._task_manager.cancel_task(self._video_task)
                self._video_task = None
        finally:
            # Released even when disconnecting raised, which is the case where
            # the thread is most likely still blocked in the SDK.
            await self._release_executor()

    @releases("client")
    async def _release_executor(self) -> None:
        """Release the thread the SDK's blocking calls run on.

        An input and an output transport share this client and both clean it up,
        and the last of them is the one that actually disconnects, so the thread
        it disconnects on has to outlive the others.
        """
        self._executor.shutdown(wait=False)

    def add_listener(self, listener: VonageClientListener) -> int:
        """Add a listener to the Vonage client.

        Args:
            listener: The VonageClientListener to add.

        Returns:
            The unique ID assigned to the listener.
        """
        listener_id = next(self._listener_id_gen)
        self._listeners[listener_id] = listener
        return listener_id

    def remove_listener(self, listener_id: int) -> None:
        """Remove a listener from the Vonage client.

        Args:
            listener_id: The ID of the listener to remove.
        """
        self._listeners.pop(listener_id, None)

    async def connect(self) -> None:
        """Connect to the Vonage session."""
        logger.info(f"Connecting with session string {self._session_id}")

        if self._disconnecting_future is not None:
            logger.info(
                f"Waiting for disconnection to complete before connecting to {self._session_id}"
            )
            await self._disconnecting_future

        if self._connected:
            logger.info(f"Already connected to {self._session_id}")
            self._connection_counter += 1
            return

        if self._connecting_future is not None:
            logger.info(f"Already connecting to {self._session_id}")

            # if we already connecting, await for the publish ready event
            await self._connecting_future
            self._connection_counter += 1
            return

        # this future will allow concurrent calls to connect to wait until the first connect call is done
        self._connecting_future = self._get_event_loop().create_future()

        try:
            await self._sdk_connect()
        except Exception as exc:
            logger.error(f"Error connecting to Vonage session: {exc}")
            future = self._connecting_future
            self._connecting_future = None
            # a cancelled waiter cancels the future; exception() stops a "never retrieved" log
            if not future.done():
                future.set_exception(exc)
                future.exception()
            raise exc

        logger.info(f"Connected to {self._session_id}")
        self._connected = True
        self._connection_counter += 1

        # all concurrent calls to connect can now proceed
        future = self._connecting_future
        self._connecting_future = None
        future.set_result(None)

        await self._notify_listeners(lambda listener: listener.on_connected(self._session))

    async def disconnect(self) -> None:
        """Disconnect from the Vonage session."""
        if self._connecting_future is not None:
            logger.info(
                f"Waiting for connection to complete before disconnecting from {self._session_id}"
            )
            await self._connecting_future

        if not self._connected:
            logger.info(f"Already disconnected from {self._session_id}")
            return

        self._connection_counter -= 1
        if self._connection_counter != 0:
            logger.info(
                f"{self._connection_counter} connections still active for {self._session_id}"
            )
            return

        self._disconnecting_future = self._get_event_loop().create_future()

        logger.info(f"Disconnecting from {self._session_id}")

        # ensure we clear up any pending SDK callback events and media buffers
        if self._event_queue:
            self._clear_queue(self._event_queue)
        self.clear_media_buffers()
        self._session_streams.clear()
        self._session_subscriptions.clear()

        try:
            await self._sdk_disconnect()
        except Exception as exc:
            logger.error(f"Error disconnecting from {self._session_id}: {exc}")
            future = self._disconnecting_future
            self._disconnecting_future = None
            self._connection_counter += 1
            future.cancel()
            raise

        logger.info(f"Disconnected from {self._session_id}")

        self._connected = False

        future = self._disconnecting_future
        self._disconnecting_future = None
        future.set_result(None)

        await self._notify_listeners(lambda listener: listener.on_disconnected(self._session))

    def clear_media_buffers(self) -> None:
        """Clear output media buffers in the Vonage session."""
        logger.debug(f"Clearing media buffers {self._session_id}")
        if self._audio_queue:
            self._clear_queue(self._audio_queue)
        if self._video_queue:
            self._clear_queue(self._video_queue)
        self._client.clear_media_buffers()

    async def write_audio(self, audio_frame: OutputAudioRawFrame) -> bool:
        """Write audio data to the Vonage session.

        Args:
            audio_frame: Audio frame to write
        """
        target_audio_props = AudioProps(
            sample_rate=self._audio_out_sample_rate,
            is_stereo=self._params.audio_out_channels == 2,
        )
        proc_audio_frame = await self._process_audio_if_needed(audio_frame, target_audio_props)

        return self._client.add_audio(
            AudioData(
                sample_buffer=memoryview(proc_audio_frame.audio).cast("h"),
                number_of_frames=proc_audio_frame.num_frames,
                number_of_channels=self._params.audio_out_channels,
                sample_rate=self._audio_out_sample_rate,
            )
        )

    async def subscribe_to_stream(self, stream_id: str, params: SubscribeSettings) -> None:
        """Subscribe to a participant's stream.

        Args:
            stream_id: The ID of the participant to subscribe to.
            params: Subscription parameters for the subscription.
        """
        previous_subscription: None | SubscribeSettings = self._session_subscriptions.get(stream_id)
        if previous_subscription and previous_subscription == params:
            logger.info(f"Already subscribed to stream {stream_id} with the same parameters")
            return

        stream = self._session_streams.get(stream_id, None) or Stream(
            id=stream_id, connection=DUMMY_CONNECTION
        )
        if previous_subscription and previous_subscription != params:
            logger.warning(
                f"Already subscribed to stream {stream_id} with different parameters, "
                f"re-subscribing with new parameters {params} "
                f"(previous parameters were {previous_subscription})"
            )
            self._client.unsubscribe(stream)
            self._session_subscriptions.pop(stream_id, None)

        await self._sdk_subscribe(stream, params)

    async def write_video(self, frame: OutputImageRawFrame) -> bool:
        """Write a video frame to the transport.

        Args:
            frame: The output video frame to write.
        """
        if not self._check_image_data(frame):
            return False

        parsed_from_pipecat_format = _to_enum(frame.format, PipecatImageFormat)
        if frame.format and not parsed_from_pipecat_format:
            logger.error(f"Unsupported Pipecat image format: {frame.format}")
            return False
        from_pipecat_format: PipecatImageFormat = (
            parsed_from_pipecat_format or self._out_pipecat_format
        )
        from_std_format = PIPECAT_TO_STANDARD_FORMAT_MAP[from_pipecat_format]

        processed_image = image_colorspace_conversion(
            frame.image,
            size=frame.size,
            from_format=from_std_format,
            to_format=self._video_out_color_format,
        )
        if not processed_image:
            logger.error(
                f"Could not convert image from {from_std_format} to {self._video_out_color_format}"
            )
            return False

        return self._client.add_video(
            VideoFrame(
                frame_buffer=memoryview(processed_image).cast("B"),
                resolution=VideoResolution(width=frame.size[0], height=frame.size[1]),
                format=str(self._video_out_color_format_vonage),
            ),
        )

    async def _notify_listeners(
        self, coroutine_func: Callable[[VonageClientListener], Awaitable[None]]
    ) -> None:
        """Notify all listeners with the given coroutine function.

        Args:
            coroutine_func: The coroutine function to call for each listener.
        """
        await asyncio.gather(*(coroutine_func(listener) for listener in self._listeners.values()))

    def _check_image_data(self, frame: OutputImageRawFrame) -> bool:
        """Check the image data for validity.

        Args:
            frame: The OutputImageRawFrame to check.
        """
        res = True
        frame_format = _to_enum(frame.format, PipecatImageFormat)

        if frame_format and frame_format != self._out_pipecat_format:
            logger.error(f"Expected color format {self._out_pipecat_format}, got {frame_format}")
            res = False
        if (
            frame.size[0] != self._params.video_out_width
            or frame.size[1] != self._params.video_out_height
        ):
            logger.error(
                f"Expected resolution {self._params.video_out_width}x{self._params.video_out_height}, "
                f"got {frame.size[0]}x{frame.size[1]}"
            )
            res = False
        return res

    async def _sdk_connect(self) -> None:
        # this future will be set when the session is ready to publish, audio needs a special callback before
        # publishing
        ready_to_publish_future = self._get_event_loop().create_future()

        def on_session_error_cb(session: Session, description: str, code: int) -> None:
            async def async_cb() -> None:
                logger.warning(f"Session error {session.id} code={code} description={description}")
                if not ready_to_publish_future.done():
                    ready_to_publish_future.set_exception(
                        VonageException(f"Session error: {description} (code {code})")
                    )

                await self._notify_listeners(
                    lambda listener: listener.on_error(session, description, code)
                )

            self._sdk_event_cb_to_loop(async_cb())

        def on_session_disconnected_cb(session: Session) -> None:
            async def async_cb() -> None:
                unexpected_disconnection = self._disconnecting_future is None and self._connected
                logger.info(
                    f"Session disconnected {session.id} unexpected={unexpected_disconnection}"
                )

                if not ready_to_publish_future.done():
                    ready_to_publish_future.set_exception(
                        VonageException("Got disconnected while waiting for connection")
                    )

                if unexpected_disconnection:
                    await self._notify_listeners(
                        lambda listener: listener.on_error(session, "unexpected disconnection", -1)
                    )

            self._sdk_event_cb_to_loop(async_cb())

        # this callback will be called when the session is ready to publish audio, video-only doesn't need it
        def audio_ready_cb(session: Session) -> None:
            async def async_cb() -> None:
                logger.info(f"Session {session.id} ready to publish")
                if not ready_to_publish_future.done():
                    ready_to_publish_future.set_result(None)

            self._sdk_event_cb_to_loop(async_cb())

        def connect_proc() -> None:
            # the connector rejects None, so the callback is left out entirely when unused
            session_audio_kwargs: dict[str, Any] = (
                {"on_audio_data_cb": self._on_session_audio_data_cb}
                if self._wants_mixed_audio
                else {}
            )
            if not self._client.connect(
                application_id=self._application_id,
                session_id=self._session_id,
                token=self._token,
                session_settings=SessionSettings(
                    av=SessionAVSettings(
                        audio_publisher=SessionAudioSettings(
                            sample_rate=self._audio_out_sample_rate,
                            number_of_channels=self._params.audio_out_channels,
                        ),
                        audio_subscribers_mix=SessionAudioSettings(
                            sample_rate=self._audio_in_sample_rate,
                            number_of_channels=self._params.audio_in_channels,
                        ),
                        video_publisher=SessionVideoPublisherSettings(
                            resolution=VideoResolution(
                                width=self._params.video_out_width,
                                height=self._params.video_out_height,
                            ),
                            fps=self._params.video_out_framerate,
                            format=self._video_out_color_format_vonage,
                        ),
                    ),
                    enable_migration=self._params.session_enable_migration,
                    logging=LoggingSettings(level=self._params.video_connector_log_level),
                ),
                on_error_cb=on_session_error_cb,
                on_connected_cb=self._on_session_connected_cb,
                on_disconnected_cb=on_session_disconnected_cb,
                on_stream_received_cb=self._on_stream_received_cb,
                on_stream_dropped_cb=self._on_stream_dropped_cb,
                on_ready_for_audio_cb=audio_ready_cb,
                **session_audio_kwargs,
            ):
                logger.error(f"Could not connect to {self._session_id}")
                raise VonageException("Could not connect to session")

        async def async_proc() -> None:
            await self._get_event_loop().run_in_executor(self._executor, connect_proc)

            # when audio publishing is enabled we need to wait for the session to be ready for audio
            # however, if only video is being published at this point we don't need to wait anymore
            if self._params.audio_out_enabled:
                logger.info(f"Waiting for {self._session_id} to be ready to publish audio")
                await ready_to_publish_future
            else:
                ready_to_publish_future.cancel()

        try:
            await asyncio.wait_for(async_proc(), timeout=VIDEO_CONNECTOR_TIMEOUT.total_seconds())
        except TimeoutError as exc:
            logger.error(f"Timeout connecting to Vonage session {self._session_id}")

            raise exc

    async def _sdk_disconnect(self) -> None:
        def disconnect_proc() -> None:
            if self._publisher:
                self._client.unpublish()
                self._publisher = None
            self._client.disconnect()

        try:
            await asyncio.wait_for(
                self._get_event_loop().run_in_executor(self._executor, disconnect_proc),
                timeout=VIDEO_CONNECTOR_TIMEOUT.total_seconds(),
            )
        except TimeoutError:
            logger.error(f"Timeout disconnecting from Vonage session {self._session_id}")
            raise

    async def _sdk_subscribe(self, stream: Stream, params: SubscribeSettings) -> None:
        subscribed_future = self._get_event_loop().create_future()
        self._session_subscriptions[stream.id] = params

        logger.info(f"Subscribing to stream {stream.id} with params {params}")

        def on_error_cb(subscriber: Subscriber, error: str, code: int) -> None:
            async def async_cb() -> None:
                logger.error(f"Subscriber {subscriber.stream.id} error: {error} (code {code})")
                self._session_subscriptions.pop(subscriber.stream.id, None)
                if not subscribed_future.done():
                    subscribed_future.set_exception(
                        VonageException(f"Subscriber error: {error} (code {code})")
                    )

            self._sdk_event_cb_to_loop(async_cb())

        def on_connected_cb(subscriber: Subscriber) -> None:
            async def async_cb() -> None:
                logger.info(f"Subscriber {subscriber.stream.id} connected")

                if not subscribed_future.done():
                    subscribed_future.set_result(None)
                await self._notify_listeners(
                    lambda listener: listener.on_subscriber_connected(subscriber)
                )

            self._sdk_event_cb_to_loop(async_cb())

        def on_subscriber_disconnected_cb(subscriber: Subscriber) -> None:
            async def async_cb() -> None:
                logger.info(
                    f"Subscriber disconnected session={self._session_id} subscriber={subscriber.stream.id} "
                )
                self._session_subscriptions.pop(subscriber.stream.id, None)
                if not subscribed_future.done():
                    subscribed_future.set_exception(
                        VonageException(
                            f"Subscriber {subscriber.stream.id} disconnected before connecting"
                        )
                    )
                await self._notify_listeners(
                    lambda listener: listener.on_subscriber_disconnected(subscriber)
                )

            self._sdk_event_cb_to_loop(async_cb())

        async def process() -> None:
            subscriber_audio_kwargs: dict[str, Any] = (
                {"on_audio_data_cb": self._on_subscriber_audio_data_cb}
                if self._wants_individual_audio
                else {}
            )
            logger.info(
                f"Subscribing to stream {stream.id} audio={params.subscribe_to_audio} "
                f"video={params.subscribe_to_video} captions={params.subscribe_to_captions} "
            )
            if not self._client.subscribe(
                stream,
                settings=SubscriberSettings(
                    subscribe_to_audio=params.subscribe_to_audio,
                    subscribe_to_video=params.subscribe_to_video,
                    subscribe_to_captions=params.subscribe_to_captions,
                    video_settings=SubscriberVideoSettings(
                        preferred_resolution=(
                            VideoResolution(
                                width=params.preferred_resolution[0],
                                height=params.preferred_resolution[1],
                            )
                            if params.preferred_resolution
                            else None
                        ),
                        preferred_framerate=params.preferred_framerate,
                    ),
                ),
                on_error_cb=on_error_cb,
                on_connected_cb=on_connected_cb,
                on_disconnected_cb=on_subscriber_disconnected_cb,
                on_render_frame_cb=self._on_subscriber_video_data_cb,
                on_caption_text_cb=self._on_subscriber_caption_text_cb,
                **subscriber_audio_kwargs,
            ):
                subscribed_future.cancel()
                raise VonageException(f"Could not subscribe to stream {stream.id}")

            await subscribed_future

        try:
            await asyncio.wait_for(process(), timeout=VIDEO_CONNECTOR_TIMEOUT.total_seconds())
        except TimeoutError:
            logger.error(f"Timeout subscribing to Vonage stream {stream.id}")
            self._session_subscriptions.pop(stream.id, None)
            raise

    def _sdk_publish(self) -> None:
        """Publish the audio and video streams to the Vonage session."""
        if self._params.audio_out_enabled or self._params.video_out_enabled:
            logger.info(
                f"Publishing audio={self._params.audio_out_enabled} video={self._params.video_out_enabled} "
                f"for session {self._session_id}"
            )
            # TODO this could be run in the executor pool as it blocks
            self._client.publish(
                settings=PublisherSettings(
                    name=self._params.publisher_name,
                    audio_settings=PublisherAudioSettings(
                        enable_stereo_mode=self._params.audio_out_channels == 2,
                        enable_opus_dtx=self._params.publisher_enable_opus_dtx,
                    ),
                    has_audio=self._params.audio_out_enabled,
                    has_video=self._params.video_out_enabled,
                    enable_captions=self._params.publisher_enable_captions,
                ),
                on_error_cb=self._on_publisher_error_cb,
                on_stream_created_cb=self._on_publisher_stream_created_cb,
                on_stream_destroyed_cb=self._on_publisher_stream_destroyed_cb,
            )
        else:
            logger.info(f"No audio or video to publish for session {self._session_id}")

    @staticmethod
    def _clear_queue(queue: asyncio.Queue[SimpleCoroutine]) -> None:
        """Clear all items from the given asyncio queue."""
        try:
            while True:
                item = queue.get_nowait()
                # Close coroutines to avoid "never awaited" warnings
                item.close()
                queue.task_done()
        except asyncio.QueueEmpty:
            pass

    def _get_event_loop(self) -> asyncio.AbstractEventLoop:
        """Get the event loop from the task manager."""
        if not self._task_manager:
            raise Exception(f"{self}: missing task manager (pipeline not started?)")
        return self._task_manager.get_event_loop()

    async def _sdk_cb_to_loop_task_handler(
        self, queue: asyncio.Queue[SimpleCoroutine], allow_concurrent: bool
    ) -> None:
        """Read coroutines generated from SDK callbacks in the given queue executing them in the event loop."""
        # ensure we know the thread id of the event loop
        self._loop_thread_id = threading.get_ident()
        # if we allow concurrent tasks, process them as they come in
        if allow_concurrent:
            active_tasks: set[asyncio.Task[Any]] = set()

            async def wrapped_task(coroutine: SimpleCoroutine) -> None:
                try:
                    await coroutine
                except Exception as exc:
                    logger.error(f"Exception in SDK callback task: {exc}")
                finally:
                    if (current := asyncio.current_task()) is not None:
                        active_tasks.discard(current)
                    queue.task_done()

            try:
                while True:
                    async_task = await queue.get()
                    task = asyncio.create_task(wrapped_task(async_task))
                    active_tasks.add(task)
            except asyncio.CancelledError:
                # Cancel all active tasks
                for task in active_tasks:
                    task.cancel()

                # Wait for them to finish cancelling
                if active_tasks:
                    await asyncio.gather(*active_tasks, return_exceptions=True)
        # if we only allow one task at a time, process them sequentially
        else:
            while True:
                try:
                    async_task = await queue.get()
                    await async_task
                    queue.task_done()
                except asyncio.CancelledError:
                    break
                except Exception as exc:
                    logger.error(f"Exception in SDK callback task: {exc}")

    def _sdk_event_cb_to_loop(self, callback: SimpleCoroutine) -> None:
        """From an SDK thread queue an event coroutine to be asynchronously executed in the task manager event loop."""
        self._sdk_cb_to_loop("event", self._event_queue, callback)

    def _sdk_audio_cb_to_loop(self, callback: SimpleCoroutine) -> None:
        """From an SDK thread queue an audio coroutine to be asynchronously executed in the task manager event loop."""
        self._sdk_cb_to_loop("audio", self._audio_queue, callback)

    def _sdk_video_cb_to_loop(self, callback: SimpleCoroutine) -> None:
        """From an SDK thread queue a video coroutine to be asynchronously executed in the task manager event loop."""
        self._sdk_cb_to_loop("video", self._video_queue, callback)

    def _sdk_cb_to_loop(
        self,
        queue_type_name: str,
        queue: asyncio.Queue[SimpleCoroutine] | None,
        async_task: SimpleCoroutine,
    ) -> None:
        """From an SDK thread queue a coroutine to be asynchronously executed in the task manager event loop.

        If the coroutine queue is full the event will be dropped and a warning logged.
        """
        if not queue:
            raise Exception(f"missing {queue_type_name} queue (pipeline not started?)")

        def put_coroutine() -> None:
            try:
                queue.put_nowait(async_task)
            except asyncio.QueueFull:
                logger.warning(
                    f"{queue_type_name} queue is full, dropping SDK {queue_type_name} callback."
                )
                async_task.close()

        if threading.get_ident() == self._loop_thread_id:
            put_coroutine()
        else:
            self._get_event_loop().call_soon_threadsafe(put_coroutine)

    def _on_session_connected_cb(self, session: Session) -> None:
        async def async_cb() -> None:
            logger.info(f"Session connected {session.id}")
            self._session = session
            self._sdk_publish()

        self._sdk_event_cb_to_loop(async_cb())

    def _on_publisher_error_cb(self, publisher: Publisher, description: str, code: int) -> None:
        async def async_cb() -> None:
            logger.warning(
                f"Publisher error session={self._session_id} publisher={publisher.stream.id} "
                f"code={code} description={description}"
            )

        self._sdk_event_cb_to_loop(async_cb())

    def _on_publisher_stream_created_cb(self, publisher: Publisher) -> None:
        async def async_cb() -> None:
            logger.info(
                f"Publisher stream created session={self._session_id} publisher={publisher.stream.id}"
            )
            self._publisher = publisher

        self._sdk_event_cb_to_loop(async_cb())

    def _on_publisher_stream_destroyed_cb(self, publisher: Publisher) -> None:
        async def async_cb() -> None:
            logger.info(
                f"Publisher stream destroyed session={self._session_id} publisher={publisher.stream.id}"
            )

        self._sdk_event_cb_to_loop(async_cb())

    def _on_session_audio_data_cb(self, session: Session, audio_data: AudioData) -> None:
        """Callback for incoming mixed audio data for all the subscribers in the session."""
        # we need to keep a copy of the audio data as it is a memory view and it will be lost when processed async later
        audio_frame = InputAudioRawFrame(
            audio=audio_data.sample_buffer.tobytes(),
            sample_rate=audio_data.sample_rate,
            num_channels=audio_data.number_of_channels,
        )

        async def async_cb() -> None:
            target_audio_props = AudioProps(
                sample_rate=self._audio_in_sample_rate,
                is_stereo=self._params.audio_in_channels == 2,
            )
            proc_audio_frame = await self._process_audio_if_needed(audio_frame, target_audio_props)
            await self._notify_listeners(
                lambda listener: listener.on_audio_in(session, proc_audio_frame)
            )

        self._sdk_audio_cb_to_loop(async_cb())

    def _on_stream_received_cb(self, session: Session, stream: Stream) -> None:
        async def async_cb() -> None:
            logger.info(f"Stream received session={session.id} stream={stream.id}")
            self._session_streams[stream.id] = stream

            # raise the event before auto subscribing so listeners can decide what to do
            await self._notify_listeners(
                lambda listener: listener.on_stream_received(session, stream)
            )

            # if we have auto-subscribe enabled, subscribe to the stream if it hasn't been subscribed yet
            auto_subscribe = (
                self._params.audio_in_auto_subscribe
                or self._params.video_in_auto_subscribe
                or self._params.captions_in_auto_subscribe
            )
            if auto_subscribe and not stream.id in self._session_subscriptions:
                await self._sdk_subscribe(
                    stream,
                    SubscribeSettings(
                        subscribe_to_audio=self._params.audio_in_auto_subscribe,
                        subscribe_to_video=self._params.video_in_auto_subscribe,
                        subscribe_to_captions=self._params.captions_in_auto_subscribe,
                        preferred_resolution=(self._params.video_in_preferred_resolution),
                        preferred_framerate=self._params.video_in_preferred_framerate,
                    ),
                )

        self._sdk_event_cb_to_loop(async_cb())

    def _on_stream_dropped_cb(self, session: Session, stream: Stream) -> None:
        async def async_cb() -> None:
            logger.info(f"Stream dropped session={session.id} stream={stream.id}")
            if stream.id in self._session_subscriptions:
                self._client.unsubscribe(stream)
                self._session_subscriptions.pop(stream.id, None)
            self._session_streams.pop(stream.id, None)
            # Clean up per-subscriber resampler and frame counter
            self._subscriber_resamplers.pop(stream.id, None)

            await self._notify_listeners(
                lambda listener: listener.on_stream_dropped(session, stream)
            )

        self._sdk_event_cb_to_loop(async_cb())

    def _on_subscriber_audio_data_cb(self, subscriber: Subscriber, audio_data: AudioData) -> None:
        """Callback for incoming per-subscriber audio data."""
        # we need to keep a copy of the audio data as it is a memory view and it will be lost when processed async later
        stream_id = subscriber.stream.id
        audio_frame = UserAudioRawFrame(
            user_id=stream_id,
            audio=audio_data.sample_buffer.tobytes(),
            sample_rate=audio_data.sample_rate,
            num_channels=audio_data.number_of_channels,
        )

        async def async_cb() -> None:
            # Get or create a per-subscriber resampler — stream resamplers are
            # stateful so each audio source needs its own instance.
            # This must run on the main event loop thread to avoid race conditions
            # with _on_stream_dropped_cb which also mutates _subscriber_resamplers.
            if stream_id not in self._subscriber_resamplers:
                self._subscriber_resamplers[stream_id] = create_stream_resampler()
            sub_resampler = self._subscriber_resamplers[stream_id]

            target_audio_props = AudioProps(
                sample_rate=self._audio_in_sample_rate,
                is_stereo=self._params.audio_in_channels == 2,
            )
            # _process_audio_if_needed preserves the concrete type via dataclasses.replace
            proc_audio_frame: UserAudioRawFrame = await self._process_audio_if_needed(
                audio_frame, target_audio_props, resampler=sub_resampler
            )  # type: ignore[assignment]
            await self._notify_listeners(
                lambda listener: listener.on_audio_in_per_subscriber(subscriber, proc_audio_frame)
            )

        self._sdk_audio_cb_to_loop(async_cb())

    def _on_subscriber_video_data_cb(self, subscriber: Subscriber, frame: VideoFrame) -> None:
        """Callback for incoming per stream data for all the subscribers in the session."""
        # we need to keep a copy of the audio data as it is a memory view and it will be lost when processed async later
        image = frame.frame_buffer.tobytes()

        async def async_cb() -> None:
            from_vonage_format = _to_enum(frame.format, VonageImageFormat)
            if not from_vonage_format:
                logger.error(f"Unsupported Vonage image format: {frame.format}")
                return

            from_std_format = VONAGE_TO_STANDARD_FORMAT_MAP[from_vonage_format]
            to_pipecat_format = VONAGE_TO_PIPECAT_ANALOG_FORMAT_MAP[from_vonage_format]
            to_std_format = PIPECAT_TO_STANDARD_FORMAT_MAP[to_pipecat_format]

            processed_image = image_colorspace_conversion(
                image,
                size=(frame.resolution.width, frame.resolution.height),
                from_format=from_std_format,
                to_format=to_std_format,
            )
            if not processed_image:
                logger.error(f"Could not convert image from {from_std_format} to {to_std_format}")
                return

            pipecat_frame = UserImageRawFrame(
                user_id=subscriber.stream.id,
                image=processed_image,
                size=(frame.resolution.width, frame.resolution.height),
                format=str(to_pipecat_format),
            )

            await self._notify_listeners(
                lambda listener: listener.on_video_in(subscriber, pipecat_frame)
            )

        self._sdk_video_cb_to_loop(async_cb())

    def _on_subscriber_caption_text_cb(
        self, subscriber: Subscriber, caption_data: CaptionsData
    ) -> None:
        async def async_cb() -> None:
            pipecat_frame = (
                TranscriptionFrame(
                    text=caption_data.text,
                    user_id=subscriber.stream.id,
                    timestamp=time_now_iso8601(),
                )
                if caption_data.is_final
                else InterimTranscriptionFrame(
                    text=caption_data.text,
                    user_id=subscriber.stream.id,
                    timestamp=time_now_iso8601(),
                )
            )
            await self._notify_listeners(
                lambda listener: listener.on_caption_text_in(subscriber, pipecat_frame)
            )

        self._sdk_event_cb_to_loop(async_cb())

    async def _process_audio_if_needed(
        self,
        audio_frame: TA,
        target_props: AudioProps,
        resampler: BaseAudioResampler | None = None,
    ) -> TA:
        check_audio_data(audio_frame.audio, audio_frame.num_frames, audio_frame.num_channels)

        current_audio_props = AudioProps(
            sample_rate=audio_frame.sample_rate,
            is_stereo=audio_frame.num_channels == 2,
        )
        if current_audio_props != target_props:
            audio_np = np.frombuffer(audio_frame.audio, dtype=np.int16)
            processed_audio_np = await process_audio(
                resampler or self._resampler,
                audio_np,
                current_audio_props,
                target_props,
            )

            processed_audio_frame = replace(
                audio_frame,
                audio=processed_audio_np.tobytes(),
                sample_rate=target_props.sample_rate,
                num_channels=2 if target_props.is_stereo else 1,
            )
            return processed_audio_frame
        else:
            return audio_frame
