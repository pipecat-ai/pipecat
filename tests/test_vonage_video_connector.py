#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for the Vonage Video Connector transport."""

import asyncio
import threading
from datetime import timedelta
from unittest.mock import AsyncMock, MagicMock, Mock, patch

import numpy as np
import pytest

from pipecat.frames.frames import (
    CancelFrame,
    ClientConnectedFrame,
    EndFrame,
    Frame,
    InputAudioRawFrame,
    InterimTranscriptionFrame,
    InterruptionFrame,
    OutputAudioRawFrame,
    OutputImageRawFrame,
    OutputTransportReadyFrame,
    TranscriptionFrame,
    UserAudioRawFrame,
    UserImageRawFrame,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.transports.vonage.utils import (
    AudioProps,
    ImageFormat,
    check_audio_data,
    image_colorspace_conversion,
    process_audio,
    process_audio_channels,
)
from pipecat.utils.asyncio.task_manager import TaskManager
from tests.frame_processor_helpers import frame_processor_setup
from tests.vonage_video_connector_helpers import (
    APPLICATION_ID,
    SESSION_ID,
    TOKEN,
    AudioData,
    AudioInFrameSource,
    CaptionsData,
    FakeVonageVideoClient,
    ListenerRecorder,
    LoggingSettings,
    PublisherAudioSettings,
    PublisherSettings,
    SessionAudioSettings,
    SessionAVSettings,
    SessionSettings,
    SessionVideoPublisherSettings,
    SubscriberSettings,
    SubscriberVideoSettings,
    SubscribeSettings,
    VideoFrame,
    VideoResolution,
    VonageCall,
    VonageClientListener,
    VonageClientRun,
    VonageException,
    VonageVideoConnectorInputTransport,
    VonageVideoConnectorOutputTransport,
    VonageVideoConnectorTransportParams,
    participant_stream,
    wait_until,
)

SESSION_CALLBACKS = {
    "on_error_cb",
    "on_connected_cb",
    "on_disconnected_cb",
    "on_stream_received_cb",
    "on_stream_dropped_cb",
    "on_ready_for_audio_cb",
}

SUBSCRIBER_CALLBACKS = {
    "settings",
    "on_error_cb",
    "on_connected_cb",
    "on_disconnected_cb",
    "on_render_frame_cb",
    "on_caption_text_cb",
}

VIDEO_CONNECTOR_TIMEOUT = "pipecat.transports.vonage.client.VIDEO_CONNECTOR_TIMEOUT"


def audio_data(samples: list[int], sample_rate: int = 16000, channels: int = 1) -> AudioData:
    """Audio as the connector delivers it."""
    buffer = np.array(samples, dtype=np.int16)
    return AudioData(
        sample_buffer=memoryview(buffer),
        sample_rate=sample_rate,
        number_of_channels=channels,
        number_of_frames=len(samples) // channels,
    )


def rgb_image(width: int, height: int) -> bytes:
    """An RGB image filled with one color."""
    image = np.zeros((height, width, 3), dtype=np.uint8)
    image[:, :] = (100, 150, 200)
    return image.tobytes()


def bgr_frame(width: int = 4, height: int = 4, format: str = "RGB24") -> VideoFrame:
    """A video frame as the connector delivers it, in BGR order."""
    image = np.zeros((height, width, 3), dtype=np.uint8)
    image[:, :] = (200, 150, 100)
    return VideoFrame(
        frame_buffer=memoryview(image.tobytes()),
        resolution=VideoResolution(width=width, height=height),
        format=format,
    )


def first_pixel(image: bytes, width: int, height: int) -> tuple[int, ...]:
    return tuple(np.frombuffer(image, dtype=np.uint8).reshape(height, width, 3)[0, 0])


def heard_audio(run: VonageClientRun) -> list[bytes]:
    return [frame.audio for _, frame in run.heard.recorded("on_audio_in")]


#
# Client
#


def test_client_listener_defaults():
    listener = VonageClientListener()
    assert listener.on_connected is not None
    assert listener.on_disconnected is not None
    assert listener.on_error is not None
    assert listener.on_audio_in is not None
    assert listener.on_stream_received is not None
    assert listener.on_stream_dropped is not None
    assert listener.on_subscriber_connected is not None
    assert listener.on_subscriber_disconnected is not None


def test_transport_params_defaults():
    params = VonageVideoConnectorTransportParams()
    assert params.publisher_name == "Bot"
    assert params.publisher_enable_opus_dtx is False
    assert params.publisher_enable_captions is False
    assert params.session_enable_migration is False


@pytest.mark.asyncio
async def test_client_connect_before_setup_fails():
    run = VonageClientRun()

    with pytest.raises(Exception, match="missing task manager"):
        await run.client.connect()

    assert not run.sdk.calls


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "has_audio, has_video",
    [(True, False), (False, True), (True, True), (False, False)],
)
async def test_client_connect_sends_session_settings(has_audio, has_video):
    run = VonageClientRun(
        audio_in_channels=1 if has_video else 2,
        audio_out_channels=2 if has_video else 1,
        audio_in_sample_rate=44100 if has_video else 22050,
        audio_out_sample_rate=22050 if has_video else 44100,
        session_enable_migration=has_video,
        video_out_color_format="YCbCr" if has_audio else "RGB",
        video_out_framerate=30 if has_audio else 15,
        video_out_width=1280 if has_audio else 640,
        video_out_height=720 if has_audio else 480,
        audio_in_enabled=has_audio,
        audio_out_enabled=has_audio,
        video_in_enabled=has_video,
        video_out_enabled=has_video,
        video_connector_log_level="WARN" if has_audio else "ERROR",
    )

    async with run.running():
        await run.client.connect()

    (call,) = run.sdk.calls_to("connect")
    assert call.args == (APPLICATION_ID, SESSION_ID, TOKEN)
    assert call.kwargs["session_settings"] == SessionSettings(
        av=SessionAVSettings(
            audio_publisher=SessionAudioSettings(
                sample_rate=22050 if has_video else 44100,
                number_of_channels=2 if has_video else 1,
            ),
            audio_subscribers_mix=SessionAudioSettings(
                sample_rate=44100 if has_video else 22050,
                number_of_channels=1 if has_video else 2,
            ),
            video_publisher=SessionVideoPublisherSettings(
                resolution=VideoResolution(
                    width=1280 if has_audio else 640, height=720 if has_audio else 480
                ),
                fps=30 if has_audio else 15,
                format="YUV420P" if has_audio else "RGB24",
            ),
        ),
        enable_migration=has_video,
        logging=LoggingSettings(level="WARN" if has_audio else "ERROR"),
    )
    # The session's mixed audio is only asked for when audio comes in.
    expected = SESSION_CALLBACKS | ({"on_audio_data_cb"} if has_audio else set())
    assert set(call.kwargs) - {"session_settings"} == expected
    # The connector blocks while connecting, so it's called off the event loop.
    assert call.thread is not threading.current_thread()
    assert run.heard.recorded("on_connected") == [(run.sdk.session,)]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "has_audio, has_video",
    [(True, False), (False, True), (True, True), (False, False)],
)
async def test_client_publishes_once_the_session_connects(has_audio, has_video):
    run = VonageClientRun(
        audio_in_enabled=has_audio,
        audio_out_enabled=has_audio,
        video_in_enabled=has_video,
        video_out_enabled=has_video,
        audio_out_channels=2 if has_video else 1,
        publisher_enable_opus_dtx=not has_video,
        publisher_enable_captions=has_audio,
        publisher_name="test-audio" if has_audio else "test-video",
    )

    async with run.running():
        await run.client.connect()
        await run.settle()

    if not has_audio and not has_video:
        assert not run.sdk.calls_to("publish")
        return

    (call,) = run.sdk.calls_to("publish")
    assert call.args == (
        PublisherSettings(
            name="test-audio" if has_audio else "test-video",
            audio_settings=PublisherAudioSettings(
                enable_stereo_mode=has_video, enable_opus_dtx=not has_video
            ),
            has_audio=has_audio,
            has_video=has_video,
            enable_captions=has_audio,
        ),
    )
    assert set(call.kwargs) == {"on_error_cb", "on_stream_created_cb", "on_stream_destroyed_cb"}


@pytest.mark.asyncio
@pytest.mark.parametrize("stream_created", [True, False])
async def test_client_disconnect_unpublishes_a_created_stream(stream_created):
    run = VonageClientRun(audio_out_enabled=True)
    if not stream_created:
        run.sdk.held.add("publish")

    async with run.running():
        await run.client.connect()
        await run.settle()
        await run.client.disconnect()

    names = [call.name for call in run.sdk.calls if call.name in ("unpublish", "disconnect")]
    assert names == (["unpublish", "disconnect"] if stream_created else ["disconnect"])


@pytest.mark.asyncio
async def test_client_publisher_callbacks_are_only_logged():
    run = VonageClientRun(audio_out_enabled=True)

    async with run.running():
        await run.client.connect()
        await run.settle()
        await run.sdk.fire("on_error_cb", "publisher error", 400, publisher=True)
        await run.sdk.fire("on_stream_destroyed_cb", publisher=True)
        await run.settle()

    assert run.heard.names() == ["on_connected", "on_disconnected"]


@pytest.mark.asyncio
async def test_client_connects_once_for_every_holder():
    run = VonageClientRun(audio_in_enabled=True)
    second = ListenerRecorder()
    removed = ListenerRecorder()
    run.client.add_listener(second.listener)
    run.client.remove_listener(run.client.add_listener(removed.listener))

    async with run.running():
        await run.client.connect()
        await run.client.connect()

        assert len(run.sdk.calls_to("connect")) == 1
        assert run.heard.recorded("on_connected") == [(run.sdk.session,)]
        assert second.recorded("on_connected") == [(run.sdk.session,)]
        assert removed.events == []


@pytest.mark.asyncio
async def test_client_concurrent_connects_share_one_connection():
    run = VonageClientRun(audio_out_enabled=True)
    run.sdk.held.add("connect")

    async with run.running():
        connects = [asyncio.create_task(run.client.connect()) for _ in range(2)]
        await wait_until(lambda: run.sdk.calls_to("connect"), "the connect")
        await run.settle()
        assert not any(connect.done() for connect in connects)

        # Connecting finishes once the session is ready to publish audio.
        await run.sdk.fire("on_ready_for_audio_cb")
        await asyncio.gather(*connects)

        assert len(run.sdk.calls_to("connect")) == 1
        assert run.heard.recorded("on_connected") == [(run.sdk.session,)]


@pytest.mark.asyncio
async def test_client_connect_fails_when_the_connector_refuses():
    run = VonageClientRun()
    run.sdk.connect_result = False

    async with run.running():
        with pytest.raises(VonageException, match="Could not connect to session"):
            await run.client.connect()

        run.sdk.connect_result = True
        await run.client.connect()

    assert len(run.sdk.calls_to("connect")) == 2
    assert run.heard.names() == ["on_connected", "on_disconnected"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "callback, args, expected",
    [
        ("on_error_cb", ("Invalid token", 1004), "Session error: Invalid token (code 1004)"),
        ("on_disconnected_cb", (), "Got disconnected while waiting for connection"),
    ],
)
async def test_client_concurrent_connects_all_fail_with_the_session(callback, args, expected):
    run = VonageClientRun(audio_out_enabled=True)
    run.sdk.held.add("connect")

    async with run.running():
        connects = [asyncio.create_task(run.client.connect()) for _ in range(2)]
        await wait_until(lambda: run.sdk.calls_to("connect"), "the connect")
        await run.sdk.fire(callback, *args)
        results = await asyncio.gather(*connects, return_exceptions=True)

    assert len(run.sdk.calls_to("connect")) == 1
    for result in results:
        assert isinstance(result, VonageException)
        assert str(result) == expected


@pytest.mark.asyncio
async def test_client_session_error_reaches_listeners():
    run = VonageClientRun()

    async with run.running():
        await run.client.connect()
        await run.sdk.fire("on_error_cb", "Test error description", 500)
        await wait_until(lambda: run.heard.recorded("on_error"), "the error")

    assert run.heard.recorded("on_error") == [(run.sdk.session, "Test error description", 500)]


@pytest.mark.asyncio
@pytest.mark.parametrize("when", ["connected", "disconnecting", "disconnected"])
async def test_client_reports_only_an_unexpected_disconnection(when):
    run = VonageClientRun()

    async with run.running():
        await run.client.connect()
        if when == "disconnecting":
            run.sdk.blocked.add("disconnect")
            disconnecting = asyncio.create_task(run.client.disconnect())
            await wait_until(lambda: run.sdk.calls_to("disconnect"), "the disconnect")
        elif when == "disconnected":
            await run.client.disconnect()
        await run.sdk.fire("on_disconnected_cb")
        await run.settle()
        if when == "disconnecting":
            run.sdk.blocked.clear()
            run.sdk.release()
            await disconnecting

    expected = [(run.sdk.session, "unexpected disconnection", -1)] if when == "connected" else []
    assert run.heard.recorded("on_error") == expected


@pytest.mark.asyncio
async def test_client_disconnect_before_connecting_does_nothing():
    run = VonageClientRun()

    async with run.running():
        await run.client.disconnect()

    assert not run.sdk.calls
    assert run.heard.events == []


@pytest.mark.asyncio
async def test_client_disconnects_when_the_last_holder_does():
    run = VonageClientRun()

    async with run.running():
        await asyncio.gather(run.client.connect(), run.client.connect())

        await run.client.disconnect()
        assert not run.sdk.calls_to("disconnect")
        assert not run.sdk.calls_to("clear_media_buffers")
        assert run.heard.recorded("on_disconnected") == []

        await run.client.disconnect()
        assert len(run.sdk.calls_to("disconnect")) == 1
        assert len(run.sdk.calls_to("clear_media_buffers")) == 1
        assert run.heard.recorded("on_disconnected") == [(run.sdk.session,)]

        await run.client.disconnect()
        assert len(run.sdk.calls_to("disconnect")) == 1
        assert len(run.sdk.calls_to("clear_media_buffers")) == 1
        assert len(run.heard.recorded("on_disconnected")) == 1


@pytest.mark.asyncio
async def test_client_connect_waits_for_a_disconnect_in_progress():
    run = VonageClientRun()

    async with run.running():
        await run.client.connect()
        run.sdk.blocked.add("disconnect")
        disconnecting = asyncio.create_task(run.client.disconnect())
        await wait_until(lambda: run.sdk.calls_to("disconnect"), "the disconnect")
        connecting = asyncio.create_task(run.client.connect())
        await run.settle()
        assert not connecting.done()
        assert len(run.sdk.calls_to("connect")) == 1

        run.sdk.blocked.clear()
        run.sdk.release()
        await asyncio.gather(disconnecting, connecting)
        assert len(run.sdk.calls_to("connect")) == 2
        assert run.heard.names() == ["on_connected", "on_disconnected", "on_connected"]

        # Connected once again, so one disconnect leaves.
        await run.client.disconnect()
        assert len(run.sdk.calls_to("disconnect")) == 2


@pytest.mark.asyncio
async def test_client_disconnect_waits_for_a_connect_in_progress():
    run = VonageClientRun(audio_out_enabled=True)
    run.sdk.held.add("connect")

    async with run.running():
        connecting = asyncio.create_task(run.client.connect())
        await wait_until(lambda: run.sdk.calls_to("connect"), "the connect")
        disconnecting = asyncio.create_task(run.client.disconnect())
        await run.settle()
        assert not disconnecting.done()
        assert not run.sdk.calls_to("disconnect")

        await run.sdk.fire("on_ready_for_audio_cb")
        await asyncio.gather(connecting, disconnecting)

    assert len(run.sdk.calls_to("disconnect")) == 1
    assert run.heard.names() == ["on_connected", "on_disconnected"]


@pytest.mark.asyncio
async def test_client_connect_timeout_leaves_it_disconnected():
    run = VonageClientRun()
    run.sdk.blocked.add("connect")
    run.sdk.held.add("connect")

    async with run.running():
        with patch(VIDEO_CONNECTOR_TIMEOUT, timedelta(seconds=0.1)):
            with pytest.raises(TimeoutError):
                await run.client.connect()

        run.sdk.blocked.clear()
        run.sdk.release()
        await run.client.connect()
        await run.client.disconnect()

    assert len(run.sdk.calls_to("connect")) == 2
    assert len(run.sdk.calls_to("disconnect")) == 1
    assert run.heard.names() == ["on_connected", "on_disconnected"]


@pytest.mark.asyncio
async def test_client_disconnect_timeout_keeps_it_connected():
    run = VonageClientRun()

    async with run.running():
        await run.client.connect()
        run.sdk.blocked.add("disconnect")
        with patch(VIDEO_CONNECTOR_TIMEOUT, timedelta(seconds=0.1)):
            with pytest.raises(TimeoutError):
                await run.client.disconnect()
        run.sdk.blocked.clear()
        run.sdk.release()
        assert run.heard.recorded("on_disconnected") == []

        # Still connected, and held once: connecting again only adds a holder.
        await run.client.connect()
        await run.client.disconnect()
        assert len(run.sdk.calls_to("connect")) == 1
        assert len(run.sdk.calls_to("disconnect")) == 1

        await run.client.disconnect()
        assert len(run.sdk.calls_to("disconnect")) == 2
        assert run.heard.recorded("on_disconnected") == [(run.sdk.session,)]


def queue_callbacks(run: VonageClientRun, label: int):
    """Make a session event, mixed audio and a video frame wait on the client."""
    run.sdk.fire_now("on_stream_received_cb", participant_stream(f"event-{label}"))
    run.sdk.fire_now("on_audio_data_cb", audio_data([label] * 4))
    run.sdk.fire_now("on_render_frame_cb", bgr_frame(width=label, height=2), stream_id="video")


async def wait_for_media_marker(run: VonageClientRun, label: int):
    """Fire mixed audio and a video frame after the queued ones, and wait for them."""
    await run.sdk.fire("on_audio_data_cb", audio_data([label] * 4))
    await run.sdk.fire("on_render_frame_cb", bgr_frame(width=label, height=2), stream_id="video")
    await wait_until(
        lambda: (
            audio_data([label] * 4).sample_buffer.tobytes() in heard_audio(run)
            and any(frame.size == (label, 2) for _, frame in run.heard.recorded("on_video_in"))
        ),
        "the media markers",
    )


def heard_labels(run: VonageClientRun) -> tuple[set, set, set]:
    """The labels of the events, audio and video frames the listener heard."""
    events = {stream.id for _, stream in run.heard.recorded("on_stream_received")}
    audio = {np.frombuffer(audio, dtype=np.int16)[0] for audio in heard_audio(run)}
    video = {frame.size[0] for _, frame in run.heard.recorded("on_video_in")}
    return events, audio, video


@pytest.mark.asyncio
async def test_client_disconnect_drops_the_callbacks_still_waiting():
    run = VonageClientRun(
        audio_in_enabled=True, video_in_enabled=True, audio_in_auto_subscribe=False
    )

    async with run.running():
        await run.client.connect()
        await run.client.connect()
        await run.client.subscribe_to_stream("video", SubscribeSettings(subscribe_to_video=True))

        # A holder leaving keeps them.
        queue_callbacks(run, 1)
        await run.client.disconnect()
        await wait_for_media_marker(run, 2)
        await run.settle()
        assert heard_labels(run) == ({"event-1"}, {1, 2}, {1, 2})

        # The last one drops them.
        queue_callbacks(run, 3)
        await run.client.disconnect()
        await wait_for_media_marker(run, 4)
        await run.settle()
        assert heard_labels(run) == ({"event-1"}, {1, 2, 4}, {1, 2, 4})


@pytest.mark.asyncio
async def test_client_clear_media_buffers_drops_the_media_still_waiting():
    run = VonageClientRun(
        audio_in_enabled=True, video_in_enabled=True, audio_in_auto_subscribe=False
    )

    async with run.running():
        await run.client.connect()
        await run.client.subscribe_to_stream("video", SubscribeSettings(subscribe_to_video=True))

        queue_callbacks(run, 1)
        run.client.clear_media_buffers()
        await wait_for_media_marker(run, 2)
        await run.settle()

        assert len(run.sdk.calls_to("clear_media_buffers")) == 1
        # Session events aren't media, so they stay.
        assert heard_labels(run) == ({"event-1"}, {2}, {2})


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "maxsize, queue",
    [("AUDIO_QUEUE_MAXSIZE", "audio"), ("VIDEO_QUEUE_MAXSIZE", "video")],
)
async def test_client_drops_media_when_its_queue_is_full(maxsize, queue):
    run = VonageClientRun(
        audio_in_enabled=True, video_in_enabled=True, audio_in_auto_subscribe=False
    )

    with (
        patch(f"pipecat.transports.vonage.client.{maxsize}", 1),
        patch("pipecat.transports.vonage.client.logger") as logger,
    ):
        async with run.running():
            await run.client.connect()
            await run.client.subscribe_to_stream(
                "video", SubscribeSettings(subscribe_to_video=True)
            )

            for label in (1, 2, 3):
                if queue == "audio":
                    run.sdk.fire_now("on_audio_data_cb", audio_data([label] * 4))
                else:
                    run.sdk.fire_now(
                        "on_render_frame_cb", bgr_frame(width=label, height=2), stream_id="video"
                    )
            await wait_for_media_marker(run, 4)

    _, audio, video = heard_labels(run)
    assert (audio if queue == "audio" else video) == {1, 4}
    warning = f"{queue} queue is full, dropping SDK {queue} callback."
    assert [c.args[0] for c in logger.warning.call_args_list].count(warning) == 2


@pytest.mark.asyncio
async def test_client_resamples_incoming_mixed_audio():
    resampled = b"\x07\x06\x05\x04\x03\x02\x01\x00"
    resampler = Mock()
    resampler.resample = AsyncMock(return_value=resampled)

    with patch("pipecat.transports.vonage.client.create_stream_resampler", return_value=resampler):
        run = VonageClientRun(
            audio_in_channels=1, audio_in_sample_rate=48000, audio_in_enabled=True
        )
        async with run.running():
            await run.client.connect()
            await run.sdk.fire("on_audio_data_cb", audio_data([256, 770, 1284, 1798]))
            await wait_until(lambda: run.heard.recorded("on_audio_in"), "the audio")

    ((session, frame),) = run.heard.recorded("on_audio_in")
    assert session == run.sdk.session
    assert isinstance(frame, InputAudioRawFrame)
    assert frame.audio == resampled
    assert frame.num_frames == 4
    assert frame.sample_rate == 48000
    assert frame.num_channels == 1
    assert resampler.resample.call_args.args[1:] == (16000, 48000)


@pytest.mark.asyncio
async def test_client_passes_matching_mixed_audio_through():
    run = VonageClientRun(audio_in_enabled=True, audio_in_sample_rate=48000, audio_in_channels=2)
    audio = audio_data([100, 200, 300, 400], sample_rate=48000, channels=2)

    async with run.running():
        await run.client.connect()
        await run.sdk.fire("on_audio_data_cb", audio)
        await wait_until(lambda: run.heard.recorded("on_audio_in"), "the audio")

    ((_, frame),) = run.heard.recorded("on_audio_in")
    assert frame.audio == audio.sample_buffer.tobytes()
    assert frame.sample_rate == 48000
    assert frame.num_channels == 2


@pytest.mark.asyncio
async def test_client_write_audio():
    run = VonageClientRun(audio_out_channels=2, audio_out_sample_rate=48000)
    # 2 frames of 2-channel 16-bit audio
    frame = OutputAudioRawFrame(
        audio=b"\x00\x01\x02\x03\x04\x05\x06\x07", sample_rate=48000, num_channels=2
    )

    async with run.running():
        assert await run.client.write_audio(frame)

    ((data,),) = [call.args for call in run.sdk.calls_to("add_audio")]
    assert data.sample_buffer.tobytes() == frame.audio
    assert data.number_of_frames == 2
    assert data.number_of_channels == 2
    assert data.sample_rate == 48000


@pytest.mark.asyncio
async def test_client_write_audio_resamples():
    resampled = b"\x07\x06\x05\x04\x03\x02\x01\x00"
    resampler = Mock()
    resampler.resample = AsyncMock(return_value=resampled)
    with patch("pipecat.transports.vonage.client.create_stream_resampler", return_value=resampler):
        run = VonageClientRun(audio_out_channels=1, audio_out_sample_rate=16000)
    # 4 frames of 1-channel 16-bit audio
    frame = OutputAudioRawFrame(
        audio=b"\x00\x01\x02\x03\x04\x05\x06\x07", sample_rate=48000, num_channels=1
    )

    async with run.running():
        await run.client.write_audio(frame)

    ((data,),) = [call.args for call in run.sdk.calls_to("add_audio")]
    assert data.sample_buffer.tobytes() == resampled
    assert data.number_of_frames == 4
    assert data.number_of_channels == 1
    assert data.sample_rate == 16000


@pytest.mark.asyncio
async def test_client_write_video_converts_rgb_to_bgr():
    run = VonageClientRun(video_out_width=640, video_out_height=480, video_out_color_format="RGB")
    frame = OutputImageRawFrame(image=rgb_image(640, 480), size=(640, 480), format="RGB")

    async with run.running():
        assert await run.client.write_video(frame) is True

    ((video,),) = [call.args for call in run.sdk.calls_to("add_video")]
    assert video.resolution == VideoResolution(width=640, height=480)
    assert video.format == "RGB24"
    assert first_pixel(bytes(video.frame_buffer), 640, 480) == (200, 150, 100)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "has_audio, has_video",
    [(True, False), (False, True), (True, True)],
)
async def test_client_subscribes_to_a_received_stream(has_audio, has_video):
    run = VonageClientRun(audio_in_enabled=True, audio_in_auto_subscribe=False)
    stream = participant_stream("test_stream", data="alice")
    settings = SubscribeSettings(
        subscribe_to_audio=has_audio,
        subscribe_to_video=has_video,
        preferred_resolution=(640, 480) if has_video else None,
        preferred_framerate=30 if has_video else None,
    )

    async with run.running():
        await run.client.connect()
        await run.sdk.fire("on_stream_received_cb", stream)
        await wait_until(lambda: run.heard.recorded("on_stream_received"), "the stream")

        await run.client.subscribe_to_stream("test_stream", settings)
        subscriber = run.sdk.subscriber("test_stream")
        await wait_until(lambda: run.heard.recorded("on_subscriber_connected"), "the subscriber")
        assert run.heard.recorded("on_subscriber_connected") == [(subscriber,)]

        # Subscribing again with the same settings does nothing.
        await run.client.subscribe_to_stream("test_stream", settings)

        await run.sdk.fire("on_disconnected_cb", stream_id="test_stream")
        await wait_until(lambda: run.heard.recorded("on_subscriber_disconnected"), "the leave")

    (call,) = run.sdk.calls_to("subscribe")
    # The stream the session received, with its connection.
    assert call.args == (stream,)
    assert call.kwargs["settings"] == SubscriberSettings(
        subscribe_to_audio=has_audio,
        subscribe_to_video=has_video,
        video_settings=SubscriberVideoSettings(
            preferred_resolution=VideoResolution(width=640, height=480) if has_video else None,
            preferred_framerate=30 if has_video else None,
        ),
    )
    assert run.heard.recorded("on_subscriber_disconnected") == [(subscriber,)]


@pytest.mark.asyncio
async def test_client_resubscribes_when_the_settings_change():
    run = VonageClientRun(audio_in_enabled=True, audio_in_auto_subscribe=False)
    stream = participant_stream("test_stream")
    first = SubscribeSettings(
        subscribe_to_audio=True,
        subscribe_to_video=True,
        preferred_resolution=(640, 480),
        preferred_framerate=30,
    )
    second = SubscribeSettings(
        subscribe_to_audio=False,
        subscribe_to_video=True,
        preferred_resolution=(1280, 720),
        preferred_framerate=60,
    )

    async with run.running():
        await run.client.connect()
        await run.sdk.fire("on_stream_received_cb", stream)
        await wait_until(lambda: run.heard.recorded("on_stream_received"), "the stream")

        await run.client.subscribe_to_stream("test_stream", first)
        await run.client.subscribe_to_stream("test_stream", first)
        assert len(run.sdk.calls_to("subscribe")) == 1
        assert not run.sdk.calls_to("unsubscribe")

        await run.client.subscribe_to_stream("test_stream", second)
        # The second settings are the ones kept.
        await run.client.subscribe_to_stream("test_stream", second)

    assert [call.name for call in run.sdk.calls if "subscribe" in call.name] == [
        "subscribe",
        "unsubscribe",
        "subscribe",
    ]
    assert run.sdk.calls_to("unsubscribe")[0].args == (stream,)
    resubscribe = run.sdk.calls_to("subscribe")[1]
    assert resubscribe.args == (stream,)
    assert resubscribe.kwargs["settings"] == SubscriberSettings(
        subscribe_to_audio=False,
        subscribe_to_video=True,
        video_settings=SubscriberVideoSettings(
            preferred_resolution=VideoResolution(width=1280, height=720),
            preferred_framerate=60,
        ),
    )


@pytest.mark.asyncio
async def test_client_subscribe_times_out_without_a_subscriber():
    run = VonageClientRun(audio_in_enabled=True, audio_in_auto_subscribe=False)
    settings = SubscribeSettings(subscribe_to_audio=True, subscribe_to_video=False)
    run.sdk.held.add("subscribe")

    async with run.running():
        await run.client.connect()
        with patch(VIDEO_CONNECTOR_TIMEOUT, timedelta(seconds=0.1)):
            with pytest.raises(TimeoutError):
                await run.client.subscribe_to_stream("fail_stream", settings)

        # The subscription is forgotten, so it can be tried again.
        run.sdk.held.clear()
        await run.client.subscribe_to_stream("fail_stream", settings)

    assert len(run.sdk.calls_to("subscribe")) == 2


@pytest.mark.asyncio
async def test_client_subscribe_fails_when_the_connector_refuses():
    run = VonageClientRun(audio_in_enabled=True, audio_in_auto_subscribe=False)
    run.sdk.subscribe_result = False

    async with run.running():
        await run.client.connect()
        with pytest.raises(VonageException, match="Could not subscribe to stream fail_stream"):
            await run.client.subscribe_to_stream(
                "fail_stream", SubscribeSettings(subscribe_to_audio=True, subscribe_to_video=False)
            )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "callback, args, expected",
    [
        (
            "on_error_cb",
            ("Connection failed", 1500),
            "Subscriber error: Connection failed (code 1500)",
        ),
        ("on_disconnected_cb", (), "Subscriber s1 disconnected before connecting"),
    ],
)
async def test_client_subscribe_fails_with_the_subscriber(callback, args, expected):
    run = VonageClientRun(audio_in_enabled=True, audio_in_auto_subscribe=False)
    settings = SubscribeSettings(subscribe_to_audio=True, subscribe_to_video=False)
    run.sdk.held.add("subscribe")

    async with run.running():
        await run.client.connect()
        subscribing = asyncio.create_task(run.client.subscribe_to_stream("s1", settings))
        await wait_until(lambda: run.sdk.calls_to("subscribe"), "the subscribe")
        await run.sdk.fire(callback, *args, stream_id="s1")
        with pytest.raises(VonageException) as error:
            await subscribing
        assert str(error.value) == expected

        # The subscription is forgotten, so it can be tried again.
        run.sdk.held.clear()
        await run.client.subscribe_to_stream("s1", settings)

    assert len(run.sdk.calls_to("subscribe")) == 2
    disconnected = [(run.sdk.subscriber("s1"),)] if callback == "on_disconnected_cb" else []
    assert run.heard.recorded("on_subscriber_disconnected") == disconnected


@pytest.mark.asyncio
async def test_client_stream_received_reaches_every_listener():
    run = VonageClientRun(audio_in_enabled=True, audio_in_auto_subscribe=False)
    second = ListenerRecorder()
    run.client.add_listener(second.listener)
    stream = participant_stream("test_stream")

    async with run.running():
        await run.client.connect()
        await run.sdk.fire("on_stream_received_cb", stream)
        await wait_until(
            lambda: (
                run.heard.recorded("on_stream_received") and second.recorded("on_stream_received")
            ),
            "the stream",
        )

    assert run.heard.recorded("on_stream_received") == [(run.sdk.session, stream)]
    assert second.recorded("on_stream_received") == [(run.sdk.session, stream)]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "auto_audio, auto_video, auto_captions",
    [
        (True, False, False),
        (False, True, False),
        (True, True, False),
        (False, False, False),
        (True, False, True),
        (False, True, True),
        (True, True, True),
        (False, False, True),
    ],
)
async def test_client_auto_subscribes_a_received_stream(auto_audio, auto_video, auto_captions):
    run = VonageClientRun(
        audio_in_enabled=True,
        video_in_enabled=True,
        captions_in_enabled=True,
        audio_in_auto_subscribe=auto_audio,
        video_in_auto_subscribe=auto_video,
        captions_in_auto_subscribe=auto_captions,
        video_in_preferred_resolution=(640, 480) if auto_video else None,
        video_in_preferred_framerate=25 if auto_video else None,
    )
    stream = participant_stream("auto_sub_stream")

    async with run.running():
        await run.client.connect()
        await run.sdk.fire("on_stream_received_cb", stream)
        await run.settle()
        # A stream received again is already subscribed.
        await run.sdk.fire("on_stream_received_cb", stream)
        await run.settle()

    if not (auto_audio or auto_video or auto_captions):
        assert not run.sdk.calls_to("subscribe")
        return

    (call,) = run.sdk.calls_to("subscribe")
    assert call.args == (stream,)
    assert call.kwargs["settings"] == SubscriberSettings(
        subscribe_to_audio=auto_audio,
        subscribe_to_video=auto_video,
        subscribe_to_captions=auto_captions,
        video_settings=SubscriberVideoSettings(
            preferred_resolution=VideoResolution(width=640, height=480) if auto_video else None,
            preferred_framerate=25 if auto_video else None,
        ),
    )


@pytest.mark.asyncio
async def test_client_does_not_auto_subscribe_a_subscribed_stream():
    run = VonageClientRun(audio_in_enabled=True, audio_in_auto_subscribe=True)
    stream = participant_stream("existing_stream")

    async with run.running():
        await run.client.connect()
        await run.client.subscribe_to_stream(
            "existing_stream", SubscribeSettings(subscribe_to_audio=True, subscribe_to_video=False)
        )
        await run.sdk.fire("on_stream_received_cb", stream)
        await run.settle()

    assert run.heard.recorded("on_stream_received") == [(run.sdk.session, stream)]
    assert len(run.sdk.calls_to("subscribe")) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("subscribed", [True, False])
async def test_client_stream_dropped_unsubscribes_only_a_subscribed_stream(subscribed):
    run = VonageClientRun(audio_in_enabled=True)
    stream = participant_stream("test_stream")

    async with run.running():
        await run.client.connect()
        await run.sdk.fire("on_stream_received_cb", stream)
        await wait_until(lambda: run.heard.recorded("on_subscriber_connected"), "the subscriber")
        if not subscribed:
            await run.sdk.fire("on_disconnected_cb", stream_id="test_stream")
            await wait_until(lambda: run.heard.recorded("on_subscriber_disconnected"), "the leave")
        await run.sdk.fire("on_stream_dropped_cb", stream)
        await wait_until(lambda: run.heard.recorded("on_stream_dropped"), "the drop")

    assert run.heard.recorded("on_stream_dropped") == [(run.sdk.session, stream)]
    unsubscribed = [(stream,)] if subscribed else []
    assert [call.args for call in run.sdk.calls_to("unsubscribe")] == unsubscribed


@pytest.mark.asyncio
async def test_client_stream_dropped_forgets_the_stream():
    run = VonageClientRun(audio_in_enabled=True, audio_in_auto_subscribe=False)
    stream = participant_stream("test_stream", data="alice")

    async with run.running():
        await run.client.connect()
        await run.sdk.fire("on_stream_received_cb", stream)
        await run.sdk.fire("on_stream_dropped_cb", stream)
        await wait_until(lambda: run.heard.recorded("on_stream_dropped"), "the drop")
        await run.client.subscribe_to_stream("test_stream", SubscribeSettings())

    ((subscribed,),) = [call.args for call in run.sdk.calls_to("subscribe")]
    assert subscribed.id == "test_stream"
    assert subscribed != stream


@pytest.mark.asyncio
async def test_client_auto_subscribe_registers_media_callbacks():
    run = VonageClientRun(audio_in_enabled=True)
    stream = participant_stream("test_stream")

    async with run.running():
        await run.client.connect()
        await run.sdk.fire("on_stream_received_cb", stream)
        await wait_until(lambda: run.heard.recorded("on_subscriber_connected"), "the subscriber")
        # A subscriber error is only logged.
        await run.sdk.fire("on_error_cb", "subscriber error", 401, stream_id="test_stream")
        await run.settle()

    (call,) = run.sdk.calls_to("subscribe")
    # The default mode is mixed, so per-subscriber audio isn't asked for.
    assert set(call.kwargs) == SUBSCRIBER_CALLBACKS
    assert run.heard.names() == [
        "on_connected",
        "on_stream_received",
        "on_subscriber_connected",
        "on_disconnected",
    ]


@pytest.mark.asyncio
async def test_client_converts_subscriber_video():
    run = VonageClientRun(video_in_enabled=True, video_in_auto_subscribe=False)

    async with run.running():
        await run.client.connect()
        await run.client.subscribe_to_stream("video", SubscribeSettings(subscribe_to_video=True))
        # A frame in a format the client doesn't know is dropped.
        await run.sdk.fire("on_render_frame_cb", bgr_frame(format="NV12"), stream_id="video")
        await run.sdk.fire("on_render_frame_cb", bgr_frame(), stream_id="video")
        await wait_until(lambda: run.heard.recorded("on_video_in"), "the video")
        subscriber = run.sdk.subscriber("video")

    ((heard_subscriber, frame),) = run.heard.recorded("on_video_in")
    assert heard_subscriber == subscriber
    assert isinstance(frame, UserImageRawFrame)
    assert frame.user_id == "video"
    assert frame.size == (4, 4)
    assert frame.format == "RGB"
    assert first_pixel(frame.image, 4, 4) == (100, 150, 200)


@pytest.mark.asyncio
async def test_client_individual_audio_comes_per_subscriber():
    run = VonageClientRun(
        audio_in_enabled=True,
        audio_in_sample_rate=48000,
        audio_in_channels=1,
        audio_in_auto_subscribe=False,
        audio_in_frame_source=AudioInFrameSource.INDIVIDUAL,
    )
    audio = audio_data([100, 200, 300, 400], sample_rate=48000)

    async with run.running():
        await run.client.connect()
        for stream_id in ("stream-1", "stream-2"):
            await run.client.subscribe_to_stream(stream_id, SubscribeSettings())
            await run.sdk.fire("on_audio_data_cb", audio, stream_id=stream_id)
        await wait_until(
            lambda: len(run.heard.recorded("on_audio_in_per_subscriber")) == 2, "the audio"
        )

    heard = run.heard.recorded("on_audio_in_per_subscriber")
    assert [subscriber.stream.id for subscriber, _ in heard] == ["stream-1", "stream-2"]
    for subscriber, frame in heard:
        assert isinstance(frame, UserAudioRawFrame)
        assert frame.user_id == subscriber.stream.id
        assert frame.audio == audio.sample_buffer.tobytes()
        assert frame.sample_rate == 48000
        assert frame.num_channels == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "audio_in_frame_source, mixed, individual",
    [
        (None, True, False),
        (AudioInFrameSource.MIXED, True, False),
        (AudioInFrameSource.BOTH, True, True),
        (AudioInFrameSource.INDIVIDUAL, False, True),
    ],
)
async def test_client_asks_for_the_audio_the_mode_wants(audio_in_frame_source, mixed, individual):
    params = {}
    if audio_in_frame_source is not None:
        params["audio_in_frame_source"] = audio_in_frame_source
    run = VonageClientRun(audio_in_enabled=True, audio_in_auto_subscribe=False, **params)

    async with run.running():
        await run.client.connect()
        await run.client.subscribe_to_stream("audio-stream", SubscribeSettings())

    (connect,) = run.sdk.calls_to("connect")
    assert ("on_audio_data_cb" in connect.kwargs) == mixed
    (subscribe,) = run.sdk.calls_to("subscribe")
    assert ("on_audio_data_cb" in subscribe.kwargs) == individual
    # The stream's audio is subscribed to whatever the mode.
    assert subscribe.kwargs["settings"].subscribe_to_audio is True


@pytest.mark.asyncio
async def test_client_thread_outlives_the_first_holder():
    """The input and output both set the client up and clean it up, and the
    last of them disconnects on the client's thread, so the thread has to
    outlive the first."""
    run = VonageClientRun()
    setup = frame_processor_setup(TaskManager())

    await run.client.setup(setup)
    await run.client.setup(setup)
    await run.client.connect()
    await run.client.connect()

    await run.sdk.idle()
    await run.client.cleanup()
    assert not run.sdk.calls_to("disconnect")
    await run.client.cleanup()

    (connect,) = run.sdk.calls_to("connect")
    (disconnect,) = run.sdk.calls_to("disconnect")
    assert disconnect.thread is connect.thread
    # Released with the last holder.
    await wait_until(lambda: not connect.thread.is_alive(), "the thread to end")


#
# Transport
#


@pytest.mark.asyncio
async def test_transport_input_output_methods():
    call = VonageCall()

    input_transport = call.transport.input()
    output_transport = call.transport.output()

    assert isinstance(input_transport, VonageVideoConnectorInputTransport)
    assert isinstance(output_transport, VonageVideoConnectorOutputTransport)
    assert call.transport.input() is input_transport
    assert call.transport.output() is output_transport


@pytest.mark.asyncio
@pytest.mark.parametrize("side", ["input", "output"])
async def test_transport_connects_in_setup_and_disconnects_in_cleanup(side):
    call = VonageCall(audio_in_enabled=side == "input", audio_out_enabled=side == "output")
    processor = call.transport.input() if side == "input" else call.transport.output()

    await processor.setup(frame_processor_setup(TaskManager()))
    assert len(call.sdk.calls_to("connect")) == 1
    await call.sdk.idle()
    await processor.cleanup()

    assert len(call.sdk.calls_to("disconnect")) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("side", ["input", "output"])
@pytest.mark.parametrize(
    "in_rate, out_rate, expected",
    [(None, None, (22050, 44100)), (48000, 16000, (48000, 16000))],
    ids=["from_setup", "from_params"],
)
async def test_transport_audio_sample_rates(side, in_rate, out_rate, expected):
    call = VonageCall(
        audio_in_enabled=side == "input",
        audio_out_enabled=side == "output",
        audio_in_sample_rate=in_rate,
        audio_out_sample_rate=out_rate,
    )
    processor = call.transport.input() if side == "input" else call.transport.output()

    await processor.setup(
        frame_processor_setup(
            TaskManager(), audio_in_sample_rate=22050, audio_out_sample_rate=44100
        )
    )
    await call.sdk.idle()
    await processor.cleanup()

    (connect,) = call.sdk.calls_to("connect")
    av = connect.kwargs["session_settings"].av
    assert (av.audio_subscribers_mix.sample_rate, av.audio_publisher.sample_rate) == expected


@pytest.mark.asyncio
async def test_transport_joins_on_start_and_leaves_on_end():
    call = VonageCall(
        audio_in_enabled=True,
        audio_out_enabled=True,
        session_enable_migration=True,
        publisher_name="test-publisher",
        publisher_enable_opus_dtx=True,
    )
    call.record("on_joined", "on_left")

    async with call.running():
        await wait_until(lambda: call.recorded("on_joined"), "on_joined")
        await wait_until(lambda: call.sdk.calls_to("publish"), "the publish")
        await wait_until(lambda: call.upstream.of_type(OutputTransportReadyFrame), "ready")
        await call.end()
        await wait_until(lambda: call.recorded("on_left"), "on_left")

    # The input and the output share one connection.
    assert len(call.sdk.calls_to("connect")) == 1
    assert len(call.sdk.calls_to("disconnect")) == 1
    assert call.recorded("on_joined") == [({"sessionId": SESSION_ID},)]
    assert call.recorded("on_left") == [({"sessionId": SESSION_ID},)]
    (connect,) = call.sdk.calls_to("connect")
    assert connect.kwargs["session_settings"].enable_migration is True
    (publish,) = call.sdk.calls_to("publish")
    assert publish.args[0].name == "test-publisher"
    assert publish.args[0].audio_settings.enable_opus_dtx is True


class LeaveGate(FrameProcessor):
    """Notes whether the input has left the session by the time its stop frame passes.

    The input pushes EndFrame on before it stops, so the gate holds EndFrame
    until the connector is told to disconnect; CancelFrame comes after.
    """

    def __init__(self):
        super().__init__()
        self.sdk: FakeVonageVideoClient | None = None
        self.left: bool | None = None

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        sdk = self.sdk
        assert sdk
        if isinstance(frame, EndFrame):
            try:
                await wait_until(lambda: sdk.calls_to("disconnect"), "the disconnect")
                self.left = True
            except AssertionError:
                self.left = False
        elif isinstance(frame, CancelFrame):
            self.left = bool(sdk.calls_to("disconnect"))
        await self.push_frame(frame, direction)


@pytest.mark.asyncio
@pytest.mark.parametrize("stop", ["end", "cancel"])
async def test_transport_input_disconnects_when_the_pipeline_stops(stop):
    # Cleaning up disconnects too, so the gate tells the input's stop apart.
    gate = LeaveGate()
    call = VonageCall(audio_in_enabled=True, processors=[gate])
    gate.sdk = call.sdk

    async with call.running():
        if stop == "end":
            await call.end()
        else:
            await call.worker.cancel()

    assert len(call.sdk.calls_to("disconnect")) == 1
    assert gate.left is True


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "source, frame_type",
    [
        (AudioInFrameSource.MIXED, InputAudioRawFrame),
        (AudioInFrameSource.INDIVIDUAL, UserAudioRawFrame),
    ],
)
async def test_transport_input_pushes_audio(source, frame_type):
    call = VonageCall(audio_in_enabled=True, audio_in_frame_source=source)
    audio = audio_data([100, 200, 300, 400])

    async with call.running():
        await wait_until(lambda: call.sdk.calls_to("connect"), "the connect")
        if source == AudioInFrameSource.MIXED:
            await call.sdk.fire("on_audio_data_cb", audio)
        else:
            await call.sdk.fire("on_stream_received_cb", participant_stream("s1"))
            await wait_until(lambda: call.sdk.calls_to("subscribe"), "the subscribe")
            await call.sdk.fire("on_audio_data_cb", audio, stream_id="s1")
        await wait_until(lambda: call.downstream.of_type(InputAudioRawFrame), "the audio")

    (frame,) = call.downstream.of_type(InputAudioRawFrame)
    assert type(frame) is frame_type
    assert frame.audio == audio.sample_buffer.tobytes()
    assert frame.sample_rate == 16000


@pytest.mark.asyncio
async def test_transport_input_pushes_video():
    call = VonageCall(video_in_enabled=True, video_in_auto_subscribe=True)

    async with call.running():
        await wait_until(lambda: call.sdk.calls_to("connect"), "the connect")
        await call.sdk.fire("on_stream_received_cb", participant_stream("s1"))
        await wait_until(lambda: call.sdk.calls_to("subscribe"), "the subscribe")
        await call.sdk.fire("on_render_frame_cb", bgr_frame(), stream_id="s1")
        await wait_until(lambda: call.downstream.of_type(UserImageRawFrame), "the video")

    (frame,) = call.downstream.of_type(UserImageRawFrame)
    assert frame.user_id == "s1"
    assert frame.format == "RGB"
    assert first_pixel(frame.image, 4, 4) == (100, 150, 200)


@pytest.mark.asyncio
async def test_transport_input_pushes_captions():
    call = VonageCall(captions_in_enabled=True, captions_in_auto_subscribe=True)

    async with call.running():
        await wait_until(lambda: call.sdk.calls_to("connect"), "the connect")
        await call.sdk.fire("on_stream_received_cb", participant_stream("s1"))
        await wait_until(lambda: call.sdk.calls_to("subscribe"), "the subscribe")
        await call.sdk.fire("on_caption_text_cb", CaptionsData("hel", False), stream_id="s1")
        await call.sdk.fire("on_caption_text_cb", CaptionsData("hello", True), stream_id="s1")
        await wait_until(lambda: call.downstream.of_type(TranscriptionFrame), "the caption")

    (subscribe,) = call.sdk.calls_to("subscribe")
    assert subscribe.kwargs["settings"].subscribe_to_captions is True
    (interim,) = call.downstream.of_type(InterimTranscriptionFrame)
    assert (interim.text, interim.user_id) == ("hel", "s1")
    (final,) = call.downstream.of_type(TranscriptionFrame)
    assert (final.text, final.user_id) == ("hello", "s1")


@pytest.mark.asyncio
async def test_transport_output_writes_audio():
    call = VonageCall(audio_out_enabled=True)
    # One 40 ms chunk at the pipeline's 24 kHz output rate.
    audio = np.arange(960, dtype=np.int16).tobytes()
    frame = OutputAudioRawFrame(audio=audio, sample_rate=24000, num_channels=1)

    async with call.running():
        await call.send(frame)
        await wait_until(lambda: call.sdk.calls_to("add_audio"), "the audio")

    data = call.sdk.calls_to("add_audio")[0].args[0]
    assert data.sample_buffer.tobytes() == audio
    assert data.sample_rate == 24000
    assert data.number_of_channels == 1
    assert data.number_of_frames == 960


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "color_format, size, written",
    [("RGB", (640, 480), True), ("RGB", (320, 240), False), ("YCbCr", (640, 480), False)],
    ids=["matching", "wrong_size", "wrong_format"],
)
async def test_transport_output_writes_video(color_format, size, written):
    call = VonageCall(
        video_out_enabled=True,
        video_out_width=640,
        video_out_height=480,
        video_out_color_format=color_format,
    )
    frame = OutputImageRawFrame(image=rgb_image(*size), size=size, format="RGB")

    async with call.running():
        assert await call.output.write_frame(frame) is written

    added = call.sdk.calls_to("add_video")
    assert len(added) == (1 if written else 0)


@pytest.mark.asyncio
@pytest.mark.parametrize("stop", ["end", "cancel"])
async def test_transport_output_writes_nothing_once_stopped(stop):
    call = VonageCall(video_out_enabled=True, video_out_color_format="RGB")
    frame = OutputImageRawFrame(image=rgb_image(1024, 768), size=(1024, 768), format="RGB")

    async with call.running():
        if stop == "end":
            await call.end()
        else:
            await call.worker.cancel()

    assert await call.output.write_frame(frame) is False
    assert not call.sdk.calls_to("add_video")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "params, frame, cleared",
    [
        ({"audio_out_enabled": True}, InterruptionFrame(), True),
        (
            {"audio_out_enabled": True, "clear_buffers_on_interruption": True},
            InterruptionFrame(),
            True,
        ),
        (
            {"audio_out_enabled": True, "clear_buffers_on_interruption": False},
            InterruptionFrame(),
            False,
        ),
        # The output isn't connected when it has nothing to send.
        ({"audio_in_enabled": True}, InterruptionFrame(), False),
        ({"audio_out_enabled": True}, OutputAudioRawFrame(b"\x00\x01" * 960, 24000, 1), False),
    ],
    ids=["default", "enabled", "disabled", "not_connected", "not_an_interruption"],
)
async def test_transport_interruption_clears_media_buffers(params, frame, cleared):
    call = VonageCall(**params)

    async with call.running():
        await call.send(frame)
        cleared_calls = len(call.sdk.calls_to("clear_media_buffers"))

    assert cleared_calls == (1 if cleared else 0)


@pytest.mark.asyncio
async def test_transport_participant_and_client_events():
    call = VonageCall(audio_in_enabled=True, audio_in_auto_subscribe=False)
    call.record(
        "on_first_participant_joined",
        "on_participant_joined",
        "on_participant_left",
        "on_client_connected",
        "on_client_disconnected",
    )
    first = participant_stream("stream-1", data="data-1")
    second = participant_stream("stream-2", data="data-2")

    def client(stream_id: str, data: str) -> dict:
        return {"sessionId": SESSION_ID, "streamId": stream_id, "connectionData": data}

    def subscriber(stream_id: str, data: str) -> dict:
        return {"subscriberId": stream_id, "streamId": stream_id, "connectionData": data}

    async with call.running():
        await wait_until(lambda: call.sdk.calls_to("connect"), "the connect")
        await call.sdk.fire("on_stream_received_cb", first)
        await call.sdk.fire("on_stream_received_cb", second)
        await wait_until(lambda: len(call.recorded("on_participant_joined")) == 2, "the joins")

        await call.transport.subscribe_to_stream("stream-1", SubscribeSettings())
        await wait_until(lambda: call.recorded("on_client_connected"), "on_client_connected")
        await wait_until(lambda: call.downstream.of_type(ClientConnectedFrame), "the frame")
        await call.sdk.fire("on_disconnected_cb", stream_id="stream-1")
        await wait_until(lambda: call.recorded("on_client_disconnected"), "the leave")

        await call.sdk.fire("on_stream_dropped_cb", first)
        await wait_until(lambda: call.recorded("on_participant_left"), "on_participant_left")

    assert call.recorded("on_first_participant_joined") == [(client("stream-1", "data-1"),)]
    assert call.recorded("on_participant_joined") == [
        (client("stream-1", "data-1"),),
        (client("stream-2", "data-2"),),
    ]
    assert call.recorded("on_client_connected") == [(subscriber("stream-1", "data-1"),)]
    assert call.recorded("on_client_disconnected") == [(subscriber("stream-1", "data-1"),)]
    assert call.recorded("on_participant_left") == [(client("stream-1", "data-1"),)]
    assert len(call.downstream.of_type(ClientConnectedFrame)) == 1
    assert call.transport.get_client_id(call.recorded("on_client_connected")[0][0]) == "stream-1"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "callback, args, description",
    [
        ("on_error_cb", ("test error", 500), "test error"),
        ("on_disconnected_cb", (), "unexpected disconnection"),
    ],
)
@pytest.mark.parametrize("side", ["input", "output"])
async def test_transport_session_error_is_reported(callback, args, description, side):
    call = VonageCall(audio_in_enabled=side == "input", audio_out_enabled=side == "output")
    call.record("on_error")

    async with call.running():
        await wait_until(lambda: call.sdk.calls_to("connect"), "the connect")
        await call.sdk.fire(callback, *args)
        await wait_until(lambda: call.recorded("on_error") and call.errors(), "the error")

    assert call.recorded("on_error") == [(description,)]
    assert call.errors() == ["Vonage video connector error"]


class TestAudioNormalization:
    """Test cases for audio normalization functions."""

    def setup_method(self) -> None:
        """Set up test fixtures."""
        self.AudioProps = AudioProps
        self.process_audio_channels = process_audio_channels
        self.process_audio = process_audio
        self.check_audio_data = check_audio_data

    def test_audio_props_creation(self) -> None:
        """Test AudioProps dataclass creation."""
        props = self.AudioProps(sample_rate=48000, is_stereo=True)
        assert props.sample_rate == 48000
        assert props.is_stereo is True

        props_mono = self.AudioProps(sample_rate=16000, is_stereo=False)
        assert props_mono.sample_rate == 16000
        assert props_mono.is_stereo is False

    def test_process_audio_channels_mono_to_stereo(self) -> None:
        """Test converting mono audio to stereo."""
        # Create mono audio (4 samples)
        mono_audio = np.array([100, 200, 300, 400], dtype=np.int16)

        current = self.AudioProps(sample_rate=48000, is_stereo=False)
        target = self.AudioProps(sample_rate=48000, is_stereo=True)

        result = self.process_audio_channels(mono_audio, current, target)

        # Should duplicate each sample
        expected = np.array([100, 100, 200, 200, 300, 300, 400, 400], dtype=np.int16)
        np.testing.assert_array_equal(result, expected)

    def test_process_audio_channels_stereo_to_mono(self) -> None:
        """Test converting stereo audio to mono."""
        # Create stereo audio (2 frames, 4 samples total)
        stereo_audio = np.array([100, 200, 300, 400], dtype=np.int16)

        current = self.AudioProps(sample_rate=48000, is_stereo=True)
        target = self.AudioProps(sample_rate=48000, is_stereo=False)

        result = self.process_audio_channels(stereo_audio, current, target)

        # Should average each stereo pair: (100+200)/2=150, (300+400)/2=350
        expected = np.array([150, 350], dtype=np.int16)
        np.testing.assert_array_equal(result, expected)

    def test_process_audio_channels_same_format(self) -> None:
        """Test when source and target have the same channel format."""
        audio = np.array([100, 200, 300, 400], dtype=np.int16)

        # Test mono to mono
        current = self.AudioProps(sample_rate=48000, is_stereo=False)
        target = self.AudioProps(sample_rate=48000, is_stereo=False)
        result = self.process_audio_channels(audio, current, target)
        np.testing.assert_array_equal(result, audio)

        # Test stereo to stereo
        current = self.AudioProps(sample_rate=48000, is_stereo=True)
        target = self.AudioProps(sample_rate=48000, is_stereo=True)
        result = self.process_audio_channels(audio, current, target)
        np.testing.assert_array_equal(result, audio)

    @pytest.mark.asyncio
    @patch("pipecat.transports.vonage.client.create_stream_resampler")
    async def test_process_audio_same_sample_rate(self, mock_resampler: MagicMock) -> None:
        """Test process_audio when sample rates are the same."""
        mock_resampler_instance = Mock()
        mock_resampler.return_value = mock_resampler_instance

        audio = np.array([100, 200, 300, 400], dtype=np.int16)
        current = self.AudioProps(sample_rate=48000, is_stereo=False)
        target = self.AudioProps(sample_rate=48000, is_stereo=True)

        result = await self.process_audio(mock_resampler_instance, audio, current, target)

        # Should only do channel conversion, no resampling
        expected = np.array([100, 100, 200, 200, 300, 300, 400, 400], dtype=np.int16)
        np.testing.assert_array_equal(result, expected)

        # Resampler should not be called
        mock_resampler_instance.resample.assert_not_called()

    @pytest.mark.asyncio
    @patch("pipecat.transports.vonage.client.create_stream_resampler")
    async def test_process_audio_different_sample_rate_mono(
        self, mock_resampler: MagicMock
    ) -> None:
        """Test process_audio with different sample rates (mono)."""
        mock_resampler_instance = Mock()
        mock_resampler_instance.resample = AsyncMock(
            return_value=b"\x64\x00\xc8\x00"
        )  # 100, 200 in bytes
        mock_resampler.return_value = mock_resampler_instance

        audio = np.array([150, 250, 350, 450], dtype=np.int16)
        current = self.AudioProps(sample_rate=48000, is_stereo=False)
        target = self.AudioProps(sample_rate=16000, is_stereo=False)

        result = await self.process_audio(mock_resampler_instance, audio, current, target)

        # Should resample the audio
        expected = np.array([100, 200], dtype=np.int16)
        np.testing.assert_array_equal(result, expected)

        # Resampler should be called with correct parameters
        mock_resampler_instance.resample.assert_called_once_with(audio.tobytes(), 48000, 16000)

    @pytest.mark.asyncio
    @patch("pipecat.transports.vonage.client.create_stream_resampler")
    async def test_process_audio_different_sample_rate_stereo_to_mono(
        self, mock_resampler: MagicMock
    ) -> None:
        """Test process_audio with different sample rates and channel conversion."""
        mock_resampler_instance = Mock()
        # Return resampled mono data
        mock_resampler_instance.resample = AsyncMock(
            return_value=b"\x64\x00\xc8\x00"
        )  # 100, 200 in bytes
        mock_resampler.return_value = mock_resampler_instance

        # Stereo audio: 2 frames with left/right channels
        audio = np.array([100, 200, 300, 400], dtype=np.int16)  # L1=100, R1=200, L2=300, R2=400
        current = self.AudioProps(sample_rate=48000, is_stereo=True)
        target = self.AudioProps(sample_rate=16000, is_stereo=False)

        result = await self.process_audio(mock_resampler_instance, audio, current, target)

        # Should convert to mono first, then resample
        expected = np.array([100, 200], dtype=np.int16)
        np.testing.assert_array_equal(result, expected)

        # Resampler should be called with mono audio
        expected_mono = np.array([150, 350], dtype=np.int16)  # (100+200)/2, (300+400)/2
        mock_resampler_instance.resample.assert_called_once_with(
            expected_mono.tobytes(), 48000, 16000
        )

    @pytest.mark.asyncio
    @patch("pipecat.transports.vonage.client.create_stream_resampler")
    async def test_process_audio_different_sample_rate_mono_to_stereo(
        self, mock_resampler: MagicMock
    ) -> None:
        """Test process_audio with different sample rates converting mono to stereo."""
        mock_resampler_instance = Mock()
        # Return resampled mono data
        mock_resampler_instance.resample = AsyncMock(
            return_value=b"\x64\x00\xc8\x00"
        )  # 100, 200 in bytes
        mock_resampler.return_value = mock_resampler_instance

        audio = np.array([150, 250], dtype=np.int16)
        current = self.AudioProps(sample_rate=48000, is_stereo=False)
        target = self.AudioProps(sample_rate=16000, is_stereo=True)

        result = await self.process_audio(mock_resampler_instance, audio, current, target)

        # Should resample first (mono), then convert to stereo
        expected = np.array([100, 100, 200, 200], dtype=np.int16)
        np.testing.assert_array_equal(result, expected)

        # Resampler should be called with mono audio
        mock_resampler_instance.resample.assert_called_once_with(audio.tobytes(), 48000, 16000)

    def test_check_audio_data_valid_mono_bytes(self) -> None:
        """Test check_audio_data with valid mono audio as bytes."""
        # 4 frames of mono 16-bit audio (8 bytes total)
        buffer = b"\x00\x01\x02\x03\x04\x05\x06\x07"

        # Should not raise any exception
        self.check_audio_data(buffer, 4, 1)

    def test_check_audio_data_valid_stereo_bytes(self) -> None:
        """Test check_audio_data with valid stereo audio as bytes."""
        # 2 frames of stereo 16-bit audio (8 bytes total)
        buffer = b"\x00\x01\x02\x03\x04\x05\x06\x07"

        # Should not raise any exception
        self.check_audio_data(buffer, 2, 2)

    def test_check_audio_data_valid_memoryview(self) -> None:
        """Test check_audio_data with valid audio as memoryview."""
        # Create int16 memoryview (2 bytes per sample)
        array = np.array([100, 200, 300, 400], dtype=np.int16)
        buffer = memoryview(array)

        # Should not raise any exception
        self.check_audio_data(buffer, 4, 1)  # 4 mono frames
        self.check_audio_data(buffer, 2, 2)  # 2 stereo frames

    def test_check_audio_data_invalid_channels(self) -> None:
        """Test check_audio_data with invalid number of channels."""
        buffer = b"\x00\x01\x02\x03"

        # Should raise ValueError for invalid channel counts
        with pytest.raises(ValueError) as exc_info:
            self.check_audio_data(buffer, 2, 3)  # 3 channels not supported
        assert "mono or stereo" in str(exc_info.value)

        with pytest.raises(ValueError) as exc_info:
            self.check_audio_data(buffer, 2, 0)  # 0 channels not supported
        assert "mono or stereo" in str(exc_info.value)

    def test_check_audio_data_invalid_bit_depth_bytes(self) -> None:
        """Test check_audio_data with invalid bit depth using bytes."""
        # 2 frames of mono audio with 1 byte per sample (8-bit)
        buffer = b"\x00\x01"

        with pytest.raises(ValueError) as exc_info:
            self.check_audio_data(buffer, 2, 1)
        assert "16 bit PCM" in str(exc_info.value)
        assert "got 8 bit" in str(exc_info.value)

    def test_check_audio_data_invalid_bit_depth_memoryview(self) -> None:
        """Test check_audio_data with invalid bit depth using memoryview."""
        # Create uint8 memoryview (1 byte per sample)
        array = np.array([100, 200], dtype=np.uint8)
        buffer = memoryview(array)

        with pytest.raises(ValueError) as exc_info:
            self.check_audio_data(buffer, 2, 1)
        assert "16 bit PCM" in str(exc_info.value)
        assert "got 8 bit" in str(exc_info.value)

    def test_check_audio_data_buffer_size_mismatch(self) -> None:
        """Test check_audio_data with buffer size that doesn't match expected size."""
        # 3 bytes total, but expecting 2 frames of mono 16-bit (should be 4 bytes)
        buffer = b"\x00\x01\x02"

        with pytest.raises(ValueError) as exc_info:
            self.check_audio_data(buffer, 2, 1)
        # Should detect that 3 bytes / (2 frames * 1 channel) = 1.5 bytes per sample
        # which gets truncated to 1 byte per sample = 8 bit
        assert "16 bit PCM" in str(exc_info.value)


class TestColorspaceConversion:
    """Test cases for image colorspace conversion functions."""

    def test_same_format_no_conversion(self) -> None:
        """Test that conversion with same source and target format returns original image."""
        width, height = 4, 4
        image_data = np.random.randint(0, 256, width * height * 3, dtype=np.uint8).tobytes()

        # Test all formats with themselves
        for fmt in ImageFormat:
            result = image_colorspace_conversion(image_data, (width, height), fmt, fmt)
            assert result == image_data

    def test_rgb_to_bgr_conversion(self) -> None:
        """Test RGB to BGR conversion."""
        width, height = 2, 2
        # Create a simple RGB image with distinct colors
        rgb_image = np.array(
            [
                [[255, 0, 0], [0, 255, 0]],  # Red, Green
                [[0, 0, 255], [255, 255, 0]],  # Blue, Yellow
            ],
            dtype=np.uint8,
        )

        result = image_colorspace_conversion(
            rgb_image.tobytes(),
            (width, height),
            ImageFormat.RGB,
            ImageFormat.BGR,
        )

        # Expected BGR: R and B channels swapped
        expected = np.array(
            [
                [[0, 0, 255], [0, 255, 0]],  # Blue, Green (unchanged)
                [[255, 0, 0], [0, 255, 255]],  # Red, Cyan
            ],
            dtype=np.uint8,
        )

        assert result is not None
        result_array = np.frombuffer(result, dtype=np.uint8).reshape(height, width, 3)
        np.testing.assert_array_equal(result_array, expected)

    def test_bgr_to_rgb_conversion(self) -> None:
        """Test BGR to RGB conversion (should be same as RGB to BGR)."""
        width, height = 2, 2
        bgr_image = np.array(
            [
                [[255, 0, 0], [0, 255, 0]],
                [[0, 0, 255], [255, 255, 0]],
            ],
            dtype=np.uint8,
        )

        result = image_colorspace_conversion(
            bgr_image.tobytes(),
            (width, height),
            ImageFormat.BGR,
            ImageFormat.RGB,
        )

        # R and B channels should be swapped
        expected = np.array(
            [
                [[0, 0, 255], [0, 255, 0]],
                [[255, 0, 0], [0, 255, 255]],
            ],
            dtype=np.uint8,
        )

        assert result is not None
        result_array = np.frombuffer(result, dtype=np.uint8).reshape(height, width, 3)
        np.testing.assert_array_equal(result_array, expected)

    def test_rgba_to_bgra_conversion(self) -> None:
        """Test RGBA to BGRA conversion."""
        width, height = 2, 2
        rgba_image = np.array(
            [
                [[255, 0, 0, 255], [0, 255, 0, 200]],  # Red opaque, Green semi-transparent
                [[0, 0, 255, 150], [255, 255, 0, 100]],  # Blue, Yellow
            ],
            dtype=np.uint8,
        )

        result = image_colorspace_conversion(
            rgba_image.tobytes(),
            (width, height),
            ImageFormat.RGBA,
            ImageFormat.BGRA,
        )

        # Expected: R and B swapped, alpha unchanged
        expected = np.array(
            [
                [[0, 0, 255, 255], [0, 255, 0, 200]],
                [[255, 0, 0, 150], [0, 255, 255, 100]],
            ],
            dtype=np.uint8,
        )

        assert result is not None
        result_array = np.frombuffer(result, dtype=np.uint8).reshape(height, width, 4)
        np.testing.assert_array_equal(result_array, expected)

    def test_bgra_to_rgba_conversion(self) -> None:
        """Test BGRA to RGBA conversion."""
        width, height = 2, 2
        bgra_image = np.array(
            [
                [[255, 0, 0, 255], [0, 255, 0, 200]],
                [[0, 0, 255, 150], [255, 255, 0, 100]],
            ],
            dtype=np.uint8,
        )

        result = image_colorspace_conversion(
            bgra_image.tobytes(),
            (width, height),
            ImageFormat.BGRA,
            ImageFormat.RGBA,
        )

        expected = np.array(
            [
                [[0, 0, 255, 255], [0, 255, 0, 200]],
                [[255, 0, 0, 150], [0, 255, 255, 100]],
            ],
            dtype=np.uint8,
        )

        assert result is not None
        result_array = np.frombuffer(result, dtype=np.uint8).reshape(height, width, 4)
        np.testing.assert_array_equal(result_array, expected)

    def test_planar_yuv420_to_packed_yuv444_conversion(self) -> None:
        """Test planar YUV420 to packed YUV444 conversion."""
        width, height = 4, 4

        # Create YUV420 planar data
        # Y plane: 4x4 = 16 bytes
        y_plane = np.array(
            [100, 110, 120, 130, 140, 150, 160, 170, 180, 190, 200, 210, 220, 230, 240, 250],
            dtype=np.uint8,
        )

        # U plane: 2x2 = 4 bytes (subsampled)
        u_plane = np.array([50, 60, 70, 80], dtype=np.uint8)

        # V plane: 2x2 = 4 bytes (subsampled)
        v_plane = np.array([90, 100, 110, 120], dtype=np.uint8)

        yuv420_data = np.concatenate([y_plane, u_plane, v_plane])

        result = image_colorspace_conversion(
            yuv420_data.tobytes(),
            (width, height),
            ImageFormat.PLANAR_YUV420,
            ImageFormat.PACKED_YUV444,
        )

        assert result is not None
        result_array = np.frombuffer(result, dtype=np.uint8).reshape(height, width, 3)

        # Check that Y plane values are preserved
        assert result_array[0, 0, 0] == 100
        assert result_array[0, 1, 0] == 110
        assert result_array[3, 3, 0] == 250

        # Check that U and V planes are upsampled (each 2x2 block should have same U/V values)
        # Top-left 2x2 block should have U=50, V=90
        assert result_array[0, 0, 1] == 50
        assert result_array[0, 0, 2] == 90
        assert result_array[0, 1, 1] == 50
        assert result_array[0, 1, 2] == 90
        assert result_array[1, 0, 1] == 50
        assert result_array[1, 0, 2] == 90
        assert result_array[1, 1, 1] == 50
        assert result_array[1, 1, 2] == 90

        # Top-right 2x2 block should have U=60, V=100
        assert result_array[0, 2, 1] == 60
        assert result_array[0, 2, 2] == 100

    def test_packed_yuv444_to_planar_yuv420_conversion(self) -> None:
        """Test packed YUV444 to planar YUV420 conversion."""
        width, height = 4, 4

        # Create packed YUV444 data (interleaved YUVYUVYUV...)
        # Each pixel has Y, U, V values
        packed_yuv444 = np.zeros((height, width, 3), dtype=np.uint8)

        # Set Y values
        packed_yuv444[:, :, 0] = np.arange(100, 100 + width * height, dtype=np.uint8).reshape(
            height, width
        )

        # Set U values (will be downsampled)
        packed_yuv444[0:2, 0:2, 1] = 50  # Top-left block
        packed_yuv444[0:2, 2:4, 1] = 60  # Top-right block
        packed_yuv444[2:4, 0:2, 1] = 70  # Bottom-left block
        packed_yuv444[2:4, 2:4, 1] = 80  # Bottom-right block

        # Set V values (will be downsampled)
        packed_yuv444[0:2, 0:2, 2] = 90
        packed_yuv444[0:2, 2:4, 2] = 100
        packed_yuv444[2:4, 0:2, 2] = 110
        packed_yuv444[2:4, 2:4, 2] = 120

        result = image_colorspace_conversion(
            packed_yuv444.tobytes(),
            (width, height),
            ImageFormat.PACKED_YUV444,
            ImageFormat.PLANAR_YUV420,
        )

        assert result is not None

        # Parse the planar YUV420 result
        y_plane_size = width * height
        uv_plane_size = (width // 2) * (height // 2)

        result_array = np.frombuffer(result, dtype=np.uint8)
        y_result = result_array[:y_plane_size]
        u_result = result_array[y_plane_size : y_plane_size + uv_plane_size]
        v_result = result_array[y_plane_size + uv_plane_size :]

        # Check Y plane is preserved
        expected_y = np.arange(100, 100 + width * height, dtype=np.uint8)
        np.testing.assert_array_equal(y_result, expected_y)

        # Check U plane is downsampled (should be 2x2)
        expected_u = np.array([50, 60, 70, 80], dtype=np.uint8)
        np.testing.assert_array_equal(u_result, expected_u)

        # Check V plane is downsampled
        expected_v = np.array([90, 100, 110, 120], dtype=np.uint8)
        np.testing.assert_array_equal(v_result, expected_v)

    def test_unsupported_conversion_returns_none(self) -> None:
        """Test that unsupported conversions return None."""
        width, height = 4, 4
        image_data = np.random.randint(0, 256, width * height * 3, dtype=np.uint8).tobytes()

        # Test some unsupported conversions
        result = image_colorspace_conversion(
            image_data,
            (width, height),
            ImageFormat.RGB,
            ImageFormat.PLANAR_YUV420,
        )
        assert result is None

        result = image_colorspace_conversion(
            image_data,
            (width, height),
            ImageFormat.RGBA,
            ImageFormat.RGB,
        )
        assert result is None

        result = image_colorspace_conversion(
            image_data,
            (width, height),
            ImageFormat.PLANAR_YUV420,
            ImageFormat.BGR,
        )
        assert result is None

    def test_conversion_with_different_sizes(self) -> None:
        """Test conversions work with different image sizes."""
        test_sizes = [(2, 2), (4, 4), (8, 8), (16, 16)]

        for width, height in test_sizes:
            # Test RGB to BGR
            rgb_image = np.random.randint(0, 256, (height, width, 3), dtype=np.uint8)
            result = image_colorspace_conversion(
                rgb_image.tobytes(),
                (width, height),
                ImageFormat.RGB,
                ImageFormat.BGR,
            )
            assert result is not None
            assert len(result) == width * height * 3

    def test_yuv420_to_yuv444_roundtrip_preserves_y_plane(self) -> None:
        """Test that Y plane is preserved in YUV420 -> YUV444 -> YUV420 conversion."""
        width, height = 4, 4

        # Create original YUV420 data
        y_plane_orig = np.arange(0, width * height, dtype=np.uint8)
        u_plane_orig = np.array([50, 60, 70, 80], dtype=np.uint8)
        v_plane_orig = np.array([90, 100, 110, 120], dtype=np.uint8)
        yuv420_orig = np.concatenate([y_plane_orig, u_plane_orig, v_plane_orig])

        # Convert to YUV444
        yuv444 = image_colorspace_conversion(
            yuv420_orig.tobytes(),
            (width, height),
            ImageFormat.PLANAR_YUV420,
            ImageFormat.PACKED_YUV444,
        )
        assert yuv444 is not None

        # Convert back to YUV420
        yuv420_result = image_colorspace_conversion(
            yuv444,
            (width, height),
            ImageFormat.PACKED_YUV444,
            ImageFormat.PLANAR_YUV420,
        )
        assert yuv420_result is not None

        # Extract Y plane from result
        result_array = np.frombuffer(yuv420_result, dtype=np.uint8)
        y_plane_result = result_array[: width * height]

        # Y plane should be identical after roundtrip
        np.testing.assert_array_equal(y_plane_result, y_plane_orig)

    def test_rgb_bgr_roundtrip(self) -> None:
        """Test that RGB -> BGR -> RGB conversion preserves data."""
        width, height = 4, 4
        rgb_orig = np.random.randint(0, 256, (height, width, 3), dtype=np.uint8)

        # Convert to BGR
        bgr = image_colorspace_conversion(
            rgb_orig.tobytes(),
            (width, height),
            ImageFormat.RGB,
            ImageFormat.BGR,
        )
        assert bgr is not None

        # Convert back to RGB
        rgb_result = image_colorspace_conversion(
            bgr,
            (width, height),
            ImageFormat.BGR,
            ImageFormat.RGB,
        )
        assert rgb_result is not None

        result_array = np.frombuffer(rgb_result, dtype=np.uint8).reshape(height, width, 3)
        np.testing.assert_array_equal(result_array, rgb_orig)

    def test_rgba_bgra_roundtrip(self) -> None:
        """Test that RGBA -> BGRA -> RGBA conversion preserves data."""
        width, height = 4, 4
        rgba_orig = np.random.randint(0, 256, (height, width, 4), dtype=np.uint8)

        # Convert to BGRA
        bgra = image_colorspace_conversion(
            rgba_orig.tobytes(),
            (width, height),
            ImageFormat.RGBA,
            ImageFormat.BGRA,
        )
        assert bgra is not None

        # Convert back to RGBA
        rgba_result = image_colorspace_conversion(
            bgra,
            (width, height),
            ImageFormat.BGRA,
            ImageFormat.RGBA,
        )
        assert rgba_result is not None

        result_array = np.frombuffer(rgba_result, dtype=np.uint8).reshape(height, width, 4)
        np.testing.assert_array_equal(result_array, rgba_orig)
