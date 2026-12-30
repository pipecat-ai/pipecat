#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for the SIP transport's video plane."""

import importlib.util
import sys
from unittest.mock import patch

import numpy as np
import pytest
import pytest_asyncio

# The ``sip`` extra is optional; skip the whole module when baresip-python
# isn't installed, matching CI environments that don't pull it.
pytest.importorskip("baresip")

from baresip import VideoFrame  # noqa: E402

from pipecat.frames.frames import InputImageRawFrame, OutputImageRawFrame  # noqa: E402
from pipecat.transports.sip.transport import SIPParams, SIPTransport  # noqa: E402
from tests.sip_transport_helpers import FakeBaresip, SIPCall, wait_until  # noqa: E402

# A transport with video enabled needs OpenCV, which the ``sip`` extra installs;
# tests that create one skip when it isn't installed.
requires_cv2 = pytest.mark.skipif(
    importlib.util.find_spec("cv2") is None, reason="requires OpenCV (cv2)"
)

WIDTH, HEIGHT = 64, 48

VIDEO_PARAMS = dict(
    video_in_enabled=True,
    video_out_enabled=True,
    video_out_width=WIDTH,
    video_out_height=HEIGHT,
)


@pytest_asyncio.fixture
async def baresip(monkeypatch):
    fake = FakeBaresip(monkeypatch)
    yield fake
    await fake.close()


def gradient_rgb() -> np.ndarray:
    rgb = np.zeros((HEIGHT, WIDTH, 3), np.uint8)
    rgb[:, :, 0] = np.linspace(0, 255, WIDTH, dtype=np.uint8)
    rgb[:, :, 1] = np.linspace(255, 0, HEIGHT, dtype=np.uint8)[:, None]
    rgb[:, :, 2] = 128
    return rgb


def image_frame(image: bytes, fmt: str = "RGB") -> OutputImageRawFrame:
    return OutputImageRawFrame(image=image, size=(WIDTH, HEIGHT), format=fmt)


def i420_frame(data: bytes) -> VideoFrame:
    return VideoFrame(data=data, width=WIDTH, height=HEIGHT, timestamp_us=0)


@requires_cv2
@pytest.mark.asyncio
async def test_video_round_trips_through_the_call_as_i420(baresip):
    rgb = gradient_rgb()
    sip = SIPCall(baresip, **VIDEO_PARAMS)

    async with sip.running():
        call = await sip.dial_out()
        await sip.send(image_frame(rgb.tobytes()))
        await wait_until(lambda: call.video.writes, "a video frame to be written")

        # The far end sends back the I420 frame the transport wrote.
        i420 = call.video.writes[0]
        call.video.receive(i420_frame(i420))
        await wait_until(lambda: sip.downstream.of_type(InputImageRawFrame), "a video frame")

    assert len(i420) == WIDTH * HEIGHT * 3 // 2
    (received,) = sip.downstream.of_type(InputImageRawFrame)
    assert received.size == (WIDTH, HEIGHT)
    assert received.format == "RGB"
    back = np.frombuffer(received.image, np.uint8).reshape(HEIGHT, WIDTH, 3)
    max_error = np.abs(back.astype(int) - rgb.astype(int)).max()
    assert max_error <= 8  # 4:2:0 chroma subsampling loss only


@requires_cv2
@pytest.mark.asyncio
async def test_video_geometry_aligned_from_params_before_connect(baresip):
    connection = baresip.connection()
    SIPTransport(
        connection,
        SIPParams(
            video_out_enabled=True,
            video_out_width=320,
            video_out_height=240,
            video_out_framerate=15,
        ),
    )

    await connection.connect()

    assert baresip.runtime.config.video_size == (320, 240)
    assert baresip.runtime.config.video_fps == 15.0


@requires_cv2
@pytest.mark.asyncio
async def test_video_geometry_mismatch_after_connect_raises(baresip):
    connection = baresip.connection(video_size=(640, 480))
    await connection.connect()

    with pytest.raises(RuntimeError, match="video geometry is fixed"):
        SIPTransport(
            connection,
            SIPParams(video_out_enabled=True, video_out_width=320, video_out_height=240),
        )


@pytest.mark.asyncio
async def test_audio_only_transport_leaves_video_geometry_alone(baresip):
    connection = baresip.connection(video_size=(640, 480))
    SIPTransport(connection, SIPParams(audio_in_enabled=True, audio_out_enabled=True))

    await connection.connect()

    assert baresip.runtime.config.video_size == (640, 480)


@pytest.mark.parametrize("direction", ["video_in_enabled", "video_out_enabled"])
@pytest.mark.asyncio
async def test_video_transport_loads_opencv_when_created(baresip, monkeypatch, direction):
    # None makes ``import cv2`` fail, so creating the transport shows whether it imports it.
    monkeypatch.setitem(sys.modules, "cv2", None)

    with pytest.raises(ImportError, match="cv2"):
        SIPTransport(baresip.connection(), SIPParams(**{direction: True}))


@pytest.mark.asyncio
async def test_audio_only_transport_does_not_load_opencv(baresip, monkeypatch):
    monkeypatch.setitem(sys.modules, "cv2", None)

    SIPTransport(baresip.connection(), SIPParams(audio_in_enabled=True, audio_out_enabled=True))


@requires_cv2
@pytest.mark.asyncio
async def test_write_video_frame_rejects_non_rgb(baresip):
    sip = SIPCall(baresip, **VIDEO_PARAMS)

    with patch("pipecat.transports.sip.transport.logger") as logger:
        async with sip.running():
            call = await sip.dial_out()
            await sip.send(image_frame(bytes(WIDTH * HEIGHT * 4), fmt="RGBA"))
            await wait_until(lambda: logger.warning.called, "the frame to be dropped")

    assert "need RGB" in logger.warning.call_args.args[0]
    assert call.video.writes == []


@requires_cv2
@pytest.mark.asyncio
async def test_write_video_frame_geometry_refusal_is_logged(baresip):
    sip = SIPCall(baresip, **VIDEO_PARAMS)

    with patch("pipecat.transports.sip.transport.logger") as logger:
        async with sip.running():
            call = await sip.dial_out()
            call.video.write_error = ValueError("expected 460800 bytes")
            await sip.send(image_frame(gradient_rgb().tobytes()))
            await wait_until(lambda: logger.warning.called, "the frame to be refused")

    assert "expected 460800 bytes" in logger.warning.call_args.args[0]
    assert sip.errors() == []


@requires_cv2
@pytest.mark.asyncio
async def test_receive_video_pushes_rgb_frames(baresip):
    sip = SIPCall(baresip, **VIDEO_PARAMS)
    # A black I420 frame: zero luma, neutral chroma.
    black = bytes(WIDTH * HEIGHT) + bytes([128]) * (WIDTH * HEIGHT // 2)

    async with sip.running():
        call = await sip.dial_out()
        call.video.receive(i420_frame(black))
        await wait_until(lambda: sip.downstream.of_type(InputImageRawFrame), "a video frame")

    (received,) = sip.downstream.of_type(InputImageRawFrame)
    assert received.size == (WIDTH, HEIGHT)
    assert received.format == "RGB"
    assert len(received.image) == WIDTH * HEIGHT * 3
    assert sip.errors() == []


@requires_cv2
@pytest.mark.asyncio
async def test_receive_video_surfaces_unexpected_errors(baresip):
    sip = SIPCall(baresip, **VIDEO_PARAMS)

    async with sip.running():
        call = await sip.dial_out()
        call.video.read_error = RuntimeError("runtime is dead")
        await wait_until(sip.errors, "the reader error")

    (error,) = sip.errors()
    assert "SIP video reader failed" in error
    assert "runtime is dead" in error


@requires_cv2
@pytest.mark.asyncio
async def test_request_keyframe_reaches_the_call(baresip):
    sip = SIPCall(baresip, **VIDEO_PARAMS)

    async with sip.running():
        await sip.transport.request_keyframe()  # no call: nothing to ask
        call = await sip.dial_out()
        await sip.transport.request_keyframe()

    assert call.video.keyframe_requests == 1
