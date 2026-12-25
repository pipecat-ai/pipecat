#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for the SmallWebRTC transport client.

Covers app-message delivery in `SmallWebRTCClient.send_message` /
`SmallWebRTCConnection.send_app_message`:

1. **Pre-open buffering**: messages sent before the data channel is open
   (including before the peer connection is established) are queued and
   flushed, in order, once the channel opens. A channel created by the
   remote peer arrives from aiortc already open, so the flush must fire on
   channel arrival, not only on the "open" event.

2. **Closing discard**: messages sent while the client is closing are
   discarded.

And the `MediaStreamError` handling in
`SmallWebRTCClient.read_audio_frame` and `read_video_frame`:

1. **Park on dead track**: when the underlying aiortc track is permanently
   raising `MediaStreamError`, the iterator must stop calling `recv()` on it
   so we don't busy-loop a CPU core.

2. **Renegotiation resumes**: after the connection hands the client a fresh
   track (its "connected" event, as after a renegotiation), the iterator must
   pick up frames from the new track. A plain `break` on `MediaStreamError`
   would terminate the iterator and regress this path.
"""

import asyncio
import contextlib
import fractions
import json
import unittest
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import numpy as np
import pytest

# The `webrtc` extra is optional; skip the whole module when it (and its
# transitive `av` dependency) is unavailable, matching the default CI unit
# test environment which does not install extras.
pytest.importorskip("aiortc")
pytest.importorskip("av")

from aiortc.mediastreams import MediaStreamError  # noqa: E402
from av import AudioFrame, VideoFrame  # noqa: E402

from pipecat.frames.frames import (  # noqa: E402
    OutputAudioRawFrame,
    OutputTransportMessageUrgentFrame,
)
from pipecat.transports.base_transport import TransportParams  # noqa: E402
from pipecat.transports.smallwebrtc.connection import (  # noqa: E402
    SIGNALLING_TYPE,
    SmallWebRTCConnection,
    SmallWebRTCTrack,
)
from pipecat.transports.smallwebrtc.transport import (  # noqa: E402
    CAM_VIDEO_SOURCE,
    MIC_AUDIO_SOURCE,
    SCREEN_VIDEO_SOURCE,
    RawAudioTrack,
    SmallWebRTCCallbacks,
    SmallWebRTCClient,
    SmallWebRTCTransport,
)
from pipecat.utils.base_object import BaseObject  # noqa: E402
from tests.frame_processor_helpers import frame_processor_setup  # noqa: E402

WAIT_TIMEOUT_SECS = 5

# How long the client's readers sleep between attempts while they have no track.
READER_IDLE_SLEEP_SECS = 0.01


class FakeDataChannel:
    """Stands in for an aiortc `RTCDataChannel` received from the remote peer."""

    def __init__(self, ready_state="open"):
        self.readyState = ready_state
        self.sent = []
        self.handlers = {}

    def send(self, message):
        self.sent.append(message)

    def on(self, event):
        def register(handler):
            self.handlers[event] = handler
            return handler

        return register

    async def fire(self, event, *args):
        await self.handlers[event](*args)

    @property
    def sent_types(self):
        return [json.loads(m)["type"] for m in self.sent]


class FakeTrack:
    """Stands in for a `SmallWebRTCTrack`: returns ``frame`` from each `recv()`, or raises ``error``."""

    def __init__(self, frame=None, error: Exception | None = None):
        self.frame = frame
        self.error = error
        self.receives = 0

    async def recv(self):
        self.receives += 1
        if self.error:
            raise self.error
        return self.frame

    def is_enabled(self) -> bool:
        return True


class FakeConnection(BaseObject):
    """Stands in for a `SmallWebRTCConnection` that is connected to a peer.

    It hands the client the input tracks it is given and records what the
    client sends it. ``fire()`` emits one of the connection's events.
    """

    pc_id = "fake-pc"

    def __init__(self):
        super().__init__()
        self.tracks: dict[str, Any] = {}
        self.sent_messages: list[Any] = []
        self.audio_output_tracks: list[RawAudioTrack] = []
        self.disconnects = 0
        for event in ("connected", "disconnected", "closed", "app-message", "track-status"):
            self._register_event_handler(event, sync=True)

    def is_connected(self) -> bool:
        return True

    def audio_input_track(self):
        return self.tracks.get(MIC_AUDIO_SOURCE)

    def video_input_track(self):
        return self.tracks.get(CAM_VIDEO_SOURCE)

    def screen_video_input_track(self):
        return self.tracks.get(SCREEN_VIDEO_SOURCE)

    def replace_audio_track(self, track):
        self.audio_output_tracks.append(track)

    def send_app_message(self, message):
        self.sent_messages.append(message)

    async def disconnect(self):
        self.disconnects += 1

    async def fire(self, event: str, *args):
        """Emit ``event`` to the client, as the connection does."""
        await self._call_event_handler(event, *args)


async def _noop(*args):
    pass


def _callbacks(**callbacks) -> SmallWebRTCCallbacks:
    return SmallWebRTCCallbacks(
        **{
            "on_app_message": _noop,
            "on_client_connected": _noop,
            "on_client_disconnected": _noop,
            "on_track_status": _noop,
            **callbacks,
        }
    )


def _make_client():
    connection = SmallWebRTCConnection()
    return SmallWebRTCClient(connection, _callbacks()), connection


async def _fake_client(**params) -> tuple[SmallWebRTCClient, FakeConnection]:
    """A client on a `FakeConnection`, set up with ``params`` as `TransportParams` fields."""
    connection = FakeConnection()
    client = SmallWebRTCClient(connection, _callbacks())  # type: ignore[arg-type]
    params = {"audio_in_sample_rate": 16_000, "audio_out_sample_rate": 16_000, **params}
    await client.setup(TransportParams(**params), frame_processor_setup())
    return client, connection


def _message(message_type):
    return OutputTransportMessageUrgentFrame(message={"type": message_type})


async def _wait_until(predicate, what: str):
    try:
        async with asyncio.timeout(WAIT_TIMEOUT_SECS):
            while not predicate():
                await asyncio.sleep(0.01)
    except TimeoutError:
        raise AssertionError(f"timed out waiting for {what}") from None


class TestSendMessage(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.client, self.connection = _make_client()

    async def asyncTearDown(self):
        await self.connection.pc.close()

    async def test_queues_before_connection_and_flushes_on_channel_arrival(self):
        """Messages sent pre-connect are buffered and flushed in order, once.

        The data channel is created by the remote peer, so aiortc emits
        "datachannel" with the channel already open and no "open" event
        follows: the flush must happen on arrival.
        """
        for message_type in ("user-mute-started", "metrics", "bot-ready"):
            await self.client.send_message(_message(message_type))

        channel = FakeDataChannel()
        self.connection.pc.emit("datachannel", channel)
        self.assertEqual(channel.sent_types, ["user-mute-started", "metrics", "bot-ready"])

        # The flush drained the queue: a later channel gets nothing again.
        later = FakeDataChannel()
        self.connection.pc.emit("datachannel", later)
        self.assertEqual(later.sent, [])

    async def test_flushes_on_open_event_when_channel_arrives_connecting(self):
        """A channel that arrives before opening flushes when "open" fires."""
        await self.client.send_message(_message("user-mute-started"))

        channel = FakeDataChannel(ready_state="connecting")
        self.connection.pc.emit("datachannel", channel)
        self.assertEqual(channel.sent, [])

        channel.readyState = "open"
        await channel.fire("open")
        self.assertEqual(channel.sent_types, ["user-mute-started"])

    async def test_sends_directly_when_channel_open(self):
        channel = FakeDataChannel()
        self.connection.pc.emit("datachannel", channel)

        await self.client.send_message(_message("server-message"))
        self.assertEqual(channel.sent_types, ["server-message"])

    async def test_discards_when_closing(self):
        client, connection = await _fake_client()
        await client.connect()
        await client.send_message(_message("before"))
        await client.disconnect()

        await client.send_message(_message("server-message"))

        self.assertTrue(client.is_closing)
        self.assertEqual(connection.disconnects, 1)
        self.assertEqual(connection.sent_messages, [{"type": "before"}])


@contextlib.contextmanager
def _idle_sleeps(reader: asyncio.Task, count: int):
    """Yield an event set once ``reader`` has slept ``count`` times waiting for a track."""
    sleep = asyncio.sleep
    slept = asyncio.Event()
    sleeps = 0

    async def counted_sleep(delay, *args, **kwargs):
        nonlocal sleeps
        if asyncio.current_task() is reader and delay == READER_IDLE_SLEEP_SECS:
            sleeps += 1
            if sleeps >= count:
                slept.set()
        return await sleep(delay, *args, **kwargs)

    with patch("asyncio.sleep", counted_sleep):
        yield slept


def _good_audio_frame():
    samples = 320  # 20 ms @ 16 kHz
    arr = np.zeros((1, samples), dtype=np.int16)
    f = AudioFrame.from_ndarray(arr, format="s16", layout="mono")
    f.sample_rate = 16_000
    f.pts = 0
    f.time_base = fractions.Fraction(1, 16_000)
    return f


def _good_video_frame():
    arr = np.zeros((4, 4, 3), dtype=np.uint8)
    f = VideoFrame.from_ndarray(arr, format="rgb24")
    f.pts = 0
    return f


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "source,good_frame",
    [
        (MIC_AUDIO_SOURCE, _good_audio_frame),
        (CAM_VIDEO_SOURCE, _good_video_frame),
        (SCREEN_VIDEO_SOURCE, _good_video_frame),
    ],
)
async def test_a_dead_track_parks_the_reader_until_a_fresh_track_arrives(source, good_frame):
    """After `MediaStreamError` the reader stops calling `recv()`, and resumes on a new track."""
    client, connection = await _fake_client()
    dead = FakeTrack(error=MediaStreamError("track ended"))
    fresh = FakeTrack(frame=good_frame())
    connection.tracks[source] = dead
    await connection.fire("connected")

    frames = []
    reader = (
        client.read_audio_frame() if source == MIC_AUDIO_SOURCE else client.read_video_frame(source)
    )

    async def consume():
        async for frame in reader:
            frames.append(frame)
            if len(frames) >= 3:
                break

    task = asyncio.create_task(consume())
    try:
        with _idle_sleeps(task, count=10) as slept:
            await asyncio.wait_for(slept.wait(), WAIT_TIMEOUT_SECS)
        assert dead.receives == 1

        connection.tracks[source] = fresh
        await connection.fire("connected")
        await asyncio.wait_for(task, WAIT_TIMEOUT_SECS)
    finally:
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task

    assert dead.receives == 1
    assert fresh.receives == 3
    assert len(frames) == 3
    if source != MIC_AUDIO_SOURCE:
        assert all(frame.transport_source == source for frame in frames)
        assert all(frame.user_id == connection.pc_id for frame in frames)


def _browser_like_client():
    """An aiortc peer whose offer is shaped like the browser client's.

    Audio, camera and screen share transceivers plus a data channel, all
    bundled onto one transport, as browsers do by default.
    """
    from aiortc import RTCBundlePolicy, RTCConfiguration, RTCPeerConnection

    client = RTCPeerConnection(RTCConfiguration(bundlePolicy=RTCBundlePolicy.MAX_BUNDLE))
    client.addTransceiver("audio", direction="sendrecv")
    client.addTransceiver("video", direction="sendrecv")
    screen = client.addTransceiver("video", direction="sendonly")
    client.createDataChannel("chat")
    return client, screen


class TestBundledTransceivers(unittest.IsolatedAsyncioTestCase):
    """Every media section of a bundled offer shares one transport."""

    async def test_screen_share_transceiver_shares_the_transport(self):
        client, _screen = _browser_like_client()
        await client.setLocalDescription(await client.createOffer())

        connection = SmallWebRTCConnection()
        await connection.initialize(
            sdp=client.localDescription.sdp, type=client.localDescription.type
        )

        transports = {t.receiver.transport for t in connection.pc.getTransceivers()}
        self.assertEqual(len(connection.pc.getTransceivers()), 3)
        self.assertEqual(len(transports), 1)

        await connection.disconnect()
        await client.close()


class TestScreenShareDelivery(unittest.IsolatedAsyncioTestCase):
    """A screen share started after connecting reaches the bot's screen track.

    Both peers run in this process and connect over localhost, so the frames
    go through real ICE, DTLS and RTP, and through aiortc's routing of packets
    to receivers.
    """

    async def test_screen_share_frames_reach_the_screen_track(self):
        from aiortc import RTCSessionDescription
        from aiortc.mediastreams import VideoStreamTrack

        client, screen = _browser_like_client()
        await client.setLocalDescription(await client.createOffer())

        connection = SmallWebRTCConnection()
        try:
            await connection.initialize(
                sdp=client.localDescription.sdp, type=client.localDescription.type
            )
            answer = connection.get_answer()
            await client.setRemoteDescription(
                RTCSessionDescription(sdp=answer["sdp"], type=answer["type"])
            )
            for _ in range(100):
                if connection.pc.connectionState == "connected":
                    break
                await asyncio.sleep(0.1)
            self.assertEqual(connection.pc.connectionState, "connected")

            # The user starts sharing their screen after the call connects.
            screen.sender.replaceTrack(VideoStreamTrack())

            frame = await asyncio.wait_for(connection.screen_video_input_track().recv(), 10)
            self.assertIsInstance(frame, VideoFrame)
        finally:
            await connection.disconnect()
            await client.close()


class TestDeprecatedJitterBufferCapacity(unittest.TestCase):
    def test_jitter_buffer_capacity_warns(self):
        with self.assertWarnsRegex(DeprecationWarning, "jitter_buffer_capacity"):
            SmallWebRTCTrack(MagicMock(), jitter_buffer_capacity=512)

    def test_screen_video_jitter_buffer_capacity_warns(self):
        from pipecat.transports.smallwebrtc import connection

        with self.assertWarnsRegex(DeprecationWarning, "SCREEN_VIDEO_JITTER_BUFFER_CAPACITY"):
            self.assertEqual(connection.SCREEN_VIDEO_JITTER_BUFFER_CAPACITY, 512)


class TestTrackStatus(unittest.IsolatedAsyncioTestCase):
    """The peer turning a source on or off is reported with the source."""

    async def test_turning_sources_on_and_off_reports_them(self):
        track_status = AsyncMock()
        connection = SmallWebRTCConnection()
        SmallWebRTCClient(connection, _callbacks(on_track_status=track_status))
        channel = FakeDataChannel()
        connection.pc.emit("datachannel", channel)

        try:
            for receiver_index, enabled in ((2, True), (2, False), (1, False), (0, False)):
                message = {"type": "trackStatus", "receiver_index": receiver_index}
                message["enabled"] = enabled
                await channel.fire(
                    "message", json.dumps({"type": SIGNALLING_TYPE, "message": message})
                )
            await _wait_until(lambda: track_status.await_count == 4, "the track statuses")
        finally:
            await connection.pc.close()

        self.assertEqual(
            [c.args for c in track_status.await_args_list],
            [
                ("screenVideo", True),
                ("screenVideo", False),
                ("camera", False),
                ("microphone", False),
            ],
        )


class TestDroppedOutputTrack(unittest.IsolatedAsyncioTestCase):
    """A write waiting on an output track ends when the track is dropped, or it would time out."""

    async def test_stopping_the_track_ends_the_write(self):
        track = RawAudioTrack(16_000)
        write = track.add_audio_bytes(bytes(640))

        track.stop()

        self.assertTrue(write.done())
        self.assertFalse(write.result())

    async def _write_and_drop(self, event: str, **callbacks) -> FakeConnection:
        """Write audio nobody plays, then fire ``event`` and check the write ends."""
        client, connection = await _fake_client(audio_out_enabled=True)
        await connection.fire("connected")
        (track,) = connection.audio_output_tracks
        frame = OutputAudioRawFrame(audio=bytes(640), sample_rate=16_000, num_channels=1)
        write = asyncio.create_task(client.write_audio_frame(frame))
        await asyncio.sleep(0)
        self.assertFalse(write.done())

        await connection.fire(event)

        await asyncio.wait_for(write, WAIT_TIMEOUT_SECS)
        self.assertEqual(track.readyState, "ended")
        # The client has no output track left to write to.
        self.assertFalse(await client.write_audio_frame(frame))
        return connection

    async def test_peer_disconnected_ends_the_write(self):
        await self._write_and_drop("disconnected")

    async def test_client_closed_ends_the_write(self):
        await self._write_and_drop("closed")


class TestClientClosed(unittest.IsolatedAsyncioTestCase):
    """Only a peer that leaves on its own is reported as disconnected."""

    async def test_the_peer_closing_reports_the_client_disconnected(self):
        disconnected = AsyncMock()
        connection = FakeConnection()
        SmallWebRTCClient(connection, _callbacks(on_client_disconnected=disconnected))  # type: ignore[arg-type]

        await connection.fire("closed")

        disconnected.assert_awaited_once_with(connection)

    async def test_closing_after_disconnecting_reports_nothing(self):
        disconnected = AsyncMock()
        connection = FakeConnection()
        client = SmallWebRTCClient(connection, _callbacks(on_client_disconnected=disconnected))  # type: ignore[arg-type]

        await client.connect()
        await client.disconnect()
        await connection.fire("closed")

        disconnected.assert_not_awaited()


class TestRestartPeerConnection(unittest.IsolatedAsyncioTestCase):
    """A `restart_pc` reconnect moves the media to a new peer connection for the same client."""

    async def test_restart_pc_keeps_the_client_connected(self):
        from aiortc import RTCSessionDescription
        from aiortc.mediastreams import AudioStreamTrack

        connected = AsyncMock()
        disconnected = AsyncMock()
        connection = SmallWebRTCConnection()
        client = SmallWebRTCClient(
            connection,
            _callbacks(on_client_connected=connected, on_client_disconnected=disconnected),
        )
        peers = []

        async def offer(restart_pc=False):
            peer, _screen = _browser_like_client()
            peer.getTransceivers()[0].sender.replaceTrack(AudioStreamTrack())
            peers.append(peer)
            await peer.setLocalDescription(await peer.createOffer())
            sdp, sdp_type = peer.localDescription.sdp, peer.localDescription.type
            if restart_pc:
                await connection.renegotiate(sdp=sdp, type=sdp_type, restart_pc=True)
            else:
                await connection.initialize(sdp=sdp, type=sdp_type)
            answer = connection.get_answer()
            await peer.setRemoteDescription(
                RTCSessionDescription(sdp=answer["sdp"], type=answer["type"])
            )

        async def read_audio_frame():
            async for frame in client.read_audio_frame():
                return frame

        try:
            await offer()
            params = TransportParams(
                audio_in_enabled=True,
                audio_out_enabled=True,
                audio_in_sample_rate=16000,
                audio_out_sample_rate=16000,
            )
            await client.setup(params, MagicMock())
            await client.connect()
            self.assertIsNotNone(await asyncio.wait_for(read_audio_frame(), 10))

            await offer(restart_pc=True)
            await peers[0].close()

            self.assertIsNotNone(await asyncio.wait_for(read_audio_frame(), 10))
            # The new peer connection sends the client's output track: a write
            # finishes once the track has sent it.
            self.assertIsInstance(connection.pc.getTransceivers()[0].sender.track, RawAudioTrack)
            frame = OutputAudioRawFrame(audio=bytes(640), sample_rate=16000, num_channels=1)
            self.assertTrue(await asyncio.wait_for(client.write_audio_frame(frame), 10))
            self.assertEqual(connected.await_count, 1)
            disconnected.assert_not_awaited()
        finally:
            await connection.disconnect()
            for peer in peers:
                await peer.close()


class TestSmallWebRTCTransportNames(unittest.TestCase):
    def test_input_and_output_processors_take_their_own_names(self):
        transport = SmallWebRTCTransport(
            webrtc_connection=MagicMock(),
            params=TransportParams(),
            input_name="webrtc-in",
            output_name="webrtc-out",
        )

        self.assertEqual(transport.input().name, "webrtc-in")
        self.assertEqual(transport.output().name, "webrtc-out")


if __name__ == "__main__":
    unittest.main()


def _answer_audio_codecs(sdp: str) -> list[str]:
    """Codec names on the answer's audio m-line, in order."""
    rtpmap = {}
    payload_types = []
    for line in sdp.splitlines():
        if line.startswith("m=audio"):
            payload_types = line.split()[3:]
        elif line.startswith("a=rtpmap:"):
            pt, codec = line[len("a=rtpmap:") :].split(" ", 1)
            rtpmap[pt] = codec.split("/")[0]
    return [rtpmap[pt] for pt in payload_types]


class TestAudioCodecs(unittest.IsolatedAsyncioTestCase):
    """``audio_codecs`` restricts and orders the codecs in the answer."""

    async def _answer(self, connection):
        client, _screen = _browser_like_client()
        await client.setLocalDescription(await client.createOffer())
        try:
            await connection.initialize(
                sdp=client.localDescription.sdp, type=client.localDescription.type
            )
            return connection.get_answer()["sdp"]
        finally:
            await connection.disconnect()
            await client.close()

    async def test_default_keeps_all_offered_codecs(self):
        sdp = await self._answer(SmallWebRTCConnection())
        self.assertEqual(_answer_audio_codecs(sdp)[0], "opus")
        self.assertIn("PCMA", _answer_audio_codecs(sdp))

    async def test_restricts_and_orders_audio_codecs(self):
        connection = SmallWebRTCConnection(audio_codecs=["PCMA", "PCMU"])
        sdp = await self._answer(connection)
        self.assertEqual(_answer_audio_codecs(sdp), ["PCMA", "PCMU"])
        self.assertEqual(connection.pc.getTransceivers()[0].kind, "audio")
        self.assertEqual(len(connection.pc.getTransceivers()), 3)

    async def test_codec_names_are_case_insensitive(self):
        sdp = await self._answer(SmallWebRTCConnection(audio_codecs=["pcmu"]))
        self.assertEqual(_answer_audio_codecs(sdp), ["PCMU"])

    async def test_preferences_survive_peer_connection_restart(self):
        client, _screen = _browser_like_client()
        await client.setLocalDescription(await client.createOffer())
        connection = SmallWebRTCConnection(audio_codecs=["PCMU"])
        try:
            await connection.initialize(
                sdp=client.localDescription.sdp, type=client.localDescription.type
            )
            await connection.renegotiate(
                sdp=client.localDescription.sdp,
                type=client.localDescription.type,
                restart_pc=True,
            )
            sdp = connection.get_answer()["sdp"]
            self.assertEqual(_answer_audio_codecs(sdp), ["PCMU"])
        finally:
            await connection.disconnect()
            await client.close()

    def test_unsupported_codec_raises(self):
        with self.assertRaisesRegex(ValueError, "Unsupported audio codec 'AMR'"):
            SmallWebRTCConnection(audio_codecs=["AMR"])
