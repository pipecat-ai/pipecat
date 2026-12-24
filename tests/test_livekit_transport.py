#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for the LiveKit transport, run on a fake LiveKit room."""

import asyncio
import json
from unittest.mock import patch

import numpy as np
import pytest
from livekit import rtc

from pipecat.audio.dtmf.types import KeypadEntry
from pipecat.frames.frames import (
    BotConnectedFrame,
    ClientConnectedFrame,
    InputAudioRawFrame,
    InputDTMFFrame,
    InputTransportMessageFrame,
    InterruptionFrame,
    OutputAudioRawFrame,
    OutputImageRawFrame,
    OutputTransportMessageFrame,
    UserAudioRawFrame,
    UserImageRawFrame,
)
from pipecat.transports.base_transport import VideoInSourceParams
from pipecat.transports.livekit.transport import (
    LiveKitOutputTransportMessageUrgentFrame,
    LiveKitParams,
    LiveKitTransport,
)
from tests.livekit_transport_helpers import (
    BOT_IDENTITY,
    ROOM_NAME,
    TOKEN,
    URL,
    FakeClock,
    FakeParticipant,
    FakePublication,
    FakeTrack,
    LiveKitCall,
    Subscription,
    audio_event,
    pcm,
    samples,
    video_event,
    wait_until,
)

AUDIO = rtc.TrackKind.KIND_AUDIO
VIDEO = rtc.TrackKind.KIND_VIDEO
CAMERA = rtc.TrackSource.SOURCE_CAMERA
SCREEN = rtc.TrackSource.SOURCE_SCREENSHARE

# 10 ms of 48 kHz mono 16-bit audio.
CHUNK_BYTES = 960


def _published(call: LiveKitCall) -> dict[int, tuple]:
    """The tracks the bot published and their options, by track source."""
    return {c.args[1].source: (c.args[0], c.args[1]) for c in call.room.calls_to("publish_track")}


def _images(call: LiveKitCall) -> list[UserImageRawFrame]:
    return call.downstream.of_type(UserImageRawFrame)


def _user_audio(call: LiveKitCall) -> list[UserAudioRawFrame]:
    return call.downstream.of_type(UserAudioRawFrame)


def _mixed_audio(call: LiveKitCall) -> list[InputAudioRawFrame]:
    return [f for f in call.downstream.of_type(InputAudioRawFrame) if type(f) is InputAudioRawFrame]


def _speaker(identity: str) -> FakeParticipant:
    return FakeParticipant(identity)


# Connecting and publishing


@pytest.mark.asyncio
@pytest.mark.parametrize("queue_size_ms", [None, 200])
async def test_connect_publishes_one_microphone_track(queue_size_ms):
    params = {"audio_out_queue_size_ms": queue_size_ms} if queue_size_ms else {}
    call = LiveKitCall(audio_out_sample_rate=16000, **params)

    async with call.running():
        await wait_until(lambda: call.recorded("on_connected"), "on_connected")

    (connect,) = call.room.calls_to("connect")
    assert connect.args == (URL, TOKEN)
    (source,) = call.rtc.audio_sources
    assert (source.sample_rate, source.num_channels) == (16000, 1)
    assert source.queue_size_ms == (queue_size_ms or 1000)
    assert list(_published(call)) == [rtc.TrackSource.SOURCE_MICROPHONE]
    track, _ = _published(call)[rtc.TrackSource.SOURCE_MICROPHONE]
    assert (track.name, track.source) == ("pipecat-audio", source)
    assert call.rtc.video_sources == []
    assert call.transport.participant_id == BOT_IDENTITY
    assert len(call.downstream.of_type(BotConnectedFrame)) == 1


@pytest.mark.asyncio
async def test_video_out_publishes_a_camera_track():
    call = LiveKitCall(video_out_enabled=True, video_out_width=320, video_out_height=240)

    async with call.running():
        pass

    (source,) = call.rtc.video_sources
    assert (source.width, source.height) == (320, 240)
    published = _published(call)
    assert set(published) == {rtc.TrackSource.SOURCE_MICROPHONE, CAMERA}
    track, options = published[CAMERA]
    assert (track.name, track.source) == ("pipecat-video", source)
    # Without a bitrate or codec, LiveKit chooses the encoding and codec.
    assert not options.HasField("video_encoding")
    assert not options.HasField("video_codec")


@pytest.mark.asyncio
async def test_video_publish_options_apply_bitrate_framerate_and_codec():
    call = LiveKitCall(
        video_out_enabled=True,
        video_out_max_bitrate=2_000_000,
        video_out_framerate=24,
        video_out_codec="h264",
    )

    async with call.running():
        pass

    _, options = _published(call)[CAMERA]
    assert options.video_encoding.max_bitrate == 2_000_000
    assert options.video_encoding.max_framerate == 24
    assert options.video_codec == rtc.VideoCodec.H264


@pytest.mark.asyncio
async def test_video_publish_options_ignore_unknown_codec():
    call = LiveKitCall(video_out_enabled=True, video_out_codec="MPEG2")

    async with call.running():
        pass

    _, options = _published(call)[CAMERA]
    assert not options.HasField("video_codec")


@pytest.mark.asyncio
async def test_room_options_reach_room_connection():
    room_options = rtc.RoomOptions(
        rtc_config=rtc.RtcConfiguration(
            ice_transport_type=rtc.IceTransportType.TRANSPORT_RELAY,
            ice_servers=[rtc.IceServer(urls=["turn:turn.example.com:3478"])],
        ),
    )
    call = LiveKitCall(room_options=room_options)

    async with call.running():
        pass

    (connect,) = call.room.calls_to("connect")
    assert connect.kwargs["options"] is room_options


@pytest.mark.asyncio
async def test_default_room_options_subscribe_automatically():
    call = LiveKitCall()

    async with call.running():
        pass

    (connect,) = call.room.calls_to("connect")
    assert connect.kwargs["options"] == rtc.RoomOptions(auto_subscribe=True)


@pytest.mark.asyncio
async def test_failed_publish_is_rolled_back_so_retry_publishes():
    call = LiveKitCall(video_out_enabled=True)
    # The first attempt publishes audio and fails to publish video.
    call.room.fail("publish_track", None, RuntimeError("publish failed"))

    async with call.running():
        assert len(call.room.calls_to("connect")) == 2
        assert len(call.room.calls_to("disconnect")) == 1
        assert len(call.retry_waits) == 1
        first_audio, second_audio = call.rtc.audio_sources
        first_video, second_video = call.rtc.video_sources
        assert first_audio.closed and first_video.closed
        assert not second_audio.closed and not second_video.closed
        assert len(call.room.calls_to("publish_track")) == 4
        await call.settle()
        assert call.recorded("on_connected") == [()]
        # The room's event for the rollback isn't a disconnect of the bot.
        assert call.recorded("on_disconnected") == []
        await call.end()

    assert len(call.room.calls_to("disconnect")) == 2
    assert second_audio.closed and second_video.closed
    assert call.recorded("on_disconnected") == [()]


@pytest.mark.asyncio
async def test_ending_disconnects_once_and_closes_sources_and_streams():
    call = LiveKitCall(
        audio_in_enabled=True,
        video_in_enabled=True,
        video_out_enabled=True,
        video_out_width=1,
        video_out_height=1,
    )

    # LiveKit may also report the disconnect while the room is still leaving.
    call.room.fire_during("disconnect", "disconnected", rtc.DisconnectReason.CLIENT_INITIATED)

    @call.worker.event_handler("on_pipeline_finished")
    async def on_pipeline_finished(worker, frame):
        call.events.append(("on_pipeline_finished", ()))

    async with call.running():
        audio = await call.subscribe("alice")
        video = await call.subscribe("alice", VIDEO, CAMERA)
        await call.end()
        await call.settle()

    assert len(call.room.calls_to("disconnect")) == 1
    # The bot leaves once both the input and the output have stopped, before the
    # pipeline finishes.
    names = [name for name, _ in call.events]
    assert names.index("on_before_disconnect") < names.index("on_pipeline_finished")
    assert call.recorded("on_before_disconnect") == [()]
    # The room's own "disconnected" events while leaving aren't a second report.
    assert call.recorded("on_disconnected") == [()]
    (audio_source,) = call.rtc.audio_sources
    (video_source,) = call.rtc.video_sources
    assert audio_source.closed and video_source.closed
    assert call.rtc.audio_stream(audio.track).closed
    assert call.rtc.video_stream(video.track).closed
    image = OutputImageRawFrame(image=bytes(3), size=(1, 1), format="RGB")
    assert not await call.transport.output().write_frame(image)
    assert video_source.frames == []


@pytest.mark.asyncio
async def test_messages_queued_before_the_end_are_sent_before_leaving():
    call = LiveKitCall()

    async with call.running():
        for n in range(3):
            await call.worker.queue_frame(OutputTransportMessageFrame(message={"n": n}))
        await call.end()

    assert [c.args[0] for c in call.room.calls_to("publish_data")] == [
        b'{"n": 0}',
        b'{"n": 1}',
        b'{"n": 2}',
    ]


@pytest.mark.asyncio
async def test_room_disconnect_is_reported_once_and_stops_sending():
    call = LiveKitCall()

    async with call.running():
        call.fire("disconnected", rtc.DisconnectReason.SERVER_SHUTDOWN)
        await wait_until(lambda: call.recorded("on_disconnected"), "on_disconnected")
        await call.send(LiveKitOutputTransportMessageUrgentFrame(message="hi"))
        await call.end()
        await call.settle()

    assert call.recorded("on_disconnected") == [()]
    assert call.room.calls_to("publish_data") == []
    assert call.room.calls_to("disconnect") == []


@pytest.mark.asyncio
async def test_messages_are_published_reliably():
    call = LiveKitCall()

    async with call.running():
        await call.send(
            LiveKitOutputTransportMessageUrgentFrame(message={"text": "olá"}),
            LiveKitOutputTransportMessageUrgentFrame(message="hi", participant_id="alice"),
        )

    first, second = call.room.calls_to("publish_data")
    assert first.args == ('{"text": "olá"}'.encode(),)
    assert first.kwargs == {"reliable": True}
    assert second.args == (b"hi",)
    assert second.kwargs == {"reliable": True, "destination_identities": ["alice"]}


@pytest.mark.asyncio
async def test_interruption_clears_the_audio_source():
    call = LiveKitCall()

    async with call.running():
        await call.send(InterruptionFrame())

    (source,) = call.rtc.audio_sources
    assert source.cleared == 1


# Participants


@pytest.mark.asyncio
async def test_participants_already_in_the_room_are_connected():
    call = LiveKitCall()
    for identity in ("alice", "bob"):
        call.room.remote_participants[identity] = call.participant(identity)

    async with call.running():
        await wait_until(lambda: len(call.recorded("on_client_connected")) == 2, "the clients")
        await call.settle()

    assert call.recorded("on_participant_connected") == [("alice",), ("bob",)]
    assert call.recorded("on_client_connected") == [({"id": "alice"},), ({"id": "bob"},)]
    assert call.recorded("on_first_participant_joined") == [("alice",)]
    assert len(call.downstream.of_type(ClientConnectedFrame)) == 2


@pytest.mark.asyncio
async def test_participant_who_joins_later_is_not_first():
    call = LiveKitCall()
    call.room.remote_participants["alice"] = call.participant("alice")

    async with call.running():
        call.join("bob")
        await wait_until(lambda: len(call.recorded("on_participant_connected")) == 2, "bob")
        await call.settle()

    assert call.recorded("on_participant_connected") == [("alice",), ("bob",)]
    assert call.recorded("on_first_participant_joined") == [("alice",)]


@pytest.mark.asyncio
async def test_first_participant_is_reported_again_once_the_room_is_empty():
    call = LiveKitCall()

    async with call.running():
        call.join("alice")
        call.leave("alice")
        await wait_until(lambda: call.recorded("on_participant_disconnected"), "alice leaving")
        call.join("bob")
        await wait_until(lambda: len(call.recorded("on_first_participant_joined")) == 2, "bob")

    assert call.recorded("on_first_participant_joined") == [("alice",), ("bob",)]


@pytest.mark.asyncio
async def test_participant_events_carry_the_identity_not_the_sid():
    call = LiveKitCall()

    async with call.running():
        participant = call.participant("repro-client")
        participant.sid = "PA_serverSid"
        call.join("repro-client")
        call.leave("repro-client")
        await wait_until(lambda: call.recorded("on_client_disconnected"), "the client leaving")

    assert call.recorded("on_participant_connected") == [("repro-client",)]
    assert call.recorded("on_client_connected") == [({"id": "repro-client"},)]
    assert call.recorded("on_participant_disconnected") == [("repro-client",)]
    assert call.recorded("on_participant_left") == [("repro-client", "disconnected")]
    assert call.recorded("on_client_disconnected") == [({"id": "repro-client"},)]
    assert call.transport.get_client_id({"id": "repro-client"}) == "repro-client"


@pytest.mark.asyncio
async def test_participant_lookups_take_the_identity_get_participants_returns():
    call = LiveKitCall()
    participant = call.participant("repro-client")
    participant.sid = "PA_serverSid"
    participant.name = "Test User"
    audio = FakePublication(sid="TR_audio", kind=AUDIO)
    video = FakePublication(sid="TR_video", kind=VIDEO)
    participant.track_publications = {audio.sid: audio, video.sid: video}
    call.room.remote_participants["repro-client"] = participant

    async with call.running():
        (participant_id,) = call.transport.get_participants()
        metadata = await call.transport.get_participant_metadata(participant_id)
        await call.transport.mute_participant(participant_id)
        await call.transport.unmute_participant(participant_id)
        assert await call.transport.get_participant_metadata("PA_serverSid") == {}
        await call.transport.set_metadata("bot metadata")

    assert participant_id == "repro-client"
    assert metadata == {"id": "repro-client", "name": "Test User", "metadata": ""}
    assert audio.subscribed == [False, True]
    assert video.subscribed == []
    (set_metadata,) = call.room.calls_to("set_metadata")
    assert set_metadata.args == ("bot metadata",)


# Data messages


@pytest.mark.asyncio
@pytest.mark.parametrize("sender", ["participant-1", None], ids=["participant", "server"])
async def test_json_data_is_broadcast_as_an_app_message(sender):
    call = LiveKitCall()
    message = {"label": "rtvi-ai", "type": "client-ready", "id": "1", "data": {}}
    data = json.dumps(message).encode()

    async with call.running():
        call.send_data(data, sender)
        await wait_until(lambda: call.recorded("on_data_received"), "on_data_received")

    assert call.recorded("on_app_message") == [(message, sender)]
    assert call.recorded("on_data_received") == [(data, sender)]
    # Broadcast both ways, so RTVIProcessor sees it wherever it sits.
    for collector in (call.downstream, call.upstream):
        (frame,) = collector.of_type(InputTransportMessageFrame)
        assert frame.message == message
        assert frame.participant_id == sender


@pytest.mark.asyncio
@pytest.mark.parametrize("data", [b"not json", json.dumps("hi").encode()], ids=["text", "string"])
async def test_data_that_isnt_a_json_object_is_only_reported(data):
    call = LiveKitCall()

    async with call.running():
        call.send_data(data, "participant-1")
        await wait_until(lambda: call.recorded("on_data_received"), "on_data_received")
        await call.settle()

    assert call.recorded("on_data_received") == [(data, "participant-1")]
    assert call.recorded("on_app_message") == []
    assert call.downstream.of_type(InputTransportMessageFrame) == []
    assert call.upstream.of_type(InputTransportMessageFrame) == []


# SIP DTMF


@pytest.mark.asyncio
async def test_sip_dtmf_is_reported_and_pushed_as_input_dtmf():
    call = LiveKitCall()

    async with call.running():
        call.fire(
            "sip_dtmf_received",
            rtc.SipDTMF(code=5, digit="5", participant=call.participant("sip-participant-1")),
        )
        call.fire("sip_dtmf_received", rtc.SipDTMF(code=1, digit="1"))
        await wait_until(lambda: len(call.downstream.of_type(InputDTMFFrame)) == 2, "DTMF")

    assert call.recorded("on_dtmf_event") == [
        ({"tone": "5", "digit": "5", "code": 5, "participant_id": "sip-participant-1"},),
        ({"tone": "1", "digit": "1", "code": 1, "participant_id": None},),
    ]
    assert [f.button for f in call.downstream.of_type(InputDTMFFrame)] == [
        KeypadEntry.FIVE,
        KeypadEntry.ONE,
    ]


@pytest.mark.asyncio
async def test_sip_dtmf_ignores_tone_outside_keypad():
    call = LiveKitCall()

    async with call.running():
        with patch("pipecat.transports.livekit.transport.logger") as log:
            call.fire("sip_dtmf_received", rtc.SipDTMF(code=12, digit="A"))
            call.fire("sip_dtmf_received", rtc.SipDTMF(code=5, digit="5"))
            await wait_until(lambda: call.downstream.of_type(InputDTMFFrame), "the DTMF frame")

    assert "Ignoring unsupported DTMF tone: 'A'" in log.warning.call_args.args[0]
    assert len(call.recorded("on_dtmf_event")) == 2
    assert [f.button for f in call.downstream.of_type(InputDTMFFrame)] == [KeypadEntry.FIVE]


# Active speaker


@pytest.mark.asyncio
async def test_the_loudest_speaker_is_reported():
    call = LiveKitCall()

    async with call.running():
        call.fire("active_speakers_changed", [_speaker("bob"), _speaker("alice")])
        await wait_until(lambda: call.recorded("on_active_speaker_changed"), "the speaker")

    assert call.recorded("on_active_speaker_changed") == [({"id": "alice"},)]


@pytest.mark.asyncio
async def test_only_a_change_of_speaker_is_reported():
    call = LiveKitCall()
    alice, bob = _speaker("alice"), _speaker("bob")

    async with call.running():
        with patch("livekit.rtc.event_emitter.logger") as livekit_log:
            for speakers in ([alice], [bob, alice], [], [alice], [bob]):
                call.fire("active_speakers_changed", speakers)
        await call.settle()

    assert call.recorded("on_active_speaker_changed") == [({"id": "alice"},), ({"id": "bob"},)]
    # An empty update is no error in the room's event handler.
    livekit_log.exception.assert_not_called()


@pytest.mark.asyncio
async def test_connect_forgets_the_last_speaker():
    call = LiveKitCall()
    # The first attempt hears alice and then fails, so the transport connects again.
    call.room.fire_during("connect", "active_speakers_changed", [_speaker("alice")])
    call.room.fail("connect", RuntimeError("connect failed"))

    async with call.running():
        call.fire("active_speakers_changed", [_speaker("alice")])
        await wait_until(lambda: len(call.recorded("on_active_speaker_changed")) == 2, "alice")

    assert len(call.room.calls_to("connect")) == 2


# Audio input


@pytest.mark.asyncio
async def test_audio_track_is_received_as_the_participants_audio():
    call = LiveKitCall(audio_in_enabled=True, audio_in_sample_rate=16000)

    async with call.running():
        alice = await call.subscribe("alice")
        await call.rtc.audio_stream(alice.track).send(audio_event(pcm(1000, 10)))
        await wait_until(lambda: _user_audio(call), "alice's audio")

    # The subscribe event opens one stream, and nothing opens another.
    assert len(call.rtc.audio_streams) == 1
    assert call.recorded("on_audio_track_subscribed") == [("alice",)]
    (frame,) = _user_audio(call)
    assert (frame.user_id, frame.sample_rate, frame.num_channels) == ("alice", 16000, 1)


@pytest.mark.asyncio
async def test_audio_input_disabled_opens_no_stream():
    call = LiveKitCall(audio_in_enabled=False)

    async with call.running():
        await call.subscribe("alice")

    assert call.rtc.audio_streams == []
    assert call.recorded("on_audio_track_subscribed") == [("alice",)]


@pytest.mark.asyncio
async def test_unsubscribing_closes_the_audio_stream():
    call = LiveKitCall(audio_in_enabled=True)

    async with call.running():
        alice = await call.subscribe("alice")
        call.unsubscribe(alice)
        await wait_until(lambda: call.recorded("on_audio_track_unsubscribed"), "the unsubscribe")
        assert call.rtc.audio_stream(alice.track).closed

    assert call.recorded("on_audio_track_unsubscribed") == [("alice",)]


@pytest.mark.asyncio
async def test_unsubscribing_stops_reading_a_stream_that_fails_to_close():
    call = LiveKitCall(audio_in_enabled=True)

    async with call.running():
        alice = await call.subscribe("alice")
        stream = call.rtc.audio_stream(alice.track)
        stream.aclose_error = RuntimeError("close failed")
        call.unsubscribe(alice)
        await wait_until(lambda: call.recorded("on_audio_track_unsubscribed"), "the unsubscribe")
        await call.settle()
        stream.queue.put_nowait(audio_event(pcm(1000, 10)))
        await call.settle()

    assert stream.queue.qsize() == 1
    assert _user_audio(call) == []


@pytest.mark.asyncio
async def test_resubscribing_closes_the_previous_audio_stream():
    call = LiveKitCall(audio_in_enabled=True, audio_in_sample_rate=16000)

    async with call.running():
        first = await call.subscribe("alice")
        # The participant republishes without an unsubscribe in between.
        second = await call.subscribe("alice")
        await call.rtc.audio_stream(second.track).send(audio_event(pcm(1000, 10)))
        await wait_until(lambda: _user_audio(call), "alice's audio")
        assert call.rtc.audio_stream(first.track).closed
        assert not call.rtc.audio_stream(second.track).closed

    assert call.recorded("on_audio_track_unsubscribed") == []


@pytest.mark.asyncio
async def test_late_unsubscribe_of_a_replaced_audio_track_keeps_the_new_stream():
    call = LiveKitCall(audio_in_enabled=True)

    async with call.running():
        old = await call.subscribe("alice")
        new = await call.subscribe("alice")
        call.unsubscribe(old)
        await call.settle()
        assert not call.rtc.audio_stream(new.track).closed
        assert call.recorded("on_audio_track_unsubscribed") == []

        call.unsubscribe(new)
        await wait_until(lambda: call.recorded("on_audio_track_unsubscribed"), "the unsubscribe")
        assert call.rtc.audio_stream(new.track).closed

    assert call.recorded("on_audio_track_unsubscribed") == [("alice",)]


@pytest.mark.asyncio
async def test_unsubscribe_without_subscribe_is_reported():
    call = LiveKitCall(audio_in_enabled=True)

    async with call.running():
        call.unsubscribe(
            Subscription(
                track=FakeTrack(sid="TR_unknown", kind=AUDIO),
                publication=FakePublication(sid="TR_unknown", kind=AUDIO),
                participant=call.participant("alice"),
            )
        )
        await wait_until(lambda: call.recorded("on_audio_track_unsubscribed"), "the unsubscribe")

    assert call.recorded("on_audio_track_unsubscribed") == [("alice",)]
    assert call.errors() == []


def _magnitude(audio: bytes, hz: float, sample_rate: int) -> float:
    values = samples(audio).astype(np.float64)
    spectrum = np.abs(np.fft.rfft(values * np.hanning(len(values))))
    return float(spectrum[int(round(hz * len(values) / sample_rate))])


@pytest.mark.asyncio
async def test_each_participant_keeps_only_their_own_audio():
    """Participants speaking at once are resampled apart, so neither hears the other."""
    tones = {"alice": 440.0, "bob": 1000.0}
    call = LiveKitCall(audio_in_enabled=True, audio_in_sample_rate=16000)

    def tone(hz: float, index: int) -> bytes:
        t = (np.arange(480) + index * 480) / 48000
        return (8000 * np.sin(2 * np.pi * hz * t)).astype(np.int16).tobytes()

    def heard(who: str) -> bytes:
        return b"".join(f.audio for f in _user_audio(call) if f.user_id == who)

    async with call.running():
        streams = {who: call.rtc.audio_stream((await call.subscribe(who)).track) for who in tones}
        for i in range(100):  # 1 s from each, interleaved
            for who, hz in tones.items():
                await streams[who].send(audio_event(tone(hz, i)))
        await wait_until(
            lambda: all(len(heard(who)) >= 0.9 * 32000 for who in tones), "the participants"
        )

    for who, other in (("alice", "bob"), ("bob", "alice")):
        audio = heard(who)[len(heard(who)) // 4 :]  # past the resampler's start-up
        leaked = _magnitude(audio, tones[other], 16000) / _magnitude(audio, tones[who], 16000)
        assert leaked < 0.01, f"{who}'s audio carries {other}'s voice ({leaked:.0%})"


@pytest.mark.asyncio
async def test_a_returning_participant_gets_a_fresh_resampler():
    """A resampler handles one pair of rates, so a participant who returns at another rate needs a new one."""
    call = LiveKitCall(audio_in_enabled=True, audio_in_sample_rate=16000)

    async with call.running():
        first = await call.subscribe("alice")
        await call.rtc.audio_stream(first.track).send(audio_event(pcm(1000, 10)))
        await wait_until(lambda: _user_audio(call), "alice's audio")
        call.unsubscribe(first)
        await wait_until(lambda: call.recorded("on_audio_track_unsubscribed"), "the unsubscribe")

        second = await call.subscribe("alice")
        count = len(_user_audio(call))
        await call.rtc.audio_stream(second.track).send(audio_event(pcm(1000, 10, 24000), 24000))
        await wait_until(lambda: len(_user_audio(call)) > count, "alice's audio at 24 kHz")

    assert call.errors() == []


async def _send_two_participants(call: LiveKitCall):
    """Send one second of 10 ms frames from alice (1000) and bob (2000), interleaved."""
    alice = call.rtc.audio_stream((await call.subscribe("alice")).track)
    bob = call.rtc.audio_stream((await call.subscribe("bob")).track)
    for _ in range(100):
        await alice.send(audio_event(pcm(1000, 10)))
        await bob.send(audio_event(pcm(2000, 10)))


@pytest.mark.asyncio
async def test_user_tracks_push_each_participants_audio():
    call = LiveKitCall(audio_in_enabled=True, audio_in_sample_rate=16000)

    async with call.running():
        await _send_two_participants(call)
        await wait_until(lambda: len(_user_audio(call)) >= 190, "the participants' audio")

    assert _mixed_audio(call) == []
    assert {frame.user_id for frame in _user_audio(call)} == {"alice", "bob"}


@pytest.mark.asyncio
async def test_mixed_audio_is_one_real_time_stream():
    call = LiveKitCall(
        audio_in_enabled=True, audio_in_sample_rate=16000, audio_in_user_tracks=False
    )

    def mixed() -> bytes:
        return b"".join(frame.audio for frame in _mixed_audio(call))

    async with call.running():
        await _send_two_participants(call)
        await wait_until(lambda: len(mixed()) >= 0.9 * 32000, "the mixed audio")

    assert _user_audio(call) == []
    assert all(frame.sample_rate == 16000 for frame in _mixed_audio(call))
    # One second from each of two participants is one second of audio, not two
    # (less what the resampler still holds).
    assert len(mixed()) / 2 / 16000 <= 1.0
    # The middle of the stream carries both participants' audio.
    middle = samples(mixed())[4000:12000]
    assert np.all(np.abs(middle - 3000) <= 3)


class _Mixing:
    """Mixed audio input at 48 kHz, so the mix comes out unresampled."""

    def __init__(self):
        self.call = LiveKitCall(
            audio_in_enabled=True, audio_in_sample_rate=48000, audio_in_user_tracks=False
        )
        self.streams = {}

    async def join(self, *identities: str):
        """Subscribe to participants, who send an empty frame so the mix waits for them."""
        for identity in identities:
            track = (await self.call.subscribe(identity)).track
            self.streams[identity] = self.call.rtc.audio_stream(track)
            await self.send(identity, b"")

    async def send(self, identity: str, audio: bytes):
        await self.streams[identity].send(audio_event(audio))

    async def chunks(self, count: int) -> list[tuple[int, set[int]]]:
        """Wait for ``count`` mixed chunks, returning each one's length and sample values."""
        await wait_until(lambda: len(_mixed_audio(self.call)) >= count, "the mixed audio")
        return [(len(f.audio), set(samples(f.audio).tolist())) for f in _mixed_audio(self.call)]


@pytest.mark.asyncio
async def test_a_single_participant_passes_through_in_chunks():
    mixing = _Mixing()

    async with mixing.call.running():
        await mixing.join("alice")
        await mixing.send("alice", pcm(100, 30))
        chunks = await mixing.chunks(3)

    assert chunks == [(CHUNK_BYTES, {100})] * 3


@pytest.mark.asyncio
async def test_partial_chunks_are_held_until_complete():
    mixing = _Mixing()

    async with mixing.call.running():
        await mixing.join("alice")
        await mixing.send("alice", pcm(100, 5))
        await mixing.send("alice", pcm(100, 5))
        chunks = await mixing.chunks(1)

    assert chunks == [(CHUNK_BYTES, {100})]


@pytest.mark.asyncio
async def test_participants_are_summed_and_keep_real_time():
    mixing = _Mixing()

    async with mixing.call.running():
        await mixing.join("alice", "bob")
        for _ in range(100):  # one second of 10 ms frames from each participant
            await mixing.send("alice", pcm(1000, 10))
            await mixing.send("bob", pcm(2000, 10))
        chunks = await mixing.chunks(100)

    assert chunks == [(CHUNK_BYTES, {3000})] * 100


@pytest.mark.asyncio
async def test_the_mix_waits_for_every_participant():
    mixing = _Mixing()

    async with mixing.call.running():
        await mixing.join("alice", "bob")
        await mixing.send("alice", pcm(1000, 30))
        await mixing.send("bob", pcm(2000, 30))
        chunks = await mixing.chunks(3)

    assert chunks == [(CHUNK_BYTES, {3000})] * 3


@pytest.mark.asyncio
async def test_a_participant_who_stops_sending_is_left_out():
    mixing = _Mixing()

    async with mixing.call.running():
        await mixing.join("alice", "bob")
        # Bob is quiet: alice's audio waits for him until 50 ms is buffered,
        # then comes out on its own, and keeps pace without him after that.
        await mixing.send("alice", pcm(1000, 40))
        await mixing.send("alice", pcm(1000, 10))
        await mixing.chunks(5)
        await mixing.send("alice", pcm(1000, 10))
        await mixing.chunks(6)
        # Bob's audio is mixed in again as soon as it arrives.
        await mixing.send("bob", pcm(2000, 10))
        await mixing.send("alice", pcm(1000, 10))
        chunks = await mixing.chunks(7)

    assert chunks == [(CHUNK_BYTES, {1000})] * 6 + [(CHUNK_BYTES, {3000})]


@pytest.mark.asyncio
async def test_mixed_samples_are_clipped():
    mixing = _Mixing()

    async with mixing.call.running():
        await mixing.join("alice", "bob")
        await mixing.send("alice", pcm(30000, 10))
        await mixing.send("bob", pcm(30000, 10))
        chunks = await mixing.chunks(1)

    assert chunks == [(CHUNK_BYTES, {32767})]


# Video input


@pytest.mark.asyncio
async def test_video_input_disabled_opens_no_stream():
    call = LiveKitCall(video_in_enabled=False)

    async with call.running():
        await call.subscribe("alice", VIDEO, CAMERA)

    assert call.rtc.video_streams == []
    assert call.recorded("on_video_track_subscribed") == [("alice",)]


@pytest.mark.asyncio
async def test_video_track_is_received_as_user_images():
    call = LiveKitCall(video_in_enabled=True)

    async with call.running():
        alice = await call.subscribe("alice", VIDEO, CAMERA)
        await call.rtc.video_stream(alice.track).send(video_event(2, 2))
        await wait_until(lambda: _images(call), "alice's video")

    assert len(call.rtc.video_streams) == 1
    assert call.recorded("on_video_track_subscribed") == [("alice",)]
    (image,) = _images(call)
    assert (image.user_id, image.transport_source) == ("alice", "camera")
    assert (image.size, image.format, len(image.image)) == ((2, 2), "RGB", 12)


@pytest.mark.asyncio
async def test_camera_and_screen_share_are_received_side_by_side():
    call = LiveKitCall(video_in_enabled=True)

    async with call.running():
        camera = await call.subscribe("alice", VIDEO, CAMERA)
        screen = await call.subscribe("alice", VIDEO, SCREEN)
        await call.rtc.video_stream(camera.track).send(video_event())
        await call.rtc.video_stream(screen.track).send(video_event())
        await wait_until(lambda: len(_images(call)) == 2, "both sources")

    assert [image.transport_source for image in _images(call)] == ["camera", "screenVideo"]


@pytest.mark.asyncio
async def test_video_without_a_source_is_the_camera():
    call = LiveKitCall(video_in_enabled=True)

    async with call.running():
        alice = await call.subscribe("alice", VIDEO)
        await call.rtc.video_stream(alice.track).send(video_event())
        await wait_until(lambda: _images(call), "alice's video")

    assert _images(call)[0].transport_source == "camera"


@pytest.mark.asyncio
async def test_stopping_the_screen_share_keeps_the_camera():
    call = LiveKitCall(video_in_enabled=True)

    async with call.running():
        camera = await call.subscribe("alice", VIDEO, CAMERA)
        screen = await call.subscribe("alice", VIDEO, SCREEN)
        call.unsubscribe(screen)
        await wait_until(lambda: call.recorded("on_video_track_unsubscribed"), "the unsubscribe")
        await call.rtc.video_stream(camera.track).send(video_event())
        await wait_until(lambda: _images(call), "alice's camera")
        results = await call.request_image("alice", "screenVideo")
        assert call.rtc.video_stream(screen.track).closed
        assert not call.rtc.video_stream(camera.track).closed

    assert call.recorded("on_video_track_unsubscribed") == [("alice",)]
    assert results == [{"error": "alice isn't sending screenVideo video."}]


@pytest.mark.asyncio
async def test_late_unsubscribe_of_a_replaced_video_track_keeps_the_new_stream():
    call = LiveKitCall(video_in_enabled=True)

    async with call.running():
        old = await call.subscribe("alice", VIDEO, CAMERA)
        new = await call.subscribe("alice", VIDEO, CAMERA)
        call.unsubscribe(old)
        await call.settle()
        assert call.rtc.video_stream(old.track).closed
        assert not call.rtc.video_stream(new.track).closed
        assert call.recorded("on_video_track_unsubscribed") == []

        call.unsubscribe(new)
        await wait_until(lambda: call.recorded("on_video_track_unsubscribed"), "the unsubscribe")
        assert call.rtc.video_stream(new.track).closed


@pytest.mark.asyncio
async def test_muted_camera_answers_waiting_requests_and_sends_no_video():
    call = LiveKitCall(video_in_enabled=True)

    async with call.running():
        alice = await call.subscribe("alice", VIDEO, CAMERA)
        waiting = await call.request_image("alice")
        assert waiting == []
        alice.publication.muted = True
        call.fire("track_muted", alice.participant, alice.publication)
        await wait_until(lambda: waiting, "the waiting request")
        results = await call.request_image("alice")

    assert waiting == [{"error": "alice stopped sending camera video."}]
    assert results == [{"error": "alice isn't sending camera video."}]


@pytest.mark.asyncio
async def test_every_frame_of_every_source_without_video_in_sources():
    call = LiveKitCall(video_in_enabled=True)

    async with call.running():
        camera = call.rtc.video_stream((await call.subscribe("alice", VIDEO, CAMERA)).track)
        screen = call.rtc.video_stream((await call.subscribe("alice", VIDEO, SCREEN)).track)
        for _ in range(3):
            await camera.send(video_event())
            await screen.send(video_event())
        await wait_until(lambda: len(_images(call)) == 6, "every frame")

    assert [image.transport_source for image in _images(call)] == ["camera", "screenVideo"] * 3


@pytest.mark.asyncio
async def test_only_listed_sources_with_video_in_sources():
    call = LiveKitCall(
        video_in_enabled=True, video_in_sources={"screenVideo": VideoInSourceParams()}
    )

    async with call.running():
        camera = call.rtc.video_stream((await call.subscribe("alice", VIDEO, CAMERA)).track)
        screen = call.rtc.video_stream((await call.subscribe("alice", VIDEO, SCREEN)).track)
        await camera.send(video_event())
        await screen.send(video_event())
        await wait_until(lambda: _images(call), "the screen share")

    assert [image.transport_source for image in _images(call)] == ["screenVideo"]


@pytest.mark.asyncio
async def test_explicit_capture_takes_precedence():
    call = LiveKitCall(video_in_enabled=True, video_in_sources={"camera": VideoInSourceParams()})

    async with call.running():
        await call.transport.capture_participant_video(
            "alice", video_source="camera", on_request_only=True
        )
        camera = call.rtc.video_stream((await call.subscribe("alice", VIDEO, CAMERA)).track)
        await camera.send(video_event(), video_event(), video_event())
        await call.request_image("alice")
        await camera.send(video_event())
        await wait_until(lambda: _images(call), "the requested frame")

    (image,) = _images(call)
    assert image.request is not None


@pytest.mark.asyncio
async def test_request_answered_by_the_next_frame():
    call = LiveKitCall(
        video_in_enabled=True,
        video_in_sources={
            "camera": VideoInSourceParams(on_request_only=True),
            "screenVideo": VideoInSourceParams(framerate=1),
        },
    )

    async def frame_then_screen(camera, screen):
        """Send a camera frame a second later, then a screen frame that shows it was handled."""
        call.clock.advance(1)
        await camera.send(video_event())
        count = len(_images(call))
        await screen.send(video_event())
        await wait_until(lambda: len(_images(call)) > count, "the screen frame")

    async with call.running():
        camera = call.rtc.video_stream((await call.subscribe("alice", VIDEO, CAMERA)).track)
        screen = call.rtc.video_stream((await call.subscribe("alice", VIDEO, SCREEN)).track)
        await call.request_image("alice", text="What is this?")
        await frame_then_screen(camera, screen)
        await frame_then_screen(camera, screen)

    assert [(image.transport_source, image.text) for image in _images(call)] == [
        ("camera", "What is this?"),
        ("screenVideo", None),
        ("screenVideo", None),
    ]
    assert _images(call)[0].request is not None


@pytest.mark.asyncio
async def test_request_without_a_track_completes_with_an_error():
    call = LiveKitCall(video_in_enabled=True)

    async with call.running():
        results = await call.request_image("alice", "screenVideo")

    assert results == [{"error": "alice isn't sending screenVideo video."}]


@pytest.mark.asyncio
async def test_request_after_the_track_stopped_completes_with_an_error():
    call = LiveKitCall(
        video_in_enabled=True, video_in_sources={"screenVideo": VideoInSourceParams()}
    )

    async with call.running():
        screen = await call.subscribe("alice", VIDEO, SCREEN)
        await call.rtc.video_stream(screen.track).send(video_event())
        await wait_until(lambda: _images(call), "the screen share")
        call.unsubscribe(screen)
        await wait_until(lambda: call.recorded("on_video_track_unsubscribed"), "the unsubscribe")
        results = await call.request_image("alice", "screenVideo")

    assert results == [{"error": "alice isn't sending screenVideo video."}]


@pytest.mark.asyncio
async def test_waiting_request_is_answered_when_its_track_stops():
    call = LiveKitCall(
        video_in_enabled=True,
        video_in_sources={"screenVideo": VideoInSourceParams(on_request_only=True)},
    )

    async with call.running():
        await call.transport.capture_participant_video("alice", None, "screenVideo")
        screen = await call.subscribe("alice", VIDEO, SCREEN)
        results = await call.request_image("alice", "screenVideo")
        assert results == []
        call.unsubscribe(screen)
        await wait_until(lambda: results, "the waiting request")

        # The source stays captured as it was, so its frames pass again once it's back.
        again = await call.subscribe("alice", VIDEO, SCREEN)
        await call.rtc.video_stream(again.track).send(video_event(), video_event())
        await wait_until(lambda: len(_images(call)) == 2, "the screen share")

    assert results == [{"error": "alice stopped sending screenVideo video."}]


@pytest.mark.asyncio
async def test_waiting_request_is_answered_when_the_participant_leaves():
    call = LiveKitCall(video_in_enabled=True)

    async with call.running():
        call.join("alice")
        await call.subscribe("alice", VIDEO, CAMERA)
        results = await call.request_image("alice")
        assert results == []
        call.leave("alice")
        await wait_until(lambda: results, "the waiting request")

    assert results == [{"error": "alice left."}]


@pytest.mark.asyncio
async def test_a_participant_who_leaves_is_forgotten():
    call = LiveKitCall(video_in_enabled=True)

    async with call.running():
        await call.transport.capture_participant_video("alice", 1, "camera")
        call.join("alice")
        camera = await call.subscribe("alice", VIDEO, CAMERA)
        call.leave("alice")
        await wait_until(lambda: call.recorded("on_participant_disconnected"), "alice leaving")

        # Without the 1 fps capture, every frame passes.
        await call.rtc.video_stream(camera.track).send(video_event(), video_event(), video_event())
        await wait_until(lambda: len(_images(call)) == 3, "every frame")


@pytest.mark.asyncio
async def test_waiting_requests_are_answered_when_the_room_disconnects():
    call = LiveKitCall(video_in_enabled=True)

    async with call.running():
        await call.subscribe("alice", VIDEO, CAMERA)
        results = await call.request_image("alice")
        assert results == []
        call.fire("disconnected", rtc.DisconnectReason.SERVER_SHUTDOWN)
        await wait_until(lambda: results, "the waiting request")

    assert results == [{"error": "The bot left the room."}]


def test_screen_in_capability():
    transport = LiveKitTransport(
        URL,
        TOKEN,
        ROOM_NAME,
        params=LiveKitParams(
            video_in_enabled=True, video_in_sources={"screenVideo": VideoInSourceParams()}
        ),
    )
    assert transport.input().capabilities.screen_in


# Video output


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "color_format, buffer_type, bytes_per_pixel",
    [
        ("RGB", rtc.VideoBufferType.RGB24, 3),
        ("RGBA", rtc.VideoBufferType.RGBA, 4),
        ("BGRA", rtc.VideoBufferType.BGRA, 4),
        ("ARGB", rtc.VideoBufferType.ARGB, 4),
    ],
)
async def test_video_frames_are_converted_and_published(color_format, buffer_type, bytes_per_pixel):
    call = LiveKitCall(video_out_enabled=True, video_out_width=4, video_out_height=4)
    image = bytes(range(4 * 4 * bytes_per_pixel))

    async with call.running():
        written = await call.transport.output().write_frame(
            OutputImageRawFrame(image=image, size=(4, 4), format=color_format)
        )

    assert written
    ((frame,),) = [source.frames for source in call.rtc.video_sources]
    assert (frame.width, frame.height, frame.type) == (4, 4, buffer_type)
    assert bytes(frame.data) == image


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "image, color_format",
    [(bytes(16), "I420"), (bytes(10), "RGB")],
    ids=["unsupported_format", "wrong_length"],
)
async def test_unpublishable_video_frames_are_rejected(image, color_format):
    call = LiveKitCall(video_out_enabled=True, video_out_width=4, video_out_height=4)
    frame = OutputImageRawFrame(image=image, size=(4, 4), format=color_format)

    async with call.running():
        with patch("pipecat.transports.livekit.transport.logger") as log:
            assert not await call.transport.output().write_frame(frame)
            assert not await call.transport.output().write_frame(frame)

    (source,) = call.rtc.video_sources
    assert source.frames == []
    expected_errors = 1 if color_format == "I420" else 2
    assert log.error.call_count == expected_errors


@pytest.mark.asyncio
async def test_video_frames_without_video_out_are_not_published():
    call = LiveKitCall(video_out_enabled=False)

    async with call.running():
        written = await call.transport.output().write_frame(
            OutputImageRawFrame(image=bytes(3), size=(1, 1), format="RGB")
        )

    assert not written
    assert call.rtc.video_sources == []


@pytest.mark.asyncio
async def test_audio_frames_are_published_to_the_audio_source():
    call = LiveKitCall(audio_out_sample_rate=16000)

    async with call.running():
        written = await call.transport.output().write_frame(
            OutputAudioRawFrame(audio=pcm(500, 10, 16000), sample_rate=16000, num_channels=1)
        )

    assert written
    ((frame,),) = [source.frames for source in call.rtc.audio_sources]
    assert (frame.sample_rate, frame.num_channels, frame.samples_per_channel) == (16000, 1, 160)
    assert set(samples(frame.data.tobytes()).tolist()) == {500}


@pytest.fixture
def audio_clock():

    clock = FakeClock()

    async def sleep(delay):
        clock.advance(delay)

    with (
        patch("pipecat.transports.livekit.transport.time", clock, create=True),
        patch("pipecat.transports.livekit.transport.asyncio", wraps=asyncio) as scheduler,
    ):
        scheduler.sleep = sleep
        yield clock, scheduler


@pytest.mark.asyncio
async def test_sample_clock_across_queue_clears(audio_clock):
    clock, _ = audio_clock
    call = LiveKitCall(audio_out_sample_rate=24000, audio_out_sample_clock=True)
    frame = OutputAudioRawFrame(bytes(960), 24000, 1)
    async with call.running():
        (source,) = call.rtc.audio_sources
        start = queued_until = clock.now

        async def capture(audio):
            nonlocal queued_until
            duration = audio.samples_per_channel / audio.sample_rate
            queued_until = max(clock.now, queued_until) + duration
            clock.now = max(clock.now, queued_until - source.queue_size_ms / 1000)

        source.capture_frame = capture
        for i in range(6000):
            if i % 500 == 250:
                await call.send(InterruptionFrame())
                assert source.cleared == i // 500 + 1
                queued_until = clock.now
            assert await call.transport.output().write_frame(frame)
            assert clock.now - start == pytest.approx(i * 0.02, abs=1e-6)


@pytest.mark.asyncio
async def test_sample_clock_restarts_after_idle(audio_clock):
    clock, _ = audio_clock
    call = LiveKitCall(
        audio_out_sample_rate=24000, audio_out_channels=2, audio_out_sample_clock=True
    )
    frame = OutputAudioRawFrame(bytes(1920), 24000, 2)
    async with call.running():
        output = call.transport.output()
        assert await output.write_frame(frame)
        clock.advance(1)
        restart = clock.now
        assert await output.write_frame(frame)
        assert clock.now == restart
        assert await output.write_frame(frame)
        assert clock.now - restart == pytest.approx(0.02)


@pytest.mark.asyncio
async def test_sample_clock_cancelled_wait(audio_clock):
    clock, scheduler = audio_clock
    call = LiveKitCall(audio_out_sample_rate=24000, audio_out_sample_clock=True)
    frame = OutputAudioRawFrame(bytes(960), 24000, 1)
    async with call.running():
        output = call.transport.output()
        start = clock.now
        assert await output.write_frame(frame)
        with patch.object(scheduler, "sleep", side_effect=asyncio.CancelledError):
            with pytest.raises(asyncio.CancelledError):
                await output.write_frame(frame)
        assert await output.write_frame(frame)
        assert clock.now - start == pytest.approx(0.02)
        assert len(call.rtc.audio_sources[0].frames) == 2


@pytest.mark.asyncio
async def test_sample_clock_disabled_by_default(audio_clock):
    clock, _ = audio_clock
    assert LiveKitParams().audio_out_sample_clock is False
    call = LiveKitCall(audio_out_sample_rate=24000)
    frame = OutputAudioRawFrame(bytes(960), 24000, 1)
    async with call.running():
        start = clock.now
        for _ in range(3):
            assert await call.transport.output().write_frame(frame)
        assert clock.now == start
