#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

import asyncio
import unittest
from collections.abc import Coroutine
from types import SimpleNamespace
from unittest.mock import ANY, AsyncMock, MagicMock, call, patch

from pydantic import ValidationError

from pipecat.frames.frames import StartFrame, UserImageRawFrame, UserImageRequestFrame
from pipecat.transports import base_input
from pipecat.transports.base_transport import TransportParams, VideoInSourceParams
from pipecat.transports.video_in_sampler import JITTER_TOLERANCE_SECS


class TestVideoInSourcesParams(unittest.TestCase):
    def test_defaults_to_no_sources(self):
        self.assertEqual(TransportParams().video_in_sources, {})

    def test_sources_keyed_by_source(self):
        params = TransportParams(
            video_in_enabled=True,
            video_in_sources={
                "camera": VideoInSourceParams(on_request_only=True),
                "screenVideo": VideoInSourceParams(framerate=1),
            },
        )
        self.assertTrue(params.video_in_sources["camera"].on_request_only)
        self.assertEqual(params.video_in_sources["screenVideo"].framerate, 1)

    def test_source_params_from_dict(self):
        params = TransportParams(video_in_enabled=True, video_in_sources={"camera": {}})
        self.assertEqual(params.video_in_sources["camera"], VideoInSourceParams())

    def test_default_framerate(self):
        self.assertEqual(VideoInSourceParams().framerate, 30)

    def test_framerate_below_one_rejected(self):
        with self.assertRaises(ValidationError):
            VideoInSourceParams(framerate=-1)

    def test_zero_framerate_points_to_on_request_only(self):
        with self.assertRaisesRegex(ValidationError, "on_request_only=True"):
            VideoInSourceParams(framerate=0)

    def test_framerate_with_on_request_only_rejected(self):
        with self.assertRaises(ValidationError):
            VideoInSourceParams(framerate=5, on_request_only=True)

    def test_sources_require_video_in_enabled(self):
        with self.assertRaises(ValidationError):
            TransportParams(video_in_sources={"camera": VideoInSourceParams()})

    def test_sources_survive_model_dump(self):
        params = TransportParams(
            video_in_enabled=True, video_in_sources={"screenVideo": VideoInSourceParams()}
        )
        self.assertEqual(TransportParams(**params.model_dump()), params)


class _SamplerClock:
    def __init__(self, now: float, wall_time: float):
        self.now = now
        self.wall_time = wall_time

    def time(self) -> float:
        return self.wall_time

    def monotonic(self) -> float:
        return self.now


def _image_frame() -> UserImageRawFrame:
    return UserImageRawFrame(user_id="peer", image=b"", size=(1, 1), format="RGB")


def _daily_video_frame(buffer: bytes = b"") -> SimpleNamespace:
    return SimpleNamespace(buffer=buffer, width=1, height=1, color_format="RGB")


class _RecordingInput:
    """Records the video frames an input transport pushes and holds the tasks it creates.

    The tasks are kept as coroutines, so a test runs a receive loop by awaiting it.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.pushed: list[UserImageRawFrame] = []
        self.tasks: list[Coroutine] = []

    def create_task(self, coroutine, name=None, context=None) -> asyncio.Task:
        self.tasks.append(coroutine)
        return MagicMock()

    async def push_video_frame(self, frame):
        self.pushed.append(frame)

    def close_tasks(self):
        for task in self.tasks:
            task.close()


def _daily_classes(test: unittest.TestCase):
    try:
        from pipecat.transports.daily import transport
    except Exception as e:
        test.skipTest(f"Daily transport unavailable: {e}")
    return transport


def _smallwebrtc_classes(test: unittest.TestCase):
    try:
        from pipecat.transports.smallwebrtc import transport
    except Exception as e:
        test.skipTest(f"SmallWebRTC transport unavailable: {e}")
    return transport


class _DailyInputTestCase(unittest.IsolatedAsyncioTestCase):
    """A Daily input transport with a fake client, and a clock its samplers read."""

    async def asyncSetUp(self):
        daily = _daily_classes(self)

        class RecordingDailyInput(_RecordingInput, daily.DailyInputTransport):
            pass

        self.participants: dict = {}
        self.client = MagicMock(capture_participant_video=AsyncMock())
        self.client.participants.side_effect = lambda: self.participants
        self.input = RecordingDailyInput(
            MagicMock(), self.client, daily.DailyParams(video_in_enabled=True)
        )
        self.clock = _SamplerClock(0.0, 0.0)
        patcher = patch("pipecat.transports.video_in_sampler.time", self.clock)
        patcher.start()
        self.addCleanup(patcher.stop)

    async def capture(self, framerate: int | None, participant="p1", video_source="camera"):
        """Capture a source; a framerate of 0 captures it on request only."""
        if framerate == 0:
            await self.input.capture_participant_video(
                participant, video_source=video_source, on_request_only=True
            )
        else:
            await self.input.capture_participant_video(participant, framerate, video_source)

    async def request(self, participant="p1", video_source="camera", **kwargs):
        request = UserImageRequestFrame(user_id=participant, video_source=video_source, **kwargs)
        await self.input.request_participant_image(request)
        return request

    async def waiting_request(self, participant="p1", video_source="camera"):
        result_callback = AsyncMock()
        await self.request(participant, video_source, result_callback=result_callback)
        result_callback.assert_not_awaited()
        return result_callback

    async def video_frame(self, participant="p1", video_source="camera", buffer=b""):
        """Deliver a frame as the Daily client does, through the capture callback."""
        callback = self.client.capture_participant_video.await_args.args[1]
        await callback(participant, _daily_video_frame(buffer), video_source)

    async def sample_at(
        self, now: float, wall_time: float | None = None, participant="p1", video_source="camera"
    ) -> tuple[bool, UserImageRequestFrame | None]:
        """Deliver a frame at a time and return whether it was pushed and its request."""
        self.clock.now = now
        self.clock.wall_time = now if wall_time is None else wall_time
        pushed = len(self.input.pushed)
        await self.video_frame(participant, video_source)
        if len(self.input.pushed) == pushed:
            return False, None
        return True, self.input.pushed[-1].request

    async def passed(self, times) -> list[float]:
        return [t for t in times if (await self.sample_at(t))[0]]


class TestVideoInSampling(_DailyInputTestCase):
    """Which frames of a video source an input transport passes on."""

    async def test_none_passes_every_frame(self):
        await self.capture(None)
        self.assertEqual(await self.passed((1.0, 1.01, 1.02)), [1.0, 1.01, 1.02])

    async def test_zero_passes_only_requested_frames(self):
        await self.capture(0)
        self.assertFalse((await self.sample_at(1.0))[0])
        request = await self.request()
        self.assertEqual(await self.sample_at(1.1), (True, request))
        self.assertFalse((await self.sample_at(1.2))[0])

    async def test_wall_clock_rollback_does_not_delay_frames(self):
        await self.capture(1)
        self.assertEqual(await self.sample_at(100.0, 1000.0), (True, None))
        self.assertEqual(await self.sample_at(101.0, 901.0), (True, None))
        self.assertEqual(await self.sample_at(101.2, 901.2), (False, None))
        self.assertEqual(await self.sample_at(102.0, 902.0), (True, None))

    async def test_wall_clock_forward_jump_does_not_release_early_frame(self):
        await self.capture(1)
        self.assertEqual(await self.sample_at(100.0, 1000.0), (True, None))
        self.assertEqual(await self.sample_at(100.2, 2000.0), (False, None))
        self.assertEqual(await self.sample_at(101.0, 2000.8), (True, None))

    async def test_request_after_wall_clock_rollback_restarts_schedule(self):
        await self.capture(1)
        self.assertTrue((await self.sample_at(100.0, 1000.0))[0])
        request = await self.request()
        self.assertEqual(await self.sample_at(100.2, 900.2), (True, request))
        self.assertEqual(await self.sample_at(101.0, 1901.0), (False, None))
        self.assertEqual(await self.sample_at(101.2, 801.2), (True, None))

    async def test_nonperiodic_modes_do_not_read_a_clock(self):
        clock = MagicMock()
        clock.time.side_effect = AssertionError("wall clock read")
        clock.monotonic.side_effect = AssertionError("monotonic clock read")
        with patch("pipecat.transports.video_in_sampler.time", clock):
            for participant, framerate in (("p1", None), ("p2", 0)):
                with self.subTest(framerate=framerate):
                    await self.capture(framerate, participant)
                    pushed = framerate is None
                    await self.video_frame(participant)
                    self.assertEqual(len(self.input.pushed), pushed)
                    request = await self.request(participant)
                    await self.video_frame(participant)
                    self.assertIs(self.input.pushed[-1].request, request)
                    self.input.pushed.clear()
                    await self.video_frame(participant)
                    self.assertEqual(len(self.input.pushed), pushed)
                    self.input.pushed.clear()

    async def test_early_frames_do_not_accumulate_schedule_drift(self):
        await self.capture(1)
        self.assertTrue((await self.sample_at(100.0))[0])
        for i in range(1, 101):
            self.assertFalse((await self.sample_at(100 + i - 0.08))[0])
            self.assertTrue((await self.sample_at(100 + i - 0.04))[0])

    async def test_framerate_below_input_rate(self):
        # A 30 fps stream sampled at 5 fps for ten seconds.
        await self.capture(5)
        times = [10 + i / 30 for i in range(300)]
        passed = await self.passed(times)
        self.assertAlmostEqual(len(passed) / 10, 5, delta=0.1)
        # Every gap after the first is within a stream frame of the interval.
        gaps = [b - a for a, b in zip(passed[1:], passed[2:])]
        self.assertTrue(all(abs(gap - 0.2) < 1 / 30 for gap in gaps), gaps)

    async def test_framerate_at_input_rate_passes_every_frame(self):
        # A slightly slow 30 fps stream with jitter, sampled at 30 fps.
        await self.capture(30)
        times, t = [], 10.0
        for i in range(90):
            t += (1 / 29.5) * (0.8 if i % 2 else 1.2)
            times.append(t)
        self.assertEqual(await self.passed(times), times)

    async def test_next_frame_one_interval_after_the_first(self):
        await self.capture(1)
        times = [10 + i / 30 for i in range(45)]
        passed = await self.passed(times)
        self.assertGreaterEqual(passed[1] - passed[0], 1.0 - JITTER_TOLERANCE_SECS)

    async def test_no_close_frames_after_a_late_frame(self):
        # At 1 fps, the stream pauses for 1.2 s after a frame is passed on, so
        # the next frame arrives late but not long enough for a stall.
        await self.capture(1)
        times = [10 + i / 30 for i in range(31)] + [11.2 + i / 30 for i in range(60)]
        passed = await self.passed(times)
        gaps = [b - a for a, b in zip(passed, passed[1:])]
        self.assertTrue(all(gap >= 1.0 - JITTER_TOLERANCE_SECS for gap in gaps), gaps)

    async def test_request_answered_between_due_frames(self):
        await self.capture(1)
        await self.sample_at(10.0)
        request = await self.request()
        self.assertEqual(await self.sample_at(10.2), (True, request))
        # The schedule restarts from the request: nothing until a second later.
        self.assertFalse((await self.sample_at(11.0))[0])
        self.assertTrue((await self.sample_at(11.2))[0])

    async def test_no_burst_after_a_stall(self):
        await self.capture(1)
        times = [10 + i / 30 for i in range(30)] + [20 + i / 30 for i in range(30)]
        passed = await self.passed(times)
        # One frame when the stream resumes, then the next an interval later.
        self.assertEqual(len([t for t in passed if 20 <= t < 20.9]), 1)

    async def test_requests_answered_in_order(self):
        await self.capture(0)
        first = await self.request()
        second = await self.request()
        self.assertIs((await self.sample_at(1.0))[1], first)
        self.assertIs((await self.sample_at(1.1))[1], second)

    async def test_framerate_can_change(self):
        await self.capture(None)
        await self.capture(0)
        self.assertFalse((await self.sample_at(1.0))[0])


class TestVideoInSamplingBySource(_DailyInputTestCase):
    """Each participant's video sources are sampled on their own."""

    async def test_periodic_schedules_are_isolated_by_participant_and_source(self):
        await self.capture(1, "p1", "camera")
        await self.capture(2, "p1", "screenVideo")
        await self.capture(1, "p2", "camera")

        self.assertEqual(await self.sample_at(100.0, 1000.0, "p1", "camera"), (True, None))
        self.assertEqual(await self.sample_at(100.2, 1000.2, "p1", "screenVideo"), (True, None))
        self.assertEqual(await self.sample_at(100.2, 1000.2, "p2", "camera"), (True, None))

        request = await self.request("p1", "camera")
        self.assertEqual(await self.sample_at(100.7, 900.7, "p1", "screenVideo"), (True, None))
        self.assertEqual(await self.sample_at(100.7, 900.7, "p2", "camera"), (False, None))
        self.assertEqual(await self.sample_at(100.7, 900.7, "p1", "camera"), (True, request))

        self.assertEqual(await self.sample_at(101.2, 1901.2, "p1", "camera"), (False, None))
        self.assertEqual(await self.sample_at(101.2, 1901.2, "p1", "screenVideo"), (True, None))
        self.assertEqual(await self.sample_at(101.2, 1901.2, "p2", "camera"), (True, None))
        self.assertEqual(await self.sample_at(101.7, 801.7, "p1", "camera"), (True, None))

    async def test_uncaptured_source_is_never_passed_on(self):
        await self.capture(None, "p1", "camera")
        self.assertEqual(await self.sample_at(1.0, None, "p1", "screenVideo"), (False, None))
        self.assertEqual(await self.sample_at(1.0, None, "p2", "camera"), (False, None))

    async def test_request_for_an_uncaptured_source_is_answered_with_an_error(self):
        await self.capture(0, "p1", "camera")
        result_callback = AsyncMock()

        await self.request("p1", "screenVideo", result_callback=result_callback)

        self.assertIn("error", result_callback.await_args.args[0])

    async def test_stopped_source_answers_only_its_requests_and_stays_captured(self):
        await self.capture(0, "p1", "camera")
        await self.capture(0, "p1", "screenVideo")
        camera = await self.waiting_request("p1", "camera")
        screen = await self.waiting_request("p1", "screenVideo")

        stopped = {"camera": {"state": "playable"}, "screenVideo": {"state": "off"}}
        await self.input.update_participant_video({"id": "p1", "media": stopped})

        self.assertIn("stopped", screen.await_args.args[0]["error"])
        camera.assert_not_awaited()
        # The screen share is still captured, so a new request waits for a frame.
        await self.waiting_request("p1", "screenVideo")

    async def test_participant_leaving_and_bot_leaving_answer_waiting_requests(self):
        await self.capture(0, "p1", "camera")
        await self.capture(0, "p2", "camera")
        first = await self.waiting_request("p1")
        second = await self.waiting_request("p2")

        await self.input.remove_participant_video("p1")
        self.assertIn("left", first.await_args.args[0]["error"])
        second.assert_not_awaited()

        await self.input.remove_all_video()
        self.assertIn("left the room", second.await_args.args[0]["error"])

        # No source is captured any more.
        result_callback = AsyncMock()
        await self.request("p2", result_callback=result_callback)
        self.assertIn("No camera video", result_callback.await_args.args[0]["error"])

    async def test_capturing_again_keeps_waiting_requests(self):
        await self.capture(0)
        request = await self.request()

        await self.capture(1)

        self.assertEqual(await self.sample_at(1.0), (True, request))

    async def test_removing_a_participant_stops_sampling_their_sources(self):
        await self.capture(None, "p1", "camera")
        await self.capture(None, "p1", "screenVideo")
        await self.capture(None, "p2", "camera")

        await self.input.remove_participant_video("p1")

        self.assertEqual(await self.sample_at(1.0, None, "p1", "camera"), (False, None))
        self.assertEqual(await self.sample_at(1.0, None, "p1", "screenVideo"), (False, None))
        self.assertTrue((await self.sample_at(1.0, None, "p2", "camera"))[0])


class TestDailyVideoInSampling(_DailyInputTestCase):
    async def test_periodic_video_callback_ignores_wall_clock_jumps(self):
        await self.capture(1)
        for now, wall_time, pushed in (
            (100.0, 1000.0, 1),
            (100.2, 2000.0, 1),
            (101.0, 901.0, 2),
            (101.2, 901.2, 2),
        ):
            self.clock.now, self.clock.wall_time = now, wall_time
            await self.video_frame(buffer=b"pixels")
            self.assertEqual(len(self.input.pushed), pushed)
        for frame in self.input.pushed:
            self.assertEqual(frame.image, b"pixels")
            self.assertEqual(frame.user_id, "p1")
            self.assertEqual(frame.transport_source, "camera")

    async def test_request_answered_by_next_frame(self):
        await self.capture(0)

        await self.video_frame()
        self.assertEqual(self.input.pushed, [])

        request = await self.request(text="what's this?")
        await self.video_frame()

        (frame,) = self.input.pushed
        self.assertIs(frame.request, request)
        self.assertEqual(frame.text, "what's this?")
        self.assertEqual(frame.transport_source, "camera")

    async def test_request_for_uncaptured_participant_is_answered_with_an_error(self):
        await self.capture(0)
        result_callback = AsyncMock()

        await self.request("p2", result_callback=result_callback)

        result_callback.assert_awaited_once()
        self.assertIn("error", result_callback.await_args.args[0])

    async def test_request_for_a_camera_that_is_off(self):
        self.participants["p1"] = {"id": "p1", "media": {"camera": {"state": "off"}}}
        await self.capture(0)
        result_callback = AsyncMock()

        await self.request(result_callback=result_callback)

        self.assertIn("isn't sending", result_callback.await_args.args[0]["error"])

    async def test_waiting_request_when_the_camera_turns_off(self):
        participant = {"id": "p1", "media": {"camera": {"state": "playable"}}}
        self.participants["p1"] = participant
        await self.capture(0)
        result_callback = await self.waiting_request()

        participant["media"]["camera"]["state"] = "off"
        await self.input.update_participant_video(participant)

        self.assertIn("stopped", result_callback.await_args.args[0]["error"])
        # The camera stays captured: once it is back on, a request is answered.
        participant["media"]["camera"]["state"] = "playable"
        request = await self.request()
        await self.video_frame()
        self.assertIs(self.input.pushed[-1].request, request)


class _DailyTransportTestCase(unittest.IsolatedAsyncioTestCase):
    """A Daily transport whose client is a fake, with its callbacks at hand."""

    def daily_transport(self, params):
        daily = _daily_classes(self)
        with patch.object(daily, "DailyTransportClient") as client_cls:
            transport = daily.DailyTransport("https://example.daily.co/room", None, "bot", params)
        self.callbacks = client_cls.call_args.args[4]
        self.client = client_cls.return_value
        self.client.participants.return_value = {}
        self.captured: list = []

        async def capture_participant_video(*args):
            # The real client awaits a subscription update before it captures.
            await asyncio.sleep(0)
            self.captured.append(args)

        self.client.capture_participant_video = AsyncMock(side_effect=capture_participant_video)
        transport.input()
        return transport


class TestDailyVideoInSourcesCapture(_DailyTransportTestCase):
    def daily_params(self, **kwargs):
        return _daily_classes(self).DailyParams(video_in_enabled=True, **kwargs)

    async def test_captures_configured_sources_on_join(self):
        self.daily_transport(
            self.daily_params(
                video_in_sources={
                    "camera": VideoInSourceParams(on_request_only=True),
                    "screenVideo": VideoInSourceParams(framerate=1),
                },
            )
        )

        await self.callbacks.on_participant_joined({"id": "p1"})

        self.assertEqual(
            self.client.capture_participant_video.await_args_list,
            [call("p1", ANY, 0, "camera", "RGB"), call("p1", ANY, 1, "screenVideo", "RGB")],
        )

    async def test_captures_before_event_handlers(self):
        transport = self.daily_transport(
            self.daily_params(video_in_sources={"camera": VideoInSourceParams()})
        )
        seen_by_handler = asyncio.Future()

        @transport.event_handler("on_first_participant_joined")
        async def on_first_participant_joined(transport, participant):
            seen_by_handler.set_result(list(self.captured))

        await self.callbacks.on_participant_joined({"id": "p1"})

        seen = await asyncio.wait_for(seen_by_handler, timeout=1)
        self.assertEqual([args[3] for args in seen], ["camera"])

    async def test_no_sources_captures_nothing(self):
        self.daily_transport(self.daily_params())

        await self.callbacks.on_participant_joined({"id": "p1"})

        self.client.capture_participant_video.assert_not_awaited()

    async def test_participant_leaving_stops_sampling_their_video(self):
        transport = self.daily_transport(self.daily_params())
        await transport.capture_participant_video("p1", on_request_only=True)
        result_callback = AsyncMock()
        await transport.input().request_participant_image(
            UserImageRequestFrame(user_id="p1", result_callback=result_callback)
        )
        result_callback.assert_not_awaited()

        await self.callbacks.on_participant_left({"id": "p1"}, "leftCall")

        self.assertIn("p1 left", result_callback.await_args.args[0]["error"])

    async def test_waiting_requests_when_the_bot_leaves(self):
        transport = self.daily_transport(self.daily_params())
        await transport.capture_participant_video("p1", on_request_only=True)
        result_callback = AsyncMock()
        await transport.input().request_participant_image(
            UserImageRequestFrame(user_id="p1", result_callback=result_callback)
        )

        await self.callbacks.on_call_state_updated("left")

        self.assertIn("left the room", result_callback.await_args.args[0]["error"])


class _SmallWebRTCTestCase(unittest.IsolatedAsyncioTestCase):
    """A SmallWebRTC input transport whose client is a fake."""

    def smallwebrtc_input(self, params=None, enabled=True):
        module = _smallwebrtc_classes(self)

        class RecordingSmallWebRTCInput(_RecordingInput, module.SmallWebRTCInputTransport):
            pass

        self.video_times: list[float] = []
        self.clock = _SamplerClock(0.0, 0.0)
        patcher = patch("pipecat.transports.video_in_sampler.time", self.clock)
        patcher.start()
        self.addCleanup(patcher.stop)

        async def read_video_frame(_video_source):
            for now in self.video_times:
                self.clock.now = self.clock.wall_time = now
                yield _image_frame()

        client = MagicMock(read_video_frame=read_video_frame)
        client.video_source_enabled = lambda video_source: enabled
        input = RecordingSmallWebRTCInput(
            client=client, params=params or TransportParams(video_in_enabled=True)
        )
        self.addCleanup(input.close_tasks)
        return input

    async def receive_video(self, input, times):
        """Run the input's receive task over frames arriving at the given times."""
        (task,) = input.tasks
        self.video_times = list(times)
        await task


class TestSmallWebRTCVideoInSampling(_SmallWebRTCTestCase):
    async def test_unthrottled_source_passes_every_frame(self):
        input = self.smallwebrtc_input()
        await input.capture_participant_media(source="camera", framerate=None)

        await self.receive_video(input, (1.0, 1.1, 1.2))

        self.assertEqual(len(input.pushed), 3)

    async def test_request_rides_on_the_pushed_frame(self):
        input = self.smallwebrtc_input()
        await input.capture_participant_media(source="camera", framerate=0)
        request = UserImageRequestFrame(
            user_id="requester", text="describe", append_to_context=True
        )
        await input.request_participant_image(request)

        await self.receive_video(input, (1.0, 1.1))

        (frame,) = input.pushed
        self.assertIs(frame.request, request)
        self.assertEqual(frame.text, "describe")
        self.assertTrue(frame.append_to_context)
        self.assertEqual(frame.user_id, "peer")

    async def test_waiting_requests_answered_by_successive_frames(self):
        input = self.smallwebrtc_input()
        await input.capture_participant_media(source="camera", framerate=0)
        requests = [UserImageRequestFrame(user_id="a"), UserImageRequestFrame(user_id="b")]
        for request in requests:
            await input.request_participant_image(request)

        await self.receive_video(input, (1.0, 1.1))

        self.assertEqual([f.request for f in input.pushed], requests)

    async def test_request_starts_an_uncaptured_source(self):
        input = self.smallwebrtc_input()
        request = UserImageRequestFrame(user_id="requester")

        await input.request_participant_image(request)

        # The request starts receiving the camera, passing on every frame.
        await self.receive_video(input, (1.0, 1.1, 1.2))
        self.assertEqual([f.request for f in input.pushed], [request, None, None])

    async def test_capture_sets_framerate_without_dropping_requests(self):
        input = self.smallwebrtc_input()
        request = UserImageRequestFrame(user_id="requester")

        await input.request_participant_image(request)
        await input.capture_participant_media(source="camera", framerate=1)

        await self.receive_video(input, (10.0, 10.1, 10.2))
        self.assertEqual([f.request for f in input.pushed], [request])


class _SmallWebRTCTransportTestCase(unittest.IsolatedAsyncioTestCase):
    """A SmallWebRTC transport whose client is a fake, with its callbacks at hand.

    Its input records the captures the transport asks for.
    """

    def smallwebrtc_transport(self, params):
        module = _smallwebrtc_classes(self)
        self.captured: list = []
        captured = self.captured

        class CapturingInput(_RecordingInput, module.SmallWebRTCInputTransport):
            async def capture_participant_media(self, source="camera", framerate=None):
                # Capturing a source awaits, as starting to receive it would.
                await asyncio.sleep(0)
                captured.append(call(source=source, framerate=framerate))

        with (
            patch.object(module, "SmallWebRTCClient") as client_cls,
            patch.object(module, "SmallWebRTCInputTransport", CapturingInput),
        ):
            transport = module.SmallWebRTCTransport(webrtc_connection=MagicMock(), params=params)
            input = transport.input()
        self.callbacks = client_cls.call_args.args[1]
        client_cls.return_value.video_source_enabled = lambda video_source: True
        self.addCleanup(input.close_tasks)
        return transport, input


class TestSmallWebRTCVideoInSourcesCapture(_SmallWebRTCTransportTestCase):
    async def test_captures_configured_sources_on_connect(self):
        params = TransportParams(
            video_in_enabled=True,
            video_in_sources={
                "camera": VideoInSourceParams(on_request_only=True),
                "screenVideo": VideoInSourceParams(framerate=1),
            },
        )
        transport, _ = self.smallwebrtc_transport(params)
        seen_by_handler = asyncio.Future()

        @transport.event_handler("on_client_connected")
        async def on_client_connected(transport, client):
            seen_by_handler.set_result(list(self.captured))

        await self.callbacks.on_client_connected(MagicMock())

        expected = [call(source="camera", framerate=0), call(source="screenVideo", framerate=1)]
        self.assertEqual(self.captured, expected)
        # The sources are captured before the event handlers run.
        self.assertEqual(await asyncio.wait_for(seen_by_handler, timeout=1), expected)

    async def test_unsupported_source_warned_and_not_captured(self):
        params = TransportParams(
            video_in_enabled=True,
            video_in_sources={"camera": VideoInSourceParams(), "microphone": VideoInSourceParams()},
        )
        with patch.object(base_input, "logger") as logger:
            self.smallwebrtc_transport(params)
        logger.warning.assert_called_once()
        self.assertIn("microphone", logger.warning.call_args.args[0])

        await self.callbacks.on_client_connected(MagicMock())
        self.assertEqual(self.captured, [call(source="camera", framerate=30)])

    async def test_no_sources_captures_nothing(self):
        self.smallwebrtc_transport(TransportParams(video_in_enabled=True))

        await self.callbacks.on_client_connected(MagicMock())

        self.assertEqual(self.captured, [])


class TestSmallWebRTCImageRequestsWithoutVideo(_SmallWebRTCTestCase):
    """Image requests that no frame will answer are answered with an error."""

    async def _waiting_request(self, input, video_source="camera"):
        result_callback = AsyncMock()
        request = UserImageRequestFrame(
            user_id="p1", video_source=video_source, result_callback=result_callback
        )
        await input.request_participant_image(request)
        return result_callback

    async def test_request_for_a_source_that_is_off(self):
        input = self.smallwebrtc_input(enabled=False)

        result_callback = await self._waiting_request(input, video_source="screenVideo")

        self.assertIn("isn't sending", result_callback.await_args.args[0]["error"])

    async def test_waiting_request_when_the_source_turns_off(self):
        input = self.smallwebrtc_input()
        result_callback = await self._waiting_request(input, video_source="screenVideo")
        result_callback.assert_not_awaited()

        await input.stop_video("screenVideo")

        self.assertIn("turned off", result_callback.await_args.args[0]["error"])
        # The screen share stays captured, so its frames are still passed on.
        await self.receive_video(input, (1.0,))
        self.assertEqual([f.request for f in input.pushed], [None])

    async def test_waiting_requests_when_the_peer_disconnects(self):
        input = self.smallwebrtc_input()
        result_callback = await self._waiting_request(input)

        await input.remove_all_video()

        self.assertIn("disconnected", result_callback.await_args.args[0]["error"])


class TestSmallWebRTCTrackStatus(_SmallWebRTCTransportTestCase):
    async def test_transport_answers_only_when_video_turns_off(self):
        _, input = self.smallwebrtc_transport(TransportParams(video_in_enabled=True))
        callbacks = {}
        for video_source in ("camera", "screenVideo"):
            callbacks[video_source] = AsyncMock()
            await input.request_participant_image(
                UserImageRequestFrame(
                    user_id="p1",
                    video_source=video_source,
                    result_callback=callbacks[video_source],
                )
            )

        await self.callbacks.on_track_status("camera", True)
        await self.callbacks.on_track_status("microphone", False)
        callbacks["camera"].assert_not_awaited()
        callbacks["screenVideo"].assert_not_awaited()

        await self.callbacks.on_track_status("screenVideo", False)
        callbacks["camera"].assert_not_awaited()
        self.assertIn("turned off", callbacks["screenVideo"].await_args.args[0]["error"])


class TestCaptureParticipantVideo(_SmallWebRTCTransportTestCase):
    """capture_participant_video() takes the same arguments on every transport."""

    async def test_unsupported_transport_warns(self):
        from pipecat.transports import base_transport

        class AudioOnlyTransport(base_transport.BaseTransport):
            def input(self):
                return MagicMock()

            def output(self):
                return MagicMock()

        with patch.object(base_transport, "logger") as logger:
            await AudioOnlyTransport().capture_participant_video("p1")
        logger.warning.assert_called_once()

    async def test_smallwebrtc_takes_the_standard_arguments(self):
        transport, _ = self.smallwebrtc_transport(TransportParams(video_in_enabled=True))

        await transport.capture_participant_video("pc-1", video_source="screenVideo")
        await transport.capture_participant_video("pc-1", 1, "camera")

        self.assertEqual(
            self.captured,
            [
                call(source="screenVideo", framerate=30),
                call(source="camera", framerate=1),
            ],
        )

    async def test_on_request_only_and_deprecated_framerate_zero(self):
        transport, _ = self.smallwebrtc_transport(TransportParams(video_in_enabled=True))

        await transport.capture_participant_video("pc-1", on_request_only=True)
        with self.assertWarns(DeprecationWarning):
            await transport.capture_participant_video("pc-1", 0, "screenVideo")

        self.assertEqual(
            self.captured,
            [
                call(source="camera", framerate=0),
                call(source="screenVideo", framerate=0),
            ],
        )

    async def test_daily_on_request_only(self):
        daily = _daily_classes(self)

        class RecordingDailyInput(_RecordingInput, daily.DailyInputTransport):
            pass

        client = MagicMock(capture_participant_video=AsyncMock())
        input = RecordingDailyInput(MagicMock(), client, daily.DailyParams(video_in_enabled=True))

        await input.capture_participant_video("p1", on_request_only=True)
        with self.assertWarns(DeprecationWarning):
            await input.capture_participant_video("p2", 0)

        self.assertEqual(
            [c.args[2] for c in client.capture_participant_video.await_args_list], [0, 0]
        )
        callback = client.capture_participant_video.await_args.args[1]
        for participant in ("p1", "p2"):
            await callback(participant, _daily_video_frame(), "camera")
        self.assertEqual(input.pushed, [])

    async def test_livekit_on_request_only(self):
        try:
            from pipecat.transports.livekit.transport import LiveKitInputTransport, LiveKitParams
        except Exception as e:
            self.skipTest(f"LiveKitInputTransport unavailable: {e}")

        class RecordingLiveKitInput(_RecordingInput, LiveKitInputTransport):
            pass

        async def next_video_frames():
            for participant in ("p1", "p2"):
                event = MagicMock()
                event.frame.convert.return_value = SimpleNamespace(
                    data=b"\x00\x00\x00", width=1, height=1
                )
                yield event, participant, "camera"

        client = MagicMock(get_next_video_frame=next_video_frames)
        client.video_source_enabled = lambda participant_id, video_source: True
        input = RecordingLiveKitInput(MagicMock(), client, LiveKitParams(video_in_enabled=True))
        self.addCleanup(input.close_tasks)

        await input.capture_participant_video("p1", on_request_only=True)
        with self.assertWarns(DeprecationWarning):
            await input.capture_participant_video("p2", 0)
        await input.start(StartFrame())
        (video_task,) = input.tasks
        await video_task

        # Without image requests, no frame is passed on.
        self.assertEqual(input.pushed, [])

    async def test_smallwebrtc_calls_without_a_participant_keep_their_meaning(self):
        transport, _ = self.smallwebrtc_transport(TransportParams(video_in_enabled=True))

        with self.assertWarns(DeprecationWarning):
            await transport.capture_participant_video(video_source="screenVideo")
        with self.assertWarns(DeprecationWarning):
            await transport.capture_participant_video("camera", 1)

        self.assertEqual(
            self.captured,
            [
                call(source="screenVideo", framerate=None),
                call(source="camera", framerate=1),
            ],
        )


class TestGetClientId(unittest.TestCase):
    """Each transport gets a client's id from the client its events pass."""

    def _transport_cls(self, module, name):
        try:
            return getattr(__import__(module, fromlist=[name]), name)
        except Exception as e:
            self.skipTest(f"{name} unavailable: {e}")

    def test_daily_and_livekit_use_the_client_id(self):
        for module, name in (
            ("pipecat.transports.daily.transport", "DailyTransport"),
            ("pipecat.transports.livekit.transport", "LiveKitTransport"),
        ):
            cls = self._transport_cls(module, name)
            self.assertEqual(cls.get_client_id(MagicMock(), {"id": "User-1234"}), "User-1234")

    def test_smallwebrtc_uses_the_peer_connection_id(self):
        cls = self._transport_cls(
            "pipecat.transports.smallwebrtc.transport", "SmallWebRTCTransport"
        )
        client = SimpleNamespace(pc_id="SmallWebRTCConnection#0-1234")
        self.assertEqual(cls.get_client_id(MagicMock(), client), "SmallWebRTCConnection#0-1234")

    def test_vonage_uses_the_stream_id(self):
        cls = self._transport_cls(
            "pipecat.transports.vonage.video_connector", "VonageVideoConnectorTransport"
        )
        self.assertEqual(cls.get_client_id(MagicMock(), {"streamId": "stream-1"}), "stream-1")

    def test_unsupported_transport_warns(self):
        from pipecat.transports import base_transport

        class AudioOnlyTransport(base_transport.BaseTransport):
            def input(self):
                return MagicMock()

            def output(self):
                return MagicMock()

        with patch.object(base_transport, "logger") as logger:
            client_id = AudioOnlyTransport().get_client_id({"id": "User-1234"})
        self.assertEqual(client_id, "")
        logger.warning.assert_called_once()


if __name__ == "__main__":
    unittest.main()
