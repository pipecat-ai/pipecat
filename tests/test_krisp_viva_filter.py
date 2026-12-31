#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

import asyncio
import contextlib
import os
import unittest
from unittest.mock import patch

import numpy as np

# First: it imports Pipecat's Krisp modules with a stand-in krisp_audio.
from tests.krisp_helpers import install_fake_krisp, model_file  # isort: split

from pipecat.audio.filters.krisp_viva_filter import KrispVivaFilter
from pipecat.frames.frames import (
    FilterEnableFrame,
    Frame,
    InputAudioRawFrame,
    StartFrame,
    TextFrame,
)
from pipecat.observers.base_observer import BaseObserver, FramePushed
from pipecat.processors.frame_processor import FrameDirection
from pipecat.tests.utils import WaitUntilFrame, run_test
from pipecat.transports.base_input import BaseInputTransport
from pipecat.transports.base_transport import TransportParams


def _samples(num_samples: int, start: int = 0) -> np.ndarray:
    """Distinct int16 samples, so a test can tell which ones were processed."""
    return (np.arange(start, start + num_samples) % 20000 - 10000).astype(np.int16)


def _halved(samples: np.ndarray) -> bytes:
    """What the fake noise cancellation makes of the samples."""
    return (samples // 2).tobytes()


class ReadyInputTransport(BaseInputTransport):
    """Input transport that reports itself ready as soon as it starts."""

    async def start(self, frame: StartFrame):
        await super().start(frame)
        await self.set_transport_ready(frame)


class PushedFramesObserver(BaseObserver):
    """Records the frames a processor pushes downstream."""

    def __init__(self, source: BaseInputTransport):
        super().__init__()
        self.source = source
        self.frames: list[Frame] = []

    @property
    def audio(self) -> list[bytes]:
        return [f.audio for f in self.frames if isinstance(f, InputAudioRawFrame)]

    async def on_push_frame(self, data: FramePushed):
        if data.source is self.source and data.direction == FrameDirection.DOWNSTREAM:
            self.frames.append(data.frame)


class TestKrispVivaFilter(unittest.IsolatedAsyncioTestCase):
    """Test suite for KrispVivaFilter audio filter."""

    def setUp(self):
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        self.model_path = stack.enter_context(model_file())
        self.krisp, self.sdk_manager = stack.enter_context(install_fake_krisp(version=(1, 12, 0)))

    def nc_sessions(self):
        return self.krisp.sessions_of("nc")

    async def started_filter(self, sample_rate: int = 16000, **kwargs) -> KrispVivaFilter:
        filter_instance = KrispVivaFilter(model_path=self.model_path, **kwargs)
        await filter_instance.start(sample_rate)
        return filter_instance

    async def test_initialization_with_model_path(self):
        """The filter uses the given model, filtering from the start at full suppression."""
        filter_instance = KrispVivaFilter(model_path=self.model_path)

        # The SDK is acquired in start(), not in the constructor.
        self.assertEqual(self.sdk_manager.get_reference_count(), 0)
        self.assertEqual(self.krisp.sessions, [])

        await filter_instance.start(16000)
        samples = _samples(160)
        self.assertEqual(await filter_instance.filter(samples.tobytes()), _halved(samples))

        [session] = self.nc_sessions()
        self.assertEqual(session.model_path, self.model_path)
        self.assertEqual(session.calls[0][1], 100.0)

    async def test_initialization_with_env_variable(self):
        """Test filter initialization using KRISP_VIVA_FILTER_MODEL_PATH environment variable."""
        with patch.dict(os.environ, {"KRISP_VIVA_FILTER_MODEL_PATH": self.model_path}):
            filter_instance = KrispVivaFilter()

        self.assertEqual(self.sdk_manager.get_reference_count(), 0)
        await filter_instance.start(16000)
        self.assertEqual(self.nc_sessions()[0].model_path, self.model_path)

    async def test_initialization_with_deprecated_env_variable(self):
        """Test that the KRISP_VIVA_MODEL_PATH fallback works and warns."""
        with patch.dict(os.environ, {"KRISP_VIVA_MODEL_PATH": self.model_path}, clear=True):
            with self.assertWarnsRegex(DeprecationWarning, "KRISP_VIVA_MODEL_PATH"):
                filter_instance = KrispVivaFilter()

        await filter_instance.start(16000)
        self.assertEqual(self.nc_sessions()[0].model_path, self.model_path)

    async def test_initialization_without_model_path(self):
        """Test filter initialization fails without model path."""
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(ValueError) as context:
                KrispVivaFilter()

        self.assertIn("Model path", str(context.exception))
        # The SDK is acquired in start(), so a failed constructor holds no reference.
        self.assertEqual(self.sdk_manager.get_reference_count(), 0)
        self.assertFalse(self.sdk_manager.is_initialized())

    async def test_initialization_with_invalid_extension(self):
        """Test filter initialization fails with non-.kef file."""
        with model_file(suffix=".txt") as path:
            with self.assertRaises(Exception) as context:
                KrispVivaFilter(model_path=path)

        self.assertIn(".kef extension", str(context.exception))
        self.assertEqual(self.sdk_manager.get_reference_count(), 0)
        self.assertFalse(self.sdk_manager.is_initialized())

    async def test_initialization_with_nonexistent_file(self):
        """Test filter initialization fails with non-existent model file."""
        with self.assertRaises(FileNotFoundError):
            KrispVivaFilter(model_path="/nonexistent/path/model.kef")

        self.assertEqual(self.sdk_manager.get_reference_count(), 0)
        self.assertFalse(self.sdk_manager.is_initialized())

    async def test_noise_suppression_level_type_follows_sdk_bindings(self):
        """The level is a float for nanobind SDKs (1.11.0 and later) and an int before."""
        for version, level in [((1, 12, 0), 75.5), ((1, 11, 0), 75.5), ((1, 10, 9), 75)]:
            with self.subTest(version=version), install_fake_krisp(version=version) as (krisp, _):
                filter_instance = KrispVivaFilter(
                    model_path=self.model_path, noise_suppression_level=75.5
                )
                await filter_instance.start(16000)
                await filter_instance.filter(_samples(320).tobytes())

                [session] = krisp.sessions_of("nc")
                self.assertEqual([call[1] for call in session.calls], [level, level])
                self.assertEqual([type(call[1]) for call in session.calls], [type(level)] * 2)

    async def test_audio_is_writable_only_for_nanobind_sdks(self):
        """nanobind SDKs get writable frames; pybind11 SDKs get a read-only view."""
        for version, writable in [((1, 11, 0), True), ((1, 10, 0), False)]:
            with self.subTest(version=version), install_fake_krisp(version=version) as (krisp, _):
                filter_instance = KrispVivaFilter(model_path=self.model_path)
                await filter_instance.start(16000)
                await filter_instance.filter(_samples(320).tobytes())

                self.assertEqual(krisp.sessions_of("nc")[0].writable, [writable, writable])

    async def test_start_configures_session_for_each_sample_rate(self):
        """Each supported rate gets a session at that rate, fed 10 ms frames."""
        for sample_rate in [8000, 16000, 24000, 32000, 44100, 48000]:
            with self.subTest(sample_rate=sample_rate):
                filter_instance = await self.started_filter(sample_rate)

                samples = _samples(sample_rate // 100)
                self.assertEqual(await filter_instance.filter(samples.tobytes()), _halved(samples))

                session = self.nc_sessions()[-1]
                self.assertEqual(session.sample_rate, sample_rate)
                self.assertEqual(session.output_sample_rate, sample_rate)
                self.assertEqual(session.frame_duration, 10)
                self.assertEqual(session.model_path, self.model_path)
                self.assertEqual(len(session.calls), 1)
                np.testing.assert_array_equal(session.frames[0], samples)
                await filter_instance.stop()

    async def test_start_with_custom_frame_duration(self):
        """The frame duration sets the session's duration and the frame size."""
        filter_instance = await self.started_filter(16000, frame_duration=20)

        samples = _samples(320)
        self.assertEqual(await filter_instance.filter(samples.tobytes()), _halved(samples))

        [session] = self.nc_sessions()
        self.assertEqual(session.frame_duration, 20)
        self.assertEqual(len(session.calls), 1)

    async def test_start_with_unsupported_sample_rate(self):
        """Test starting filter with an unsupported sample rate raises RuntimeError."""
        filter_instance = KrispVivaFilter(model_path=self.model_path)

        with self.assertRaises(RuntimeError) as context:
            await filter_instance.start(12000)

        self.assertIn("Unsupported sample rate", str(context.exception))
        self.assertEqual(self.nc_sessions(), [])
        # Without a session, audio passes through untouched.
        audio = _samples(160).tobytes()
        self.assertEqual(await filter_instance.filter(audio), audio)

    async def test_start_acquires_sdk_with_api_key(self):
        """start() acquires the SDK, initializing it with the filter's API key."""
        filter_instance = KrispVivaFilter(model_path=self.model_path, api_key="krisp-key")
        self.assertFalse(self.sdk_manager.is_initialized())

        await filter_instance.start(16000)

        self.assertEqual(self.sdk_manager.get_reference_count(), 1)
        self.assertEqual([init[:2] for init in self.krisp.global_inits], [("", "krisp-key")])
        self.assertEqual(len(self.nc_sessions()), 1)

    async def test_stop_releases_session_and_sdk(self):
        """stop() drops the session and the SDK reference; audio then passes through."""
        filter_instance = await self.started_filter()

        await filter_instance.stop()

        [session] = self.nc_sessions()
        self.assertTrue(session.released)
        self.assertEqual(self.sdk_manager.get_reference_count(), 0)
        audio = _samples(160).tobytes()
        self.assertEqual(await filter_instance.filter(audio), audio)
        self.assertEqual(session.calls, [])

    async def test_stop_twice_releases_sdk_once(self):
        """A second stop() doesn't release a reference the filter no longer holds."""
        self.sdk_manager.acquire()
        filter_instance = await self.started_filter()

        await filter_instance.stop()
        await filter_instance.stop()

        self.assertEqual(self.sdk_manager.get_reference_count(), 1)

    async def test_process_frame_enable_and_disable(self):
        """FilterEnableFrame turns filtering off and back on."""
        filter_instance = await self.started_filter()
        samples = _samples(160)

        await filter_instance.process_frame(FilterEnableFrame(enable=False))
        self.assertEqual(await filter_instance.filter(samples.tobytes()), samples.tobytes())

        await filter_instance.process_frame(FilterEnableFrame(enable=True))
        self.assertEqual(await filter_instance.filter(samples.tobytes()), _halved(samples))

        [session] = self.nc_sessions()
        self.assertEqual(len(session.calls), 1)

    async def test_filter_when_disabled(self):
        """Test that filter returns audio unchanged when filtering is disabled."""
        filter_instance = await self.started_filter()
        await filter_instance.process_frame(FilterEnableFrame(enable=False))

        input_audio = b"\x00\x01\x02\x03\x04\x05"
        self.assertEqual(await filter_instance.filter(input_audio), input_audio)
        self.assertEqual(self.nc_sessions()[0].calls, [])

    async def test_filter_with_complete_frame(self):
        """Test filtering audio with exactly one complete frame."""
        filter_instance = await self.started_filter()
        samples = _samples(160)

        output_audio = await filter_instance.filter(samples.tobytes())

        self.assertEqual(output_audio, _halved(samples))
        [session] = self.nc_sessions()
        self.assertEqual(len(session.calls), 1)
        np.testing.assert_array_equal(session.frames[0], samples)

    async def test_filter_with_multiple_frames(self):
        """Test filtering audio with multiple complete frames."""
        filter_instance = await self.started_filter()
        samples = _samples(480)

        output_audio = await filter_instance.filter(samples.tobytes())

        self.assertEqual(output_audio, _halved(samples))
        [session] = self.nc_sessions()
        self.assertEqual(len(session.calls), 3)
        for i, frame in enumerate(session.frames):
            np.testing.assert_array_equal(frame, samples[i * 160 : (i + 1) * 160])

    async def test_filter_with_incomplete_frame(self):
        """Test filtering audio with incomplete frame data."""
        filter_instance = await self.started_filter()

        output_audio = await filter_instance.filter(_samples(100).tobytes())

        self.assertEqual(output_audio, b"")
        self.assertEqual(self.nc_sessions()[0].calls, [])

    async def test_filter_with_buffering(self):
        """Audio short of a frame is kept until the rest of the frame arrives."""
        filter_instance = await self.started_filter()
        samples = _samples(160)

        self.assertEqual(await filter_instance.filter(samples[:100].tobytes()), b"")
        output_audio = await filter_instance.filter(samples[100:].tobytes())

        self.assertEqual(output_audio, _halved(samples))
        [session] = self.nc_sessions()
        self.assertEqual(len(session.calls), 1)
        np.testing.assert_array_equal(session.frames[0], samples)

        # Nothing is left over: the next frame is made of the next samples only.
        next_samples = _samples(160, start=500)
        self.assertEqual(
            await filter_instance.filter(next_samples.tobytes()), _halved(next_samples)
        )
        np.testing.assert_array_equal(session.frames[1], next_samples)

    async def test_filter_with_partial_buffering(self):
        """The remainder past the last complete frame starts the next frame."""
        filter_instance = await self.started_filter()
        samples = _samples(320)

        output_audio = await filter_instance.filter(samples[:250].tobytes())
        self.assertEqual(output_audio, _halved(samples[:160]))

        output_audio = await filter_instance.filter(samples[250:].tobytes())
        self.assertEqual(output_audio, _halved(samples[160:]))

        [session] = self.nc_sessions()
        self.assertEqual(len(session.calls), 2)
        np.testing.assert_array_equal(session.frames[1], samples[160:])

    async def test_filter_raises_processing_errors(self):
        """Test that a processing error is raised for the transport to report."""
        filter_instance = await self.started_filter()
        self.krisp.process_error = RuntimeError("Processing error")

        with self.assertRaisesRegex(RuntimeError, "Processing error"):
            await filter_instance.filter(_samples(160).tobytes())

    async def test_noise_suppression_level_applied(self):
        """Test that noise suppression level is passed to processing."""
        filter_instance = await self.started_filter(noise_suppression_level=75)

        await filter_instance.filter(_samples(160).tobytes())

        self.assertEqual(self.nc_sessions()[0].calls[0][1], 75.0)

    async def test_noise_suppression_level_persists_across_restarts(self):
        """The level set at construction is used again after stop() and start()."""
        filter_instance = await self.started_filter(noise_suppression_level=75)
        await filter_instance.stop()
        await filter_instance.start(16000)

        await filter_instance.filter(_samples(160).tobytes())

        self.assertEqual(self.nc_sessions()[1].calls[0][1], 75.0)

    # ==================== Concurrency Tests ====================

    async def test_concurrent_filter_calls(self):
        """Test that concurrent filter calls are handled safely."""
        filter_instance = await self.started_filter()
        samples = _samples(160)

        results = await asyncio.gather(
            *[filter_instance.filter(samples.tobytes()) for _ in range(10)]
        )

        self.assertEqual(results, [_halved(samples)] * 10)
        self.assertEqual(len(self.nc_sessions()[0].calls), 10)

    async def test_concurrent_enable_disable(self):
        """Each filter call follows the enable frame processed just before it."""
        filter_instance = await self.started_filter()
        samples = _samples(160)

        async def toggle_and_filter(enable: bool):
            await filter_instance.process_frame(FilterEnableFrame(enable=enable))
            return await filter_instance.filter(samples.tobytes())

        results = await asyncio.gather(
            toggle_and_filter(True),
            toggle_and_filter(False),
            toggle_and_filter(True),
            toggle_and_filter(False),
        )

        processed, unprocessed = _halved(samples), samples.tobytes()
        self.assertEqual(results, [processed, unprocessed, processed, unprocessed])
        # The last frame disabled filtering.
        self.assertEqual(await filter_instance.filter(samples.tobytes()), unprocessed)

    async def test_concurrent_start_stop(self):
        """A start and a stop gathered together leave the filter stopped and released."""
        filter_instance = KrispVivaFilter(model_path=self.model_path)

        await asyncio.gather(filter_instance.start(16000), filter_instance.stop())

        [session] = self.nc_sessions()
        self.assertTrue(session.released)
        self.assertEqual(self.sdk_manager.get_reference_count(), 0)

    async def test_concurrent_filter_with_state_changes(self):
        """Filtering and enable frames gathered together all complete."""
        filter_instance = await self.started_filter()
        samples = _samples(160)

        results = await asyncio.gather(
            *[filter_instance.filter(samples.tobytes()) for _ in range(5)],
            *[filter_instance.process_frame(FilterEnableFrame(enable=e)) for e in (False, True)],
        )

        self.assertEqual(results, [_halved(samples)] * 5 + [None, None])
        self.assertEqual(await filter_instance.filter(samples.tobytes()), _halved(samples))

    # ==================== State Transition Tests ====================

    async def test_multiple_start_stop_cycles(self):
        """Each start creates a session at its rate, and each stop releases it."""
        filter_instance = KrispVivaFilter(model_path=self.model_path)
        sample_rates = [16000, 24000, 48000, 8000, 32000, 44100]

        for sample_rate in sample_rates:
            await filter_instance.start(sample_rate)
            samples = _samples(sample_rate // 100)
            self.assertEqual(await filter_instance.filter(samples.tobytes()), _halved(samples))
            self.assertEqual(self.sdk_manager.get_reference_count(), 1)

            await filter_instance.stop()
            self.assertTrue(self.nc_sessions()[-1].released)
            self.assertEqual(self.sdk_manager.get_reference_count(), 0)

        self.assertEqual([session.sample_rate for session in self.nc_sessions()], sample_rates)
        self.assertEqual(len(self.krisp.global_inits), 1)

    async def test_filter_state_persistence_across_start_stop(self):
        """Disabling and enabling filtering holds across stop() and start()."""
        filter_instance = await self.started_filter()
        samples = _samples(160)

        await filter_instance.process_frame(FilterEnableFrame(enable=False))
        await filter_instance.stop()
        await filter_instance.start(16000)
        self.assertEqual(await filter_instance.filter(samples.tobytes()), samples.tobytes())

        await filter_instance.stop()
        await filter_instance.process_frame(FilterEnableFrame(enable=True))
        await filter_instance.start(16000)
        self.assertEqual(await filter_instance.filter(samples.tobytes()), _halved(samples))

    async def test_buffer_cleared_on_stop(self):
        """Audio short of a frame when stopped is dropped, not carried into the next start."""
        filter_instance = await self.started_filter()
        await filter_instance.filter(_samples(100).tobytes())

        await filter_instance.stop()
        await filter_instance.start(16000)

        samples = _samples(160, start=1000)
        self.assertEqual(await filter_instance.filter(samples[:100].tobytes()), b"")
        self.assertEqual(await filter_instance.filter(samples[100:].tobytes()), _halved(samples))
        np.testing.assert_array_equal(self.nc_sessions()[1].frames, [samples])

    async def test_multiple_starts_without_stop(self):
        """Starting again replaces the session with one at the new rate."""
        filter_instance = await self.started_filter(16000)
        await filter_instance.start(24000)
        await filter_instance.start(48000)

        samples = _samples(480)
        self.assertEqual(await filter_instance.filter(samples.tobytes()), _halved(samples))

        sessions = self.nc_sessions()
        self.assertEqual([session.sample_rate for session in sessions], [16000, 24000, 48000])
        self.assertEqual([session.released for session in sessions], [True, True, False])
        self.assertEqual([len(session.calls) for session in sessions], [0, 0, 1])

        await filter_instance.stop()
        self.assertTrue(sessions[2].released)

    async def test_stop_without_start(self):
        """Test that stop can be called safely without start."""
        self.sdk_manager.acquire()
        filter_instance = KrispVivaFilter(model_path=self.model_path)

        await filter_instance.stop()

        # The SDK is acquired in start(), so there is nothing to release.
        self.assertEqual(self.sdk_manager.get_reference_count(), 1)

        await filter_instance.start(16000)
        samples = _samples(160)
        self.assertEqual(await filter_instance.filter(samples.tobytes()), _halved(samples))

    async def test_filters_input_transport_audio(self):
        """In an input transport the filter runs at its rate and follows FilterEnableFrame."""
        filter_instance = KrispVivaFilter(model_path=self.model_path)
        transport = ReadyInputTransport(
            TransportParams(
                audio_in_enabled=True, audio_in_sample_rate=16000, audio_in_filter=filter_instance
            )
        )
        observer = PushedFramesObserver(transport)
        first, second = _samples(160), _samples(160, start=3000)
        marker = TextFrame("marker")

        def audio(samples: np.ndarray) -> InputAudioRawFrame:
            return InputAudioRawFrame(audio=samples.tobytes(), sample_rate=16000, num_channels=1)

        await run_test(
            transport,
            frames_to_send=[
                audio(first),
                WaitUntilFrame(lambda: len(observer.audio) == 1),
                FilterEnableFrame(enable=False),
                # Audio is a system frame and would overtake the enable frame,
                # so it waits for a frame queued after it to come out.
                marker,
                WaitUntilFrame(lambda: marker in observer.frames),
                audio(second),
                WaitUntilFrame(lambda: len(observer.audio) == 2),
            ],
            expected_down_frames=None,
            observers=[observer],
        )

        self.assertEqual(observer.audio, [_halved(first), second.tobytes()])
        [session] = self.nc_sessions()
        self.assertEqual(session.sample_rate, 16000)
        self.assertTrue(session.released)
        self.assertEqual(self.sdk_manager.get_reference_count(), 0)


if __name__ == "__main__":
    unittest.main()
