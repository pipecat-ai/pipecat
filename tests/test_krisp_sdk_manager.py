#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Unit tests for Krisp SDK Manager (singleton with reference counting)."""

import os
import unittest
from unittest.mock import patch

import pytest

# First: it imports Pipecat's Krisp modules with a stand-in krisp_audio.
from tests.krisp_helpers import (  # isort: split
    FakeKrispAudio,
    FrameDuration,
    SamplingRate,
    fresh_krisp_instance,
    install_fake_krisp,
)

from pipecat.audio.krisp_instance import (
    KRISP_FRAME_DURATIONS,
    KRISP_SAMPLE_RATES,
    int_to_krisp_frame_duration,
    int_to_krisp_sample_rate,
    krisp_sdk_uses_nanobind_bindings,
)


class TestKrispVivaSDKManager:
    """Tests for KrispVivaSDKManager singleton.

    Each test gets the manager of a fresh copy of the module, as a new process
    has, on a fake SDK.
    """

    def setup_method(self):
        self.krisp = FakeKrispAudio()
        self.manager = fresh_krisp_instance(self.krisp).KrispVivaSDKManager

    def test_reference_counting(self):
        """Test that SDK manager properly tracks references."""
        assert self.manager.get_reference_count() == 0
        assert not self.manager.is_initialized()

        self.manager.acquire()
        assert self.manager.get_reference_count() == 1
        assert self.manager.is_initialized()
        assert len(self.krisp.global_inits) == 1

        self.manager.acquire()
        assert self.manager.get_reference_count() == 2
        assert self.manager.is_initialized()
        # The SDK is initialized only once.
        assert len(self.krisp.global_inits) == 1

        self.manager.release()
        assert self.manager.get_reference_count() == 1
        assert self.manager.is_initialized()

        self.manager.release()
        assert self.manager.get_reference_count() == 0
        # The SDK stays initialized until the process exits.
        assert self.manager.is_initialized()

    def test_multiple_acquire_release_cycles(self):
        """Test that the SDK is initialized once across acquire/release cycles."""
        for _ in range(3):
            self.manager.acquire()
            assert self.manager.get_reference_count() == 1
            assert self.manager.is_initialized()
            self.manager.release()
            assert self.manager.get_reference_count() == 0

        assert len(self.krisp.global_inits) == 1

    def test_initializes_with_api_key(self):
        """The first caller's API key initializes the SDK, with logging off."""
        self.manager.acquire(api_key="first-key")
        self.manager.acquire(api_key="second-key")

        [init] = self.krisp.global_inits
        assert len(init) == 5
        assert init[:2] == ("", "first-key")
        assert callable(init[2]) and callable(init[3])
        assert init[4] is self.krisp.LogLevel.Off

    def test_initializes_with_api_key_from_environment(self):
        """Without an API key, KRISP_VIVA_API_KEY is used."""
        with patch.dict(os.environ, {"KRISP_VIVA_API_KEY": "env-key"}):
            self.manager.acquire()

        assert [init[:2] for init in self.krisp.global_inits] == [("", "env-key")]

    def test_initializes_sdk_without_license_key(self):
        """An SDK whose globalInit() takes no license key is initialized without one."""
        self.krisp.old_init_signature = True

        self.manager.acquire(api_key="key")

        [init] = self.krisp.global_inits
        assert len(init) == 3
        assert init[0] == ""
        assert callable(init[1])
        assert init[2] is self.krisp.LogLevel.Off
        assert self.manager.is_initialized()
        assert self.manager.get_reference_count() == 1

    def test_sdk_initialization_failure(self):
        """Test that SDK initialization failures are handled properly."""
        self.krisp.init_error = Exception("SDK init failed")

        with pytest.raises(Exception, match="SDK init failed"):
            self.manager.acquire()

        assert not self.manager.is_initialized()
        assert self.manager.get_reference_count() == 0

        # A later acquire tries again.
        self.krisp.init_error = None
        self.manager.acquire()
        assert self.manager.is_initialized()
        assert len(self.krisp.global_inits) == 1

    def test_release_without_acquire(self):
        """Test that release without acquire is safe."""
        self.manager.release()

        assert self.manager.get_reference_count() == 0
        assert not self.manager.is_initialized()

        self.manager.acquire()
        assert self.manager.get_reference_count() == 1

    def test_is_initialized_state(self):
        """Test is_initialized state transitions."""
        assert not self.manager.is_initialized()

        self.manager.acquire()
        assert self.manager.is_initialized()

        # Releasing the last reference does not tear the SDK down.
        self.manager.release()
        assert self.manager.is_initialized()


class TestSDKVersion:
    """Tests for the SDK version checks."""

    def test_nanobind_bindings_version_gate(self):
        for version, expected in [((1, 10, 9), False), ((1, 11, 0), True), ((2, 0, 0), True)]:
            with install_fake_krisp(version=version):
                assert krisp_sdk_uses_nanobind_bindings() is expected


class TestSampleRateConversion:
    """Tests for sample rate and frame duration conversion utilities."""

    def test_supported_sample_rates(self):
        """Test conversion of all supported sample rates."""
        for rate_hz in [8000, 16000, 24000, 32000, 44100, 48000]:
            assert int_to_krisp_sample_rate(rate_hz) is SamplingRate(rate_hz)
        assert sorted(KRISP_SAMPLE_RATES) == [8000, 16000, 24000, 32000, 44100, 48000]

    def test_unsupported_sample_rate(self):
        """Test that unsupported rates raise ValueError."""
        with pytest.raises(ValueError, match="Unsupported sample rate"):
            int_to_krisp_sample_rate(22050)

        with pytest.raises(ValueError, match="Unsupported sample rate"):
            int_to_krisp_sample_rate(96000)

    def test_sample_rate_error_message(self):
        """Test that error message includes helpful information."""
        with pytest.raises(ValueError) as error:
            int_to_krisp_sample_rate(11025)

        assert str(error.value) == (
            "Unsupported sample rate: 11025 Hz. "
            "Supported rates: 8000, 16000, 24000, 32000, 44100, 48000 Hz"
        )

    def test_supported_frame_durations(self):
        for duration_ms in [10, 15, 20, 30, 32]:
            assert int_to_krisp_frame_duration(duration_ms) is FrameDuration(duration_ms)
        assert sorted(KRISP_FRAME_DURATIONS) == [10, 15, 20, 30, 32]

    def test_unsupported_frame_duration(self):
        with pytest.raises(ValueError) as error:
            int_to_krisp_frame_duration(25)

        assert str(error.value) == (
            "Unsupported frame duration: 25 ms. Supported durations: 10, 15, 20, 30, 32 ms"
        )


if __name__ == "__main__":
    unittest.main()
