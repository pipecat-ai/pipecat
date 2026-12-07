#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for the transport parameters create_transport builds and the overrides it applies."""

import importlib.util
import unittest
import warnings

from pipecat.audio.filters.base_audio_filter import BaseAudioFilter
from pipecat.frames.frames import FilterControlFrame
from pipecat.runner.utils import (
    _check_transport_overrides,
    _get_eval_transport_params,
    _get_transport_params,
    create_transport,
)
from pipecat.transports.base_transport import TransportParams, VideoInSourceParams


class _Filter(BaseAudioFilter):
    async def start(self, sample_rate: int):
        pass

    async def stop(self):
        pass

    async def process_frame(self, frame: FilterControlFrame):
        pass

    async def filter(self, audio: bytes) -> bytes:
        return audio


class TestDefaultTransportParams(unittest.TestCase):
    def test_audio_on_without_params(self):
        params = _get_transport_params("webrtc", None)
        self.assertIsInstance(params, TransportParams)
        self.assertTrue(params.audio_in_enabled)
        self.assertTrue(params.audio_out_enabled)

    def test_telephony_gets_websocket_params(self):
        from pipecat.transports.websocket.fastapi import FastAPIWebsocketParams

        for key in ("twilio", "telnyx", "plivo", "exotel", "websocket"):
            params = _get_transport_params(key, None)
            self.assertIsInstance(params, FastAPIWebsocketParams, key)
            self.assertTrue(params.audio_in_enabled)

    def test_websocket_client_gets_the_protobuf_serializer(self):
        from pipecat.serializers.protobuf import ProtobufFrameSerializer

        params = _get_transport_params("websocket", None)
        self.assertIsInstance(params.serializer, ProtobufFrameSerializer)
        self.assertFalse(params.add_wav_header)

    def test_eval_gets_eval_params(self):
        from pipecat.evals.transport import EvalTransportParams

        self.assertIsInstance(_get_transport_params("eval", None), EvalTransportParams)

    def test_given_dict_still_required_to_have_the_key(self):
        with self.assertRaises(ValueError):
            _get_transport_params("daily", {"webrtc": lambda: TransportParams()})

    def test_moq_gets_moq_params(self):
        from pipecat.transports.moq.transport import MOQParams

        self.assertIsInstance(_get_transport_params("moq", None), MOQParams)

    def test_moq_conversion_keeps_moq_defaults(self):
        from pipecat.transports.moq.transport import MOQParams

        params = TransportParams(audio_in_enabled=True)
        converted = MOQParams(**params.model_dump(exclude_unset=True))
        self.assertTrue(converted.audio_in_enabled)
        self.assertEqual(converted.audio_in_sample_rate, MOQParams().audio_in_sample_rate)


class TestTransportOverrides(unittest.TestCase):
    def test_overrides_apply_to_every_default_transport(self):
        audio_filter = _Filter()
        keys = ["daily", "webrtc", "livekit", "websocket", "twilio", "eval", "moq"]
        if importlib.util.find_spec("baresip"):
            keys.append("sip")
        for key in keys:
            params = _get_transport_params(key, None, {"audio_in_filter": audio_filter})
            self.assertIs(params.audio_in_filter, audio_filter, key)
            self.assertTrue(params.audio_in_enabled, key)
            self.assertTrue(params.audio_out_enabled, key)

    def test_overrides_keep_the_transport_class_and_its_settings(self):
        from pipecat.serializers.protobuf import ProtobufFrameSerializer
        from pipecat.transports.websocket.fastapi import FastAPIWebsocketParams

        params = _get_transport_params("websocket", None, {"video_in_enabled": True})
        self.assertIsInstance(params, FastAPIWebsocketParams)
        self.assertIsInstance(params.serializer, ProtobufFrameSerializer)
        self.assertTrue(params.video_in_enabled)

    def test_overrides_apply_on_top_of_a_params_dict(self):
        params = _get_transport_params(
            "webrtc",
            {"webrtc": lambda: TransportParams(audio_in_enabled=True, audio_out_channels=2)},
            {"audio_out_enabled": True},
        )
        self.assertTrue(params.audio_in_enabled)
        self.assertTrue(params.audio_out_enabled)
        self.assertEqual(params.audio_out_channels, 2)

    def test_overrides_win_over_the_params_dict(self):
        params = _get_transport_params(
            "webrtc",
            {"webrtc": lambda: TransportParams(audio_in_enabled=True)},
            {"audio_in_enabled": False},
        )
        self.assertFalse(params.audio_in_enabled)

    def test_eval_keeps_its_serializer_with_overrides(self):
        from pipecat.evals.serializer import EvalSerializer

        params = _get_eval_transport_params(None, {"video_in_enabled": True})
        self.assertIsInstance(params.serializer, EvalSerializer)
        self.assertTrue(params.video_in_enabled)

    def test_unknown_field_raises(self):
        with self.assertRaises(ValueError):
            _check_transport_overrides({"audio_in_enabeld": True})

    def test_transport_specific_field_raises(self):
        with self.assertRaises(ValueError):
            _check_transport_overrides({"serializer": None})

    def test_deprecated_field_raises(self):
        with self.assertRaises(ValueError):
            _check_transport_overrides({"video_out_bitrate": 1_000_000})

    def test_invalid_value_raises(self):
        with self.assertRaises(ValueError):
            _get_transport_params("webrtc", None, {"audio_out_channels": "stereo"})

    def test_validators_run_on_overrides(self):
        with self.assertRaises(ValueError):
            _get_transport_params(
                "webrtc", None, {"video_in_sources": {"camera": VideoInSourceParams()}}
            )

    def test_filter_survives_the_moq_conversion(self):
        from pipecat.transports.moq.transport import MOQParams

        audio_filter = _Filter()
        params = _get_transport_params(
            "moq",
            {"moq": lambda: TransportParams(audio_in_enabled=True)},
            {"audio_in_filter": audio_filter},
        )
        converted = MOQParams(**params.model_dump(exclude_unset=True))
        self.assertIs(converted.audio_in_filter, audio_filter)


class TestCreateTransportOverrides(unittest.IsolatedAsyncioTestCase):
    async def test_unknown_field_raises_before_building_a_transport(self):
        with self.assertRaises(ValueError):
            await create_transport(object(), audio_in_enabeld=True)

    async def test_overrides_reach_the_transport(self):
        from pipecat.runner.types import EvalRunnerArguments

        audio_filter = _Filter()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            runner_args = EvalRunnerArguments()
        transport = await create_transport(runner_args, audio_in_filter=audio_filter)
        self.assertIs(transport._params.audio_in_filter, audio_filter)


if __name__ == "__main__":
    unittest.main()
