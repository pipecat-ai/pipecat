#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for the transport parameters create_transport uses without a params dict."""

import unittest

from pipecat.runner.utils import _get_transport_params
from pipecat.transports.base_transport import TransportParams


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


if __name__ == "__main__":
    unittest.main()
