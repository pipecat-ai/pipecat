#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for the transport parameters create_transport builds and the overrides it applies."""

import importlib.util
import json
import os
import unittest
from typing import Any
from unittest.mock import MagicMock, patch

from pipecat.audio.filters.base_audio_filter import BaseAudioFilter
from pipecat.evals.serializer import EvalConnectionFlags, eval_connect_message
from pipecat.frames.frames import FilterControlFrame
from pipecat.runner.types import (
    DailyRunnerArguments,
    LiveKitRunnerArguments,
    MOQRunnerArguments,
    SIPRunnerArguments,
    SmallWebRTCRunnerArguments,
    WebSocketRunnerArguments,
)
from pipecat.runner.utils import create_transport
from pipecat.transports.base_transport import TransportParams, VideoInSourceParams

DAILY_AVAILABLE = importlib.util.find_spec("daily") is not None
BARESIP_AVAILABLE = importlib.util.find_spec("baresip") is not None
WEBRTC_AVAILABLE = importlib.util.find_spec("aiortc") is not None

# The telephony serializers hang up the call through the provider's API, so they need
# credentials, which create_transport reads from the environment.
TELEPHONY_ENV = {
    "TWILIO_ACCOUNT_SID": "AC1",
    "TWILIO_AUTH_TOKEN": "token",
    "TELNYX_API_KEY": "key",
    "PLIVO_AUTH_ID": "id",
    "PLIVO_AUTH_TOKEN": "token",
}

# The first message each telephony provider sends on its WebSocket.
TELEPHONY_HANDSHAKES = {
    "twilio": {"event": "start", "start": {"streamSid": "MZ1", "callSid": "CA1"}},
    "telnyx": {
        "stream_id": "stream_1",
        "start": {"call_control_id": "cc_1", "media_format": {"encoding": "PCMU"}},
    },
    "plivo": {"start": {"streamId": "stream_1", "callId": "call_1"}},
    "exotel": {
        "event": "start",
        "start": {"stream_sid": "stream_1", "call_sid": "call_1", "account_sid": "acc_1"},
    },
}


class _Filter(BaseAudioFilter):
    async def start(self, sample_rate: int):
        pass

    async def stop(self):
        pass

    async def process_frame(self, frame: FilterControlFrame):
        pass

    async def filter(self, audio: bytes) -> bytes:
        return audio


class _MessageIterator:
    """The WebSocket's text messages, as ``iter_text()`` returns them."""

    def __init__(self, messages: list[str]):
        self._messages = list(messages)

    def __aiter__(self):
        return self

    async def __anext__(self):
        if not self._messages:
            raise StopAsyncIteration
        return self._messages.pop(0)


def _websocket(*messages: str) -> MagicMock:
    websocket = MagicMock()
    websocket.iter_text.return_value = _MessageIterator(list(messages))
    return websocket


def _runner_args_and_transport_class(key: str) -> tuple[Any, str]:
    """Runner arguments that select a transport, and the class create_transport builds."""
    if key == "daily":
        return (
            DailyRunnerArguments(room_url="https://example.daily.co/room"),
            "pipecat.transports.daily.transport.DailyTransport",
        )
    if key == "webrtc":
        return (
            SmallWebRTCRunnerArguments(webrtc_connection=MagicMock()),
            "pipecat.transports.smallwebrtc.transport.SmallWebRTCTransport",
        )
    if key == "livekit":
        return (
            LiveKitRunnerArguments(room_name="room", url="wss://example.com", token="t"),
            "pipecat.transports.livekit.transport.LiveKitTransport",
        )
    if key == "websocket":
        return (
            WebSocketRunnerArguments(websocket=MagicMock(), transport_type="websocket"),
            "pipecat.transports.websocket.fastapi.FastAPIWebsocketTransport",
        )
    if key in TELEPHONY_HANDSHAKES:
        websocket = _websocket(json.dumps(TELEPHONY_HANDSHAKES[key]))
        return (
            WebSocketRunnerArguments(websocket=websocket),
            "pipecat.transports.websocket.fastapi.FastAPIWebsocketTransport",
        )
    if key == "eval":
        websocket = _websocket(eval_connect_message(EvalConnectionFlags()))
        return (
            WebSocketRunnerArguments(websocket=websocket),
            "pipecat.evals.fastapi_transport.EvalFastAPIWebsocketTransport",
        )
    if key == "moq":
        return (
            MOQRunnerArguments(relay_url="https://relay.example.com/anon"),
            "pipecat.transports.moq.transport.MOQTransport",
        )
    if key == "sip":
        return (
            SIPRunnerArguments(user="1001", domain="sip.example.com"),
            "pipecat.transports.sip.transport.SIPTransport",
        )
    raise ValueError(key)


async def _transport_params(
    key: str, transport_params: dict | None = None, **overrides: Any
) -> Any:
    """The parameters create_transport builds the transport for ``key`` with."""
    runner_args, transport_class = _runner_args_and_transport_class(key)
    with patch(transport_class) as transport_cls, patch.dict(os.environ, TELEPHONY_ENV):
        if key == "sip":
            with patch("pipecat.transports.sip.connection.SIPConnection"):
                await create_transport(runner_args, transport_params, **overrides)
        else:
            await create_transport(runner_args, transport_params, **overrides)
    call = transport_cls.call_args
    # The eval transport takes its parameters positionally, after the WebSocket.
    return call.kwargs["params"] if "params" in call.kwargs else call.args[1]


class TestDefaultTransportParams(unittest.IsolatedAsyncioTestCase):
    async def test_audio_on_without_params(self):
        params = await _transport_params("livekit")
        self.assertIsInstance(params, TransportParams)
        self.assertTrue(params.audio_in_enabled)
        self.assertTrue(params.audio_out_enabled)

    async def test_telephony_gets_websocket_params(self):
        from pipecat.transports.websocket.fastapi import FastAPIWebsocketParams

        for key in ("twilio", "telnyx", "plivo", "exotel", "websocket"):
            params = await _transport_params(key)
            self.assertIsInstance(params, FastAPIWebsocketParams, key)
            self.assertTrue(params.audio_in_enabled, key)

    async def test_websocket_client_gets_the_protobuf_serializer(self):
        from pipecat.serializers.protobuf import ProtobufFrameSerializer

        params = await _transport_params("websocket")
        self.assertIsInstance(params.serializer, ProtobufFrameSerializer)
        self.assertFalse(params.add_wav_header)

    async def test_eval_gets_eval_params(self):
        from pipecat.evals.transport import EvalTransportParams

        self.assertIsInstance(await _transport_params("eval"), EvalTransportParams)

    async def test_given_dict_still_required_to_have_the_key(self):
        with self.assertRaisesRegex(ValueError, "'livekit'"):
            await _transport_params("livekit", {"daily": lambda: TransportParams()})

    async def test_moq_gets_moq_params(self):
        from pipecat.transports.moq.transport import MOQParams

        self.assertIsInstance(await _transport_params("moq"), MOQParams)

    async def test_moq_conversion_keeps_moq_defaults(self):
        from pipecat.transports.moq.transport import MOQParams

        params = await _transport_params(
            "moq", {"moq": lambda: TransportParams(audio_in_enabled=True)}
        )
        self.assertIsInstance(params, MOQParams)
        self.assertTrue(params.audio_in_enabled)
        self.assertEqual(params.audio_in_sample_rate, MOQParams().audio_in_sample_rate)


class TestTransportOverrides(unittest.IsolatedAsyncioTestCase):
    async def test_overrides_apply_to_every_default_transport(self):
        audio_filter = _Filter()
        keys = ["livekit", "websocket", "twilio", "eval", "moq"]
        if WEBRTC_AVAILABLE:
            keys.append("webrtc")
        if DAILY_AVAILABLE:
            keys.append("daily")
        if BARESIP_AVAILABLE:
            keys.append("sip")
        for key in keys:
            params = await _transport_params(key, audio_in_filter=audio_filter)
            self.assertIs(params.audio_in_filter, audio_filter, key)
            self.assertTrue(params.audio_in_enabled, key)
            self.assertTrue(params.audio_out_enabled, key)

    async def test_overrides_keep_the_transport_class_and_its_settings(self):
        from pipecat.serializers.protobuf import ProtobufFrameSerializer
        from pipecat.transports.websocket.fastapi import FastAPIWebsocketParams

        params = await _transport_params("websocket", video_in_enabled=True)
        self.assertIsInstance(params, FastAPIWebsocketParams)
        self.assertIsInstance(params.serializer, ProtobufFrameSerializer)
        self.assertTrue(params.video_in_enabled)

    async def test_overrides_apply_on_top_of_a_params_dict(self):
        params = await _transport_params(
            "livekit",
            {"livekit": lambda: TransportParams(audio_in_enabled=True, audio_out_channels=2)},
            audio_out_enabled=True,
        )
        self.assertTrue(params.audio_in_enabled)
        self.assertTrue(params.audio_out_enabled)
        self.assertEqual(params.audio_out_channels, 2)

    async def test_overrides_win_over_the_params_dict(self):
        params = await _transport_params(
            "livekit",
            {"livekit": lambda: TransportParams(audio_in_enabled=True)},
            audio_in_enabled=False,
        )
        self.assertFalse(params.audio_in_enabled)

    async def test_eval_keeps_its_serializer_with_overrides(self):
        from pipecat.evals.serializer import EvalSerializer

        params = await _transport_params("eval", video_in_enabled=True)
        self.assertIsInstance(params.serializer, EvalSerializer)
        self.assertTrue(params.video_in_enabled)

    async def test_unknown_field_raises(self):
        with self.assertRaisesRegex(ValueError, "Unknown transport setting"):
            await _transport_params("livekit", audio_in_enabeld=True)

    async def test_transport_specific_field_raises(self):
        with self.assertRaisesRegex(ValueError, "Unknown transport setting"):
            await _transport_params("websocket", serializer=None)

    async def test_deprecated_field_raises(self):
        with self.assertRaisesRegex(ValueError, "Unknown transport setting"):
            await _transport_params("livekit", video_out_bitrate=1_000_000)

    async def test_invalid_value_raises(self):
        with self.assertRaises(ValueError):
            await _transport_params("livekit", audio_out_channels="stereo")

    async def test_validators_run_on_overrides(self):
        with self.assertRaises(ValueError):
            await _transport_params("livekit", video_in_sources={"camera": VideoInSourceParams()})

    async def test_filter_survives_the_moq_conversion(self):
        audio_filter = _Filter()
        params = await _transport_params(
            "moq",
            {"moq": lambda: TransportParams(audio_in_enabled=True)},
            audio_in_filter=audio_filter,
        )
        self.assertIs(params.audio_in_filter, audio_filter)


class TestCreateTransportOverrides(unittest.IsolatedAsyncioTestCase):
    async def test_unknown_field_raises_before_building_a_transport(self):
        runner_args = WebSocketRunnerArguments(websocket=MagicMock(), transport_type="websocket")
        with patch("pipecat.transports.websocket.fastapi.FastAPIWebsocketTransport") as cls:
            with self.assertRaisesRegex(ValueError, "Unknown transport setting"):
                await create_transport(runner_args, audio_in_enabeld=True)
        cls.assert_not_called()

    async def test_overrides_reach_the_transport(self):
        audio_filter = _Filter()
        runner_args = WebSocketRunnerArguments(websocket=MagicMock(), transport_type="websocket")
        transport = await create_transport(runner_args, audio_in_filter=audio_filter)
        self.assertIs(transport.input().audio_in_filter, audio_filter)


if __name__ == "__main__":
    unittest.main()
