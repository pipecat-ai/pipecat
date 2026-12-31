#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

import asyncio
import json
import os
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

from starlette.websockets import WebSocketState

from pipecat.evals.serializer import EvalConnectionFlags, eval_connect_message
from pipecat.frames.frames import EndFrame, InputDTMFFrame
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineParams, PipelineWorker
from pipecat.runner.types import (
    AmazonConnectCallData,
    CallData,
    ExotelCallData,
    TelnyxCallData,
    WebSocketRunnerArguments,
)
from pipecat.runner.utils import (
    create_transport,
    get_transport_client_id,
    maybe_capture_participant_camera,
    maybe_capture_participant_screen,
    parse_telephony_websocket,
)
from pipecat.workers.runner import WorkerRunner

try:
    import daily  # noqa: F401

    DAILY_AVAILABLE = True
except ImportError:
    DAILY_AVAILABLE = False

try:
    import baresip  # noqa: F401

    BARESIP_AVAILABLE = True
except ImportError:
    BARESIP_AVAILABLE = False


class TestCallData(unittest.TestCase):
    """CallData gives typed attribute access while staying dict-compatible."""

    def test_attribute_access_with_alias(self):
        cd = CallData.model_validate(
            {"stream_id": "MZ1", "call_id": "CA1", "from": "+1555", "to": "+1666"}
        )
        # Wire keys "from"/"to" map onto from_number/to_number (no keyword clash).
        self.assertEqual(cd.from_number, "+1555")
        self.assertEqual(cd.to_number, "+1666")
        self.assertEqual(cd.call_id, "CA1")

    def test_dict_compat_access(self):
        cd = CallData.model_validate({"stream_id": "MZ1", "from": "+1555"})
        # Subscript / get / in use the original wire keys.
        self.assertEqual(cd["from"], "+1555")
        self.assertEqual(cd["stream_id"], "MZ1")
        self.assertEqual(cd.get("from"), "+1555")
        self.assertEqual(cd.get("to", "n/a"), "n/a")  # unset -> default
        self.assertIn("from", cd)
        self.assertNotIn("to", cd)  # unset fields aren't "in"

    def test_unset_fields_are_none(self):
        cd = CallData.model_validate({"call_id": "CA1"})
        self.assertIsNone(cd.to_number)
        self.assertEqual(cd.body, {})

    def test_extra_provider_keys_preserved(self):
        cd = CallData.model_validate({"call_id": "CA1", "weird_provider_field": "x"})
        # extra="allow": unmodeled keys remain reachable via dict access.
        self.assertEqual(cd["weird_provider_field"], "x")

    def test_call_data_is_a_base_field(self):
        """call_data lives on the base, so any runner_args exposes it (defaults None),
        letting bots read runner_args.call_data uniformly without getattr guards."""
        from pipecat.runner.types import DailyRunnerArguments, RunnerArguments

        self.assertIsNone(RunnerArguments().call_data)
        self.assertIsNone(DailyRunnerArguments(room_url="https://example.daily.co/room").call_data)


class MockAsyncIterator:
    """Mock async iterator for WebSocket messages."""

    def __init__(self, messages):
        self.messages = messages
        self.index = 0

    def __aiter__(self):
        return self

    async def __anext__(self):
        if self.index >= len(self.messages):
            raise StopAsyncIteration
        message = self.messages[self.index]
        self.index += 1
        return message


class TestParseTelephonyWebSocket(unittest.IsolatedAsyncioTestCase):
    async def test_no_messages_raises_value_error(self):
        """Test that no messages raises ValueError."""
        mock_websocket = MagicMock()
        mock_websocket.iter_text.return_value = MockAsyncIterator([])

        with self.assertRaises(ValueError) as context:
            await parse_telephony_websocket(mock_websocket)

        self.assertIn("WebSocket closed before receiving", str(context.exception))

    async def test_connected_message_alone_is_unknown(self):
        """Test that a connection closed before the start message has no provider."""
        mock_websocket = MagicMock()
        mock_websocket.iter_text.return_value = MockAsyncIterator(['{"event": "connected"}'])

        transport_type, call_data = await parse_telephony_websocket(mock_websocket)

        self.assertEqual(transport_type, "unknown")
        self.assertIsNone(call_data.call_id)

    async def test_start_message_alone_is_enough(self):
        """Test that a start message identifies the call without a second message."""
        twilio_message = json.dumps(
            {
                "event": "start",
                "start": {
                    "streamSid": "MZ123",
                    "callSid": "CA123",
                    "customParameters": {"user_id": "test_user"},
                },
            }
        )

        mock_websocket = MagicMock()
        mock_websocket.iter_text.return_value = MockAsyncIterator([twilio_message])

        transport_type, call_data = await parse_telephony_websocket(mock_websocket)

        self.assertEqual(transport_type, "twilio")
        self.assertEqual(call_data["stream_id"], "MZ123")
        self.assertEqual(call_data["call_id"], "CA123")

    async def test_two_messages_normal_operation(self):
        """Test normal operation with two messages."""
        first_message = json.dumps({"event": "connected"})
        twilio_message = json.dumps(
            {
                "event": "start",
                "start": {
                    "streamSid": "MZ456",
                    "callSid": "CA456",
                    "customParameters": {},
                },
            }
        )

        mock_websocket = MagicMock()
        mock_websocket.iter_text.return_value = MockAsyncIterator([first_message, twilio_message])

        transport_type, call_data = await parse_telephony_websocket(mock_websocket)

        self.assertEqual(transport_type, "twilio")
        self.assertEqual(call_data["stream_id"], "MZ456")
        self.assertEqual(call_data["call_id"], "CA456")

    async def test_twilio_promotes_from_to_custom_params(self):
        """Twilio from/to TwiML stream params are promoted for a uniform typed API."""
        twilio_message = json.dumps(
            {
                "event": "start",
                "start": {
                    "streamSid": "MZ789",
                    "callSid": "CA789",
                    "customParameters": {"from_number": "+1555", "to_number": "+1666"},
                },
            }
        )
        mock_websocket = MagicMock()
        mock_websocket.iter_text.return_value = MockAsyncIterator([twilio_message])

        transport_type, call_data = await parse_telephony_websocket(mock_websocket)

        self.assertEqual(transport_type, "twilio")
        self.assertEqual(call_data.from_number, "+1555")
        self.assertEqual(call_data.to_number, "+1666")
        # Raw custom params still available under body.
        self.assertEqual(call_data.body["to_number"], "+1666")

    async def test_telnyx_detection(self):
        """Test Telnyx provider detection."""
        telnyx_message = json.dumps(
            {
                "stream_id": "stream_123",
                "start": {
                    "call_control_id": "cc_123",
                    "media_format": {"encoding": "PCMU"},
                    "from": "+15551234567",
                    "to": "+15559876543",
                },
            }
        )

        mock_websocket = MagicMock()
        mock_websocket.iter_text.return_value = MockAsyncIterator([telnyx_message])

        transport_type, call_data = await parse_telephony_websocket(mock_websocket)

        self.assertEqual(transport_type, "telnyx")
        self.assertIsInstance(call_data, TelnyxCallData)
        self.assertEqual(call_data["stream_id"], "stream_123")
        # Telnyx's call_control_id is normalized onto the common call_id field.
        self.assertEqual(call_data["call_id"], "cc_123")
        # Provider-specific field is typed on the subclass.
        self.assertEqual(call_data.outbound_encoding, "PCMU")

    async def test_plivo_detection(self):
        """Test Plivo provider detection."""
        plivo_message = json.dumps(
            {"start": {"streamId": "stream_plivo_123", "callId": "call_plivo_123"}}
        )

        mock_websocket = MagicMock()
        mock_websocket.iter_text.return_value = MockAsyncIterator([plivo_message])

        transport_type, call_data = await parse_telephony_websocket(mock_websocket)

        self.assertEqual(transport_type, "plivo")
        self.assertEqual(call_data["stream_id"], "stream_plivo_123")
        self.assertEqual(call_data["call_id"], "call_plivo_123")

    async def test_exotel_detection(self):
        """Test Exotel provider detection."""
        exotel_message = json.dumps(
            {
                "event": "start",
                "start": {
                    "stream_sid": "stream_exo_123",
                    "call_sid": "call_exo_123",
                    "account_sid": "acc_123",
                    "from": "+15551111111",
                    "to": "+15552222222",
                },
            }
        )

        mock_websocket = MagicMock()
        mock_websocket.iter_text.return_value = MockAsyncIterator([exotel_message])

        transport_type, call_data = await parse_telephony_websocket(mock_websocket)

        self.assertEqual(transport_type, "exotel")
        self.assertIsInstance(call_data, ExotelCallData)
        self.assertEqual(call_data["stream_id"], "stream_exo_123")
        self.assertEqual(call_data["call_id"], "call_exo_123")
        self.assertEqual(call_data["account_sid"], "acc_123")

    async def test_start_as_first_message_leaves_the_next_message_unread(self):
        """Test that the message after the start message is left for the transport."""
        start_messages = {
            "twilio": {"event": "start", "start": {"streamSid": "MZ1", "callSid": "CA1"}},
            "telnyx": {
                "stream_id": "stream_1",
                "start": {"call_control_id": "cc_1", "media_format": {"encoding": "PCMU"}},
            },
            "plivo": {"event": "start", "start": {"streamId": "stream_1", "callId": "call_1"}},
            "exotel": {
                "event": "start",
                "start": {"stream_sid": "stream_1", "call_sid": "call_1", "account_sid": "acc_1"},
            },
        }
        for provider, start_message in start_messages.items():
            with self.subTest(provider=provider):
                messages = MockAsyncIterator([json.dumps(start_message), '{"event": "media"}'])
                mock_websocket = MagicMock()
                mock_websocket.iter_text.return_value = messages

                transport_type, _ = await parse_telephony_websocket(mock_websocket)

                self.assertEqual(transport_type, provider)
                self.assertEqual(messages.index, 1)


class QueueWebSocket:
    """WebSocket that receives the messages put into a queue."""

    def __init__(self):
        self.queue = asyncio.Queue()
        self.state = SimpleNamespace()
        self.client_state = self.application_state = WebSocketState.CONNECTED

    async def iter_text(self):
        while (message := await self.queue.get()) is not None:
            yield message

    async def receive(self):
        if (message := await self.queue.get()) is None:
            return {"type": "websocket.disconnect"}
        return {"type": "websocket.receive", "text": message}

    async def close(self):
        self.application_state = WebSocketState.DISCONNECTED
        await self.queue.put(None)


class TestPlivoCall(unittest.IsolatedAsyncioTestCase):
    async def test_first_key_press_reaches_the_pipeline(self):
        """Test that the bot starts before the caller does anything, and misses no key."""
        websocket = QueueWebSocket()
        start = {"event": "start", "start": {"streamId": "stream_1", "callId": "call_1"}}
        await websocket.queue.put(json.dumps(start))

        plivo_env = {"PLIVO_AUTH_ID": "unused", "PLIVO_AUTH_TOKEN": "unused"}
        with patch.dict(os.environ, plivo_env):
            transport = await asyncio.wait_for(
                create_transport(WebSocketRunnerArguments(websocket=websocket)), timeout=5
            )

        worker = PipelineWorker(
            Pipeline([transport.input()]),
            params=PipelineParams(audio_in_sample_rate=8000),
            enable_rtvi=False,
        )
        worker.set_reached_downstream_filter((InputDTMFFrame,))
        digits = []

        @worker.event_handler("on_frame_reached_downstream")
        async def on_frame_reached_downstream(worker, frame):
            digits.append(frame.button.value)
            if frame.button.value == "#":
                await worker.queue_frame(EndFrame())

        for digit in "42#":
            await websocket.queue.put(json.dumps({"event": "dtmf", "dtmf": {"digit": digit}}))
        runner = WorkerRunner(handle_sigint=False)
        await runner.add_workers(worker)
        await asyncio.wait_for(runner.run(), timeout=10)

        self.assertEqual(digits, ["4", "2", "#"])


class TestParseTelephonyIdempotent(unittest.IsolatedAsyncioTestCase):
    async def test_second_call_returns_cached_parse(self):
        """The single-use stream is consumed once; a second call returns the cache."""
        twilio_message = json.dumps(
            {"event": "start", "start": {"streamSid": "MZ1", "callSid": "CA1"}}
        )
        ws = MagicMock()
        # One iterator, exhausted after the first parse. A second *real* parse would
        # raise ValueError ("closed before receiving"); the cache must prevent that.
        ws.iter_text.return_value = MockAsyncIterator([twilio_message])

        first = await parse_telephony_websocket(ws)
        second = await parse_telephony_websocket(ws)

        self.assertEqual(first, second)
        self.assertEqual(first[0], "twilio")
        self.assertEqual(first[1]["call_id"], "CA1")


class TestParseEvalConnect(unittest.IsolatedAsyncioTestCase):
    async def test_eval_connect_detected_from_first_message(self):
        flags = EvalConnectionFlags(skip_tts=True, capture_bot_audio=True)
        ws = MagicMock()
        ws.iter_text.return_value = MockAsyncIterator([eval_connect_message(flags)])

        transport_type, call_data = await parse_telephony_websocket(ws)

        self.assertEqual(transport_type, "eval")
        self.assertEqual(EvalConnectionFlags.model_validate(call_data.body), flags)

    async def test_eval_connect_leaves_the_next_message_unread(self):
        # The harness's client-ready follows eval-connect and must reach the bot.
        messages = MockAsyncIterator(
            [eval_connect_message(EvalConnectionFlags()), json.dumps({"type": "client-ready"})]
        )
        ws = MagicMock()
        ws.iter_text.return_value = messages

        await parse_telephony_websocket(ws)

        self.assertEqual(messages.index, 1)


def _connect_init_message(audio: bool, mode: str | None = None) -> str:
    init = {
        "instanceArn": "arn:instance",
        "contactArn": "arn:contact",
        "supportedFinishTypes": ["COMPLETE", "ESCALATE"],
        "history": [{"messageId": "h", "role": "ROLE_USER", "parts": [{"text": "hi"}]}],
        "contactContext": {"channel": "VOICE"},
    }
    if mode:
        init["interactionMode"] = mode
    if audio:
        config = {"encoding": "LINEAR_PCM", "sampleRateHertz": 8000}
        init["audioInputConfiguration"] = config
        init["audioOutputConfiguration"] = config
    return json.dumps(
        {
            "jsonrpc": "2.0",
            "method": "SendMessage",
            "id": "1",
            "params": {
                "message": {
                    "messageId": "m-1",
                    "contextId": "ctx-1",
                    "role": "ROLE_USER",
                    "parts": [{"data": {"initSession": init}, "mediaType": "application/json"}],
                    "metadata": {
                        "https://docs.aws.amazon.com/connect/a2a/ext/v1/eventType": "INIT_SESSION"
                    },
                }
            },
        }
    )


class TestAmazonConnect(unittest.IsolatedAsyncioTestCase):
    async def test_init_session_detected_from_the_first_message(self):
        messages = MockAsyncIterator([_connect_init_message(audio=True), "{}"])
        ws = MagicMock()
        ws.iter_text.return_value = messages

        transport_type, call_data = await parse_telephony_websocket(ws)

        self.assertEqual(transport_type, "amazon_connect")
        self.assertIsInstance(call_data, AmazonConnectCallData)
        self.assertEqual(call_data.context_id, "ctx-1")
        self.assertEqual(call_data.call_id, "arn:contact")
        self.assertEqual(call_data.instance_arn, "arn:instance")
        self.assertTrue(call_data.is_audio)
        self.assertEqual(call_data.supported_finish_types, ["COMPLETE", "ESCALATE"])
        self.assertEqual(call_data.history[0]["parts"][0]["text"], "hi")
        # CHANNEL_STATE follows INIT_SESSION and is left for the serializer.
        self.assertEqual(messages.index, 1)

    async def test_a_socket_admitted_without_the_connect_token_is_not_a_connect_session(self):
        ws = MagicMock()
        ws.state.pipecat_generic_telephony = True
        ws.iter_text.return_value = MockAsyncIterator([_connect_init_message(audio=True)])

        with self.assertRaises(ValueError):
            await parse_telephony_websocket(ws)

    async def test_incomplete_init_session_is_not_detected_as_amazon_connect(self):
        incomplete = json.loads(_connect_init_message(audio=True))
        del incomplete["params"]["message"]["parts"][0]["data"]["initSession"]
        ws = MagicMock()
        ws.iter_text.return_value = MockAsyncIterator([json.dumps(incomplete)])

        transport_type, _ = await parse_telephony_websocket(ws)

        self.assertEqual(transport_type, "unknown")

    async def test_chat_session_is_not_audio(self):
        ws = MagicMock()
        ws.iter_text.return_value = MockAsyncIterator([_connect_init_message(audio=False)])

        _, call_data = await parse_telephony_websocket(ws)

        self.assertFalse(call_data.is_audio)

    async def test_interaction_mode_defaults_to_handoff_and_reads_delegate(self):
        for mode, delegated in ((None, False), ("HANDOFF", False), ("DELEGATE", True)):
            ws = MagicMock()
            ws.iter_text.return_value = MockAsyncIterator(
                [_connect_init_message(audio=False, mode=mode)]
            )

            _, call_data = await parse_telephony_websocket(ws)

            self.assertEqual(call_data.interaction_mode, mode or "HANDOFF")
            self.assertEqual(call_data.is_delegated, delegated)

    async def _create(self, audio: bool):
        """Create the transport; also return the params it was built with."""
        ws = MagicMock()
        ws.iter_text.return_value = MockAsyncIterator([_connect_init_message(audio=audio)])
        ws.headers = {"traceparent": "00-" + "a" * 32 + "-" + "b" * 16 + "-01"}
        ws.send_text = AsyncMock()
        args = WebSocketRunnerArguments(websocket=ws)

        from pipecat.transports.websocket.fastapi import (
            FastAPIWebsocketParams,
            FastAPIWebsocketTransport,
        )

        with patch(
            "pipecat.transports.websocket.fastapi.FastAPIWebsocketTransport",
            wraps=FastAPIWebsocketTransport,
        ) as transport_cls:
            transport = await create_transport(
                args, {"amazon_connect": lambda: FastAPIWebsocketParams()}
            )
        return ws, args, transport, transport_cls.call_args.kwargs["params"]

    async def test_create_transport_answers_init_and_configures_voice(self):
        ws, args, transport, params = await self._create(audio=True)

        reply = json.loads(ws.send_text.await_args.args[0])
        self.assertEqual(reply["id"], "1")
        self.assertEqual(args.transport_type, "amazon_connect")
        self.assertTrue(transport.serializer.is_audio_session)
        self.assertTrue(params.audio_in_enabled and params.audio_out_enabled)
        self.assertFalse(params.audio_out_auto_silence)
        self.assertTrue(params.audio_out_skip_pacing)

    async def test_create_transport_raises_when_the_serializer_has_no_init_reply(self):
        from pipecat.serializers.amazon_connect import ConnectA2ASerializer

        with patch.object(ConnectA2ASerializer, "take_raw_reply", return_value=None):
            with self.assertRaises(ValueError):
                await self._create(audio=True)

    async def test_create_transport_raises_when_init_is_rejected_as_malformed(self):
        message = json.loads(_connect_init_message(audio=True))
        init = message["params"]["message"]["parts"][0]["data"]["initSession"]
        del init["audioOutputConfiguration"]["sampleRateHertz"]
        ws = MagicMock()
        ws.iter_text.return_value = MockAsyncIterator([json.dumps(message)])
        ws.headers = {}
        ws.send_text = AsyncMock()

        from pipecat.transports.websocket.fastapi import FastAPIWebsocketParams

        with self.assertRaises(ValueError):
            await create_transport(
                WebSocketRunnerArguments(websocket=ws),
                {"amazon_connect": lambda: FastAPIWebsocketParams()},
            )

        # Connect still gets the error reply.
        self.assertIn("INVALID_PARAMS", ws.send_text.await_args.args[0])

    async def test_create_transport_disables_audio_for_chat(self):
        _, _, transport, params = await self._create(audio=False)

        self.assertFalse(transport.serializer.is_audio_session)
        self.assertFalse(params.audio_in_enabled or params.audio_out_enabled)


class TestCreateTransportExposesCallData(unittest.IsolatedAsyncioTestCase):
    async def test_telephony_call_data_set_on_runner_args(self):
        """create_transport exposes the parsed handshake on runner_args for the bot."""
        twilio_message = json.dumps(
            {"event": "start", "start": {"streamSid": "MZ9", "callSid": "CA9"}}
        )
        ws = MagicMock()
        ws.iter_text.return_value = MockAsyncIterator([twilio_message])
        args = WebSocketRunnerArguments(websocket=ws)  # transport_type=None -> telephony

        twilio_env = {"TWILIO_ACCOUNT_SID": "AC1", "TWILIO_AUTH_TOKEN": "token"}
        with (
            patch("pipecat.transports.websocket.fastapi.FastAPIWebsocketTransport") as cls,
            patch.dict(os.environ, twilio_env),
        ):
            result = await create_transport(args)

        self.assertIs(result, cls.return_value)
        self.assertEqual(args.transport_type, "twilio")
        self.assertIsNotNone(args.call_data)
        # Both styles work: typed attribute access and dict-style subscript.
        self.assertEqual(args.call_data.call_id, "CA9")
        self.assertEqual(args.call_data["call_id"], "CA9")


class TestTwilioSerializerFromEnv(unittest.IsolatedAsyncioTestCase):
    """The Twilio serializer reads credentials and region from Twilio's env var names."""

    async def _serializer_args(self, env: dict[str, str]) -> dict:
        """The arguments create_transport builds the Twilio serializer with."""
        from pipecat.serializers.twilio import TwilioFrameSerializer

        twilio_message = json.dumps(
            {"event": "start", "start": {"streamSid": "MZ9", "callSid": "CA9"}}
        )
        ws = MagicMock()
        ws.iter_text.return_value = MockAsyncIterator([twilio_message])

        with (
            patch.dict(os.environ, env, clear=True),
            patch(
                "pipecat.serializers.twilio.TwilioFrameSerializer", wraps=TwilioFrameSerializer
            ) as serializer_cls,
        ):
            await create_transport(WebSocketRunnerArguments(websocket=ws))
        return serializer_cls.call_args.kwargs

    async def test_auth_token(self):
        args = await self._serializer_args(
            {"TWILIO_ACCOUNT_SID": "ACxxxx", "TWILIO_AUTH_TOKEN": "token"}
        )
        self.assertEqual(args["account_sid"], "ACxxxx")
        self.assertEqual(args["auth_token"], "token")
        self.assertIsNone(args["api_key_sid"])

    async def test_api_key(self):
        args = await self._serializer_args(
            {
                "TWILIO_ACCOUNT_SID": "ACxxxx",
                "TWILIO_API_KEY": "SKxxxx",
                "TWILIO_API_SECRET": "secret",
            }
        )
        self.assertEqual(args["api_key_sid"], "SKxxxx")
        self.assertEqual(args["api_key_secret"], "secret")

    async def test_region_and_edge(self):
        args = await self._serializer_args(
            {
                "TWILIO_ACCOUNT_SID": "ACxxxx",
                "TWILIO_AUTH_TOKEN": "token",
                "TWILIO_REGION": "ie1",
                "TWILIO_EDGE": "dublin",
            }
        )
        self.assertEqual(args["region"], "ie1")
        self.assertEqual(args["edge"], "dublin")

    async def test_auth_token_and_api_key_rejected(self):
        with self.assertRaisesRegex(ValueError, "not both"):
            await self._serializer_args(
                {
                    "TWILIO_ACCOUNT_SID": "ACxxxx",
                    "TWILIO_AUTH_TOKEN": "token",
                    "TWILIO_API_KEY": "SKxxxx",
                    "TWILIO_API_SECRET": "secret",
                }
            )


class TestCreateTransportEval(unittest.IsolatedAsyncioTestCase):
    async def test_eval_connect_builds_the_eval_transport_with_its_flags(self):
        from pipecat.evals.fastapi_transport import EvalFastAPIWebsocketTransport
        from pipecat.evals.serializer import EvalSerializer
        from pipecat.evals.transport import EvalTransportParams
        from pipecat.frames.frames import OutputAudioRawFrame

        flags = EvalConnectionFlags(skip_tts=True, capture_bot_audio=True)
        ws = MagicMock()
        ws.iter_text.return_value = MockAsyncIterator([eval_connect_message(flags)])
        args = WebSocketRunnerArguments(websocket=ws)
        serializer = EvalSerializer()

        transport = await create_transport(
            args, {"eval": lambda: EvalTransportParams(serializer=serializer)}
        )

        self.assertIsInstance(transport, EvalFastAPIWebsocketTransport)
        self.assertEqual(args.transport_type, "eval")
        # The connection's capture_bot_audio flag puts the bot's audio on the wire.
        audio = OutputAudioRawFrame(audio=b"\x00\x00", sample_rate=16000, num_channels=1)
        self.assertEqual(len(await serializer.serialize(audio)), 1)

    async def test_eval_connect_without_eval_params_raises(self):
        ws = MagicMock()
        ws.iter_text.return_value = MockAsyncIterator([eval_connect_message(EvalConnectionFlags())])
        args = WebSocketRunnerArguments(websocket=ws)

        with self.assertRaises(ValueError) as context:
            await create_transport(args, {"twilio": lambda: MagicMock()})

        self.assertIn("'eval'", str(context.exception))


@unittest.skipUnless(BARESIP_AVAILABLE, "requires baresip-python")
class TestCreateTransportSIP(unittest.IsolatedAsyncioTestCase):
    async def test_sip_runner_args_build_sip_transport(self):
        from pipecat.runner.types import SIPRunnerArguments
        from pipecat.transports.sip.connection import SIPConnection
        from pipecat.transports.sip.media_encryption import SIPMediaEncryption
        from pipecat.transports.sip.transport import SIPParams, SIPTransport

        args = SIPRunnerArguments(
            user="1001",
            domain="example.com",
            password="secret",
            audio_codecs=("PCMU/8000/1",),
            auth_user="trunk-user",
            extra_params=("medianat=ice", "stunserver=stun:stun.example.com:3478"),
            reg_interval=0,
            rtp_timeout=30,
            instance_id="0f1e2d3c-4b5a-6978-8796-a5b4c3d2e1f0",
            native_log_level="debug",
            sip_trace=True,
            net_interface="127.0.0.1",
            sip_port=5060,
            jitter_buffer_mode="fixed",
            jitter_buffer_ms=(40, 60),
            media_encryption=SIPMediaEncryption.SRTP,
            extra_config=("rtp_ports 20000-20100",),
        )
        with patch(
            "pipecat.transports.sip.connection.SIPConnection", wraps=SIPConnection
        ) as connection_cls:
            transport = await create_transport(
                args, {"sip": lambda: SIPParams(audio_in_enabled=True, audio_out_enabled=True)}
            )

        self.assertIsInstance(transport, SIPTransport)
        self.assertEqual(transport.connection.aor, "sip:1001@example.com")
        self.assertEqual(
            connection_cls.call_args.kwargs,
            {
                "user": "1001",
                "domain": "example.com",
                "password": "secret",
                "transport": "udp",
                "audio_codecs": ("PCMU/8000/1",),
                "auth_user": "trunk-user",
                "extra_params": ("medianat=ice", "stunserver=stun:stun.example.com:3478"),
                "reg_interval": 0,
                "rtp_timeout": 30,
                "instance_id": "0f1e2d3c-4b5a-6978-8796-a5b4c3d2e1f0",
                "native_log_level": "debug",
                "sip_trace": True,
                "net_interface": "127.0.0.1",
                "sip_port": 5060,
                "jitter_buffer_mode": "fixed",
                "jitter_buffer_ms": (40, 60),
                "media_encryption": SIPMediaEncryption.SRTP,
                "extra_config": ("rtp_ports 20000-20100",),
            },
        )


BODY_CLIENT = {
    "username": "trunk-0a1b2c3d-9f8e7d6c5b4a3f2e",
    "password": "per-call-secret",
    "domain": "acme.sip-us.daily.co",
    "transport": "tcp",
}


def _sip_params():
    from pipecat.transports.sip.transport import SIPParams

    return SIPParams(audio_in_enabled=True, audio_out_enabled=True)


SIP_PARAMS = {"sip": _sip_params}


class TestCreateTransportPlainArguments(unittest.IsolatedAsyncioTestCase):
    """create_transport resolves a SIP account from plain runner arguments (the normal layer)."""

    @unittest.skipUnless(BARESIP_AVAILABLE, "requires baresip-python")
    async def test_body_sip_client_builds_sip_transport(self):
        from pipecat.runner.types import RunnerArguments
        from pipecat.transports.sip.connection import SIPConnection
        from pipecat.transports.sip.transport import SIPTransport

        args = RunnerArguments(
            body={"sip_client": BODY_CLIENT, "call": {"From": "+1"}}, session_id="call-1"
        )
        with (
            patch.dict("os.environ", {}, clear=True),
            patch("pipecat.runner.sip.DailyRESTHelper") as helper_cls,
            patch(
                "pipecat.transports.sip.connection.SIPConnection", wraps=SIPConnection
            ) as connection_cls,
        ):
            transport = await create_transport(args, SIP_PARAMS)

        helper_cls.assert_not_called()
        self.assertIsInstance(transport, SIPTransport)
        self.assertEqual(
            transport.connection.aor, "sip:trunk-0a1b2c3d-9f8e7d6c5b4a3f2e@acme.sip-us.daily.co"
        )
        self.assertEqual(connection_cls.call_args.kwargs["transport"], "tcp")

    @unittest.skipUnless(BARESIP_AVAILABLE, "requires baresip-python")
    async def test_environment_account_builds_sip_transport(self):
        from pipecat.runner.types import RunnerArguments

        env = {"SIP_USER": "1001", "SIP_PASS": "secret", "SIP_DOMAIN": "sip.example.com"}
        with (
            patch.dict("os.environ", env, clear=True),
            patch("pipecat.runner.sip.DailyRESTHelper") as helper_cls,
        ):
            transport = await create_transport(RunnerArguments(), SIP_PARAMS)

        helper_cls.assert_not_called()
        self.assertEqual(transport.connection.aor, "sip:1001@sip.example.com")

    async def test_never_provisions(self):
        from pipecat.runner.types import RunnerArguments

        with (
            patch.dict("os.environ", {"DAILY_API_KEY": "test-key"}, clear=True),
            patch("pipecat.runner.sip.DailyRESTHelper") as helper_cls,
        ):
            with self.assertRaises(ValueError):
                await create_transport(RunnerArguments(), SIP_PARAMS)
            with self.assertRaises(ValueError):
                await create_transport(RunnerArguments(body={"transport": "sip"}), SIP_PARAMS)

        helper_cls.assert_not_called()

    @unittest.skipUnless(DAILY_AVAILABLE, "requires the daily-python SDK")
    async def test_daily_arguments_keep_the_daily_branch(self):
        from pipecat.runner.types import DailyRunnerArguments

        args = DailyRunnerArguments(
            room_url="https://x.daily.co/r", token="t", body={"sip_client": BODY_CLIENT}
        )
        with (
            patch.dict("os.environ", {}, clear=True),
            patch("pipecat.transports.daily.transport.DailyTransport") as daily_cls,
        ):
            await create_transport(args, {"daily": lambda: MagicMock(), **SIP_PARAMS})

        daily_cls.assert_called_once()
        self.assertEqual(daily_cls.call_args.args[0], "https://x.daily.co/r")


@unittest.skipUnless(DAILY_AVAILABLE, "requires the daily-python SDK")
class TestCreateTransportDailyDialin(unittest.IsolatedAsyncioTestCase):
    async def _params(self, body):
        """The parameters create_transport builds the Daily transport with."""
        from pipecat.runner.types import DailyRunnerArguments

        args = DailyRunnerArguments(room_url="https://x.daily.co/r", token="t", body=body)
        with patch("pipecat.transports.daily.transport.DailyTransport") as daily_cls:
            await create_transport(args)
        return daily_cls.call_args.kwargs["params"]

    async def test_dialin_body_populates_params(self):
        body = {
            "dialin_settings": {"call_id": "c1", "call_domain": "d1"},
            "daily_api_key": "key123",
            "daily_api_url": "https://example.test/v1",
        }
        params = await self._params(body)

        self.assertIsNotNone(params.dialin_settings)
        self.assertEqual(params.dialin_settings.call_id, "c1")
        self.assertEqual(params.dialin_settings.call_domain, "d1")
        self.assertEqual(params.api_key, "key123")
        self.assertEqual(params.api_url, "https://example.test/v1")

    async def test_noop_for_non_dialin_body(self):
        for body in (None, {}, {"something": "else"}):
            params = await self._params(body)
            self.assertIsNone(params.dialin_settings)


if __name__ == "__main__":
    unittest.main()


class TestGetTransportClientId(unittest.TestCase):
    def test_is_deprecated_and_asks_the_transport(self):
        transport = MagicMock()
        transport.get_client_id.return_value = "User-1234"

        with self.assertWarns(DeprecationWarning):
            client_id = get_transport_client_id(transport, {"id": "User-1234"})

        self.assertEqual(client_id, "User-1234")
        transport.get_client_id.assert_called_once_with({"id": "User-1234"})


class TestMaybeCaptureParticipantVideo(unittest.IsolatedAsyncioTestCase):
    async def test_is_deprecated(self):
        class OtherTransport:
            pass

        with self.assertWarns(DeprecationWarning):
            await maybe_capture_participant_camera(OtherTransport(), {"id": "User-1234"})
        with self.assertWarns(DeprecationWarning):
            await maybe_capture_participant_screen(OtherTransport(), {"id": "User-1234"})
