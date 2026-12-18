#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests that a Pipecat server speaks RTVI as its specification says.

Each protocol version's document (``spec/<version>/rtvi.asyncapi.json``) is the
contract. The real ``RTVIProcessor`` and ``RTVIObserver`` run a session with a
client of that version, and every message they put on the wire is checked
against the document: it must be a message the server sends, its payload must
match the document's schema, and the client must be new enough to receive it.
Messages a client sends are checked the other way: the server accepts the
document's examples. Each of the document's ``x-rtvi-behaviors`` has a test
here of its own.
"""

import asyncio
import dataclasses
import json
import unittest
import warnings
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

from jsonschema import Draft7Validator
from loguru import logger

import pipecat.processors.frameworks.rtvi.models as RTVI
from pipecat.frames.frames import (
    AggregatedTextFrame,
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    EndWorkerFrame,
    FunctionCallFromLLM,
    FunctionCallInProgressFrame,
    FunctionCallResultFrame,
    FunctionCallsStartedFrame,
    InputAudioRawFrame,
    InputTransportMessageFrame,
    InterruptionFrame,
    LLMContextFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMMarkerResponseFrame,
    LLMTextFrame,
    MetricsFrame,
    OutputTransportMessageUrgentFrame,
    StartFrame,
    TranscriptionFrame,
    TranscriptionSpeaker,
    TTSAudioRawFrame,
    TTSStartedFrame,
    TTSStoppedFrame,
    TTSTextFrame,
    UserMuteStartedFrame,
    UserMuteStoppedFrame,
    UserStartedSpeakingFrame,
    UserStoppedSpeakingFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.metrics.metrics import (
    LLMTokenUsage,
    LLMUsageMetricsData,
    ProcessingMetricsData,
    STTUsage,
    STTUsageMetricsData,
    TTFAMetricsData,
    TTFATMetricsData,
    TTFBMetricsData,
    TTSUsageMetricsData,
)
from pipecat.observers.base_observer import FramePushed
from pipecat.pipeline.capabilities import BotCapabilities
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.processors.frameworks.rtvi.frames import (
    RTVIClientMessageFrame,
    RTVIFlowNodeEnteredFrame,
    RTVIServerMessageFrame,
    RTVIServerResponseFrame,
    RTVIUICommandFrame,
    RTVIUIJobGroupFrame,
)
from pipecat.processors.frameworks.rtvi.observer import (
    RTVIFunctionCallReportLevel,
    RTVIObserverParams,
)
from pipecat.processors.frameworks.rtvi.processor import RTVIProcessor
from pipecat.processors.frameworks.rtvi.spec import spec_path
from pipecat.transports.base_output import BaseOutputTransport
from pipecat.transports.base_transport import TransportParams
from pipecat.utils.asyncio.task_manager import TaskManager
from pipecat.utils.text.base_text_aggregator import TextType
from tests.frame_processor_helpers import frame_processor_setup


def _versions() -> list[str]:
    """Every protocol version that has a document."""
    folders = (path.parent.name for path in spec_path().parent.parent.glob("*/rtvi.asyncapi.json"))
    return sorted(folders, key=_parse)


def _supported_versions() -> list[str]:
    """The versions with a document whose clients the server still serves.

    The processor accepts a client of the current major version or of
    ``LEGACY_SUPPORTED_MAJOR``, and rejects any other.
    """
    majors = {_parse(RTVI.PROTOCOL_VERSION)[0], RTVI.LEGACY_SUPPORTED_MAJOR}
    return [version for version in _versions() if _parse(version)[0] in majors]


def _parse(version: str) -> list[int]:
    return [int(part) for part in version.split(".")]


# A value of each JSON type, for a field that doesn't allow that type.
_WRONG_VALUES = (
    ("object", {"unexpected": True}),
    ("array", ["unexpected"]),
    ("string", "unexpected"),
    ("number", 12345),
)
# What the server accepts although the document forbids it, and why.
_LENIENT = {
    ("client-ready", "no about"): "the session starts without knowing the client's library",
    ("client-ready", "about of the wrong type"): "an invalid about is ignored, as a missing one",
}
_JSON_TYPE = {str: "string", int: "integer", float: "number", bool: "boolean", type(None): "null"}


def _wire(type: str, data: Any) -> dict:
    """A client message as it arrives on the wire."""
    message = {"label": RTVI.MESSAGE_LABEL, "type": type, "id": "under-test"}
    if data is not None:
        message["data"] = data
    return message


class _Spec:
    """One protocol version's document, and checks of messages against it."""

    def __init__(self, version: str):
        self.version = version
        self.document = json.loads(spec_path(version).read_text(encoding="utf-8"))
        self.messages = {m["name"]: m for m in self.document["components"]["messages"].values()}
        operations = self.document["operations"]
        self.client_types = self._types(operations["receiveClientMessages"])
        self.server_types = self._types(operations["sendServerMessages"])

    def _types(self, operation: dict) -> set[str]:
        keys = [ref["$ref"].rsplit("/", 1)[1] for ref in operation["messages"]]
        return {self.document["components"]["messages"][key]["name"] for key in keys}

    def server_types_for(self, client_version: str) -> set[str]:
        """The messages the server may send to a client of ``client_version``."""
        return {
            type
            for type in self.server_types
            if _parse(self.messages[type].get("x-rtvi-min-client-version", "0.0.0"))
            <= _parse(client_version)
        }

    def validator(self, type: str) -> Draft7Validator:
        """A validator of whole messages of ``type``."""
        # The payload schemas point into the document's components.
        schema = {**self.messages[type]["payload"], "components": self.document["components"]}
        return Draft7Validator(schema)

    def resolve(self, schema: dict) -> dict:
        """The schema a ``$ref`` points to, also from an ``allOf`` of one, or the schema itself."""
        while "$ref" in schema or len(schema.get("allOf", [])) == 1:
            if "allOf" in schema:
                schema = schema["allOf"][0]
                continue
            schema = self.document["components"]["schemas"][schema["$ref"].rsplit("/", 1)[1]]
        return schema

    def invalid_data(self, type: str) -> list[tuple[str, Any]]:
        """Data the document doesn't allow for a client message of ``type``, by what's wrong.

        Built from the message's schema: no data when it's required, and data
        missing each required field or with a field of the wrong type.
        """
        payload = self.messages[type]["payload"]
        variants: list[tuple[str, Any]] = []
        if "data" in payload.get("required", []):
            variants.append(("no data", None))
        data_schema = self.resolve(payload["properties"].get("data", {}))
        example = self.messages[type]["examples"][0]["payload"].get("data")
        if data_schema.get("type") != "object" or not isinstance(example, dict):
            return variants
        for field in data_schema.get("required", []):
            variants.append((f"no {field}", {k: v for k, v in example.items() if k != field}))
        for field, field_schema in data_schema.get("properties", {}).items():
            allowed = self._json_types(field_schema)
            wrong = next((v for t, v in _WRONG_VALUES if t not in allowed), None)
            if allowed and wrong is not None:
                variants.append((f"{field} of the wrong type", {**example, field: wrong}))
        # Keep only the variants the document rejects: a field of any type has none.
        validator = self.validator(type)
        return [
            (problem, data)
            for problem, data in variants
            if not validator.is_valid(_wire(type, data))
        ]

    def _json_types(self, schema: dict) -> set[str]:
        """The JSON types a schema allows, or none when it doesn't say."""
        schema = self.resolve(schema)
        if "anyOf" in schema or "oneOf" in schema:
            parts = [self._json_types(s) for s in schema.get("anyOf", schema.get("oneOf"))]
            return set() if not all(parts) else set().union(*parts)
        if "const" in schema:
            return {_JSON_TYPE[type(schema["const"])]}
        types = schema.get("type")
        if types is None:
            return {"object"} if "properties" in schema else set()
        types = {types} if isinstance(types, str) else set(types)
        return types | {"number"} if "integer" in types else types

    def violations(self, message: dict, client_version: str) -> list[str]:
        """What is wrong with a message the server sent to a client of ``client_version``."""
        type = message.get("type")
        if type not in self.server_types:
            return [f"{type!r} isn't a message the server sends in {self.version}"]
        problems = []
        if type not in self.server_types_for(client_version):
            minimum = self.messages[type]["x-rtvi-min-client-version"]
            problems.append(f"{type!r} needs a {minimum} client, sent to {client_version}")
        for error in self.validator(type).iter_errors(message):
            path = "/".join(str(p) for p in error.absolute_path) or "(message)"
            problems.append(f"{type!r} at {path}: {error.message}")
        return problems


# The id of the client message that marks the end of the messages before it.
_SYNC_ID = "sync"


class _Session:
    """A real RTVIProcessor and RTVIObserver, with the wire messages they send."""

    def __init__(self, params: RTVIObserverParams | None = None):
        self.processor = RTVIProcessor()
        self.observer = self.processor.create_rtvi_observer(params=params)
        self.sent: list[dict] = []
        self.pushed: list[Any] = []
        self.output = BaseOutputTransport(TransportParams())
        self.source = FrameProcessor()
        self._synced = asyncio.Event()
        self.processor.push_frame = self._record

    @classmethod
    async def create(cls, params: RTVIObserverParams | None = None) -> "_Session":
        """A session whose processor has started."""
        session = cls(params)
        # The worker the processor would run in: bot-ready reports its
        # capabilities, and send-text flushes its pipeline.
        worker = SimpleNamespace(
            capabilities=BotCapabilities(audio_in=True, audio_out=True),
            flush_pipeline=AsyncMock(),
        )
        await session.processor.setup(frame_processor_setup(TaskManager(), pipeline_worker=worker))
        await session.processor.process_frame(StartFrame(), FrameDirection.DOWNSTREAM)
        session.pushed.clear()
        return session

    async def receive(self, type: str, data: Any = None, id: str = "msg_1"):
        """Handle a message from the client."""
        message = {"label": RTVI.MESSAGE_LABEL, "type": type, "id": id}
        if data is not None:
            message["data"] = data
        await self.receive_transport_message(message)

    async def receive_transport_message(self, message: Any):
        """Handle what the transport got from the client, and wait until it's handled."""
        await self.processor.process_frame(
            InputTransportMessageFrame(message), FrameDirection.DOWNSTREAM
        )
        # Messages are handled in order, so once this one is, so is the one before.
        self._synced.clear()
        await self.processor.handle_message(
            RTVI.Message(type="client-message", id=_SYNC_ID, data={"t": "sync"})
        )
        await asyncio.wait_for(self._synced.wait(), timeout=5)

    async def push(self, frame, source: FrameProcessor | None = None):
        """Show the observer a frame pushed in the pipeline."""
        source = source or self.source
        await self.observer.on_push_frame(
            FramePushed(
                source=source,
                destination=source,
                frame=frame,
                direction=FrameDirection.DOWNSTREAM,
                timestamp=0,
                first_push=True,
            )
        )

    def responses_to(self, id: str) -> list[dict]:
        return [m for m in self.sent if m.get("id") == id and m["type"] != "bot-ready"]

    async def cleanup(self):
        await self.observer.cleanup()
        await self.processor.cleanup()

    async def _record(self, frame, direction=FrameDirection.DOWNSTREAM):
        if isinstance(frame, RTVIClientMessageFrame) and frame.msg_id == _SYNC_ID:
            self._synced.set()
        elif isinstance(frame, OutputTransportMessageUrgentFrame):
            self.sent.append(frame.message)
        else:
            self.pushed.append(frame)


# Every message the observer can send, turned on.
_EVERYTHING = RTVIObserverParams(
    bot_llm_marker_enabled=True,
    bot_audio_level_enabled=True,
    user_audio_level_enabled=True,
    vad_user_speaking_enabled=True,
    system_logs_enabled=True,
    stt_raw_text_enabled=True,
    llm_raw_text_enabled=True,
    tts_raw_text_enabled=True,
    audio_level_period_secs=0,
    function_call_report_level={"*": RTVIFunctionCallReportLevel.FULL},
)


async def _run_session(client_version: str, params: RTVIObserverParams = _EVERYTHING) -> list[dict]:
    """Hold a session that makes the server send every message it can.

    Args:
        client_version: The protocol version the client speaks.
        params: Which of the observer's messages are turned on.

    Returns:
        The messages the server sent, as they went on the wire.
    """
    session = await _Session.create(params)
    try:
        # Session: handshake, errors, and replies to client messages.
        await session.receive(
            "client-ready",
            {"version": client_version, "about": {"library": "conformance-test"}},
            id="ready",
        )
        await session.processor.set_bot_ready()
        await session.receive("not-a-message-type", id="unknown")
        await session.processor.send_error("The LLM service failed")
        await session.processor.send_server_message({"event": "order-updated"})
        client_message = RTVIClientMessageFrame(msg_id="cm", type="get-weather", data={})
        await session.push(RTVIServerResponseFrame(client_msg=client_message, data={"t": 21}))
        await session.push(RTVIServerResponseFrame(client_msg=client_message, error="No city"))
        await session.push(RTVIServerMessageFrame(data={"event": "order-shipped"}))
        await session.push(
            RTVIFlowNodeEnteredFrame(
                data=RTVI.FlowNodeEnteredMessageData(
                    node="verify.check_birthday",
                    previous_node="greet",
                    function="wants_to_book",
                    metadata={"step": 2},
                    function_metadata={"exit": "booking"},
                    parent="verify",
                )
            )
        )
        # Every kind of metric, so the document's metrics schema is checked whole.
        await session.push(
            MetricsFrame(
                data=[
                    TTFBMetricsData(processor="OpenAILLMService#0", value=0.4),
                    TTFAMetricsData(
                        processor="CartesiaTTSService#0", ttfa=0.6, ttfb=0.2, leading_silence=0.4
                    ),
                    TTFATMetricsData(
                        processor="OpenAILLMService#0", ttfat=0.9, ttfb=0.4, thinking_time=0.5
                    ),
                    ProcessingMetricsData(processor="OpenAILLMService#0", value=0.05),
                    LLMUsageMetricsData(
                        processor="OpenAILLMService#0",
                        value=LLMTokenUsage(
                            prompt_tokens=10, completion_tokens=20, total_tokens=30
                        ),
                    ),
                    STTUsageMetricsData(
                        processor="DeepgramSTTService#0", value=STTUsage(audio_seconds=1.5)
                    ),
                    TTSUsageMetricsData(processor="CartesiaTTSService#0", value=42),
                ]
            )
        )
        logger.info("Conformance test log line")
        await logger.complete()

        # The user speaks.
        await session.push(VADUserStartedSpeakingFrame())
        await session.push(UserStartedSpeakingFrame())
        await session.push(
            InputAudioRawFrame(audio=b"\1\0" * 160, sample_rate=16000, num_channels=1)
        )
        await session.push(
            TranscriptionFrame(text="What's the weather?", user_id="user_1", timestamp="now")
        )
        await session.push(VADUserStoppedSpeakingFrame())
        await session.push(UserStoppedSpeakingFrame())
        await session.push(UserMuteStartedFrame())
        await session.push(UserMuteStoppedFrame())
        context = LLMContext(messages=[{"role": "user", "content": "What's the weather?"}])
        await session.push(LLMContextFrame(context=context))

        # The bot answers, with a function call.
        await session.push(LLMFullResponseStartFrame())
        await session.push(LLMTextFrame("It's sunny."))
        await session.push(LLMMarkerResponseFrame(raw="✓ It's sunny.", marker="✓"))
        await session.push(LLMFullResponseEndFrame())
        call = FunctionCallFromLLM(
            function_name="get_weather",
            tool_call_id="call_1",
            arguments={"city": "Lisbon"},
            context=context,
        )
        await session.push(FunctionCallsStartedFrame(function_calls=[call]))
        await session.push(
            FunctionCallInProgressFrame(
                function_name="get_weather", tool_call_id="call_1", arguments={}
            )
        )
        await session.push(
            FunctionCallResultFrame(
                function_name="get_weather",
                tool_call_id="call_1",
                arguments={},
                result={"temperature": 21},
            )
        )
        # The deprecated way to send llm-function-call; it warns.
        with warnings.catch_warnings(record=True):
            await session.processor.handle_function_call(
                SimpleNamespace(function_name="get_weather", tool_call_id="call_1", arguments={})
            )
        await session.push(TTSStartedFrame())
        await session.push(BotStartedSpeakingFrame())
        await session.push(TTSAudioRawFrame(audio=b"\1\0" * 160, sample_rate=16000, num_channels=1))
        # A bot that speaks with several voices says who speaks each segment.
        speaker = TranscriptionSpeaker(label="Harper", number=1)
        spoken = AggregatedTextFrame("It's sunny.", TextType.SENTENCE, speaker=speaker)
        spoken.will_be_spoken = True
        await session.push(spoken, source=session.output)
        await session.push(
            TTSTextFrame("It's sunny.", TextType.SENTENCE, speaker=speaker), source=session.output
        )
        await session.push(InterruptionFrame())
        await session.push(BotStoppedSpeakingFrame())
        await session.push(TTSStoppedFrame())

        # A UI worker drives the client's UI.
        await session.push(RTVIUICommandFrame(command="toast", payload={"title": "Shipped"}))
        await session.push(RTVIUICommandFrame(command="open-cart", payload={"items": 2}))
        await session.push(RTVIUIJobGroupFrame(data=RTVI.UIJobGroupStartedData(job_id="job_1")))

        # Let the system log sink deliver what it queued.
        await asyncio.sleep(0)
        return session.sent
    finally:
        await session.cleanup()


class TestRTVIServerSends(unittest.IsolatedAsyncioTestCase):
    """What the server sends obeys each protocol version's document."""

    async def test_every_message_obeys_its_version(self):
        for version in _supported_versions():
            with self.subTest(version=version):
                spec = _Spec(version)
                sent = await _run_session(version)
                problems = [p for m in sent for p in spec.violations(m, version)]
                self.assertEqual(problems, [])

    async def test_the_session_sends_every_message_of_the_current_version(self):
        # A message the spec lists but this session never sends goes unchecked.
        # Add what makes the server send it to _run_session.
        spec = _Spec(RTVI.PROTOCOL_VERSION)
        sent = {m["type"] for m in await _run_session(RTVI.PROTOCOL_VERSION)}
        self.assertEqual(spec.server_types - sent, set())

    async def test_older_clients_only_get_the_messages_for_their_version(self):
        spec = _Spec(RTVI.PROTOCOL_VERSION)
        minimums = {
            m["x-rtvi-min-client-version"]
            for m in spec.messages.values()
            if "x-rtvi-min-client-version" in m
        }
        for minimum in sorted(minimums, key=_parse):
            # The newest client that is still too old for these messages.
            major, minor, _ = _parse(minimum)
            older = f"{major}.{minor - 1}.0" if minor else f"{major - 1}.0.0"
            with self.subTest(client_version=older):
                sent = await _run_session(older)
                problems = [p for m in sent for p in spec.violations(m, older)]
                self.assertEqual(problems, [])
                self.assertEqual(
                    {m["type"] for m in sent}, spec.server_types_for(older) & spec.server_types
                )


class TestRTVIServerReceives(unittest.IsolatedAsyncioTestCase):
    """What the server accepts obeys each protocol version's document."""

    async def _receive(self, version: str, type: str, data: Any) -> _Session:
        session = await _Session.create()
        self.addAsyncCleanup(session.cleanup)
        await session.receive(type, data, id="under-test")
        spec = _Spec(version)
        problems = [p for m in session.sent for p in spec.violations(m, version)]
        self.assertEqual(problems, [])
        return session

    async def test_examples_match_the_document(self):
        for version in _versions():
            spec = _Spec(version)
            for type in sorted(spec.client_types):
                example = spec.messages[type]["examples"][0]["payload"]
                with self.subTest(version=version, type=type):
                    errors = [e.message for e in spec.validator(type).iter_errors(example)]
                    self.assertEqual(errors, [])

    async def test_messages_the_document_forbids_get_an_error_response(self):
        # What the current document requires of a client message, the server
        # enforces: it answers a message without required data, missing a
        # required field, or with a field of the wrong type with an
        # error-response. Older documents aren't checked: a later version may
        # accept what they forbid, and their clients never send it.
        version = RTVI.PROTOCOL_VERSION
        spec = _Spec(version)
        for type in sorted(spec.client_types):
            for problem, data in spec.invalid_data(type):
                if (type, problem) in _LENIENT:
                    continue
                with self.subTest(type=type, problem=problem):
                    session = await self._receive(version, type, data)
                    responses = [m["type"] for m in session.responses_to("under-test")]
                    self.assertEqual(responses, ["error-response"])

    async def test_examples_are_accepted(self):
        for version in _supported_versions():
            spec = _Spec(version)
            for type in sorted(spec.client_types):
                example = spec.messages[type]["examples"][0]["payload"]
                with self.subTest(version=version, type=type):
                    session = await self._receive(version, type, example.get("data"))
                    self.assertEqual(session.responses_to("under-test"), [])

    async def test_unknown_fields_are_ignored(self):
        # A later protocol version can add a field to a client message's data.
        for version in _supported_versions():
            spec = _Spec(version)
            for type in sorted(spec.client_types):
                data = spec.messages[type]["examples"][0]["payload"].get("data")
                if not isinstance(data, dict):
                    continue
                with self.subTest(version=version, type=type):
                    session = await self._receive(version, type, {**data, "x_unknown": 1})
                    self.assertEqual(session.responses_to("under-test"), [])


class TestRTVIBehaviors(unittest.IsolatedAsyncioTestCase):
    """The server follows each of the document's behaviors.

    A behavior's test is named after its id: ``test_<id>``, with underscores.
    """

    async def _session(self, params: RTVIObserverParams | None = None) -> _Session:
        session = await _Session.create(params)
        self.addAsyncCleanup(session.cleanup)
        return session

    async def _ready(self, session: _Session, version: Any = RTVI.PROTOCOL_VERSION):
        data = {} if version is None else {"version": version}
        await session.receive("client-ready", data, id="ready")
        await session.processor.set_bot_ready()

    def test_every_behavior_has_a_test(self):
        for version in _supported_versions():
            for behavior in _Spec(version).document["x-rtvi-behaviors"]:
                with self.subTest(version=version, behavior=behavior["id"]):
                    self.assertTrue(hasattr(self, "test_" + behavior["id"].replace("-", "_")))

    async def test_bot_ready_answers_client_ready(self):
        session = await self._session()
        await self._ready(session)
        bot_ready = [m for m in session.sent if m["type"] == "bot-ready"]
        self.assertEqual([m["id"] for m in bot_ready], ["ready"])

    async def test_bot_ready_version(self):
        for client, expected in (
            (RTVI.PROTOCOL_VERSION, RTVI.PROTOCOL_VERSION),
            (RTVI.PROTOCOL_VERSION.split(".")[0] + ".0.0", RTVI.PROTOCOL_VERSION),
            ("1.2.0", "1.2.0"),
        ):
            with self.subTest(client=client):
                session = await self._session()
                await self._ready(session, client)
                (bot_ready,) = [m for m in session.sent if m["type"] == "bot-ready"]
                self.assertEqual(bot_ready["data"]["version"], expected)

    async def test_client_ready_version_check(self):
        major = int(RTVI.PROTOCOL_VERSION.split(".")[0])
        for version in (None, "2.x", "2.3", f"{major + 1}.0.0"):
            with self.subTest(version=version):
                session = await self._session()
                await self._ready(session, version)
                self.assertEqual(
                    [m["type"] for m in session.sent if m.get("id") == "ready"],
                    ["error-response", "bot-ready"],
                )
        for version in (RTVI.PROTOCOL_VERSION, "1.0.0"):
            with self.subTest(version=version):
                session = await self._session()
                await self._ready(session, version)
                self.assertEqual(session.responses_to("ready"), [])

    async def test_failed_request_gets_error_response(self):
        spec = _Spec(RTVI.PROTOCOL_VERSION)
        malformed = [
            (type, None)
            for type in sorted(spec.client_types)
            if "data" in spec.messages[type]["payload"]["required"]
        ]
        for type, data in [("not-a-message-type", None), *malformed]:
            with self.subTest(type=type):
                session = await self._session()
                await session.receive(type, data, id="under-test")
                responses = session.responses_to("under-test")
                self.assertEqual([m["type"] for m in responses], ["error-response"])

    async def test_invalid_message_gets_error(self):
        session = await self._session()
        no_id = {"label": RTVI.MESSAGE_LABEL, "type": "send-text", "data": {"content": "Hi"}}
        await session.receive_transport_message(no_id)
        self.assertEqual([m["type"] for m in session.sent], ["error"])

        session = await self._session()
        not_rtvi = {"label": "other", "type": "send-text", "id": "1"}
        await session.receive_transport_message(not_rtvi)
        self.assertEqual(session.sent, [])

    async def test_client_message_answer(self):
        session = await self._session()
        await session.receive("client-message", {"t": "get-weather", "d": {}}, id="cm")
        (request,) = [f for f in session.pushed if isinstance(f, RTVIClientMessageFrame)]
        await session.push(RTVIServerResponseFrame(client_msg=request, data={"temperature": 21}))
        await session.push(RTVIServerResponseFrame(client_msg=request, error="No city"))
        client_message = RTVI.ClientMessage(msg_id="cm", type="get-weather", data={})
        await session.processor.send_server_response(client_message, {"temperature": 21})
        await session.processor.send_error_response(client_message, "No city")
        answers = session.responses_to("cm")
        self.assertEqual(
            [m["type"] for m in answers],
            ["server-response", "error-response", "server-response", "error-response"],
        )
        for answer in answers:
            if answer["type"] == "server-response":
                self.assertEqual(answer["data"]["t"], "get-weather")

    async def test_disconnect_bot_ends_session(self):
        session = await self._session()
        await session.receive("disconnect-bot")
        self.assertTrue(any(isinstance(f, EndWorkerFrame) for f in session.pushed))

    async def test_messages_turned_off(self):
        spec = _Spec(RTVI.PROTOCOL_VERSION)
        # The param that turns each message on.
        switches = {
            m["name"]: m["x-rtvi-enabled-by"]
            for m in spec.messages.values()
            if "x-rtvi-enabled-by" in m
        }
        for field in sorted(set(switches.values())):
            with self.subTest(off=field):
                params = dataclasses.replace(_EVERYTHING, **{field: False})
                sent = {m["type"] for m in await _run_session(RTVI.PROTOCOL_VERSION, params)}
                turned_off = {type for type, f in switches.items() if f == field}
                self.assertEqual(sent & turned_off, set())
                # Turning one off leaves the rest on.
                self.assertTrue(set(switches) - turned_off <= sent)

    def _spoken(self, text: str) -> AggregatedTextFrame:
        frame = AggregatedTextFrame(text, TextType.SENTENCE)
        frame.will_be_spoken = True
        return frame

    async def test_current_version_before_client_ready(self):
        # llm-raw-text is for clients of 2.2.0 and later.
        session = await self._session(RTVIObserverParams(llm_raw_text_enabled=True))
        await session.push(LLMTextFrame("Hello."))
        self.assertIn("llm-raw-text", [m["type"] for m in session.sent])
        session.sent.clear()
        await self._ready(session, "2.1.0")
        await session.push(LLMTextFrame("Hello."))
        self.assertNotIn("llm-raw-text", [m["type"] for m in session.sent])

    async def test_spoken_output_waits_for_speech(self):
        session = await self._session()
        await self._ready(session)
        await session.push(self._spoken("It's sunny."), source=session.output)
        await session.push(self._spoken("In Lisbon."), source=session.output)
        self.assertNotIn("bot-output", [m["type"] for m in session.sent])
        await session.push(BotStartedSpeakingFrame())
        after = [m for m in session.sent if m["type"] in ("bot-started-speaking", "bot-output")]
        self.assertEqual(
            [(m["type"], m.get("data", {}).get("text")) for m in after],
            [
                ("bot-started-speaking", None),
                ("bot-output", "It's sunny."),
                ("bot-output", "In Lisbon."),
            ],
        )

    async def test_interruption_drops_unspoken_output(self):
        session = await self._session()
        await self._ready(session)
        await session.push(self._spoken("It's sunny."), source=session.output)
        await session.push(InterruptionFrame())
        await session.push(BotStartedSpeakingFrame())
        types = [m["type"] for m in session.sent]
        self.assertIn("bot-interrupted", types)
        self.assertNotIn("bot-output", types)


if __name__ == "__main__":
    unittest.main()
