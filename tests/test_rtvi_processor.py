#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

import asyncio
import base64
import unittest
import warnings
from dataclasses import dataclass
from typing import Any
from unittest.mock import Mock

from pydantic import ValidationError

import pipecat.processors.frameworks.rtvi.models as RTVI
from pipecat.audio.dtmf.types import KeypadEntry
from pipecat.frames.frames import (
    ClientDisconnectedFrame,
    ClientFunctionCallResultFrame,
    EndFrame,
    Frame,
    InputAudioRawFrame,
    InputDTMFFrame,
    InputTransportMessageFrame,
    InputTransportStartAudioStreamingFrame,
    InterruptionFrame,
    LLMConfigureOutputFrame,
    LLMContextFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMMessagesAppendFrame,
    LLMTextFrame,
    OutputTransportMessageUrgentFrame,
    StartFrame,
    UserFileRawFrame,
    UserImageRawFrame,
)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineWorker
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import LLMContextAggregatorPair
from pipecat.processors.frame_processor import FrameDirection
from pipecat.processors.frameworks.rtvi.frames import RTVIClientMessageFrame, RTVISendTextFrame
from pipecat.processors.frameworks.rtvi.processor import RTVIProcessor
from pipecat.services.llm_service import LLMService
from pipecat.services.settings import LLMSettings
from pipecat.utils.asyncio.task_manager import TaskManager
from pipecat.workers.runner import WorkerRunner
from tests.frame_processor_helpers import frame_processor_setup

# The id of the client message that marks the end of the messages before it.
_SYNC_ID = "sync"


class _Client:
    """A started RTVIProcessor, the client messages it gets and what it pushes."""

    def __init__(self):
        self.processor = RTVIProcessor()
        self.processor.push_frame = self._record
        # The transport messages the processor sends, and every other frame it pushes.
        self.sent: list[dict] = []
        self.pushed: list = []
        self._synced = asyncio.Event()

    async def start(self):
        await self.processor.setup(frame_processor_setup(TaskManager()))
        await self.processor.process_frame(StartFrame(), FrameDirection.DOWNSTREAM)
        self.pushed.clear()

    async def cleanup(self):
        await self.processor.cleanup()

    async def receive(self, type: str, data: Any = None, id: str = "msg-1"):
        """Handle a client message, and wait until the processor is done with it."""
        message = {"label": RTVI.MESSAGE_LABEL, "type": type, "id": id}
        if data is not None:
            message["data"] = data
        await self.receive_frame(InputTransportMessageFrame(message=message))

    async def receive_frame(self, frame: InputTransportMessageFrame):
        """Handle a transport message, and wait until the processor is done with it."""
        await self.processor.process_frame(frame, FrameDirection.DOWNSTREAM)
        # Messages are handled in order, so once this one is, so is the one before.
        self._synced.clear()
        await self.processor.handle_message(
            RTVI.Message(type="client-message", id=_SYNC_ID, data={"t": "sync"})
        )
        await asyncio.wait_for(self._synced.wait(), timeout=5)

    def errors(self) -> list[str]:
        """The errors the processor answered with."""
        return [m["data"]["error"] for m in self.sent if m["type"] == "error-response"]

    async def _record(self, frame, direction=FrameDirection.DOWNSTREAM):
        if isinstance(frame, RTVIClientMessageFrame) and frame.msg_id == _SYNC_ID:
            self._synced.set()
        elif isinstance(frame, OutputTransportMessageUrgentFrame):
            self.sent.append(frame.message)
        else:
            self.pushed.append(frame)


class _ClientTestCase(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.client = await self._client()

    async def _client(self) -> _Client:
        client = _Client()
        await client.start()
        self.addAsyncCleanup(client.cleanup)
        return client


class TestRTVIClientReadyVersionHandling(_ClientTestCase):
    async def _client_ready(self, version: str | None, client: _Client | None = None):
        """Send client-ready with ``version``, or with no data when it's None."""
        client = client or self.client
        data = None
        if version is not None:
            data = {"version": version, "about": {"library": "test-client"}}
        await client.receive("client-ready", data, id="req-1")

    # -- Fully compatible versions (protocol major 2) -------------------------

    async def test_valid_version_2_0_0_sends_no_error(self):
        await self._client_ready("2.0.0")
        self.assertEqual(self.client.errors(), [])
        self.assertEqual(self.client.processor.client_version, [2, 0, 0])

    async def test_valid_version_2_3_1_sends_no_error(self):
        await self._client_ready("2.3.1")
        self.assertEqual(self.client.errors(), [])
        self.assertEqual(self.client.processor.client_version, [2, 3, 1])

    # -- Deprecated legacy version (1.4.x) ------------------------------------

    # TODO: enable this once RTVI 2.0.0 is supported by all our client SDKs, and we start to emit the warnings again.
    # async def test_legacy_version_1_4_0_sends_deprecation_warning(self):
    #     """1.4.x clients receive a deprecation warning but the connection is allowed."""
    #     await self._client_ready("1.4.0")
    #     (warning_msg,) = self.client.errors()
    #     self.assertIn("deprecated", warning_msg)
    #     self.assertIn("1.4.0", warning_msg)
    #     self.assertEqual(self.client.processor.client_version, [1, 4, 0])

    async def test_legacy_version_sets_client_ready(self):
        """1.4.x clients still become client-ready despite the warning."""
        await self._client_ready("1.4.0")
        self.assertTrue(self.client.processor.client_ready)

    async def test_legacy_version_1_0_0_sets_client_ready(self):
        """Any 1.x client is accepted as legacy."""
        await self._client_ready("1.0.0")
        self.assertEqual(self.client.errors(), [])
        self.assertTrue(self.client.processor.client_ready)

    async def test_legacy_version_1_2_0_sets_client_ready(self):
        """Any 1.x client is accepted as legacy."""
        await self._client_ready("1.2.0")
        self.assertEqual(self.client.errors(), [])
        self.assertTrue(self.client.processor.client_ready)

    # -- Incompatible versions ------------------------------------------------

    async def test_version_below_1_0_0_sends_error(self):
        await self._client_ready("0.3.0")
        (error_msg,) = self.client.errors()
        self.assertIn("0.3.0", error_msg)
        self.assertIn("not compatible", error_msg)

    async def test_no_version_sends_error(self):
        """Client sends no data."""
        await self._client_ready(None)
        (error_msg,) = self.client.errors()
        self.assertIn("unknown", error_msg)

    async def test_invalid_version_format_sends_error(self):
        bad_versions = ["not-a-version", "123", "1.2.3.0", "junk", "1.2"]
        for version in bad_versions:
            with self.subTest(version=version):
                client = await self._client()
                await self._client_ready(version, client)
                (error_msg,) = client.errors()
                self.assertIn("Invalid client version format", error_msg)
                self.assertIn(version, error_msg)

    async def test_error_message_includes_compatibility_warning(self):
        """Incompatible version errors should append the compatibility warning."""
        for version in ["0.9.9", "3.0.0"]:
            with self.subTest(version=version):
                client = await self._client()
                await self._client_ready(version, client)
                (error_msg,) = client.errors()
                self.assertIn("Compatibility issues may occur", error_msg)

    async def test_client_ready_is_set_even_on_version_error(self):
        """Client-ready state should be set regardless of version errors."""
        await self._client_ready("0.3.0")
        self.assertTrue(self.client.processor.client_ready)

    async def test_client_ready_is_set_when_no_data(self):
        await self._client_ready(None)
        self.assertTrue(self.client.processor.client_ready)

    async def test_client_ready_pushes_start_audio_streaming_frame(self):
        await self._client_ready(None)
        self.assertTrue(
            any(isinstance(f, InputTransportStartAudioStreamingFrame) for f in self.client.pushed)
        )


class TestRTVIFrameBasedAudio(_ClientTestCase):
    async def test_transport_param_is_deprecated(self):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            processor = RTVIProcessor(transport=Mock())
        self.assertTrue(any(issubclass(w.category, DeprecationWarning) for w in caught))
        await processor.cleanup()

    async def test_raw_audio_pushes_input_audio_frame_downstream(self):
        await self.client.receive(
            "raw-audio", {"base64Audio": "AAAA", "sampleRate": 16000, "numChannels": 1}
        )
        pushed = self.client.pushed
        self.assertEqual(self.client.errors(), [])
        self.assertEqual(len(pushed), 1)
        self.assertIsInstance(pushed[0], InputAudioRawFrame)
        self.assertEqual(pushed[0].sample_rate, 16000)

    async def test_raw_audio_batch_pushes_one_frame_per_chunk_in_order(self):
        chunks = [base64.b64encode(b"\x01\x00").decode(), base64.b64encode(b"\x02\x00").decode()]
        await self.client.receive(
            "raw-audio-batch", {"base64AudioBatch": chunks, "sampleRate": 16000, "numChannels": 1}
        )
        self.assertEqual(self.client.errors(), [])
        self.assertEqual([f.audio for f in self.client.pushed], [b"\x01\x00", b"\x02\x00"])

    async def test_function_call_result_pushes_client_function_call_result_frame(self):
        await self.client.receive(
            "llm-function-call-result",
            {
                "function_name": "get_location",
                "tool_call_id": "call_1",
                "arguments": {},
                "result": {"city": "Lisbon"},
            },
        )
        pushed = self.client.pushed
        self.assertEqual(len(pushed), 1)
        self.assertIsInstance(pushed[0], ClientFunctionCallResultFrame)
        self.assertEqual(pushed[0].tool_call_id, "call_1")
        self.assertEqual(pushed[0].result, {"city": "Lisbon"})

    async def test_raw_audio_without_sample_rate_gets_error_response(self):
        await self.client.receive("raw-audio", {"base64Audio": "AAAA", "numChannels": 1})
        self.assertEqual(len(self.client.errors()), 1)
        self.assertEqual(self.client.pushed, [])

    async def test_raw_audio_batch_with_bad_chunk_pushes_nothing(self):
        await self.client.receive(
            "raw-audio-batch",
            {"base64AudioBatch": ["AAAA", "not base64!"], "sampleRate": 16000, "numChannels": 1},
        )
        self.assertEqual(len(self.client.errors()), 1)
        self.assertEqual(self.client.pushed, [])


class TestRTVIDTMF(_ClientTestCase):
    async def test_dtmf_pushes_input_dtmf_frame_downstream(self):
        await self.client.receive("dtmf", {"buttons": ["1"]})
        pushed = self.client.pushed
        self.assertEqual(len(pushed), 1)
        self.assertIsInstance(pushed[0], InputDTMFFrame)
        self.assertEqual(pushed[0].button, KeypadEntry.ONE)

    async def test_dtmf_sequence_pushes_one_frame_per_key_in_order(self):
        await self.client.receive("dtmf", {"buttons": ["1", "2", "#"]})
        pushed = self.client.pushed
        self.assertEqual(len(pushed), 3)
        for frame in pushed:
            self.assertIsInstance(frame, InputDTMFFrame)
        self.assertEqual(
            [f.button for f in pushed], [KeypadEntry.ONE, KeypadEntry.TWO, KeypadEntry.POUND]
        )

    def test_dtmf_input_data_rejects_invalid_button(self):
        with self.assertRaises(ValidationError):
            RTVI.DTMFInputData.model_validate({"buttons": ["1", "Z"]})

    def test_dtmf_input_data_rejects_empty_list(self):
        with self.assertRaises(ValidationError):
            RTVI.DTMFInputData.model_validate({"buttons": []})

    def test_dtmf_input_data_rejects_legacy_button_field(self):
        with self.assertRaises(ValidationError):
            RTVI.DTMFInputData.model_validate({"button": "1"})


class TestRTVISendFile(_ClientTestCase):
    async def _send_file(
        self, source, *, fmt="application/pdf", name=None, content="", options=None
    ):
        data = RTVI.SendFileData(
            content=content,
            file=RTVI.File(format=fmt, name=name, source=source),
            options=options or RTVI.SendFileOptions(run_immediately=False, audio_response=True),
        )
        await self.client.receive("send-file", data.model_dump())

    def _pushed_frames(self):
        """What the processor pushed, without the interruptions it broadcast."""
        return [f for f in self.client.pushed if not isinstance(f, InterruptionFrame)]

    def _interrupted(self) -> bool:
        return any(isinstance(f, InterruptionFrame) for f in self.client.pushed)

    # -- FileBytes ------------------------------------------------------------

    async def test_file_bytes_pdf_pushes_user_file_frame(self):
        raw = b"%PDF-1.4 fake content"
        b64 = base64.b64encode(raw).decode()
        await self._send_file(RTVI.FileBytes(bytes=b64), fmt="application/pdf")

        frames = self._pushed_frames()
        self.assertEqual(len(frames), 1)
        self.assertIsInstance(frames[0], UserFileRawFrame)
        self.assertEqual(frames[0].file, f"data:application/pdf;base64,{b64}")
        self.assertEqual(frames[0].format, "application/pdf")

    async def test_file_bytes_pdf_stores_filename(self):
        raw = b"%PDF-1.4 fake content"
        b64 = base64.b64encode(raw).decode()
        await self._send_file(RTVI.FileBytes(bytes=b64), fmt="application/pdf", name="report.pdf")

        frames = self._pushed_frames()
        self.assertEqual(frames[0].filename, "report.pdf")

    async def test_file_bytes_image_pushes_user_image_frame_with_bytes(self):
        raw = b"\x89PNG\r\n\x1a\n fake png"
        b64 = base64.b64encode(raw).decode()
        await self._send_file(RTVI.FileBytes(bytes=b64), fmt="image/png")

        frames = self._pushed_frames()
        self.assertEqual(len(frames), 1)
        self.assertIsInstance(frames[0], UserImageRawFrame)
        self.assertIsInstance(frames[0].image, bytes)
        self.assertEqual(frames[0].image, raw)

    # -- FileBytes carrying a full data URL -----------------------------------

    async def test_file_bytes_data_url_not_double_wrapped(self):
        raw = b"%PDF-1.4 fake content"
        b64 = base64.b64encode(raw).decode()
        data_url = f"data:application/pdf;base64,{b64}"
        await self._send_file(RTVI.FileBytes(bytes=data_url), fmt="application/pdf")

        frames = self._pushed_frames()
        self.assertEqual(len(frames), 1)
        self.assertIsInstance(frames[0], UserFileRawFrame)
        self.assertEqual(frames[0].file, data_url)

    async def test_file_bytes_image_data_url_decodes_to_raw_bytes(self):
        raw = b"\x89PNG\r\n\x1a\n fake png"
        b64 = base64.b64encode(raw).decode()
        data_url = f"data:image/png;base64,{b64}"
        await self._send_file(RTVI.FileBytes(bytes=data_url), fmt="image/png")

        frames = self._pushed_frames()
        self.assertEqual(len(frames), 1)
        self.assertIsInstance(frames[0], UserImageRawFrame)
        self.assertEqual(frames[0].image, raw)

    # -- FileUrl (always passed through unresolved) ----------------------------

    async def test_file_url_pushes_user_file_frame_with_url_source(self):
        await self._send_file(
            RTVI.FileUrl(url="https://example.com/doc.pdf"),
            fmt="application/pdf",
        )

        frames = self._pushed_frames()
        self.assertEqual(len(frames), 1)
        self.assertIsInstance(frames[0], UserFileRawFrame)
        self.assertEqual(frames[0].type, "url")
        self.assertEqual(frames[0].file, "https://example.com/doc.pdf")

    async def test_file_url_image_pushes_user_file_frame_not_image_frame(self):
        """A URL-sourced image stays a file frame; resolution happens at the LLM service."""
        await self._send_file(
            RTVI.FileUrl(url="https://example.com/photo.png"),
            fmt="image/png",
        )

        frames = self._pushed_frames()
        self.assertEqual(len(frames), 1)
        self.assertIsInstance(frames[0], UserFileRawFrame)
        self.assertEqual(frames[0].type, "url")

    async def test_file_url_cloud_and_storage_schemes_pass_through(self):
        for url in (
            "s3://my-bucket/doc.pdf",
            "gs://my-bucket/doc.pdf",
            "pipecat:0123456789abcdef0123456789abcdef",
        ):
            with self.subTest(url=url):
                self.client.pushed.clear()
                await self._send_file(RTVI.FileUrl(url=url), fmt="application/pdf")

                frames = self._pushed_frames()
                self.assertEqual(len(frames), 1)
                self.assertIsInstance(frames[0], UserFileRawFrame)
                self.assertEqual(frames[0].type, "url")
                self.assertEqual(frames[0].file, url)

    # -- Options ---------------------------------------------------------------

    async def test_run_immediately_true_interrupts_bot(self):
        await self._send_file(
            RTVI.FileUrl(url="https://example.com/doc.pdf"),
            fmt="application/pdf",
            options=RTVI.SendFileOptions(run_immediately=True),
        )

        self.assertTrue(self._interrupted())
        frames = self._pushed_frames()
        self.assertEqual(len(frames), 1)
        self.assertTrue(frames[0].run_llm)

    async def test_run_immediately_false_does_not_interrupt_bot(self):
        await self._send_file(
            RTVI.FileUrl(url="https://example.com/doc.pdf"),
            fmt="application/pdf",
        )

        self.assertFalse(self._interrupted())
        frames = self._pushed_frames()
        self.assertFalse(frames[0].run_llm)


class _ReplyingLLM(LLMService):
    """Answers each context, and keeps the context's messages and the text it answered with."""

    def __init__(self, *, stall_first: bool = False):
        super().__init__(settings=LLMSettings(model="test-model"))
        self.messages: list[list] = []
        self.texts: list[LLMTextFrame] = []
        self.stalled = asyncio.Event()
        self.replied = asyncio.Event()
        self._stall_first = stall_first

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        if not isinstance(frame, LLMContextFrame):
            await self.push_frame(frame, direction)
            return
        self.messages.append(list(frame.context.get_messages()))
        if self._stall_first and len(self.messages) == 1:
            self.stalled.set()
            await asyncio.Event().wait()
        await self.push_frame(LLMFullResponseStartFrame())
        text = LLMTextFrame("It's a cat.")
        self.texts.append(text)
        await self.push_frame(text)
        await self.push_frame(LLMFullResponseEndFrame())
        self.replied.set()


class TestRTVISendFileReply(unittest.IsolatedAsyncioTestCase):
    async def _reply_to_file(
        self, source: dict, *, interrupted_options: dict | None = None, **options
    ) -> _ReplyingLLM:
        """Send a file to a bot, and wait for its reply.

        With ``interrupted_options``, the file is first sent with those options,
        and sent again while the bot is still working on its reply.
        """
        llm = _ReplyingLLM(stall_first=interrupted_options is not None)
        aggregators = LLMContextAggregatorPair(LLMContext())
        worker = PipelineWorker(
            Pipeline([aggregators.user(), llm, aggregators.assistant()]),
            enable_rtvi=True,
            cancel_on_idle_timeout=False,
        )
        started = asyncio.Event()

        @worker.event_handler("on_pipeline_started")
        async def on_pipeline_started(worker, frame):
            started.set()

        runner = WorkerRunner(handle_sigint=False)
        await runner.add_workers(worker)
        running = asyncio.create_task(runner.run())
        try:
            await asyncio.wait_for(started.wait(), timeout=5)

            async def send_file(file_options: dict):
                message = {
                    "label": RTVI.MESSAGE_LABEL,
                    "type": "send-file",
                    "id": "msg-1",
                    "data": {
                        "content": "What is this?",
                        "file": {"format": "image/png", "source": source},
                        "options": file_options,
                    },
                }
                await worker.queue_frame(InputTransportMessageFrame(message=message))

            if interrupted_options is not None:
                await send_file(interrupted_options)
                await asyncio.wait_for(llm.stalled.wait(), timeout=5)
            await send_file(options)
            await asyncio.wait_for(llm.replied.wait(), timeout=5)
        finally:
            await worker.queue_frame(EndFrame())
            await asyncio.wait_for(running, timeout=5)
        return llm

    async def test_a_text_only_reply_to_a_file_skips_the_tts(self):
        sources = [
            {"type": "url", "url": "https://example.com/cat.png"},
            {"type": "bytes", "bytes": base64.b64encode(b"\x89PNG").decode()},
        ]
        for source in sources:
            with self.subTest(source=source["type"]):
                llm = await self._reply_to_file(source, audio_response=False)

                self.assertEqual([frame.skip_tts for frame in llm.texts], [True])
                (messages,) = llm.messages
                self.assertEqual([message["role"] for message in messages], ["user"])

    async def test_a_reply_to_a_file_is_spoken_by_default(self):
        llm = await self._reply_to_file({"type": "url", "url": "https://example.com/cat.png"})

        (text,) = llm.texts
        self.assertFalse(text.skip_tts)
        self.assertEqual(len(llm.messages), 1)

    async def test_a_reply_is_spoken_after_an_interrupted_text_only_one(self):
        llm = await self._reply_to_file(
            {"type": "url", "url": "https://example.com/cat.png"},
            interrupted_options={"audio_response": False},
        )

        self.assertEqual(len(llm.messages), 2)
        (text,) = llm.texts
        self.assertFalse(text.skip_tts)


@dataclass
class ParticipantMessageFrame(InputTransportMessageFrame):
    """A transport message that names its sender, as Daily's and LiveKit's do."""

    participant_id: str | None = None


class TestRTVISendText(_ClientTestCase):
    def _send_text_message(self, **options):
        return {
            "label": RTVI.MESSAGE_LABEL,
            "type": "send-text",
            "id": "msg-1",
            "data": {"content": "Hello.", "options": {"run_immediately": False, **options}},
        }

    async def test_the_text_is_acknowledged_once_it_is_appended(self):
        await self.client.receive_frame(InputTransportMessageFrame(self._send_text_message()))

        frames = self.client.pushed
        self.assertEqual([type(f) for f in frames], [LLMMessagesAppendFrame, RTVISendTextFrame])
        self.assertEqual((frames[1].msg_id, frames[1].text), ("msg-1", "Hello."))

    async def test_the_text_is_acknowledged_with_the_sender_the_transport_names(self):
        await self.client.receive_frame(
            ParticipantMessageFrame(message=self._send_text_message(), participant_id="user")
        )

        frame = self.client.pushed[-1]
        self.assertIsInstance(frame, RTVISendTextFrame)
        self.assertEqual((frame.msg_id, frame.user_id), ("msg-1", "user"))

    async def test_the_text_is_acknowledged_without_a_sender_the_transport_doesnt_name(self):
        await self.client.receive_frame(
            InputTransportMessageFrame(message=self._send_text_message())
        )

        frame = self.client.pushed[-1]
        self.assertIsInstance(frame, RTVISendTextFrame)
        self.assertEqual((frame.msg_id, frame.user_id), ("msg-1", None))

    async def test_the_text_is_acknowledged_before_the_tts_setting_is_restored(self):
        await self.client.receive_frame(
            InputTransportMessageFrame(self._send_text_message(audio_response=False))
        )

        self.assertEqual(
            [type(f) for f in self.client.pushed],
            [
                LLMConfigureOutputFrame,
                LLMMessagesAppendFrame,
                RTVISendTextFrame,
                LLMConfigureOutputFrame,
            ],
        )


class TestRTVITransportMessage(_ClientTestCase):
    async def test_a_message_that_isnt_a_dict_is_ignored(self):
        # A client can send any JSON value, but only a dict can be an RTVI message.
        for message in (["hello"], "hello", 1, None):
            with self.subTest(message=message):
                await self.client.receive_frame(InputTransportMessageFrame(message=message))
                self.assertEqual(self.client.sent, [])
                self.assertEqual(self.client.pushed, [])


class TestRTVIClientDisconnected(_ClientTestCase):
    def _ready_frame(self, version: str, participant_id: str | None = None):
        message = {
            "label": RTVI.MESSAGE_LABEL,
            "type": "client-ready",
            "id": f"ready-{version}",
            "data": {"version": version, "about": {"library": "test-client"}},
        }
        return ParticipantMessageFrame(message=message, participant_id=participant_id)

    async def _disconnect(self, client_id: str | None = None):
        await self.client.processor.process_frame(
            ClientDisconnectedFrame(client_id=client_id), FrameDirection.UPSTREAM
        )

    async def _sync(self):
        await self.client.receive("client-message", {"t": "app"}, id="after")

    async def test_disconnect_clears_the_negotiated_client(self):
        await self.client.receive_frame(self._ready_frame("2.2.0"))
        await self._disconnect()
        await self._sync()

        self.assertFalse(self.client.processor.client_ready)
        self.assertEqual(self.client.processor.client_version, [0, 0, 0])

    async def test_disconnect_is_passed_on(self):
        await self._disconnect()
        await self._sync()

        self.assertTrue(any(isinstance(f, ClientDisconnectedFrame) for f in self.client.pushed))

    async def test_a_client_ready_sent_before_the_disconnect_does_not_survive_it(self):
        # Neither frame waits for the other, so the client-ready is still queued
        # when the disconnect arrives.
        await self.client.processor.process_frame(
            self._ready_frame("2.2.0"), FrameDirection.UPSTREAM
        )
        await self._disconnect()
        await self._sync()

        self.assertFalse(self.client.processor.client_ready)
        self.assertEqual(self.client.processor.client_version, [0, 0, 0])

    async def test_the_next_client_negotiates_its_own_version(self):
        await self.client.receive_frame(self._ready_frame("2.2.0"))
        await self._disconnect()
        await self.client.receive_frame(self._ready_frame("2.4.0"))

        self.assertTrue(self.client.processor.client_ready)
        self.assertEqual(self.client.processor.client_version, [2, 4, 0])

    async def test_another_participant_leaving_keeps_the_negotiated_client(self):
        await self.client.receive_frame(self._ready_frame("2.2.0", participant_id="user"))
        await self._disconnect(client_id="observer")
        await self._sync()

        self.assertTrue(self.client.processor.client_ready)
        self.assertEqual(self.client.processor.client_version, [2, 2, 0])

    async def test_the_negotiated_participant_leaving_clears_it(self):
        await self.client.receive_frame(self._ready_frame("2.2.0", participant_id="user"))
        await self._disconnect(client_id="user")
        await self._sync()

        self.assertFalse(self.client.processor.client_ready)
        self.assertEqual(self.client.processor.client_version, [0, 0, 0])

    async def test_a_replacement_that_negotiated_first_survives_the_old_participant_leaving(
        self,
    ):
        # A rejoining participant can send client-ready before the room reports
        # its previous session gone.
        await self.client.receive_frame(self._ready_frame("2.2.0", participant_id="old"))
        await self.client.receive_frame(self._ready_frame("2.4.0", participant_id="new"))
        await self._disconnect(client_id="old")
        await self._sync()

        self.assertTrue(self.client.processor.client_ready)
        self.assertEqual(self.client.processor.client_version, [2, 4, 0])


if __name__ == "__main__":
    unittest.main()
