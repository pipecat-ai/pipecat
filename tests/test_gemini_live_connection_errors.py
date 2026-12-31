#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for how GeminiLiveLLMService reports Live connection failures.

The service must report a session that fails to open, a connection that keeps
failing and a failed send as errors the pipeline can act on, so
``ProcessorUnusablePolicy`` applies instead of the bot staying silent.

A fake stands in for google-genai's ``client.aio.live``: each ``connect()``
attempt either raises or yields a scripted session, and sessions raise the
same exceptions google-genai and websockets raise in production (``APIError``
for a Live socket closed with an error code, ``ConnectionClosedError`` for a
send on a closed socket). No network or API key is needed.

A connection that drops while the bot is speaking must also end that reply, as
the server will never complete it.
"""

import asyncio
import contextlib
import time
import unittest
from collections.abc import Callable

from pipecat.frames.frames import (
    EndFrame,
    ErrorFrame,
    Frame,
    InputAudioRawFrame,
    LLMContextFrame,
    LLMFullResponseEndFrame,
    TTSStartedFrame,
    TTSStoppedFrame,
)
from pipecat.pipeline.worker import ProcessorUnusablePolicy
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.services.google.gemini_live.llm import MAX_CONSECUTIVE_FAILURES
from tests.gemini_live_helpers import (
    BOT_AUDIO,
    FakeLiveAPI,
    FakeLiveSession,
    LivePipeline,
    api_error,
    connection_closed,
    connection_dropped,
    shortened_sleeps,
    wait_until,
)

RUN_TIMEOUT_SECS = 5

# The service's EndFrame deferral, and what the mid-reply tests shorten it to,
# so a deferred EndFrame shows up as a slow end rather than a hung test.
END_FRAME_DEFERRAL_DEFAULT_SECS = 30.0
END_FRAME_DEFERRAL_SECS = 2.0


def _setup_rejected() -> Exception:
    """What google-genai raises when the server rejects the session setup."""
    return api_error(
        1008, "models/gemini-x is not found for API version v1beta, or is not supported"
    )


class _PipelineTestCase(unittest.IsolatedAsyncioTestCase):
    """Runs the service in a pipeline with a fake Live API.

    The worker uses ``ProcessorUnusablePolicy.END``, so a failure the pipeline
    can act on shows up as an unusable-processor error and ends the run.
    """

    def setUp(self):
        self.unusable: list[ErrorFrame] = []

    def make_pipeline(self, script: Callable[[int], FakeLiveSession | Exception]) -> LivePipeline:
        self.live = FakeLiveAPI(script)
        self.llm = self.live.service()
        self.pipeline = LivePipeline(
            self.llm, processor_unusable_policy=ProcessorUnusablePolicy.END
        )
        self.collector = self.pipeline.downstream

        @self.pipeline.worker.event_handler("on_pipeline_error")
        async def on_pipeline_error(worker, frame):
            if frame.processor and not frame.processor.is_usable:
                self.unusable.append(frame)

        return self.pipeline

    async def run_until_ended(self, pipeline: LivePipeline, failure: str):
        """Run the pipeline; fail with ``failure`` if it hasn't ended in time."""
        try:
            async with asyncio.timeout(RUN_TIMEOUT_SECS):
                await pipeline.run()
        except TimeoutError:
            self.fail(f"{failure} (pipeline still running after {RUN_TIMEOUT_SECS}s)")

    def assert_service_unusable(self):
        self.assertFalse(self.llm.is_usable, "service should be marked unusable")
        self.assertEqual(len(self.unusable), 1, "expected one unusable-processor error")
        self.assertIs(self.unusable[0].processor, self.llm)


class TestConnectionErrorsEndThePipeline(_PipelineTestCase):
    """A failure the service can't recover from ends the pipeline."""

    async def test_session_that_fails_to_open_is_retried_then_marks_service_unusable(self):
        """The server rejects the setup (1008), so no session ever opens."""
        pipeline = self.make_pipeline(lambda attempt: _setup_rejected())

        await self.run_until_ended(pipeline, "a session that fails to open should end the pipeline")

        self.assertEqual(self.live.attempts, MAX_CONSECUTIVE_FAILURES)
        self.assert_service_unusable()

    async def test_giving_up_after_max_failures_marks_service_unusable(self):
        """Every session drops right away (1011) until the service gives up."""

        def script(attempt: int) -> FakeLiveSession:
            session = FakeLiveSession()
            session.deliver(connection_dropped())
            return session

        pipeline = self.make_pipeline(script)

        await self.run_until_ended(pipeline, "giving up on reconnecting should end the pipeline")

        self.assertEqual(self.live.attempts, MAX_CONSECUTIVE_FAILURES)
        self.assert_service_unusable()

    async def test_send_error_marks_service_unusable(self):
        """Sending the initial context fails because the socket is gone."""
        pipeline = self.make_pipeline(
            lambda attempt: FakeLiveSession(send_error=connection_closed())
        )
        context = LLMContext(messages=[{"role": "user", "content": "Hello!"}])

        async def send_context_once_connected():
            await self.live.connected()
            await pipeline.worker.queue_frame(LLMContextFrame(context=context))

        sender = asyncio.create_task(send_context_once_connected())
        try:
            await self.run_until_ended(pipeline, "a send error should end the pipeline")
        finally:
            await sender

        self.assert_service_unusable()


class TestConnectionDroppedMidReply(_PipelineTestCase):
    """A connection that drops while the bot is speaking ends that reply."""

    def assert_reply_ended(self):
        self.assertEqual(self.collector.count(TTSStartedFrame), 1)
        self.assertEqual(
            self.collector.count(TTSStoppedFrame), 1, "the cut-off reply was never ended"
        )
        self.assertEqual(self.collector.count(LLMFullResponseEndFrame), 1)

    async def test_drop_mid_reply_ends_the_reply(self):
        """The session drops while the bot is speaking, and the reconnect succeeds."""

        def script(attempt: int) -> FakeLiveSession:
            session = FakeLiveSession()
            if attempt == 1:
                session.deliver(BOT_AUDIO, connection_dropped())
            return session

        pipeline = self.make_pipeline(script)
        end_queued_at = None

        async def end_once_reconnected():
            nonlocal end_queued_at
            await self.live.connected(attempts=2)
            end_queued_at = time.monotonic()
            await pipeline.worker.queue_frame(EndFrame())

        # Shorten the deferral so a deferred EndFrame is released before the
        # run times out, and measure how long it took.
        with shortened_sleeps(END_FRAME_DEFERRAL_DEFAULT_SECS, to=END_FRAME_DEFERRAL_SECS):
            ender = asyncio.create_task(end_once_reconnected())
            try:
                await self.run_until_ended(pipeline, "the pipeline should end after the EndFrame")
            finally:
                await ender

        assert end_queued_at is not None
        self.assertLess(
            time.monotonic() - end_queued_at,
            END_FRAME_DEFERRAL_SECS / 2,
            "the EndFrame was deferred waiting for the cut-off reply to finish",
        )
        self.assert_reply_ended()
        self.assertTrue(self.llm.is_usable, "a successful reconnect should keep the service")

    async def test_end_frame_held_for_the_reply_is_released_when_it_drops(self):
        """An EndFrame waits for the bot's reply, then the session drops."""

        def script(attempt: int) -> FakeLiveSession:
            session = FakeLiveSession()
            if attempt == 1:
                session.deliver(BOT_AUDIO)
            return session

        pipeline = self.make_pipeline(script)
        end_frame_processed = asyncio.Event()

        @self.llm.event_handler("on_after_process_frame")
        async def on_after_process_frame(processor, frame: Frame):
            if isinstance(frame, EndFrame):
                end_frame_processed.set()

        released = False

        async def end_then_drop():
            nonlocal released
            await wait_until(
                lambda: self.collector.count(TTSStartedFrame) > 0, "the bot to start replying"
            )
            end_frame = EndFrame()
            await pipeline.worker.queue_frame(end_frame)
            # The service takes the EndFrame and holds it for the reply.
            await asyncio.wait_for(end_frame_processed.wait(), RUN_TIMEOUT_SECS)
            self.live.session.deliver(connection_dropped())
            try:
                async with asyncio.timeout(END_FRAME_DEFERRAL_SECS / 2):
                    while not self.collector.count(EndFrame):
                        await asyncio.sleep(0.01)
                released = True
            except TimeoutError:
                # The worker is already closing and won't take a new EndFrame.
                await self.llm.queue_frame(end_frame)

        # Shorten the deferral: if the held EndFrame is lost, it is handed back
        # to the service so the run can still end, and its deferral must run
        # out before the run times out.
        with shortened_sleeps(END_FRAME_DEFERRAL_DEFAULT_SECS, to=END_FRAME_DEFERRAL_SECS):
            dropper = asyncio.create_task(end_then_drop())
            try:
                await self.run_until_ended(pipeline, "the pipeline should end after the EndFrame")
            finally:
                await dropper

        self.assertTrue(released, "the EndFrame held for the cut-off reply was discarded")
        self.assert_reply_ended()
        self.assertEqual(self.live.attempts, 1, "no reconnect while the pipeline is ending")


class TestErrorsWhileDisconnecting(_PipelineTestCase):
    """Failures caused by our own disconnect are expected and not reported."""

    async def test_failure_to_open_session_is_ignored(self):
        """A connect that fails as the service cancels it is not reported or retried."""
        connecting = asyncio.Event()

        class _CancelledConnect(FakeLiveAPI):
            @contextlib.asynccontextmanager
            async def connect(self, *, model, config):
                self.attempts += 1
                connecting.set()
                try:
                    await asyncio.Event().wait()
                except asyncio.CancelledError:
                    raise _setup_rejected() from None
                yield FakeLiveSession()

        self.live = _CancelledConnect()
        self.llm = self.live.service()
        pipeline = LivePipeline(self.llm)
        async with pipeline.running():
            await asyncio.wait_for(connecting.wait(), RUN_TIMEOUT_SECS)

        self.assertEqual(pipeline.upstream.count(ErrorFrame), 0)
        self.assertEqual(self.live.attempts, 1)

    async def test_send_error_is_ignored(self):
        """A send cut off by the service reconnecting is not reported."""

        def script(attempt: int) -> FakeLiveSession:
            return FakeLiveSession(hold_sends=attempt == 1)

        pipeline = self.make_pipeline(script)
        audio = InputAudioRawFrame(audio=b"\0\0" * 160, sample_rate=16000, num_channels=1)
        async with pipeline.running():
            await self.live.connected()
            await pipeline.send(LLMContextFrame(context=LLMContext()))
            await pipeline.worker.queue_frame(audio)
            await wait_until(lambda: self.live.session.realtime_inputs(), "the audio send")
            self.live.session.deliver(connection_dropped())
            await self.live.connected(attempts=2)
            await pipeline.send(audio)

        self.assertEqual(pipeline.upstream.count(ErrorFrame), 0)
        self.assertTrue(self.llm.is_usable)


if __name__ == "__main__":
    unittest.main()
