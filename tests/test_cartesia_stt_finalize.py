#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""How CartesiaSTTService confirms a transcript, against a local fake Cartesia server.

The service sends ``finalize`` when the user stops speaking. The server sends the
rest of the transcript, then acknowledges the command with ``flush_done``.
"""

import asyncio
import json
from collections.abc import Callable
from contextlib import asynccontextmanager

import pytest
from websockets.asyncio.server import serve

from pipecat.frames.frames import (
    Frame,
    StartFrame,
    TranscriptionFinalizedFrame,
    TranscriptionFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    LLMContextAggregatorPair,
    LLMUserAggregatorParams,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.services.cartesia.stt import CartesiaSTTService
from pipecat.turns.user_stop import SpeechTimeoutUserTurnStopStrategy
from pipecat.turns.user_turn_strategies import UserTurnStrategies
from pipecat.utils.asyncio.task_manager import TaskManager
from tests.frame_processor_helpers import frame_processor_setup


async def eventually(condition: Callable[[], object], timeout: float = 2.0):
    """Wait until the condition holds."""
    async with asyncio.timeout(timeout):
        while not condition():
            await asyncio.sleep(0.005)


class FakeCartesia:
    """A local stand-in for Cartesia's ``/stt/websocket`` API.

    Counts the ``finalize`` commands it receives and sends the service the
    messages the test gives it.
    """

    def __init__(self):
        self.url = ""
        self.connections: list = []
        self.finalizes = 0

    @asynccontextmanager
    async def serving(self):
        async with serve(self.handle, "127.0.0.1", 0) as server:
            self.url = f"ws://127.0.0.1:{server.sockets[0].getsockname()[1]}"
            yield self

    async def handle(self, websocket):
        self.connections.append(websocket)
        async for message in websocket:
            if message == "finalize":
                self.finalizes += 1

    async def transcript(self, text: str):
        await self.send({"type": "transcript", "text": text, "is_final": True})

    async def flush_done(self):
        await self.send({"type": "flush_done", "request_id": "test"})

    async def send(self, message: dict):
        await eventually(lambda: self.connections)
        await self.connections[-1].send(json.dumps(message))


class Capture(FrameProcessor):
    """Records the frames that reach it and passes them on."""

    def __init__(self):
        super().__init__(enable_direct_mode=True)
        self.frames: list[Frame] = []

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        self.frames.append(frame)
        await self.push_frame(frame, direction)

    @property
    def transcription(self) -> list[str]:
        """The transcripts' text, with ``<finalized>`` where they were confirmed."""
        return [
            frame.text if isinstance(frame, TranscriptionFrame) else "<finalized>"
            for frame in self.frames
            if isinstance(frame, (TranscriptionFrame, TranscriptionFinalizedFrame))
        ]

    async def wait_for(self, text: str):
        await eventually(lambda: text in self.transcription)


class User:
    """Starts and stops speaking, as VAD reports it to the service."""

    def __init__(self, service: CartesiaSTTService, server: FakeCartesia):
        self.service = service
        self.server = server

    async def starts(self):
        await self.service.process_frame(VADUserStartedSpeakingFrame(), FrameDirection.DOWNSTREAM)

    async def stops(self):
        """Stop speaking, and wait for the server to be asked to finalize."""
        finalizes = self.server.finalizes
        await self.service.process_frame(VADUserStoppedSpeakingFrame(), FrameDirection.DOWNSTREAM)
        await eventually(lambda: self.server.finalizes == finalizes + 1)


@asynccontextmanager
async def conversation(*after: FrameProcessor, **service_kwargs):
    """Run the service against a fake server, with ``after`` following it in the pipeline."""
    async with FakeCartesia().serving() as server:
        service = CartesiaSTTService(
            api_key="test-key", sample_rate=16000, base_url=server.url, **service_kwargs
        )
        manager = TaskManager()
        setup = frame_processor_setup(manager)
        capture = Capture()
        processors = [service, capture, *after]
        for processor, following in zip(processors, processors[1:]):
            processor.link(following)
        try:
            for processor in processors:
                await processor.setup(setup)
            await service.queue_frame(StartFrame())
            await eventually(lambda: any(isinstance(f, StartFrame) for f in capture.frames))
            await eventually(lambda: server.connections)
            yield User(service, server), server, capture
        finally:
            for processor in processors:
                await processor.cleanup()
            for task in list(manager.current_tasks()):
                await manager.cancel_task(task)


@pytest.mark.asyncio
async def test_flush_done_finalizes_the_transcripts_before_it():
    async with conversation() as (user, server, capture):
        await user.starts()
        await user.stops()
        await server.transcript(" I'd like to")
        await server.transcript(" cancel a credit card.")
        await server.flush_done()
        await capture.wait_for("<finalized>")

    assert capture.transcription == [" I'd like to", " cancel a credit card.", "<finalized>"]


@pytest.mark.asyncio
async def test_each_turn_is_finalized_by_its_own_flush_done():
    async with conversation() as (user, server, capture):
        for text in ("One.", "Two."):
            await user.starts()
            await user.stops()
            await server.transcript(text)
            await capture.wait_for(text)
            await server.flush_done()
            await eventually(lambda: capture.transcription[-1] == "<finalized>")

    assert capture.transcription == ["One.", "<finalized>", "Two.", "<finalized>"]


@pytest.mark.asyncio
async def test_transcripts_are_not_finalized_without_flush_done():
    async with conversation() as (user, server, capture):
        await user.starts()
        await user.stops()
        await server.transcript("One.")
        await server.transcript("Two.")
        await capture.wait_for("Two.")

    assert capture.transcription == ["One.", "Two."]
    assert not any(f.finalized for f in capture.frames if isinstance(f, TranscriptionFrame))


@pytest.mark.asyncio
async def test_late_flush_done_from_before_a_pause_finalizes_nothing():
    """The user pauses and goes on, and stops again before the first reply arrives."""
    async with conversation() as (user, server, capture):
        await user.starts()
        await user.stops()
        await user.starts()
        await user.stops()
        await server.transcript("I'd like to")
        await server.flush_done()
        await server.transcript("cancel a credit card.")
        await server.flush_done()
        await capture.wait_for("<finalized>")

    assert capture.transcription == ["I'd like to", "cancel a credit card.", "<finalized>"]


@pytest.mark.asyncio
async def test_flush_done_while_the_user_is_speaking_again_finalizes_nothing():
    async with conversation() as (user, server, capture):
        await user.starts()
        await user.stops()
        await user.starts()
        await server.transcript("I'd like to")
        await server.flush_done()
        # A later transcript, so the reply has been handled by the time it arrives.
        await server.transcript("cancel")
        await capture.wait_for("cancel")
        assert capture.transcription == ["I'd like to", "cancel"]

        await user.stops()
        await server.transcript("a credit card.")
        await server.flush_done()
        await capture.wait_for("<finalized>")

    assert capture.transcription == ["I'd like to", "cancel", "a credit card.", "<finalized>"]


@pytest.mark.asyncio
async def test_flush_done_nobody_asked_for_finalizes_nothing():
    async with conversation() as (user, server, capture):
        await server.flush_done()
        await server.transcript("One.")
        await capture.wait_for("One.")
        assert capture.transcription == ["One."]

        # It doesn't count towards the next finalize either.
        await user.starts()
        await user.stops()
        await server.flush_done()
        await capture.wait_for("<finalized>")

    assert capture.transcription == ["One.", "<finalized>"]


@pytest.mark.asyncio
async def test_reply_lost_with_the_connection_does_not_hold_back_the_next():
    async with conversation() as (user, server, capture):
        await user.starts()
        await user.stops()
        server.connections[0].transport.abort()
        await eventually(lambda: len(server.connections) == 2)
        # A transcript shows that the service is using the new connection.
        await server.transcript("One.")
        await capture.wait_for("One.")

        await user.starts()
        await user.stops()
        await server.transcript("Two.")
        await server.flush_done()
        await capture.wait_for("<finalized>")

    assert capture.transcription == ["One.", "Two.", "<finalized>"]


@pytest.mark.asyncio
async def test_flush_done_ends_the_user_turn_before_the_transcript_deadline():
    turns = []
    aggregator = LLMContextAggregatorPair(
        LLMContext(),
        user_params=LLMUserAggregatorParams(
            user_turn_strategies=UserTurnStrategies(
                stop=[SpeechTimeoutUserTurnStopStrategy(user_speech_timeout=0.05)]
            ),
            # Only the strategy can end the turn within the test.
            user_turn_stop_timeout=60,
        ),
    ).user()

    @aggregator.event_handler("on_user_turn_stopped")
    async def on_user_turn_stopped(aggregator, strategy, message):
        turns.append(message.content)

    async with conversation(aggregator, ttfs_p99_latency=30) as (user, server, capture):
        await user.starts()
        await user.stops()
        await server.transcript("I'd like to cancel a credit card.")
        await server.flush_done()
        await eventually(lambda: turns)

    assert turns == ["I'd like to cancel a credit card."]
