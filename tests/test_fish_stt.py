#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for the Fish Audio realtime STT service."""

import asyncio
from collections.abc import Callable
from contextlib import asynccontextmanager

import ormsgpack
import pytest
from loguru import logger
from websockets.asyncio.server import serve

from pipecat import version as pipecat_version
from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    EagerTranscriptionFrame,
    EndFrame,
    ErrorFrame,
    Frame,
    InterimTranscriptionFrame,
    InterruptionFrame,
    LLMContextAssistantTurnFrame,
    LLMMarkerResponseFrame,
    ManuallySwitchServiceFrame,
    MetricsFrame,
    ProposedUserStartedSpeakingFrame,
    ProposedUserStoppedSpeakingFrame,
    StartFrame,
    STTMetadataFrame,
    STTUpdateSettingsFrame,
    TranscriptionFinalizedFrame,
    TranscriptionFrame,
    UserAudioRawFrame,
    UserBackchannelFrame,
    UserStoppedSpeakingFrame,
    UserTurnResponseCancelFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.pipeline.service_switcher import ServiceSwitcher
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.services.fish.stt import FishAudioSTTService
from pipecat.transcriptions.language import Language
from pipecat.turns.user_turn_strategies import EagerUserTurnStrategies, ExternalUserTurnStrategies
from pipecat.utils.asyncio.task_manager import TaskManager
from pipecat.utils.errors import ErrorCategory
from tests.frame_processor_helpers import frame_processor_setup

Settings = FishAudioSTTService.Settings

TURN_FRAMES = (
    ProposedUserStartedSpeakingFrame,
    InterimTranscriptionFrame,
    EagerTranscriptionFrame,
    UserTurnResponseCancelFrame,
    TranscriptionFrame,
    ProposedUserStoppedSpeakingFrame,
)


class Capture(FrameProcessor):
    """Records the frames that reach it, in either direction, and passes them on."""

    def __init__(self):
        super().__init__(enable_direct_mode=True)
        self.frames: list[Frame] = []

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        self.frames.append(frame)
        await self.push_frame(frame, direction)

    def of(self, *types: type) -> list:
        return [frame for frame in self.frames if isinstance(frame, types)]

    async def wait_for(self, cls: type, count: int = 1) -> list:
        await eventually(lambda: len(self.of(cls)) >= count)
        return self.of(cls)

    def turn(self) -> list[tuple[type, str]]:
        """The frames that make up user turns, each with its text."""
        return [(type(frame), getattr(frame, "text", "")) for frame in self.of(*TURN_FRAMES)]


async def eventually(condition: Callable[[], object], timeout: float = 3.0):
    """Wait until the condition holds."""
    async with asyncio.timeout(timeout):
        while not condition():
            await asyncio.sleep(0.005)


@asynccontextmanager
async def started(service: FrameProcessor):
    """Set the service up between two captures and start it.

    Yields the capture before the service, which receives the frames it pushes
    upstream, and the one after it, which receives those it pushes downstream.
    """
    manager = TaskManager()
    setup = frame_processor_setup(manager, enable_usage_metrics=True)
    upstream = Capture()
    downstream = Capture()
    upstream.link(service)
    service.link(downstream)
    processors = [upstream, service, downstream]
    try:
        for processor in processors:
            await processor.setup(setup)
        await upstream.process_frame(StartFrame(), FrameDirection.DOWNSTREAM)
        await downstream.wait_for(StartFrame)
        yield upstream, downstream
    finally:
        for processor in processors:
            await processor.cleanup()
        for task in list(manager.current_tasks()):
            await manager.cancel_task(task)


async def push(service: FrameProcessor, *frames: Frame):
    for frame in frames:
        await service.process_frame(frame, FrameDirection.DOWNSTREAM)


def audio() -> UserAudioRawFrame:
    return UserAudioRawFrame(
        audio=b"\x01\x00" * 160, sample_rate=16000, num_channels=1, user_id="session-user"
    )


def committed(text: str, *, turn_kind: str = "user") -> dict:
    return {
        "type": "committed",
        "text": text,
        "user_turn": turn_kind == "user",
        "turn_kind": turn_kind,
        "reason": "eot",
    }


class FakeFish:
    """A local stand-in for Fish Audio's realtime ASR WebSocket.

    Records each connection's headers and the messages the service sends on it,
    starts its session, and sends the service the messages the test gives it.
    """

    def __init__(self):
        self.url = ""
        self.headers: list = []
        self.connections: list = []
        self.received: list[dict] = []
        # The model that serves the sessions, when it isn't the requested one.
        self.model: str | None = None
        # Language hints and terms that Fish Audio refuses.
        self.refused: list[str] = []
        self.answered = 0
        # Whether connections are accepted, or left waiting for an answer.
        self.accepting = True
        self.abandoned = 0
        # Sent when the client says its audio is done, before closing.
        self.last_message: dict | None = None

    @asynccontextmanager
    async def serving(self):
        async with serve(self.handle, "127.0.0.1", 0, process_request=self.record) as server:
            port = server.sockets[0].getsockname()[1]
            self.url = f"ws://127.0.0.1:{port}"
            yield self

    async def record(self, connection, request):
        self.headers.append(request.headers)
        if not self.accepting:
            await connection.wait_closed()
            self.abandoned += 1

    async def handle(self, websocket):
        async for packed in websocket:
            message = ormsgpack.unpackb(packed)
            self.received.append(message)
            match message["type"]:
                case "config":
                    await self.start_session(websocket, message)
                case "configure":
                    await self.answer_configure(websocket, message)
                case "audio_done":
                    if self.last_message:
                        await websocket.send(ormsgpack.packb(self.last_message))
                    return

    async def start_session(self, websocket, message):
        refusal = self.refusal(message)
        if refusal:
            error = {"type": "error", "error_type": "invalid_config", "message": refusal}
            await websocket.send(ormsgpack.packb(error))
            await websocket.close(4400)
            return
        model = self.model or self.headers[-1]["model"]
        session_started = {"type": "session_started", "config": {"model": model}}
        await websocket.send(ormsgpack.packb(session_started))
        self.connections.append(websocket)

    async def answer_configure(self, websocket, message):
        # Long enough for a second update to be sent before the first is answered.
        await asyncio.sleep(0.05)
        refusal = self.refusal(message)
        configured = {"type": "configured", "ok": refusal is None, "message": refusal}
        await websocket.send(ormsgpack.packb(configured))
        self.answered += 1

    def refusal(self, message: dict) -> str | None:
        """Why Fish Audio refuses a message's settings, if it does."""
        hints = message.get("language_hints", [])
        terms = message.get("context", {}).get("terms", [])
        for value in [*hints, *terms]:
            if value in self.refused:
                return f"unsupported value {value}"
        return None

    def of(self, message_type: str) -> list[dict]:
        return [message for message in self.received if message["type"] == message_type]

    async def wait_for(self, message_type: str, count: int = 1) -> list[dict]:
        await eventually(lambda: len(self.of(message_type)) >= count)
        return self.of(message_type)

    async def send(self, *messages: dict | str):
        """Send messages on the latest connection. A string is a message with only a type."""
        await eventually(lambda: self.connections)
        for message in messages:
            if isinstance(message, str):
                message = {"type": message}
            await self.connections[-1].send(ormsgpack.packb(message))

    async def drop(self):
        """Drop the latest connection without a closing handshake."""
        await eventually(lambda: self.connections)
        connection = self.connections.pop()
        connection.transport.abort()


def service(server: FakeFish, **kwargs) -> FishAudioSTTService:
    return FishAudioSTTService(api_key="test-key", sample_rate=16000, url=server.url, **kwargs)


@pytest.mark.asyncio
async def test_session_opens_with_its_configuration_and_credentials():
    async with FakeFish().serving() as server:
        stt = service(server)
        async with started(stt):
            await server.wait_for("config")
            await push(stt, audio())
            (chunk,) = await server.wait_for("audio")

    assert server.of("config") == [
        {
            "type": "config",
            "audio": {"format": "pcm_s16le", "sample_rate": 16000, "channels": 1},
            "turn_detection": {"mode": "auto", "eager": False},
            "results": {"drafts": True, "diarize": False, "tag_audio_events": False},
            "language_hints": [],
            "context": {"terms": [], "history": []},
        }
    ]
    assert server.headers[0]["Authorization"] == "Bearer test-key"
    assert server.headers[0]["model"] == "transcribe-stream-2"
    assert server.headers[0].get_all("User-Agent") == [f"pipecat/{pipecat_version()}"]
    assert chunk["data"] == audio().audio


@pytest.mark.asyncio
async def test_settings_are_sent_in_the_configuration():
    settings = Settings(
        language=Language.FR,
        keyterms=["Pipecat"],
        text_format="spoken",
        verbatim=False,
        primary_speaker=True,
        diarize=True,
        diarization_mode="pro",
    )
    async with FakeFish().serving() as server:
        async with started(service(server, settings=settings, enable_eager_end_of_turn=True)):
            (config,) = await server.wait_for("config")

    assert config["language_hints"] == ["fr"]
    assert config["context"]["terms"] == ["Pipecat"]
    assert config["turn_detection"]["eager"] is True
    assert config["results"] == {
        "drafts": True,
        "diarize": True,
        "tag_audio_events": False,
        "text_format": "spoken",
        "verbatim": False,
        "primary_speaker": True,
        "diarization_mode": "pro",
    }


@pytest.mark.asyncio
async def test_a_user_turn():
    async with FakeFish().serving() as server:
        stt = service(server)
        async with started(stt) as (_, downstream):
            await push(stt, audio())
            await server.send(
                "speech_start",
                {"type": "draft", "text": "What's"},
                "user_turn_taken",
                {"type": "draft", "text": "What's the weather", "language_code": "en"},
                {**committed("What's the weather like?"), "language_code": "en"},
            )
            await downstream.wait_for(ProposedUserStoppedSpeakingFrame)

    # The turn starts, and its drafts are pushed, once Fish Audio says it's the user's.
    assert downstream.turn() == [
        (ProposedUserStartedSpeakingFrame, ""),
        (InterimTranscriptionFrame, "What's the weather"),
        (TranscriptionFrame, "What's the weather like?"),
        (ProposedUserStoppedSpeakingFrame, ""),
    ]
    (final,) = downstream.of(TranscriptionFrame)
    assert (final.finalized, final.language) == (True, Language.EN)
    assert final.user_id == "session-user"
    # The turn's usage comes first, so that it's part of the turn's tracing span.
    usage, _ = downstream.of(MetricsFrame, TranscriptionFrame)
    assert usage.data[0].value.audio_seconds == pytest.approx(0.01)


@pytest.mark.asyncio
async def test_a_turn_starts_with_its_first_word():
    async with FakeFish().serving() as server:
        async with started(service(server)) as (_, downstream):
            await server.send(
                "speech_start",
                "user_turn_taken",
                {"type": "draft", "text": ""},
                {"type": "draft", "text": "Wait."},
            )
            await downstream.wait_for(InterimTranscriptionFrame)
            frames = downstream.turn()

    assert frames == [
        (ProposedUserStartedSpeakingFrame, ""),
        (InterimTranscriptionFrame, "Wait."),
    ]


@pytest.mark.asyncio
async def test_turns_without_the_users_words_push_nothing():
    async with FakeFish().serving() as server:
        async with started(service(server)) as (_, downstream):
            await server.send(
                # A laugh.
                "speech_start",
                "user_turn_taken",
                {"type": "draft", "text": ""},
                committed(""),
                # Somebody else talking.
                "speech_start",
                {"type": "draft", "text": "The council met"},
                committed("The council met on Tuesday.", turn_kind="other"),
                # The user, in a turn too short for a draft.
                "speech_start",
                committed("Yes."),
            )
            await downstream.wait_for(ProposedUserStoppedSpeakingFrame)

    assert downstream.turn() == [
        (ProposedUserStartedSpeakingFrame, ""),
        (TranscriptionFrame, "Yes."),
        (ProposedUserStoppedSpeakingFrame, ""),
    ]


@pytest.mark.asyncio
async def test_an_acknowledgment_is_not_a_turn():
    async with FakeFish().serving() as server:
        async with started(service(server)) as (_, downstream):
            await server.send(
                "speech_start",
                {"type": "draft", "text": "Mm-hm."},
                "user_backchannel",
                committed("Mm-hm.", turn_kind="backchannel"),
                # A laugh.
                "speech_start",
                "user_backchannel",
                committed("", turn_kind="backchannel"),
                # Somebody else talking.
                "speech_start",
                committed("The council met on Tuesday.", turn_kind="other"),
                "speech_start",
                committed("Wait."),
            )
            await downstream.wait_for(ProposedUserStoppedSpeakingFrame)

    (acknowledgment,) = downstream.of(UserBackchannelFrame)
    assert acknowledgment.text == "Mm-hm."
    assert downstream.turn() == [
        (ProposedUserStartedSpeakingFrame, ""),
        (TranscriptionFrame, "Wait."),
        (ProposedUserStoppedSpeakingFrame, ""),
    ]


@pytest.mark.asyncio
async def test_an_aside_is_reported_with_who_said_it():
    asides = []
    async with FakeFish().serving() as server:
        settings = FishAudioSTTService.Settings(diarize=True, speaker_format="{speaker}: {text}")
        stt = service(server, settings=settings)

        @stt.event_handler("on_aside")
        async def on_aside(service, transcript):
            asides.append(transcript)

        async with started(stt) as (_, downstream):
            await server.send(
                # Noise.
                "speech_start",
                committed("", turn_kind="other"),
                "speech_start",
                {"type": "draft", "text": "<|speaker:1|>Did you feed"},
                committed("<|speaker:1|>Did you feed the dog?", turn_kind="other"),
                "speech_start",
                "user_backchannel",
                committed("<|speaker:0|>Mm-hm.", turn_kind="backchannel"),
                # A kind Fish Audio may add.
                "speech_start",
                committed("<|speaker:2|>Rain in the north.", turn_kind="broadcast"),
                "speech_start",
                committed("<|speaker:0|>Wait."),
            )
            await downstream.wait_for(ProposedUserStoppedSpeakingFrame)
            await eventually(lambda: len(asides) == 2)

    assert asides == ["1: Did you feed the dog?", "2: Rain in the north."]
    assert downstream.turn() == [
        (ProposedUserStartedSpeakingFrame, ""),
        (TranscriptionFrame, "0: Wait."),
        (ProposedUserStoppedSpeakingFrame, ""),
    ]


@pytest.mark.asyncio
async def test_fish_audio_is_told_when_the_bot_speaks():
    async with FakeFish().serving() as server:
        stt = service(server)
        async with started(stt):
            await server.wait_for("config")
            await push(stt, audio(), BotStartedSpeakingFrame(), BotStartedSpeakingFrame(), audio())
            await push(stt, BotStoppedSpeakingFrame(), audio())
            await server.wait_for("audio", 3)

    sent = [message.get("speaking", message["type"]) for message in server.received[1:6]]
    assert sent == ["audio", True, "audio", False, "audio"]


@pytest.mark.asyncio
async def test_a_new_session_is_told_that_the_bot_is_speaking():
    async with FakeFish().serving() as server:
        stt = service(server)
        async with started(stt):
            await server.wait_for("config")
            await push(stt, BotStartedSpeakingFrame())
            await server.wait_for("agent_speaking")
            await server.drop()
            await server.wait_for("agent_speaking", 2)

    sent = [message.get("speaking", message["type"]) for message in server.received[:4]]
    assert sent == ["config", True, "config", True]


async def user_turn(server: FakeFish, stt: FishAudioSTTService, downstream: Capture, text: str):
    """Have Fish Audio commit a user's turn, and the pipeline end it."""
    ended = len(downstream.of(ProposedUserStoppedSpeakingFrame))
    draft = {"type": "draft", "text": "Uh"}
    await server.send("speech_start", "user_turn_taken", draft, committed(text))
    await downstream.wait_for(ProposedUserStoppedSpeakingFrame, ended + 1)
    await stt.process_frame(UserStoppedSpeakingFrame(), FrameDirection.UPSTREAM)


def speaking(server: FakeFish) -> list[bool]:
    return [message["speaking"] for message in server.of("agent_speaking")]


@pytest.mark.asyncio
async def test_the_bot_counts_as_speaking_from_the_end_of_the_users_turn():
    async with FakeFish().serving() as server:
        stt = service(server)
        async with started(stt) as (_, downstream):
            await user_turn(server, stt, downstream, "What's the weather like?")
            await server.wait_for("agent_speaking")
            await push(stt, audio(), BotStartedSpeakingFrame(), audio())
            await push(stt, BotStoppedSpeakingFrame(), audio())
            await server.wait_for("audio", 3)

    sent = [message.get("speaking", message["type"]) for message in server.received[1:6]]
    assert sent == [True, "audio", "audio", False, "audio"]


@pytest.mark.asyncio
async def test_a_reply_that_does_not_start_in_time_no_longer_counts_as_speaking():
    async with FakeFish().serving() as server:
        stt = service(server)
        async with started(stt) as (_, downstream):
            await user_turn(server, stt, downstream, "Look up my order.")
            await server.wait_for("agent_speaking")
            sent_at = asyncio.get_running_loop().time()
            await server.wait_for("agent_speaking", 2)
            waited = asyncio.get_running_loop().time() - sent_at
            # The reply comes after all, and lasts longer than the wait for it.
            await push(stt, BotStartedSpeakingFrame())
            await server.wait_for("agent_speaking", 3)
            await asyncio.sleep(2.2)
            during_reply = speaking(server)
            await push(stt, BotStoppedSpeakingFrame())
            await server.wait_for("agent_speaking", 4)

    assert waited == pytest.approx(2.0, abs=0.3)
    assert during_reply == [True, False, True]
    assert speaking(server) == [True, False, True, False]


@pytest.mark.asyncio
async def test_an_interruption_cancels_the_reply_on_its_way():
    async with FakeFish().serving() as server:
        stt = service(server)
        async with started(stt) as (_, downstream):
            await user_turn(server, stt, downstream, "Book a table.")
            await push(stt, InterruptionFrame(), audio())
            await server.wait_for("audio")
            await user_turn(server, stt, downstream, "No, two tables.")
            await server.wait_for("agent_speaking", 3)

    sent = [message.get("speaking", message["type"]) for message in server.received[1:5]]
    assert sent == [True, False, "audio", True]


@pytest.mark.asyncio
async def test_a_silent_reply_is_no_longer_on_its_way():
    async with FakeFish().serving() as server:
        stt = service(server)
        async with started(stt) as (_, downstream):
            await user_turn(server, stt, downstream, "Hold on a second.")
            # A marker of another kind comes with a reply that is spoken.
            for kind in ("complete", "silent"):
                marker = LLMMarkerResponseFrame(raw="", kind=kind)
                await stt.process_frame(marker, FrameDirection.UPSTREAM)
                await push(stt, audio())
            await server.wait_for("audio", 2)

    sent = [message.get("speaking", message["type"]) for message in server.received[1:5]]
    assert sent == [True, "audio", False, "audio"]


@pytest.mark.asyncio
async def test_a_reply_on_its_way_outlasts_the_one_before_it():
    async with FakeFish().serving() as server:
        stt = service(server, should_interrupt=False)
        async with started(stt) as (_, downstream):
            await push(stt, BotStartedSpeakingFrame())
            await user_turn(server, stt, downstream, "And tomorrow?")
            await push(stt, BotStoppedSpeakingFrame(), audio())
            await push(stt, BotStartedSpeakingFrame(), BotStoppedSpeakingFrame(), audio())
            await server.wait_for("audio", 2)

    sent = [message.get("speaking", message["type"]) for message in server.received[1:5]]
    assert sent == [True, "audio", False, "audio"]


@pytest.mark.asyncio
async def test_a_turn_without_words_has_no_reply_on_its_way():
    async with FakeFish().serving() as server:
        stt = service(server)
        async with started(stt) as (_, downstream):
            await user_turn(server, stt, downstream, "")
            await push(stt, audio())
            await server.wait_for("audio")
            before = speaking(server)
            await user_turn(server, stt, downstream, "Yes.")
            await server.wait_for("agent_speaking")

    assert before == []


@pytest.mark.asyncio
async def test_a_turn_the_pipeline_does_not_end_has_no_reply_on_its_way():
    async with FakeFish().serving() as server:
        stt = service(server)
        async with started(stt) as (_, downstream):
            # As when the user is muted, or nothing answers them.
            await server.send("speech_start", committed("Hello."))
            await downstream.wait_for(ProposedUserStoppedSpeakingFrame)
            await push(stt, audio())
            await server.wait_for("audio")

    assert speaking(server) == []


@pytest.mark.asyncio
async def test_a_predicted_end_of_turn_does_not_count_as_speaking():
    async with FakeFish().serving() as server:
        stt = service(server, enable_eager_end_of_turn=True)
        async with started(stt) as (_, downstream):
            await server.send(
                "speech_start",
                "user_turn_taken",
                {"type": "eager_end_of_turn", "text": "Book a table."},
            )
            await downstream.wait_for(EagerTranscriptionFrame)
            await push(stt, audio())
            await server.send("turn_resumed")
            await downstream.wait_for(UserTurnResponseCancelFrame)
            await push(stt, audio())
            await server.send(
                {"type": "eager_end_of_turn", "text": "Book a table for two."},
                committed("Book a table for two."),
            )
            await downstream.wait_for(ProposedUserStoppedSpeakingFrame)
            await push(stt, audio())
            await stt.process_frame(UserStoppedSpeakingFrame(), FrameDirection.UPSTREAM)
            await server.wait_for("agent_speaking")

    sent = [message.get("speaking", message["type"]) for message in server.received[1:5]]
    assert sent == ["audio", "audio", "audio", True]


@pytest.mark.asyncio
async def test_a_new_session_is_told_that_a_reply_is_on_its_way():
    async with FakeFish().serving() as server:
        stt = service(server)
        async with started(stt) as (_, downstream):
            await user_turn(server, stt, downstream, "What's the weather like?")
            await server.wait_for("agent_speaking")
            await server.drop()
            # The reply never starts, which the new session is told too.
            await server.wait_for("agent_speaking", 3)

    sent = [message.get("speaking", message["type"]) for message in server.received[:5]]
    assert sent == ["config", True, "config", True, False]


@pytest.mark.asyncio
async def test_the_bot_may_stop_speaking_while_another_service_is_active():
    async with FakeFish().serving() as server:
        stt = service(server)
        other = Capture()
        switcher = ServiceSwitcher([stt, other])
        async with started(switcher) as (upstream, downstream):
            await server.wait_for("config")
            await downstream.push_frame(BotStartedSpeakingFrame(), FrameDirection.UPSTREAM)
            await server.wait_for("agent_speaking")
            await push(switcher, ManuallySwitchServiceFrame(service=other))
            await eventually(lambda: switcher.strategy.active_service is other)
            await downstream.push_frame(BotStoppedSpeakingFrame(), FrameDirection.UPSTREAM)
            await upstream.wait_for(BotStoppedSpeakingFrame)
            await push(switcher, ManuallySwitchServiceFrame(service=stt))
            _, latest = await server.wait_for("agent_speaking", 2)

    assert latest["speaking"] is False


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "commit", [committed(""), committed("The council met.", turn_kind="other")]
)
async def test_a_started_turn_that_ends_without_the_users_words_still_ends(commit):
    async with FakeFish().serving() as server:
        async with started(service(server)) as (_, downstream):
            await server.send(
                "speech_start", "user_turn_taken", {"type": "draft", "text": "The"}, commit
            )
            await downstream.wait_for(ProposedUserStoppedSpeakingFrame)

    assert not downstream.of(TranscriptionFrame)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "eager, expected", [(False, ExternalUserTurnStrategies), (True, EagerUserTurnStrategies)]
)
async def test_recommended_strategies_follow_fish_audios_turns(eager, expected):
    async with FakeFish().serving() as server:
        stt = service(server, enable_eager_end_of_turn=eager, should_interrupt=False)
        async with started(stt) as (_, downstream):
            (metadata,) = await downstream.wait_for(STTMetadataFrame)

    strategies = metadata.user_turn_strategies
    assert isinstance(strategies, expected)
    assert strategies.enable_interruptions is False
    # A turn that ends without a transcript has none coming.
    assert [strategy.wait_for_transcript for strategy in strategies.stop] == [False]


@pytest.mark.asyncio
async def test_a_predicted_end_of_turn_is_withdrawn_when_the_user_goes_on():
    events = []
    async with FakeFish().serving() as server:
        stt = service(server, enable_eager_end_of_turn=True)

        @stt.event_handler("on_eager_end_of_turn")
        async def on_eager_end_of_turn(service, transcript):
            events.append(transcript)

        @stt.event_handler("on_turn_resumed")
        async def on_turn_resumed(service):
            events.append("resumed")

        async with started(stt) as (_, downstream):
            await server.send(
                "speech_start",
                "user_turn_taken",
                # A laugh, before any words.
                {"type": "eager_end_of_turn", "text": ""},
                "turn_resumed",
                {"type": "eager_end_of_turn", "text": "Book a table."},
                "turn_resumed",
                {"type": "eager_end_of_turn", "text": "Book a table for two."},
                committed("Book a table for two."),
            )
            await downstream.wait_for(ProposedUserStoppedSpeakingFrame)
            await eventually(lambda: len(events) == 3)

    assert sorted(events) == ["Book a table for two.", "Book a table.", "resumed"]
    assert downstream.turn() == [
        (ProposedUserStartedSpeakingFrame, ""),
        (EagerTranscriptionFrame, "Book a table."),
        (UserTurnResponseCancelFrame, ""),
        (EagerTranscriptionFrame, "Book a table for two."),
        (TranscriptionFrame, "Book a table for two."),
        (ProposedUserStoppedSpeakingFrame, ""),
    ]


@pytest.mark.asyncio
async def test_vad_stops_finalize_the_open_turn():
    async with FakeFish().serving() as server:
        stt = service(server, vad_force_turn_endpoint=True)
        async with started(stt) as (_, downstream):
            await push(stt, BotStartedSpeakingFrame(), VADUserStoppedSpeakingFrame())
            # The turn may be open before the service hears of it.
            await server.wait_for("finalize")
            await server.send(
                "speech_start", "user_turn_taken", {"type": "draft", "text": "Two people"}
            )
            await downstream.wait_for(InterimTranscriptionFrame)
            await push(stt, VADUserStoppedSpeakingFrame())
            await server.wait_for("finalize", 2)
            await server.send(committed("Two people."))
            await downstream.wait_for(TranscriptionFrame)
            # Fish Audio ends this turn itself, so more may follow before the VAD stop.
            await server.send("speech_start", committed("On Friday."))
            await downstream.wait_for(TranscriptionFrame, 2)
            # A cough: the strategies are told that no transcript is coming.
            await server.send("speech_start", "user_turn_taken", {"type": "draft", "text": "Uh"})
            await downstream.wait_for(InterimTranscriptionFrame, 2)
            await push(stt, VADUserStoppedSpeakingFrame())
            await server.wait_for("finalize", 3)
            await server.send(committed(""))
            await downstream.wait_for(TranscriptionFinalizedFrame)
            await push(stt, UserStoppedSpeakingFrame(), audio())
            await server.wait_for("audio")

    # Fish Audio isn't the one to decide whether the user interrupts the bot.
    assert not server.of("agent_speaking")
    finals = downstream.of(TranscriptionFrame)
    assert [(final.text, final.finalized) for final in finals] == [
        ("Two people.", True),
        ("On Friday.", False),
    ]
    assert not downstream.of(ProposedUserStartedSpeakingFrame, ProposedUserStoppedSpeakingFrame)
    (metadata,) = downstream.of(STTMetadataFrame)
    assert metadata.user_turn_strategies is None


@pytest.mark.asyncio
async def test_a_predicted_transcript_is_formatted_like_the_final_one():
    settings = Settings(diarize=True, speaker_format="Speaker {speaker_number}: {text}")
    text = "<|speaker:0|>Hello. <|speaker:1|>Hi."
    async with FakeFish().serving() as server:
        stt = service(server, settings=settings, enable_eager_end_of_turn=True)
        async with started(stt) as (_, downstream):
            await server.send(
                "speech_start",
                "user_turn_taken",
                {"type": "eager_end_of_turn", "text": text},
                committed(text),
            )
            await downstream.wait_for(ProposedUserStoppedSpeakingFrame)

    (eager,) = downstream.of(EagerTranscriptionFrame)
    finals = [final.text for final in downstream.of(TranscriptionFrame)]
    assert eager.text == " ".join(finals) == "Speaker 1: Hello. Speaker 2: Hi."


def test_eager_end_of_turn_needs_fish_audios_turns():
    with pytest.raises(ValueError):
        FishAudioSTTService(
            api_key="test-key", enable_eager_end_of_turn=True, vad_force_turn_endpoint=True
        )


@pytest.mark.asyncio
async def test_a_diarized_transcript_is_pushed_per_speaker():
    settings = Settings(diarize=True, speaker_format="Speaker {speaker_number}: {text}")
    async with FakeFish().serving() as server:
        async with started(service(server, settings=settings)) as (_, downstream):
            await server.send(
                "speech_start",
                "user_turn_taken",
                {"type": "draft", "text": "<|speaker:0|>Hello."},
                # Fish Audio can repeat a speaker's tag.
                committed("<|speaker:0|>Hello. <|speaker:0|>Two, please. <|speaker:1|>Hi."),
            )
            await downstream.wait_for(ProposedUserStoppedSpeakingFrame)

    (interim,) = downstream.of(InterimTranscriptionFrame)
    assert interim.text == "Hello."
    finals = downstream.of(TranscriptionFrame)
    assert [(final.text, final.speaker.label) for final in finals] == [
        ("Speaker 1: Hello. Two, please.", "0"),
        ("Speaker 2: Hi.", "1"),
    ]


@pytest.mark.asyncio
async def test_a_new_session_starts_with_as_much_conversation_as_fish_audio_takes():
    replies = [f"Reply {number}." for number in range(39)]
    replies.append("x" * 2500)
    async with FakeFish().serving() as server:
        stt = service(server)
        async with started(stt):
            await server.wait_for("config")
            for reply in replies:
                await push(stt, LLMContextAssistantTurnFrame(text=reply, timestamp=""))
            await server.wait_for("context_add", len(replies))
            await server.drop()
            _, config = await server.wait_for("config", 2)

    history = config["context"]["history"]
    assert len(history) == 32
    assert history[0]["text"] == "Reply 8."
    assert len(history[-1]["text"]) == 2000


@pytest.mark.asyncio
async def test_a_verbatim_change_reconnects():
    async with FakeFish().serving() as server:
        stt = service(server)
        async with started(stt):
            await server.wait_for("config")
            await push(stt, STTUpdateSettingsFrame(delta=Settings(verbatim=False)))
            _, config = await server.wait_for("config", 2)

    assert config["results"]["verbatim"] is False


@pytest.mark.asyncio
async def test_a_dropped_connection_ends_the_turn_and_keeps_the_conversation():
    async with FakeFish().serving() as server:
        stt = service(server)
        async with started(stt) as (_, downstream):
            await server.send("speech_start", committed("A table, please."))
            await downstream.wait_for(TranscriptionFrame)
            reply = LLMContextAssistantTurnFrame(text="For how many?", timestamp="")
            await push(stt, reply)
            (context,) = await server.wait_for("context_add")
            await server.send(
                "speech_start", "user_turn_taken", {"type": "draft", "text": "Four pe"}
            )
            await downstream.wait_for(InterimTranscriptionFrame)
            await server.drop()
            await downstream.wait_for(ProposedUserStoppedSpeakingFrame, 2)
            _, config = await server.wait_for("config", 2)

    assert context["items"] == [{"role": "assistant", "text": "For how many?"}]
    partial = downstream.of(TranscriptionFrame)[1]
    assert (partial.text, partial.finalized) == ("Four pe", False)
    assert config["context"]["history"] == [
        {"role": "user", "text": "A table, please."},
        {"role": "assistant", "text": "For how many?"},
        {"role": "user", "text": "Four pe"},
    ]


@pytest.mark.asyncio
async def test_a_setting_is_updated_on_the_open_session():
    async with FakeFish().serving() as server:
        stt = service(server)
        async with started(stt):
            await server.wait_for("config")
            await push(stt, STTUpdateSettingsFrame(delta=Settings(speaker_format="{text}")))
            await push(stt, STTUpdateSettingsFrame(delta=Settings(keyterms=["Pipecat"])))
            (configure,) = await server.wait_for("configure")

    assert configure["context"] == {"terms": ["Pipecat"]}
    assert len(server.of("config")) == 1


@pytest.mark.asyncio
async def test_a_refused_update_goes_back_to_the_previous_value():
    async with FakeFish().serving() as server:
        server.refused = ["cy"]
        stt = service(server, settings=Settings(language=Language.EN))
        async with started(stt) as (upstream, _):
            await server.wait_for("config")
            await push(stt, STTUpdateSettingsFrame(delta=Settings(language=Language.CY)))
            (error,) = await upstream.wait_for(ErrorFrame)

    assert "unsupported value cy" in error.error
    assert stt.settings.language == "en"
    assert stt.is_usable


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "language, terms, expected",
    [
        # A refused language, and then another setting.
        (None, ["Pipecat"], ("en", ["Pipecat"])),
        # A refused language, and then one that is accepted, or refused too.
        (Language.FR, None, ("fr", None)),
        (Language.GA, None, ("en", None)),
    ],
)
async def test_an_update_sent_before_a_refusal_arrives_stands_by_itself(language, terms, expected):
    async with FakeFish().serving() as server:
        server.refused = ["cy", "ga"]
        stt = service(server, settings=Settings(language=Language.EN))
        later = Settings(language=language) if language else Settings(keyterms=terms)
        async with started(stt) as (_, downstream):
            await server.wait_for("config")
            await push(stt, STTUpdateSettingsFrame(delta=Settings(language=Language.CY)))
            await push(stt, STTUpdateSettingsFrame(delta=later))
            await eventually(lambda: server.answered == 2)
            # Once this arrives, the answers before it have been handled.
            await server.send("speech_start", committed("Yes."))
            await downstream.wait_for(TranscriptionFrame)

    assert (stt.settings.language, stt.settings.keyterms) == expected


@pytest.mark.asyncio
async def test_a_refused_update_keeps_the_speaker_format():
    async with FakeFish().serving() as server:
        server.refused = ["cy"]
        stt = service(server, settings=Settings(language=Language.EN))
        update = Settings(language=Language.CY, speaker_format="{speaker}: {text}")
        async with started(stt) as (upstream, _):
            await server.wait_for("config")
            await push(stt, STTUpdateSettingsFrame(delta=update))
            await upstream.wait_for(ErrorFrame)

    assert stt.settings.language == "en"
    assert stt.settings.speaker_format == "{speaker}: {text}"


@pytest.mark.asyncio
async def test_a_new_model_reconnects():
    async with FakeFish().serving() as server:
        stt = service(server)
        async with started(stt) as (_, downstream):
            await server.send("speech_start", committed("Yes."))
            await downstream.wait_for(ProposedUserStoppedSpeakingFrame)
            await push(stt, STTUpdateSettingsFrame(delta=Settings(model="transcribe-stream-1")))
            await server.wait_for("config", 2)

    assert server.headers[1]["model"] == "transcribe-stream-1"


@pytest.mark.asyncio
async def test_a_new_model_waits_for_the_end_of_the_turn():
    async with FakeFish().serving() as server:
        stt = service(server)
        async with started(stt) as (_, downstream):
            await server.send("speech_start", "user_turn_taken", {"type": "draft", "text": "My"})
            await downstream.wait_for(InterimTranscriptionFrame)
            await push(stt, STTUpdateSettingsFrame(delta=Settings(model="transcribe-stream-1")))
            await server.send(committed("My number is six."))
            await server.wait_for("config", 2)

    assert [final.text for final in downstream.of(TranscriptionFrame)] == ["My number is six."]
    assert server.headers[1]["model"] == "transcribe-stream-1"


@pytest.mark.asyncio
async def test_ending_the_pipeline_abandons_a_reconnect():
    async with FakeFish().serving() as server:
        stt = service(server)
        async with started(stt) as (_, downstream):
            await server.send("speech_start", "user_turn_taken", {"type": "draft", "text": "My"})
            await downstream.wait_for(InterimTranscriptionFrame)
            await push(stt, STTUpdateSettingsFrame(delta=Settings(model="transcribe-stream-1")))
            server.accepting = False
            await server.send(committed("My number is six."))
            await eventually(lambda: len(server.headers) == 2)
            await push(stt, EndFrame())
            await eventually(lambda: server.abandoned)


@pytest.mark.asyncio
async def test_ending_the_pipeline_during_a_turn_forgets_a_new_model():
    async with FakeFish().serving() as server:
        server.last_message = committed("Goodbye.")
        stt = service(server)
        async with started(stt) as (upstream, downstream):
            await server.send("speech_start", "user_turn_taken", {"type": "draft", "text": "Good"})
            await downstream.wait_for(InterimTranscriptionFrame)
            await push(stt, STTUpdateSettingsFrame(delta=Settings(model="transcribe-stream-1")))
            await push(stt, EndFrame())
            await downstream.wait_for(EndFrame)

    assert [final.text for final in downstream.of(TranscriptionFrame)] == ["Goodbye."]
    assert not upstream.of(ErrorFrame)
    assert len(server.headers) == 1


@pytest.mark.asyncio
async def test_a_refused_configuration_is_retried_once_corrected():
    async with FakeFish().serving() as server:
        server.refused = ["cy"]
        stt = service(server, settings=Settings(language=Language.CY))
        async with started(stt) as (upstream, _):
            errors = await upstream.wait_for(ErrorFrame)
            await asyncio.sleep(0.1)
            assert not stt.is_usable
            assert len(server.of("config")) == 1

            # No turn is open for a pipeline's VAD to hold the reconnect for.
            await push(stt, VADUserStartedSpeakingFrame())
            await push(stt, STTUpdateSettingsFrame(delta=Settings(language=Language.EN)))
            await push(stt, audio())
            await server.wait_for("audio")

    assert "unsupported value cy" in errors[0].error
    assert errors[0].category == ErrorCategory.INVALID_REQUEST
    assert [config["language_hints"] for config in server.of("config")] == [["cy"], ["en"]]


@pytest.mark.asyncio
async def test_another_model_than_the_requested_one_is_logged():
    warnings: list[str] = []
    handler = logger.add(warnings.append, level="WARNING", format="{message}")
    try:
        async with FakeFish().serving() as server:
            server.model = "transcribe-stream-1"
            async with started(service(server, settings=Settings(model="transcribe-stream-9"))):
                await eventually(lambda: warnings)
    finally:
        logger.remove(handler)

    assert "serving transcribe-stream-1, not the requested transcribe-stream-9" in warnings[0]


@pytest.mark.asyncio
async def test_fish_audio_hears_silence_when_audio_stops_during_a_turn():
    async with FakeFish().serving() as server:
        stt = service(server)
        async with started(stt) as (_, downstream):
            await push(stt, audio())
            await server.send("speech_start", "user_turn_taken", {"type": "draft", "text": "Yes"})
            _, silence = await server.wait_for("audio", 2)
            await server.send(committed("Yes."))
            await downstream.wait_for(TranscriptionFrame)

    assert not any(silence["data"])
    seconds = len(silence["data"]) / 32000
    assert seconds > 0.5
    (usage,) = downstream.of(MetricsFrame)
    assert usage.data[0].value.audio_seconds == pytest.approx(0.01 + seconds)


@pytest.mark.asyncio
async def test_ending_the_pipeline_waits_for_the_last_transcript():
    async with FakeFish().serving() as server:
        server.last_message = committed("Goodbye.")
        stt = service(server)
        async with started(stt) as (_, downstream):
            await server.send("speech_start", "user_turn_taken", {"type": "draft", "text": "Good"})
            await downstream.wait_for(InterimTranscriptionFrame)
            await push(stt, EndFrame())
            await downstream.wait_for(EndFrame)

    final, _ = downstream.of(TranscriptionFrame, EndFrame)
    assert (final.text, final.finalized) == ("Goodbye.", True)
    # Silence lets Fish Audio judge the turn, which audio_done alone makes the user's.
    silence, _ = server.received[-2:]
    assert not any(silence["data"])


@pytest.mark.asyncio
async def test_the_silence_that_ends_a_session_counts_toward_usage():
    async with FakeFish().serving() as server:
        server.last_message = committed("The council met.", turn_kind="other")
        stt = service(server)
        async with started(stt) as (_, downstream):
            await server.send("speech_start", "user_turn_taken", {"type": "draft", "text": "The"})
            await downstream.wait_for(InterimTranscriptionFrame)
            await push(stt, EndFrame())
            await downstream.wait_for(EndFrame)

    (silence,) = server.of("audio")
    (usage,) = downstream.of(MetricsFrame)
    assert usage.data[0].value.audio_seconds == len(silence["data"]) / 32000
