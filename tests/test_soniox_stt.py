#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

import asyncio
import json
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from loguru import logger
from websockets.exceptions import ConnectionClosedError, ConnectionClosedOK
from websockets.protocol import State

from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    CancelFrame,
    EndFrame,
    ErrorFrame,
    Frame,
    InputAudioRawFrame,
    InterimTranscriptionFrame,
    InterruptionFrame,
    LLMContextAssistantTurnFrame,
    MetricsFrame,
    ProposedUserStartedSpeakingFrame,
    ProposedUserStoppedSpeakingFrame,
    StartFrame,
    STTMuteFrame,
    STTUpdateSettingsFrame,
    TranscriptionFrame,
    TranscriptionSpeaker,
    TTSStartedFrame,
    TTSTextFrame,
    UserAudioRawFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.metrics.metrics import STTUsageMetricsData
from pipecat.observers.base_observer import FramePushed
from pipecat.observers.bot_speech_observer import BotSpeechObserver
from pipecat.processors.filters.identity_filter import IdentityFilter
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.services.settings import STTSettings
from pipecat.services.soniox.stt import (
    DEFAULT_AGENT_TEXT_LEAD_MS,
    END_TOKEN,
    FINALIZED_TOKEN,
    SonioxSTTService,
    SonioxSTTSettings,
    language_to_soniox_language,
)
from pipecat.services.stt_idle_parking import STTIdleParkingParams
from pipecat.transcriptions.language import Language
from pipecat.transports.base_output import BaseOutputTransport
from pipecat.transports.base_transport import TransportParams
from pipecat.turns.user_turn_strategies import ExternalUserTurnStrategies
from pipecat.utils.asyncio.task_manager import TaskManager
from pipecat.utils.errors import ErrorCategory
from pipecat.utils.text.base_text_aggregator import TextType
from pipecat.utils.time import time_now_iso8601
from tests.frame_processor_helpers import frame_processor_setup

SONIOX_URL = "wss://stt-rt.soniox.com/transcribe-websocket"

SAMPLE_RATE = 16000

# Turn and transcript frames, the ones a turn detection test follows.
TURN_FRAMES = (
    ProposedUserStartedSpeakingFrame,
    ProposedUserStoppedSpeakingFrame,
    InterimTranscriptionFrame,
    TranscriptionFrame,
    InterruptionFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)


async def _wait_until(condition, timeout=2.0):
    async with asyncio.timeout(timeout):
        while not condition():
            await asyncio.sleep(0.005)


class FakeConnection:
    """One connection to the fake Soniox server, whose replies the test writes."""

    def __init__(self, url):
        self.url = url
        self.state = State.OPEN
        self.sent: list[str | bytes] = []
        self.send_error: Exception | None = None
        self.closed = False
        self.transport = MagicMock()
        self._incoming: asyncio.Queue = asyncio.Queue()

    @property
    def config(self) -> dict:
        assert isinstance(self.sent[0], str)
        return json.loads(self.sent[0])

    @property
    def agent_text(self) -> list[dict]:
        messages = [json.loads(m) for m in self.sent[1:] if isinstance(m, str) and m]
        return [m for m in messages if m.get("type") == "agent_text"]

    @property
    def agent_words(self) -> list[str]:
        return [message["text"] for message in self.agent_text]

    def reply(self, **content):
        self._incoming.put_nowait(json.dumps(content))

    def tokens(self, *tokens):
        self.reply(tokens=list(tokens))

    def drop(self):
        self._incoming.put_nowait(ConnectionClosedError(None, None))

    async def send(self, message):
        if self.send_error:
            raise self.send_error
        self.sent.append(message)

    async def recv(self):
        item = await self._incoming.get()
        if isinstance(item, Exception):
            self.state = State.CLOSED
            raise item
        return item

    async def ping(self):
        pass

    async def close(self):
        self.closed = True
        self.state = State.CLOSED
        self._incoming.put_nowait(ConnectionClosedOK(None, None))

    def __aiter__(self):
        return self

    async def __anext__(self):
        try:
            return await self.recv()
        except ConnectionClosedOK:
            raise StopAsyncIteration from None


class FakeSoniox:
    """The Soniox server: records each handshake and hands out the connections."""

    def __init__(self):
        self.connections: list[FakeConnection] = []
        self.handshakes: list[dict] = []
        self.refuse: Exception | None = None
        self.send_error: Exception | None = None

    @property
    def connection(self) -> FakeConnection:
        return self.connections[-1]

    async def connect(self, url, **kwargs):
        self.handshakes.append(kwargs)
        if self.refuse:
            raise self.refuse
        connection = FakeConnection(url)
        connection.send_error = self.send_error
        self.connections.append(connection)
        return connection

    async def finish(self):
        """End the current stream and wait for the service to open the next one."""
        count = len(self.connections)
        self.connection.reply(tokens=[], finished=True)
        await _wait_until(lambda: len(self.connections) > count)


@pytest.fixture
def soniox(monkeypatch):
    server = FakeSoniox()
    monkeypatch.setattr("pipecat.services.websocket_service.websocket_connect", server.connect)
    return server


class _Capture(FrameProcessor):
    """Records the frames that reach it in one direction, then passes them on."""

    def __init__(self, log, direction):
        super().__init__(enable_direct_mode=True)
        self._log = log
        self._direction = direction

    async def process_frame(self, frame, direction):
        await super().process_frame(frame, direction)
        if direction == self._direction:
            self._log.append((direction, frame))
        await self.push_frame(frame, direction)


class _Run:
    """A running service, with the frames it pushed and the worker it was given."""

    def __init__(self, service, worker, manager):
        self.service = service
        self.worker = worker
        self.manager = manager
        self.log: list[tuple[FrameDirection, Frame]] = []
        self.leftover_tasks: list[str] = []

    @property
    def down(self) -> list[Frame]:
        return [frame for direction, frame in self.log if direction == FrameDirection.DOWNSTREAM]

    @property
    def errors(self) -> list[ErrorFrame]:
        return [frame for _, frame in self.log if isinstance(frame, ErrorFrame)]

    @property
    def observer(self) -> BotSpeechObserver:
        return self.worker.add_observer.call_args.args[0]

    def of(self, frame_type) -> list:
        return [frame for frame in self.down if isinstance(frame, frame_type)]

    def turn_frames(self) -> list[type[Frame]]:
        return [type(frame) for frame in self.down if isinstance(frame, TURN_FRAMES)]

    def tasks(self, name) -> list[asyncio.Task]:
        return [t for t in self.manager.current_tasks() if t.get_name().endswith(f"::{name}")]

    async def send(self, *frames):
        for frame in frames:
            await self.service.process_frame(frame, FrameDirection.DOWNSTREAM)

    async def wait_for(self, frame_type, count=1):
        await _wait_until(lambda: len(self.of(frame_type)) >= count)
        return self.of(frame_type)


def _service(**kwargs) -> SonioxSTTService:
    kwargs.setdefault("sample_rate", SAMPLE_RATE)
    return SonioxSTTService(api_key="test-key", **kwargs)


@asynccontextmanager
async def _running(service, *, usage_metrics=False):
    """Set the service up and start it between two capturing processors."""
    worker = SimpleNamespace(add_observer=MagicMock(), remove_observer=AsyncMock())
    manager = TaskManager()
    setup = frame_processor_setup(
        manager, pipeline_worker=worker, enable_usage_metrics=usage_metrics
    )
    run = _Run(service, worker, manager)
    before = _Capture(run.log, FrameDirection.UPSTREAM)
    after = _Capture(run.log, FrameDirection.DOWNSTREAM)
    before.link(service)
    service.link(after)
    processors = [before, service, after]
    for processor in processors:
        await processor.setup(setup)
    await run.send(StartFrame())
    await run.wait_for(StartFrame)
    try:
        yield run
    finally:
        for processor in processors:
            await processor.cleanup()
        run.leftover_tasks = [task.get_name() for task in manager.current_tasks()]
        for task in list(manager.current_tasks()):
            await manager.cancel_task(task)


@pytest.mark.asyncio
async def test_connect_sends_api_key_on_the_handshake(soniox):
    async with _running(_service()):
        pass

    assert soniox.handshakes[0]["additional_headers"] == {"Authorization": "Bearer test-key"}
    # The handshake is the only place the key is sent.
    assert "api_key" not in soniox.connections[0].config


@pytest.mark.asyncio
async def test_connect_failure_reports_an_error_without_raising(soniox):
    soniox.refuse = RuntimeError("connection failed")

    async with _running(_service()) as run:
        await _wait_until(lambda: run.errors)

    assert "Unable to connect to Soniox: connection failed" in run.errors[0].error


def _final(text, **fields):
    return {"text": text, "is_final": True, **fields}


@pytest.mark.parametrize(
    ("tokens", "language"),
    [
        ([_final("Hello", language="en"), _final(" world", language="en")], Language.EN),
        (
            [
                _final("Ik", language="nl"),
                _final(" zoek", language="nl"),
                _final(" computer", language="en"),
            ],
            Language.NL,
        ),
        ([_final("Hello", language="en"), _final("!", language="klingon")], Language.EN),
        ([_final("Hello", language="en"), _final(" wereld")], Language.EN),
        ([_final("Hello", language="klingon"), _final(" world"), _final("!")], None),
        ([_final("Hello", language="en"), _final(" wereld", language="nl")], Language.EN),
    ],
    ids=[
        "single-language",
        "most-common-language",
        "unknown-language-skipped",
        "missing-language-skipped",
        "no-recognized-language",
        "first-language-on-tie",
    ],
)
@pytest.mark.asyncio
async def test_final_transcript_language_comes_from_the_tokens(soniox, tokens, language):
    async with _running(_service()) as run:
        soniox.connection.tokens(*tokens, _final(END_TOKEN))
        [frame] = await run.wait_for(TranscriptionFrame)

    assert frame.language == language


@pytest.mark.asyncio
async def test_final_transcription_carries_its_language_and_tokens(soniox):
    tokens = [
        _final("Ik", language="nl"),
        _final(" zoek", language="nl"),
        _final(" computer", language="en"),
    ]

    async with _running(_service()) as run:
        soniox.connection.tokens(*tokens, _final(END_TOKEN))
        await soniox.finish()

    [frame] = run.of(TranscriptionFrame)
    assert frame.text == "Ik zoek computer"
    assert frame.language == Language.NL
    assert frame.finalized is True
    assert frame.result == tokens


async def _final_frames_for(service, soniox, tokens, *audio) -> list[TranscriptionFrame]:
    async with _running(service) as run:
        await run.send(*audio)
        soniox.connection.tokens(*tokens, _final(END_TOKEN))
        await soniox.finish()
    return run.of(TranscriptionFrame)


@pytest.mark.asyncio
async def test_diarized_transcript_emits_one_frame_per_speaker_run(soniox):
    service = _service(
        settings=SonioxSTTService.Settings(
            enable_speaker_diarization=True, speaker_format="{speaker}: {text}"
        ),
    )
    tokens = [
        _final("Hel", speaker="1"),
        _final("lo.", speaker="1"),
        _final(" Hi", speaker="2"),
        _final(" there.", speaker="2"),
    ]
    audio = UserAudioRawFrame(
        user_id="session-user", audio=b"\x01\x00" * 160, sample_rate=SAMPLE_RATE, num_channels=1
    )

    frames = await _final_frames_for(service, soniox, tokens, audio)

    assert [(f.speaker, f.text, f.finalized) for f in frames] == [
        (TranscriptionSpeaker("1", 1), "1: Hello.", False),
        (TranscriptionSpeaker("2", 2), "2: Hi there.", True),
    ]
    assert all(f.user_id == "session-user" for f in frames)


@pytest.mark.asyncio
async def test_transcript_is_not_split_without_diarization(soniox):
    tokens = [_final("Hello.", speaker="1"), _final(" Hi.", speaker="2")]

    frames = await _final_frames_for(_service(), soniox, tokens)

    assert [(f.speaker, f.text) for f in frames] == [(None, "Hello. Hi.")]


def _settings(service) -> SonioxSTTService.Settings:
    settings = service.settings
    assert isinstance(settings, SonioxSTTService.Settings)
    return settings


def _update(**fields) -> STTUpdateSettingsFrame:
    return STTUpdateSettingsFrame(delta=SonioxSTTService.Settings(**fields))


@pytest.mark.asyncio
async def test_speaker_format_update_does_not_reconnect(soniox):
    async with _running(_service()) as run:
        await run.send(_update(speaker_format="{speaker}: {text}"))

    assert len(soniox.connections) == 1
    assert _settings(run.service).speaker_format == "{speaker}: {text}"


def test_service_metadata_recommends_external_turn_strategies_in_soniox_mode():
    service = _service(vad_force_turn_endpoint=False)
    frame = service.service_metadata_frame()
    assert isinstance(frame.user_turn_strategies, ExternalUserTurnStrategies)


def test_service_metadata_leaves_turn_strategies_unset_in_pipecat_mode():
    service = _service()
    frame = service.service_metadata_frame()
    assert frame.user_turn_strategies is None


@pytest.mark.asyncio
async def test_soniox_turn_detection_emits_turn_frames(soniox):
    async with _running(_service(vad_force_turn_endpoint=False)) as run:
        soniox.connection.tokens({"text": "Hel", "is_final": False})
        soniox.connection.tokens(_final("Hello."), _final(END_TOKEN))
        await soniox.finish()

    assert run.turn_frames() == [
        # Turn opens on the first token, before any transcription frames.
        ProposedUserStartedSpeakingFrame,
        InterimTranscriptionFrame,
        # Endpoint: finalized transcript first, then the turn closes.
        TranscriptionFrame,
        ProposedUserStoppedSpeakingFrame,
    ]


@pytest.mark.asyncio
async def test_soniox_turn_detection_never_interrupts_directly(soniox):
    """The service proposes turns; the strategies own the interruption."""
    async with _running(_service(vad_force_turn_endpoint=False)) as run:
        soniox.connection.tokens({"text": "Hel", "is_final": False})
        await soniox.finish()

    assert ProposedUserStartedSpeakingFrame in run.turn_frames()
    assert not [frame for _, frame in run.log if isinstance(frame, InterruptionFrame)]


def test_soniox_should_interrupt_rides_on_recommended_strategies():
    # should_interrupt configures the strategies the service recommends via its
    # metadata frame.
    for should_interrupt in (True, False):
        service = _service(vad_force_turn_endpoint=False, should_interrupt=should_interrupt)
        strategies = service.service_metadata_frame().user_turn_strategies
        assert isinstance(strategies, ExternalUserTurnStrategies)
        assert strategies.enable_interruptions is should_interrupt


def test_soniox_pipecat_mode_recommends_no_strategies():
    """In the default Pipecat mode Soniox proposes no turns, so the defaults stand."""
    service = _service(vad_force_turn_endpoint=True)
    assert service.service_metadata_frame().user_turn_strategies is None


@pytest.mark.asyncio
async def test_soniox_turn_detection_reopens_turn_after_end_token(soniox):
    async with _running(_service(vad_force_turn_endpoint=False)) as run:
        # A single message can close one turn and start the next.
        soniox.connection.tokens(
            _final("Hello."), _final(END_TOKEN), {"text": "And", "is_final": False}
        )
        await soniox.finish()

    assert run.turn_frames() == [
        ProposedUserStartedSpeakingFrame,
        TranscriptionFrame,
        ProposedUserStoppedSpeakingFrame,
        # Tokens after the endpoint open a new turn.
        ProposedUserStartedSpeakingFrame,
        InterimTranscriptionFrame,
        # The finished message closes the still-open turn.
        ProposedUserStoppedSpeakingFrame,
    ]


@pytest.mark.asyncio
async def test_soniox_turn_detection_no_duplicate_started_across_messages(soniox):
    async with _running(_service(vad_force_turn_endpoint=False)) as run:
        soniox.connection.tokens({"text": "Hel", "is_final": False})
        soniox.connection.tokens(_final("Hello"))
        await soniox.finish()

    assert run.turn_frames().count(ProposedUserStartedSpeakingFrame) == 1


@pytest.mark.asyncio
async def test_pipecat_mode_emits_no_turn_frames(soniox):
    async with _running(_service()) as run:
        soniox.connection.tokens({"text": "Hel", "is_final": False})
        soniox.connection.tokens(_final("Hello."), _final(END_TOKEN))
        await soniox.finish()

    assert run.turn_frames() == [InterimTranscriptionFrame, TranscriptionFrame]


@pytest.mark.asyncio
@pytest.mark.parametrize("vad_force_turn_endpoint", [True, False])
async def test_connect_enables_endpoint_detection_in_both_modes(soniox, vad_force_turn_endpoint):
    """Endpoint detection ends the transcript of speech the local VAD misses."""
    async with _running(_service(vad_force_turn_endpoint=vad_force_turn_endpoint)):
        pass

    assert soniox.connections[0].config["enable_endpoint_detection"] is True


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "answer",
    [
        # Soniox answers a finalize with the endpoint and <fin> together...
        [[_final("Bye bye."), _final(END_TOKEN), _final(FINALIZED_TOKEN)]],
        # ...or with <fin> alone when its endpoint came first.
        [[_final("Bye bye."), _final(END_TOKEN)], [_final(FINALIZED_TOKEN)]],
    ],
    ids=["end-and-fin-together", "end-then-fin"],
)
async def test_pipecat_mode_endpoint_and_finalize_push_one_transcription(soniox, answer):
    async with _running(_service()) as run:
        soniox.connection.tokens({"text": "Bye", "is_final": False})
        for tokens in answer:
            soniox.connection.tokens(*tokens)
        await soniox.finish()

    assert run.turn_frames() == [InterimTranscriptionFrame, TranscriptionFrame]


@pytest.mark.asyncio
async def test_vad_start_opens_turn_before_tokens(soniox):
    async with _running(_service(vad_force_turn_endpoint=False)) as run:
        # The local VAD signal is the fast path: the turn opens before any token.
        await run.send(VADUserStartedSpeakingFrame())

        assert run.turn_frames() == [
            VADUserStartedSpeakingFrame,  # passed on by the base STTService
            ProposedUserStartedSpeakingFrame,
        ]

        # Tokens arriving later must not open a second turn.
        soniox.connection.tokens(_final("Hello."), _final(END_TOKEN))
        await soniox.finish()

    assert run.turn_frames().count(ProposedUserStartedSpeakingFrame) == 1
    assert run.turn_frames()[-2:] == [TranscriptionFrame, ProposedUserStoppedSpeakingFrame]


@pytest.mark.asyncio
async def test_vad_stop_does_not_close_turn(soniox):
    async with _running(_service(vad_force_turn_endpoint=False)) as run:
        # The Soniox endpoint owns the turn close: a VAD stop (e.g. a mid-turn
        # pause) must not close it.
        await run.send(VADUserStartedSpeakingFrame(), VADUserStoppedSpeakingFrame())
        assert ProposedUserStoppedSpeakingFrame not in run.turn_frames()

        # The turn is still open, so the endpoint closes it.
        soniox.connection.tokens(_final("Hello."), _final(END_TOKEN))
        await run.wait_for(ProposedUserStoppedSpeakingFrame)

    assert run.turn_frames() == [
        VADUserStartedSpeakingFrame,
        ProposedUserStartedSpeakingFrame,
        VADUserStoppedSpeakingFrame,
        TranscriptionFrame,
        ProposedUserStoppedSpeakingFrame,
    ]


@pytest.mark.asyncio
async def test_pipecat_mode_vad_frames_emit_no_turn_frames(soniox):
    async with _running(_service()) as run:
        await run.send(VADUserStartedSpeakingFrame(), VADUserStoppedSpeakingFrame())

    assert run.turn_frames() == [VADUserStartedSpeakingFrame, VADUserStoppedSpeakingFrame]


@pytest.mark.asyncio
async def test_soniox_turn_detection_error_closes_open_turn(soniox):
    async with _running(_service(vad_force_turn_endpoint=False)) as run:
        soniox.connection.tokens({"text": "Hel", "is_final": False})
        soniox.connection.reply(tokens=[], error_code=500, error_message="boom")
        await _wait_until(lambda: run.errors)

    events = [
        type(frame)
        for direction, frame in run.log
        if isinstance(frame, ErrorFrame)
        or (direction == FrameDirection.DOWNSTREAM and isinstance(frame, TURN_FRAMES))
    ]
    assert events == [
        ProposedUserStartedSpeakingFrame,
        InterimTranscriptionFrame,
        ProposedUserStoppedSpeakingFrame,
        ErrorFrame,
    ]


def _audio(seconds: float) -> InputAudioRawFrame:
    return InputAudioRawFrame(
        audio=b"\x00\x00" * int(SAMPLE_RATE * seconds), sample_rate=SAMPLE_RATE, num_channels=1
    )


def _usage_seconds(frames) -> list[float]:
    return [
        data.value.audio_seconds
        for frame in frames
        if isinstance(frame, MetricsFrame)
        for data in frame.data
        if isinstance(data, STTUsageMetricsData)
    ]


@pytest.mark.asyncio
async def test_endpoint_transcript_emits_usage_before_transcription_frame(soniox):
    async with _running(_service(), usage_metrics=True) as run:
        await run.send(_audio(2.5))
        soniox.connection.tokens(_final("Hello."), _final(END_TOKEN))
        await run.wait_for(TranscriptionFrame)
        # Nothing is left for the flush at stop to report.
        await run.send(EndFrame())

    frames = [frame for frame in run.down if isinstance(frame, (MetricsFrame, TranscriptionFrame))]
    # Usage must precede the transcript so tracing can attach it to the span
    # the finalized TranscriptionFrame closes.
    assert [type(frame) for frame in frames] == [MetricsFrame, TranscriptionFrame]
    assert _usage_seconds(frames) == [2.5]


@pytest.mark.asyncio
async def test_final_transcription_without_language(soniox):
    async with _running(_service()) as run:
        soniox.connection.tokens(
            _final("Tell"), _final(" me"), _final(" a"), _final(" joke."), _final(END_TOKEN)
        )
        await soniox.finish()

    [frame] = run.of(TranscriptionFrame)
    assert frame.text == "Tell me a joke."
    assert frame.language is None
    assert frame.finalized is True


@pytest.mark.asyncio
async def test_stop_sends_end_of_audio_while_the_socket_is_open(soniox):
    async with _running(_service()) as run:
        await run.send(EndFrame())
        connection = soniox.connection
        assert connection.sent[1:] == [""]
        assert connection.closed


@pytest.mark.asyncio
async def test_stop_disconnects_once(soniox):
    disconnects = []
    service = _service()

    @service.event_handler("on_disconnected")
    async def on_disconnected(service):
        disconnects.append(service)

    async with _running(service) as run:
        await run.send(EndFrame())
        await run.wait_for(EndFrame)
        await asyncio.sleep(0.05)
        assert len(disconnects) == 1


@pytest.mark.asyncio
async def test_cancel_does_not_send_end_of_audio(soniox):
    async with _running(_service()) as run:
        await run.send(CancelFrame())
        connection = soniox.connection
        assert connection.sent[1:] == []
        assert connection.closed


@pytest.mark.asyncio
async def test_stop_completes_teardown_when_the_end_of_audio_send_fails(soniox):
    async with _running(_service(), usage_metrics=True) as run:
        await run.send(_audio(0.5))
        connection = soniox.connection
        connection.send_error = ConnectionResetError("transient send failure")

        await run.send(EndFrame())

        # The send is best-effort: everything after it still has to run. The
        # trailing audio is reported, and the connection closes for good.
        assert _usage_seconds(run.down) == [0.5]
        assert connection.closed
        await asyncio.sleep(0.05)
        assert len(soniox.connections) == 1


@pytest.mark.asyncio
async def test_language_update_reconnects_with_that_language_as_the_hint(soniox):
    service = _service(settings=SonioxSTTService.Settings(language_hints=[Language.FI]))

    async with _running(service) as run:
        await run.send(STTUpdateSettingsFrame(delta=STTSettings(language=Language.SV)))

    assert [c.config["language_hints"] for c in soniox.connections] == [["fi"], ["sv"]]


@pytest.mark.asyncio
async def test_language_update_leaves_the_callers_delta_unchanged(soniox):
    service = _service(settings=SonioxSTTService.Settings(language_hints=[Language.FI]))
    delta = STTSettings(language=Language.SV)

    async with _running(service) as run:
        await run.send(STTUpdateSettingsFrame(delta=delta))

    assert delta.language == Language.SV
    assert not hasattr(delta, "language_hints")


@pytest.mark.asyncio
async def test_constructor_language_connects_with_that_language_as_the_hint(soniox):
    service = _service(settings=SonioxSTTService.Settings(language=Language.SV))

    async with _running(service):
        pass

    assert soniox.connections[0].config["language_hints"] == ["sv"]


@pytest.mark.asyncio
async def test_language_update_outside_the_language_enum_does_not_raise(soniox):
    service = _service(settings=SonioxSTTService.Settings(language_hints=[Language.FI]))

    async with _running(service) as run:
        await run.send(STTUpdateSettingsFrame(delta=STTSettings(language="zh-Hant")))

    assert _settings(service).language_hints == [Language.FI]


def test_language_hints_given_with_a_language_are_kept():
    service = _service(
        settings=SonioxSTTService.Settings(
            language=Language.FI, language_hints=[Language.FI, Language.SV]
        ),
    )

    assert _settings(service).language_hints == [Language.FI, Language.SV]


@pytest.mark.asyncio
async def test_soniox_error_code_sets_category(soniox):
    async with _running(_service()) as run:
        soniox.connection.reply(tokens=[], error_code=402, error_message="balance exhausted")
        soniox.connection.reply(tokens=[], error_code=401, error_message="invalid key")
        soniox.connection.reply(tokens=[], error_message="no code")
        await _wait_until(lambda: len(run.errors) == 3)

    assert [error.category for error in run.errors] == [
        ErrorCategory.QUOTA,
        ErrorCategory.AUTHENTICATION,
        ErrorCategory.UNKNOWN,
    ]


@pytest.mark.parametrize("language", [Language.NB, Language.NB_NO])
def test_norwegian_bokmal_maps_to_soniox_norwegian(language):
    assert language_to_soniox_language(language) == "no"


async def _connect_config(soniox, **kwargs) -> dict:
    """Connect a service to the fake server and return the config it sent."""
    async with _running(_service(**kwargs)):
        pass
    return soniox.connections[0].config


@pytest.mark.asyncio
async def test_connect_config_requests_agent_text_input_by_default(soniox):
    config = await _connect_config(soniox)

    assert config["model"] == "stt-rt-v6"
    assert config["enable_agent_text_input"] is True


@pytest.mark.asyncio
async def test_connect_config_requests_agent_text_input_for_echo_cancellation(soniox):
    settings = SonioxSTTService.Settings(
        enable_agent_text_input=False, enable_echo_cancellation=True
    )
    config = await _connect_config(soniox, settings=settings)

    assert config["enable_agent_text_input"] is True


@pytest.mark.parametrize(
    "settings",
    [
        SonioxSTTService.Settings(enable_agent_text_input=False),
        SonioxSTTService.Settings(model="stt-rt-v5"),
        SonioxSTTService.Settings(model="stt-rt-v5", enable_agent_text_input=True),
        SonioxSTTService.Settings(model="stt-rt-v5", enable_echo_cancellation=True),
    ],
)
@pytest.mark.asyncio
async def test_connect_config_leaves_out_agent_text_input_when_disabled_or_unsupported(
    soniox, settings
):
    config = await _connect_config(soniox, settings=settings)

    assert "enable_agent_text_input" not in config


def _assistant_turn(text) -> LLMContextAssistantTurnFrame:
    return LLMContextAssistantTurnFrame(text=text, timestamp=time_now_iso8601())


@pytest.mark.parametrize(
    ("streams_while_it_plays", "sent"),
    [
        (False, [{"type": "agent_text", "text": "Lekadol is in stock.", "end_of_segment": True}]),
        (True, []),
    ],
)
@pytest.mark.asyncio
async def test_assistant_turn_is_sent_as_agent_text_unless_it_was_sent_while_playing(
    soniox, streams_while_it_plays, sent
):
    service = _service(
        settings=SonioxSTTService.Settings(
            enable_agent_text_input=True, enable_echo_cancellation=streams_while_it_plays
        )
    )

    async with _running(service) as run:
        await run.send(_assistant_turn("Lekadol is in stock."))

    assert soniox.connection.agent_text == sent


@pytest.mark.asyncio
async def test_settings_update_starts_and_stops_observing_the_bots_speech(soniox):
    async with _running(_service()) as run:
        worker = run.worker
        assert not worker.add_observer.called

        await run.send(_update(enable_echo_cancellation=True))
        observer = run.observer
        assert isinstance(observer, BotSpeechObserver)
        worker.add_observer.assert_called_once_with(observer)

        await run.send(_update(enable_echo_cancellation=False))
        worker.remove_observer.assert_awaited_once_with(observer)


@pytest.mark.asyncio
async def test_assistant_turn_is_sent_as_agent_text_when_the_turn_ends(soniox):
    async with _running(_service()) as run:
        await run.send(_assistant_turn("Lekadol is in stock."))

    # The framework reports the turn, and the whole reply goes out as one segment.
    assert soniox.connection.agent_text == [
        {"type": "agent_text", "text": "Lekadol is in stock.", "end_of_segment": True}
    ]


@pytest.mark.parametrize(
    "settings",
    [
        SonioxSTTService.Settings(enable_agent_text_input=False),
        SonioxSTTService.Settings(model="stt-rt-v5"),
    ],
)
@pytest.mark.asyncio
async def test_assistant_turn_is_not_sent_when_disabled_or_unsupported(soniox, settings):
    async with _running(_service(settings=settings)) as run:
        await run.send(_assistant_turn("Lekadol is in stock."))

    assert soniox.connection.sent[1:] == []


def _agent_text_service(lead_ms=0) -> SonioxSTTService:
    """A service observing the bot's speech, as echo cancellation sets it up."""
    return _service(
        settings=SonioxSTTService.Settings(
            enable_echo_cancellation=True, agent_text_lead_ms=lead_ms
        )
    )


def _pushed(frame, *, source=None, direction=FrameDirection.DOWNSTREAM, first_push=True):
    return FramePushed(
        # The TTS service, unless a test says otherwise.
        source=source or IdentityFilter(),
        destination=IdentityFilter(),
        frame=frame,
        direction=direction,
        timestamp=0,
        first_push=first_push,
    )


def _word(text, pts=1, text_type=TextType.WORD, interruptible=True):
    # A pts of 0 is how the rest of the framework says "untimed", so a timed
    # word in a test needs a real one.
    frame = TTSTextFrame(text, text_type=text_type)
    frame.pts = pts
    frame.interruptible = interruptible
    return frame


def _transport():
    return BaseOutputTransport(TransportParams())


async def _say(run, *frames):
    for frame in frames:
        await run.observer.on_push_frame(_pushed(frame))


async def _sent_count(connection, count):
    """Wait until the connection received `count` pieces of agent text."""
    await _wait_until(lambda: len(connection.agent_text) >= count)


# A word played far enough ahead that it is only ever sent if it is not dropped.
FAR = 10_000_000_000


@pytest.mark.asyncio
async def test_agent_text_sends_the_bots_words_and_closes_the_segment_when_it_stops(soniox):
    async with _running(_agent_text_service()) as run:
        connection = soniox.connection
        await _say(run, _word("Hello"), _word("there."))
        await _sent_count(connection, 2)
        await _say(run, BotStoppedSpeakingFrame(), _word("Again"))
        await _sent_count(connection, 4)

    assert connection.agent_text == [
        {"type": "agent_text", "text": "Hello", "end_of_segment": False},
        {"type": "agent_text", "text": " there.", "end_of_segment": False},
        {"type": "agent_text", "text": "", "end_of_segment": True},
        {"type": "agent_text", "text": "Again", "end_of_segment": False},
    ]


def _record_wait_for(monkeypatch, waited):
    async def fake_wait_for(awaitable, timeout):
        awaitable.close()
        waited.append(timeout)
        raise TimeoutError

    monkeypatch.setattr(asyncio, "wait_for", fake_wait_for)


@pytest.mark.asyncio
async def test_agent_text_is_sent_ahead_of_the_word_being_played(soniox, monkeypatch):
    waited = []

    async with _running(_agent_text_service(lead_ms=700)) as run:
        with monkeypatch.context() as patched:
            _record_wait_for(patched, waited)
            await _say(run, _word("Hello", pts=1_000_000_000))
            await _sent_count(soniox.connection, 1)

    assert waited == [pytest.approx(0.3)]
    assert soniox.connection.agent_words == ["Hello"]


@pytest.mark.asyncio
async def test_agent_text_drops_the_words_the_caller_never_heard(soniox):
    async with _running(_agent_text_service()) as run:
        connection = soniox.connection
        await _say(run, _word("Hello"))
        await _sent_count(connection, 1)
        await _say(run, _word("there.", pts=FAR), InterruptionFrame())
        # The next reply's word is sent only once the word ahead of it is settled.
        await _say(run, TTSStartedFrame(), _word("Again"))
        await _sent_count(connection, 3)

    # The caller heard "Hello" and cut in, so the turn closes there: the word
    # still waiting is dropped, because the transport drops its audio too.
    assert connection.agent_text == [
        {"type": "agent_text", "text": "Hello", "end_of_segment": False},
        {"type": "agent_text", "text": "", "end_of_segment": True},
        {"type": "agent_text", "text": "Again", "end_of_segment": False},
    ]


@pytest.mark.asyncio
async def test_agent_text_still_sends_speech_the_interruption_cannot_stop(soniox):
    async with _running(_agent_text_service()) as run:
        await _say(
            run,
            _word("Transferring you now.", pts=200_000_000, interruptible=False),
            InterruptionFrame(),
        )
        await _sent_count(soniox.connection, 1)

    # Uninterruptible audio keeps playing, so the caller hears these words.
    assert soniox.connection.agent_words == ["Transferring you now."]


@pytest.mark.asyncio
async def test_agent_text_closes_the_turn_on_an_interruption(soniox):
    async with _running(_agent_text_service()) as run:
        connection = soniox.connection
        await _say(run, _word("Hello"))
        await _sent_count(connection, 1)
        await _say(run, InterruptionFrame())
        # The transport pushes no BotStoppedSpeakingFrame when it had not started,
        # and closing twice would open a segment nothing ever closes.
        await _say(run, BotStoppedSpeakingFrame())

    assert connection.agent_text == [
        {"type": "agent_text", "text": "Hello", "end_of_segment": False},
        {"type": "agent_text", "text": "", "end_of_segment": True},
    ]


@pytest.mark.asyncio
async def test_agent_text_scheduled_words_are_dropped_at_teardown(soniox):
    async with _running(_agent_text_service()) as run:
        await _say(run, _word("Hello", pts=FAR))
        assert run.tasks("soniox-agent-text")

    assert not [name for name in run.leftover_tasks if name.endswith("::soniox-agent-text")]
    assert soniox.connection.agent_text == []


@pytest.mark.asyncio
async def test_agent_text_starts_a_new_sender_when_the_old_one_is_over(soniox):
    async with _running(_agent_text_service()) as run:
        connection = soniox.connection
        await _say(run, _word("Hello"))
        await _sent_count(connection, 1)
        [sender] = run.tasks("soniox-agent-text")
        await run.manager.cancel_task(sender)

        await _say(run, _word("there."))
        await _sent_count(connection, 2)

    assert connection.agent_words == ["Hello", " there."]


async def _reconnect(run):
    """Reconnect, as any setting Soniox reads on connect does."""
    await run.send(_update(client_reference_id="reconnect"))


@pytest.mark.asyncio
async def test_agent_text_drops_the_words_timed_against_the_previous_connection(soniox):
    async with _running(_agent_text_service()) as run:
        await _say(run, _word("Hello", pts=FAR))
        await _reconnect(run)
        await _say(run, _word("Again"))
        await _sent_count(soniox.connection, 1)

    first, second = soniox.connections
    assert first.agent_text == []
    assert second.agent_words == ["Again"]


@pytest.mark.asyncio
async def test_agent_text_drops_even_uninterruptible_words_on_a_reconnect(soniox):
    async with _running(_agent_text_service()) as run:
        # Uninterruptible speech ignores the turn ending, so only dropping the
        # queue keeps it off a connection that never carried the audio it was
        # timed for. The word ahead of it holds it in the queue.
        await _say(
            run,
            _word("Hello", pts=FAR),
            _word("Transferring you now.", pts=FAR, interruptible=False),
        )
        await _reconnect(run)
        await _say(run, _word("Again"))
        await _sent_count(soniox.connection, 1)

    first, second = soniox.connections
    assert first.agent_text == []
    assert second.agent_words == ["Again"]


@pytest.mark.asyncio
async def test_agent_text_still_sends_text_from_a_tts_without_word_timestamps(soniox):
    warnings = []
    sink = logger.add(lambda message: warnings.append(message), level="WARNING")
    try:
        async with _running(_agent_text_service()) as run:
            connection = soniox.connection
            sentence = _word("A whole sentence.", pts=None)
            # Sent as the TTS service pushes it, not again as it passes the transport.
            await _say(run, sentence)
            assert len(connection.agent_text) == 1
            await run.observer.on_push_frame(
                _pushed(BotStartedSpeakingFrame(), source=_transport())
            )
            await run.observer.on_push_frame(
                _pushed(sentence, source=_transport(), first_push=False)
            )
            await _say(run, _word("And another.", pts=None))
    finally:
        logger.remove(sink)

    assert connection.agent_words == ["A whole sentence.", " And another."]
    assert len([w for w in warnings if "does not report word timestamps" in w]) == 1


@pytest.mark.asyncio
async def test_agent_text_keeps_the_order_the_words_arrived_in(soniox):
    async with _running(_agent_text_service()) as run:
        # The same timestamp twice, then an earlier one.
        for text, pts in [("help", 5), ("you", 5), ("with", 5), ("today?", 4)]:
            await _say(run, _word(text, pts=pts))
        await _sent_count(soniox.connection, 4)

    assert soniox.connection.agent_words == ["help", " you", " with", " today?"]


@pytest.mark.asyncio
async def test_blank_assistant_turn_is_not_sent(soniox):
    async with _running(_service()) as run:
        await run.send(_assistant_turn("  "))

    assert soniox.connection.sent[1:] == []


@pytest.mark.asyncio
async def test_agent_text_starts_a_new_segment_after_a_reconnect(soniox):
    async with _running(_agent_text_service()) as run:
        await _say(run, _word("Hello"))
        await _sent_count(soniox.connection, 1)
        await _reconnect(run)
        await _say(run, _word("there."))
        await _sent_count(soniox.connection, 1)

    assert soniox.connections[1].agent_words == ["there."]


@pytest.mark.parametrize(
    ("words", "includes_spaces", "sent"),
    [
        (["こんにちは", "世界"], True, ["こんにちは", "世界"]),
        (["你", "好"], True, ["你", "好"]),
        (["สวัสดีครับ", "ยินดีต้อนรับ"], False, ["สวัสดีครับ", " ยินดีต้อนรับ"]),
    ],
)
@pytest.mark.asyncio
async def test_agent_text_follows_the_tts_spacing_for_scripts_without_spaces(
    soniox, words, includes_spaces, sent
):
    async with _running(_agent_text_service()) as run:
        for count, text in enumerate(words, start=1):
            frame = _word(text)
            frame.includes_inter_frame_spaces = includes_spaces
            await _say(run, frame)
            await _sent_count(soniox.connection, count)

    assert soniox.connection.agent_words == sent


@pytest.mark.asyncio
async def test_agent_text_lead_follows_a_runtime_change(soniox, monkeypatch):
    waited = []

    async with _running(_agent_text_service(lead_ms=700)) as run:
        await run.send(_update(agent_text_lead_ms=250))
        with monkeypatch.context() as patched:
            _record_wait_for(patched, waited)
            await _say(run, _word("Hello", pts=1_000_000_000))
            await _sent_count(soniox.connection, 1)

    assert waited == [pytest.approx(0.75)]
    assert _settings(_service()).agent_text_lead_ms == DEFAULT_AGENT_TEXT_LEAD_MS


@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.asyncio
async def test_setup_observes_the_pipeline_only_when_echo_cancellation_is_enabled(soniox, enabled):
    service = _service(settings=SonioxSTTService.Settings(enable_echo_cancellation=enabled))

    async with _running(service) as run:
        pass

    assert run.worker.add_observer.called is enabled
    assert run.worker.remove_observer.await_count == int(enabled)


@pytest.mark.asyncio
async def test_setup_does_not_observe_the_pipeline_for_a_model_without_agent_text_input(
    soniox,
):
    service = _service(
        settings=SonioxSTTService.Settings(model="stt-rt-v5", enable_echo_cancellation=True),
    )

    async with _running(service) as run:
        pass

    assert not run.worker.add_observer.called


def _reconnect_service(enabled) -> SonioxSTTService:
    return _service(settings=SonioxSTTService.Settings(enable_reconnect=enabled))


@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.asyncio
async def test_connect_requests_reconnect_only_when_enabled(soniox, enabled):
    async with _running(_reconnect_service(enabled)):
        pass

    assert soniox.connections[0].config.get("enable_reconnect") is (True if enabled else None)


@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.asyncio
async def test_a_dropped_stream_resumes_only_when_reconnect_is_enabled(soniox, enabled):
    async with _running(_reconnect_service(enabled)):
        first = soniox.connection
        first.reply(type="reconnect", reconnect_url="wss://soniox/r", reconnect_token="t1")
        first.drop()
        await _wait_until(lambda: len(soniox.connections) == 2 and soniox.connection.sent)

    second = soniox.connection
    if enabled:
        # The stream picks up where it left off on the URL Soniox gave for it.
        assert second.url == "wss://soniox/r"
        assert json.loads(second.sent[0])["type"] == "reconnect"
    else:
        # A new stream, configured from scratch.
        assert second.url == SONIOX_URL
        assert second.config["model"] == "stt-rt-v6"


@pytest.mark.asyncio
async def test_audio_after_the_config_is_sent_through_the_reconnecting_connection(soniox):
    async with _running(_reconnect_service(True)) as run:
        await run.send(InputAudioRawFrame(audio=b"au", sample_rate=SAMPLE_RATE, num_channels=1))

    assert soniox.connection.sent[1:2] == [b"au"]


@pytest.mark.asyncio
async def test_disconnecting_closes_the_reconnecting_connection(soniox):
    async with _running(_reconnect_service(True)) as run:
        await run.send(CancelFrame())

        # A close, with status 1000, ends the Soniox stream.
        assert soniox.connection.closed
        soniox.connection.transport.abort.assert_not_called()


@pytest.mark.asyncio
async def test_a_failed_config_send_aborts_the_connection(soniox):
    soniox.send_error = ConnectionResetError("send failed")

    async with _running(_reconnect_service(True)) as run:
        await _wait_until(lambda: run.errors)

    assert "Unable to connect to Soniox: send failed" in run.errors[0].error
    soniox.connections[0].transport.abort.assert_called()


def _parking_service() -> SonioxSTTService:
    return _service(
        vad_force_turn_endpoint=False,
        settings=SonioxSTTSettings(enable_agent_text_input=False),
        idle_parking=STTIdleParkingParams(mute_secs=0.01, wake_on_bot_stopped_speaking=False),
    )


@pytest.mark.asyncio
async def test_mute_park_closes_the_turn_when_the_session_ends_it(soniox):
    async with _running(_parking_service()) as run:
        await run.send(VADUserStartedSpeakingFrame(), STTMuteFrame(mute=True))
        # Parking ends the session with an empty message; Soniox then finishes it.
        await _wait_until(lambda: "" in soniox.connection.sent)
        soniox.connection.reply(tokens=[], finished=True)
        await run.wait_for(ProposedUserStoppedSpeakingFrame)
        await _wait_until(lambda: soniox.connection.closed)

    assert run.turn_frames().count(ProposedUserStoppedSpeakingFrame) == 1


@pytest.mark.asyncio
async def test_mute_park_closes_the_turn_when_the_session_does_not_end_in_time(soniox):
    async with _running(_parking_service()) as run:
        await run.send(VADUserStartedSpeakingFrame(), STTMuteFrame(mute=True))
        # Soniox never finishes the session, so parking gives up waiting.
        await _wait_until(lambda: run.of(ProposedUserStoppedSpeakingFrame), timeout=4.0)

    assert soniox.connection.closed
    assert run.turn_frames().count(ProposedUserStoppedSpeakingFrame) == 1


@pytest.mark.asyncio
async def test_idle_park_keeps_a_turn_opened_while_the_session_ends(soniox):
    service = _service(
        vad_force_turn_endpoint=False,
        settings=SonioxSTTSettings(enable_agent_text_input=False),
        idle_parking=STTIdleParkingParams(listening_secs=0.05, wake_on_bot_stopped_speaking=False),
    )
    async with _running(service) as run:
        ending = soniox.connection
        await _wait_until(lambda: "" in ending.sent)  # parking ends the idle session
        await run.send(VADUserStartedSpeakingFrame())  # new speech, for the next session
        await run.wait_for(ProposedUserStartedSpeakingFrame)
        ending.reply(tokens=[], finished=True)
        await _wait_until(lambda: len(soniox.connections) == 2)  # woken for the speech

    assert run.turn_frames() == [VADUserStartedSpeakingFrame, ProposedUserStartedSpeakingFrame]
