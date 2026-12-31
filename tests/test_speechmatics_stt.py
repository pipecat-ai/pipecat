#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Unit tests for the Speechmatics STT service.

These run fully offline: the SDK's ``AgentSttAsyncClient`` is replaced by a fake that
records what the service configures and sends, and lets a test deliver server messages.
They cover model/operating_point reconciliation, deprecated-param migration, settings
precedence, turn-mode gating, the segment to frame mapping, the ``send_message``
contract, connection errors and the reconnect loop.
"""

import asyncio
from contextlib import asynccontextmanager
from dataclasses import dataclass

import pytest
from loguru import logger

pytest.importorskip("speechmatics.agent_stt")

from speechmatics.agent_stt import (  # noqa: E402
    AudioEncoding,
    AuthenticationError,
    Model,
    ServerMessageType,
)
from speechmatics.agent_stt import TurnDetectionMode as AgentTurnDetectionMode  # noqa: E402

from pipecat.frames.frames import (  # noqa: E402
    CancelFrame,
    DataFrame,
    ErrorFrame,
    InterimTranscriptionFrame,
    StartFrame,
    STTUpdateSettingsFrame,
    TranscriptionFrame,
    UserAudioRawFrame,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor  # noqa: E402
from pipecat.services.speechmatics.stt import (  # noqa: E402
    SpeechmaticsSTTService,
    TurnDetectionMode,
)
from pipecat.transcriptions.language import Language  # noqa: E402
from pipecat.turns.user_turn_strategies import ExternalUserTurnStrategies  # noqa: E402
from pipecat.utils.asyncio.task_manager import TaskManager  # noqa: E402
from tests.frame_processor_helpers import frame_processor_setup  # noqa: E402


@pytest.fixture(autouse=True)
def _clear_env(monkeypatch):
    """Keep credential resolution deterministic: ``api_key=`` is the only source."""
    monkeypatch.delenv("SPEECHMATICS_API_KEY", raising=False)
    monkeypatch.delenv("SPEECHMATICS_RT_URL", raising=False)


def _service(**kwargs) -> SpeechmaticsSTTService:
    kwargs.setdefault("sample_rate", 16000)
    return SpeechmaticsSTTService(api_key="test-key", **kwargs)


# ---------------------------------------------------------------------------
# Fake SDK client and a harness that runs the service between two captures
# ---------------------------------------------------------------------------


class FakeAgentClient:
    """Stands in for one ``AgentSttAsyncClient``: records its use, delivers messages."""

    def __init__(self, outcome, **kwargs):
        self.outcome = outcome
        self.kwargs = kwargs
        self.handlers = {}
        self.sent = []
        self.audio = []
        self.send_error = None
        self.disconnected = False
        self.is_ready_for_audio = True
        self.session_error = None
        self.session_info = None

    def on(self, event, handler):
        self.handlers.setdefault(event, []).append(handler)

    async def connect(self):
        if isinstance(self.outcome, asyncio.Event):
            await self.outcome.wait()
        elif isinstance(self.outcome, BaseException):
            raise self.outcome

    async def send_message(self, payload):
        if self.send_error:
            raise self.send_error
        self.sent.append(payload)

    async def send_audio(self, audio):
        self.audio.append(audio)

    def finalize(self):
        pass

    async def disconnect(self):
        self.disconnected = True

    def emit(self, message: dict):
        """Deliver a server message to the handlers the service registered for it."""
        for handler in self.handlers.get(message["message"], []):
            handler(message)


class FakeAgentClients:
    """Replaces the ``AgentSttAsyncClient`` class; each connect takes the next outcome.

    An outcome is None to connect, an exception to raise, or an ``asyncio.Event`` to
    wait on before connecting. Once the outcomes run out, every connect succeeds.
    """

    def __init__(self):
        self.clients: list[FakeAgentClient] = []
        self.outcomes: list = []

    def __call__(self, **kwargs) -> FakeAgentClient:
        outcome = self.outcomes.pop(0) if self.outcomes else None
        client = FakeAgentClient(outcome, **kwargs)
        self.clients.append(client)
        return client

    @property
    def last(self) -> FakeAgentClient:
        return self.clients[-1]


@pytest.fixture
def clients(monkeypatch) -> FakeAgentClients:
    fake = FakeAgentClients()
    monkeypatch.setattr("pipecat.services.speechmatics.stt.AgentSttAsyncClient", fake)
    return fake


@pytest.fixture
def backoffs(monkeypatch) -> list[int]:
    """Make the reconnect backoff immediate and record the attempt each sleep follows."""
    attempts = []

    def no_backoff(attempt):
        attempts.append(attempt)
        return 0

    monkeypatch.setattr("pipecat.services.speechmatics.stt.exponential_backoff_time", no_backoff)
    return attempts


@dataclass
class SyncFrame(DataFrame):
    """Sent after other frames; once it is out, the service has handled them."""


class Capture(FrameProcessor):
    """Records every frame it sees, optionally holding one transcript until released."""

    def __init__(self, *, hold: str | None = None):
        super().__init__(enable_direct_mode=True)
        self.frames = []
        self.changed = asyncio.Event()
        self.hold = hold
        self.released = asyncio.Event()

    async def process_frame(self, frame, direction):
        await super().process_frame(frame, direction)
        self.frames.append(frame)
        self.changed.set()
        if isinstance(frame, TranscriptionFrame) and frame.text == self.hold:
            await self.released.wait()
        await self.push_frame(frame, direction)

    def of(self, cls) -> list:
        return [f for f in self.frames if isinstance(f, cls)]

    async def wait_for(self, cls, count: int = 1) -> list:
        async with asyncio.timeout(2):
            while len(self.of(cls)) < count:
                self.changed.clear()
                await self.changed.wait()
        return self.of(cls)


@asynccontextmanager
async def started(service: SpeechmaticsSTTService, after: Capture | None = None):
    """Run the service between two captures; yields (upstream, downstream) captures."""
    manager = TaskManager()
    before, after = Capture(), after or Capture()
    before.link(service)
    service.link(after)
    processors = [before, service, after]
    for processor in processors:
        await processor.setup(frame_processor_setup(manager))
    await before.process_frame(StartFrame(), FrameDirection.DOWNSTREAM)
    await after.wait_for(StartFrame)
    try:
        yield before, after
    finally:
        for processor in processors:
            await processor.cleanup()
        for task in list(manager.current_tasks()):
            await manager.cancel_task(task)


async def send(before: Capture, after: Capture, *frames):
    """Send frames through the service and wait until it has handled them."""
    count = len(after.of(SyncFrame)) + 1
    for frame in [*frames, SyncFrame()]:
        await before.process_frame(frame, FrameDirection.DOWNSTREAM)
    await after.wait_for(SyncFrame, count)


async def until(predicate):
    async with asyncio.timeout(2):
        while not predicate():
            await asyncio.sleep(0.01)


async def settle():
    """Give background work a chance to do anything it shouldn't."""
    await asyncio.sleep(0.05)


def segment(text: str, speaker: str | None = None, *, final: bool = True) -> dict:
    message = ServerMessageType.ADD_SEGMENT if final else ServerMessageType.ADD_PARTIAL_SEGMENT
    body = {"transcript": text}
    if speaker:
        body["speaker"] = speaker
    return {"message": message.value, "segment": body, "metadata": {}}


async def config_for(clients: FakeAgentClients, **kwargs):
    """Start a service and return the transcription config its client was built with."""
    async with started(_service(**kwargs)):
        return clients.last.kwargs["transcription_config"]


# ---------------------------------------------------------------------------
# Model / operating_point reconciliation
# ---------------------------------------------------------------------------


def test_model_is_used_when_operating_point_is_unset():
    """`model` is the canonical field; it must win when `operating_point` is unset."""
    service = _service(settings=SpeechmaticsSTTService.Settings(model="linden-2"))
    assert service.settings.model == "linden-2"


def test_conflicting_model_and_operating_point_raise():
    """Two different values is a caller error, not a silent pick."""
    with pytest.raises(ValueError):
        _service(
            settings=SpeechmaticsSTTService.Settings(
                model="linden-1", operating_point="some-other-model"
            )
        )


def test_operating_point_alone_warns_and_is_resolved_into_model():
    """The deprecated alias still works, warns, and is reconciled into `model`."""
    with pytest.warns(DeprecationWarning, match="operating_point"):
        service = _service(settings=SpeechmaticsSTTService.Settings(operating_point="linden-2"))
    assert service.settings.model == "linden-2"


def test_model_defaults_when_neither_given():
    """With nothing specified the SDK default model is chosen, never None."""
    assert _service().settings.model == Model.LINDEN_1.value


def test_model_enum_is_reduced_to_its_wire_string():
    """A `Model` member is reduced to its wire string, which the config is built from."""
    service = _service(settings=SpeechmaticsSTTService.Settings(model=Model.LINDEN_1))
    assert service.settings.model == "linden-1"
    assert type(service.settings.model) is str


# ---------------------------------------------------------------------------
# Deprecated InputParams and constructor kwargs
# ---------------------------------------------------------------------------


def test_legacy_params_copy_shared_fields():
    """Every field shared by name between InputParams and Settings migrates."""
    with pytest.warns(DeprecationWarning):
        service = _service(params=SpeechmaticsSTTService.InputParams(domain="acme", max_speakers=3))

    assert service.settings.domain == "acme"
    assert service.settings.max_speakers == 3


@pytest.mark.asyncio
async def test_legacy_params_encoding_reaches_the_client_not_the_settings(clients):
    """audio_encoding has no Settings field: it goes to the client's audio format."""
    with pytest.warns(DeprecationWarning):
        service = _service(
            params=SpeechmaticsSTTService.InputParams(audio_encoding=AudioEncoding.MULAW)
        )

    assert not hasattr(service.settings, "audio_encoding")
    async with started(service):
        assert clients.last.kwargs["audio_format"].encoding == AudioEncoding.MULAW


def test_legacy_params_speaker_format_is_copied_as_is():
    """No format is invented when diarizing, and an explicit format is preserved."""
    with pytest.warns(DeprecationWarning):
        on = _service(params=SpeechmaticsSTTService.InputParams(enable_diarization=True))
    assert on.settings.speaker_active_format is None

    with pytest.warns(DeprecationWarning):
        explicit = _service(
            params=SpeechmaticsSTTService.InputParams(speaker_active_format="X:{text}")
        )
    assert explicit.settings.speaker_active_format == "X:{text}"


def test_renamed_deprecated_kwarg_migrates():
    """A renamed kwarg lands on its new field, so old call sites keep working."""
    with pytest.warns(DeprecationWarning, match="enable_speaker_diarization"):
        service = _service(enable_speaker_diarization=True)

    assert service.settings.enable_diarization is True


def test_deprecated_kwarg_is_consumed_before_the_base_class():
    """A recognized deprecated kwarg is applied here, not reported as ignored downstream."""
    messages = []
    handler_id = logger.add(lambda m: messages.append(m.record["message"]), level="WARNING")
    try:
        with pytest.warns(DeprecationWarning, match="domain"):
            service = _service(domain="acme")
    finally:
        logger.remove(handler_id)

    assert service.settings.domain == "acme"
    assert not any("will be ignored" in message for message in messages)


def test_deprecated_kwarg_without_replacement_warns_and_is_dropped():
    """A deprecated kwarg with no replacement warns and is never applied."""
    with pytest.warns(DeprecationWarning, match="max_delay"):
        service = _service(max_delay=5.0)

    assert not hasattr(service.settings, "max_delay")


def test_unknown_kwargs_are_forwarded_to_the_parent():
    """Kwargs that aren't deprecated ones reach the base classes."""
    assert _service(name="custom-stt").name == "custom-stt"


# ---------------------------------------------------------------------------
# Construction: validation, defaults, precedence
# ---------------------------------------------------------------------------


def test_missing_api_key_raises():
    """No key (and none in the environment) fails at construction."""
    with pytest.raises(ValueError):
        SpeechmaticsSTTService(api_key=None, sample_rate=16000)


def test_default_turn_detection_mode():
    """The default drives turn-frame emission and endpointing behavior downstream."""
    assert _service().settings.turn_detection_mode == TurnDetectionMode.EXTERNAL


def test_settings_take_precedence_over_deprecated_params():
    """When `params` and `settings` set the same field, `settings` wins."""
    with pytest.warns(DeprecationWarning):
        service = _service(
            params=SpeechmaticsSTTService.InputParams(domain="from_params"),
            settings=SpeechmaticsSTTService.Settings(domain="from_settings"),
        )
    assert service.settings.domain == "from_settings"


# ---------------------------------------------------------------------------
# The transcription config sent to the client
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_diarization_config_built_when_enabled(clients):
    """Enabling diarization with a knob sends a diarization config carrying it."""
    config = await config_for(
        clients,
        settings=SpeechmaticsSTTService.Settings(enable_diarization=True, max_speakers=2),
    )
    assert config.diarization == "speaker"
    assert config.speaker_diarization_config.max_speakers == 2


@pytest.mark.asyncio
async def test_no_diarization_leaves_config_empty(clients):
    """With diarization off, neither the flag nor a speaker config is sent."""
    config = await config_for(clients)
    assert config.diarization is None
    assert config.speaker_diarization_config is None


@pytest.mark.asyncio
async def test_punctuation_overrides_reach_the_wire_config(clients):
    """A configured punctuation_overrides value is sent."""
    overrides = {"permitted_marks": [".", ","]}
    config = await config_for(
        clients, settings=SpeechmaticsSTTService.Settings(punctuation_overrides=overrides)
    )
    assert config.punctuation_overrides == overrides
    assert (await config_for(clients)).punctuation_overrides is None


@pytest.mark.asyncio
async def test_emit_sentences_reaches_the_wire_config_only_when_set(clients):
    """Unset means the service default (turn-level segments), so the key stays off."""
    assert "emit_sentences" not in (await config_for(clients)).to_dict()

    config = await config_for(
        clients, settings=SpeechmaticsSTTService.Settings(emit_sentences=True)
    )
    assert config.to_dict()["emit_sentences"] is True


@pytest.mark.asyncio
async def test_regional_variant_sets_the_output_locale(clients):
    """A regional English variant maps to its Speechmatics output locale."""
    config = await config_for(
        clients, settings=SpeechmaticsSTTService.Settings(language=Language.EN_GB)
    )
    assert config.language == "en"
    assert config.output_locale == "en-GB"


@pytest.mark.asyncio
async def test_base_language_sends_no_output_locale(clients):
    """A base language yields no output locale, so the engine gets none."""
    config = await config_for(
        clients, settings=SpeechmaticsSTTService.Settings(language=Language.EN)
    )
    assert config.output_locale is None


@pytest.mark.asyncio
async def test_unsupported_regional_variant_constructs_and_falls_back(clients):
    """An English variant with no output locale is built at construction, before the
    processor has a name, and falls back to the base language."""
    config = await config_for(
        clients, settings=SpeechmaticsSTTService.Settings(language=Language.EN_IN)
    )
    assert config.language == "en"
    assert config.output_locale is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "language, sm_language, output_locale",
    [
        (Language.ZH, "cmn", None),
        (Language.ZH_CN, "cmn", "cmn-Hans"),
        (Language.ZH_TW, "cmn", "cmn-Hant"),
        (Language.CMN_CN, "cmn", "cmn-Hans"),
        (Language.NB, "no", None),
        (Language.NB_NO, "no", None),
    ],
)
async def test_languages_with_another_code_map_to_speechmatics_packs(
    clients, language, sm_language, output_locale
):
    """Chinese and Norwegian Bokmål map onto the cmn and no packs Speechmatics offers."""
    config = await config_for(clients, settings=SpeechmaticsSTTService.Settings(language=language))
    assert config.language == sm_language
    assert config.output_locale == output_locale


# ---------------------------------------------------------------------------
# Turn-mode gating
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_vad_mode_subscribes_to_service_turn_events(clients):
    """VAD mode means the service endpoints, so it listens for its turn events."""
    service = _service(
        settings=SpeechmaticsSTTService.Settings(turn_detection_mode=TurnDetectionMode.VAD)
    )
    async with started(service):
        client = clients.last
        assert client.kwargs["turn_config"].turn_detection_mode == AgentTurnDetectionMode.VAD
        assert ServerMessageType.START_OF_TURN in client.handlers
        assert ServerMessageType.END_OF_TURN in client.handlers


@pytest.mark.asyncio
async def test_external_mode_does_not_subscribe_to_service_turn_events(clients):
    """EXTERNAL mode hands endpointing to the pipeline, so turn events stay off."""
    service = _service(
        settings=SpeechmaticsSTTService.Settings(turn_detection_mode=TurnDetectionMode.EXTERNAL)
    )
    async with started(service):
        client = clients.last
        assert client.kwargs["turn_config"].turn_detection_mode == AgentTurnDetectionMode.EXTERNAL
        assert ServerMessageType.START_OF_TURN not in client.handlers
        assert ServerMessageType.END_OF_TURN not in client.handlers


def test_metadata_frame_routes_should_interrupt_to_external_strategies():
    """When the service closes turns, the strategies it recommends own the interruption."""
    frame = _service(
        should_interrupt=False,
        settings=SpeechmaticsSTTService.Settings(turn_detection_mode=TurnDetectionMode.VAD),
    ).service_metadata_frame()
    assert isinstance(frame.user_turn_strategies, ExternalUserTurnStrategies)
    assert frame.user_turn_strategies.enable_interruptions is False


def test_metadata_frame_recommends_no_strategies_in_external_mode():
    """In EXTERNAL mode Pipecat owns endpointing, so no strategies are recommended."""
    frame = _service(
        settings=SpeechmaticsSTTService.Settings(turn_detection_mode=TurnDetectionMode.EXTERNAL)
    ).service_metadata_frame()
    assert frame.user_turn_strategies is None


# ---------------------------------------------------------------------------
# send_message contract
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_send_message_without_connection_raises():
    """Sending with no live session raises instead of silently doing nothing."""
    with pytest.raises(RuntimeError, match="not connected"):
        await _service().send_message("SomeMessage")


@pytest.mark.asyncio
async def test_send_message_sends_the_payload(clients):
    service = _service()
    async with started(service):
        await service.send_message("GetSpeakers", final=True)

        assert clients.last.sent == [{"message": "GetSpeakers", "final": True}]


@pytest.mark.asyncio
async def test_send_message_propagates_send_failure(clients):
    """A failure from the live client reaches the caller instead of being swallowed."""
    service = _service()
    async with started(service):
        clients.last.send_error = ValueError("bad payload")

        with pytest.raises(RuntimeError):
            await service.send_message("SomeMessage")


# ---------------------------------------------------------------------------
# Segments to transcription frames
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_final_and_partial_segments_map_to_frame_types(clients):
    """Final and interim transcripts are told apart by frame type downstream."""
    async with started(_service()) as (_, after):
        clients.last.emit(segment("hello", "S1", final=False))
        clients.last.emit(segment("hello", "S1"))

        (interim,) = await after.wait_for(InterimTranscriptionFrame)
        (final,) = await after.wait_for(TranscriptionFrame)
        assert interim.text == "hello"
        assert final.text == "hello"


@pytest.mark.asyncio
async def test_segment_carries_speaker_and_keeps_user_id(clients):
    """The speaker goes in speaker; user_id stays the transport participant."""
    service = _service(settings=SpeechmaticsSTTService.Settings(enable_diarization=True))
    async with started(service) as (before, after):
        audio = UserAudioRawFrame(
            audio=b"\x00\x00" * 160, sample_rate=16000, num_channels=1, user_id="session-user"
        )
        await send(before, after, audio)
        clients.last.emit(segment("hi", "S1"))

        (frame,) = await after.wait_for(TranscriptionFrame)

    assert frame.text == "hi"
    assert frame.speaker.label == "S1"
    assert frame.user_id == "session-user"


@pytest.mark.asyncio
async def test_segment_without_speaker_has_no_label(clients):
    service = _service(settings=SpeechmaticsSTTService.Settings(speaker_format="{speaker}: {text}"))
    async with started(service) as (_, after):
        clients.last.emit(segment("hi", final=False))

        (frame,) = await after.wait_for(InterimTranscriptionFrame)

    assert frame.text == "hi"
    assert frame.speaker is None


@pytest.mark.asyncio
async def test_segment_applies_speaker_format(clients):
    service = _service(settings=SpeechmaticsSTTService.Settings(speaker_format="{speaker}: {text}"))
    async with started(service) as (_, after):
        clients.last.emit(segment("hi", "S1"))

        (frame,) = await after.wait_for(TranscriptionFrame)

    assert frame.text == "S1: hi"


@pytest.mark.asyncio
async def test_deprecated_speaker_active_format_still_formats_and_warns(clients):
    """The deprecated format keeps its own placeholders and wins over speaker_format."""
    with pytest.warns(DeprecationWarning, match="speaker_active_format"):
        service = _service(
            settings=SpeechmaticsSTTService.Settings(
                speaker_format="{speaker}: {text}",
                speaker_active_format="@{speaker_id}: {text}",
            )
        )
    async with started(service) as (_, after):
        clients.last.emit(segment("hi", "S1"))

        (frame,) = await after.wait_for(TranscriptionFrame)

    assert frame.text == "@S1: hi"
    assert frame.speaker.label == "S1"


@pytest.mark.asyncio
async def test_update_speaker_format_applies_without_reconnect(clients):
    service = _service()
    async with started(service) as (before, after):
        await send(
            before,
            after,
            STTUpdateSettingsFrame(
                delta=SpeechmaticsSTTService.Settings(speaker_format="{speaker}: {text}")
            ),
        )
        clients.last.emit(segment("hi", "S1"))

        (frame,) = await after.wait_for(TranscriptionFrame)

        assert frame.text == "S1: hi"
        assert len(clients.clients) == 1
        assert not clients.last.disconnected


@pytest.mark.asyncio
async def test_update_deprecated_speaker_active_format_warns_without_reconnect(clients):
    service = _service()
    async with started(service) as (before, after):
        with pytest.warns(DeprecationWarning, match="speaker_active_format"):
            await send(
                before,
                after,
                STTUpdateSettingsFrame(
                    delta=SpeechmaticsSTTService.Settings(
                        speaker_active_format="@{speaker_id}: {text}"
                    )
                ),
            )

        assert service.settings.speaker_active_format == "@{speaker_id}: {text}"
        assert len(clients.clients) == 1
        assert not clients.last.disconnected


# ---------------------------------------------------------------------------
# Connect, reconnect and server errors. The reconnect runs inside
# STTService's reconnect cycle, which buffers and replays audio for the whole call.
# ---------------------------------------------------------------------------


def _error_texts(before: Capture) -> list[str]:
    return [frame.error for frame in before.of(ErrorFrame)]


@pytest.mark.asyncio
async def test_reconnect_retries_until_success(clients, backoffs):
    """A transient drop is retried, so one failure doesn't deafen the session."""
    drop = ConnectionError("WebSocket connection error: timed out")
    clients.outcomes = [drop, drop, drop, None]
    service = _service()

    async with started(service) as (before, _):
        await until(lambda: len(clients.clients) == 4)
        await settle()

        assert len(clients.clients) == 4
        assert service.is_usable
        assert len(before.of(ErrorFrame)) == 1  # only the initial connect is reported


@pytest.mark.asyncio
async def test_reconnect_reports_a_permanent_error_once_attempts_are_exhausted(clients, backoffs):
    """Exhausting the bounded retries is reported as permanent, leaving the service
    unusable instead of silently dropping audio into no client."""
    drop = ConnectionError("WebSocket connection error: timed out")
    clients.outcomes = [drop] * (1 + SpeechmaticsSTTService.RECONNECT_MAX_ATTEMPTS)
    service = _service()

    async with started(service) as (before, _):
        await before.wait_for(ErrorFrame, 2)
        await settle()

        assert len(clients.clients) == 1 + SpeechmaticsSTTService.RECONNECT_MAX_ATTEMPTS
        assert "failed to reconnect" in _error_texts(before)[-1]
        assert not service.is_usable


@pytest.mark.asyncio
async def test_reconnect_does_not_back_off_after_the_final_attempt(clients, backoffs):
    """The backoff sleeps between attempts, never after the last one."""
    drop = ConnectionError("WebSocket connection error: timed out")
    clients.outcomes = [drop] * (1 + SpeechmaticsSTTService.RECONNECT_MAX_ATTEMPTS)

    async with started(_service()) as (before, _):
        await before.wait_for(ErrorFrame, 2)

        assert backoffs == list(range(1, SpeechmaticsSTTService.RECONNECT_MAX_ATTEMPTS))


@pytest.mark.asyncio
async def test_reconnect_stops_when_the_session_is_rejected(clients, backoffs):
    """A rejected session won't clear on retry, so the loop stops at once."""
    clients.outcomes = [None, AuthenticationError("bad key")]
    service = _service()

    async with started(service) as (before, _):
        clients.last.emit({"message": "Error", "type": "session_timeout"})
        await until(lambda: any("rejected the session" in t for t in _error_texts(before)))
        await settle()

        assert len(clients.clients) == 2
        assert not service.is_usable


@pytest.mark.asyncio
async def test_cancel_during_the_reconnect_backoff_stops_reconnecting(clients, monkeypatch):
    """A cancel that lands while a reconnect waits out its backoff leaves the service
    closed: no session is opened after it."""
    backoffs = []

    def slow_backoff(attempt):
        backoffs.append(attempt)
        return 0.2

    monkeypatch.setattr("pipecat.services.speechmatics.stt.exponential_backoff_time", slow_backoff)
    clients.outcomes = [None, ConnectionError("timed out")]

    async with started(_service()) as (before, _):
        clients.last.emit({"message": "Error", "type": "session_timeout"})
        await until(lambda: backoffs)
        await before.process_frame(CancelFrame(), FrameDirection.DOWNSTREAM)
        # Past the backoff, when the next attempt would have connected.
        await asyncio.sleep(0.3)

        assert len(clients.clients) == 2


@pytest.mark.asyncio
async def test_initial_rejection_is_not_retried(clients, backoffs):
    """A rejected session on the initial connect is permanent: no reconnect cycle runs,
    so the session isn't torn down for one either."""
    clients.outcomes = [AuthenticationError("bad key")]
    service = _service()
    disconnects = []

    @service.event_handler("on_disconnected")
    async def on_disconnected(service):
        disconnects.append(service)

    async with started(service) as (before, _):
        await settle()

        assert len(clients.clients) == 1
        assert disconnects == []
        assert "rejected the session" in _error_texts(before)[0]
        assert not service.is_usable


@pytest.mark.asyncio
async def test_initial_transient_failure_retries_in_the_background(clients, backoffs):
    """A transient failure on the initial connect retries without holding up the start:
    the StartFrame gets through while the retry is still connecting."""
    retry_connecting = asyncio.Event()
    clients.outcomes = [ConnectionError("timed out"), retry_connecting]

    async with started(_service()):
        await until(lambda: len(clients.clients) == 2)


@pytest.mark.asyncio
async def test_server_error_rejecting_the_request_is_permanent(clients, backoffs):
    """A server Error that rejects the request would fail a fresh session the same way,
    so it is reported as permanent and not reconnected."""
    service = _service()
    async with started(service) as (before, _):
        clients.last.emit({"message": "Error", "type": "not_authorised", "reason": "no"})
        await before.wait_for(ErrorFrame)
        await settle()

        assert "not_authorised" in _error_texts(before)[0]
        assert not service.is_usable
        assert len(clients.clients) == 1


@pytest.mark.asyncio
async def test_server_error_ending_the_session_reconnects(clients, backoffs):
    """A server Error that only ends the session is recoverable: it is reported and a
    new session is opened in the background."""
    service = _service()
    async with started(service) as (before, _):
        first = clients.last
        first.emit({"message": "Error", "type": "session_timeout"})
        await before.wait_for(ErrorFrame)
        await until(lambda: len(clients.clients) == 2)

        assert first.disconnected
        assert service.is_usable


@pytest.mark.asyncio
async def test_reconnect_drops_messages_left_from_the_old_session(clients):
    """Messages the old session's consumer never handled aren't replayed into the next
    session by the consumer the reconnect starts."""
    after = Capture(hold="held")
    async with started(_service(), after) as (before, after):
        old = clients.last
        old.emit(segment("held"))
        await after.wait_for(TranscriptionFrame)
        old.emit(segment("stale 1"))
        old.emit(segment("stale 2"))

        await send(
            before,
            after,
            STTUpdateSettingsFrame(delta=SpeechmaticsSTTService.Settings(domain="finance")),
        )
        after.released.set()
        await settle()

        assert len(clients.clients) == 2
        assert [frame.text for frame in after.of(TranscriptionFrame)] == ["held"]


# ---------------------------------------------------------------------------
# Connection errors: a rejected credential is permanent, a drop is retried.
# ---------------------------------------------------------------------------


class _FakeResponse:
    def __init__(self, status_code: int):
        self.status_code = status_code


class _NewStyleInvalidStatus(Exception):
    """Shape of websockets>=13 InvalidStatus: status on `.response.status_code`.

    The status is left out of the message, so only the attribute can reveal it.
    """

    def __init__(self, status_code: int):
        self.response = _FakeResponse(status_code)
        super().__init__("server rejected WebSocket connection")


class _LegacyInvalidStatusCode(Exception):
    """Shape of legacy websockets InvalidStatusCode: status on `.status_code`."""

    def __init__(self, status_code: int):
        self.status_code = status_code
        super().__init__("server rejected WebSocket connection")


def _connection_error_with_status(status: int) -> ConnectionError:
    """A ConnectionError wrapping a handshake rejection, the way the SDK raises it."""
    try:
        raise _NewStyleInvalidStatus(status)
    except Exception as inner:
        try:
            raise ConnectionError("WebSocket connection error") from inner
        except ConnectionError as wrapped:
            return wrapped


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error",
    [
        _NewStyleInvalidStatus(401),
        _NewStyleInvalidStatus(403),
        _LegacyInvalidStatusCode(401),
        _LegacyInvalidStatusCode(403),
        _connection_error_with_status(401),
        ConnectionError("WebSocket connection error: server rejected connection: HTTP 403"),
    ],
    ids=["new-401", "new-403", "legacy-401", "legacy-403", "chained", "message"],
)
async def test_auth_rejection_is_permanent(clients, backoffs, error):
    """A 401/403 handshake rejection, found on the error, its chain or its message,
    stops the session instead of reconnecting forever."""
    clients.outcomes = [error]
    service = _service()

    async with started(service) as (before, _):
        await before.wait_for(ErrorFrame)
        await settle()

        (rejection,) = before.of(ErrorFrame)
        assert "rejected the credentials" in rejection.error
        assert not rejection.fatal
        assert not service.is_usable
        assert len(clients.clients) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error",
    [ConnectionError("WebSocket connection error: timed out"), _NewStyleInvalidStatus(500)],
    ids=["drop", "http-500"],
)
async def test_connection_failure_without_auth_status_stays_retryable(clients, backoffs, error):
    """A drop or a non-auth handshake status is reported but retried."""
    clients.outcomes = [error]
    service = _service()

    async with started(service) as (before, _):
        await until(lambda: len(clients.clients) == 2)

        (failure,) = before.of(ErrorFrame)
        assert "Error connecting" in failure.error
        assert service.is_usable


@pytest.mark.asyncio
async def test_unsupported_sample_rate_is_permanent(clients):
    """A rate the service doesn't accept fails every attempt the same way, so it stops
    the session with a permanent error before a client is built."""
    service = _service(sample_rate=24000)

    async with started(service) as (before, _):
        await before.wait_for(ErrorFrame)

        assert clients.clients == []
        assert "24000" in _error_texts(before)[0]
        assert not service.is_usable


@pytest.mark.asyncio
@pytest.mark.parametrize("rate", [8000, 16000])
async def test_supported_sample_rate_reaches_the_audio_format(clients, rate):
    """Both rates the service accepts reach the client's AudioFormat unchanged."""
    async with started(_service(sample_rate=rate)):
        assert clients.last.kwargs["audio_format"].sample_rate == rate


# ---------------------------------------------------------------------------
# Runtime settings updates: model / operating_point re-resolution
#
# A runtime update must fold `operating_point` (and `model`) back into `model`, or
# the reconnect it triggers rebuilds the same config.
# ---------------------------------------------------------------------------


async def _update(clients, service, delta) -> FakeAgentClient:
    """Start the service, apply a settings update and return the latest client."""
    async with started(service) as (before, after):
        await send(before, after, STTUpdateSettingsFrame(delta=delta))
        return clients.last


@pytest.mark.asyncio
async def test_update_operating_point_reresolves_into_model(clients):
    """A runtime `operating_point` change updates `model` and the config reconnected with."""
    service = _service()

    with pytest.warns(DeprecationWarning):
        client = await _update(
            clients, service, SpeechmaticsSTTService.Settings(operating_point="linden-2")
        )

    assert service.settings.model == "linden-2"
    assert len(clients.clients) == 2
    assert client.kwargs["transcription_config"].model == "linden-2"


@pytest.mark.asyncio
async def test_update_operating_point_does_not_clash_with_resolved_model(clients):
    """After construction `model` holds the resolved name; a lone `operating_point`
    update wins on its own instead of clashing with it."""
    service = _service(settings=SpeechmaticsSTTService.Settings(model="linden-1"))

    with pytest.warns(DeprecationWarning):
        await _update(clients, service, SpeechmaticsSTTService.Settings(operating_point="linden-2"))

    assert service.settings.model == "linden-2"


@pytest.mark.asyncio
async def test_update_model_reresolves_into_model(clients):
    """A runtime `model` change takes effect in the config reconnected with."""
    service = _service()

    client = await _update(clients, service, SpeechmaticsSTTService.Settings(model="linden-2"))

    assert service.settings.model == "linden-2"
    assert client.kwargs["transcription_config"].model == "linden-2"


@pytest.mark.asyncio
async def test_update_reopens_a_rejected_service(clients):
    """A settings update that needs a reconnect gives a rejected service another chance."""
    clients.outcomes = [AuthenticationError("bad key")]
    service = _service()

    async with started(service) as (before, after):
        await before.wait_for(ErrorFrame)
        assert not service.is_usable

        await send(
            before,
            after,
            STTUpdateSettingsFrame(delta=SpeechmaticsSTTService.Settings(language=Language.ES)),
        )

        assert len(clients.clients) == 2
        assert clients.last.kwargs["transcription_config"].language == "es"
        assert service.is_usable


@pytest.mark.asyncio
async def test_update_unrelated_field_leaves_model_untouched(clients):
    """An update touching neither `model` nor `operating_point` doesn't re-resolve."""
    service = _service()

    await _update(clients, service, SpeechmaticsSTTService.Settings(domain="finance"))

    assert service.settings.model == "linden-1"
    assert service.settings.domain == "finance"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "model, wire_language, frame_language",
    [("linden-1", "en", Language.EN), ("linden-2", "multi", None)],
)
async def test_unset_language(clients, model, wire_language, frame_language):
    """Without a language, the request and the frames follow what the model accepts."""
    service = _service(settings=SpeechmaticsSTTService.Settings(language=None, model=model))

    async with started(service) as (_, after):
        client = clients.last
        assert client.kwargs["transcription_config"].language == wire_language

        client.emit(segment("Hello there."))
        [transcription] = await after.wait_for(TranscriptionFrame)

    assert transcription.language == frame_language
