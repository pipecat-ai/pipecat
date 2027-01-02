#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Deepgram Flux STT against a fake Flux endpoint.

The WebSocket service talks to a local fake Flux server and the SageMaker one
to a fake BiDi session. Each test runs the service in a pipeline, plays the
endpoint's side of the Flux protocol and checks the frames the service pushes
and the messages it sends.
"""

import asyncio
import dataclasses
import json
import time
from contextlib import asynccontextmanager, contextmanager
from http import HTTPStatus
from unittest.mock import patch
from urllib.parse import parse_qs, urlsplit

import pytest
from loguru import logger
from websockets.asyncio.server import serve
from websockets.exceptions import ConnectionClosed, InvalidStatus

from pipecat.frames.frames import (
    DataFrame,
    EndFrame,
    ErrorFrame,
    Frame,
    InterimTranscriptionFrame,
    ProposedUserStartedSpeakingFrame,
    ProposedUserStoppedSpeakingFrame,
    STTUpdateSettingsFrame,
    TranscriptionFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineWorker
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.services.deepgram.flux.stt import DeepgramFluxSTTService
from pipecat.services.deepgram.flux.stt_base import (
    DeepgramFluxSTTSettings,
    FluxFatalError,
    language_to_deepgram_flux_language,
)
from pipecat.services.whisper.utils import extract_deepgram_probability
from pipecat.transcriptions.language import Language
from pipecat.turns.user_turn_strategies import (
    EagerUserTurnStrategies,
    ExternalUserTurnStrategies,
)
from pipecat.utils.errors import ErrorCategory
from pipecat.workers.runner import WorkerRunner

pytest.importorskip("aws_sdk_sagemaker_runtime_http2")

from aws_sdk_sagemaker_runtime_http2.models import (  # noqa: E402
    ResponsePayloadPart,
    ResponseStreamEventPayloadPart,
)

from pipecat.services.deepgram.flux.sagemaker.stt import (  # noqa: E402
    DeepgramFluxSageMakerSTTService,
)


def _turn_info(event: str, **extra) -> dict:
    """Build a TurnInfo message."""
    return {"type": "TurnInfo", "event": event, "transcript": "hello there", **extra}


def _configure(**fields) -> dict:
    return {"type": "Configure", **fields}


def _configures(messages: list[dict]) -> list[dict]:
    return [m for m in messages if m["type"] == "Configure"]


async def _eventually(condition, timeout: float = 2.0):
    deadline = time.monotonic() + timeout
    while not condition():
        if time.monotonic() > deadline:
            raise AssertionError("condition not met in time")
        await asyncio.sleep(0.01)


@contextmanager
def _warnings():
    """Collect the warnings logged while the block runs."""
    messages = []
    handler = logger.add(lambda m: messages.append(m.record["message"]), level="WARNING")
    try:
        yield messages
    finally:
        logger.remove(handler)


def _unsupported_updates(warnings: list[str]) -> list[str]:
    return [w for w in warnings if "is not currently supported" in w]


class _FakeFlux:
    """A local Deepgram Flux WebSocket endpoint.

    Confirms each connection with ``Connected``, adding the fields in
    ``connected``, and records the JSON messages received on it. With
    ``refusal`` it refuses every handshake with HTTP 400, giving the reason in
    the ``dg-error`` header as Deepgram does.
    """

    def __init__(self, refusal: str | None = None, connected: dict | None = None):
        self.refusal = refusal
        self.connected = connected or {}
        self.connections = []
        self.received: list[list[dict]] = []
        self.events: list[tuple[str, int]] = []

    async def process_request(self, connection, request):
        if self.refusal is None:
            return None
        response = connection.respond(HTTPStatus.BAD_REQUEST, "Bad Request\n")
        response.headers["dg-error"] = self.refusal
        return response

    async def handle(self, websocket):
        index = len(self.connections)
        self.connections.append(websocket)
        self.received.append([])
        self.events.append(("open", index))
        try:
            connected = {"type": "Connected", "request_id": "test", **self.connected}
            await websocket.send(json.dumps(connected))
            async for message in websocket:
                if isinstance(message, str):
                    self.received[index].append(json.loads(message))
        except ConnectionClosed:
            pass
        finally:
            self.events.append(("close", index))

    async def send(self, message: dict):
        """Send a message on the latest connection."""
        await self.connections[-1].send(json.dumps(message))

    def drop(self):
        """Drop the latest connection without a closing handshake."""
        self.connections[-1].transport.abort()

    def query(self, index: int) -> dict[str, list[str]]:
        return parse_qs(urlsplit(self.connections[index].request.path).query)


class _FakeBidiSession:
    """A SageMaker BiDi session with a fake Flux endpoint behind it."""

    def __init__(self, events: list[tuple[str, int]], index: int, confirm: bool, open_delay: float):
        self.is_active = False
        # Every message the service sends, whether or not the session is active.
        self.attempts: list[dict] = []
        self.received: list[dict] = []
        self.events = events
        self.index = index
        self.confirm = confirm
        self.open_delay = open_delay
        self.responses: asyncio.Queue = asyncio.Queue()

    async def start_session(self):
        await asyncio.sleep(self.open_delay)
        self.is_active = True
        self.events.append(("open", self.index))
        if self.confirm:
            await self.send({"type": "Connected", "request_id": "test"})

    async def close_session(self):
        self.is_active = False
        self.events.append(("close", self.index))
        self.end()

    async def send_audio_chunk(self, audio: bytes):
        pass

    async def send_json(self, data: dict):
        self.attempts.append(data)
        if not self.is_active:
            raise RuntimeError("session is closed")
        self.received.append(data)

    async def receive_response(self):
        response, last = await self.responses.get()
        if last:
            self.is_active = False
        return response

    async def send(self, message: dict, last: bool = False):
        """Send a message to the service; with ``last`` the session ends with it."""
        payload = json.dumps(message).encode("utf-8")
        part = ResponseStreamEventPayloadPart(value=ResponsePayloadPart(bytes_=payload))
        await self.responses.put((part, last))

    def end(self):
        """End the response stream."""
        self.responses.put_nowait((None, False))


class _FakeSageMaker:
    """Stands in for ``SageMakerBidiClient``, opening a fake session per connection."""

    def __init__(self, confirm: bool = True, open_delay: float = 0):
        self.confirm = confirm
        self.open_delay = open_delay
        self.sessions: list[_FakeBidiSession] = []
        self.queries: list[str] = []
        self.events: list[tuple[str, int]] = []

    def __call__(self, **kwargs):
        session = _FakeBidiSession(self.events, len(self.sessions), self.confirm, self.open_delay)
        self.sessions.append(session)
        self.queries.append(kwargs["model_query_string"])
        return session

    @property
    def received(self) -> list[list[dict]]:
        return [session.received for session in self.sessions]

    async def send(self, message: dict):
        """Send a message on the latest session."""
        await self.sessions[-1].send(message)

    def query(self, index: int) -> dict[str, list[str]]:
        return parse_qs(self.queries[index])


class _Recorder(FrameProcessor):
    """Records the frames that pass through it in one direction."""

    def __init__(self, direction: FrameDirection):
        super().__init__(enable_direct_mode=True)
        self.direction = direction
        self.frames: list[Frame] = []

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        if direction == self.direction:
            self.frames.append(frame)
        await self.push_frame(frame, direction)


class _Marker(DataFrame):
    """Passes through the service once it has handled every frame queued before it."""


class _Session:
    """A Flux service running in a pipeline, with what it pushes and reports."""

    def __init__(self, service, wait_connected: bool):
        self.service = service
        self.wait_connected = wait_connected
        self.up = _Recorder(FrameDirection.UPSTREAM)
        self.down = _Recorder(FrameDirection.DOWNSTREAM)
        self.connections = 0
        self.connection_errors: list[str] = []
        self.syncs = 0
        self.worker = PipelineWorker(
            Pipeline([self.up, service, self.down]),
            cancel_on_idle_timeout=False,
            enable_rtvi=False,
        )
        self.runner = WorkerRunner(handle_sigint=False)
        self.run_task: asyncio.Task | None = None

        @service.event_handler("on_connected")
        async def on_connected(service):
            self.connections += 1

        @service.event_handler("on_connection_error")
        async def on_connection_error(service, error):
            self.connection_errors.append(error)

    async def __aenter__(self):
        started = asyncio.Event()

        @self.worker.event_handler("on_pipeline_started")
        async def on_pipeline_started(worker, frame):
            started.set()

        await self.runner.add_workers(self.worker)
        self.run_task = asyncio.create_task(self.runner.run())
        await asyncio.wait_for(started.wait(), 5)
        if self.wait_connected:
            await _eventually(lambda: self.connections == 1)
        return self

    async def __aexit__(self, *args):
        assert self.run_task is not None
        await self.worker.queue_frame(EndFrame())
        try:
            await asyncio.wait_for(self.run_task, 10)
        except TimeoutError:
            await self.runner.cancel()
            raise

    @property
    def errors(self) -> list[ErrorFrame]:
        return [f for f in self.up.frames if isinstance(f, ErrorFrame)]

    @property
    def interims(self) -> list[InterimTranscriptionFrame]:
        return [f for f in self.down.frames if isinstance(f, InterimTranscriptionFrame)]

    @property
    def transcriptions(self) -> list[tuple[str, bool]]:
        frames = [f for f in self.down.frames if isinstance(f, TranscriptionFrame)]
        return [(f.text, f.finalized) for f in frames]

    def proposals(self, direction: FrameDirection = FrameDirection.DOWNSTREAM) -> list[type]:
        """The turn proposals broadcast, in the frames gone one way."""
        frames = self.down.frames if direction == FrameDirection.DOWNSTREAM else self.up.frames
        proposals = (ProposedUserStartedSpeakingFrame, ProposedUserStoppedSpeakingFrame)
        return [type(f) for f in frames if isinstance(f, proposals)]

    async def queue_frame(self, frame: Frame):
        await self.worker.queue_frame(frame)

    async def flush(self):
        """Wait until the service has handled every frame queued so far."""
        marker = _Marker()
        await self.worker.queue_frame(marker)
        await _eventually(lambda: marker in self.down.frames)

    async def update(self, **fields):
        """Change settings mid-session, as an application does."""
        await self.queue_frame(STTUpdateSettingsFrame(delta=self.service.Settings(**fields)))
        await self.flush()

    async def sync(self, endpoint):
        """Wait until the service has handled every message the endpoint sent so far."""
        self.syncs += 1
        text = f"(sync {self.syncs})"
        await endpoint.send(_turn_info("Update", transcript=text))
        await _eventually(lambda: text in [f.text for f in self.interims])


@asynccontextmanager
async def _websocket_service(endpoint: _FakeFlux | None, **kwargs):
    server = endpoint or _FakeFlux()
    async with serve(server.handle, "127.0.0.1", 0, process_request=server.process_request) as s:
        url = f"ws://127.0.0.1:{s.sockets[0].getsockname()[1]}"
        yield server, DeepgramFluxSTTService(api_key="test-key", url=url, **kwargs)


@asynccontextmanager
async def _sagemaker_service(endpoint: _FakeSageMaker | None, **kwargs):
    sagemaker = endpoint or _FakeSageMaker()
    with patch("pipecat.services.deepgram.flux.sagemaker.stt.SageMakerBidiClient", new=sagemaker):
        yield (
            sagemaker,
            DeepgramFluxSageMakerSTTService(
                endpoint_name="test-endpoint", region="us-east-2", **kwargs
            ),
        )


_TRANSPORTS = {"websocket": _websocket_service, "sagemaker": _sagemaker_service}


@asynccontextmanager
async def _flux(transport="websocket", *, endpoint=None, wait_connected=True, **kwargs):
    """Run a Flux service against a fake endpoint, yielding the endpoint and the session."""
    async with _TRANSPORTS[transport](endpoint, **kwargs) as (endpoint, service):
        async with _Session(service, wait_connected) as session:
            yield endpoint, session


# ---------------------------------------------------------------------------
# Configure
#
# Flux caps the number of un-acked Configure messages, so the service keeps at
# most one in flight and coalesces the updates made meanwhile.
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_settings_update_is_sent_as_configure():
    async with _flux() as (server, session):
        await session.update(eot_threshold=0.8)
        await _eventually(lambda: server.received[0])

        assert server.received[0] == [_configure(thresholds={"eot_threshold": 0.8})]


@pytest.mark.asyncio
async def test_updates_made_while_a_configure_is_in_flight_are_coalesced():
    async with _flux() as (server, session):
        await session.update(eot_threshold=0.1)
        await _eventually(lambda: len(server.received[0]) == 1)

        await session.update(eager_eot_threshold=0.2)
        await session.update(eager_eot_threshold=0.9)
        await session.sync(server)
        assert len(server.received[0]) == 1

        # The ack sends the coalesced update, built from the current settings.
        await server.send({"type": "ConfigureSuccess"})
        await _eventually(lambda: len(server.received[0]) == 2)

        # That Configure is in flight in turn, so the next update waits for its ack.
        await session.update(eot_timeout_ms=3000)
        await session.sync(server)
        assert len(server.received[0]) == 2

        await server.send({"type": "ConfigureSuccess"})
        await _eventually(lambda: len(server.received[0]) == 3)

        assert server.received[0] == [
            _configure(thresholds={"eot_threshold": 0.1}),
            _configure(thresholds={"eager_eot_threshold": 0.9}),
            _configure(thresholds={"eot_timeout_ms": 3000}),
        ]


@pytest.mark.asyncio
async def test_a_rejected_configure_sends_the_coalesced_update_and_pushes_an_error():
    async with _flux() as (server, session):
        await session.update(eot_threshold=0.5)
        await _eventually(lambda: len(server.received[0]) == 1)
        await session.update(eager_eot_threshold=0.3)

        await server.send({"type": "ConfigureFailure", "error_code": "bad", "description": "nope"})
        await _eventually(lambda: len(server.received[0]) == 2 and session.errors)

        assert server.received[0][1] == _configure(thresholds={"eager_eot_threshold": 0.3})
        assert [e.error for e in session.errors] == ["Configure rejected: [bad] nope"]


class _Clock:
    """Monotonic time that a test can move forward."""

    def __init__(self):
        self.offset = 0.0

    def monotonic(self) -> float:
        return time.monotonic() + self.offset


@pytest.mark.asyncio
async def test_a_configure_never_acked_stops_holding_updates_back():
    clock = _Clock()
    with patch("pipecat.services.deepgram.flux.stt_base.time", clock):
        async with _flux() as (server, session):
            await session.update(eot_threshold=0.8)
            await _eventually(lambda: len(server.received[0]) == 1)

            # An in-flight Configure is trusted for five seconds.
            clock.offset = 6
            await session.update(eager_eot_threshold=0.3)
            await _eventually(lambda: len(server.received[0]) == 2)

            assert server.received[0][1] == _configure(thresholds={"eager_eot_threshold": 0.3})


@pytest.mark.asyncio
async def test_an_ack_after_the_session_ended_drops_the_coalesced_update():
    async with _flux("sagemaker") as (sagemaker, session):
        await session.update(eot_threshold=0.8)
        await session.update(eager_eot_threshold=0.3)
        await sagemaker.send(_turn_info("StartOfTurn"))

        # The session ends with the ack. Ending it ends the turn too, so the
        # turn's transcript shows the ack has been handled.
        await sagemaker.sessions[0].send({"type": "ConfigureSuccess"}, last=True)
        await _eventually(lambda: session.transcriptions)

        assert sagemaker.received[0] == [_configure(thresholds={"eot_threshold": 0.8})]
        assert session.errors == []


@pytest.mark.asyncio
async def test_a_stray_ack_is_ignored():
    async with _flux() as (server, session):
        await server.send({"type": "ConfigureSuccess"})
        await session.sync(server)

        # Nothing is left in flight, so the next update goes out at once.
        await session.update(eot_threshold=0.8)
        await _eventually(lambda: server.received[0])

        assert server.received[0] == [_configure(thresholds={"eot_threshold": 0.8})]
        assert session.errors == []


@pytest.mark.asyncio
async def test_a_new_connection_does_not_wait_for_the_old_ones_configure():
    async with _flux() as (server, session):
        await session.update(eot_threshold=0.8)
        await _eventually(lambda: len(server.received[0]) == 1)
        await session.update(eager_eot_threshold=0.3)

        # The connection drops with a Configure in flight and another waiting.
        server.drop()
        await _eventually(lambda: session.connections == 2)
        await session.update(eot_timeout_ms=3000)
        await _eventually(lambda: server.received[1])

        assert server.received[1] == [_configure(thresholds={"eot_timeout_ms": 3000})]


# ---------------------------------------------------------------------------
# Settings
#
# Every setting reaches Flux one way: sent over the live connection
# (Configure), applied by reconnecting, applied locally, or reported as
# unsupported. The tests run with the multilingual model, the only one that
# takes language hints.
# ---------------------------------------------------------------------------

_MULTI = DeepgramFluxSTTSettings(model="flux-general-multi")

# A new value for each setting sent with Configure, and what the message carries.
_CONFIGURED = {
    "eager_eot_threshold": (0.3, {"thresholds": {"eager_eot_threshold": 0.3}}),
    "eot_threshold": (0.9, {"thresholds": {"eot_threshold": 0.9}}),
    "eot_timeout_ms": (3000, {"thresholds": {"eot_timeout_ms": 3000}}),
    "keyterm": (["Pipecat"], {"keyterms": ["Pipecat"]}),
    "language_hints": ([Language.ES], {"language_hints": ["es"]}),
    "numerals": (True, {"numerals": True}),
    "profanity_filter": (True, {"profanity_filter": True}),
    "redact_usage": (True, {"redact_usage": True}),
}
# Flux reads these only from the connection URL.
_RECONNECTING = {"model": "flux-general-en", "redact": "numbers"}
# Applied to results as they arrive.
_LOCAL = {"min_confidence": 0.5}
# Flux has no `language` parameter; `language_hints` covers multilingual input.
_UNSUPPORTED = {"language": Language.ES}


@pytest.mark.parametrize(
    "settings", [DeepgramFluxSTTService.Settings, DeepgramFluxSageMakerSTTService.Settings]
)
def test_every_setting_is_covered(settings):
    """The tests below cover every setting, so none can go unclassified."""
    fields = {f.name for f in dataclasses.fields(settings)} - {"extra"}

    assert fields == _CONFIGURED.keys() | _RECONNECTING.keys() | _LOCAL.keys() | _UNSUPPORTED.keys()


@pytest.mark.asyncio
@pytest.mark.parametrize("transport", _TRANSPORTS)
@pytest.mark.parametrize("field", _CONFIGURED)
async def test_a_configurable_setting_is_sent_over_the_live_connection(transport, field):
    value, message = _CONFIGURED[field]
    with _warnings() as warnings:
        async with _flux(transport, settings=_MULTI) as (endpoint, session):
            await session.update(**{field: value})
            await _eventually(lambda: _configures(endpoint.received[0]))

            assert _configures(endpoint.received[0]) == [_configure(**message)]
            assert len(endpoint.received) == 1

    assert _unsupported_updates(warnings) == []


@pytest.mark.asyncio
@pytest.mark.parametrize("transport", _TRANSPORTS)
@pytest.mark.parametrize("field", _RECONNECTING)
async def test_a_connection_setting_is_applied_by_reconnecting(transport, field):
    value = _RECONNECTING[field]
    with _warnings() as warnings:
        async with _flux(transport, settings=_MULTI) as (endpoint, session):
            await session.update(**{field: value})
            await _eventually(lambda: session.connections == 2)

            assert endpoint.query(1)[field] == [value]
            # The old connection closes before the new one opens.
            assert endpoint.events == [("open", 0), ("close", 0), ("open", 1)]
            assert [_configures(messages) for messages in endpoint.received] == [[], []]

    assert _unsupported_updates(warnings) == []


@pytest.mark.asyncio
@pytest.mark.parametrize("transport", _TRANSPORTS)
async def test_turning_redact_usage_off_reconnects(transport):
    """Flux keeps redact_usage on for the rest of a connection once it is enabled."""
    settings = DeepgramFluxSTTSettings(redact_usage=True)
    async with _flux(transport, settings=settings) as (endpoint, session):
        await session.update(redact_usage=False)
        await _eventually(lambda: session.connections == 2)

        assert endpoint.query(1)["redact_usage"] == ["false"]
        assert [_configures(messages) for messages in endpoint.received] == [[], []]


@pytest.mark.asyncio
@pytest.mark.parametrize("transport", _TRANSPORTS)
async def test_min_confidence_is_applied_to_results_as_they_arrive(transport):
    low = {"words": [{"word": "hello", "confidence": 0.3}]}
    high = {"words": [{"word": "hi", "confidence": 0.9}]}
    with _warnings() as warnings:
        async with _flux(transport) as (endpoint, session):
            await session.update(min_confidence=0.5)
            await endpoint.send(_turn_info("EndOfTurn", transcript="hello", **low))
            await endpoint.send(_turn_info("EndOfTurn", transcript="hi", **high))
            await _eventually(lambda: session.transcriptions)
            await session.sync(endpoint)

            assert session.transcriptions == [("hi", True)]
            assert endpoint.received[0] == []
            assert len(endpoint.received) == 1

    assert _unsupported_updates(warnings) == []


@pytest.mark.asyncio
@pytest.mark.parametrize("transport", _TRANSPORTS)
async def test_language_is_reported_as_unsupported(transport):
    with _warnings() as warnings:
        async with _flux(transport) as (endpoint, session):
            await session.update(language=Language.ES)

            assert endpoint.received[0] == []
            assert len(endpoint.received) == 1

    assert len(_unsupported_updates(warnings)) == 1
    assert "[language]" in _unsupported_updates(warnings)[0]


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_fatal_error_is_reported_with_its_flux_code():
    async with _flux() as (server, session):
        await server.send(
            {
                "type": "Error",
                "code": "UNPARSABLE_CLIENT_MESSAGE",
                "description": "Could not deserialize last text message",
            }
        )
        await _eventually(lambda: session.errors)

    error = session.errors[0]
    assert "UNPARSABLE_CLIENT_MESSAGE" in error.error
    assert "Could not deserialize last text message" in error.error
    assert isinstance(error.exception, FluxFatalError)
    assert error.exception.code == "UNPARSABLE_CLIENT_MESSAGE"
    # Flux reports it over the connection rather than as an HTTP status, and a
    # retry can't clear it, so the service stops taking work.
    assert error.category == ErrorCategory.INVALID_REQUEST
    assert not session.service.is_usable


@pytest.mark.asyncio
async def test_an_unrecognized_fatal_error_code_falls_back_to_the_default_classification():
    async with _flux() as (server, session):
        await server.send({"type": "Error", "code": "SOMETHING_NEW", "description": "boom"})
        await _eventually(lambda: session.errors)

    assert session.errors[0].category == ErrorCategory.UNKNOWN
    assert session.service.is_usable


@pytest.mark.asyncio
async def test_an_unconfirmed_session_is_treated_as_a_rejected_request():
    """An endpoint that never confirms the session fails instead of hanging.

    A silent endpoint means the settings were rejected, not that it was slow.
    """
    endpoint = _FakeSageMaker(confirm=False)
    async with _flux(
        "sagemaker", endpoint=endpoint, wait_connected=False, connection_timeout=0.05
    ) as (_, session):
        await _eventually(lambda: session.errors)

    error = session.errors[0]
    assert "did not confirm the connection" in error.error
    assert error.category == ErrorCategory.INVALID_REQUEST
    assert not session.service.is_usable
    assert session.connections == 0


@pytest.mark.asyncio
async def test_a_session_slower_to_open_than_the_connection_timeout_fails():
    """A SageMaker session that doesn't open within ``connection_timeout`` fails."""
    endpoint = _FakeSageMaker(open_delay=3)
    async with _flux(
        "sagemaker", endpoint=endpoint, wait_connected=False, connection_timeout=0.05
    ) as (_, session):
        await _eventually(lambda: session.errors)

    error = session.errors[0]
    assert "SageMaker session did not open within 0.05s" in error.error
    assert error.category == ErrorCategory.INVALID_REQUEST
    assert not session.service.is_usable
    assert session.connections == 0


@pytest.mark.asyncio
async def test_refused_handshake_reports_deepgram_reason():
    """Deepgram's reason for refusing the handshake reaches the error and the event."""
    reason = "eager_eot_threshold cannot be greater than eot_threshold."
    endpoint = _FakeFlux(refusal=reason)
    async with _flux(endpoint=endpoint, wait_connected=False) as (_, session):
        await _eventually(lambda: session.errors and session.connection_errors)

    expected = f"Deepgram refused the connection (HTTP 400): {reason}"
    assert session.errors[0].error == expected
    assert isinstance(session.errors[0].exception, InvalidStatus)
    assert session.connection_errors[0] == expected


@pytest.mark.asyncio
async def test_force_end_turn_losing_the_race_is_not_an_error():
    """Flux may have ended the turn already; that warning is routine, not a failure."""
    async with _flux(vad_force_turn_endpoint=True) as (server, session):
        await server.send(
            {
                "type": "Warning",
                "code": "FORCE_END_TURN_NO_ACTIVE_TURN",
                "description": "No active turn to end",
            }
        )
        await session.sync(server)

        assert session.errors == []
        assert session.transcriptions == []


@pytest.mark.asyncio
async def test_unrecognized_warning_is_not_an_error():
    """Warnings never interrupt the stream, so none of them push an error."""
    async with _flux() as (server, session):
        await server.send({"type": "Warning", "code": "SOMETHING_NEW", "description": "new"})
        await session.sync(server)

        assert session.errors == []


# ---------------------------------------------------------------------------
# Turn strategies and transcripts
# ---------------------------------------------------------------------------


def test_flux_recommends_external_strategies_by_default():
    service = DeepgramFluxSTTService(api_key="test-key")
    strategies = service.service_metadata_frame().user_turn_strategies

    assert isinstance(strategies, ExternalUserTurnStrategies)
    assert not isinstance(strategies, EagerUserTurnStrategies)
    # Flux reports no prediction without a threshold, so none is asked for.
    assert service.settings.eager_eot_threshold is None


def test_flux_recommends_eager_strategies_and_asks_for_predictions():
    service = DeepgramFluxSTTService(api_key="test-key", enable_eager_end_of_turn=True)

    assert isinstance(
        service.service_metadata_frame().user_turn_strategies, EagerUserTurnStrategies
    )
    assert service.settings.eager_eot_threshold == 0.5


def test_flux_keeps_a_configured_eager_threshold():
    service = DeepgramFluxSTTService(
        api_key="test-key",
        enable_eager_end_of_turn=True,
        settings=DeepgramFluxSTTService.Settings(eager_eot_threshold=0.8),
    )

    assert service.settings.eager_eot_threshold == 0.8


def test_flux_rejects_eager_end_of_turn_with_vad_force_turn_endpoint():
    with pytest.raises(ValueError, match="enable_eager_end_of_turn"):
        DeepgramFluxSTTService(
            api_key="test-key",
            vad_force_turn_endpoint=True,
            enable_eager_end_of_turn=True,
        )


@pytest.mark.asyncio
async def test_update_pushes_interim_transcription():
    message = _turn_info("Update", transcript="so I was thinking")
    async with _flux() as (server, session):
        await server.send(message)
        await _eventually(lambda: session.interims)

    frame = session.interims[0]
    assert frame.text == "so I was thinking"
    assert frame.language == Language.EN
    assert frame.result == message


@pytest.mark.asyncio
async def test_empty_update_pushes_nothing():
    async with _flux() as (server, session):
        await server.send(_turn_info("Update", transcript=""))
        await session.sync(server)

    assert [f.text for f in session.interims] == ["(sync 1)"]


@pytest.mark.asyncio
@pytest.mark.parametrize("transport", _TRANSPORTS)
async def test_the_transcription_probability_is_the_mean_word_confidence(transport):
    """end_of_turn_confidence is about the turn ending, not the words."""
    words = [{"word": "hello", "confidence": 0.5}, {"word": "there", "confidence": 1.0}]
    async with _flux(transport) as (endpoint, session):
        await endpoint.send(_turn_info("EndOfTurn", words=words, end_of_turn_confidence=0.9))
        await _eventually(lambda: session.transcriptions)

    [frame] = [f for f in session.down.frames if isinstance(f, TranscriptionFrame)]
    assert extract_deepgram_probability(frame) == 0.75


@pytest.mark.asyncio
async def test_flux_turn_detection_proposes_both_turn_edges():
    """Flux's turn edges go to the external turn strategies."""
    async with _flux() as (server, session):
        await server.send(_turn_info("StartOfTurn"))
        await server.send(_turn_info("EndOfTurn", trigger="model"))
        await _eventually(lambda: len(session.proposals()) == 2)

    expected = [ProposedUserStartedSpeakingFrame, ProposedUserStoppedSpeakingFrame]
    assert session.proposals() == expected
    assert session.proposals(FrameDirection.UPSTREAM) == expected


# ---------------------------------------------------------------------------
# Turn detection by the pipeline (vad_force_turn_endpoint)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_vad_force_turn_endpoint_force_ends_turn_on_vad_stop():
    """The VAD stop signal asks Flux to finalize the audio sent so far."""
    async with _flux(vad_force_turn_endpoint=True) as (server, session):
        await server.send(_turn_info("StartOfTurn"))
        await session.sync(server)

        await session.queue_frame(VADUserStoppedSpeakingFrame())
        await _eventually(lambda: server.received[0])

        assert server.received[0] == [{"type": "ForceEndTurn"}]


@pytest.mark.asyncio
async def test_flux_turn_detection_ignores_vad_stop():
    """When Flux owns the turn, VAD must not cut it short."""
    async with _flux() as (server, session):
        await server.send(_turn_info("StartOfTurn"))
        await session.sync(server)

        await session.queue_frame(VADUserStoppedSpeakingFrame())
        await session.update(eot_threshold=0.8)
        await _eventually(lambda: server.received[0])

        assert server.received[0] == [_configure(thresholds={"eot_threshold": 0.8})]


@pytest.mark.asyncio
async def test_force_end_turn_is_inert_with_no_active_turn():
    """With no turn in progress there is nothing to finalize."""
    async with _flux(vad_force_turn_endpoint=True) as (server, session):
        await session.service.force_end_turn()
        await session.update(eot_threshold=0.8)
        await _eventually(lambda: server.received[0])

        assert server.received[0] == [_configure(thresholds={"eot_threshold": 0.8})]


@pytest.mark.asyncio
async def test_force_end_turn_is_inert_on_a_closed_session():
    """A closed session can't carry a ForceEndTurn."""
    async with _flux("sagemaker", vad_force_turn_endpoint=True) as (sagemaker, session):
        await sagemaker.send(_turn_info("StartOfTurn"))
        await session.sync(sagemaker)
        bidi = sagemaker.sessions[0]
        bidi.is_active = False

        await session.service.force_end_turn()

        assert bidi.attempts == []
        bidi.end()


@pytest.mark.asyncio
async def test_vad_force_turn_endpoint_suppresses_turn_proposals():
    """The service transcribes only: the configured strategies own the turn."""
    async with _flux(vad_force_turn_endpoint=True) as (server, session):
        await server.send(_turn_info("StartOfTurn"))
        await server.send(_turn_info("EndOfTurn", trigger="manual"))
        await session.sync(server)

    # The transcript still reaches the pipeline; only the proposals are dropped.
    assert session.transcriptions == [("hello there", True)]
    assert session.proposals() == []
    assert session.proposals(FrameDirection.UPSTREAM) == []


# ---------------------------------------------------------------------------
# Model versions and languages
#
# A model name may carry a version (`flux-general-multi-v1.5`); the bare name
# is served by whichever version Deepgram currently points it at.
# ---------------------------------------------------------------------------


_ENGLISH_MODELS = ["flux-general-en", "flux-general-en-v1.0", "flux-general-en-v1.5"]
_MULTILINGUAL_MODELS = ["flux-general-multi", "flux-general-multi-v1.0", "flux-general-multi-v1.5"]


@pytest.mark.asyncio
@pytest.mark.parametrize("transport", _TRANSPORTS)
@pytest.mark.parametrize("model", _ENGLISH_MODELS + _MULTILINGUAL_MODELS)
async def test_the_model_is_requested_as_named(transport, model):
    settings = DeepgramFluxSTTSettings(model=model)
    async with _flux(transport, settings=settings) as (endpoint, session):
        assert endpoint.query(0)["model"] == [model]


@pytest.mark.asyncio
@pytest.mark.parametrize("transport", _TRANSPORTS)
@pytest.mark.parametrize("model", _MULTILINGUAL_MODELS)
async def test_a_multilingual_model_sends_language_hints(transport, model):
    settings = DeepgramFluxSTTSettings(model=model, language_hints=[Language.ES, Language.ZH_CN])
    async with _flux(transport, settings=settings) as (endpoint, session):
        await session.update(language_hints=[Language.KO])
        await _eventually(lambda: _configures(endpoint.received[0]))

        assert endpoint.query(0)["language_hint"] == ["es", "zh-CN"]
        assert _configures(endpoint.received[0]) == [_configure(language_hints=["ko"])]


@pytest.mark.asyncio
@pytest.mark.parametrize("transport", _TRANSPORTS)
@pytest.mark.parametrize("model", _ENGLISH_MODELS)
async def test_an_english_model_drops_language_hints(transport, model):
    settings = DeepgramFluxSTTSettings(model=model, language_hints=[Language.ES])
    with _warnings() as warnings:
        async with _flux(transport, settings=settings) as (endpoint, session):
            await session.update(language_hints=[Language.KO])
            await session.sync(endpoint)

            assert "language_hint" not in endpoint.query(0)
            assert _configures(endpoint.received[0]) == []

    dropped = [w for w in warnings if "language_hints only supported" in w]
    assert len(dropped) == 2  # at connect, and for the update


@pytest.mark.asyncio
@pytest.mark.parametrize("transport", _TRANSPORTS)
@pytest.mark.parametrize(
    "model,detected,language",
    [(model, None, Language.EN) for model in _ENGLISH_MODELS]
    + [(model, None, None) for model in _MULTILINGUAL_MODELS]
    + [(model, "es", Language.ES) for model in _MULTILINGUAL_MODELS],
)
async def test_the_transcription_reports_the_model_language(transport, model, detected, language):
    """An English model is always English; a multilingual one reports what Flux detected."""
    turn = _turn_info("EndOfTurn", **({"languages": [detected]} if detected else {}))
    settings = DeepgramFluxSTTSettings(model=model)
    async with _flux(transport, settings=settings) as (endpoint, session):
        await endpoint.send(turn)
        await _eventually(lambda: session.transcriptions)

    [frame] = [f for f in session.down.frames if isinstance(f, TranscriptionFrame)]
    assert frame.language == language


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "model_info,logged",
    [
        ([{"uuid": "x", "name": "flux-general-en-v1.0"}], "flux-general-en-v1.0"),
        (None, "flux-general-en"),
        ([], "flux-general-en"),
        ([{"uuid": "x"}], "flux-general-en"),
        (["flux-general-en-v1.0"], "flux-general-en"),
    ],
)
async def test_the_connection_logs_the_model_flux_reports_serving(model_info, logged):
    """Without usable ``model_info``, the configured model is logged instead."""
    connected = {} if model_info is None else {"model_info": model_info}
    messages = []
    handler = logger.add(lambda m: messages.append(m.record["message"]), level="INFO")
    try:
        async with _flux(endpoint=_FakeFlux(connected=connected)) as (_, session):
            assert session.connections == 1
    finally:
        logger.remove(handler)

    [message] = [m for m in messages if "Connected to Flux" in m]
    assert f"model='{logged}'" in message


@pytest.mark.parametrize(
    "language,code",
    [
        (Language.ZH_CN, "zh-CN"),
        (Language.ZH_TW, "zh-TW"),
        (Language.ZH_HK, "zh-HK"),
        (Language.ZH, "zh-CN"),
        (Language.YUE, "zh-HK"),
        (Language.NB, "no"),
        (Language.NL_BE, "nl-BE"),
        (Language.XH, "xh"),
        (Language.PL, "pl"),
        (Language.EN_GB, "en"),
    ],
)
def test_flux_language_codes(language, code):
    assert language_to_deepgram_flux_language(language) == code


# The languages flux-general-multi-v1.5 supports, as Deepgram's docs list them.
_FLUX_V1_5_CODES = (
    "af ar be bn bs bg ca zh-HK zh-CN hr cs da nl en et fi nl-BE fr gl de el gu he hi hu id it "
    "ja kn ko lv lt mk ms mr no fa pl pt ro ru sr sk sl es sv tl ta te th tr uk vi xh zu"
).split()


@pytest.mark.asyncio
async def test_every_multilingual_language_is_reported_and_hinted_as_flux_names_it():
    """Each language Flux detects comes back as the code Flux takes as a hint."""
    settings = DeepgramFluxSTTSettings(model="flux-general-multi-v1.5")
    messages = []
    handler = logger.add(lambda m: messages.append(m.record["message"]))
    try:
        async with _flux(settings=settings) as (server, session):
            for code in _FLUX_V1_5_CODES:
                await server.send(_turn_info("EndOfTurn", languages=[code]))
            await _eventually(lambda: len(session.transcriptions) == len(_FLUX_V1_5_CODES))

        frames = [f for f in session.down.frames if isinstance(f, TranscriptionFrame)]
        hints = [language_to_deepgram_flux_language(f.language) for f in frames]
    finally:
        logger.remove(handler)

    assert hints == _FLUX_V1_5_CODES
    assert not any("not verified" in m or "Unmapped" in m for m in messages)
