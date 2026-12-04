#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""AssemblyAI STT on SageMaker against a fake endpoint."""

import asyncio
import json
from unittest.mock import patch
from urllib.parse import parse_qs

import pytest

pytest.importorskip("aws_sdk_sagemaker_runtime_http2")

from aws_sdk_sagemaker_runtime_http2.models import (  # noqa: E402
    ModelStreamError,
    ResponsePayloadPart,
    ResponseStreamEventModelStreamError,
    ResponseStreamEventPayloadPart,
)

from pipecat.frames.frames import (  # noqa: E402
    ErrorFrame,
    InputAudioRawFrame,
    TranscriptionFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.services.assemblyai.sagemaker import stt as sagemaker_stt  # noqa: E402
from pipecat.services.assemblyai.sagemaker.stt import (  # noqa: E402
    AssemblyAISageMakerSTTService,
)
from pipecat.services.aws.sagemaker.bidi_client import SageMakerBidiSessionError  # noqa: E402
from pipecat.tests.utils import SleepFrame, run_test  # noqa: E402
from pipecat.utils.asyncio.task_manager import TaskManager  # noqa: E402
from pipecat.utils.errors import ErrorCategory  # noqa: E402
from tests.frame_processor_helpers import frame_processor_setup  # noqa: E402

SAMPLE_RATE = 16000
# 50 ms of 16-bit mono audio at 16 kHz, the chunk the service sends.
CHUNK_BYTES = 1600


def _audio(ms: int, sample: bytes = b"\1\0") -> bytes:
    return sample * (SAMPLE_RATE * ms // 1000)


def _turn(transcript: str, *, final: bool, turn_order: int = 0) -> dict:
    return {
        "type": "Turn",
        "turn_order": turn_order,
        "turn_is_formatted": final,
        "end_of_turn": final,
        "transcript": transcript,
        "end_of_turn_confidence": 1.0,
        "words": [],
    }


# In FakeEndpoint.opening_messages, the session closing its stream.
END: dict = {}


class FakeEndpoint:
    """A SageMaker BiDi client backed by a fake AssemblyAI SageMaker endpoint.

    Each instance is one session. Like AssemblyAI's gateway, it answers
    ``ForceEndpoint`` with a final for ``final_transcript``, ``Terminate`` with
    ``Termination``, and closes the stream as a ``ModelStreamError`` after the
    ``Termination`` too.
    """

    sessions: list["FakeEndpoint"] = []
    # Raised by start_session, one per session, in order.
    start_failures: list[Exception] = []
    # Messages each session sends as it opens, one list per session, in order.
    opening_messages: list[list[dict]] = []
    final_transcript = "hello world"
    start_delay = 0.0
    # Whether the stream closes with the Termination. A real endpoint closes it
    # a few seconds later.
    close_on_terminate = True

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.is_active = False
        self.closed = False
        self.sent: list[bytes | dict] = []
        self._responses: asyncio.Queue = asyncio.Queue()
        FakeEndpoint.sessions.append(self)

    @property
    def query(self) -> dict[str, list[str]]:
        return parse_qs(self.kwargs["model_query_string"])

    @property
    def audio(self) -> bytes:
        return b"".join(item for item in self.sent if isinstance(item, bytes))

    @property
    def messages(self) -> list[dict]:
        return [item for item in self.sent if isinstance(item, dict)]

    async def start_session(self):
        if FakeEndpoint.start_delay:
            await asyncio.sleep(FakeEndpoint.start_delay)
        if FakeEndpoint.start_failures:
            raise FakeEndpoint.start_failures.pop(0)
        self.is_active = True
        self.push({"type": "Begin", "id": f"session-{len(self.sessions)}", "expires_at": 0})
        if FakeEndpoint.opening_messages:
            for message in FakeEndpoint.opening_messages.pop(0):
                if message is END:
                    self.end_stream()
                else:
                    self.push(message)

    async def send_audio_chunk(self, audio: bytes):
        assert self.is_active
        self.sent.append(audio)

    async def send_text(self, text: str):
        assert self.is_active
        message = json.loads(text)
        self.sent.append(message)
        if message["type"] == "ForceEndpoint":
            self.push(_turn(FakeEndpoint.final_transcript, final=True))
        elif message["type"] == "Terminate":
            self.push(
                {
                    "type": "Termination",
                    "audio_duration_seconds": 1.0,
                    "session_duration_seconds": 1.0,
                }
            )
            if FakeEndpoint.close_on_terminate:
                self.end_stream()

    async def receive_response(self):
        response = await self._responses.get()
        if isinstance(response, Exception):
            raise response
        return response

    async def close_session(self):
        self.closed = True
        self.is_active = False
        self._responses.put_nowait(None)

    def push(self, message: dict, *, completion_state: str | None = None):
        self.push_bytes(json.dumps(message).encode(), completion_state=completion_state)

    def push_bytes(self, payload: bytes, *, completion_state: str | None = None):
        part = ResponsePayloadPart(bytes_=payload, completion_state=completion_state)
        self._responses.put_nowait(ResponseStreamEventPayloadPart(value=part))

    def end_stream(self, error_code: int | None = None, error: str = ""):
        """Close the stream the way SageMaker reports it, after an Error if given."""
        if error_code is not None:
            self.push({"type": "Error", "error_code": error_code, "error": error})
        self._responses.put_nowait(
            ResponseStreamEventModelStreamError(value=ModelStreamError(message="closed"))
        )


@pytest.fixture
def endpoint():
    FakeEndpoint.sessions = []
    FakeEndpoint.start_failures = []
    FakeEndpoint.opening_messages = []
    FakeEndpoint.final_transcript = "hello world"
    FakeEndpoint.start_delay = 0.0
    FakeEndpoint.close_on_terminate = True
    with (
        patch.object(sagemaker_stt, "SageMakerBidiClient", new=FakeEndpoint),
        patch.object(sagemaker_stt, "exponential_backoff_time", new=lambda *a, **k: 0.0),
    ):
        yield FakeEndpoint


def _service(**kwargs) -> AssemblyAISageMakerSTTService:
    return AssemblyAISageMakerSTTService(
        endpoint_name="test-endpoint", region="us-east-1", **kwargs
    )


def _audio_frames(ms: int) -> list:
    frames = []
    for _ in range(ms // 20):
        frames.append(InputAudioRawFrame(audio=_audio(20), sample_rate=SAMPLE_RATE, num_channels=1))
        frames.append(SleepFrame(sleep=0.001))
    return frames


async def _settle():
    for _ in range(20):
        await asyncio.sleep(0)


async def _set_up(service: AssemblyAISageMakerSTTService):
    """Set the service up at 16 kHz outside a pipeline, opening its first session."""
    await service.setup(frame_processor_setup(TaskManager(), audio_in_sample_rate=SAMPLE_RATE))
    await _settle()


# ---------------------------------------------------------------------------
# Construction
# ---------------------------------------------------------------------------


def test_defaults_to_the_voice_agent_model_in_manual_mode():
    service = _service()

    assert service._settings.model == "assemblyai-stt-3-7-realtime-agent"
    assert service._manual_mode


def test_universal_3_6_pro_keeps_pipecat_turn_silences():
    service = _service(settings=AssemblyAISageMakerSTTService.Settings(model="universal-3-6-pro"))

    assert not service._manual_mode
    assert service._settings.min_turn_silence == 100
    assert service._settings.max_turn_silence == 100


def test_a_model_without_a_sagemaker_package_is_rejected():
    with pytest.raises(ValueError, match="isn't available on SageMaker"):
        _service(settings=AssemblyAISageMakerSTTService.Settings(model="universal-3-5-pro"))


@pytest.mark.parametrize(
    "field,value",
    [("speaker_labels", True), ("domain", "medical-v1"), ("voice_focus", "near-field")],
)
def test_features_outside_the_model_package_are_rejected(field, value):
    settings = AssemblyAISageMakerSTTService.Settings(mode="balanced", **{field: value})  # pyright: ignore[reportArgumentType]

    with pytest.raises(ValueError, match=f"{field} isn't available on SageMaker"):
        _service(settings=settings)


def test_speaker_labels_off_is_accepted():
    service = _service(settings=AssemblyAISageMakerSTTService.Settings(speaker_labels=False))

    assert service._settings.speaker_labels is False


# ---------------------------------------------------------------------------
# ModelQueryString
# ---------------------------------------------------------------------------


def test_query_string_carries_the_connection_parameters_with_spaces_as_percent_20():
    service = _service(
        settings=AssemblyAISageMakerSTTService.Settings(prompt="Transcribe a support call.")
    )
    service._sample_rate = SAMPLE_RATE

    query, deferred = service._model_query_string()

    assert "+" not in query
    assert "prompt=Transcribe%20a%20support%20call." in query
    params = parse_qs(query)
    assert params["sample_rate"] == ["16000"]
    assert params["encoding"] == ["pcm_s16le"]
    assert params["speech_model"] == ["assemblyai-stt-3-7-realtime-agent"]
    assert params["mode"] == ["manual"]
    assert deferred == {}


def test_a_query_string_too_long_for_sagemaker_moves_prompt_fields_to_update_configuration():
    keyterms = [f"term number {i}" for i in range(150)]
    service = _service(
        settings=AssemblyAISageMakerSTTService.Settings(
            keyterms_prompt=keyterms, prompt="Transcribe it.", agent_context="How can I help?"
        )
    )
    service._sample_rate = SAMPLE_RATE

    query, deferred = service._model_query_string()

    assert len(query) <= sagemaker_stt.MAX_MODEL_QUERY_STRING_CHARS
    params = parse_qs(query)
    assert not {"keyterms_prompt", "prompt", "agent_context"} & params.keys()
    assert params["speech_model"] == ["assemblyai-stt-3-7-realtime-agent"]
    assert deferred == {
        "keyterms_prompt": keyterms,
        "prompt": "Transcribe it.",
        "agent_context": "How can I help?",
    }


@pytest.mark.asyncio
async def test_deferred_fields_reach_the_session_before_any_audio(endpoint):
    keyterms = [f"term number {i}" for i in range(150)]
    service = _service(settings=AssemblyAISageMakerSTTService.Settings(keyterms_prompt=keyterms))

    await run_test(service, frames_to_send=_audio_frames(100))

    session = endpoint.sessions[0]
    assert "keyterms_prompt" not in session.query
    assert session.sent[0] == {"type": "UpdateConfiguration", "keyterms_prompt": keyterms}
    assert all(isinstance(item, bytes) for item in session.sent[1:-1])


@pytest.mark.asyncio
async def test_a_query_string_too_long_even_without_prompt_fields_opens_no_session(endpoint):
    service = _service()

    with patch.object(sagemaker_stt, "MAX_MODEL_QUERY_STRING_CHARS", 10):
        _, up = await run_test(service, frames_to_send=_audio_frames(40))

    errors = [f for f in up if isinstance(f, ErrorFrame)]
    assert "more than the 10 SageMaker accepts" in errors[0].error
    assert errors[0].category is ErrorCategory.INVALID_REQUEST
    assert endpoint.sessions == []
    assert not service.is_usable


# ---------------------------------------------------------------------------
# Streaming
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_vad_stop_ends_the_turn_with_its_final_transcript(endpoint):
    service = _service()

    down, up = await run_test(
        service,
        frames_to_send=[
            *_audio_frames(200),
            VADUserStoppedSpeakingFrame(),
            SleepFrame(sleep=0.05),
        ],
    )

    finals = [f for f in down if isinstance(f, TranscriptionFrame)]
    assert [(f.text, f.finalized) for f in finals] == [("hello world", True)]
    assert not [f for f in up if isinstance(f, ErrorFrame)]

    session = endpoint.sessions[0]
    assert session.kwargs["endpoint_name"] == "test-endpoint"
    assert session.kwargs["region"] == "us-east-1"
    assert session.kwargs["model_invocation_path"] == "v3/ws"
    assert session.query["mode"] == ["manual"]
    # Full 50 ms chunks, then the ForceEndpoint, then Terminate on the EndFrame.
    assert all(len(item) == CHUNK_BYTES for item in session.sent if isinstance(item, bytes))
    assert len(session.audio) == len(_audio(200))
    assert session.messages == [{"type": "ForceEndpoint"}, {"type": "Terminate"}]
    # The ModelStreamError that follows the Termination ends only this session.
    assert len(endpoint.sessions) == 1
    assert session.closed


@pytest.mark.asyncio
async def test_a_vad_stop_sends_the_audio_tail_before_the_force_endpoint(endpoint):
    service = _service()
    await _set_up(service)

    async for _ in service.run_stt(_audio(70)):
        pass
    await service._force_endpoint()

    session = endpoint.sessions[0]
    assert session.sent == [_audio(50), _audio(20), {"type": "ForceEndpoint"}]
    await service._disconnect()


@pytest.mark.asyncio
async def test_a_message_split_across_payload_parts_is_joined(endpoint):
    service = _service(vad_force_turn_endpoint=False)
    await _set_up(service)
    pushed = []

    async def push_frame(frame, direction=None):
        pushed.append(frame)

    service.push_frame = push_frame
    payload = json.dumps(_turn("split in two", final=True)).encode()
    endpoint.sessions[0].push_bytes(payload[:20], completion_state="PARTIAL")
    endpoint.sessions[0].push_bytes(payload[20:], completion_state="COMPLETE")
    await _settle()

    assert [f.text for f in pushed if isinstance(f, TranscriptionFrame)] == ["split in two"]
    await service._disconnect()


@pytest.mark.asyncio
async def test_audio_buffered_while_no_session_is_open_is_capped_at_one_second(endpoint):
    service = _service()
    service._sample_rate = SAMPLE_RATE
    service._chunk_size_bytes = CHUNK_BYTES

    async for _ in service.run_stt(_audio(2000, b"\1\0") + _audio(1000, b"\2\0")):
        pass

    # The newest second is kept.
    assert bytes(service._audio_buffer) == _audio(1000, b"\2\0")


@pytest.mark.asyncio
async def test_a_vad_stop_before_the_session_opens_ends_the_turn_there(endpoint):
    endpoint.start_delay = 0.05
    service = _service()
    await _set_up(service)

    async for _ in service.run_stt(_audio(120)):
        pass
    await service._force_endpoint()
    await asyncio.sleep(0.1)

    session = endpoint.sessions[0]
    # The buffered audio, then the ForceEndpoint the VAD stop asked for.
    assert session.sent == [_audio(50), _audio(50), _audio(20), {"type": "ForceEndpoint"}]
    await service._disconnect()


# ---------------------------------------------------------------------------
# Session failures
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_invalid_parameters_are_reported_and_not_retried(endpoint):
    endpoint.opening_messages = [
        [{"type": "Error", "error_code": 3006, "error": "speech_model is not available"}, END]
    ]
    service = _service()

    _, up = await run_test(service, frames_to_send=[SleepFrame(sleep=0.05)])

    errors = [f for f in up if isinstance(f, ErrorFrame)]
    assert [e.error for e in errors] == ["AssemblyAI error 3006: speech_model is not available"]
    assert errors[0].category is ErrorCategory.INVALID_REQUEST
    assert len(endpoint.sessions) == 1
    assert not service.is_usable


@pytest.mark.asyncio
async def test_a_session_that_ends_unexpectedly_is_reopened(endpoint):
    service = _service()
    await _set_up(service)
    first = endpoint.sessions[0]
    first.push(_turn("hello", final=False))
    await _settle()

    first.end_stream()
    await _settle()

    assert first.closed
    assert len(endpoint.sessions) == 2
    async for _ in service.run_stt(_audio(50)):
        pass
    assert endpoint.sessions[1].audio == _audio(50)
    await service._disconnect()


@pytest.mark.asyncio
async def test_a_session_refused_at_capacity_is_retried(endpoint):
    endpoint.opening_messages = [
        [{"type": "Error", "error_code": 3005, "error": "Too many concurrent sessions"}]
    ]
    service = _service()
    await _set_up(service)

    endpoint.sessions[0].end_stream()
    await _settle()

    assert len(endpoint.sessions) == 2
    assert service.is_usable
    await service._disconnect()


@pytest.mark.asyncio
async def test_the_service_gives_up_after_max_reconnect_attempts(endpoint):
    endpoint.start_failures = [
        SageMakerBidiSessionError("424", error_id="ModelError", http_status=424) for _ in range(5)
    ]
    service = _service(max_reconnect_attempts=2)
    connection_errors = []

    @service.event_handler("on_connection_error")
    async def on_connection_error(service, error):
        connection_errors.append(error)

    _, up = await run_test(service, frames_to_send=[SleepFrame(sleep=0.05)])

    errors = [f.error for f in up if isinstance(f, ErrorFrame)]
    assert len(endpoint.sessions) == 3
    assert errors[-1].endswith("couldn't keep a SageMaker session open after 3 attempts")
    assert len(connection_errors) == 4
    assert not service.is_usable


@pytest.mark.asyncio
async def test_an_endpoint_that_does_not_exist_is_not_retried(endpoint):
    endpoint.start_failures = [
        SageMakerBidiSessionError(
            "Endpoint test-endpoint not found", error_id="ValidationError", http_status=400
        )
    ]
    service = _service()

    _, up = await run_test(service, frames_to_send=[SleepFrame(sleep=0.05)])

    errors = [f for f in up if isinstance(f, ErrorFrame)]
    assert len(errors) == 1
    assert "Endpoint test-endpoint not found" in errors[0].error
    assert "/aws/sagemaker/Endpoints/test-endpoint" in errors[0].error
    assert errors[0].category is ErrorCategory.INVALID_REQUEST
    assert len(endpoint.sessions) == 1
    assert not service.is_usable


# ---------------------------------------------------------------------------
# 30-minute limit
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_an_old_session_is_replaced_after_a_final(endpoint):
    service = _service()
    await _set_up(service)
    first = endpoint.sessions[0]

    with patch.object(sagemaker_stt, "SESSION_ROTATE_AFTER_SECS", 0):
        async for _ in service.run_stt(_audio(100)):
            pass
        await service._force_endpoint()
        await _settle()

    assert first.messages == [{"type": "ForceEndpoint"}, {"type": "Terminate"}]
    assert first.closed
    assert len(endpoint.sessions) == 2
    async for _ in service.run_stt(_audio(50)):
        pass
    assert endpoint.sessions[1].audio == _audio(50)
    await service._disconnect()


@pytest.mark.asyncio
async def test_a_young_session_is_kept_after_a_final(endpoint):
    service = _service()
    await _set_up(service)

    async for _ in service.run_stt(_audio(100)):
        pass
    await service._force_endpoint()
    await _settle()

    assert len(endpoint.sessions) == 1
    assert endpoint.sessions[0].messages == [{"type": "ForceEndpoint"}]
    await service._disconnect()


# ---------------------------------------------------------------------------
# Settings updates
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_update_settings_ignores_another_model_and_missing_features(endpoint):
    service = _service(settings=AssemblyAISageMakerSTTService.Settings(mode="balanced"))
    await _set_up(service)

    changed = await service._update_settings(
        AssemblyAISageMakerSTTService.Settings(
            model="universal-3-6-pro", speaker_labels=True, domain="medical-v1"
        )
    )

    assert changed == {}
    assert service._settings.model == "assemblyai-stt-3-7-realtime-agent"
    assert len(endpoint.sessions) == 1
    await service._disconnect()


@pytest.mark.asyncio
async def test_a_connect_time_setting_reopens_the_session(endpoint):
    service = _service()
    await _set_up(service)

    await service._update_settings(AssemblyAISageMakerSTTService.Settings(keyterms_prompt=["Acme"]))
    await _settle()

    assert endpoint.sessions[0].messages == [{"type": "Terminate"}]
    assert len(endpoint.sessions) == 2
    assert endpoint.sessions[1].query["keyterms_prompt"] == ['["Acme"]']
    await service._disconnect()


@pytest.mark.asyncio
async def test_agent_context_updates_the_live_session(endpoint):
    service = _service()
    await _set_up(service)

    await service._update_settings(
        AssemblyAISageMakerSTTService.Settings(agent_context="What's your order number?")
    )

    assert endpoint.sessions[0].messages == [
        {"type": "UpdateConfiguration", "agent_context": "What's your order number?"}
    ]
    assert len(endpoint.sessions) == 1
    await service._disconnect()


@pytest.mark.asyncio
async def test_connecting_after_the_session_task_ended_starts_a_new_one(endpoint):
    endpoint.start_failures = [RuntimeError("unreachable")]
    service = _service(max_reconnect_attempts=0)
    await _set_up(service)
    assert service._session_task is not None and service._session_task.done()

    await service._connect()
    await _settle()

    assert len(endpoint.sessions) == 2
    assert endpoint.sessions[1].is_active
    await service._disconnect()


@pytest.mark.asyncio
async def test_a_stream_error_the_sdk_raises_ends_the_session_and_reopens_it(endpoint):
    service = _service()
    await _set_up(service)

    endpoint.sessions[0]._responses.put_nowait(ModelStreamError(message="connection reset"))
    await _settle()

    assert endpoint.sessions[0].closed
    assert len(endpoint.sessions) == 2
    assert service.is_usable
    await service._disconnect()


@pytest.mark.asyncio
async def test_a_replaced_session_hands_over_without_waiting_for_its_stream_to_close(endpoint):
    endpoint.close_on_terminate = False
    service = _service(vad_force_turn_endpoint=False)
    await _set_up(service)
    pushed = []

    async def push_frame(frame, direction=None):
        pushed.append(frame)

    service.push_frame = push_frame
    first = endpoint.sessions[0]

    with patch.object(sagemaker_stt, "SESSION_ROTATE_AFTER_SECS", 0):
        first.push(_turn("first turn", final=True))
        await _settle()
    second = endpoint.sessions[1]
    second.push(_turn("second turn", final=True, turn_order=1))
    await _settle()

    # The old stream never closed on its own; its Termination was enough.
    assert first.messages == [{"type": "Terminate"}]
    assert first.closed
    finals = [f.text for f in pushed if isinstance(f, TranscriptionFrame)]
    assert finals == ["first turn", "second turn"]
    await service._disconnect()


@pytest.mark.asyncio
async def test_audio_while_the_new_session_opens_goes_to_the_new_session(endpoint):
    service = _service()
    await _set_up(service)
    first = endpoint.sessions[0]

    endpoint.start_delay = 0.05
    with patch.object(sagemaker_stt, "SESSION_ROTATE_AFTER_SECS", 0):
        first.push(_turn("done", final=True))
        await _settle()
        async for _ in service.run_stt(_audio(50, b"\1\0")):
            pass
        await asyncio.sleep(0.1)
    async for _ in service.run_stt(_audio(50, b"\2\0")):
        pass

    # Held while the new session opened, then sent there with what followed.
    assert first.audio == b""
    assert endpoint.sessions[1].audio == _audio(50, b"\1\0") + _audio(50, b"\2\0")
    assert first.messages == [{"type": "Terminate"}]
    await service._disconnect()


@pytest.mark.asyncio
async def test_a_failed_replacement_keeps_the_current_session(endpoint):
    service = _service()
    await _set_up(service)
    first = endpoint.sessions[0]

    endpoint.start_failures = [RuntimeError("no capacity")]
    with patch.object(sagemaker_stt, "SESSION_ROTATE_AFTER_SECS", 0):
        first.push(_turn("done", final=True))
        await _settle()
    async for _ in service.run_stt(_audio(50)):
        pass

    assert first.messages == []
    assert first.audio == _audio(50)
    assert service._client is first
    await service._disconnect()


@pytest.mark.asyncio
async def test_a_session_ending_while_its_replacement_opens_is_replaced_once(endpoint):
    service = _service()
    await _set_up(service)
    first = endpoint.sessions[0]

    endpoint.start_delay = 0.05
    with patch.object(sagemaker_stt, "SESSION_ROTATE_AFTER_SECS", 0):
        first.push(_turn("done", final=True))
        await _settle()
        first.end_stream()
        await asyncio.sleep(0.1)

    assert len(endpoint.sessions) == 2
    assert service._client is endpoint.sessions[1]
    async for _ in service.run_stt(_audio(50)):
        pass
    assert endpoint.sessions[1].audio == _audio(50)
    await service._disconnect()
