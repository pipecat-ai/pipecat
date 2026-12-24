#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for the AssemblyAI Sync STT service."""

import asyncio
import json
from collections.abc import Callable
from contextlib import asynccontextmanager

import aiohttp
import pytest
from aiohttp import web

from pipecat.frames.frames import (
    ErrorFrame,
    InputAudioRawFrame,
    LLMContextAssistantTurnFrame,
    MetricsFrame,
    StartFrame,
    STTUpdateSettingsFrame,
    TranscriptionFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.metrics.metrics import ProcessingMetricsData
from pipecat.pipeline.worker import PipelineParams
from pipecat.processors.frame_processor import FrameDirection
from pipecat.services.assemblyai.stt import AssemblyAISyncSTTService
from pipecat.services.stt_latency import ASSEMBLYAI_SYNC_TTFS_P99
from pipecat.tests.utils import run_test
from pipecat.transcriptions.language import Language
from pipecat.utils.asyncio.task_manager import TaskManager
from pipecat.utils.errors import ErrorCategory
from tests.frame_processor_helpers import frame_processor_setup

WAV = b"RIFF....WAVEfmt "


def _transcribe_app(captured: dict, *, status: int = 200, body: dict | None = None):
    """An app serving /v1/transcribe and /v1/warm, recording what each request carried."""

    async def handler(request):
        captured["headers"] = dict(request.headers)
        captured["parts"] = {}
        reader = await request.multipart()
        async for part in reader:
            if part.name == "audio":
                captured["parts"]["audio"] = await part.read()
                captured["audio_type"] = part.headers.get("Content-Type")
                captured["audio_filename"] = part.filename
            else:
                captured["parts"][part.name] = await part.text()
        return web.json_response(
            body if body is not None else {"text": "Hello there", "words": []},
            status=status,
        )

    async def warm(request):
        captured.setdefault("warms", []).append(dict(request.headers))
        return web.json_response({"warm": "toasty"})

    app = web.Application()
    app.router.add_post("/v1/transcribe", handler)
    app.router.add_get("/v1/warm", warm)
    return app


async def _service(aiohttp_client, app, session, **kwargs) -> AssemblyAISyncSTTService:
    """Build a service pointed at a test server running ``app``."""
    client = await aiohttp_client(app)
    base_url = str(client.make_url("/")).rstrip("/")
    return AssemblyAISyncSTTService(
        api_key="test-key",
        aiohttp_session=session,
        base_url=base_url,
        **kwargs,
    )


def _config(captured: dict) -> dict:
    return json.loads(captured["parts"]["config"])


async def _transcribe(service: AssemblyAISyncSTTService) -> list:
    """Transcribe one segment and return the frames it yields."""
    return [frame async for frame in service.run_stt(WAV)]


async def _context_sent(service: AssemblyAISyncSTTService, captured: dict) -> list[str] | None:
    """Transcribe one segment and return the conversation context its request carried."""
    await _transcribe(service)
    return _config(captured).get("conversation_context")


@asynccontextmanager
async def _running(service: AssemblyAISyncSTTService):
    await service.setup(frame_processor_setup(TaskManager()))
    try:
        await service.process_frame(StartFrame(), FrameDirection.DOWNSTREAM)
        yield
    finally:
        await service.cleanup()


async def _reply(service: AssemblyAISyncSTTService, *replies: str):
    """Deliver the agent's completed replies, as the assistant aggregator does."""
    for text in replies:
        frame = LLMContextAssistantTurnFrame(text=text, timestamp="")
        await service.process_frame(frame, FrameDirection.DOWNSTREAM)


async def _wait_until(predicate: Callable[[], bool]):
    async with asyncio.timeout(1.0):
        while not predicate():
            await asyncio.sleep(0.005)


async def _run_and_report(service: AssemblyAISyncSTTService) -> ErrorFrame:
    """Run a segment and return the reported error.

    Errors are classified as the base class pushes them, not as ``run_stt``
    yields them, so a test reading ``category`` or ``is_usable`` has to go
    through ``process_generator`` the way the pipeline does.
    """
    pushed = []

    async def capture(frame, direction=None):
        pushed.append(frame)

    service.push_frame = capture
    await service.process_generator(service.run_stt(WAV))
    return pushed[-1]


#
# Settings
#


def test_defaults_use_the_sync_model_and_english():
    service = AssemblyAISyncSTTService(api_key="k", aiohttp_session=object())

    assert service.settings.model == "universal-3-6-pro"
    # The base class converts the Language enum to AssemblyAI's code at init.
    assert service.settings.language == "en"


def test_ttfs_latency_defaults_to_the_service_constant():
    service = AssemblyAISyncSTTService(api_key="k", aiohttp_session=object())

    assert service.service_metadata_frame().ttfs_p99_latency == ASSEMBLYAI_SYNC_TTFS_P99


def test_language_converts_to_the_assemblyai_code():
    service = AssemblyAISyncSTTService(api_key="k", aiohttp_session=object())

    assert service.language_to_service_language(Language.ES_US) == "es"


#
# Request construction
#


@pytest.mark.asyncio
async def test_transcribe_posts_the_audio_and_config_parts(aiohttp_client):
    captured = {}
    async with aiohttp.ClientSession() as session:
        service = await _service(aiohttp_client, _transcribe_app(captured), session)

        [frame] = await _transcribe(service)

    assert frame.text == "Hello there"
    assert captured["headers"]["Authorization"] == "test-key"
    assert captured["headers"]["X-AAI-Model"] == "universal-3-6-pro"
    assert captured["parts"]["audio"] == WAV
    assert captured["audio_type"] == "audio/wav"
    assert captured["audio_filename"] == "audio.wav"
    assert _config(captured) == {"language_codes": ["en"]}


@pytest.mark.asyncio
@pytest.mark.parametrize("model", ["universal-3-5-pro", "assemblyai-stt-3-7"])
async def test_an_explicit_model_routes_the_request(aiohttp_client, model):
    captured = {}
    async with aiohttp.ClientSession() as session:
        service = await _service(
            aiohttp_client,
            _transcribe_app(captured),
            session,
            settings=AssemblyAISyncSTTService.Settings(model=model),
        )

        await _transcribe(service)

    assert captured["headers"]["X-AAI-Model"] == model


@pytest.mark.asyncio
async def test_config_carries_prompt_and_keyterms(aiohttp_client):
    captured = {}
    async with aiohttp.ClientSession() as session:
        service = await _service(
            aiohttp_client,
            _transcribe_app(captured),
            session,
            settings=AssemblyAISyncSTTService.Settings(
                prompt="Transcribe this call.",
                keyterms_prompt=["Pipecat", "AssemblyAI"],
            ),
        )

        await _transcribe(service)

    config = _config(captured)
    assert config["prompt"] == "Transcribe this call."
    assert config["keyterms_prompt"] == ["Pipecat", "AssemblyAI"]


@pytest.mark.asyncio
async def test_config_carries_declared_language_codes(aiohttp_client):
    captured = {}
    async with aiohttp.ClientSession() as session:
        service = await _service(
            aiohttp_client,
            _transcribe_app(captured),
            session,
            settings=AssemblyAISyncSTTService.Settings(
                language_codes=[Language.EN, Language.ES],
            ),
        )

        await _transcribe(service)

    assert _config(captured)["language_codes"] == ["en", "es"]


@pytest.mark.asyncio
async def test_language_codes_resolve_to_base_codes_deduped_in_order(aiohttp_client):
    captured = {}
    async with aiohttp.ClientSession() as session:
        service = await _service(
            aiohttp_client,
            _transcribe_app(captured),
            session,
            settings=AssemblyAISyncSTTService.Settings(
                language_codes=[Language.ES_MX, Language.EN_US, Language.ES],
            ),
        )

        await _transcribe(service)

    assert _config(captured)["language_codes"] == ["es", "en"]


@pytest.mark.asyncio
async def test_language_codes_are_not_capped(aiohttp_client):
    """The Sync API sets no limit, unlike the streaming API's ten."""
    captured = {}
    declared = [
        Language.EN,
        Language.ES,
        Language.FR,
        Language.DE,
        Language.IT,
        Language.PT,
        Language.NL,
        Language.SV,
        Language.DA,
        Language.FI,
        Language.HI,
        Language.JA,
    ]
    async with aiohttp.ClientSession() as session:
        service = await _service(
            aiohttp_client,
            _transcribe_app(captured),
            session,
            settings=AssemblyAISyncSTTService.Settings(language_codes=declared),
        )

        await _transcribe(service)

    assert len(_config(captured)["language_codes"]) == len(declared)


@pytest.mark.asyncio
async def test_language_codes_win_over_the_single_language(aiohttp_client):
    captured = {}
    async with aiohttp.ClientSession() as session:
        service = await _service(
            aiohttp_client,
            _transcribe_app(captured),
            session,
            settings=AssemblyAISyncSTTService.Settings(
                language=Language.FR,
                language_codes=[Language.EN, Language.ES],
            ),
        )

        await _transcribe(service)

    assert _config(captured)["language_codes"] == ["en", "es"]


@pytest.mark.asyncio
async def test_the_single_language_is_used_when_no_codes_are_declared(aiohttp_client):
    captured = {}
    async with aiohttp.ClientSession() as session:
        service = await _service(
            aiohttp_client,
            _transcribe_app(captured),
            session,
            settings=AssemblyAISyncSTTService.Settings(
                language=Language.FR,
                language_codes=[],
            ),
        )

        await _transcribe(service)

    assert _config(captured)["language_codes"] == ["fr"]


@pytest.mark.asyncio
async def test_config_carries_timestamps_when_requested(aiohttp_client):
    captured = {}
    async with aiohttp.ClientSession() as session:
        service = await _service(
            aiohttp_client,
            _transcribe_app(captured),
            session,
            settings=AssemblyAISyncSTTService.Settings(timestamps=True),
        )

        await _transcribe(service)

    assert _config(captured)["timestamps"] is True


@pytest.mark.asyncio
async def test_timestamps_are_omitted_by_default(aiohttp_client):
    captured = {}
    async with aiohttp.ClientSession() as session:
        service = await _service(aiohttp_client, _transcribe_app(captured), session)

        await _transcribe(service)

    assert "timestamps" not in _config(captured)


@pytest.mark.asyncio
async def test_config_part_is_omitted_when_nothing_applies(aiohttp_client):
    captured = {}
    async with aiohttp.ClientSession() as session:
        service = await _service(
            aiohttp_client,
            _transcribe_app(captured),
            session,
            settings=AssemblyAISyncSTTService.Settings(language=None),
        )

        await _transcribe(service)

    assert "config" not in captured["parts"]


#
# Transcription
#


@pytest.mark.asyncio
async def test_run_stt_yields_a_transcription_frame(aiohttp_client):
    captured = {}
    async with aiohttp.ClientSession() as session:
        service = await _service(aiohttp_client, _transcribe_app(captured), session)

        frames = [frame async for frame in service.run_stt(WAV)]

    assert len(frames) == 1
    assert isinstance(frames[0], TranscriptionFrame)
    assert frames[0].text == "Hello there"
    assert frames[0].language == "en"
    assert frames[0].result == {"text": "Hello there", "words": []}


@pytest.mark.asyncio
async def test_run_stt_yields_nothing_for_an_empty_transcript(aiohttp_client):
    captured = {}
    app = _transcribe_app(captured, body={"text": "   ", "words": []})
    async with aiohttp.ClientSession() as session:
        service = await _service(aiohttp_client, app, session)

        frames = [frame async for frame in service.run_stt(WAV)]

    assert frames == []


@pytest.mark.asyncio
async def test_run_stt_yields_an_error_frame_on_a_problem_details_body(aiohttp_client):
    captured = {}
    app = _transcribe_app(
        captured,
        status=400,
        body={"status": 400, "title": "Bad Request", "detail": "invalid config part"},
    )
    async with aiohttp.ClientSession() as session:
        service = await _service(aiohttp_client, app, session)

        frames = [frame async for frame in service.run_stt(WAV)]

    assert len(frames) == 1
    assert isinstance(frames[0], ErrorFrame)
    assert "Bad Request - invalid config part" in frames[0].error


@pytest.mark.asyncio
async def test_run_stt_names_the_error_code_and_message(aiohttp_client):
    captured = {}
    app = _transcribe_app(
        captured,
        status=413,
        body={"error_code": "audio_too_large", "message": "audio exceeds 120 seconds"},
    )
    async with aiohttp.ClientSession() as session:
        service = await _service(aiohttp_client, app, session)

        frames = [frame async for frame in service.run_stt(WAV)]

    assert isinstance(frames[0], ErrorFrame)
    assert "audio_too_large" in frames[0].error
    assert "audio exceeds 120 seconds" in frames[0].error


@pytest.mark.asyncio
async def test_a_rejected_key_leaves_the_service_unusable(aiohttp_client):
    captured = {}
    app = _transcribe_app(captured, status=401, body={"status": 401, "detail": "Invalid API key"})
    async with aiohttp.ClientSession() as session:
        service = await _service(aiohttp_client, app, session)

        error = await _run_and_report(service)

    assert error.category is ErrorCategory.AUTHENTICATION
    # A key stays rejected, so the base class stops handing the service work.
    assert service.is_usable is False


@pytest.mark.asyncio
async def test_a_server_error_leaves_the_service_usable(aiohttp_client):
    captured = {}
    app = _transcribe_app(captured, status=503, body={"error_code": "service_unavailable"})
    async with aiohttp.ClientSession() as session:
        service = await _service(aiohttp_client, app, session)

        error = await _run_and_report(service)

    assert error.category is ErrorCategory.SERVER
    assert service.is_usable is True


@pytest.mark.asyncio
async def test_an_oversized_segment_leaves_the_service_usable(aiohttp_client):
    captured = {}
    app = _transcribe_app(captured, status=413, body={"error_code": "audio_too_large"})
    async with aiohttp.ClientSession() as session:
        service = await _service(aiohttp_client, app, session)

        await _run_and_report(service)

    # One segment too long says nothing about the next one.
    assert service.is_usable is True


#
# Conversation context
#


@pytest.mark.asyncio
async def test_a_turn_is_absent_from_its_own_request_and_present_in_the_next(aiohttp_client):
    captured = {}
    async with aiohttp.ClientSession() as session:
        service = await _service(aiohttp_client, _transcribe_app(captured), session)

        [frame async for frame in service.run_stt(WAV)]
        assert "conversation_context" not in _config(captured)

        [frame async for frame in service.run_stt(WAV)]

    assert _config(captured)["conversation_context"] == ["Hello there"]


@pytest.mark.asyncio
async def test_agent_replies_share_the_buffer_in_the_order_spoken(aiohttp_client):
    captured = {}
    async with aiohttp.ClientSession() as session:
        service = await _service(aiohttp_client, _transcribe_app(captured), session)
        async with _running(service):
            await _transcribe(service)
            await _reply(service, "How can I help?")

            context = await _context_sent(service, captured)

    assert context == ["Hello there", "How can I help?"]


@pytest.mark.asyncio
async def test_context_evicts_the_oldest_turn_past_the_turn_cap(aiohttp_client):
    captured = {}
    async with aiohttp.ClientSession() as session:
        service = await _service(
            aiohttp_client, _transcribe_app(captured), session, max_context_turns=2
        )
        async with _running(service):
            await _reply(service, "one", "two", "three")

            context = await _context_sent(service, captured)

    assert context == ["two", "three"]


@pytest.mark.asyncio
async def test_context_evicts_the_oldest_turn_past_the_char_cap(aiohttp_client):
    captured = {}
    async with aiohttp.ClientSession() as session:
        service = await _service(
            aiohttp_client, _transcribe_app(captured), session, max_context_chars=10
        )
        async with _running(service):
            await _reply(service, "aaaaa", "bbbbb", "ccccc")

            context = await _context_sent(service, captured)

    # Eviction stops as soon as the buffer is back within budget.
    assert context == ["bbbbb", "ccccc"]


@pytest.mark.asyncio
async def test_a_turn_longer_than_the_char_cap_is_kept_alone(aiohttp_client):
    captured = {}
    async with aiohttp.ClientSession() as session:
        service = await _service(
            aiohttp_client, _transcribe_app(captured), session, max_context_chars=10
        )
        async with _running(service):
            await _reply(service, "aaaaa", "b" * 40)

            context = await _context_sent(service, captured)

    assert context == ["b" * 40]


@pytest.mark.asyncio
async def test_blank_turns_are_not_buffered(aiohttp_client):
    captured = {}
    app = _transcribe_app(captured, body={"text": "   ", "words": []})
    async with aiohttp.ClientSession() as session:
        service = await _service(aiohttp_client, app, session)
        async with _running(service):
            await _reply(service, "   ")
            await _transcribe(service)

            context = await _context_sent(service, captured)

    assert context is None


@pytest.mark.asyncio
async def test_zero_max_context_turns_disables_the_buffer(aiohttp_client):
    captured = {}
    async with aiohttp.ClientSession() as session:
        service = await _service(
            aiohttp_client, _transcribe_app(captured), session, max_context_turns=0
        )
        async with _running(service):
            await _transcribe(service)
            await _reply(service, "How can I help?")

            context = await _context_sent(service, captured)

    assert context is None


@pytest.mark.asyncio
async def test_an_explicit_context_is_sent_as_is_and_stops_buffering(aiohttp_client):
    captured = {}
    async with aiohttp.ClientSession() as session:
        service = await _service(
            aiohttp_client,
            _transcribe_app(captured),
            session,
            settings=AssemblyAISyncSTTService.Settings(
                conversation_context=["Booking a flight to Lisbon."]
            ),
        )
        async with _running(service):
            await _transcribe(service)
            await _reply(service, "How can I help?")
            assert await _context_sent(service, captured) == ["Booking a flight to Lisbon."]

            # With the explicit context cleared, nothing was buffered meanwhile.
            await service.process_frame(
                STTUpdateSettingsFrame(
                    delta=AssemblyAISyncSTTService.Settings(conversation_context=[])
                ),
                FrameDirection.DOWNSTREAM,
            )
            context = await _context_sent(service, captured)

    assert context is None


#
# Pre-warming
#


@pytest.mark.asyncio
async def test_warm_gets_the_warm_path_with_the_model_and_no_auth(aiohttp_client):
    captured = {}
    async with aiohttp.ClientSession() as session:
        service = await _service(aiohttp_client, _transcribe_app(captured), session)

        await service.warm()

    [headers] = captured["warms"]
    assert headers["X-AAI-Model"] == "universal-3-6-pro"
    assert "Authorization" not in headers


@pytest.mark.asyncio
async def test_a_failed_warm_is_swallowed(aiohttp_client):
    async def handler(request):
        return web.Response(status=500)

    app = web.Application()
    app.router.add_get("/v1/warm", handler)

    async with aiohttp.ClientSession() as session:
        service = await _service(aiohttp_client, app, session)

        # A failed warm only forfeits the latency saving; it must not raise.
        await service.warm()


@pytest.mark.asyncio
async def test_speech_start_schedules_a_warm(aiohttp_client):
    captured = {}
    async with aiohttp.ClientSession() as session:
        service = await _service(aiohttp_client, _transcribe_app(captured), session)
        async with _running(service):
            await service.process_frame(VADUserStartedSpeakingFrame(), FrameDirection.DOWNSTREAM)

            await _wait_until(lambda: "warms" in captured)

    assert len(captured["warms"]) == 1


@pytest.mark.asyncio
async def test_speech_start_schedules_no_warm_when_pre_warming_is_off(aiohttp_client):
    captured = {}
    async with aiohttp.ClientSession() as session:
        service = await _service(
            aiohttp_client, _transcribe_app(captured), session, enable_prewarming=False
        )
        async with _running(service):
            await service.process_frame(VADUserStartedSpeakingFrame(), FrameDirection.DOWNSTREAM)
            # Time enough for a scheduled warm to reach the server.
            await asyncio.sleep(0.1)

    assert "warms" not in captured


@pytest.mark.asyncio
async def test_cleanup_cancels_a_pending_warm():
    service = AssemblyAISyncSTTService(api_key="k", aiohttp_session=object())
    started = asyncio.Event()
    cancelled = asyncio.Event()

    async def warm():
        started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            cancelled.set()
            raise

    service.warm = warm
    async with _running(service):
        await service.process_frame(VADUserStartedSpeakingFrame(), FrameDirection.DOWNSTREAM)
        await asyncio.wait_for(started.wait(), timeout=1.0)

    assert cancelled.is_set()


@pytest.mark.asyncio
async def test_a_new_run_starts_on_an_empty_conversation_context(aiohttp_client):
    captured = {}
    async with aiohttp.ClientSession() as session:
        service = await _service(aiohttp_client, _transcribe_app(captured), session)
        async with _running(service):
            await _reply(service, "Booking a flight to Lisbon.")
            assert await _context_sent(service, captured) == ["Booking a flight to Lisbon."]

        async with _running(service):
            context = await _context_sent(service, captured)

    assert context is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "status, body, expect_transcript, expect_error",
    [
        (200, {"text": "Hello there", "words": []}, True, False),
        (200, {"text": "   ", "words": []}, False, False),
        (500, {"error": "server error"}, False, True),
    ],
)
async def test_stops_processing_metrics_across_outcomes(
    aiohttp_client, status, body, expect_transcript, expect_error
):
    captured = {}
    app = _transcribe_app(captured, status=status, body=body)
    async with aiohttp.ClientSession() as session:
        service = await _service(
            aiohttp_client,
            app,
            session,
            enable_prewarming=False,
            trailing_silence_secs=0,
        )
        down, up = await run_test(
            service,
            frames_to_send=[
                VADUserStartedSpeakingFrame(),
                InputAudioRawFrame(audio=bytes(3200), sample_rate=16000, num_channels=1),
                VADUserStoppedSpeakingFrame(),
            ],
            pipeline_params=PipelineParams(enable_metrics=True),
        )

    assert any(isinstance(f, TranscriptionFrame) for f in down) is expect_transcript
    assert any(isinstance(f, ErrorFrame) for f in up) is expect_error
    metrics = [
        f.data[0]
        for f in down
        if isinstance(f, MetricsFrame)
        and len(f.data) == 1
        and isinstance(f.data[0], ProcessingMetricsData)
    ]
    assert len(metrics) == 1
