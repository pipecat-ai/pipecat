#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for the Azure TTS services.

Azure's Speech SDK fires its synthesis callbacks from native threads. They must
reach the awaiting ``run_tts`` even when the event loop is otherwise idle, as in a
headless pipeline with no output transport pumping audio: a bare
``asyncio.Queue.put_nowait()`` from another thread doesn't wake an idle selector,
so the callbacks hand their items to the loop with
``asyncio.run_coroutine_threadsafe``. The tests park ``run_tts`` on an idle loop
first and then fire the callback from a thread, so a callback that doesn't wake
the loop leaves ``run_tts`` waiting for the ``wait_for`` timer.
"""

import asyncio
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

pytest.importorskip("azure.cognitiveservices.speech")

from azure.cognitiveservices.speech import (  # noqa: E402
    ResultReason,
    SpeechSynthesisOutputFormat,
)

from pipecat.frames.frames import (  # noqa: E402
    ErrorFrame,
    StartFrame,
    TTSAudioRawFrame,
    TTSSpeakFrame,
)
from pipecat.processors.frame_processor import FrameDirection  # noqa: E402
from pipecat.services.azure.tts import AzureHttpTTSService, AzureTTSService  # noqa: E402
from pipecat.tests.utils import run_test  # noqa: E402
from pipecat.utils.asyncio.task_manager import TaskManager  # noqa: E402
from tests.azure_tts_helpers import AUDIO, fake_azure  # noqa: E402
from tests.frame_processor_helpers import frame_processor_setup  # noqa: E402

SSML_SERVICE_CLASSES = (AzureTTSService, AzureHttpTTSService)

# The synthesizer answers after this delay, by which point the awaiting
# run_tts has parked the loop in select(), so only the callback can wake it.
FIRE_DELAY = 0.1
# Generous wait so a callback that doesn't wake the loop blocks on the timer;
# tight bound so one that does (~ms after FIRE_DELAY) passes.
WAIT = 5.0
MAX_DELIVERY = 1.0


@asynccontextmanager
async def _started(service: AzureTTSService):
    await service.setup(frame_processor_setup(TaskManager()))
    try:
        await service.process_frame(StartFrame(), FrameDirection.DOWNSTREAM)
        yield
    finally:
        await service.cleanup()


async def _first_frame_on_idle_loop(service: AzureTTSService):
    """The first frame run_tts yields, or None if it ends; it must arrive promptly.

    run_tts is the only thing awaiting on the loop, so the frame arrives
    promptly only if the SDK callback woke the idle loop rather than waiting
    for the ``wait_for`` timer.
    """
    loop = asyncio.get_running_loop()
    frames = service.run_tts("Hello there.", "ctx-1")
    t0 = loop.time()
    frame = await asyncio.wait_for(anext(frames, None), timeout=WAIT)
    assert loop.time() - t0 < MAX_DELIVERY
    await frames.aclose()
    return frame


async def _ssml(monkeypatch, service) -> str:
    """The SSML the service sends for one spoken sentence."""
    ssml = fake_azure(monkeypatch)
    await run_test(service, frames_to_send=[TTSSpeakFrame("Hello there.")])
    assert len(ssml) == 1
    return ssml[0]


@pytest.mark.asyncio
async def test_synthesizing_audio_wakes_idle_loop(monkeypatch):
    """Audio pushed from an SDK thread reaches a parked run_tts on an idle loop."""
    fake_azure(monkeypatch, lambda synthesizer: synthesizer.send_audio(), delay=FIRE_DELAY)
    service = AzureTTSService(api_key="test-key", region="eastus")

    async with _started(service):
        frame = await _first_frame_on_idle_loop(service)

    assert isinstance(frame, TTSAudioRawFrame)
    assert frame.audio == AUDIO


@pytest.mark.asyncio
async def test_canceled_error_wakes_idle_loop(monkeypatch):
    """A non-user cancellation delivers its error to a parked run_tts on an idle loop."""
    fake_azure(monkeypatch, lambda synthesizer: synthesizer.fail("boom"), delay=FIRE_DELAY)
    service = AzureTTSService(api_key="test-key", region="eastus")

    async with _started(service):
        frame = await _first_frame_on_idle_loop(service)

    assert isinstance(frame, ErrorFrame)
    assert "boom" in frame.error


@pytest.mark.asyncio
async def test_completion_sentinel_wakes_idle_loop(monkeypatch):
    """Completion from an SDK thread ends a parked run_tts on an idle loop.

    Completion goes through the word-boundary queue, whose getter is the
    service's word-processor task, so that handoff must wake an idle loop too.
    """
    fake_azure(monkeypatch, lambda synthesizer: synthesizer.complete(), delay=FIRE_DELAY)
    service = AzureTTSService(api_key="test-key", region="eastus")

    async with _started(service):
        frame = await _first_frame_on_idle_loop(service)

    assert frame is None


@pytest.mark.asyncio
@pytest.mark.parametrize("service_class", SSML_SERVICE_CLASSES)
async def test_construct_ssml_default_has_no_lang_element(monkeypatch, service_class):
    """Default settings emit no <lang> element anywhere in the output."""
    service = service_class(api_key="test-key", region="eastus")

    ssml = await _ssml(monkeypatch, service)

    assert "<lang" not in ssml
    assert ssml == (
        "<speak version='1.0' xml:lang='en-US' "
        "xmlns='http://www.w3.org/2001/10/synthesis' "
        "xmlns:mstts='http://www.w3.org/2001/mstts'>"
        "<voice name='en-US-SaraNeural'>"
        "<mstts:silence type='Sentenceboundary' value='20ms' />"
        "Hello there."
        "</voice></speak>"
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("service_class", SSML_SERVICE_CLASSES)
async def test_construct_ssml_force_locale_false_matches_default(monkeypatch, service_class):
    """force_locale=False explicitly must match the unset default byte-for-byte."""
    default_service = service_class(api_key="test-key", region="eastus")
    explicit_false_service = service_class(
        api_key="test-key",
        region="eastus",
        settings=service_class.Settings(force_locale=False),
    )

    assert await _ssml(monkeypatch, default_service) == await _ssml(
        monkeypatch, explicit_false_service
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("service_class", SSML_SERVICE_CLASSES)
async def test_construct_ssml_force_locale_wraps_text_in_lang_element(monkeypatch, service_class):
    """force_locale=True wraps the text in <lang xml:lang> inside <voice>."""
    service = service_class(
        api_key="test-key",
        region="eastus",
        settings=service_class.Settings(language="en-GB", force_locale=True),
    )

    ssml = await _ssml(monkeypatch, service)

    assert ssml == (
        "<speak version='1.0' xml:lang='en-GB' "
        "xmlns='http://www.w3.org/2001/10/synthesis' "
        "xmlns:mstts='http://www.w3.org/2001/mstts'>"
        "<voice name='en-US-SaraNeural'>"
        "<mstts:silence type='Sentenceboundary' value='20ms' />"
        "<lang xml:lang='en-GB'>"
        "Hello there."
        "</lang>"
        "</voice></speak>"
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("service_class", SSML_SERVICE_CLASSES)
async def test_construct_ssml_force_locale_wraps_nested_style_and_prosody(
    monkeypatch, service_class
):
    """force_locale=True wraps the entire nested style/prosody/emphasis block,
    not just the raw text.
    """
    service = service_class(
        api_key="test-key",
        region="eastus",
        settings=service_class.Settings(
            language="en-GB",
            force_locale=True,
            style="cheerful",
            rate="slow",
            emphasis="strong",
        ),
    )

    ssml = await _ssml(monkeypatch, service)

    assert ssml == (
        "<speak version='1.0' xml:lang='en-GB' "
        "xmlns='http://www.w3.org/2001/10/synthesis' "
        "xmlns:mstts='http://www.w3.org/2001/mstts'>"
        "<voice name='en-US-SaraNeural'>"
        "<mstts:silence type='Sentenceboundary' value='20ms' />"
        "<lang xml:lang='en-GB'>"
        "<mstts:express-as style='cheerful'>"
        "<prosody rate='slow'>"
        "<emphasis level='strong'>"
        "Hello there."
        "</emphasis>"
        "</prosody>"
        "</mstts:express-as>"
        "</lang>"
        "</voice></speak>"
    )


async def _run_tts_with_fake_sdk(service_class, pipeline_rate: int):
    """Drive ``run_tts`` against a fake Speech SDK that returns one PCM chunk.

    Returns the output format Azure was asked for and the audio frames ``run_tts``
    labeled, before the base TTS service resamples them.
    """
    config = MagicMock()
    synth = MagicMock()
    pcm = b"\x01\x00" * 240
    with (
        patch("pipecat.services.azure.tts.SpeechConfig", return_value=config),
        patch("pipecat.services.azure.tts.SpeechSynthesizer", return_value=synth),
    ):
        service = service_class(api_key="test-key", region="eastus")
        if service_class is AzureHttpTTSService:
            synth.speak_ssml.return_value = SimpleNamespace(
                reason=ResultReason.SynthesizingAudioCompleted,
                audio_data=b"\x00" * 44 + pcm,
            )
        else:

            def _speak(_ssml):
                service._audio_queue.put_nowait(pcm)
                service._audio_queue.put_nowait(None)

            synth.speak_ssml_async.side_effect = _speak

        await service.setup(
            frame_processor_setup(
                task_manager=TaskManager(),
                audio_out_sample_rate=pipeline_rate,
            )
        )
        frames = [frame async for frame in service.run_tts("Hello there.", "ctx-1")]

    audio_frames = [frame for frame in frames if isinstance(frame, TTSAudioRawFrame)]
    requested_format = config.set_speech_synthesis_output_format.call_args.args[0]
    return requested_format, audio_frames


@pytest.mark.asyncio
@pytest.mark.parametrize("service_class", SSML_SERVICE_CLASSES)
@pytest.mark.parametrize("pipeline_rate", [32000, 12000])
async def test_audio_at_unsupported_rate_is_labeled_with_the_synthesis_rate(
    service_class, pipeline_rate
):
    """Azure has no PCM format for 32 kHz or 12 kHz, so it synthesizes at 24 kHz.

    Frames must carry 24000 so the base class resamples them. Labeling them with
    the pipeline rate plays 24 kHz audio as 32 kHz (too fast) or 12 kHz (too slow).
    """
    requested_format, audio_frames = await _run_tts_with_fake_sdk(service_class, pipeline_rate)

    assert requested_format == SpeechSynthesisOutputFormat.Raw24Khz16BitMonoPcm
    assert audio_frames
    assert [frame.sample_rate for frame in audio_frames] == [24000]


@pytest.mark.asyncio
@pytest.mark.parametrize("service_class", SSML_SERVICE_CLASSES)
@pytest.mark.parametrize(
    "pipeline_rate, expected_format",
    [
        (8000, SpeechSynthesisOutputFormat.Raw8Khz16BitMonoPcm),
        (16000, SpeechSynthesisOutputFormat.Raw16Khz16BitMonoPcm),
        (24000, SpeechSynthesisOutputFormat.Raw24Khz16BitMonoPcm),
        (48000, SpeechSynthesisOutputFormat.Raw48Khz16BitMonoPcm),
    ],
)
async def test_audio_at_supported_rate_keeps_that_rate(
    service_class, pipeline_rate, expected_format
):
    """A rate Azure offers is requested as that format and labeled as that rate."""
    requested_format, audio_frames = await _run_tts_with_fake_sdk(service_class, pipeline_rate)

    assert requested_format == expected_format
    assert audio_frames
    assert [frame.sample_rate for frame in audio_frames] == [pipeline_rate]
