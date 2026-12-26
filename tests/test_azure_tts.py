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

import pytest

pytest.importorskip("azure.cognitiveservices.speech")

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
