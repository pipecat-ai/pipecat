#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for AzureTTSService cross-thread audio delivery.

Azure's Speech SDK fires its synthesis callbacks from native (non-event-loop)
threads. Those callbacks must deliver to the awaiting ``run_tts`` getter even when
the event loop is otherwise idle — e.g. a headless pipeline with no output transport
pumping audio. A bare ``asyncio.Queue.put_nowait()`` from another thread does NOT
wake an idle selector, so the audio sits unread; the callbacks marshal onto the loop
with ``asyncio.run_coroutine_threadsafe(queue.put(...), self.get_event_loop())``.

These are deterministic regression tests: the getter is parked on an idle loop
*first*, then the callback is fired from a real thread. With the fix the getter wakes
in ~ms; without it the loop stays blocked in ``select()`` until the ``wait_for`` timer
(seconds), so the elapsed assertion fails (or ``wait_for`` raises ``TimeoutError``).
"""

import asyncio
import threading
import time
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

import pytest

pytest.importorskip("azure.cognitiveservices.speech")

from azure.cognitiveservices.speech import (  # noqa: E402
    CancellationReason,
    ResultReason,
    SpeechSynthesisOutputFormat,
)

from pipecat.frames.frames import TTSAudioRawFrame  # noqa: E402
from pipecat.services.azure.tts import AzureHttpTTSService, AzureTTSService  # noqa: E402
from pipecat.utils.asyncio.task_manager import TaskManager  # noqa: E402
from tests.frame_processor_helpers import frame_processor_setup  # noqa: E402

SSML_SERVICE_CLASSES = (AzureTTSService, AzureHttpTTSService)

# The thread fires after this delay, by which point the awaiting getter has parked
# the loop in select() — so only the callback itself can wake it.
_FIRE_DELAY = 0.1
# Generous wait so the buggy path blocks on the timer; tight bound so the fix (~ms
# after _FIRE_DELAY) passes while the bug (~_WAIT) fails.
_WAIT = 5.0
_MAX_DELIVERY = 1.0


def _make_service() -> AzureTTSService:
    svc = AzureTTSService(api_key="test-key", region="eastus")
    # The SDK callbacks call get_event_loop(); without a started pipeline there is no
    # task manager, so point it at the running test loop.
    loop = asyncio.get_running_loop()
    svc.get_event_loop = lambda: loop
    return svc


async def _assert_idle_loop_wakeup(get_coro, fire):
    """Park ``get_coro`` on an idle loop, then ``fire()`` the callback from a thread.

    Returns the value the getter received; asserts it arrived promptly (i.e. the
    cross-thread put woke the idle loop rather than waiting for the ``wait_for`` timer).
    """
    loop = asyncio.get_running_loop()
    task = asyncio.ensure_future(get_coro)
    t0 = loop.time()
    threading.Thread(target=lambda: (time.sleep(_FIRE_DELAY), fire())).start()
    result = await asyncio.wait_for(task, timeout=_WAIT)
    assert loop.time() - t0 < _MAX_DELIVERY
    return result


@pytest.mark.asyncio
async def test_synthesizing_audio_wakes_idle_loop():
    """Audio pushed from an SDK thread reaches a parked getter on an idle loop."""
    svc = _make_service()

    audio = b"\x00\x01" * 256
    evt = Mock()
    evt.result.audio_data = audio

    data = await _assert_idle_loop_wakeup(
        svc._audio_queue.get(), lambda: svc._handle_synthesizing(evt)
    )
    assert data == audio


@pytest.mark.asyncio
async def test_canceled_error_wakes_idle_loop():
    """A non-user cancellation delivers its error to a parked getter on an idle loop."""
    svc = _make_service()

    evt = Mock()
    evt.result.cancellation_details.reason = CancellationReason.Error
    evt.result.cancellation_details.error_details = "boom"

    item = await _assert_idle_loop_wakeup(svc._audio_queue.get(), lambda: svc._handle_canceled(evt))
    assert isinstance(item, Exception)
    assert "boom" in str(item)


@pytest.mark.asyncio
async def test_completion_sentinel_wakes_idle_loop():
    """The completion sentinel reaches the word-boundary getter on an idle loop.

    ``_handle_completed`` routes completion through the word-boundary queue, whose
    getter is the (loop-side) word-processor task; that handoff is also a cross-thread
    put and must wake an idle loop.
    """
    svc = _make_service()

    evt = Mock()
    evt.result.audio_duration = None  # skip duration bookkeeping

    item = await _assert_idle_loop_wakeup(
        svc._word_boundary_queue.get(), lambda: svc._handle_completed(evt)
    )
    assert item is None


@pytest.mark.parametrize("service_class", SSML_SERVICE_CLASSES)
def test_construct_ssml_default_has_no_lang_element(service_class):
    """Default settings emit no <lang> element anywhere in the output."""
    service = service_class(api_key="test-key", region="eastus")

    ssml = service._construct_ssml("Hello there.")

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


@pytest.mark.parametrize("service_class", SSML_SERVICE_CLASSES)
def test_construct_ssml_force_locale_false_matches_default(service_class):
    """force_locale=False explicitly must match the unset default byte-for-byte."""
    default_service = service_class(api_key="test-key", region="eastus")
    explicit_false_service = service_class(
        api_key="test-key",
        region="eastus",
        settings=service_class.Settings(force_locale=False),
    )

    assert default_service._construct_ssml(
        "Hello there."
    ) == explicit_false_service._construct_ssml("Hello there.")


@pytest.mark.parametrize("service_class", SSML_SERVICE_CLASSES)
def test_construct_ssml_force_locale_wraps_text_in_lang_element(service_class):
    """force_locale=True wraps the text in <lang xml:lang> inside <voice>."""
    service = service_class(
        api_key="test-key",
        region="eastus",
        settings=service_class.Settings(language="en-GB", force_locale=True),
    )

    ssml = service._construct_ssml("Hello there.")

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


@pytest.mark.parametrize("service_class", SSML_SERVICE_CLASSES)
def test_construct_ssml_force_locale_wraps_nested_style_and_prosody(service_class):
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

    ssml = service._construct_ssml("Hello there.")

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
