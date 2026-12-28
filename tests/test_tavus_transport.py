#
# Copyright (c) 2024–2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for the Tavus transport."""

import asyncio
from contextlib import contextmanager
from unittest.mock import AsyncMock, MagicMock, patch

import numpy as np
import pytest
from loguru import logger

from pipecat.audio.utils import create_stream_resampler
from pipecat.expressive.expression import (
    CORE_DELIVERY,
    EMPHASIS_DELIVERY,
    FAST_DELIVERY,
    SLOW_DELIVERY,
    ExpressionDelivery,
)
from pipecat.expressive.policy import ExpressionGuidance, ExpressionPolicy
from pipecat.frames.frames import (
    OutputAudioRawFrame,
    OutputTransportMessageUrgentFrame,
    StartFrame,
    TextType,
    TTSStoppedFrame,
    TTSTextFrame,
)
from pipecat.transports.tavus.transport import (
    TAVUS_DELIVERY_EMOTIONS,
    TavusEmotion,
    TavusOutputTransport,
    TavusParams,
    TavusTransport,
    TavusTransportClient,
    tavus_policy_warning,
)
from pipecat.utils.asyncio.task_manager import TaskManager
from tests.frame_processor_helpers import frame_processor_setup
from tests.tavus_helpers import (
    CONVERSATION_ID,
    OUT_SAMPLE_RATE,
    ROOM_URL,
    FakeDailyClient,
    PipelineRun,
    tavus_fakes,
    wait_until,
)


def _make_output_transport(**params_kwargs) -> tuple[TavusOutputTransport, MagicMock]:
    client = MagicMock()
    client.queue_tts_frame = AsyncMock(return_value=True)
    client.send_realtime_audio_frame = AsyncMock(return_value=True)
    client.out_sample_rate = 24000
    params = TavusParams(**params_kwargs)
    return TavusOutputTransport(client, params), client


def test_audio_is_sent_faster_than_realtime_by_default():
    assert TavusParams().audio_out_skip_pacing is True


@pytest.mark.parametrize("faster", [True, False])
def test_deprecated_faster_than_realtime_sets_skip_pacing(faster):
    with pytest.warns(DeprecationWarning):
        params = TavusParams(audio_out_faster_than_realtime=faster)
    assert params.audio_out_skip_pacing is faster


@pytest.mark.asyncio
async def test_default_params_send_audio_through_the_queue():
    """By default audio is queued for the send task rather than paced to playback time."""
    transport, client = _make_output_transport()

    frame = OutputAudioRawFrame(audio=b"\x00" * 960, sample_rate=24000, num_channels=1)
    assert await transport.write_frame(frame) is True

    client.queue_tts_frame.assert_awaited_once_with(frame)
    client.send_realtime_audio_frame.assert_not_awaited()


@pytest.mark.asyncio
async def test_opting_out_paces_audio_to_playback_time():
    """With the flag off, each frame is sent immediately and the caller paces itself."""
    transport, client = _make_output_transport(audio_out_skip_pacing=False)

    frame = OutputAudioRawFrame(audio=b"\x00" * 960, sample_rate=24000, num_channels=1)
    assert await transport.write_frame(frame) is True

    client.send_realtime_audio_frame.assert_awaited_once_with(frame)
    client.queue_tts_frame.assert_not_awaited()


@pytest.mark.asyncio
async def test_opt_out_pacing_counts_every_output_channel():
    """The realtime pacing interval is the duration of a multichannel chunk."""
    transport, client = _make_output_transport(
        audio_out_skip_pacing=False,
        audio_out_sample_rate=24000,
        audio_out_channels=2,
        audio_out_10ms_chunks=4,
    )
    client.setup = AsyncMock()
    client.join = AsyncMock()
    transport.set_transport_ready = AsyncMock()

    await transport.setup(
        frame_processor_setup(TaskManager(), audio_out_sample_rate=client.out_sample_rate)
    )
    await transport.start(StartFrame())
    assert transport.audio_chunk_size == 3840

    frame = OutputAudioRawFrame(audio=b"\x00" * 3840, sample_rate=24000, num_channels=2)
    clock = MagicMock()
    clock.monotonic.return_value = 100.0
    with (
        patch("pipecat.transports.tavus.transport.time", clock),
        patch("asyncio.sleep", new=AsyncMock()) as sleep,
    ):
        for _ in range(3):
            await transport.write_frame(frame)

    assert [call.args[0] for call in sleep.await_args_list] == [
        0,
        pytest.approx(0.04),
        pytest.approx(0.08),
    ]


def _make_client() -> TavusTransportClient:
    return TavusTransportClient(
        bot_name="Pipecat",
        callbacks=MagicMock(),
        api_key="test-key",
        replica_id="replica",
        session=MagicMock(),
    )


async def _set_up_client() -> TavusTransportClient:
    client = _make_client()
    await client.setup(frame_processor_setup(TaskManager()))
    return client


@pytest.mark.asyncio
async def test_concurrent_setup_builds_a_single_daily_client():
    """The input and output transports share one client, and both set it up.

    They are set up concurrently, so a client built per caller would leave the
    losing one orphaned, with its callback tasks running and nobody to clean
    them up.
    """
    with tavus_fakes() as fakes:
        client = _make_client()
        setup = frame_processor_setup(TaskManager())
        await asyncio.gather(client.setup(setup), client.setup(setup))

    assert fakes.api.created == [("replica", "pipecat0")], "a conversation was created per caller"
    assert len(fakes.daily_clients) == 1, "a Daily client was built per caller"


@pytest.mark.asyncio
async def test_the_output_transport_joins_the_room():
    """Both transports join, so a pipeline using only the output one still joins."""
    transport, client = _make_output_transport()
    client.setup = AsyncMock()
    client.join = AsyncMock()

    await transport.setup(frame_processor_setup(TaskManager()))

    client.join.assert_awaited_once()


@pytest.mark.asyncio
async def test_the_conversation_outlives_the_first_transport_to_stop():
    """The input and output transports share one client, and both join its room.

    The input transport stops first, while the output still has audio to flush,
    so leaving the room and ending the conversation wait for the output too.
    """
    with tavus_fakes() as fakes:
        client = _make_client()
        setup = frame_processor_setup(TaskManager())
        await asyncio.gather(client.setup(setup), client.setup(setup))
        await asyncio.gather(client.join(), client.join())

        await client.stop()
        assert fakes.daily.calls == ["setup", "join"]
        assert fakes.api.ended == []

        await client.stop()
        assert fakes.daily.calls == ["setup", "join", "leave"]
        assert fakes.api.ended == [CONVERSATION_ID]


@pytest.mark.asyncio
async def test_the_transport_joins_the_conversation_room_as_the_bot():
    """The name the caller picks is the bot's display name in the room.

    The conversation ends when the pipeline does.
    """
    with tavus_fakes() as fakes:
        transport = TavusTransport(
            bot_name="Ada", session=MagicMock(), api_key="test-key", replica_id="replica"
        )
        run = PipelineRun(transport.input(), transport.output())
        async with run.running():
            assert fakes.daily.room_url == ROOM_URL
            assert fakes.daily.bot_name == "Ada"
            assert fakes.daily.calls == ["setup", "join"]
            await run.end()

    assert fakes.daily.calls == ["setup", "join", "leave", "cleanup"]
    assert fakes.api.ended == [CONVERSATION_ID]


@pytest.mark.asyncio
async def test_a_delivery_sends_a_set_emotion_app_message():
    """The replica reads the emotion from a conversation.set_emotion app message."""
    with tavus_fakes() as fakes:
        client = await _set_up_client()

        await client.update_emotion([ExpressionDelivery.HAPPY, EMPHASIS_DELIVERY])

    (sent,) = fakes.daily.sent
    assert isinstance(sent.frame, OutputTransportMessageUrgentFrame)
    assert sent.message == {
        "message_type": "conversation",
        "event_type": "conversation.set_emotion",
        "conversation_id": CONVERSATION_ID,
        "properties": {"emotion": "happiness"},
    }


async def _sent_emotions(deliveries: list[list[str] | None]) -> list[str]:
    with tavus_fakes() as fakes:
        client = await _set_up_client()
        for delivery in deliveries:
            await client.update_emotion(delivery)
    return fakes.daily.emotions()


@contextmanager
def _captured_warnings():
    warnings: list[str] = []
    handler_id = logger.add(lambda message: warnings.append(str(message)), level="WARNING")
    try:
        yield warnings
    finally:
        logger.remove(handler_id)


@pytest.mark.asyncio
async def test_the_emotion_is_sent_only_when_it_changes():
    """Words in the same emotion send nothing new, slow or stressed ones included."""
    emotions = await _sent_emotions(
        [
            [ExpressionDelivery.SAD],
            [ExpressionDelivery.SAD],
            [ExpressionDelivery.SAD, ExpressionDelivery.SLOW],
            [ExpressionDelivery.SURPRISED],
            [ExpressionDelivery.SURPRISED, EMPHASIS_DELIVERY],
            [EMPHASIS_DELIVERY, ExpressionDelivery.SURPRISED],
        ]
    )

    assert emotions == [TavusEmotion.SADNESS, TavusEmotion.SURPRISE]


@pytest.mark.asyncio
async def test_every_tavus_emotion_converts_from_a_delivery():
    emotions = await _sent_emotions(
        [
            [ExpressionDelivery.HAPPY],
            [ExpressionDelivery.SAD],
            [ExpressionDelivery.ANGRY],
            [ExpressionDelivery.SCARED],
            [ExpressionDelivery.SURPRISED],
            [ExpressionDelivery.DISGUSTED],
            [ExpressionDelivery.CONTEMPTUOUS],
            [],
        ]
    )

    assert sorted(emotions) == sorted(TavusEmotion)


def test_every_core_delivery_but_pace_has_an_emotion():
    """The LLM is offered the core deliveries by default, and the tagger writes only them."""
    assert set(CORE_DELIVERY) - {SLOW_DELIVERY, FAST_DELIVERY} <= set(TAVUS_DELIVERY_EMOTIONS)


@pytest.mark.asyncio
async def test_a_delivery_tavus_has_no_emotion_for_shows_neutral():
    emotions = await _sent_emotions(
        [[ExpressionDelivery.WARM], [ExpressionDelivery.NERVOUS, EMPHASIS_DELIVERY]]
    )

    assert emotions == [TavusEmotion.HAPPINESS, TavusEmotion.NEUTRAL]


def test_the_default_deliveries_all_have_an_emotion():
    """Without a delivery list, the LLM is offered the core deliveries, each mapped."""
    assert tavus_policy_warning(None) is None
    assert tavus_policy_warning(ExpressionPolicy(guidance=[ExpressionGuidance.MATCH_STYLE])) is None


def test_a_policy_delivery_with_no_emotion_is_warned_about():
    warning = tavus_policy_warning(
        ExpressionPolicy(delivery=["calm", "slow", "frustrated", "nervous"])
    )

    assert warning is not None
    assert "no emotion for frustrated, nervous from the expression policy" in warning


@pytest.mark.asyncio
async def test_emphasis_and_speed_alone_are_neutral_without_a_warning():
    """They are how words in the voice's baseline are spoken, not a mood."""
    with _captured_warnings() as warnings:
        emotions = await _sent_emotions(
            [
                [ExpressionDelivery.SAD],
                [EMPHASIS_DELIVERY],
                [ExpressionDelivery.SLOW],
                [ExpressionDelivery.FAST],
            ]
        )

    assert emotions == [TavusEmotion.SADNESS, TavusEmotion.NEUTRAL]
    assert warnings == []


@pytest.mark.asyncio
async def test_words_without_a_delivery_tag_return_the_replica_to_neutral():
    """Words the LLM wrote no tag for are in the voice's baseline, an empty delivery."""
    emotions = await _sent_emotions([[ExpressionDelivery.HAPPY], []])

    assert emotions == [TavusEmotion.HAPPINESS, TavusEmotion.NEUTRAL]


@pytest.mark.asyncio
async def test_words_without_any_delivery_keep_the_emotion():
    """With expressive conversation off, words carry no delivery at all."""
    emotions = await _sent_emotions([[ExpressionDelivery.HAPPY], None])

    assert emotions == [TavusEmotion.HAPPINESS]


@pytest.mark.asyncio
async def test_a_tts_text_frame_sets_the_emotion_as_its_words_are_heard():
    """The output transport follows the delivery of the words it pushes on."""
    with tavus_fakes() as fakes:
        transport = TavusTransport(
            bot_name="Pipecat", session=MagicMock(), api_key="test-key", replica_id="replica"
        )
        run = PipelineRun(transport.input(), transport.output())
        async with run.running():
            await run.send(
                TTSTextFrame(
                    "Great", text_type=TextType.WORD, delivery=[ExpressionDelivery.EXCITED]
                )
            )
            await wait_until(lambda: run.downstream.of_type(TTSTextFrame), "the words")

        assert fakes.daily.emotions() == [TavusEmotion.HAPPINESS]


#
# Audio sent to the replica
#


def _tone(rate: int, samples: int) -> bytes:
    t = np.arange(samples) / rate
    return (np.sin(2 * np.pi * 220 * t) * 8000).astype(np.int16).tobytes()


async def _resampled(audio: bytes) -> bytes:
    resampler = create_stream_resampler()
    return await resampler.resample(audio, 16000, OUT_SAMPLE_RATE) + await resampler.flush()


def _utterance_audio(daily: FakeDailyClient, frame: OutputAudioRawFrame) -> bytes:
    """The audio sent for the utterance ``frame`` starts, but its done marker."""
    return b"".join(
        echo["audio"]
        for echo in daily.echoes()
        if echo["inference_id"] == str(frame.id) and not echo["done"]
    )


def _utterance_done(daily: FakeDailyClient, frame: OutputAudioRawFrame) -> bool:
    return any(echo["done"] for echo in daily.echoes() if echo["inference_id"] == str(frame.id))


@pytest.mark.asyncio
async def test_an_utterance_reaches_the_replica_without_gaps():
    """The resampler keeps its state across a pause in the middle of an utterance."""
    clip = _tone(16000, 4800)
    half = len(clip) // 2
    first = OutputAudioRawFrame(clip[:half], 16000, 1)
    clock = MagicMock()
    clock.time.return_value = 100.0
    with (
        tavus_fakes() as fakes,
        patch("pipecat.audio.resamplers.sinc_stream_resampler.time", clock),
    ):
        client = await _set_up_client()
        await client.start_send_task()

        await client.queue_tts_frame(first)
        await wait_until(fakes.daily.echoes, "the first chunk")
        clock.time.return_value = 100.3
        await client.queue_tts_frame(OutputAudioRawFrame(clip[half:], 16000, 1))
        await client.queue_tts_frame(TTSStoppedFrame())
        await wait_until(lambda: _utterance_done(fakes.daily, first), "the utterance's end")
        await client.cancel_send_task()

    assert _utterance_audio(fakes.daily, first) == await _resampled(clip)
    assert all(echo["sample_rate"] == OUT_SAMPLE_RATE for echo in fakes.daily.echoes())


@pytest.mark.asyncio
async def test_cancelling_the_send_task_drops_the_audio_the_resampler_holds():
    """Audio of an utterance cut short doesn't leak into the next one."""
    first = OutputAudioRawFrame(_tone(16000, 3200), 16000, 1)
    second = OutputAudioRawFrame(_tone(16000, 1600), 16000, 1)
    with tavus_fakes() as fakes:
        client = await _set_up_client()
        await client.start_send_task()
        await client.queue_tts_frame(first)
        await wait_until(fakes.daily.echoes, "the first chunk")

        await client.cancel_send_task()
        await client.start_send_task()
        await client.queue_tts_frame(second)
        await client.queue_tts_frame(TTSStoppedFrame())
        await wait_until(lambda: _utterance_done(fakes.daily, second), "the utterance's end")
        await client.cancel_send_task()

    assert not _utterance_done(fakes.daily, first)
    assert _utterance_audio(fakes.daily, second) == await _resampled(second.audio)
