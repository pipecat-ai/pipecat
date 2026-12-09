#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Check telephony interruption commands while protected speech is pending."""

import asyncio
import base64
import json
from unittest.mock import AsyncMock

import pytest
from starlette.websockets import WebSocketState

from pipecat.frames.frames import (
    CancelFrame,
    InterruptionFrame,
    PlaybackMarkFrame,
    StartFrame,
    TTSAudioRawFrame,
)
from pipecat.processors.frame_processor import FrameDirection
from pipecat.serializers.twilio import TwilioFrameSerializer
from pipecat.transports.websocket import protected_playback
from pipecat.transports.websocket.fastapi import FastAPIWebsocketParams, FastAPIWebsocketTransport
from pipecat.transports.websocket.server import (
    SingleClientWebsocketServerParams,
    SingleClientWebsocketServerTransport,
)
from pipecat.utils.asyncio.task_manager import TaskManager
from tests.frame_processor_helpers import frame_processor_setup

_SAMPLE_RATE = 8000
_SAMPLES = _SAMPLE_RATE * 6 // 10


@pytest.mark.asyncio
@pytest.mark.parametrize("server", [False, True], ids=["fastapi", "websocket-server"])
@pytest.mark.parametrize(
    "stage",
    [
        "local",
        "remote",
        "acknowledged",
        "older-ack",
        "missing-ack",
        "failed-mark",
        "mixed",
        "ordinary",
    ],
)
async def test_twilio_clear_preserves_protected_speech(server, stage, monkeypatch):
    """Protect a sent tail until its own mark, then allow normal interruption again."""
    events = []
    media = asyncio.Event()
    marks = asyncio.Queue()
    sent_samples = 0
    interrupt_after = 1 if stage in {"local", "ordinary"} else _SAMPLES
    timeout_case = stage in {"missing-ack", "failed-mark"}
    total_samples = 320 if timeout_case else _SAMPLES
    interrupt_after = min(interrupt_after, total_samples)
    if timeout_case:
        monkeypatch.setattr(protected_playback, "PLAYBACK_MARK_TIMEOUT_SECS", 0.2)

    async def send(text):
        nonlocal sent_samples
        message = json.loads(text)
        events.append(message["event"])
        if message["event"] == "mark":
            marks.put_nowait((message, sent_samples))
        if message["event"] == "media":
            sent_samples += len(base64.b64decode(message["media"]["payload"]))
            if sent_samples >= interrupt_after:
                media.set()

    socket = AsyncMock(
        client_state=WebSocketState.CONNECTED, application_state=WebSocketState.CONNECTED
    )
    socket.send_text.side_effect = send
    socket.send.side_effect = send
    serializer = TwilioFrameSerializer(
        stream_sid="MZ123", params=TwilioFrameSerializer.InputParams(auto_hang_up=False)
    )
    if stage == "failed-mark":
        serialize = serializer.serialize

        async def fail_mark(frame):
            if isinstance(frame, PlaybackMarkFrame):
                raise OSError("could not send mark")
            return await serialize(frame)

        monkeypatch.setattr(serializer, "serialize", fail_mark)
    params = dict(
        audio_out_enabled=True,
        audio_out_sample_rate=_SAMPLE_RATE,
        audio_out_end_silence_secs=0,
        serializer=serializer,
    )
    if server:
        transport = SingleClientWebsocketServerTransport(
            SingleClientWebsocketServerParams(**params)
        ).output()
        await transport.set_client_connection(socket)
    else:
        transport = FastAPIWebsocketTransport(
            websocket=socket, params=FastAPIWebsocketParams(**params)
        ).output()
    await transport.setup(frame_processor_setup(TaskManager(), audio_out_sample_rate=_SAMPLE_RATE))
    direction = FrameDirection.DOWNSTREAM

    async def interrupt():
        await transport.process_frame(InterruptionFrame(), direction)

    try:
        await transport.process_frame(StartFrame(), direction)
        speech = TTSAudioRawFrame(b"\x10\x00" * total_samples, _SAMPLE_RATE, 1)
        speech.interruptible = stage == "ordinary"
        await transport.process_frame(speech, direction)
        await asyncio.wait_for(media.wait(), timeout=3)

        if stage in {"local", "ordinary"}:
            assert 0 < sent_samples < total_samples
        else:
            assert sent_samples == total_samples
        if stage == "mixed":
            older, older_samples = await asyncio.wait_for(marks.get(), timeout=1)
            assert older_samples < total_samples
            interrupt_after = sent_samples + 1
            media.clear()
            await transport.process_frame(
                TTSAudioRawFrame(b"\x10\x00" * 320, _SAMPLE_RATE, 1), direction
            )
            await asyncio.wait_for(media.wait(), timeout=1)

        await interrupt()
        assert events.count("clear") == (1 if stage == "ordinary" else 0)

        if stage == "mixed":
            # The tail mark must be on the wire before any ordinary audio.
            assert not marks.empty(), "the first ordinary packet went out without a tail mark"
            tail, marked_samples = marks.get_nowait()
            assert marked_samples == total_samples
            await serializer.deserialize(json.dumps(older))
            await interrupt()
            assert "clear" not in events
            await serializer.deserialize(json.dumps(tail))
            await interrupt()
            assert events.count("clear") == 1

        if stage in {"acknowledged", "older-ack"}:
            # Only one mark can be outstanding, even after more audio was sent.
            first, _ = await asyncio.wait_for(marks.get(), timeout=1)
            assert marks.empty()
            await serializer.deserialize(json.dumps(first))
            await interrupt()
            assert "clear" not in events

            if stage == "acknowledged":
                tail, _ = await asyncio.wait_for(marks.get(), timeout=1)
                await serializer.deserialize(json.dumps(tail))
                await asyncio.wait_for(
                    asyncio.shield(transport._protected_playback._task), timeout=1
                )
        elif timeout_case:
            if stage == "missing-ack":
                await asyncio.wait_for(marks.get(), timeout=1)
            await asyncio.wait_for(asyncio.shield(transport._protected_playback._task), timeout=1)
            assert not serializer._playback_marks

        if stage == "acknowledged" or timeout_case:
            assert "clear" not in events
            interrupt_after = sent_samples + 1
            media.clear()
            ordinary = TTSAudioRawFrame(b"\x10\x00" * 320, _SAMPLE_RATE, 1)
            await transport.process_frame(ordinary, direction)
            await asyncio.wait_for(media.wait(), timeout=1)
            await interrupt()
            assert events.count("clear") == 1
    finally:
        await transport.process_frame(CancelFrame(), direction)
        await transport.cleanup()
