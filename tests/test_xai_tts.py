#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for XAIHttpTTSService and XAITTSService."""

import asyncio
import base64
import json
import unittest
from urllib.parse import parse_qs, urlparse

import aiohttp
import pytest
import websockets
from aiohttp import web
from websockets.asyncio.server import serve

from pipecat.frames.frames import (
    AggregatedTextFrame,
    ErrorFrame,
    InterruptionFrame,
    TTSAudioRawFrame,
    TTSSpeakFrame,
    TTSStartedFrame,
    TTSStoppedFrame,
    TTSTextFrame,
)
from pipecat.services.xai.tts import (
    XAIHttpTTSService,
    XAITTSService,
    XAITTSSettings,
    XAIWebsocketTTSSettings,
)
from pipecat.tests.utils import run_test


@pytest.mark.asyncio
async def test_run_xai_tts_success(aiohttp_client):
    """xAI TTS should send the documented request body and emit PCM frames."""

    request_bodies = []
    pcm_audio = b"\x00\x01\x02\x03" * 1024

    async def handler(request):
        request_bodies.append(await request.json())

        response = web.StreamResponse(
            status=200,
            reason="OK",
            headers={"Content-Type": "audio/pcm"},
        )
        await response.prepare(request)
        # Split mid-sample to check that emitted frames stay sample-aligned.
        await response.write(pcm_audio[:2047])
        await asyncio.sleep(0.01)
        await response.write(pcm_audio[2047:])
        await response.write_eof()
        return response

    app = web.Application()
    app.router.add_post("/v1/tts", handler)
    client = await aiohttp_client(app)
    base_url = str(client.make_url("/v1/tts"))

    async with aiohttp.ClientSession() as session:
        tts_service = XAIHttpTTSService(
            api_key="test-key",
            base_url=base_url,
            aiohttp_session=session,
            sample_rate=24000,
        )

        down_frames, _ = await run_test(
            tts_service,
            frames_to_send=[TTSSpeakFrame(text="Hello from xAI.")],
        )

    frame_types = [type(frame) for frame in down_frames]
    assert AggregatedTextFrame in frame_types
    assert TTSStartedFrame in frame_types
    assert TTSStoppedFrame in frame_types
    assert TTSTextFrame in frame_types

    audio_frames = [frame for frame in down_frames if isinstance(frame, TTSAudioRawFrame)]
    assert audio_frames
    assert all(frame.sample_rate == 24000 for frame in audio_frames)
    assert all(frame.num_channels == 1 for frame in audio_frames)
    assert all(len(frame.audio) % 2 == 0 for frame in audio_frames)
    assert b"".join(frame.audio for frame in audio_frames) == pcm_audio

    assert len(request_bodies) == 1
    assert request_bodies[0] == {
        "text": "Hello from xAI.",
        "voice_id": "eve",
        "language": "en",
        "output_format": {
            "codec": "pcm",
            "sample_rate": 24000,
        },
    }


@pytest.mark.asyncio
async def test_run_xai_websocket_tts_success():
    """xAI WS TTS should send text.delta+text.done and emit frames from audio.delta+audio.done."""

    captured: dict = {
        "request_path": None,
        "auth_header": None,
        "messages": [],
    }

    audio_bytes = b"\x00\x01\x02\x03" * 1024

    async def handler(ws):
        request = ws.request
        captured["request_path"] = request.path
        captured["auth_header"] = request.headers.get("Authorization")

        try:
            async for raw in ws:
                msg = json.loads(raw)
                captured["messages"].append(msg)
                if msg.get("type") == "text.done":
                    await ws.send(
                        json.dumps(
                            {
                                "type": "audio.delta",
                                "delta": base64.b64encode(audio_bytes).decode("ascii"),
                            }
                        )
                    )
                    await ws.send(json.dumps({"type": "audio.done", "trace_id": "test-trace"}))
        except websockets.ConnectionClosed:
            pass

    async with serve(handler, "127.0.0.1", 0) as server:
        host, port = next(iter(server.sockets)).getsockname()[:2]
        base_url = f"ws://{host}:{port}/v1/tts"

        tts_service = XAITTSService(
            api_key="test-key",
            base_url=base_url,
            sample_rate=24000,
        )

        down_frames, _ = await run_test(
            tts_service,
            frames_to_send=[TTSSpeakFrame(text="Hello from xAI."), _SleepAfterSpeak(0.3)],
        )

    frame_types = [type(frame) for frame in down_frames]
    assert TTSStartedFrame in frame_types
    assert TTSAudioRawFrame in frame_types
    assert TTSStoppedFrame in frame_types

    audio_frames = [frame for frame in down_frames if isinstance(frame, TTSAudioRawFrame)]
    assert audio_frames
    assert all(frame.sample_rate == 24000 for frame in audio_frames)
    assert all(frame.num_channels == 1 for frame in audio_frames)
    assert b"".join(f.audio for f in audio_frames) == audio_bytes

    assert captured["auth_header"] == "Bearer test-key"
    parsed = urlparse(captured["request_path"])
    query = parse_qs(parsed.query)
    assert query["voice"] == ["eve"]
    assert query["language"] == ["en"]
    assert query["codec"] == ["pcm"]
    assert query["sample_rate"] == ["24000"]

    types_sent = [m.get("type") for m in captured["messages"]]
    assert "text.delta" in types_sent
    assert "text.done" in types_sent
    delta_msg = next(m for m in captured["messages"] if m.get("type") == "text.delta")
    # A trailing space is appended so consecutive sentence segments don't glue.
    assert delta_msg["delta"] == "Hello from xAI. "


@pytest.mark.asyncio
async def test_xai_websocket_interruption_sends_text_clear():
    """On barge-in the WS service cancels via text.clear and keeps the socket open."""
    connections = []
    messages = []
    audio_bytes = b"\x00\x01\x02\x03" * 1024

    async def handler(ws):
        connections.append(ws)
        try:
            async for raw in ws:
                msg = json.loads(raw)
                messages.append(msg)
                if msg.get("type") == "text.done":
                    # Audio with no audio.done leaves the utterance in progress.
                    delta = base64.b64encode(audio_bytes).decode("ascii")
                    await ws.send(json.dumps({"type": "audio.delta", "delta": delta}))
        except websockets.ConnectionClosed:
            pass

    async with serve(handler, "127.0.0.1", 0) as server:
        host, port = next(iter(server.sockets)).getsockname()[:2]
        tts_service = XAITTSService(
            api_key="test-key", base_url=f"ws://{host}:{port}/v1/tts", sample_rate=24000
        )

        await run_test(
            tts_service,
            frames_to_send=[
                TTSSpeakFrame(text="Hello from xAI."),
                _SleepAfterSpeak(0.3),
                InterruptionFrame(),
                _SleepAfterSpeak(0.3),
            ],
        )

    assert {"type": "text.clear"} in messages
    assert len(connections) == 1


@pytest.mark.asyncio
async def test_xai_websocket_speaks_back_to_back_utterances():
    """The next utterance waits for audio.done, and each one keeps its own audio."""
    audio = {"First one. ": b"\x01\x00" * 1024, "Second one. ": b"\x02\x00" * 1024}
    events = []

    async def handler(ws):
        text = ""
        utterances = asyncio.Queue()

        async def synthesize():
            while True:
                delta = base64.b64encode(audio[await utterances.get()]).decode("ascii")
                await ws.send(json.dumps({"type": "audio.delta", "delta": delta}))
                events.append("audio.done")
                await ws.send(json.dumps({"type": "audio.done", "trace_id": "t"}))

        synthesis = asyncio.create_task(synthesize())
        try:
            async for raw in ws:
                msg = json.loads(raw)
                events.append(msg["type"])
                if msg["type"] == "text.delta":
                    text += msg["delta"]
                elif msg["type"] == "text.done":
                    utterances.put_nowait(text)
                    text = ""
        except websockets.ConnectionClosed:
            pass
        finally:
            synthesis.cancel()

    async with serve(handler, "127.0.0.1", 0) as server:
        host, port = next(iter(server.sockets)).getsockname()[:2]
        tts_service = XAITTSService(
            api_key="test-key", base_url=f"ws://{host}:{port}/v1/tts", sample_rate=24000
        )

        down_frames, up_frames = await run_test(
            tts_service,
            frames_to_send=[
                TTSSpeakFrame(text="First one."),
                TTSSpeakFrame(text="Second one."),
            ],
        )

    assert events == ["text.delta", "text.done", "audio.done"] * 2

    contexts = [frame.context_id for frame in down_frames if isinstance(frame, TTSStartedFrame)]
    spoken = [
        b"".join(
            frame.audio
            for frame in down_frames
            if isinstance(frame, TTSAudioRawFrame) and frame.context_id == context_id
        )
        for context_id in contexts
    ]
    assert spoken == list(audio.values())
    assert not any(isinstance(frame, ErrorFrame) for frame in up_frames)


@pytest.mark.asyncio
async def test_xai_websocket_settings_in_url():
    """Tunable settings appear as query params; booleans are lowercased for the URL."""
    captured: dict = {"request_path": None}

    async def handler(ws):
        captured["request_path"] = ws.request.path
        try:
            async for raw in ws:
                msg = json.loads(raw)
                if msg.get("type") == "text.done":
                    await ws.send(json.dumps({"type": "audio.done", "trace_id": "t"}))
        except websockets.ConnectionClosed:
            pass

    async with serve(handler, "127.0.0.1", 0) as server:
        host, port = next(iter(server.sockets)).getsockname()[:2]
        base_url = f"ws://{host}:{port}/v1/tts"

        tts_service = XAITTSService(
            api_key="test-key",
            base_url=base_url,
            sample_rate=24000,
            settings=XAIWebsocketTTSSettings(
                speed=1.2,
                optimize_streaming_latency=2,
                text_normalization=True,
                with_timestamps=False,
            ),
        )

        await run_test(
            tts_service,
            frames_to_send=[TTSSpeakFrame(text="Hello from xAI."), _SleepAfterSpeak(0.3)],
        )

    query = parse_qs(urlparse(captured["request_path"]).query)
    assert query["speed"] == ["1.2"]
    assert query["optimize_streaming_latency"] == ["2"]
    assert query["text_normalization"] == ["true"]
    assert query["with_timestamps"] == ["false"]


@pytest.mark.asyncio
async def test_xai_http_settings_in_body(aiohttp_client):
    """Tunable settings and language=auto appear in the HTTP request body."""
    request_bodies = []

    async def handler(request):
        request_bodies.append(await request.json())

        response = web.StreamResponse(
            status=200,
            reason="OK",
            headers={"Content-Type": "audio/pcm"},
        )
        await response.prepare(request)
        await response.write(b"\x00\x01\x02\x03" * 1024)
        await response.write_eof()
        return response

    app = web.Application()
    app.router.add_post("/v1/tts", handler)
    client = await aiohttp_client(app)
    base_url = str(client.make_url("/v1/tts"))

    async with aiohttp.ClientSession() as session:
        tts_service = XAIHttpTTSService(
            api_key="test-key",
            base_url=base_url,
            aiohttp_session=session,
            sample_rate=24000,
            settings=XAITTSSettings(
                language="auto",
                speed=1.2,
                optimize_streaming_latency=2,
                text_normalization=True,
            ),
        )

        await run_test(tts_service, frames_to_send=[TTSSpeakFrame(text="Hello from xAI.")])

    assert len(request_bodies) == 1
    body = request_bodies[0]
    assert body["language"] == "auto"
    assert body["speed"] == 1.2
    assert body["optimize_streaming_latency"] == 2
    assert body["text_normalization"] is True
    assert "with_timestamps" not in body


@pytest.mark.asyncio
async def test_xai_websocket_audio_clear_handled():
    """A server audio.clear ack is handled without producing an error."""
    audio_bytes = b"\x00\x01\x02\x03" * 1024

    async def handler(ws):
        try:
            async for raw in ws:
                msg = json.loads(raw)
                if msg.get("type") == "text.done":
                    await ws.send(json.dumps({"type": "audio.clear"}))
                    await ws.send(
                        json.dumps(
                            {
                                "type": "audio.delta",
                                "delta": base64.b64encode(audio_bytes).decode("ascii"),
                            }
                        )
                    )
                    await ws.send(json.dumps({"type": "audio.done", "trace_id": "t"}))
        except websockets.ConnectionClosed:
            pass

    async with serve(handler, "127.0.0.1", 0) as server:
        host, port = next(iter(server.sockets)).getsockname()[:2]
        base_url = f"ws://{host}:{port}/v1/tts"

        tts_service = XAITTSService(api_key="test-key", base_url=base_url, sample_rate=24000)

        down_frames, up_frames = await run_test(
            tts_service,
            frames_to_send=[TTSSpeakFrame(text="Hello from xAI."), _SleepAfterSpeak(0.3)],
        )

    assert not any(isinstance(frame, ErrorFrame) for frame in down_frames + up_frames)


async def _spoken_words(text: str, timestamp_deltas: list[dict]) -> list[TTSTextFrame]:
    """Speak through a server that sends these timestamp payloads, and return the words."""
    audio_bytes = b"\x00\x01\x02\x03" * 1024

    async def handler(ws):
        try:
            async for raw in ws:
                msg = json.loads(raw)
                if msg.get("type") == "text.done":
                    delta = base64.b64encode(audio_bytes).decode("ascii")
                    await ws.send(json.dumps({"type": "audio.delta", "delta": delta}))
                    for timestamps in timestamp_deltas:
                        await ws.send(
                            json.dumps(
                                {"type": "audio.delta", "delta": "", "audio_timestamps": timestamps}
                            )
                        )
                    await ws.send(json.dumps({"type": "audio.done", "trace_id": "t"}))
        except websockets.ConnectionClosed:
            pass

    async with serve(handler, "127.0.0.1", 0) as server:
        host, port = next(iter(server.sockets)).getsockname()[:2]
        tts_service = XAITTSService(
            api_key="test-key", base_url=f"ws://{host}:{port}/v1/tts", sample_rate=24000
        )

        down_frames, _ = await run_test(
            tts_service,
            frames_to_send=[TTSSpeakFrame(text=text), _SleepAfterSpeak(0.3)],
        )

    return [frame for frame in down_frames if isinstance(frame, TTSTextFrame)]


def _start_offsets(words: list[TTSTextFrame]) -> list[float]:
    """Each word's start, in seconds after the first word's."""
    pts = [frame.pts for frame in words]
    assert all(p is not None for p in pts)
    return [(p - pts[0]) / 1e9 for p in pts]  # pyright: ignore[reportOperatorIssue]


@pytest.mark.asyncio
async def test_xai_word_times_splits_and_carries_partials():
    """Character timings convert to absolute word starts, carrying partials across chunks."""
    # Chunk 1: "Hi there", where "there" has no terminating space, so it is partial.
    chars = ["H", "i", " ", "t", "h", "e", "r", "e"]
    times = [[i * 0.1, (i + 1) * 0.1] for i in range(len(chars))]
    # Chunk 2: "! ok" finishes "there!" then starts "ok", which audio.done ends. xAI
    # times are absolute across the utterance, so they are used as-is (no offset).
    chars2 = ["!", " ", "o", "k"]
    times2 = [[2.0, 2.05], [2.05, 2.1], [2.1, 2.15], [2.15, 2.2]]

    words = await _spoken_words(
        "Hi there! ok",
        [
            {"graph_chars": chars, "graph_times": times},
            {"graph_chars": chars2, "graph_times": times2},
        ],
    )

    assert [frame.text for frame in words] == ["Hi", "there!", "ok"]
    assert _start_offsets(words) == pytest.approx([0.0, 0.3, 2.1])


@pytest.mark.asyncio
async def test_xai_word_times_length_mismatch_is_safe():
    """A chars/times length mismatch yields no words and preserves the partial."""
    words = await _spoken_words(
        "Hi there",
        [
            {"graph_chars": list("Hi th"), "graph_times": [[i * 0.1, 0.0] for i in range(5)]},
            {"graph_chars": ["a", "b"], "graph_times": [[0.0, 0.1]]},
            {"graph_chars": list("ere"), "graph_times": [[i * 0.1, 0.0] for i in range(5, 8)]},
        ],
    )

    assert [frame.text for frame in words] == ["Hi", "there"]
    assert _start_offsets(words) == pytest.approx([0.0, 0.3])


@pytest.mark.asyncio
async def test_xai_websocket_emits_word_timestamps():
    """With with_timestamps enabled, the WS service emits TTSTextFrames per word."""
    audio_bytes = b"\x00\x01\x02\x03" * 1024
    chars = list("Hello world")
    times = [[i * 0.1, (i + 1) * 0.1] for i in range(len(chars))]

    async def handler(ws):
        try:
            async for raw in ws:
                msg = json.loads(raw)
                if msg.get("type") == "text.done":
                    await ws.send(
                        json.dumps(
                            {
                                "type": "audio.delta",
                                "delta": base64.b64encode(audio_bytes).decode("ascii"),
                                "audio_timestamps": {"graph_chars": chars, "graph_times": times},
                                "audio_duration": 1.1,
                            }
                        )
                    )
                    await ws.send(json.dumps({"type": "audio.done", "trace_id": "t"}))
        except websockets.ConnectionClosed:
            pass

    async with serve(handler, "127.0.0.1", 0) as server:
        host, port = next(iter(server.sockets)).getsockname()[:2]
        base_url = f"ws://{host}:{port}/v1/tts"

        tts_service = XAITTSService(
            api_key="test-key",
            base_url=base_url,
            sample_rate=24000,
            settings=XAIWebsocketTTSSettings(with_timestamps=True),
        )

        down_frames, _ = await run_test(
            tts_service,
            frames_to_send=[TTSSpeakFrame(text="Hello world"), _SleepAfterSpeak(0.3)],
        )

    words = [frame.text for frame in down_frames if isinstance(frame, TTSTextFrame)]
    joined = "".join(words)
    assert "Hello" in joined
    assert "world" in joined


@pytest.mark.asyncio
async def test_xai_websocket_word_timestamps_from_audioless_delta():
    """xAI sends timestamps in their own (audio-less) deltas; they must still emit words."""
    audio_bytes = b"\x00\x01\x02\x03" * 1024
    chars = list("Hi there")
    times = [[i * 0.1, (i + 1) * 0.1] for i in range(len(chars))]

    async def handler(ws):
        try:
            async for raw in ws:
                msg = json.loads(raw)
                if msg.get("type") == "text.done":
                    # Audio arrives first with no timestamps...
                    await ws.send(
                        json.dumps(
                            {
                                "type": "audio.delta",
                                "delta": base64.b64encode(audio_bytes).decode("ascii"),
                            }
                        )
                    )
                    # ...then timestamps arrive in a delta carrying no audio.
                    await ws.send(
                        json.dumps(
                            {
                                "type": "audio.delta",
                                "delta": "",
                                "audio_timestamps": {"graph_chars": chars, "graph_times": times},
                            }
                        )
                    )
                    await ws.send(json.dumps({"type": "audio.done", "trace_id": "t"}))
        except websockets.ConnectionClosed:
            pass

    async with serve(handler, "127.0.0.1", 0) as server:
        host, port = next(iter(server.sockets)).getsockname()[:2]
        base_url = f"ws://{host}:{port}/v1/tts"

        tts_service = XAITTSService(api_key="test-key", base_url=base_url, sample_rate=24000)

        down_frames, _ = await run_test(
            tts_service,
            frames_to_send=[TTSSpeakFrame(text="Hi there"), _SleepAfterSpeak(0.3)],
        )

    joined = "".join(frame.text for frame in down_frames if isinstance(frame, TTSTextFrame))
    assert "Hi" in joined
    assert "there" in joined


# Small helper imported lazily to avoid circular import in fixture-lite tests.
def _SleepAfterSpeak(duration: float):
    from pipecat.tests.utils import SleepFrame

    return SleepFrame(sleep=duration)


if __name__ == "__main__":
    unittest.main()
