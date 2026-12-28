#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for the eval harness's client transport and its recorder.

The transport runs in a pipeline against a stand-in bot: a WebSocket server
that keeps what the harness sends and sends it the bot's messages.
"""

import asyncio
import base64
import contextlib
import json
import socket
import tempfile
import time
import unittest
import wave
from collections.abc import AsyncIterator
from pathlib import Path
from unittest.mock import patch

import websockets

import pipecat.processors.frameworks.rtvi.models as RTVI
from pipecat.evals import client_transport
from pipecat.evals.client_transport import FRAME_S, EvalClientRecorder, EvalClientTransport
from pipecat.evals.serializer import (
    EVAL_BOT_AUDIO_TYPE,
    EvalClientSerializer,
    EvalConnectionFlags,
    parse_eval_connect,
)
from pipecat.frames.frames import (
    EndFrame,
    Frame,
    InputAudioRawFrame,
    InputTransportMessageFrame,
    InterruptionFrame,
    OutputAudioRawFrame,
)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineParams, PipelineWorker
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.transports.websocket.client import WebsocketClientParams
from pipecat.workers.runner import WorkerRunner

SR = 16000
CHUNK_BYTES = int(SR * FRAME_S) * 2  # one 40 ms frame, 16-bit mono


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("localhost", 0))
        return s.getsockname()[1]


def _is_silence(pcm: bytes) -> bool:
    return pcm == b"\x00" * len(pcm)


def _speech_bytes(pcm: bytes) -> int:
    """How many bytes of ``pcm`` are non-silent samples."""
    return 2 * sum(1 for i in range(0, len(pcm), 2) if pcm[i : i + 2] != b"\x00\x00")


async def _read_wav(recorder: EvalClientRecorder) -> bytes:
    """The recording ``recorder`` writes, as PCM."""
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "recording.wav"
        await recorder.write(str(path))
        with wave.open(str(path), "rb") as wav:
            return wav.readframes(wav.getnframes())


class _Bot:
    """A bot's WebSocket server: keeps what the harness sends, and sends it messages."""

    def __init__(self):
        self.received: list[str | bytes] = []
        self.connected = asyncio.Event()
        self._websocket = None

    async def handler(self, websocket):
        self._websocket = websocket
        self.connected.set()
        with contextlib.suppress(websockets.ConnectionClosed):
            async for message in websocket:
                self.received.append(message)

    async def send(self, message_type: str, data: dict | None = None):
        assert self._websocket is not None
        message = {"label": RTVI.MESSAGE_LABEL, "type": message_type}
        if data is not None:
            message["data"] = data
        await self._websocket.send(json.dumps(message))

    def messages(self) -> list[dict]:
        return [json.loads(m) for m in self.received]

    def audio(self) -> list[bytes]:
        """The user audio the harness sent, one chunk per message."""
        return [
            base64.b64decode(m["data"]["base64Audio"])
            for m in self.messages()
            if m.get("type") == "raw-audio"
        ]


class _FrameRecorder(FrameProcessor):
    """Passes every frame on, keeping each one it sees going downstream."""

    def __init__(self):
        super().__init__()
        self.frames: list[Frame] = []

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        if direction == FrameDirection.DOWNSTREAM:
            self.frames.append(frame)
        await self.push_frame(frame, direction)


@contextlib.asynccontextmanager
async def _connected(
    *,
    audio_in: bool = False,
    audio_out: bool = False,
    flags: EvalConnectionFlags | None = None,
    recorder: EvalClientRecorder | None = None,
) -> AsyncIterator[tuple[_Bot, PipelineWorker, _FrameRecorder]]:
    """Run the harness's transport in a pipeline, connected to a stand-in bot."""
    bot = _Bot()
    port = _free_port()
    async with websockets.serve(bot.handler, "localhost", port):
        transport = EvalClientTransport(
            f"ws://localhost:{port}",
            WebsocketClientParams(
                serializer=EvalClientSerializer(),
                audio_in_enabled=audio_in,
                audio_out_enabled=audio_out,
            ),
            flags=flags,
            recorder=recorder,
        )
        frames = _FrameRecorder()
        worker = PipelineWorker(
            Pipeline([transport.input(), frames, transport.output()]),
            params=PipelineParams(audio_in_sample_rate=SR, audio_out_sample_rate=SR),
            cancel_on_idle_timeout=False,
        )
        runner = WorkerRunner(handle_sigint=False)
        await runner.add_workers(worker)
        run_task = asyncio.create_task(runner.run())
        try:
            await asyncio.wait_for(bot.connected.wait(), timeout=5)
            yield bot, worker, frames
            await worker.queue_frame(EndFrame())
            await asyncio.wait_for(run_task, timeout=5)
        finally:
            if not run_task.done():
                await runner.cancel()
                run_task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await run_task


async def _wait_for(condition, timeout: float = 5.0):
    """Wait until ``condition()`` holds."""
    async with asyncio.timeout(timeout):
        while not condition():
            await asyncio.sleep(0.01)


class TestEvalHarnessOutput(unittest.IsolatedAsyncioTestCase):
    """The output streams queued audio at real time, silence otherwise."""

    async def test_paces_queued_audio_then_silence(self):
        utterance = b"\x01\x02" * (SR * 12 // 100)  # 120ms -> three 40ms chunks
        async with _connected(audio_out=True) as (bot, worker, _):
            started = time.monotonic()
            await worker.queue_frames(
                [OutputAudioRawFrame(audio=utterance, sample_rate=SR, num_channels=1)]
            )
            await asyncio.sleep(0.3)
            elapsed = time.monotonic() - started
            sent = bot.audio()

        speech = [pcm for pcm in sent if not _is_silence(pcm)]
        self.assertEqual(b"".join(speech), utterance)  # full utterance, in order
        self.assertTrue(all(len(pcm) == CHUNK_BYTES for pcm in speech))
        self.assertIn(b"\x00" * CHUNK_BYTES, sent)  # silence keeps flowing
        # Real-time pacing: one frame per 40ms tick since the connection, not hundreds.
        self.assertLess(len(sent), int(elapsed / FRAME_S) + 10)

    async def test_interruption_drops_the_unsent_audio(self):
        utterance = b"\x01\x00" * (SR * 2)  # 2s
        recorder = EvalClientRecorder(SR)
        async with _connected(audio_out=True, recorder=recorder) as (bot, worker, _):
            await worker.queue_frames(
                [OutputAudioRawFrame(audio=utterance, sample_rate=SR, num_channels=1)]
            )
            await _wait_for(lambda: any(not _is_silence(pcm) for pcm in bot.audio()))
            await worker.queue_frames([InterruptionFrame()])
            sent_before = len(b"".join(pcm for pcm in bot.audio() if not _is_silence(pcm)))
            await asyncio.sleep(0.3)
            speech = b"".join(pcm for pcm in bot.audio() if not _is_silence(pcm))

        # Only what was on its way when the interruption came still goes out.
        self.assertLess(len(speech), sent_before + 3 * CHUNK_BYTES)
        self.assertLess(len(speech), len(utterance) // 2)
        # The recording keeps only the audio that went out.
        self.assertLess(_speech_bytes(await _read_wav(recorder)), len(utterance) // 2)


class TestEvalHarnessInput(unittest.IsolatedAsyncioTestCase):
    """The input buffers the bot's audio and drops what is unplayed at an interruption."""

    async def test_bot_interrupted_drops_the_unplayed_audio(self):
        audio = b"\x01\x00" * (SR * 2)  # 2s
        recorder = EvalClientRecorder(SR)
        async with _connected(audio_in=True, recorder=recorder) as (bot, _, frames):

            def played() -> list[bytes]:
                return [
                    f.audio
                    for f in frames.frames
                    if isinstance(f, InputAudioRawFrame) and not _is_silence(f.audio)
                ]

            await bot.send(
                EVAL_BOT_AUDIO_TYPE, {"audio": base64.b64encode(audio).decode(), "sampleRate": SR}
            )
            await _wait_for(lambda: played())
            await bot.send("bot-interrupted")
            await _wait_for(
                lambda: any(
                    isinstance(f, InputTransportMessageFrame)
                    and f.message.get("type") == "bot-interrupted"
                    for f in frames.frames
                )
            )
            interrupted_at = len(frames.frames)
            await asyncio.sleep(0.3)
            after = frames.frames[interrupted_at:]

        self.assertLess(len(b"".join(played())), len(audio) // 2)
        # Once the bot is interrupted, its unplayed audio never plays.
        self.assertTrue(
            all(_is_silence(f.audio) for f in after if isinstance(f, InputAudioRawFrame))
        )
        self.assertTrue(any(isinstance(f, InputAudioRawFrame) for f in after))
        # The recording keeps only the audio that played.
        self.assertLess(_speech_bytes(await _read_wav(recorder)), len(audio) // 2)


class TestEvalClientTransportConnect(unittest.IsolatedAsyncioTestCase):
    async def test_sends_eval_connect_before_client_ready(self):
        flags = EvalConnectionFlags(skip_tts=True)
        async with _connected(flags=flags) as (bot, _, _):
            await _wait_for(lambda: len(bot.received) >= 2)
            messages = bot.messages()

        self.assertEqual(parse_eval_connect(messages[0]), flags)
        self.assertEqual(messages[1]["type"], "client-ready")


class TestRecorderTrack(unittest.IsolatedAsyncioTestCase):
    """A side of the recording lays its chunks out on a playout timeline; silence only for real pauses."""

    CHUNK_S = 0.04
    CHUNK = b"\x01\x00" * int(SR * CHUNK_S)  # 40ms of non-silent samples

    async def _recording(
        self, arrivals: list[float], *, drop: int = 0, starts_at: float | None = None
    ) -> bytes:
        """The recording of the user's side, fed one CHUNK at each arrival time (seconds).

        ``drop`` bytes are dropped from its end. With ``starts_at``, the bot's
        side starts the recording then, with a chunk of silence.
        """
        recorder = EvalClientRecorder(SR)
        with patch.object(client_transport, "time") as fake_time:
            if starts_at is not None:
                fake_time.monotonic.return_value = starts_at
                recorder.add_bot(b"\x00" * len(self.CHUNK), SR)
            for at in arrivals:
                fake_time.monotonic.return_value = at
                recorder.add_user(self.CHUNK, SR)
        recorder.drop_user_tail(drop)
        return await _read_wav(recorder)

    @staticmethod
    def _paced(start: float, count: int, step: float = 0.04) -> list[float]:
        return [start + i * step for i in range(count)]

    async def _silence_s(self, arrivals: list[float]) -> float:
        """Seconds of inserted silence: the recording beyond the chunks themselves."""
        out = await self._recording(arrivals)
        return (len(out) - len(arrivals) * len(self.CHUNK)) / (SR * 2)

    async def test_real_time_stream_is_contiguous(self):
        jitter = [0, 0.01, -0.005, 0.008, 0, -0.01, 0.012, 0]
        arrivals = [t + j for t, j in zip(self._paced(10.0, 8), jitter)]
        self.assertEqual(await self._recording(arrivals), self.CHUNK * 8)

    async def test_pause_between_turns_is_silence(self):
        arrivals = self._paced(10.0, 5) + self._paced(10.0 + 5 * 0.04 + 1.0, 5)
        self.assertAlmostEqual(await self._silence_s(arrivals), 1.0, delta=0.001)

    async def test_receiver_hiccup_is_absorbed_by_the_source_lead(self):
        # The bot sends at twice real time: 20 chunks (0.8s of audio) in 0.4s, then
        # a 0.3s hole on the receiving side, then the rest. The hole is shorter than
        # the lead the source has built, so nothing in the recording moves.
        arrivals = self._paced(10.0, 20, step=0.02) + self._paced(10.7, 10, step=0.02)
        self.assertEqual(await self._recording(arrivals), self.CHUNK * 30)

    async def test_drop_tail_spans_chunks(self):
        out = await self._recording(self._paced(10.0, 3), drop=len(self.CHUNK) + 100)
        self.assertEqual(out, (self.CHUNK * 2)[: len(self.CHUNK) * 2 - 100])

    async def test_unpaced_pause_counts_from_the_end_of_playout(self):
        # A fast source (the user TTS) produces a turn in a burst; its playout
        # still takes the audio's duration, and the pause runs from that end.
        arrivals = [10.0 + i * 0.001 for i in range(10)] + [20.0]
        self.assertAlmostEqual(await self._silence_s(arrivals), 10.0 - 10 * 0.04, delta=0.001)

    async def test_lead_silence_aligns_to_the_recording_start(self):
        out = await self._recording(self._paced(12.0, 2), starts_at=10.0)
        self.assertEqual(out, b"\x00" * (2 * SR * 2) + self.CHUNK * 2)


if __name__ == "__main__":
    unittest.main()
