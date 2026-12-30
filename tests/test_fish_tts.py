#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Unit tests for Fish Audio TTS."""

import asyncio
from typing import Any

import ormsgpack
import pytest
from websockets.asyncio.client import connect as websocket_connect
from websockets.asyncio.server import serve
from websockets.exceptions import ConnectionClosedError
from websockets.protocol import State

from pipecat import version as pipecat_version
from pipecat.adapters.tts.base_expression_adapter import BaseExpressionAdapter
from pipecat.adapters.tts.services.fish_adapter import (
    FishAudioPairedTagExpressionAdapter,
    FishAudioS2ExpressionAdapter,
)
from pipecat.frames.frames import (
    AggregatedTextFrame,
    BotStartedSpeakingFrame,
    ErrorFrame,
    Frame,
    InterruptionFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
    OutputAudioRawFrame,
    StartFrame,
    TTSAudioRawFrame,
    TTSSpeakFrame,
    TTSStartedFrame,
    TTSTextFrame,
    TTSUpdateSettingsFrame,
)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineParams
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import LLMContextAggregatorPair
from pipecat.services.fish.tts import FishAudioTTSService
from pipecat.services.tts_service import TextAggregationMode
from pipecat.tests.utils import SleepFrame, WaitUntilFrame, run_test
from pipecat.transports.base_output import BaseOutputTransport
from pipecat.transports.base_transport import TransportParams
from pipecat.utils.types import NOT_GIVEN
from tests.websocket_service_helpers import ServiceRun, wait_until

TOTAL = "Your total is $42.50, and we close at 3:30pm."
QUESTION = "Is that all right?"
HELLO = "Hello there."
RECEIPT = "You paid $1,249.99 on 12/25/2026, saved 15%, and earned 2,480 points."
JAPANESE = "ご注文は、300円です。"
THAI = "ราคา 300 บาทครับ"
ARRAY_INDEX = "Set items[0] to true."
QUOTED_BRACKETS = 'He wrote "[sic]" after it.'
LAUGH = "Well [laughing] that was fun."
SETUP_LINK = "[setup guide](https://example.com/setup)"
WIKI_LINK = "[Mercury](https://en.wikipedia.org/wiki/Mercury_(planet))"
MAIL_LINK = "[our team](mailto:help@example.com)"
CITATION = "[[1]](https://example.com/report)"
CHINESE = "您的订单已送到。"
CHINESE_QUESTION = "可以吗？"

# What Fish Audio sent for a text: the length of its audio in seconds, and what each
# audio message reported as spoken so far, as "<text> <start> <end>". Fish splits words
# at symbols, reports no tags, and can correct a chunk's times in its last message.
CAPTURED: dict[str, tuple[float, list[str]]] = {
    TOTAL: (
        4.876,
        [
            "Your 0.0 0.16",
            "Your 0.0 0.16, total 0.16 0.48, is 0.48 0.56",
            "Your 0.0 0.16, total 0.16 0.48, is 0.48 0.56, 42 0.8 1.2",
            "Your 0.0 0.16, total 0.16 0.48, is 0.48 0.56, 42 0.8 1.2, 50 1.2 1.6, and 1.6 1.76",
            "Your 0.0 0.16, total 0.16 0.48, is 0.48 0.56, 42 0.8 1.2, 50 1.2 1.6, and 1.6 1.76, "
            "we 1.76 2.08, close 3.04 3.36, at 3.36 3.6, 3 3.6 3.84, 30pm 4.16 4.64",
            "Your 0.0 0.08, total 0.08 0.48, is 0.48 0.56, 42 0.8 1.2, 50 1.2 1.6, and 1.6 1.76, "
            "we 1.76 2.08, close 3.04 3.36, at 3.36 3.6, 3 3.6 3.84, 30pm 4.16 4.64",
        ],
    ),
    QUESTION: (
        0.836,
        [
            "Is 0.0 0.08, that 0.08 0.24, all 0.24 0.32, right 0.32 0.56",
            "Is 0.0 0.08, that 0.08 0.24, all 0.24 0.32, right 0.32 0.56",
        ],
    ),
    # Fish times "12" before the "on" ahead of it, and corrects that at the end.
    RECEIPT: (
        12.861,
        [
            "You 0.0 0.24, paid 0.24 0.48, 1 0.48 0.88, 249 0.88 1.36, 99 1.36 2.16",
            "You 0.0 0.24, paid 0.24 0.48, 1 0.48 0.88, 249 0.88 1.36, 99 1.36 2.16, on 2.16 2.16",
            "You 0.0 0.24, paid 0.24 0.48, 1 0.48 0.88, 249 0.88 1.36, 99 1.36 2.16, on 2.16 2.16, "
            "12 1.6 2.0, 25 2.0 3.28, 2026 3.28 4.4, saved 4.4 4.4, 15 4.4 5.04, and 8.96 8.96, "
            "earned 9.12 9.44, 2 9.6 9.76, 480 9.76 10.48, points 11.68 12.32",
            "You 0.0 0.24, paid 0.24 0.48, 1 0.48 0.88, 249 0.88 1.36, 99 1.36 2.16, on 2.16 2.16, "
            "12 2.16 2.16, 25 3.28 3.28, 2026 3.28 4.4, saved 4.4 4.4, 15 4.4 5.04, and 8.96 8.96, "
            "earned 9.12 9.44, 2 9.6 9.76, 480 9.76 10.48, points 11.68 12.32",
        ],
    ),
    HELLO: (
        0.836,
        [
            "Hello 0.0 0.24",
            "Hello 0.0 0.24, there 0.24 0.56",
            "Hello 0.0 0.24, there 0.24 0.56",
        ],
    ),
    JAPANESE: (
        1.997,
        [
            "ご 0.0 0.08",
            "ご 0.0 0.08, 注文 0.08 0.48, は 0.48 0.72",
            "ご 0.0 0.08, 注文 0.08 0.48, は 0.48 0.72, 3 0.88 0.96, 0 0.96 1.12",
            "ご 0.0 0.08, 注文 0.08 0.48, は 0.48 0.72, 3 0.88 0.96, 0 0.96 1.12, 0 1.12 1.36",
            "ご 0.0 0.08, 注文 0.08 0.48, は 0.48 0.72, 3 0.88 0.96, 0 0.96 1.12, 0 1.12 1.36, "
            "円 1.36 1.36, です 1.36 1.6",
        ],
    ),
    THAI: (
        1.44,
        [
            "",
            "ราคา 0.0 0.32, 300 0.4 0.72",
            "ราคา 0.0 0.32, 300 0.4 0.72",
            "ราคา 0.0 0.32, 300 0.4 0.72, บาทคร 0.96 0.96, บ 1.12 1.12",
        ],
    ),
    CHINESE: (
        1.347,
        [
            "您 0.0 0.08",
            "您 0.0 0.08, 的 0.08 0.16, 订 0.16 0.4, 单 0.4 0.56, 已 0.56 0.64",
            "您 0.0 0.08, 的 0.08 0.16, 订 0.16 0.4, 单 0.4 0.56, 已 0.56 0.64, 送 0.64 0.88",
            "您 0.0 0.08, 的 0.08 0.16, 订 0.16 0.4, 单 0.4 0.56, 已 0.56 0.64, 送 0.64 0.88, "
            "到 0.88 1.2",
        ],
    ),
    CHINESE_QUESTION: (
        0.697,
        ["可 0.0 0.08, 以 0.08 0.16, 吗 0.16 0.48", "可 0.0 0.08, 以 0.08 0.16, 吗 0.16 0.48"],
    ),
    "[excited] Great news!": (
        1.207,
        ["", "Great 0.0 0.32", "Great 0.0 0.32, news 0.72 0.8", "Great 0.0 0.32, news 0.72 0.8"],
    ),
    "[laughing][excited] It works.": (
        1.858,
        ["It 0.0 0.08", "It 0.0 0.08", "It 0.0 0.08, works 0.88 0.96"],
    ),
    "[excited] <emphasis>Really.</emphasis> [sighing]": (
        2.226,
        ["", "", "Really 0.0 0.8", "Really 0.0 0.8", "Really 0.0 0.8"],
    ),
    "[excited] <whisper>Go on.</whisper> [sighing]": (
        3.341,
        ["", "Go 0.0 0.16", "Go 0.0 0.16, on 0.16 0.88", "Go 0.0 0.16, on 2.16 2.16"],
    ),
    "[laughing]": (1.207, ["", "", ""]),
    'She said "[whispering] come here" and left.': (
        2.598,
        [
            "She 0.0 0.16, said 0.24 0.48, come 0.88 1.04",
            "She 0.0 0.16, said 0.24 0.48, come 0.88 1.04, here 1.04 1.44, and 1.76 1.92, "
            "left 1.92 2.08",
            "She 0.0 0.16, said 0.24 0.4, come 0.88 1.04, here 1.04 1.44, and 1.76 1.92, "
            "left 1.92 2.08",
        ],
    ),
    'She said "<whisper>come here</whisper>" and left.': (
        2.923,
        [
            "She 0.0 0.24, said 0.24 0.72, come 0.96 1.2",
            "She 0.0 0.24, said 0.24 0.72, come 0.96 1.2, here 1.2 1.2, and 1.92 2.08, "
            "left 2.08 2.56",
            "She 0.0 0.24, said 0.24 0.64, come 0.96 1.2, here 1.2 1.2, and 1.92 2.08, "
            "left 2.08 2.56",
        ],
    ),
    "He said (<emphasis>no)</emphasis> twice.": (
        2.551,
        [
            "He 0.0 0.24, said 0.24 0.64",
            "He 0.0 0.24, said 0.24 0.64, no 0.64 1.36, twice 1.52 2.16",
            "He 0.0 0.24, said 0.24 0.64, no 0.64 1.36, twice 1.52 2.16",
        ],
    ),
    "One <emphasis>collar</emphasis> and two <emphasis>sleeves.</emphasis>": (
        3.016,
        [
            "One 0.0 0.4, collar 0.4 1.04, and 1.12 1.28",
            "One 0.0 0.4, collar 0.4 1.04, and 1.12 1.28, two 1.28 1.6, sleeves 1.68 2.4",
            "One 0.0 0.4, collar 0.4 1.04, and 1.12 1.28, two 1.28 1.68, sleeves 1.68 2.4",
        ],
    ),
    "今日は[emphasis] とても楽しい。": (
        1.762,
        [
            "今日 0.0 0.24, は 0.24 0.4, とても 0.48 0.96",
            "今日 0.0 0.24, は 0.24 0.4, とても 0.48 0.96, 楽しい 0.96 1.52",
            "今日 0.0 0.24, は 0.24 0.4, とても 0.48 0.88, 楽しい 0.96 1.52",
        ],
    ),
    "Nice to meet you 😊": (
        1.019,
        [
            "Nice 0.0 0.16, to 0.24 0.32, meet 0.32 0.48",
            "Nice 0.0 0.16, to 0.24 0.32, meet 0.32 0.48, you 0.48 0.8",
            "Nice 0.0 0.16, to 0.24 0.32, meet 0.32 0.48, you 0.48 0.8",
        ],
    ),
    ARRAY_INDEX: (
        1.53,
        [
            "",
            "Set 0.0 0.16, items 0.24 0.64",
            "Set 0.0 0.16, items 0.24 0.64, to 0.8 0.88, true 0.96 1.2",
            "Set 0.0 0.16, items 0.24 0.64, to 0.8 0.88, true 0.96 1.2",
        ],
    ),
    QUOTED_BRACKETS: (
        2.04,
        [
            "He 0.0 0.08",
            "He 0.0 0.08, wrote 0.08 0.4, after 0.48 0.72",
            "He 0.0 0.08, wrote 0.08 0.4, after 0.48 0.72, it 1.12 1.2",
            "He 0.0 0.08, wrote 0.08 0.4, after 0.48 1.12, it 1.6 1.76",
        ],
    ),
    LAUGH: (
        2.412,
        [
            "",
            "Well 0.0 0.32",
            "Well 0.0 0.32, that 1.36 1.52, was 1.52 1.68, fun 1.76 2.16",
            "Well 0.0 0.32, that 1.36 1.52, was 1.52 1.68, fun 1.76 2.16",
        ],
    ),
    # Spoken by s3-pro, which reads a link's text.
    f"Open the {SETUP_LINK} and tell me.": (
        1.808,
        [
            "Open 0.0 0.24, the 0.24 0.32, setup 0.4 0.64",
            "Open 0.0 0.24, the 0.24 0.32, setup 0.4 0.64, guide 0.72 0.96, and 1.04 1.12",
            "Open 0.0 0.24, the 0.24 0.32, setup 0.4 0.64, guide 0.72 0.96, and 1.04 1.12, "
            "tell 1.2 1.36, me 1.36 1.6",
            "Open 0.0 0.24, the 0.24 0.32, setup 0.4 0.64, guide 0.72 0.96, and 1.04 1.12, "
            "tell 1.2 1.36, me 1.36 1.6",
        ],
    ),
    f"Read about {WIKI_LINK} today.": (
        1.483,
        [
            "Read 0.0 0.16, about 0.16 0.4",
            "Read 0.0 0.16, about 0.16 0.4, Mercury 0.4 0.8, today 0.8 1.28",
            "Read 0.0 0.16, about 0.16 0.4, Mercury 0.4 0.8, today 0.8 1.28",
        ],
    ),
    f"See the report {CITATION} for more details.": (
        2.644,
        [
            "See 0.0 0.24",
            "See 0.0 0.24, the 0.24 0.32",
            "See 0.0 0.24, the 0.24 0.32, report 0.32 0.8, for 0.8 1.28",
            "See 0.0 0.24, the 0.24 0.32, report 0.32 0.8, for 0.8 1.28, more 1.44 1.68, "
            "details 1.68 2.4",
            "See 0.0 0.24, the 0.24 0.32, report 0.32 0.8, for 0.8 0.88, more 1.44 1.68, "
            "details 1.68 2.4",
        ],
    ),
    # Spoken by s2.1-pro, which reads a link's address.
    f"Write to {MAIL_LINK} today.": (
        2.923,
        [
            "",
            "Write 0.0 0.32, to 0.4 0.72",
            "Write 0.0 0.32, to 0.4 0.72, mailto 0.88 1.44",
            "Write 0.0 0.32, to 0.4 0.8, mailto 0.88 1.44, help 1.52 1.52, example 1.76 1.76, "
            "com 2.0 2.24, today 2.24 2.72",
        ],
    ),
    "Your total is $42.50, and": (
        3.526,
        [
            "Your 0.0 0.16, total 0.16 0.48, is 0.48 0.64, 42 0.8 1.28",
            "Your 0.0 0.16, total 0.16 0.48, is 0.48 0.64, 42 0.8 1.28, 50 1.28 1.6, and 1.68 1.84",
            "Your 0.0 0.08, total 0.16 0.48, is 0.48 0.64, 42 0.8 1.28, 50 1.28 1.68, and 1.68 1.84",
        ],
    ),
    "we close at 3:30pm.": (
        1.855,
        [
            "we 0.0 0.08, close 0.08 0.4, at 0.4 0.56, 3 0.64 0.8",
            "we 0.0 0.08, close 0.08 0.4, at 0.4 0.56, 3 0.64 0.8, 30pm 1.2 1.6",
            "we 0.0 0.08, close 0.08 0.32, at 0.4 0.56, 3 0.64 0.8, 30pm 1.2 1.6",
        ],
    ),
}

SAMPLE_RATE = 24000
# The audio of each message after a text's first one, which carries the rest.
SHORT_AUDIO = b"\x01\x00" * 160


class FakeFishConnection:
    """One connection to the fake server, which speaks one session at a time."""

    def __init__(self, server: "FakeFish", uri: str, kwargs: dict[str, Any]):
        self.state = State.OPEN
        self.uri = uri
        self.kwargs = kwargs
        self.sent: list[dict[str, Any]] = []
        self.server = server
        self.incoming: asyncio.Queue[dict[str, Any] | Exception] = asyncio.Queue()
        self.is_speaking = False
        self.unspoken_text = ""
        self.chunk_count = 0
        self.audio_seconds = 0.0
        self.messages_left: int | None = None
        self.ending: dict[str, Any] | Exception | None = None

    @property
    def events(self) -> list[str]:
        return [message["event"] for message in self.sent]

    async def send(self, data: bytes):
        message = ormsgpack.unpackb(data)
        self.sent.append(message)
        event = message["event"]
        if event == "start":
            self._start()
        elif event == "text":
            self.unspoken_text += message["text"]
        elif event == "flush":
            self._speak()
        elif event == "stop":
            self._speak()
            if self.messages_left is None:
                self.incoming.put_nowait({"event": "finish", "reason": "stop"})

    def _start(self):
        if self.is_speaking:
            # Fish refuses the new session, and the running one sends nothing more.
            self.is_speaking = False
            error = (
                "A session is already active; send stop and wait for finish before the next start"
            )
            self.incoming.put_nowait({"event": "error", "error": error})
            return
        self.is_speaking = True
        self.chunk_count = 0
        self.audio_seconds = 0.0
        self.messages_left = None
        if self.server.cut_short:
            self.messages_left, self.ending = self.server.cut_short.pop(0)

    def _speak(self):
        text = self.unspoken_text.strip()
        self.unspoken_text = ""
        if not text or not self.is_speaking:
            return
        seconds, alignments = CAPTURED[text]
        if text in self.server.unaligned:
            alignments = [""] * len(alignments)
        for index, alignment in enumerate(alignments):
            if self.messages_left == 0:
                break
            if self.messages_left is not None:
                self.messages_left -= 1
            audio = SHORT_AUDIO
            if index == 0:
                audio = _first_audio(seconds, len(alignments))
            elif index == len(alignments) - 1:
                # A chunk's last message only repeats or corrects its words.
                audio = b""
            self.incoming.put_nowait(
                {
                    "event": "audio",
                    "audio": audio,
                    "content": text,
                    "alignment": _alignment(alignment, seconds),
                    "chunk_seq": self.chunk_count,
                    "chunk_audio_offset_sec": self.audio_seconds,
                }
            )
        self.chunk_count += 1
        self.audio_seconds += seconds
        if self.messages_left == 0 and self.ending:
            self.incoming.put_nowait(self.ending)
            self.ending = None

    async def ping(self):
        pass

    async def close(self):
        self.state = State.CLOSED

    async def __aiter__(self):
        while True:
            message = await self.incoming.get()
            if isinstance(message, Exception):
                self.state = State.CLOSED
                raise message
            if message["event"] in ("finish", "error"):
                self.is_speaking = False
            yield ormsgpack.packb(message)


class FakeFish:
    """A Fish Audio server that answers each text with the messages captured for it.

    ``cut_short`` ends the first sessions early, one entry each: how many audio
    messages the session sends, and the event or connection error that follows
    them, or None for a session that goes silent. Later sessions send everything.

    ``unaligned`` holds the texts whose messages carry no alignment, which Fish's
    protocol allows.
    """

    def __init__(self):
        self.connections: list[FakeFishConnection] = []
        self.cut_short: list[tuple[int, dict[str, Any] | Exception | None]] = []
        self.unaligned: list[str] = []

    @property
    def sent(self) -> list[dict[str, Any]]:
        return [message for connection in self.connections for message in connection.sent]

    @property
    def requests(self) -> list[dict[str, Any]]:
        return [message["request"] for message in self.sent if message["event"] == "start"]

    @property
    def texts(self) -> list[str]:
        return [message["text"] for message in self.sent if message["event"] == "text"]


def _first_audio(seconds: float, message_count: int) -> bytes:
    """What is left of a text's audio for its first message."""
    short_message_count = message_count - 2
    byte_count = 2 * round(seconds * SAMPLE_RATE) - short_message_count * len(SHORT_AUDIO)
    return b"\x01\x00" * (byte_count // 2)


def _alignment(alignment: str, seconds: float) -> dict[str, Any] | None:
    if not alignment:
        return None
    segments = []
    for piece in alignment.split(", "):
        text, start, end = piece.split(" ")
        segments.append({"text": text, "start": float(start), "end": float(end)})
    return {"segments": segments, "audio_duration": seconds}


@pytest.fixture
def fish(monkeypatch) -> FakeFish:
    """Route the service's connections to a fake server."""
    server = FakeFish()

    async def connect(uri, **kwargs):
        connection = FakeFishConnection(server, uri, kwargs)
        server.connections.append(connection)
        # A handshake takes a moment, in which other tasks run.
        await asyncio.sleep(0.01)
        return connection

    monkeypatch.setattr("pipecat.services.websocket_service.websocket_connect", connect)
    return server


def _service(**kwargs) -> FishAudioTTSService:
    return FishAudioTTSService(api_key="key", sample_rate=SAMPLE_RATE, **kwargs)


def _reply(*sentences: str) -> list[Frame]:
    """An LLM reply, one sentence per text frame."""
    return [
        LLMFullResponseStartFrame(),
        *[LLMTextFrame(f"{sentence} ") for sentence in sentences],
        LLMFullResponseEndFrame(),
    ]


def _reply_around(frame: Frame, first_sentence: str = TOTAL) -> list[Frame]:
    """An LLM reply of two sentences, with a frame between them."""
    return [
        LLMFullResponseStartFrame(),
        LLMTextFrame(f"{first_sentence} "),
        # The first sentence is spoken once the next one begins.
        LLMTextFrame("Is "),
        frame,
        LLMTextFrame("that all right?"),
        LLMFullResponseEndFrame(),
    ]


async def _run(processor, frames: list[Frame], expressive: bool = False):
    """Run the frames through a service or pipeline, returning (down, up) frames."""
    return await asyncio.wait_for(
        run_test(
            processor,
            frames_to_send=frames,
            pipeline_params=PipelineParams(enable_expressive_conversation=expressive),
        ),
        timeout=10,
    )


async def _stored_replies(
    service: FishAudioTTSService, frames: list[Frame], expressive: bool = False
) -> list[str]:
    """Run the frames through the service, returning the replies the LLM context keeps."""
    context = LLMContext()
    assistant = LLMContextAggregatorPair(context).assistant()
    await _run(Pipeline([service, assistant]), [*frames, SleepFrame(sleep=0.1)], expressive)
    return [message["content"] for message in context.get_messages()]


def _errors(frames) -> list[str]:
    return [frame.error for frame in frames if isinstance(frame, ErrorFrame)]


def _words(frames) -> list[str]:
    return [frame.text for frame in frames if isinstance(frame, TTSTextFrame)]


def _word_times(frames) -> list[tuple[str, float]]:
    """Each spoken word with its time, in seconds, after the first word."""
    words = [frame for frame in frames if isinstance(frame, TTSTextFrame)]
    first = words[0].pts
    return [(word.text, round((word.pts - first) / 1e9, 2)) for word in words]


@pytest.mark.asyncio
async def test_words_are_pushed_whole_and_timed(fish):
    down, up = await _run(_service(), _reply(TOTAL, QUESTION))

    assert _word_times(down) == [
        ("Your", 0.0),
        ("total", 0.16),
        ("is", 0.48),
        ("$42.50,", 0.8),
        ("and", 1.6),
        ("we", 1.76),
        ("close", 3.04),
        ("at", 3.36),
        ("3:30pm.", 3.6),
        # The second sentence's times follow the first one's audio.
        ("Is", 4.88),
        ("that", 4.96),
        ("all", 5.12),
        ("right?", 5.2),
    ]
    assert _errors(up) == []
    assert fish.connections[0].uri == "wss://api.fish.audio/v1/tts/live/with-timestamp"


@pytest.mark.asyncio
async def test_letters_are_timed_in_a_script_without_spaces(fish):
    down, _ = await _run(_service(), _reply(JAPANESE))

    assert _word_times(down) == [
        ("ご", 0.0),
        ("注", 0.08),
        ("文", 0.08),
        ("は、", 0.48),
        ("300", 0.88),
        ("円", 1.36),
        ("で", 1.36),
        ("す。", 1.36),
    ]


@pytest.mark.asyncio
async def test_tags_do_not_shift_word_times(fish):
    reply = _reply("<<excited>> Great news! [[laugh]] It works.")

    down, _ = await _run(_service(), reply, expressive=True)

    assert _word_times(down) == [
        ("Great", 0.0),
        ("news!", 0.72),
        ("laugh", 1.21),
        ("It", 1.21),
        ("works.", 2.09),
    ]


@pytest.mark.asyncio
async def test_a_tag_the_llm_wrote_does_not_shift_word_times(fish):
    down, _ = await _run(_service(), _reply(LAUGH))

    assert _word_times(down) == [
        ("Well", 0.0),
        ("[laughing]", 1.36),
        ("that", 1.36),
        ("was", 1.52),
        ("fun.", 1.76),
    ]


@pytest.mark.parametrize(
    "model, text, word_times",
    [
        (
            "s3-pro",
            f"Open the {SETUP_LINK} and tell me.",
            [
                ("Open", 0.0),
                ("the", 0.24),
                (SETUP_LINK, 0.4),
                ("and", 1.04),
                ("tell", 1.2),
                ("me.", 1.36),
            ],
        ),
        (
            "s3-pro",
            f"Read about {WIKI_LINK} today.",
            [("Read", 0.0), ("about", 0.16), (WIKI_LINK, 0.4), ("today.", 0.8)],
        ),
        (
            "s3-pro",
            f"See the report {CITATION} for more details.",
            [
                ("See", 0.0),
                ("the", 0.24),
                ("report", 0.32),
                (CITATION, 0.8),
                ("for", 0.8),
                ("more", 1.44),
                ("details.", 1.68),
            ],
        ),
        (
            "s2.1-pro",
            f"Write to {MAIL_LINK} today.",
            [("Write", 0.0), ("to", 0.4), (MAIL_LINK, 0.88), ("today.", 2.24)],
        ),
    ],
)
@pytest.mark.asyncio
async def test_a_link_does_not_shift_word_times(fish, model, text, word_times):
    service = _service(settings=FishAudioTTSService.Settings(model=model))

    down, _ = await _run(service, _reply(text))

    assert _word_times(down) == word_times


@pytest.mark.asyncio
async def test_no_word_is_timed_before_the_one_it_follows(fish):
    down, _ = await _run(_service(), _reply(RECEIPT))

    word_times = _word_times(down)
    assert [word for word, _ in word_times] == RECEIPT.split()
    assert word_times[3:6] == [("on", 2.16), ("12/25/2026,", 2.16), ("saved", 4.4)]


@pytest.mark.parametrize(
    "frames, start_frame",
    [
        ([TTSSpeakFrame(HELLO), TTSSpeakFrame(QUESTION)], TTSStartedFrame),
        ([*_reply(HELLO), *_reply(QUESTION)], LLMFullResponseStartFrame),
    ],
)
@pytest.mark.asyncio
async def test_a_queued_line_is_timed_from_the_end_of_the_audio_before_it(
    fish, frames, start_frame
):
    down, _ = await _run(_service(), frames)

    # The first line's audio lasts 0.836 seconds, and its last word starts at 0.24.
    second_line_start = _word_times(down)[2]
    assert second_line_start == ("Is", pytest.approx(0.836, abs=0.1))
    # The transport releases timed frames by the clock, so the second line has to
    # start no later than its words, or they would miss the LLM context.
    words = [frame for frame in down if isinstance(frame, TTSTextFrame)]
    starts = [frame for frame in down if isinstance(frame, start_frame)]
    assert words[1].pts < starts[1].pts <= words[2].pts


@pytest.mark.asyncio
async def test_a_reply_without_speech_starts_before_it_ends(fish):
    # A reply that only calls a tool has no words.
    silent_reply = [LLMFullResponseStartFrame(), LLMFullResponseEndFrame()]

    down, _ = await _run(_service(), [*_reply(HELLO), *silent_reply])

    starts = [frame for frame in down if isinstance(frame, LLMFullResponseStartFrame)]
    ends = [frame for frame in down if isinstance(frame, LLMFullResponseEndFrame)]
    assert starts[1].pts <= ends[1].pts


@pytest.mark.asyncio
async def test_a_reply_that_is_not_spoken_is_timed_between_its_neighbours(fish):
    unspoken_reply = _reply("Shown on screen only.")
    for frame in unspoken_reply:
        frame.skip_tts = True
    frames = [*_reply(HELLO), *unspoken_reply, *_reply(QUESTION)]

    down, _ = await _run(_service(), frames)

    # The transport releases timed frames by the clock.
    times = []
    for frame in down:
        is_boundary = isinstance(frame, (LLMFullResponseStartFrame, LLMFullResponseEndFrame))
        is_unspoken_text = isinstance(frame, AggregatedTextFrame) and frame.skip_tts
        if is_boundary or is_unspoken_text or isinstance(frame, TTSTextFrame):
            times.append(frame.pts)
    assert len(times) == 6 + 1 + len(HELLO.split()) + len(QUESTION.split())
    assert times == sorted(times)


@pytest.mark.asyncio
async def test_words_after_a_pause_are_timed_when_they_are_heard(fish):
    # Longer than the first sentence's audio, so the bot goes quiet.
    frames = _reply_around(SleepFrame(sleep=1.2), first_sentence=HELLO)

    down, _ = await _run(_service(), frames)

    assert len(fish.requests) == 1
    word, time = _word_times(down)[2]
    # A busy machine can only make the pause longer.
    assert word == "Is"
    assert 1.15 < time < 2


@pytest.mark.parametrize(
    "text",
    [
        TOTAL,
        JAPANESE,
        THAI,
        "Nice to meet you 😊",
        ARRAY_INDEX,
        QUOTED_BRACKETS,
        f"Open the {SETUP_LINK} and tell me.",
    ],
)
@pytest.mark.asyncio
async def test_a_reply_is_stored_as_written(fish, text):
    assert await _stored_replies(_service(), _reply(text)) == [text]


@pytest.mark.parametrize("unaligned", [[], [CHINESE], [CHINESE_QUESTION]])
@pytest.mark.asyncio
async def test_sentences_without_spaces_between_them_stay_joined(fish, unaligned):
    fish.unaligned = unaligned
    frames = [
        LLMFullResponseStartFrame(),
        LLMTextFrame(CHINESE),
        LLMTextFrame(CHINESE_QUESTION),
        LLMFullResponseEndFrame(),
    ]

    assert await _stored_replies(_service(), frames) == [CHINESE + CHINESE_QUESTION]


@pytest.mark.parametrize(
    "model, sentences, sent",
    [
        (
            "s3-pro",
            [
                "<<excited>> Great news! [[laugh]] It works.",
                "<<excited>> ^^Really.^^ [[sigh]]",
            ],
            [
                "[excited] Great news! ",
                "[laughing][excited] It works. ",
                "[excited] <emphasis>Really.</emphasis> [sighing] ",
            ],
        ),
        (
            "drama-3",
            [
                "<<excited>> Great news! [[laugh]] It works.",
                "<<whispering: Go on.>> [[sigh]]",
            ],
            [
                "[excited] Great news! ",
                "[laughing][excited] It works. ",
                "[excited] <whisper>Go on.</whisper> [sighing] ",
            ],
        ),
        ("s3-pro", ["[[laugh]]"], ["[laughing] "]),
        # Tags that touch a quote, a bracket, or text written without spaces.
        (
            "s2.1-pro",
            ['She said "<<whispering: come here>>" and left.'],
            ['She said "[whispering] come here" and left. '],
        ),
        (
            "drama-3",
            ['She said "<<whispering: come here>>" and left.'],
            ['She said "<whisper>come here</whisper>" and left. '],
        ),
        (
            "drama-3",
            ["He said (^^no^^) twice."],
            ["He said (<emphasis>no)</emphasis> twice. "],
        ),
        (
            "drama-3",
            ["One ^^collar^^ and two ^^sleeves^^. [[laugh]]"],
            [
                "One <emphasis>collar</emphasis> and two <emphasis>sleeves.</emphasis> ",
                "[laughing] ",
            ],
        ),
        ("s2.1-pro", ["今日は^^とても^^楽しい。"], ["今日は[emphasis] とても楽しい。 "]),
    ],
)
@pytest.mark.asyncio
async def test_an_expressive_reply_is_stored_as_written(fish, model, sentences, sent):
    service = _service(settings=FishAudioTTSService.Settings(model=model))

    stored = await _stored_replies(service, _reply(*sentences), expressive=True)

    assert fish.texts == sent
    assert stored == [" ".join(sentences)]


class Speaker(BaseOutputTransport):
    """An output transport that takes as long to play audio as the audio lasts."""

    def __init__(self):
        super().__init__(TransportParams(audio_out_enabled=True))

    async def start(self, frame: StartFrame):
        await super().start(frame)
        await self.set_transport_ready(frame)

    async def write_frame(self, frame: Frame) -> bool:
        if isinstance(frame, OutputAudioRawFrame):
            await asyncio.sleep(frame.num_frames / frame.sample_rate)
        return True


@pytest.mark.asyncio
async def test_an_interrupted_reply_keeps_the_words_heard(fish):
    # Three messages in, Fish has more of the reply to send.
    fish.cut_short = [(3, None)]
    frames = [
        *_reply(TOTAL),
        # Fish has reported "Your total is $42.50," and "is" is heard at 0.48 s.
        SleepFrame(sleep=0.32),
        InterruptionFrame(),
        # The next reply arrives while the service reconnects.
        *_reply(HELLO),
        SleepFrame(sleep=1.2),
    ]
    context = LLMContext()
    assistant = LLMContextAggregatorPair(context).assistant()

    await _run(Pipeline([_service(), Speaker(), assistant]), frames)

    stored = [message["content"] for message in context.get_messages()]
    assert stored == ["Your total", HELLO]


@pytest.mark.asyncio
async def test_an_interruption_is_passed_on_before_reconnecting(fish):
    # Three messages in, Fish has more of the reply to send.
    fish.cut_short = [(3, None)]
    service = _service()
    events = []

    @service.event_handler("on_connected")
    async def on_connected(service):
        events.append("connected")

    @service.event_handler("on_disconnected")
    async def on_disconnected(service):
        events.append("disconnected")

    @service.event_handler("on_before_push_frame")
    async def on_before_push_frame(service, frame):
        if isinstance(frame, InterruptionFrame):
            events.append("interruption")

    frames = [
        *_reply(TOTAL),
        SleepFrame(sleep=0.1),
        InterruptionFrame(),
        # Fish can't cancel a session, so the service reconnects without waiting for text.
        WaitUntilFrame(lambda: len(fish.connections) == 2),
    ]

    await _run(service, frames)

    assert events[:4] == ["connected", "interruption", "disconnected", "connected"]


@pytest.mark.asyncio
async def test_an_interruption_keeps_the_connection_of_an_uninterruptible_line(fish):
    # Three messages in, Fish has more of the line to send.
    fish.cut_short = [(3, None)]
    line = TTSSpeakFrame(TOTAL)
    line.interruptible = False
    frames = [line, SleepFrame(sleep=0.1), InterruptionFrame()]

    await _run(_service(stop_frame_timeout_s=0.5), frames)

    assert len(fish.connections) == 1


@pytest.mark.asyncio
async def test_an_interruption_keeps_the_connection_once_fish_has_finished(fish):
    frames = [
        TTSSpeakFrame(TOTAL),
        SleepFrame(sleep=0.1),
        InterruptionFrame(),
        TTSSpeakFrame(HELLO),
    ]

    down, _ = await _run(_service(), frames)

    assert _words(down)[-2:] == ["Hello", "there."]
    assert len(fish.connections) == 1


@pytest.mark.asyncio
async def test_an_uninterruptible_line_survives_the_reply_before_it(fish):
    fish.cut_short = [(3, None)]
    line = TTSSpeakFrame(HELLO)
    line.interruptible = False
    pause = SleepFrame(sleep=0.1)

    down, up = await _run(
        _service(), [TTSSpeakFrame(TOTAL), pause, line, pause, InterruptionFrame()]
    )

    assert _words(down) == ["Your", "total", "is", "$42.50,", "Hello", "there."]
    assert _errors(up) == []


@pytest.mark.asyncio
async def test_an_uninterruptible_line_is_spoken_after_a_reply_cut_off_while_playing(fish):
    service = _service()

    # Keeps the reply playing after Fish has finished it.
    @service.event_handler("on_before_push_frame")
    async def play_slowly(service, frame):
        if isinstance(frame, TTSAudioRawFrame):
            await asyncio.sleep(0.1)

    line = TTSSpeakFrame(HELLO)
    line.interruptible = False
    frames = [
        LLMFullResponseStartFrame(),
        LLMTextFrame(f"{TOTAL} "),
        # The first sentence is spoken once the next one begins.
        LLMTextFrame("Is "),
        line,
        WaitUntilFrame(lambda: "stop" in fish.connections[0].events),
        SleepFrame(sleep=0.05),
        InterruptionFrame(),
    ]

    down, _ = await _run(service, frames)

    assert _words(down)[-2:] == HELLO.split()
    # Fish had finished the reply, so there was nothing to reconnect for.
    assert len(fish.connections) == 1


@pytest.mark.asyncio
async def test_a_reply_ends_when_fish_finishes_it(fish):
    # Nothing but the finish event ends the first reply before the test times out.
    down, _ = await _run(
        _service(stop_frame_timeout_s=60), [TTSSpeakFrame(TOTAL), TTSSpeakFrame(HELLO)]
    )

    assert _words(down)[-2:] == ["Hello", "there."]
    assert len([frame for frame in down if isinstance(frame, TTSStartedFrame)]) == 2
    assert len(fish.connections) == 1


@pytest.mark.asyncio
async def test_a_line_spoken_during_a_reply_keeps_its_place(fish):
    down, up = await _run(_service(), _reply_around(TTSSpeakFrame(HELLO)))

    assert _words(down) == [*TOTAL.split(), *HELLO.split(), *QUESTION.split()]
    assert _errors(up) == []


@pytest.mark.asyncio
async def test_the_connection_names_pipecat_in_its_user_agent(fish):
    await _run(_service(), _reply(TOTAL))

    user_agent = fish.connections[0].kwargs["user_agent_header"]
    assert user_agent == f"pipecat/{pipecat_version()}"


@pytest.mark.asyncio
async def test_a_line_that_waits_for_a_dropped_session_is_spoken(fish):
    fish.cut_short = [(3, ConnectionClosedError(None, None))]

    down, up = await _run(_service(), _reply_around(TTSSpeakFrame(HELLO)))

    assert _words(down)[-6:] == [*HELLO.split(), *QUESTION.split()]
    assert not any("no audio" in error for error in _errors(up))


@pytest.mark.parametrize(
    "delta, connection_count",
    [
        (FishAudioTTSService.Settings(voice="another-voice"), 1),
        (FishAudioTTSService.Settings(model="drama-3"), 2),
    ],
)
@pytest.mark.asyncio
async def test_new_settings_apply_to_the_text_after_them(fish, delta, connection_count):
    down, up = await _run(_service(), _reply_around(TTSUpdateSettingsFrame(delta=delta)))

    assert _words(down) == [*TOTAL.split(), *QUESTION.split()]
    assert _errors(up) == []
    assert len(fish.connections) == connection_count
    if connection_count == 1:
        assert [request["reference_id"] for request in fish.requests] == [None, "another-voice"]
    else:
        assert fish.connections[1].kwargs["additional_headers"]["model"] == "drama-3"


@pytest.mark.asyncio
async def test_new_settings_reach_streamed_tokens_in_the_middle_of_a_sentence(fish):
    service = _service(text_aggregation_mode=TextAggregationMode.TOKEN)
    delta = FishAudioTTSService.Settings(voice="another-voice")
    frames = [
        LLMFullResponseStartFrame(),
        LLMTextFrame("Your total is "),
        LLMTextFrame("$42.50, and "),
        TTSUpdateSettingsFrame(delta=delta),
        LLMTextFrame("we close at "),
        LLMTextFrame("3:30pm."),
        LLMFullResponseEndFrame(),
    ]

    assert await _stored_replies(service, frames) == [TOTAL]
    assert [request["reference_id"] for request in fish.requests] == [None, "another-voice"]


@pytest.mark.asyncio
async def test_a_dropped_connection_is_replaced_once(fish):
    # The connection drops while the text after the change waits for the session.
    fish.cut_short = [(3, ConnectionClosedError(None, None))]
    change = TTSUpdateSettingsFrame(delta=FishAudioTTSService.Settings(voice="another-voice"))

    down, _ = await _run(_service(), _reply_around(change))

    assert _words(down)[-4:] == QUESTION.split()
    assert len(fish.connections) == 2


@pytest.mark.asyncio
async def test_streamed_tokens_survive_a_pause(fish):
    # Fish speaks tokens once it has enough of them, so none is heard before the pause.
    service = _service(text_aggregation_mode=TextAggregationMode.TOKEN)
    frames = [
        LLMFullResponseStartFrame(),
        LLMTextFrame("Hello "),
        SleepFrame(sleep=3.3),
        LLMTextFrame("there."),
        LLMFullResponseEndFrame(),
    ]

    down, up = await _run(service, frames)

    assert _words(down) == HELLO.split()
    assert _errors(up) == []
    assert len(fish.requests) == 1


@pytest.mark.asyncio
async def test_a_reply_goes_on_after_its_audio_context_ended(fish):
    # The service stops a session whose audio context has ended.
    context_ended = WaitUntilFrame(lambda: "stop" in fish.connections[0].events)

    down, up = await _run(_service(stop_frame_timeout_s=0.1), _reply_around(context_ended))

    assert _words(down) == [*TOTAL.split(), *QUESTION.split()]
    assert _errors(up) == []
    assert len(fish.requests) == 2


@pytest.mark.asyncio
async def test_streamed_tokens_are_not_flushed(fish):
    service = _service(text_aggregation_mode=TextAggregationMode.TOKEN)
    tokens = ["Your total is ", "$42.50, and ", "we close at ", "3:30pm."]
    token_frames = [LLMTextFrame(token) for token in tokens]

    down, _ = await _run(
        service, [LLMFullResponseStartFrame(), *token_frames, LLMFullResponseEndFrame()]
    )

    assert fish.connections[0].events == ["start", "text", "text", "text", "text", "stop"]
    assert _words(down) == TOTAL.split()


@pytest.mark.parametrize(
    "failure",
    [
        {"event": "error", "error": "Reference not found"},
        {"event": "finish", "reason": "error", "message": "Reference not found"},
    ],
)
@pytest.mark.asyncio
async def test_a_failed_session_reports_why(fish, failure):
    fish.cut_short = [(0, failure)]

    down, up = await _run(_service(), [TTSSpeakFrame(TOTAL), TTSSpeakFrame(HELLO)])

    assert "Fish Audio error: Reference not found" in _errors(up)
    # The connection still speaks the text after it.
    assert _words(down) == HELLO.split()
    assert len(fish.connections) == 1


@pytest.mark.parametrize("ending", [None, ConnectionClosedError(None, None)])
@pytest.mark.asyncio
async def test_the_next_line_is_spoken_after_a_session_never_finishes(fish, ending):
    fish.cut_short = [(3, ending)]
    service = _service(stop_frame_timeout_s=0.1)

    down, up = await _run(
        service, [TTSSpeakFrame(TOTAL), SleepFrame(sleep=0.3), TTSSpeakFrame(HELLO)]
    )

    assert _words(down)[-2:] == HELLO.split()
    assert _errors(up) == []
    assert len(fish.connections) == 2


@pytest.mark.asyncio
async def test_one_silent_context_writes_off_the_service(fish):
    fish.cut_short = [(0, None)]
    service = _service(max_consecutive_zero_audio_contexts=1, stop_frame_timeout_s=0.1)

    _, up = await _run(service, [TTSSpeakFrame(HELLO)])

    assert _errors(up) == ["1 consecutive TTS contexts completed with no audio"]
    assert not service.is_usable


@pytest.mark.asyncio
async def test_the_silent_context_limit_can_be_raised(fish):
    fish.cut_short = [(0, None)]
    service = _service(max_consecutive_zero_audio_contexts=4, stop_frame_timeout_s=0.1)

    _, up = await _run(service, [TTSSpeakFrame(HELLO)])

    assert len(_errors(up)) == 1
    assert "completed with no audio" in _errors(up)[0]
    assert service.is_usable


async def _start_request(fish, **kwargs):
    """Speak a line and return the start message's request."""
    await _run(_service(**kwargs), [TTSSpeakFrame(HELLO)])

    assert fish.connections[0].events[0] == "start"
    return fish.requests[0]


async def _connect_kwargs(fish, settings=None):
    """Connect to the fake server and return the connect call's keyword arguments."""
    await _run(_service(settings=settings), [])

    return fish.connections[0].kwargs


@pytest.mark.asyncio
async def test_default_model_is_s3_pro(fish):
    kwargs = await _connect_kwargs(fish)

    assert kwargs["additional_headers"]["model"] == "s3-pro"


@pytest.mark.asyncio
async def test_drama_3_model_is_sent_in_handshake(fish):
    kwargs = await _connect_kwargs(fish, FishAudioTTSService.Settings(model="drama-3"))

    assert kwargs["additional_headers"]["model"] == "drama-3"


@pytest.mark.asyncio
async def test_socket_accepts_audio_messages_over_1_mib(fish):
    kwargs = await _connect_kwargs(fish)

    assert kwargs["max_size"] == 16 * 1024 * 1024


@pytest.mark.asyncio
async def test_start_message_omits_unset_request_settings(fish):
    request = await _start_request(fish)

    for name in ("chunk_length", "min_chunk_length", "condition_on_previous_chunks"):
        assert name not in request
    assert request["latency"] == "balanced"
    assert request["normalize"] is True
    assert request["prosody"] == {"speed": 1.0, "volume": 0}


@pytest.mark.asyncio
async def test_a_setting_of_none_is_left_to_fish_audio(fish):
    settings = FishAudioTTSService.Settings(
        latency=None, normalize=None, prosody_speed=None, prosody_volume=None
    )
    request = await _start_request(fish, settings=settings)

    assert "latency" not in request
    assert "normalize" not in request
    assert request["prosody"] == {}


@pytest.mark.asyncio
async def test_start_message_carries_set_request_settings(fish):
    dictionary = [{"items": [{"key": "k8s", "value": "Kubernetes", "type": "alias"}]}]
    settings = FishAudioTTSService.Settings(
        repetition_penalty=1.1,
        pronunciation_dictionary=dictionary,
        chunk_length=150,
        min_chunk_length=20,
        condition_on_previous_chunks=False,
        prosody_normalize_loudness=False,
    )
    request = await _start_request(fish, settings=settings)

    assert request["repetition_penalty"] == 1.1
    assert request["pronunciation_dictionary"] == dictionary
    assert request["chunk_length"] == 150
    assert request["min_chunk_length"] == 20
    assert request["condition_on_previous_chunks"] is False
    assert request["prosody"]["normalize_loudness"] is False
    assert "normalize_loudness" not in request


@pytest.mark.parametrize("output_format", ["wav", "mp3", "opus"])
@pytest.mark.asyncio
async def test_output_is_always_raw_samples(fish, output_format):
    request = await _start_request(fish, output_format=output_format)

    assert request["format"] == "pcm"


def test_nested_prosody_mapping_leaves_missing_keys_unset():
    delta = FishAudioTTSService.Settings.from_mapping({"prosody": {"speed": 1.2}})

    assert delta.prosody_speed == 1.2
    assert delta.prosody_volume is NOT_GIVEN
    assert delta.prosody_normalize_loudness is NOT_GIVEN


def test_nested_prosody_mapping_carries_normalize_loudness():
    delta = FishAudioTTSService.Settings.from_mapping({"prosody": {"normalize_loudness": False}})

    assert delta.prosody_normalize_loudness is False


@pytest.mark.asyncio
async def test_short_audio_chunks_are_kept(fish):
    # A decoded chunk is PCM, so a short one is real audio (an utterance's tail).
    down, _ = await _run(_service(), [TTSSpeakFrame(HELLO)])

    audio = [frame.audio for frame in down if isinstance(frame, TTSAudioRawFrame)]
    assert len(audio) == 2
    assert audio[1] == SHORT_AUDIO


@pytest.mark.asyncio
async def test_interruption_during_a_reconnect_keeps_waiting_uninterruptible_text(monkeypatch):
    """The receive loop's reconnect goes on, and the text is spoken on its connection."""
    handshakes = 0
    text_per_connection: list[list[str]] = []
    finish_reconnect = asyncio.Event()

    async def process_request(connection, request):
        nonlocal handshakes
        handshakes += 1
        if handshakes > 1:
            await finish_reconnect.wait()

    async def handle(websocket):
        received: list[str] = []
        text_per_connection.append(received)
        async for data in websocket:
            message = ormsgpack.unpackb(data)
            if message["event"] != "text":
                continue
            received.append(message["text"])
            await websocket.send(ormsgpack.packb({"event": "audio", "audio": b"\x01\x00" * 160}))
            if len(text_per_connection) == 1:
                await websocket.close(1011, "dropped")
                return

    async with serve(handle, "127.0.0.1", 0, process_request=process_request) as server:
        port = server.sockets[0].getsockname()[1]
        monkeypatch.setattr(
            "pipecat.services.websocket_service.websocket_connect",
            lambda uri, **kwargs: websocket_connect(f"ws://127.0.0.1:{port}", **kwargs),
        )
        async with ServiceRun(FishAudioTTSService(api_key="key")).running() as run:
            await run.worker.queue_frame(TTSSpeakFrame("One."))
            await run.worker.queue_frame(BotStartedSpeakingFrame())
            await wait_until(lambda: handshakes == 2, "the reconnect to start")

            speech = TTSSpeakFrame("Two.")
            speech.interruptible = False
            await run.worker.queue_frame(speech)
            # Let the text reach the service and wait there before interrupting.
            await asyncio.sleep(0.05)
            await run.worker.queue_frame(InterruptionFrame())
            await wait_until(lambda: run.downstream.of_type(InterruptionFrame), "the interruption")
            await asyncio.sleep(0.05)
            finish_reconnect.set()
            await wait_until(lambda: len(run.downstream.of_type(TTSAudioRawFrame)) == 2, "audio")

    assert handshakes == 2
    assert text_per_connection == [["One. "], ["Two. "]]


class TestS2ExpressionAdapter:
    def test_capabilities(self):
        capabilities = FishAudioS2ExpressionAdapter().capabilities()
        assert capabilities.allows_free_text_sounds
        assert capabilities.allows_free_text_delivery
        assert capabilities.emphasis
        assert "laughing" in [term.name for term in capabilities.sounds]
        # A delivery tag separates its names by spaces.
        assert all(len(term.name.split()) == 1 for term in capabilities.delivery)

    def test_slow_and_fast_are_written_as_speaking_tags(self):
        adapter = FishAudioS2ExpressionAdapter()
        assert {"slow", "fast"} <= {term.name for term in adapter.capabilities().delivery}
        assert (
            adapter.format_text("Hi.", ["calm", "slow"], None)
            == "<tag calm/><tag speaking slowly/> Hi."
        )
        assert adapter.format_text("Hi.", ["fast"], None) == "<tag speaking quickly/> Hi."

    def test_a_pace_is_set_back_where_a_speed_delivery_ends(self):
        adapter = FishAudioS2ExpressionAdapter()
        # Within a request, the words after the slow ones set the pace back...
        assert adapter.format_text(", thanks.", ["calm"], ["calm", "slow"]) == (
            "<tag normal pace/><tag calm/> , thanks."
        )
        # ...and a request that ends slow sets it back at its end.
        assert adapter.format_end(["calm", "slow"]) == " <tag normal pace/>"
        assert adapter.format_end(["calm"]) == ""

    def test_tags_where_delivery_changes(self):
        adapter = FishAudioS2ExpressionAdapter()
        assert adapter.format_text("Hi.", ["excited"], None) == "<tag excited/> Hi."
        assert adapter.format_text("Hi.", ["excited"], ["excited"]) == "Hi."
        assert (
            adapter.format_text("Hi.", ["sad", "whispering"], None)
            == "<tag sad/><tag whispering/> Hi."
        )

    def test_return_to_baseline_writes_no_tag(self):
        # Fish reads a [neutral] tag as a delivery of its own.
        assert FishAudioS2ExpressionAdapter().format_text("Hi.", [], ["excited"]) == "Hi."

    def test_emphasis(self):
        adapter = FishAudioS2ExpressionAdapter()
        assert adapter.format_text("now", ["emphasis"], None) == "<tag emphasis/> now"
        assert adapter.format_text("now", ["excited", "emphasis"], ["excited"]) == (
            "<tag emphasis/> now"
        )

    def test_sounds_and_pauses(self):
        adapter = FishAudioS2ExpressionAdapter()
        assert adapter.format_sound("clear throat") == "<tag clear throat/>"
        assert adapter.format_pause(600) == "<tag break/>"
        assert adapter.format_pause(1200) == "<tag long-break/>"


@pytest.mark.parametrize(
    "model, adapter",
    [
        ("s3-pro", FishAudioPairedTagExpressionAdapter),
        ("s3-pro-free", FishAudioPairedTagExpressionAdapter),
        ("s2.1-pro", FishAudioS2ExpressionAdapter),
        ("s2-pro", FishAudioS2ExpressionAdapter),
        ("s1", BaseExpressionAdapter),
        ("drama-3", FishAudioPairedTagExpressionAdapter),
    ],
)
def test_expression_adapter_follows_the_model(model, adapter):
    service = FishAudioTTSService(api_key="key", settings=FishAudioTTSService.Settings(model=model))
    assert type(service.get_expression_adapter()) is adapter


class TestPairedTagExpressionAdapter:
    def test_capabilities(self):
        names = [
            term.name for term in FishAudioPairedTagExpressionAdapter().capabilities().delivery
        ]
        s2_names = [term.name for term in FishAudioS2ExpressionAdapter().capabilities().delivery]
        assert names == [*s2_names, "soft", "forceful"]

    def test_deliveries_that_shape_words_are_paired_tags(self):
        adapter = FishAudioPairedTagExpressionAdapter()
        assert adapter.format_text("Go on.", ["whispering"], None) == "<whisper>Go on.</whisper>"
        assert adapter.format_text("now", ["excited", "emphasis"], ["excited"]) == (
            "<emphasis>now</emphasis>"
        )

    def test_other_deliveries_are_bracket_tags_where_they_change(self):
        adapter = FishAudioPairedTagExpressionAdapter()
        assert adapter.format_text("Go.", ["sad", "fast"], None) == "<tag sad/> <fast>Go.</fast>"
        assert adapter.format_text("Hi.", ["sad"], ["sad", "fast"]) == "Hi."

    def test_a_pace_ends_with_its_paired_tag(self):
        adapter = FishAudioPairedTagExpressionAdapter()
        assert adapter.format_text("Hi.", [], ["slow"]) == "Hi."
        assert adapter.format_end(["slow"]) == ""
