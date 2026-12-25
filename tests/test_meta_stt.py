#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for the Meta streaming STT service handshake and event handling."""

import asyncio
import json

import pytest
from websockets.protocol import State

from pipecat import version as pipecat_version
from pipecat.frames.frames import (
    ErrorFrame,
    Frame,
    InputAudioRawFrame,
    InterimTranscriptionFrame,
    MetricsFrame,
    STTUpdateSettingsFrame,
    TranscriptionFrame,
    UserAudioRawFrame,
)
from pipecat.metrics.metrics import STTUsageMetricsData
from pipecat.pipeline.worker import PipelineParams
from pipecat.services.meta.stt import MetaSTTService
from pipecat.tests.utils import WaitUntilFrame, run_test
from pipecat.transcriptions.language import Language
from pipecat.utils.errors import ErrorCategory


class FakeWebsocket:
    """A Meta connection that acknowledges the handshake and records what is sent.

    The server messages it was given are delivered once audio arrives, and the
    iterator then parks until ``close()``, so the receive loop never reconnects
    on its own.
    """

    def __init__(self, messages: list[str], ack: dict, connect_kwargs: dict):
        self.state = State.OPEN
        self.sent: list[str | bytes] = []
        self.closed = False
        self.connect_kwargs = connect_kwargs
        self._messages = messages
        self._ack = json.dumps(ack)
        self._incoming: asyncio.Queue[str | None] = asyncio.Queue()
        self._waiting = False

    @property
    def answered(self) -> bool:
        """Whether the service has handled every message and waits for the next."""
        return not self._messages and self._incoming.empty() and self._waiting

    async def send(self, payload: str | bytes):
        self.sent.append(payload)
        if isinstance(payload, bytes):
            for message in self._messages:
                self._incoming.put_nowait(message)
            self._messages = []

    async def recv(self) -> str:
        return self._ack

    async def ping(self):
        pass

    async def close(self):
        self.closed = True
        self.state = State.CLOSED
        self._incoming.put_nowait(None)

    def __aiter__(self):
        return self

    async def __anext__(self) -> str:
        self._waiting = True
        message = await self._incoming.get()
        self._waiting = False
        if message is None:
            raise StopAsyncIteration
        return message

    def handshake(self) -> dict:
        return json.loads(self.sent[0])

    def audio(self) -> bytes:
        return b"".join(chunk for chunk in self.sent if isinstance(chunk, bytes))


def _patch_server(
    monkeypatch, messages: list[str] | None = None, *, ack: dict | None = None
) -> list[FakeWebsocket]:
    """Answer each connection with a fake socket, returning the sockets opened."""
    connections: list[FakeWebsocket] = []

    async def fake_websocket_connect(*args, **kwargs):
        connections.append(
            FakeWebsocket(
                list(messages or []), {"sessionId": "stream-123"} if ack is None else ack, kwargs
            )
        )
        return connections[-1]

    monkeypatch.setattr(
        "pipecat.services.websocket_service.websocket_connect", fake_websocket_connect
    )
    return connections


async def _run(
    service: MetaSTTService,
    frames: list[Frame],
    *,
    sample_rate: int = 16000,
    usage_metrics: bool = False,
):
    return await run_test(
        service,
        frames_to_send=frames,
        pipeline_params=PipelineParams(
            audio_in_sample_rate=sample_rate,
            enable_metrics=usage_metrics,
            enable_usage_metrics=usage_metrics,
        ),
    )


def _answered(connections: list[FakeWebsocket]) -> WaitUntilFrame:
    """Hold the test until the service has handled the server's messages."""
    return WaitUntilFrame(condition=lambda: connections and connections[0].answered)


async def _transcribe(
    connections: list[FakeWebsocket], service: MetaSTTService, **kwargs
) -> list[Frame]:
    """Send audio so the server replies, and return the frames the service pushed."""
    audio = UserAudioRawFrame(audio=b"\x00" * 320, sample_rate=16000, num_channels=1)
    down, _ = await _run(service, [audio, _answered(connections)], **kwargs)
    return [f for f in down if not isinstance(f, UserAudioRawFrame)]


def _transcriptions(frames: list[Frame]) -> list[Frame]:
    return [f for f in frames if isinstance(f, (InterimTranscriptionFrame, TranscriptionFrame))]


@pytest.mark.asyncio
async def test_handshake_carries_credential_and_session_config(monkeypatch):
    connections = _patch_server(monkeypatch)

    await _run(MetaSTTService(api_key="test-key"), [])

    handshake = connections[0].handshake()
    assert handshake["authorization"]["accessToken"] == "Bearer test-key"
    assert handshake["model"] == "muse-voice-transcribe-1.0"
    assert handshake["mode"] == "ENDPOINTING"
    assert handshake["partialMode"] == "CUMULATIVE"
    assert handshake["emitAudioProgress"] is False
    assert handshake["languageBias"] == ["English"]


@pytest.mark.asyncio
async def test_connect_identifies_the_pipecat_integration(monkeypatch):
    connections = _patch_server(monkeypatch)

    await _run(MetaSTTService(api_key="test-key"), [])

    user_agent = connections[0].connect_kwargs["additional_headers"]["User-Agent"]
    assert user_agent == f"Meta/1.0 (integration=Pipecat/{pipecat_version()})"


@pytest.mark.asyncio
async def test_handshake_language_bias_replaces_the_single_language(monkeypatch):
    connections = _patch_server(monkeypatch)
    service = MetaSTTService(
        api_key="test-key",
        settings=MetaSTTService.Settings(language_bias=[Language.EN, Language.FR]),
    )

    await _run(service, [])

    assert connections[0].handshake()["languageBias"] == ["English", "French"]


@pytest.mark.asyncio
async def test_handshake_omits_language_bias_when_language_is_unset(monkeypatch):
    connections = _patch_server(monkeypatch)
    service = MetaSTTService(api_key="test-key", settings=MetaSTTService.Settings(language=None))

    await _run(service, [])

    assert "languageBias" not in connections[0].handshake()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "sample_rate, encoding",
    [(16000, "PCM_16KHZ"), (24000, "PCM_24KHZ"), (8000, "PCM_16KHZ")],
)
async def test_audio_encoding_follows_the_pipeline_sample_rate(monkeypatch, sample_rate, encoding):
    connections = _patch_server(monkeypatch)

    await _run(MetaSTTService(api_key="test-key"), [], sample_rate=sample_rate)

    assert connections[0].handshake()["audioEncoding"] == encoding


@pytest.mark.asyncio
async def test_off_rate_audio_is_resampled_before_it_is_sent(monkeypatch):
    connections = _patch_server(monkeypatch)
    frames = [
        InputAudioRawFrame(audio=b"\x00" * 1600, sample_rate=8000, num_channels=1)
        for _ in range(10)
    ]

    await _run(MetaSTTService(api_key="test-key"), frames, sample_rate=8000)

    # 8 kHz in, 16 kHz out: twice the bytes, less what the resampler still holds.
    assert 0.9 < len(connections[0].audio()) / (2 * 10 * 1600) <= 1.0


@pytest.mark.asyncio
async def test_native_rate_audio_is_sent_unchanged(monkeypatch):
    connections = _patch_server(monkeypatch)
    frame = InputAudioRawFrame(audio=b"\x01" * 480, sample_rate=24000, num_channels=1)

    await _run(MetaSTTService(api_key="test-key"), [frame], sample_rate=24000)

    assert connections[0].audio() == b"\x01" * 480


@pytest.mark.asyncio
async def test_accepted_handshake_readies_the_session(monkeypatch):
    connections = _patch_server(monkeypatch)
    frame = InputAudioRawFrame(audio=b"\x01" * 320, sample_rate=16000, num_channels=1)

    _, up = await _run(MetaSTTService(api_key="test-key"), [frame])

    assert connections[0].audio() == b"\x01" * 320
    assert not [f for f in up if isinstance(f, ErrorFrame)]


@pytest.mark.asyncio
async def test_rejected_handshake_makes_the_service_unusable(monkeypatch):
    connections = _patch_server(monkeypatch, ack={"type": "error", "message": "invalid credential"})
    service = MetaSTTService(api_key="test-key")
    frame = InputAudioRawFrame(audio=b"\x01" * 320, sample_rate=16000, num_channels=1)

    _, up = await _run(service, [frame])

    errors = [f for f in up if isinstance(f, ErrorFrame)]
    assert connections[0].closed
    assert connections[0].audio() == b""
    assert not service.is_usable
    assert errors[0].category == ErrorCategory.AUTHENTICATION


@pytest.mark.asyncio
async def test_endpointing_turn_emits_interims_then_the_completed_transcript(monkeypatch):
    connections = _patch_server(
        monkeypatch,
        [
            json.dumps({"type": "speechStart", "turnId": 1, "audioProcessedMs": 100}),
            json.dumps({"type": "transcript", "transcript": "what is the", "final": False}),
            json.dumps({"type": "transcript", "transcript": "what is the capital", "final": False}),
            json.dumps({"type": "speechEnd", "turnId": 1, "audioProcessedMs": 900}),
            json.dumps(
                {
                    "type": "speechComplete",
                    "turnId": 1,
                    "transcript": "What is the capital?",
                    "audioProcessedMs": 900,
                }
            ),
        ],
    )

    frames = _transcriptions(await _transcribe(connections, MetaSTTService(api_key="test-key")))

    assert [type(frame) for frame in frames] == [
        InterimTranscriptionFrame,
        InterimTranscriptionFrame,
        TranscriptionFrame,
    ]
    assert frames[-1].text == "What is the capital?"
    assert frames[-1].finalized
    assert frames[-1].language is Language.EN


@pytest.mark.asyncio
async def test_final_transcript_is_interim_until_the_turn_completes(monkeypatch):
    connections = _patch_server(
        monkeypatch, [json.dumps({"type": "transcript", "transcript": "Berlin.", "final": True})]
    )

    frames = _transcriptions(await _transcribe(connections, MetaSTTService(api_key="test-key")))

    assert [type(frame) for frame in frames] == [InterimTranscriptionFrame]


@pytest.mark.asyncio
async def test_final_transcript_ends_the_turn_in_push_to_talk(monkeypatch):
    connections = _patch_server(
        monkeypatch, [json.dumps({"type": "transcript", "transcript": "Berlin.", "final": True})]
    )
    service = MetaSTTService(
        api_key="test-key", settings=MetaSTTService.Settings(mode="PUSH_TO_TALK")
    )

    frames = _transcriptions(await _transcribe(connections, service))

    assert [type(frame) for frame in frames] == [TranscriptionFrame]


@pytest.mark.asyncio
async def test_usage_is_reported_before_the_transcription_frame(monkeypatch):
    connections = _patch_server(
        monkeypatch, [json.dumps({"type": "speechComplete", "turnId": 1, "transcript": "Berlin."})]
    )

    frames = await _transcribe(connections, MetaSTTService(api_key="test-key"), usage_metrics=True)

    events = [
        "usage" if isinstance(f, MetricsFrame) else "transcription"
        for f in frames
        if isinstance(f, TranscriptionFrame)
        or (isinstance(f, MetricsFrame) and any(isinstance(d, STTUsageMetricsData) for d in f.data))
    ]
    assert events[:2] == ["usage", "transcription"]


@pytest.mark.asyncio
async def test_error_event_is_reported(monkeypatch):
    connections = _patch_server(
        monkeypatch,
        [json.dumps({"type": "error", "message": "backend failure", "sessionId": "stream-123"})],
    )
    audio = UserAudioRawFrame(audio=b"\x00" * 320, sample_rate=16000, num_channels=1)

    _, up = await _run(MetaSTTService(api_key="test-key"), [audio, _answered(connections)])

    errors = [f for f in up if isinstance(f, ErrorFrame)]
    assert len(errors) == 1
    assert "backend failure" in errors[0].error


@pytest.mark.asyncio
async def test_settings_change_reconnects(monkeypatch):
    connections = _patch_server(monkeypatch)
    service = MetaSTTService(api_key="test-key")

    await _run(
        service, [STTUpdateSettingsFrame(delta=MetaSTTService.Settings(keywords=["Pipecat"]))]
    )

    assert service.settings.keywords == ["Pipecat"]
    assert len(connections) == 2
    assert connections[1].handshake()["keywords"] == ["Pipecat"]


def _diarized_turn(turn_id: int, label: str, transcript: str) -> list[str]:
    """A turn as Meta sends it in DIARIZATION mode, speaker event before speechEnd."""
    return [
        json.dumps({"type": "speechStart", "turnId": turn_id, "audioProcessedMs": 0}),
        json.dumps({"type": "transcript", "transcript": transcript, "final": False}),
        json.dumps({"type": "speaker", "label": label, "audioProcessedMs": 900}),
        json.dumps({"type": "speechEnd", "turnId": turn_id, "audioProcessedMs": 800}),
        json.dumps({"type": "speechComplete", "turnId": turn_id, "transcript": transcript}),
    ]


@pytest.mark.asyncio
async def test_diarized_turns_carry_their_speaker(monkeypatch):
    connections = _patch_server(
        monkeypatch,
        _diarized_turn(0, "A", "My favorite fruit is the mango.")
        + _diarized_turn(1, "B", "Mine is the banana.")
        + _diarized_turn(2, "A", "I take the train."),
    )
    service = MetaSTTService(
        api_key="test-key",
        settings=MetaSTTService.Settings(
            mode="DIARIZATION", speaker_format="[Speaker {speaker_number}] {text}"
        ),
    )

    frames = _transcriptions(await _transcribe(connections, service))

    finals = [f for f in frames if isinstance(f, TranscriptionFrame)]
    assert [(f.speaker.label, f.speaker.number, f.text) for f in finals] == [
        ("A", 1, "[Speaker 1] My favorite fruit is the mango."),
        ("B", 2, "[Speaker 2] Mine is the banana."),
        ("A", 1, "[Speaker 1] I take the train."),
    ]
    assert all(f.speaker is None for f in frames if isinstance(f, InterimTranscriptionFrame))


@pytest.mark.asyncio
async def test_speaker_belongs_to_the_turn_open_when_it_arrives(monkeypatch):
    connections = _patch_server(
        monkeypatch,
        [
            json.dumps({"type": "speechStart", "turnId": 0}),
            json.dumps({"type": "speaker", "label": "A"}),
            json.dumps({"type": "speechEnd", "turnId": 0}),
            # The next turn opens before the first one completes.
            json.dumps({"type": "speechStart", "turnId": 1}),
            json.dumps({"type": "speechComplete", "turnId": 0, "transcript": "Hello."}),
            json.dumps({"type": "speaker", "label": "B"}),
            json.dumps({"type": "speechComplete", "turnId": 1, "transcript": "Hi."}),
        ],
    )
    service = MetaSTTService(
        api_key="test-key", settings=MetaSTTService.Settings(mode="DIARIZATION")
    )

    frames = _transcriptions(await _transcribe(connections, service))

    assert [(f.speaker.label, f.text) for f in frames] == [("A", "Hello."), ("B", "Hi.")]


@pytest.mark.asyncio
async def test_turn_with_several_speakers_is_not_labelled(monkeypatch):
    connections = _patch_server(
        monkeypatch,
        [
            json.dumps({"type": "speechStart", "turnId": 0}),
            json.dumps({"type": "speaker", "label": "A"}),
            json.dumps({"type": "speaker", "label": "B"}),
            json.dumps({"type": "speechComplete", "turnId": 0, "transcript": "Hello. Hi."}),
        ],
    )
    service = MetaSTTService(
        api_key="test-key", settings=MetaSTTService.Settings(mode="DIARIZATION")
    )

    [frame] = _transcriptions(await _transcribe(connections, service))

    assert frame.speaker is None
    assert frame.text == "Hello. Hi."


@pytest.mark.asyncio
async def test_speaker_format_change_does_not_reconnect(monkeypatch):
    connections = _patch_server(monkeypatch)
    service = MetaSTTService(
        api_key="test-key", settings=MetaSTTService.Settings(speaker_format="[{speaker}] {text}")
    )

    await _run(
        service,
        [STTUpdateSettingsFrame(delta=MetaSTTService.Settings(speaker_format="{speaker}: {text}"))],
    )

    assert service.settings.speaker_format == "{speaker}: {text}"
    assert len(connections) == 1
    assert "speaker_format" not in connections[0].sent[0]


@pytest.mark.asyncio
async def test_disconnect_half_closes_the_input_stream(monkeypatch):
    connections = _patch_server(monkeypatch)

    await _run(MetaSTTService(api_key="test-key"), [])

    assert json.loads(connections[0].sent[-1]) == {"type": "endStream"}
    assert connections[0].closed
