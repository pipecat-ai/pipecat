#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for the MoQ (Media over QUIC) transport.

The transport runs on a fake moq library and a fake clock (see
``tests/moq_transport_helpers.py``): a test plays the relay and the peer
through the fake, drives the bot through frames, and checks what the
transport published, the frames and events it produced, and when.

Areas covered:

1. **Peer audio**: Decoded audio reaches the pipeline as mono, downmixed
   when the browser publishes more channels than its mic has.

2. **Runner**: ``/start``'s MoQ config (mode, namespace, relay URL, the
   cert hash the browser pins) and ``MOQRunnerArguments``.

3. **Construction**: The publish broadcast and transcript track exist as
   soon as the transport does, the audio track opens once the output knows
   its sample rate, and the paths, bind and TLS settings reach moq.

4. **Transcript records**: Every published record carries ``seq`` and
   ``epoch``, and the peer's replayed records are dropped.

5. **Session-ending marker**: Goes out once, before the final audio drains.

6. **Outbound audio**: Pacing, presentation timestamps, and the
   interruption cut, which keeps uninterruptible audio playing.

7. **Client events**: ``on_client_connected``/``on_client_disconnected``
   handlers, including the legacy ``(transport)`` signature.

8. **Sessions**: Which errors are a peer leaving and which are failures,
   the client-mode redial within ``connection_timeout``, and the peer
   watchdogs.
"""

import array
import asyncio
import base64
import contextlib
import functools
import hashlib
import io
import linecache
import os
import sys
import types
import warnings
from collections import deque
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

pytest.importorskip("moq")
pytest.importorskip("fastapi")

import moq  # noqa: E402
from fastapi import FastAPI  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from pipecat.frames.frames import (  # noqa: E402
    ClientConnectedFrame,
    EndFrame,
    InterruptionFrame,
    OutputTransportMessageFrame,
    OutputTransportMessageUrgentFrame,
    TTSAudioRawFrame,
)
from pipecat.runner import run  # noqa: E402
from pipecat.runner.types import MOQRunnerArguments  # noqa: E402
from pipecat.runner.utils import create_transport  # noqa: E402
from pipecat.transports.moq.transport import (  # noqa: E402
    TRANSCRIPT_EPOCH_FIELD,
    TRANSCRIPT_SEQ_FIELD,
    MOQCallbacks,
    MOQParams,
    MOQTrack,
    MOQTrackType,
    MOQTransport,
    MOQTransportClient,
)
from pipecat.utils.errors import ErrorCategory  # noqa: E402
from tests.moq_transport_helpers import (  # noqa: E402
    DONE,
    WAIT_TIMEOUT_SECS,
    FakeMoq,
    MoqCall,
    audio_catalog,
    fake_moq,
    goodbye,
    record,
    wait_until,
)

URL = "https://relay.example.com/?jwt=tok.en"

RATE = 24000

# How long the cut's silence lasts, in seconds.
CUT_SILENCE_S = 0.02

# The peer's broadcast is announced but its route died: the relay refuses
# the subscription.
NOT_FOUND = moq.Error.Protocol(
    moq.ProtocolError(
        scope=moq.ErrorScope.STREAM, code=13, kind=moq.ProtocolKind.NOT_FOUND, message="dropped"
    )
)

# A relay's stream Cancel as the transcript and catalog readers report it.
RELAY_CANCEL = moq.Error.Protocol(
    moq.ProtocolError(
        scope=moq.ErrorScope.STREAM, code=1, kind=moq.ProtocolKind.CANCEL, message="cancelled"
    )
)

# What moq-ffi raises from ``Session.closed()`` when the relay refused the token.
UNAUTHORIZED_CLOSE = moq.Error.Protocol(
    moq.ProtocolError(
        scope=moq.ErrorScope.SESSION,
        code=2,
        kind=moq.ProtocolKind.UNAUTHORIZED,
        message="unauthorized",
    )
)

# A subscribe stream failing beneath a live session.
INTERNAL_ERROR = moq.Error.Audio("moq: internal error")


@pytest.fixture
def fake():
    with fake_moq() as fake:
        yield fake


def pcm(*samples: int) -> bytes:
    return array.array("h", samples).tobytes()


def samples(audio: bytes) -> list[int]:
    values = array.array("h")
    values.frombytes(audio)
    return list(values)


def tone(seconds: float, pattern: bytes = b"\x01\x02") -> bytes:
    """Mono S16 audio at ``RATE`` of the given length."""
    return pattern * int(RATE * seconds)


def protocol_error(scope, code: int, kind, message: str = "reset") -> moq.Error:
    return moq.Error.Protocol(moq.ProtocolError(scope=scope, code=code, kind=kind, message=message))


def served(fake: FakeMoq, *peers, **params) -> MoqCall:
    """A serve-mode bot whose session announces ``peers`` once the pipeline runs."""
    fake.serve_peers = list(peers)
    return MoqCall(fake, serve=True, **params)


def dialing(fake: FakeMoq, *script, **params) -> MoqCall:
    """A client-mode bot whose dials take ``script``'s outcomes in turn."""
    fake.script = list(script)
    return MoqCall(fake, relay_url=URL, **params)


def joining(fake: FakeMoq, **kwargs):
    """A peer that joins and sends a record, then stays."""
    return fake.peer(records=[record("client-ready", 0)], **kwargs)


def leaving(fake: FakeMoq, **kwargs):
    """A peer that sends a record, then says goodbye and leaves."""
    return fake.peer(records=[record("client-ready", 0), goodbye(1)], end=DONE, **kwargs)


def silent(fake: FakeMoq):
    """A peer whose broadcast is announced but serves nothing."""
    return fake.peer(catalogs=[])


def errors_of(call: MoqCall) -> list:
    return [args[1] for args in call.recorded("on_error")]


# ----------------------------------------------------------------------
# Peer audio
# ----------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "channels, sent, received",
    [
        # Mono, or a catalog without a channel count, passes through.
        (1, [100, 200, 300, 400], [100, 200, 300, 400]),
        (0, [100, 200], [100, 200]),
        # A buffer that doesn't divide into frames is left alone rather than
        # decoded as a partial frame.
        (2, [1, 2, 3, 4, 5], [1, 2, 3, 4, 5]),
        # ``@moq/publish`` publishes a mono mic as stereo with equal channels.
        (2, [1000, 1000, 2000, 2000, 3000, 3000], [1000, 2000, 3000]),
        (2, [1000, 3000, 2000, 4000, 3000, 5000, 4000, 6000], [2000, 3000, 4000, 5000]),
        (3, [3, 6, 9, 10, 20, 30], [6, 20]),
        # The sum can't overflow before the average, and the average stays in range.
        (2, [32767, 32767], [32767]),
        (2, [-32768, -32768], [-32768]),
    ],
)
async def test_the_peers_audio_reaches_the_pipeline_as_mono(fake, channels, sent, received):
    """The moq Opus decoder won't remap channels, so the transport decodes at
    the peer's channel count and averages them."""
    peer = fake.peer(channels=channels, audio=[pcm(*sent)])
    call = served(fake, peer, audio_in_sample_rate=16000)

    async with call.running():
        await call.until(call.audio_in, "the peer's audio")

    (frame,) = call.audio_in()
    assert samples(frame.audio) == received
    assert (frame.sample_rate, frame.num_channels) == (16000, 1)
    (output,) = peer.decoder_outputs
    assert (output.channels, output.sample_rate) == (channels, 16000)


@pytest.mark.asyncio
async def test_the_peers_audio_track_is_subscribed_from_its_catalog(fake):
    peer = fake.peer(catalogs=[SimpleNamespace(audio={}, video={}), audio_catalog(name="mic")])
    call = served(fake, peer, audio_in_max_latency_ms=300)

    async with call.running():
        await call.until_event("on_track_subscribed")

    assert call.recorded("on_track_subscribed") == [
        (MOQTrack(broadcast_path="pipecat/request", name="mic", track_type=MOQTrackType.AUDIO),)
    ]
    # The first catalog, published before the mic permission resolves, has no
    # audio; the transport waits for the one that does.
    assert sorted(peer.subscriptions) == ["catalog", "mic", "transcript.json.z"]
    assert peer.subscriptions.index("catalog") < peer.subscriptions.index("mic")
    (output,) = peer.decoder_outputs
    assert output.format == moq.AudioSampleFormat.S16
    assert output.max_age_us == 300_000


# ----------------------------------------------------------------------
# Runner
# ----------------------------------------------------------------------


@contextlib.contextmanager
def moq_runner(*argv: str, fingerprints: list[str] | None = None):
    """Run the development runner's ``main()`` for ``-t moq`` without starting the server.

    The bot reports ``fingerprints`` as its serve-mode cert and is ready at
    once. Yields the app and the runner arguments each bot was started with.
    """
    bots: list[MOQRunnerArguments] = []

    async def bot(runner_args):
        bots.append(runner_args)
        runner_args.cert_fingerprints = list(fingerprints or [])
        runner_args.ready_event.set()

    module = types.ModuleType("bot")
    module.bot = bot  # type: ignore[attr-defined]
    with contextlib.ExitStack() as stack:
        stack.enter_context(patch.dict(os.environ))
        stack.enter_context(patch.dict(sys.modules, {"__main__": module}))
        stack.enter_context(patch.object(run, "app", FastAPI()))
        stack.enter_context(patch.object(run, "RUNNER_FILE_STORAGE", None))
        stack.enter_context(patch.object(run, "RUNNER_DOWNLOADS_FOLDER", None))
        stack.enter_context(patch.object(run, "RUNNER_HOST", "localhost"))
        stack.enter_context(patch.object(run, "RUNNER_PORT", 7860))
        stack.enter_context(patch.object(run, "logger"))
        server = stack.enter_context(patch.object(run.uvicorn, "run"))
        stack.enter_context(patch.object(sys, "argv", ["bot.py", "-t", "moq", *argv]))
        stack.enter_context(patch.object(sys, "stdout", io.StringIO()))
        run.main()
        yield SimpleNamespace(app=run.app, bots=bots, server=server)


def start_moq(*argv: str, fingerprints: list[str] | None = None, sessions: int = 1) -> list[dict]:
    """The MoQ config each of ``sessions`` ``/start`` requests returns."""
    with moq_runner(*argv, fingerprints=fingerprints) as runner, TestClient(runner.app) as client:
        responses = [client.post("/start", json={"transport": "moq"}) for _ in range(sessions)]
    assert [response.status_code for response in responses] == [200] * sessions
    return [response.json()["moq"] for response in responses]


def self_signed_pem(tmp_path) -> tuple[str, str]:
    """Mint a self-signed cert into ``tmp_path``; return its path and base64 SHA-256."""
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import ec
    from cryptography.x509.oid import NameOID

    # The algorithm moq-rs mints its own certs with.
    key = ec.generate_private_key(ec.SECP256R1())
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "localhost")])
    now = datetime.now(UTC)
    cert = (
        x509.CertificateBuilder()
        .subject_name(name)
        .issuer_name(name)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now)
        .not_valid_after(now + timedelta(days=1))
        .sign(key, hashes.SHA256())
    )
    path = tmp_path / "cert.pem"
    path.write_bytes(cert.public_bytes(serialization.Encoding.PEM))
    der = cert.public_bytes(serialization.Encoding.DER)
    return str(path), base64.b64encode(hashlib.sha256(der).digest()).decode()


CLIENT_MODE = ("--moq-connect", "https://relay.example.com:4443/moq")


def test_start_hands_the_browser_the_hash_of_the_relays_pem(tmp_path):
    """In client mode the hash pins a self-signed relay's cert; it must match
    ``openssl x509 -outform der | openssl dgst -sha256 | base64``."""
    path, expected = self_signed_pem(tmp_path)
    (config,) = start_moq(*CLIENT_MODE, "--moq-tls-cert", path)
    assert config["certHash"] == expected
    assert config["serve"] is False


def test_start_sends_no_hash_for_an_unreadable_pem(tmp_path):
    """The browser reads a null hash as a CA-signed cert."""
    malformed = tmp_path / "bad.pem"
    malformed.write_text("not a real cert\n")
    for path in ("/nonexistent/cert.pem", str(malformed)):
        (config,) = start_moq(*CLIENT_MODE, "--moq-tls-cert", path)
        assert config["certHash"] is None


def test_start_sends_no_hash_without_a_cert():
    (config,) = start_moq(*CLIENT_MODE)
    assert config["certHash"] is None


def test_start_in_serve_mode_hands_the_browser_the_bots_own_cert():
    """The bot reports its cert fingerprint as hex; the browser's
    ``serverCertificateHashes`` wants base64 of the same bytes. Track names
    aren't pinned: the browser reads them from the bot's catalog."""
    digest = bytes(range(32))
    (config,) = start_moq(fingerprints=[digest.hex()])
    assert config == {
        "relayUrl": "https://localhost:4080/moq",
        "certHash": base64.b64encode(digest).decode(),
        "serve": True,
        "namespace": "pipecat",
        "clientId": "request",
        "botId": "response",
        "transcriptTrack": "transcript.json.z",
    }


@pytest.mark.parametrize("fingerprint", ["not-hex", "a"])
def test_start_sends_no_hash_for_a_malformed_fingerprint(fingerprint):
    (config,) = start_moq(fingerprints=[fingerprint])
    assert config["certHash"] is None


@pytest.mark.parametrize(
    "argv, serve, relay_url",
    [
        # Serving is the default, so a bare ``-t moq`` works offline.
        ((), True, "https://localhost:4080/moq"),
        # Naming a relay is the only thing that selects client mode.
        (CLIENT_MODE, False, "https://relay.example.com:4443/moq"),
        # A relay on standard HTTPS needn't spell out its port.
        (("--moq-connect", "https://cdn.moq.dev/anon"), False, "https://cdn.moq.dev:443/anon"),
        # An explicit --moq-serve isn't overridden by --moq-connect.
        (("--moq-serve", *CLIENT_MODE), True, "https://localhost:4080/moq"),
    ],
)
def test_start_resolves_the_mode_from_the_flags(argv, serve, relay_url):
    (config,) = start_moq(*argv)
    assert (config["serve"], config["relayUrl"]) == (serve, relay_url)


def test_serve_mode_gets_the_fixed_namespace():
    (config,) = start_moq()
    assert config["namespace"] == "pipecat"


def test_client_mode_mints_an_unguessable_namespace_per_session():
    """On a shared, possibly anonymous relay the namespace is all that keeps
    sessions apart, so each ``/start`` mints its own: 8 random bytes in hex on
    a readable prefix, in one path segment (it is joined into ``<namespace>/<id>``)."""
    configs = start_moq("--moq-connect", "https://cdn.moq.dev/anon", sessions=20)
    namespaces = [config["namespace"] for config in configs]
    assert len(set(namespaces)) == 20
    for namespace in namespaces:
        assert namespace.startswith("pipecat-")
        assert len(namespace.removeprefix("pipecat-")) == 16
        assert "/" not in namespace


@pytest.mark.parametrize("argv", [(), ("--moq-connect", "https://cdn.moq.dev/anon")])
def test_an_explicit_namespace_survives_both_modes(argv):
    (config,) = start_moq(*argv, "--moq-namespace", "my-room")
    assert config["namespace"] == "my-room"


async def _runner_transport(args: MOQRunnerArguments) -> MOQTransport:
    transport = await create_transport(args, {"moq": lambda: MOQParams(audio_in_enabled=True)})
    assert isinstance(transport, MOQTransport)
    return transport


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "args, dialed",
    [
        # The relay token rides in the query string.
        (MOQRunnerArguments(relay_url=URL, namespace="ns"), URL),
        (MOQRunnerArguments("relay.example.com", 4443), "https://relay.example.com:4443/moq"),
    ],
)
async def test_runner_arguments_reach_the_transport(fake, args, dialed):
    call = MoqCall(fake, transport=await _runner_transport(args))

    async with call.running():
        await call.until_event("on_connected")

    assert fake.clients[0].url == dialed
    assert fake.broadcast.path == f"{args.namespace}/response"


@pytest.mark.asyncio
async def test_a_relay_url_wins_over_host_and_port_with_a_warning(fake):
    with patch("pipecat.runner.types.logger") as log:
        args = MOQRunnerArguments("other.example.com", 4443, relay_url=URL)
    log.warning.assert_called_once()
    call = MoqCall(fake, transport=await _runner_transport(args))

    async with call.running():
        await call.until_event("on_connected")

    assert fake.clients[0].url == URL


def test_a_relay_url_alone_logs_no_warning():
    with patch("pipecat.runner.types.logger") as log:
        MOQRunnerArguments(relay_url="https://relay.example.com/")
    log.warning.assert_not_called()


def test_client_mode_needs_a_dial_target():
    with pytest.raises(ValueError):
        MOQRunnerArguments()
    with pytest.raises(ValueError):
        MOQRunnerArguments(host="relay.example.com")


def test_serve_mode_needs_no_dial_target():
    assert MOQRunnerArguments(serve=True).serve


# ----------------------------------------------------------------------
# Construction
# ----------------------------------------------------------------------


def test_the_broadcast_and_transcript_track_exist_before_the_session(fake):
    """The output can write before the session is up, so the broadcast and the
    transcript track are created with the transport, at their final path.
    Otherwise the bot's first few hundred ms of speech are lost."""
    MOQTransport(MOQParams(audio_in_enabled=True, audio_out_enabled=True))

    (broadcast,) = fake.broadcasts
    assert broadcast.path == "pipecat/response"
    assert broadcast.events == ["publish_json_stream"]
    assert broadcast.transcript is not None
    assert (broadcast.transcript.name, broadcast.transcript.compression) == (
        "transcript.json.z",
        True,
    )
    assert not fake.clients and not fake.servers


@pytest.mark.asyncio
async def test_the_audio_track_opens_at_the_pipelines_rate_then_the_broadcast_is_announced(fake):
    """The output's sample rate is only known once the pipeline sets up, and
    moq-rs routes only announced broadcasts, announced after their last track."""
    call = served(fake, audio_out_sample_rate=16000, audio_out_frame_ms=10)
    assert fake.broadcast.events == ["publish_json_stream"]

    async with call.running():
        pass

    broadcast = fake.broadcast
    assert broadcast.events[:3] == ["publish_json_stream", "encode_audio", "announce"]
    assert broadcast.events.count("announce") == 1
    audio = broadcast.audio
    assert audio is not None
    assert audio.name == "bot-audio"
    assert (audio.encoder_input.sample_rate, audio.encoder_input.channels) == (16000, 1)
    assert audio.encoder_input.format == moq.AudioSampleFormat.S16
    # Browsers decode Opus at 48 kHz whatever the catalog says.
    assert audio.encoder_output.sample_rate == 48000
    assert audio.encoder_output.frame_duration_us == 10_000


@pytest.mark.asyncio
async def test_without_audio_out_the_transcript_track_is_announced_at_once(fake):
    """With no audio track to wait for, the transcript is the last track, so
    the broadcast is announced with the transport, once."""
    call = served(fake, audio_out_enabled=False)
    assert fake.broadcast.events == ["publish_json_stream", "announce"]

    async with call.running():
        pass

    assert fake.broadcast.events.count("announce") == 1
    assert "encode_audio" not in fake.broadcast.events


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "params, publish, subscribe",
    [
        ({}, "pipecat/response", "pipecat/request"),
        (
            {"namespace": "myroom", "participant_id": "alice", "peer_id": "bob"},
            "myroom/alice",
            "myroom/bob",
        ),
        # Explicit paths win over ``<namespace>/<id>``, for paths assigned
        # elsewhere, e.g. by a relay that derives the bot's path from the peer's.
        (
            {
                "namespace": "ignored",
                "participant_id": "ignored",
                "peer_id": "ignored",
                "response_path": "room1/agent.hang",
                "request_path": "room1.hang",
            },
            "room1/agent.hang",
            "room1.hang",
        ),
        # Either may be set alone; the other still derives.
        (
            {"namespace": "myroom", "participant_id": "alice", "response_path": "somewhere/else"},
            "somewhere/else",
            "myroom/request",
        ),
        (
            {"namespace": "myroom", "peer_id": "bob", "request_path": "somewhere/else"},
            "myroom/response",
            "somewhere/else",
        ),
    ],
)
async def test_the_broadcast_paths_come_from_the_params(fake, params, publish, subscribe):
    call = served(fake, fake.peer(path=subscribe), **params)

    async with call.running():
        await call.until_event("on_client_connected")

    assert fake.broadcast.path == publish
    assert fake.servers[0].subscribe.requests == [subscribe]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "params, bind",
    [
        # Serve mode needs a listen address, by default on the constructor's port.
        ({"serve": True}, "[::]:4080"),
        ({"serve": True, "bind": "[::]:9000"}, "[::]:9000"),
        # In client mode None dials from an ephemeral port; the serve default
        # mustn't leak in, and a chosen source port isn't ignored.
        ({}, None),
        ({"bind": "[::]:9000"}, "[::]:9000"),
    ],
)
async def test_the_bind_address(fake, params, bind):
    call = MoqCall(fake, relay_url=URL, **params)

    async with call.running():
        await call.until_event("on_connected")

    if params.get("serve"):
        assert fake.servers[0].bind == bind
    else:
        assert fake.clients[0].kwargs["bind"] == bind


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "params, bind",
    [
        ({"serve_bind": "[::]:9000"}, "[::]:9000"),
        ({"bind": "[::]:1", "serve_bind": "[::]:2"}, "[::]:1"),
    ],
)
async def test_the_deprecated_serve_bind_still_sets_the_bind(fake, params, bind):
    """Pydantic drops unknown fields, so without the alias a bot pinning
    ``serve_bind`` would silently listen on the default address."""
    with pytest.warns(DeprecationWarning):
        call = MoqCall(fake, serve=True, **params)

    async with call.running():
        await call.until_event("on_connected")

    assert fake.servers[0].bind == bind


def test_the_deprecated_serve_bind_warning_names_the_line_that_sets_it():
    with pytest.warns(DeprecationWarning) as caught:
        MOQParams(serve_bind="[::]:9000")
    assert caught[0].filename == __file__
    assert "MOQParams(serve_bind=" in linecache.getline(__file__, caught[0].lineno)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "params, present, absent",
    [
        (
            {},
            {"reconnect": False, "tls_verify": True},
            ["tls_cert", "tls_key", "tls_roots", "tls_fingerprints"],
        ),
        # A relay that authenticates its peers with mTLS needs the client cert.
        (
            {"client_tls_cert": "/c.pem", "client_tls_key": "/k.pem"},
            {"tls_cert": "/c.pem", "tls_key": "/k.pem"},
            [],
        ),
        # A cert without its key can't be loaded, so either alone is dropped.
        ({"client_tls_cert": "/c.pem"}, {}, ["tls_cert", "tls_key"]),
        ({"client_tls_key": "/k.pem"}, {}, ["tls_cert", "tls_key"]),
        # A private CA and a pinned self-signed relay are verified, not trusted blindly.
        (
            {"client_tls_roots": ["/ca.pem"], "client_tls_fingerprints": ["ab:cd"]},
            {"tls_roots": ["/ca.pem"], "tls_fingerprints": ["ab:cd"]},
            [],
        ),
        ({"verify_ssl": False}, {"tls_verify": False}, []),
    ],
)
async def test_the_client_tls_settings_reach_the_dial(fake, params, present, absent):
    """The transport owns retry, so the library's own reconnect is off: it
    would wrap a refused session's close in a retry-timeout error, hiding the
    code that marks a refused token."""
    call = MoqCall(fake, relay_url=URL, **params)

    async with call.running():
        await call.until_event("on_connected")

    kwargs = fake.clients[0].kwargs
    assert {key: kwargs[key] for key in present} == present
    assert not set(absent) & set(kwargs)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "params, tls",
    [
        ({}, {"tls_generate": ["localhost"]}),
        ({"serve_tls_host": "bot.local"}, {"tls_generate": ["bot.local"]}),
        (
            {"serve_tls_cert": "/c.pem", "serve_tls_key": "/k.pem"},
            {"tls_cert": ["/c.pem"], "tls_key": ["/k.pem"]},
        ),
    ],
)
async def test_the_serve_tls_settings_reach_the_server(fake, params, tls):
    call = served(fake, **params)

    async with call.running():
        await call.until_event("on_connected")

    kwargs = fake.servers[0].kwargs
    assert {key: kwargs[key] for key in kwargs if key.startswith("tls_")} == tls


@pytest.mark.asyncio
async def test_the_cert_fingerprints_are_known_once_the_bot_has_bound(fake):
    """The runner hands them to the browser to pin; before the bind, and
    after the session, there are none."""
    fake.fingerprints = ["0123"]
    peer = fake.peer()
    call = served(fake, peer)
    assert call.transport.cert_fingerprints == []

    async with call.running():
        await call.until_event("on_connected")
        assert call.transport.cert_fingerprints == ["0123"]
        peer.leave()
        await call.until_event("on_disconnected")
        assert call.transport.cert_fingerprints == []


# ----------------------------------------------------------------------
# Transcript records
# ----------------------------------------------------------------------


@pytest.mark.asyncio
async def test_published_records_are_numbered_from_zero_under_one_epoch(fake):
    first = {"label": "rtvi-ai", "type": "a"}
    second = {"label": "rtvi-ai", "type": "b"}
    call = served(fake)

    async with call.running():
        await call.send(
            OutputTransportMessageUrgentFrame(message=first),
            OutputTransportMessageFrame(message=second),
        )
        await wait_until(lambda: len(fake.broadcast.transcript.records) == 2, "two records")

    a, b, *_ = fake.broadcast.transcript.records
    assert (a[TRANSCRIPT_SEQ_FIELD], b[TRANSCRIPT_SEQ_FIELD]) == (0, 1)
    assert a[TRANSCRIPT_EPOCH_FIELD] == b[TRANSCRIPT_EPOCH_FIELD]
    assert fake.broadcast.transcript.messages()[:2] == [first, second]
    # The message itself is not modified.
    assert first == {"label": "rtvi-ai", "type": "a"}


@pytest.mark.asyncio
async def test_each_transport_has_its_own_epoch(fake):
    """A restarted bot is a new peer, so its count must not collide with the
    watermark a subscriber kept from the previous one."""
    epochs = []
    for _ in range(2):
        call = served(fake)
        async with call.running():
            await call.send(OutputTransportMessageUrgentFrame(message={"type": "x"}))
            await wait_until(lambda: fake.broadcast.transcript.records, "a record")
        epochs.append(fake.broadcast.transcript.records[0][TRANSCRIPT_EPOCH_FIELD])
    assert epochs[0] != epochs[1]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "records, messages",
    [
        # The transport fields are stripped.
        ([record("a", 0, "e1")], [record("a")]),
        # A resubscribe replays the whole log; what was delivered is dropped.
        (
            [
                record(t, s, "e")
                for t, s in [("a", 0), ("b", 1), ("c", 2), ("a", 0), ("b", 1), ("c", 2), ("d", 3)]
            ],
            [record(t) for t in "abcd"],
        ),
        # A new epoch is a new peer instance, whose count starts over.
        (
            [record("a", 5, "old"), record("b", 0, "new"), record("b", 0, "new")],
            [record("a"), record("b")],
        ),
        # A peer that predates the fields can't be deduplicated, but must work.
        ([record("client-ready"), record("client-ready")], [record("client-ready")] * 2),
        ([{"type": "a", "seq": True}], [{"type": "a", "seq": True}]),
    ],
)
async def test_the_peers_replayed_records_are_dropped(fake, records, messages):
    call = served(fake, fake.peer(records=records, end=DONE))

    async with call.running():
        await call.until_event("on_disconnected")

    assert call.messages() == messages


# ----------------------------------------------------------------------
# Session-ending marker
# ----------------------------------------------------------------------


def markers(stream) -> list[dict]:
    return [
        r
        for r in stream.records
        if r.get("label") == "moq-transport" and r.get("type") == "session-ending"
    ]


async def _speak(call: MoqCall, seconds: float, *, interruptible: bool = True) -> bytes:
    """Queue TTS audio, wait until the transport has written all of it, and return it."""
    audio = call.fake.broadcast.audio
    before = len(audio.writes)
    frame = TTSAudioRawFrame(tone(seconds), RATE, 1)
    frame.interruptible = interruptible
    await call.queue(frame)
    chunks = -(-len(frame.audio) // call.transport.output().audio_chunk_size)
    await wait_until(lambda: len(audio.writes) >= before + chunks, "the audio to be written")
    return frame.audio


@pytest.mark.asyncio
async def test_ending_publishes_the_marker_before_the_final_audio_drains(fake):
    """The browser must learn the call is over while the final audio still
    plays, not after a drain that can run to ``audio_out_max_buffer_ms``.
    The marker rides the transcript stream with ``seq`` and ``epoch``, and
    both transports releasing the session, then the disconnect, publish it
    once."""
    call = served(fake, joining(fake), audio_out_end_silence_secs=0)

    async with call.running():
        await call.until_event("on_client_connected")
        await _speak(call, 1.0)
        start = fake.clock.now
        await call.queue(EndFrame())
        stream = fake.broadcast.transcript
        await wait_until(lambda: markers(stream) and fake.clock.sleeping, "the marker")
        # The drain, the second of audio ahead plus the jitter margin, is still on.
        assert fake.clock.now == start
        assert fake.clock.sleeps[0] == pytest.approx(1.3)
        await call.until(call.run_task.done, "the pipeline to end")

    (marker,) = markers(stream)
    assert {TRANSCRIPT_SEQ_FIELD, TRANSCRIPT_EPOCH_FIELD} <= set(marker)


@pytest.mark.asyncio
async def test_cancelling_publishes_the_marker_once(fake):
    """Cancellation doesn't drain, but the browser still needs the marker
    before the WebTransport vanishes."""
    call = served(fake, joining(fake))

    async with call.running():
        await call.until_event("on_client_connected")
        await _speak(call, 1.0)
        cancelled = fake.clock.now

    assert len(markers(fake.broadcast.transcript)) == 1
    # The marker is given a quarter second to reach the wire before the
    # broadcast is torn down.
    assert fake.broadcast.finished_at == pytest.approx(cancelled + 0.25)
    assert fake.broadcast.audio.finished
    assert fake.broadcast.transcript.finished
    assert fake.broadcast.events[-1] == "finish"


@pytest.mark.asyncio
async def test_cleanup_publishes_the_marker_when_no_holder_released_the_session(fake):
    """The last-resort cleanup of a pipeline torn down without stop or cancel
    still gets the marker out."""
    transport = MOQTransport(MOQParams(audio_in_enabled=True, audio_out_enabled=True))
    cleanup = asyncio.create_task(transport.output().cleanup())
    await fake.clock.run_until(cleanup.done, "the cleanup")
    await cleanup
    assert len(markers(fake.broadcast.transcript)) == 1


# ----------------------------------------------------------------------
# Outbound audio: pacing, timestamps and the interruption cut
# ----------------------------------------------------------------------


def audio_client(fake: FakeMoq, **params) -> MOQTransportClient:
    """A transport client with its audio track open at ``RATE``."""
    callbacks = MOQCallbacks(
        on_connected=AsyncMock(),
        on_disconnected=AsyncMock(),
        on_client_connected=AsyncMock(),
        on_client_disconnected=AsyncMock(),
        on_track_subscribed=AsyncMock(),
        on_error=AsyncMock(),
        on_audio_received=AsyncMock(),
        on_message_received=AsyncMock(),
    )
    client = MOQTransportClient(
        params=MOQParams(audio_in_enabled=True, audio_out_enabled=True, **params),
        url="https://relay/moq",
        bind=None,
        callbacks=callbacks,
    )
    client.open_audio_track(RATE)
    return client


async def cut(client: MOQTransportClient):
    """Cut the audio; it must finish without waiting on the clock."""
    await asyncio.wait_for(client.cut_audio(), WAIT_TIMEOUT_SECS)


def started(coroutine) -> asyncio.Task:
    return asyncio.ensure_future(coroutine)


async def until_sleeping(fake: FakeMoq):
    await wait_until(lambda: fake.clock.sleeping, "a pacing sleep")


@pytest.mark.asyncio
async def test_the_first_write_re_anchors_the_encoder_epoch(fake):
    client = audio_client(fake)
    await client.publish_audio(tone(0.02))
    audio = fake.broadcast.audio
    assert audio.log[0] == "reset_epoch"
    assert audio.data == [tone(0.02)]


@pytest.mark.asyncio
@pytest.mark.parametrize("gap, resets", [(0.1, 1), (1.0, 2)])
async def test_only_an_idle_gap_re_anchors_the_epoch(fake, gap, resets):
    """Re-anchoring drops the encoder's pending samples and lookahead, so a
    delivery stall mid-utterance mustn't trip it; a gap between turns does."""
    client = audio_client(fake)
    await client.publish_audio(tone(0.02))
    fake.clock.advance(0.02 + gap)
    await client.publish_audio(tone(0.02))
    assert fake.broadcast.audio.resets == resets


@pytest.mark.asyncio
async def test_a_pacing_reset_mid_sleep_re_anchors_the_waiting_write(fake):
    """An interruption can reset the pacing while a write sleeps. The write
    still lands, re-anchored like a fresh one, and the clock runs from it."""
    client = audio_client(fake, audio_out_max_buffer_ms=50)
    await client.publish_audio(tone(0.3))
    writer = started(client.publish_audio(tone(0.3)))
    await until_sleeping(fake)
    client.reset_audio_pacing()
    fake.clock.advance(0.25)
    await writer
    audio = fake.broadcast.audio
    assert audio.resets == 2
    # The timeline never moves back over the cancelled lookahead.
    assert audio.timestamps == [0, 300_000]
    # The clock runs from the late write: the next one waits its 0.3 s less the budget.
    next_write = started(client.publish_audio(tone(0.02)))
    await until_sleeping(fake)
    assert fake.clock.sleeps[-1] == pytest.approx(0.25)
    fake.clock.advance(0.25)
    await next_write


@pytest.mark.asyncio
async def test_a_late_wake_keeps_the_pacing_clock_on_schedule(fake):
    """With a budget at or below the event loop's wake-up delay every pacing
    sleep ends late. Absorbing that delay each write would publish slower
    than real time and run the player's buffer dry."""
    client = audio_client(fake, audio_out_max_buffer_ms=0)
    await client.publish_audio(tone(0.02))
    writer = started(client.publish_audio(tone(0.02)))
    await until_sleeping(fake)
    assert fake.clock.sleeps[-1] == pytest.approx(0.02)
    # Wakes 10 ms late.
    fake.clock.advance(0.03)
    await writer
    # Two chunks are due by 40 ms: the third waits 10 ms, not another 20.
    third = started(client.publish_audio(tone(0.02)))
    await until_sleeping(fake)
    assert fake.clock.sleeps[-1] == pytest.approx(0.01)
    fake.clock.advance(0.01)
    await third


@pytest.mark.asyncio
@pytest.mark.parametrize("interrupted", [False, True])
async def test_the_timestamps_carry_the_gap_between_turns(fake, interrupted):
    """The player anchors to wall clock on its first frame, so a timeline that
    advanced only by audio duration would play every later turn late by the
    silence before it. A plain turn gap re-anchors by itself, an interruption
    through the pacing reset."""
    client = audio_client(fake)
    await client.publish_audio(tone(0.02))
    if interrupted:
        client.reset_audio_pacing()
    fake.clock.advance(5.0)
    await client.publish_audio(tone(0.02))
    audio = fake.broadcast.audio
    assert audio.resets == 2
    assert audio.timestamps[0] == 0
    assert audio.timestamps[1] == pytest.approx(5_000_000, abs=20_000)


@pytest.mark.asyncio
async def test_a_continuous_run_of_writes_stays_future_dated(fake):
    """Within an utterance the bot writes faster than real time and the
    timeline advances by audio duration, so the player buffers the lookahead."""
    client = audio_client(fake)
    await client.publish_audio(tone(0.02))
    await client.publish_audio(tone(0.02))
    assert fake.broadcast.audio.timestamps == [0, 20_000]
    assert fake.broadcast.audio.resets == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("reset", [False, True])
async def test_a_teardown_mid_sleep_drops_the_waiting_write(fake, reset):
    """The peer left with a full buffer: the session is torn down while a
    write sleeps. The write is dropped without touching the finished track,
    even if a pacing reset landed in the same sleep."""
    client = audio_client(fake, audio_out_max_buffer_ms=50)
    await client.publish_audio(tone(1.0))
    writer = started(client.publish_audio(tone(0.02)))
    await until_sleeping(fake)
    if reset:
        client.reset_audio_pacing()
    disconnect = started(client.disconnect())
    await fake.clock.run_until(lambda: disconnect.done() and writer.done(), "the teardown")
    await disconnect
    await writer
    assert fake.broadcast.audio.log == ["reset_epoch", tone(1.0), "finish"]


@pytest.mark.asyncio
async def test_an_interruption_cut_publishes_a_discontinuity_on_silence(fake):
    """The browser flushes only its playback ring on interruption; the
    cancelled write-ahead plays until an epoch discontinuity truncates it,
    which reaches the wire with the next write, so the cut writes a short
    silence. The timeline stays monotonic for the next reply."""
    client = audio_client(fake)
    await client.publish_audio(tone(0.02))
    await cut(client)
    audio = fake.broadcast.audio
    assert audio.log[2] == "reset_epoch"
    silence = audio.data[1]
    assert silence == b"\x00" * int(RATE * CUT_SILENCE_S) * 2
    assert audio.timestamps[1] == 20_000
    fake.clock.advance(2.0)
    await client.publish_audio(tone(0.02))
    assert audio.timestamps[2] > audio.timestamps[1]


@pytest.mark.asyncio
async def test_an_interruption_with_nothing_written_leaves_the_track_alone(fake):
    client = audio_client(fake)
    await cut(client)
    assert fake.broadcast.audio.log == []


def assert_remainder(remainder: bytes, source: bytes, *, played_s: float):
    """The remainder is the source's tail, less what played, to a sample or two."""
    assert source.endswith(remainder)
    assert len(remainder) == pytest.approx(len(source) - int(played_s * RATE) * 2, abs=4)


def written_after(audio, count: int) -> list[bytes]:
    return audio.data[count:]


@pytest.mark.asyncio
async def test_the_cut_republishes_the_unplayed_protected_remainder(fake):
    """An uninterruptible announcement interrupted 25 ms in keeps its
    remaining 75 ms: silence carries the discontinuity, then the remainder."""
    client = audio_client(fake)
    announcement = tone(0.1)
    await client.publish_audio(announcement, interruptible=False)
    fake.clock.advance(0.025)
    await cut(client)
    audio = fake.broadcast.audio
    assert audio.resets == 2
    silence, remainder = written_after(audio, 1)
    assert silence == b"\x00" * len(silence)
    assert_remainder(remainder, announcement, played_s=0.025)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "interruptible, played", [(True, 0.025), (False, 1.0)], ids=["interruptible", "played-out"]
)
async def test_the_cut_republishes_nothing_else(fake, interruptible, played):
    """Ordinary speech is cut entirely, and protected audio that has
    already played isn't played again."""
    client = audio_client(fake)
    await client.publish_audio(tone(0.1), interruptible=interruptible)
    fake.clock.advance(played)
    await cut(client)
    (silence,) = written_after(fake.broadcast.audio, 1)
    assert silence == b"\x00" * len(silence)


@pytest.mark.asyncio
async def test_the_interruptible_tail_behind_an_announcement_is_still_cut(fake):
    client = audio_client(fake)
    announcement = tone(0.1)
    await client.publish_audio(announcement, interruptible=False)
    await client.publish_audio(tone(0.1, b"\x03\x04"))
    fake.clock.advance(0.025)
    await cut(client)
    silence, remainder = written_after(fake.broadcast.audio, 2)
    assert silence == b"\x00" * len(silence)
    assert_remainder(remainder, announcement, played_s=0.025)


@pytest.mark.asyncio
async def test_a_second_cut_still_protects_the_remainder(fake):
    """The republished remainder is protected again."""
    client = audio_client(fake)
    announcement = tone(0.1)
    await client.publish_audio(announcement, interruptible=False)
    fake.clock.advance(0.025)
    await cut(client)
    fake.clock.advance(0.025)
    await cut(client)
    silence, remainder = written_after(fake.broadcast.audio, 3)
    assert silence == b"\x00" * len(silence)
    # The first cut kept 75 ms behind 20 ms of silence; 25 ms later the
    # silence and 5 ms of the remainder have played.
    assert_remainder(remainder, announcement, played_s=0.025 + (0.025 - CUT_SILENCE_S))


@pytest.mark.asyncio
async def test_the_cut_commits_without_waiting_on_the_pacing(fake):
    """The output's audio task writes concurrently with the cut; a wait
    between the drain and the last replayed write would let a later chunk
    land inside the replay. A replay past the pacing budget still doesn't wait."""
    client = audio_client(fake, audio_out_max_buffer_ms=10)
    first, second = tone(0.04), tone(0.04, b"\x03\x04")
    await client.publish_audio(first, interruptible=False)
    writer = started(client.publish_audio(second, interruptible=False))
    await fake.clock.run_until(writer.done, "the second write")
    sleeps = len(fake.clock.sleeps)
    await cut(client)
    assert len(fake.clock.sleeps) == sleeps
    silence, tail, whole = written_after(fake.broadcast.audio, 2)
    assert silence == b"\x00" * len(silence)
    assert_remainder(tail, first, played_s=0.03)
    assert whole == second


@pytest.mark.asyncio
async def test_a_protected_write_in_flight_at_the_cut_lands_after_the_replay(fake):
    """A protected chunk waiting on the pacing when the interruption lands
    is written after the whole cut, behind the replayed remainder, and is
    protected by the next cut in turn."""
    client = audio_client(fake, audio_out_max_buffer_ms=10)
    committed, in_flight = tone(0.04), tone(0.04, b"\x03\x04")
    await client.publish_audio(committed, interruptible=False)
    writer = started(client.publish_audio(in_flight, interruptible=False))
    await until_sleeping(fake)
    await cut(client)
    fake.clock.advance(0.03)
    await writer
    first, silence, replay, late = fake.broadcast.audio.data
    assert first == replay == committed
    assert silence == b"\x00" * len(silence)
    assert late == in_flight
    await cut(client)
    assert fake.broadcast.audio.data[-1] == in_flight


@pytest.mark.asyncio
async def test_a_cut_landing_as_the_writers_pacing_sleep_ends_still_replays_first(fake):
    """A writer whose sleep ends just as the cut lands can only write after
    the whole cut: a replay that waited on the pacing would let it in."""
    client = audio_client(fake, audio_out_max_buffer_ms=10)
    committed, in_flight = tone(0.04), tone(0.04, b"\x03\x04")
    await client.publish_audio(committed, interruptible=False)
    writer = started(client.publish_audio(in_flight, interruptible=False))
    await until_sleeping(fake)
    # The cut is scheduled before the clock wakes the writer, so it runs first.
    cutting = started(client.cut_audio())
    fake.clock.advance(0.03)
    await wait_until(lambda: cutting.done() and writer.done(), "the cut and the write")
    await cutting
    await writer
    first, silence, replay, late = fake.broadcast.audio.data
    assert first == committed
    assert silence == b"\x00" * len(silence)
    assert_remainder(replay, committed, played_s=0.03)
    assert late == in_flight


def test_the_default_write_ahead_cap_is_2s():
    assert MOQParams().audio_out_max_buffer_ms == 2000


@pytest.mark.asyncio
@pytest.mark.parametrize("cap_ms, lookahead_s", [(50, 0.05), (1000, 0.2)])
async def test_the_cap_bounds_how_far_ahead_the_bot_writes(fake, cap_ms, lookahead_s):
    """The lookahead is what a cancelled utterance keeps playing after an
    interruption: 200 ms written against a 50 ms cap paces to it, never more
    than a chunk past it, while a 1 s cap takes it all at once."""
    client = audio_client(fake, audio_out_max_buffer_ms=cap_ms)
    start = fake.clock.now

    async def write():
        for _ in range(10):
            await client.publish_audio(tone(0.02))

    writer = started(write())
    await fake.clock.run_until(writer.done, "the writes")
    audio = fake.broadcast.audio
    ahead = [
        (timestamp / 1e6 + 0.02) - (when - start)
        for timestamp, when in zip(audio.timestamps, audio.write_times, strict=True)
    ]
    assert max(ahead) <= cap_ms / 1000 + 0.021
    assert ahead[-1] == pytest.approx(lookahead_s, abs=0.021)
    assert fake.clock.now - start == pytest.approx(0.2 - lookahead_s, abs=0.021)


@pytest.mark.asyncio
async def test_an_uninterruptible_announcement_survives_an_interruption_frame(fake):
    """Through the pipeline: the announcement already handed to moq is
    republished after the cut's discontinuity."""
    call = served(fake)

    async with call.running():
        announcement = await _speak(call, 0.04, interruptible=False)
        await call.send(InterruptionFrame())
        first, silence, republished = fake.broadcast.audio.data

    assert first == announcement
    assert silence == b"\x00" * len(silence)
    assert republished and announcement.endswith(republished)


@pytest.mark.asyncio
async def test_ordinary_speech_is_cut_by_an_interruption_frame(fake):
    call = served(fake)

    async with call.running():
        await _speak(call, 0.04)
        await call.queue(InterruptionFrame())
        await wait_until(lambda: len(fake.broadcast.audio.data) >= 2, "the cut")
        await call.send()

    speech, silence = fake.broadcast.audio.data
    assert silence == b"\x00" * len(silence)


@pytest.mark.asyncio
async def test_an_interruption_frame_cuts_while_a_write_waits_on_the_pacing(fake):
    """The discontinuity goes out at once; the chunk being written still
    lands after it, on the timeline right behind the silence."""
    call = served(fake, audio_out_max_buffer_ms=50)

    async with call.running():
        output = call.transport.output()
        frame = TTSAudioRawFrame(tone(0.2), RATE, 1)
        await call.queue(frame)
        await wait_until(lambda: fake.clock.sleeps, "a pacing sleep")
        audio = fake.broadcast.audio
        written = len(audio.data)
        await call.queue(InterruptionFrame())
        await wait_until(lambda: len(audio.data) > written, "the cut's silence")
        assert audio.data[written] == b"\x00" * int(RATE * CUT_SILENCE_S) * 2
        assert audio.resets == 2
        await fake.clock.run_until(lambda: len(audio.data) > written + 1, "the waiting chunk")
        chunk = audio.data[written + 1]
        assert len(chunk) == output.audio_chunk_size
        assert audio.timestamps[written + 1] == audio.timestamps[written] + 20_000
        assert audio.resets == 2


# ----------------------------------------------------------------------
# Client events
# ----------------------------------------------------------------------

CLIENT_EVENTS = ("on_client_connected", "on_client_disconnected")

CLIENT = {"id": "request"}


class LegacySyncCallable:
    """A hashable callable object with the legacy ``(transport)`` arity."""

    def __init__(self):
        self.calls = []

    def __call__(self, transport):
        self.calls.append(transport)


class UnhashableLegacySyncCallable(LegacySyncCallable):
    __hash__ = None  # type: ignore[assignment]


class NewSyncCallable:
    """A hashable callable object with the ``(transport, client)`` arity."""

    def __init__(self):
        self.calls = []

    def __call__(self, transport, client):
        self.calls.append((transport, client))


class UnhashableNewSyncCallable(NewSyncCallable):
    __hash__ = None  # type: ignore[assignment]


class EqualTaggedCallable:
    """Distinct callable objects that all compare equal to each other."""

    def __init__(self, calls, tag):
        self.calls = calls
        self.tag = tag

    def __call__(self, transport):
        self.calls.append(self.tag)

    def __eq__(self, other):
        return isinstance(other, EqualTaggedCallable)

    __hash__ = object.__hash__


class HandlerMethods:
    """Bound-method handlers of every arity."""

    def __init__(self):
        self.legacy_calls = []
        self.new_calls = []

    def legacy_sync(self, transport):
        self.legacy_calls.append(transport)

    async def legacy_async(self, transport):
        self.legacy_calls.append(transport)

    def new_sync(self, transport, client):
        self.new_calls.append((transport, client))

    async def new_async(self, transport, client):
        self.new_calls.append((transport, client))


def client_transport() -> MOQTransport:
    return MOQTransport(MOQParams(audio_in_enabled=True, audio_out_enabled=True, serve=True))


async def fire_client_events(fake: FakeMoq, transport: MOQTransport) -> MoqCall:
    """Have the peer join and leave, firing each client event once."""
    peer = fake.peer()
    fake.serve_peers = [peer]
    call = MoqCall(fake, transport=transport)
    async with call.running():
        await call.until_event("on_client_connected")
        peer.leave()
        await call.until_event("on_client_disconnected")
        await fake.clock.settle()
    return call


def add_legacy(transport: MOQTransport, event_name: str, handler):
    with pytest.warns(DeprecationWarning, match=event_name):
        transport.add_event_handler(event_name, handler)


@pytest.mark.asyncio
async def test_client_event_handlers_receive_the_client(fake):
    transport = client_transport()
    seen = []

    @transport.event_handler("on_client_connected")
    async def on_client_connected(transport, client):
        seen.append(("connected", client))

    @transport.event_handler("on_client_disconnected")
    async def on_client_disconnected(transport, client):
        seen.append(("disconnected", client))

    call = await fire_client_events(fake, transport)

    assert seen == [("connected", CLIENT), ("disconnected", CLIENT)]
    assert len(call.downstream.of_type(ClientConnectedFrame)) == 1


@pytest.mark.asyncio
async def test_a_legacy_single_argument_handler_still_fires(fake):
    transport = client_transport()
    seen = []

    with pytest.warns(DeprecationWarning, match="on_client_connected"):

        @transport.event_handler("on_client_connected")
        async def on_client_connected(transport):
            seen.append(("connected", transport))

    with pytest.warns(DeprecationWarning, match="on_client_disconnected"):

        @transport.event_handler("on_client_disconnected")
        def on_client_disconnected(transport):
            seen.append(("disconnected", transport))

    await fire_client_events(fake, transport)

    assert seen == [("connected", transport), ("disconnected", transport)]


def legacy_handler_cases():
    sync_partial_calls = []

    def sync_target(tag, transport):
        sync_partial_calls.append(transport)

    async_partial_calls = []

    async def async_target(tag, transport):
        async_partial_calls.append(transport)

    sync_methods = HandlerMethods()
    async_methods = HandlerMethods()
    hashable = LegacySyncCallable()
    unhashable = UnhashableLegacySyncCallable()
    return {
        "sync bound method": (sync_methods.legacy_sync, sync_methods.legacy_calls),
        "async bound method": (async_methods.legacy_async, async_methods.legacy_calls),
        "hashable callable object": (hashable, hashable.calls),
        "unhashable callable object": (unhashable, unhashable.calls),
        "sync partial": (functools.partial(sync_target, "tag"), sync_partial_calls),
        "async partial": (functools.partial(async_target, "tag"), async_partial_calls),
    }


def new_handler_cases():
    sync_fn_calls = []

    def sync_fn(transport, client):
        sync_fn_calls.append((transport, client))

    async_fn_calls = []

    async def async_fn(transport, client):
        async_fn_calls.append((transport, client))

    sync_partial_calls = []

    def sync_target(tag, transport, client):
        sync_partial_calls.append((transport, client))

    async_partial_calls = []

    async def async_target(tag, transport, client):
        async_partial_calls.append((transport, client))

    sync_methods = HandlerMethods()
    async_methods = HandlerMethods()
    hashable = NewSyncCallable()
    unhashable = UnhashableNewSyncCallable()
    return {
        "sync function": (sync_fn, sync_fn_calls),
        "async function": (async_fn, async_fn_calls),
        "sync bound method": (sync_methods.new_sync, sync_methods.new_calls),
        "async bound method": (async_methods.new_async, async_methods.new_calls),
        "hashable callable object": (hashable, hashable.calls),
        "unhashable callable object": (unhashable, unhashable.calls),
        "sync partial": (functools.partial(sync_target, "tag"), sync_partial_calls),
        "async partial": (functools.partial(async_target, "tag"), async_partial_calls),
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("case", list(legacy_handler_cases()))
async def test_legacy_arity_variants_fire_with_the_transport_alone(fake, case):
    transport = client_transport()
    handler, calls = legacy_handler_cases()[case]
    for event_name in CLIENT_EVENTS:
        add_legacy(transport, event_name, handler)

    await fire_client_events(fake, transport)

    assert calls == [transport, transport]


@pytest.mark.asyncio
@pytest.mark.parametrize("case", list(new_handler_cases()))
async def test_new_arity_variants_receive_the_client(fake, case):
    transport = client_transport()
    handler, calls = new_handler_cases()[case]
    with warnings.catch_warnings(record=True) as caught:
        for event_name in CLIENT_EVENTS:
            transport.add_event_handler(event_name, handler)
    assert not [w for w in caught if issubclass(w.category, DeprecationWarning)]

    await fire_client_events(fake, transport)

    assert calls == [(transport, CLIENT), (transport, CLIENT)]


@pytest.mark.asyncio
async def test_an_opaque_builtin_handler_gets_the_legacy_call(fake):
    """A handler whose signature can't be inspected keeps the legacy call."""
    transport = client_transport()
    appended = deque()
    added = set()
    add_legacy(transport, "on_client_connected", appended.append)
    add_legacy(transport, "on_client_disconnected", added.add)

    await fire_client_events(fake, transport)

    assert list(appended) == [transport]
    assert added == {transport}


@pytest.mark.asyncio
async def test_an_explicit_wrapper_delivers_the_client_to_an_opaque_callable(fake):
    transport = client_transport()
    calls = deque()

    def wrapper(transport, client):
        calls.append((transport, client))

    for event_name in CLIENT_EVENTS:
        transport.add_event_handler(event_name, wrapper)

    await fire_client_events(fake, transport)

    assert list(calls) == [(transport, CLIENT), (transport, CLIENT)]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "case",
    [
        "legacy function",
        "two-argument function",
        "unhashable legacy object",
        "legacy bound method",
        "two-argument bound method",
    ],
)
async def test_a_handler_is_removed_by_the_callback_that_added_it(fake, case):
    transport = client_transport()
    calls = []

    async def legacy(transport):
        calls.append(transport)

    async def new(transport, client):
        calls.append(transport)

    methods = HandlerMethods()
    unhashable = UnhashableLegacySyncCallable()
    # A bound method is a new object on every attribute read, so it is
    # removed by an equal one.
    added, removed, is_legacy = {
        "legacy function": (legacy, legacy, True),
        "two-argument function": (new, new, False),
        "unhashable legacy object": (unhashable, unhashable, True),
        "legacy bound method": (methods.legacy_sync, methods.legacy_sync, True),
        "two-argument bound method": (methods.new_sync, methods.new_sync, False),
    }[case]
    for event_name in CLIENT_EVENTS:
        if is_legacy:
            add_legacy(transport, event_name, added)
        else:
            transport.add_event_handler(event_name, added)
        transport.remove_event_handler(event_name, removed)

    await fire_client_events(fake, transport)

    assert calls == unhashable.calls == methods.legacy_calls == methods.new_calls == []


@pytest.mark.asyncio
async def test_a_legacy_handler_that_removes_itself_fires_once(fake):
    transport = client_transport()
    seen = []

    async def handler(transport):
        transport.remove_event_handler("on_client_connected", handler)
        seen.append(transport)

    add_legacy(transport, "on_client_connected", handler)

    await fire_client_events(fake, transport)

    assert seen == [transport]


@pytest.mark.asyncio
async def test_repeated_registration_and_removal_leaves_one_registration(fake):
    transport = client_transport()
    seen = []

    async def handler(transport):
        seen.append(transport)

    with pytest.warns(DeprecationWarning):
        for event_name in CLIENT_EVENTS:
            for _ in range(3):
                transport.add_event_handler(event_name, handler)
                transport.remove_event_handler(event_name, handler)
            transport.add_event_handler(event_name, handler)

    await fire_client_events(fake, transport)

    assert seen == [transport, transport]


@pytest.mark.asyncio
@pytest.mark.parametrize("removals, calls", [(1, 1), (2, 0)])
async def test_duplicate_legacy_registrations_are_removed_one_at_a_time(fake, removals, calls):
    transport = client_transport()
    seen = []

    async def handler(transport):
        seen.append(transport)

    with pytest.warns(DeprecationWarning):
        transport.add_event_handler("on_client_connected", handler)
        transport.add_event_handler("on_client_connected", handler)
    for _ in range(removals):
        transport.remove_event_handler("on_client_connected", handler)

    await fire_client_events(fake, transport)

    assert len(seen) == calls


@pytest.mark.asyncio
async def test_removing_an_unrelated_or_unknown_handler_is_a_no_op(fake):
    transport = client_transport()
    seen = []

    async def handler(transport, client):
        seen.append(client)

    transport.add_event_handler("on_client_connected", handler)
    transport.remove_event_handler("on_connected", UnhashableLegacySyncCallable())
    transport.remove_event_handler("on_unknown_event", UnhashableLegacySyncCallable())
    for event_name in CLIENT_EVENTS:
        transport.remove_event_handler(event_name, UnhashableLegacySyncCallable())
        transport.remove_event_handler(event_name, lambda t: None)

    await fire_client_events(fake, transport)

    assert seen == [CLIENT]


def test_an_unknown_event_isnt_registered(fake):
    transport = client_transport()
    with patch("pipecat.utils.base_object.logger") as log:
        transport.add_event_handler("on_unknown_event", UnhashableLegacySyncCallable())
    log.warning.assert_called_once()
    assert "on_unknown_event" in log.warning.call_args.args[0]


@pytest.mark.asyncio
async def test_removing_one_of_equal_callables_removes_the_first_registration(fake):
    transport = client_transport()
    calls = []
    first = EqualTaggedCallable(calls, "first")
    second = EqualTaggedCallable(calls, "second")
    add_legacy(transport, "on_client_connected", first)
    with pytest.warns(DeprecationWarning):
        transport.add_event_handler("on_client_connected", second)
    transport.remove_event_handler("on_client_connected", second)

    await fire_client_events(fake, transport)

    assert calls == ["second"]


@pytest.mark.asyncio
async def test_removing_a_handler_registered_twice_keeps_the_later_one_in_order(fake):
    transport = client_transport()
    calls = []

    def handler_a(transport):
        calls.append("a")

    def handler_b(transport):
        calls.append("b")

    with pytest.warns(DeprecationWarning):
        for handler in (handler_a, handler_b, handler_a):
            transport.add_event_handler("on_client_connected", handler)
    transport.remove_event_handler("on_client_connected", handler_a)

    await fire_client_events(fake, transport)

    assert calls == ["b", "a"]


@pytest.mark.asyncio
async def test_removing_another_handler_during_dispatch_spares_the_current_round(fake):
    transport = client_transport()
    calls = []

    def handler_b(transport):
        calls.append("b")

    def handler_a(transport):
        calls.append("a")
        transport.remove_event_handler("on_client_connected", handler_b)

    with pytest.warns(DeprecationWarning):
        transport.add_event_handler("on_client_connected", handler_a)
        transport.add_event_handler("on_client_connected", handler_b)

    await fire_client_events(fake, transport)

    assert calls == ["a", "b"]


@pytest.mark.asyncio
async def test_removing_one_events_registration_leaves_the_other(fake):
    transport = client_transport()
    calls = []

    def handler(transport):
        calls.append(transport)

    for event_name in CLIENT_EVENTS:
        add_legacy(transport, event_name, handler)
    transport.remove_event_handler("on_client_connected", handler)

    await fire_client_events(fake, transport)

    assert calls == [transport]


@pytest.mark.asyncio
async def test_a_handlers_own_type_error_invokes_it_once(fake):
    """The adapter calls a legacy handler with the transport alone, and
    doesn't retry it on a ``TypeError`` of its own."""
    transport = client_transport()
    calls = []

    def handler(transport):
        calls.append(transport)
        raise TypeError("boom")

    for event_name in CLIENT_EVENTS:
        add_legacy(transport, event_name, handler)

    await fire_client_events(fake, transport)

    assert calls == [transport, transport]


# ----------------------------------------------------------------------
# Sessions: a peer leaving or a failure
# ----------------------------------------------------------------------

STREAM = moq.ErrorScope.STREAM
SESSION = moq.ErrorScope.SESSION


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error, gone",
    [
        # The peer hanging up resets its tracks with a remote code.
        (moq.Error.Audio("moq: remote error: code=4"), True),
        (protocol_error(SESSION, 0, moq.ProtocolKind.CANCEL, "webtransport error: closed"), True),
        # A peer vanishing mid-call drops its producer without finishing.
        (moq.Error.JsonTrack("dropped"), True),
        (moq.Error.Audio("moq: dropped"), True),
        (moq.Error.Cancelled(), True),
        (moq.Error.Closed(), True),
        # A graceful close with code 0, "no error" by moq-net convention.
        (moq.Error.Audio("moq: no error"), True),
        # A relay cancels a subscription when the peer's session ends.
        (RELAY_CANCEL, True),
        (moq.Error.Audio("cancelled"), True),
        (moq.Error.Audio("moq: cancelled"), True),
        # Only the whole reason counts.
        (moq.Error.Mux("json: expected value at line 1 column 1"), False),
        (moq.Error.Audio("moq: request cancelled early"), False),
        (moq.Error.JsonTrack("cancelled by application: bad record"), False),
        (RuntimeError("remote error: code=4"), False),
        # A 0.14 peer's reset reads as an unknown code under 0.15's tables;
        # NotFound and Unroutable count alongside the normal closes.
        *[(moq.Error.Audio(f"moq: unknown code={code}"), True) for code in (13, 24, 25, 30)],
        (moq.Error.Audio("moq: unknown code=50"), False),
        (protocol_error(STREAM, 30, moq.ProtocolKind.UNKNOWN), True),
    ],
)
async def test_which_errors_end_the_peers_tracks_as_the_peer_leaving(fake, error, gone):
    """Anything else is a transport failure, reported through ``on_error``."""
    peer = fake.peer(records=[record("client-ready", 0)], end=DONE, transcript_end=error)
    call = served(fake, peer)

    async with call.running():
        await call.until_event("on_disconnected")

    assert call.count("on_client_disconnected") == 1
    assert errors_of(call) == ([] if gone else [error])


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error, normal",
    [
        (moq.Error.Audio("webtransport error: closed"), True),
        (moq.Error.Audio("moq: remote error: code=24"), True),
        (moq.Error.Audio("moq: cancelled"), True),
        (moq.Error.Audio("moq: no error"), True),
        *[(moq.Error.Audio(f"moq: remote error: code={code}"), True) for code in (0, 25)],
        # Decode, Lagged, and an application code that starts with "24".
        *[(moq.Error.Audio(f"moq: remote error: code={code}"), False) for code in (5, 26, 240)],
        (RuntimeError("moq: remote error: code=24"), False),
        *[(moq.Error.Audio(f"moq: unknown code={code}"), True) for code in (24, 25)],
        *[(moq.Error.Audio(f"moq: unknown code={code}"), False) for code in (5, 26, 240)],
        # 0.15's stream table reads 0.14's Cancel as Internal and has no entry
        # for Dropped or Closed; the wire code still says hangup.
        (protocol_error(STREAM, 0, moq.ProtocolKind.INTERNAL), True),
        (protocol_error(STREAM, 24, moq.ProtocolKind.UNKNOWN), True),
        (protocol_error(STREAM, 25, moq.ProtocolKind.UNKNOWN), True),
        (protocol_error(STREAM, 50, moq.ProtocolKind.UNKNOWN), False),
    ],
)
async def test_which_errors_closing_the_server_are_a_normal_close(fake, error, normal):
    """A hangup is the expected end of a session, not a failure to report."""
    fake.serve_error = error
    call = served(fake)

    async with call.running():
        await call.until_event("on_disconnected")

    assert errors_of(call) == ([] if normal else [error])


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error, category",
    [
        (moq.Error.Unauthorized(), ErrorCategory.AUTHENTICATION),
        (moq.Error.Forbidden(), ErrorCategory.AUTHORIZATION),
        (UNAUTHORIZED_CLOSE, ErrorCategory.AUTHENTICATION),
        # A 0.14 relay's Unauthorized close, which 0.15's session table reads
        # as KEY_VALUE_FORMATTING.
        (
            protocol_error(SESSION, 6, moq.ProtocolKind.KEY_VALUE_FORMATTING, "kv"),
            ErrorCategory.AUTHENTICATION,
        ),
        (protocol_error(SESSION, 3, moq.ProtocolKind.PROTOCOL_VIOLATION), None),
        (protocol_error(SESSION, 0, moq.ProtocolKind.CANCEL), None),
        (protocol_error(SESSION, 9, moq.ProtocolKind.SESSION_CLOSED), None),
        # Stream code 6 is unregistered in 0.15's table.
        (protocol_error(STREAM, 6, moq.ProtocolKind.UNKNOWN), None),
        (ConnectionError("unauthorized"), None),
    ],
)
async def test_a_refused_token_is_never_redialed(fake, error, category):
    """The same token would be refused again; anything else is redialed."""
    call = dialing(fake, error)

    async with call.running():
        if category:
            await call.until_event("on_error")
            await fake.clock.run_for(10)
        else:
            await call.until(lambda: len(fake.dials) == 2, "a redial")

    if category:
        assert len(fake.dials) == 1
        (frame,) = call.errors()
        assert frame.category is category
        assert frame.exception is error
    else:
        assert not call.errors()


@pytest.mark.asyncio
async def test_a_refused_dial_reaches_the_pipeline(fake):
    """The error fires ``on_error`` and is pushed from the input transport;
    no session was ever up, and no peer was ever seen."""
    call = dialing(fake, moq.Error.Forbidden())

    async with call.running():
        await call.until_event("on_disconnected")

    (frame,) = call.errors()
    assert frame.processor is call.transport.input()
    assert isinstance(frame.exception, moq.Error.Forbidden)
    assert frame.category is ErrorCategory.AUTHORIZATION
    assert call.recorded("on_error") == [(frame.error, frame.exception)]
    assert call.count("on_connected") == call.count("on_client_disconnected") == 0
    assert call.count("on_disconnected") == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("close", [None, UNAUTHORIZED_CLOSE])
async def test_a_refused_token_mid_call_ends_it(fake, close):
    """The token expired: the relay closes the session as unauthorized, or
    closes it and refuses the redial. The peer is reported gone, then the
    refusal."""
    first = fake.session(peers=[joining(fake)])
    refusal = moq.Error.Unauthorized()
    call = dialing(fake, first, refusal)

    async with call.running():
        await call.until_event("on_client_connected")
        first.drop(close)
        await call.until_event("on_error")
        await fake.clock.run_for(10)

    assert len(fake.dials) == (1 if close else 2)
    (frame,) = call.errors()
    assert frame.exception is (close or refusal)
    assert frame.category is ErrorCategory.AUTHENTICATION
    events = [name for name, *_ in call.events if name != "on_track_subscribed"]
    assert events.index("on_client_disconnected") < events.index("on_error")
    assert call.count("on_connected") == call.count("on_disconnected") == 1
    assert call.count("on_client_disconnected") == 1


# ----------------------------------------------------------------------
# Sessions: the client-mode redial
# ----------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_dropped_session_is_redialed_and_the_peer_survives_it(fake):
    """Each relay session connects and disconnects on its own, but the peer
    joined once and left once. Its transcript, replayed in full on the new
    session, is delivered once."""
    first = fake.session(peers=[joining(fake)])
    second = fake.session(
        peers=[fake.peer(records=[record("client-ready", 0), record("b", 1), goodbye(2)], end=DONE)]
    )
    call = dialing(fake, first, second)

    async with call.running():
        await call.until_event("on_client_connected")
        first.drop()
        await call.until_event("on_disconnected", 2)

    assert [client.url for client in fake.clients] == [URL, URL]
    assert call.count("on_connected") == 2
    assert call.count("on_client_connected") == call.count("on_client_disconnected") == 1
    assert not errors_of(call)
    assert call.messages() == [record("client-ready"), record("b")]


@pytest.mark.asyncio
async def test_the_redial_backs_off_up_to_a_cap(fake):
    """A dial is one QUIC handshake, so the delay doubles from half a second
    to a cap of two, which is what the caller waits once the relay is back."""
    first = fake.session(peers=[joining(fake)])
    call = dialing(fake, first, connection_timeout=10)
    fake.on_dial = lambda: ConnectionError("refused")

    async with call.running():
        await call.until_event("on_client_connected")
        dropped = fake.clock.now
        first.drop()
        await call.until_event("on_error")

    times = [dropped, *fake.dials[1:]]
    gaps = [later - earlier for earlier, later in zip(times, times[1:])]
    assert gaps[:5] == pytest.approx([0.5, 1.0, 2.0, 2.0, 2.0])


@pytest.mark.asyncio
async def test_a_session_whose_inbound_traffic_stalls_is_redialed(fake):
    """A dead network path freezes the inbound byte counter long before QUIC's
    idle timeout reports the session closed; 15 s of it forces the redial."""
    first = fake.session(peers=[joining(fake)], traffic="frozen")
    call = dialing(fake, first, fake.session(peers=[leaving(fake)]))

    async with call.running():
        await call.until_event("on_disconnected", 2)

    assert call.count("on_connected") == 2
    assert fake.dials[1] - fake.dials[0] == pytest.approx(15 + 0.5)


@pytest.mark.asyncio
@pytest.mark.parametrize("traffic", ["flowing", None])
async def test_a_session_with_traffic_or_without_counters_is_not_redialed(fake, traffic):
    """Keepalive traffic keeps a healthy session's counter moving. The
    WebSocket fallback reports no counters, which leaves ``closed()`` as the
    only sign of a drop."""
    peer = joining(fake)
    call = dialing(fake, fake.session(peers=[peer], traffic=traffic))

    async with call.running():
        await call.until_event("on_client_connected")
        await fake.clock.run_for(60)
        peer.hang_up()
        await call.until_event("on_disconnected")

    assert len(fake.dials) == 1
    assert call.count("on_connected") == 1


@pytest.mark.asyncio
async def test_the_token_stays_out_of_the_logs(fake):
    """The relay token rides in the URL's query string."""
    first = fake.session(peers=[joining(fake)])
    with patch("pipecat.transports.moq.transport.logger") as log:
        call = dialing(fake, first, fake.session(peers=[leaving(fake)]))
        async with call.running():
            await call.until_event("on_client_connected")
            first.drop()
            await call.until_event("on_disconnected", 2)

    logged = [str(c.args[0]) for method in log.method_calls for c in [method] if c.args]
    assert any("https://relay.example.com/" in line for line in logged)
    assert not any("tok.en" in line for line in logged)


@pytest.mark.asyncio
async def test_the_url_is_dialed_unchanged_on_every_attempt(fake):
    call = dialing(
        fake,
        ConnectionError("refused"),
        ConnectionError("refused"),
        fake.session(peers=[leaving(fake)]),
    )

    async with call.running():
        await call.until_event("on_client_disconnected")

    assert [client.url for client in fake.clients] == [URL] * 3


@pytest.mark.asyncio
@pytest.mark.parametrize("redial", ["refused", "closes at once"])
async def test_the_window_bounds_the_redials(fake, redial):
    """``connection_timeout`` counts from the loss, and a relay that accepts
    every dial and closes the session at once doesn't restart it. When it
    runs out, the peer is reported gone and the transport unusable."""
    first = fake.session(peers=[joining(fake)])
    call = dialing(fake, first, connection_timeout=5)
    if redial == "refused":
        fake.on_dial = lambda: ConnectionError("refused")
    else:
        fake.on_dial = lambda: fake.session(closed=True)

    async with call.running():
        await call.until_event("on_client_connected")
        dropped = fake.clock.now
        first.drop()
        await call.until_event("on_error")

    assert 2 < len(fake.dials) < 20
    (frame,) = call.errors()
    assert isinstance(frame.exception, ConnectionError)
    if redial == "refused":
        assert isinstance(frame.exception.__cause__, ConnectionError)
    assert frame.category is ErrorCategory.CONNECTIVITY
    assert not frame.processor.is_usable
    assert call.time_of("on_error") == pytest.approx(dropped + 5)
    assert call.count("on_client_disconnected") == 1
    if redial == "refused":
        assert call.count("on_disconnected") == 1


@pytest.mark.asyncio
async def test_a_redial_that_succeeds_does_not_restart_the_count(fake):
    """Only the peer coming back stops it, so a relay that is back while the
    peer isn't waits out what was left of it."""
    first = fake.session(peers=[joining(fake)])
    refused = [ConnectionError("refused")] * 3
    call = dialing(fake, first, *refused, fake.session(), connection_timeout=30)

    async with call.running():
        await call.until_event("on_client_connected")
        dropped = fake.clock.now
        first.drop()
        await call.until_event("on_client_disconnected")

    assert len(fake.dials) == 5
    assert call.time_of("on_client_disconnected") == pytest.approx(dropped + 30, abs=1)
    assert not errors_of(call)


@pytest.mark.asyncio
async def test_the_peer_coming_back_stops_the_count(fake):
    """Data from the peer ends the outage: the backoff starts over, and the
    next outage gets a full ``connection_timeout``."""
    first = fake.session(peers=[joining(fake)])
    third = fake.session(peers=[fake.peer(records=[record("client-ready", 0)])])
    call = dialing(fake, first, ConnectionError("refused"), third, connection_timeout=10)
    fake.on_dial = lambda: ConnectionError("refused")

    async with call.running():
        await call.until_event("on_client_connected")
        first.drop()
        await call.until(lambda: len(fake.dials) == 3, "the peer back")
        await fake.clock.run_for(20)
        dropped = fake.clock.now
        third.drop()
        await call.until_event("on_error")

    assert fake.dials[3] == pytest.approx(dropped + 0.5)
    assert call.time_of("on_error") == pytest.approx(dropped + 10)


@pytest.mark.asyncio
async def test_a_redial_presents_a_fresh_publisher_and_replays_the_log(fake):
    """A relay holding a dead route for the old publisher never serves a
    re-announce under it, so every redial publishes from a new origin, with
    the transcript replayed and the audio track reopened."""
    first = fake.session(peers=[joining(fake)])
    call = dialing(fake, first, fake.session(peers=[leaving(fake)]))

    async with call.running():
        await call.until_event("on_client_connected")
        await call.send(
            OutputTransportMessageUrgentFrame(message={"type": "a"}),
            OutputTransportMessageUrgentFrame(message={"type": "b"}),
        )
        first.drop()
        await call.until_event("on_disconnected", 2)

    old_origin, new_origin = (client.kwargs["publish"] for client in fake.clients)
    assert new_origin is not old_origin
    (old,) = old_origin.broadcasts
    (new,) = new_origin.broadcasts
    assert old.events[-1] == "finish"
    assert old.transcript.finished and old.audio.finished
    assert new.path == old.path
    assert new.events[:3] == ["publish_json_stream", "encode_audio", "announce"]
    assert new.audio.encoder_input.sample_rate == old.audio.encoder_input.sample_rate
    assert new.transcript.records[:2] == old.transcript.records[:2]
    assert [r["seq"] for r in new.transcript.records[:2]] == [0, 1]
    assert [r["type"] for r in new.transcript.records[:2]] == ["a", "b"]


@pytest.mark.asyncio
async def test_records_published_during_a_replay_keep_their_order(fake):
    """A long log's replay yields to the event loop; a record published
    meanwhile lands after the records before it, once."""
    first = fake.session(peers=[joining(fake)])
    call = dialing(fake, first, fake.session(peers=[leaving(fake)]))

    async with call.running():
        await call.until_event("on_client_connected")
        await call.send(
            *[OutputTransportMessageUrgentFrame(message={"type": f"r{i}"}) for i in range(1001)]
        )
        gate = fake.clock.hold(0)
        first.drop()
        await call.until(lambda: gate.held, "the replay to yield")
        await call.send(OutputTransportMessageUrgentFrame(message={"type": "late"}))
        gate.release()
        await call.until_event("on_disconnected", 2)

    records = fake.clients[1].kwargs["publish"].broadcasts[0].transcript.records
    *published, marker = records
    assert [r["seq"] for r in records] == list(range(len(records)))
    assert [r["type"] for r in published] == [f"r{i}" for i in range(1001)] + ["late"]
    assert (marker["label"], marker["type"]) == ("moq-transport", "session-ending")


@pytest.mark.asyncio
async def test_a_peer_that_leaves_ends_the_loop_without_redialing(fake):
    call = dialing(fake, fake.session(peers=[leaving(fake)]))

    async with call.running():
        await call.until_event("on_disconnected")
        await fake.clock.run_for(10)

    assert len(fake.dials) == 1
    assert call.count("on_connected") == call.count("on_client_disconnected") == 1
    assert not errors_of(call)


# ----------------------------------------------------------------------
# Sessions: the peer's tracks
# ----------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("comes_back", [True, False])
async def test_peer_tracks_ending_twice_without_goodbye_drop_the_session(fake, comes_back):
    """A failing relay between the peers ends the peer's tracks the way a
    hangup does. Without the marker the transport subscribes once more on the
    session, then redials; the peer either reappears or is reported gone."""
    first, retry = (fake.peer(records=[record("client-ready", 0)], end=DONE) for _ in range(2))
    second = fake.session(peers=[leaving(fake)] if comes_back else [])
    call = dialing(fake, fake.session(peers=[first, retry]), second, connection_timeout=10)

    async with call.running():
        await call.until_event("on_client_disconnected")
        await call.until_event("on_disconnected", 2)

    assert retry.subscriptions
    assert len(fake.dials) == 2
    assert call.count("on_connected") == 2
    assert call.count("on_client_connected") == call.count("on_client_disconnected") == 1
    assert not errors_of(call)


@pytest.mark.asyncio
async def test_a_peer_that_redialed_carries_on_after_one_more_subscription(fake):
    """The peer's tracks end once (its own redial), then it says goodbye."""
    first = fake.peer(records=[record("client-ready", 0)], end=DONE)
    retry = fake.peer(records=[record("client-ready", 0), record("b", 1), goodbye(2)], end=DONE)
    call = dialing(fake, fake.session(peers=[first, retry]))

    async with call.running():
        await call.until_event("on_disconnected")

    assert len(fake.dials) == 1
    assert call.count("on_client_disconnected") == 1
    assert call.messages() == [record("client-ready"), record("b")]


@pytest.mark.asyncio
async def test_goodbye_ends_without_another_subscription(fake):
    """The marker is read off the transcript and never reaches the pipeline."""
    after = fake.peer()
    call = dialing(fake, fake.session(peers=[leaving(fake), after]))

    async with call.running():
        await call.until_event("on_disconnected")

    assert after.subscriptions == []
    assert call.messages() == [record("client-ready")]


@pytest.mark.asyncio
async def test_a_peer_that_does_not_reappear_is_gone_without_a_redial(fake):
    """After a hangup without the marker the broadcast never comes back;
    waiting ``connection_timeout`` on the session settles it."""
    peer = fake.peer(records=[record("client-ready", 0)], end=DONE)
    call = dialing(fake, fake.session(peers=[peer]), connection_timeout=10)

    async with call.running():
        await call.until_event("on_client_disconnected")
        left = call.time_of("on_client_connected")

    assert len(fake.dials) == 1
    # The session gets its close grace once the peer is given up on.
    assert call.time_of("on_client_disconnected") == pytest.approx(left + 10 + 0.5)


@pytest.mark.asyncio
async def test_a_silent_subscription_is_given_up_on(fake):
    """A relay keeps announcing a path whose route died and serves nothing on
    it. A subscription that delivers nothing within 5 s is cancelled and the
    session dropped for a fresh one."""
    first = fake.peer(records=[record("client-ready", 0)], end=DONE)
    quiet = silent(fake)
    call = dialing(fake, fake.session(peers=[first, quiet]), fake.session(peers=[leaving(fake)]))

    async with call.running():
        await call.until_event("on_disconnected", 2)

    assert quiet.cancelled
    # The watchdog, the session's close grace, then the first backoff.
    assert fake.dials[1] - fake.dials[0] == pytest.approx(5 + 0.5 + 0.5)
    assert not errors_of(call)


@pytest.mark.asyncio
@pytest.mark.parametrize("failed_dials", [0, 2])
async def test_the_subscription_a_peer_joins_on_has_no_watchdog(fake, failed_dials):
    """A client may hold its first message until it is ready to hear the bot,
    even when dials failed before it ever joined."""
    quiet = silent(fake)
    call = dialing(fake, *[ConnectionError("refused")] * failed_dials, fake.session(peers=[quiet]))

    async with call.running():
        await call.until_event("on_client_connected")
        await fake.clock.run_for(30)
        assert not quiet.cancelled

    assert len(fake.dials) == failed_dials + 1


@pytest.mark.asyncio
async def test_a_redialed_session_watches_a_peer_seen_before(fake):
    first = fake.session(peers=[joining(fake)])
    quiet = silent(fake)
    call = dialing(fake, first, fake.session(peers=[quiet]), fake.session(peers=[leaving(fake)]))

    async with call.running():
        await call.until_event("on_client_connected")
        first.drop()
        await call.until_event("on_disconnected", 3)

    assert quiet.cancelled
    assert len(fake.dials) == 3


@pytest.mark.asyncio
async def test_an_announcement_alone_does_not_end_an_outage(fake):
    """A relay keeps announcing a path whose route died, so only the peer's
    data ends the outage; sessions that announce a silent peer keep the
    window running."""
    first = fake.session(peers=[joining(fake)])
    call = dialing(fake, first, connection_timeout=10)
    fake.on_dial = lambda: fake.session(peers=[silent(fake)])

    async with call.running():
        await call.until_event("on_client_connected")
        dropped = fake.clock.now
        first.drop()
        await call.until_event("on_error")

    (frame,) = call.errors()
    assert frame.category is ErrorCategory.CONNECTIVITY
    assert dropped + 10 <= call.time_of("on_error") < dropped + 20


@pytest.mark.asyncio
async def test_a_join_stops_the_count_from_failed_dials(fake):
    """Dials that failed before the peer joined started the count; the join
    stops it, so a later outage gets a full window."""
    quiet = silent(fake)
    third = fake.session(peers=[quiet])
    refused = ConnectionError("refused")
    call = dialing(fake, refused, refused, third, connection_timeout=10)

    async with call.running():
        await call.until_event("on_client_connected")
        fake.on_dial = lambda: ConnectionError("refused")
        await fake.clock.run_for(20)
        dropped = fake.clock.now
        third.drop()
        await call.until_event("on_error")

    assert len(fake.dials) > 3
    assert call.time_of("on_error") == pytest.approx(dropped + 10)


@pytest.mark.asyncio
async def test_a_pump_fault_on_a_live_session_ends_the_transport(fake):
    """A fault that isn't a subscribe stream error (a decode fault, say)
    would be met again on every dial, so it's reported, once the session has
    had half a second to report closing instead."""
    boom = RuntimeError("decode failed")
    peer = fake.peer(records=[record("client-ready", 0), boom], end=DONE)
    call = dialing(fake, fake.session(peers=[peer]))

    async with call.running():
        await call.until_event("on_error")
        await fake.clock.run_for(10)

    assert len(fake.dials) == 1
    assert errors_of(call) == [boom]
    assert call.count("on_client_disconnected") == 1
    assert call.time_of("on_error") - call.time_of("on_client_connected") == pytest.approx(0.5)
    (frame,) = call.errors()
    assert frame.processor.is_usable


@pytest.mark.asyncio
async def test_a_consumer_failure_as_the_session_closes_is_redialed(fake):
    """A dropped connection fails the subscriptions a beat before the session
    reports closed; that is an outage, not a consumer failure."""
    peer = joining(fake)
    first = fake.session(peers=[peer])
    call = dialing(fake, first, fake.session(peers=[leaving(fake)]))

    async with call.running():
        await call.until_event("on_client_connected")
        peer.leave(RuntimeError("connection lost"))
        first.drop()
        await call.until_event("on_disconnected", 2)

    assert len(fake.dials) == 2
    assert not errors_of(call)


@pytest.mark.asyncio
async def test_a_subscribe_failure_on_a_live_session_is_redialed(fake):
    """A peer that dropped uncleanly leaves a group range the relay can't
    serve: the subscription errors while the session is fine. Only a fresh
    session clears it, and the peer carries on there."""
    failing = fake.peer(records=[record("client-ready", 0)], end=DONE, audio_end=INTERNAL_ERROR)
    call = dialing(fake, fake.session(peers=[failing]), fake.session(peers=[leaving(fake)]))

    async with call.running():
        await call.until_event("on_disconnected", 2)

    assert len(fake.dials) == 2
    assert call.count("on_connected") == 2
    assert call.count("on_client_connected") == call.count("on_client_disconnected") == 1
    assert not errors_of(call)


@pytest.mark.asyncio
async def test_a_subscribe_failure_that_never_clears_ends_the_window(fake):
    call = dialing(fake, connection_timeout=5)
    fake.on_dial = lambda: fake.session(peers=[fake.peer(end=DONE, audio_end=INTERNAL_ERROR)])

    async with call.running():
        await call.until_event("on_error")

    assert len(fake.dials) > 1
    (frame,) = call.errors()
    assert isinstance(frame.exception, ConnectionError)
    assert frame.exception.__cause__ is INTERNAL_ERROR
    assert frame.category is ErrorCategory.CONNECTIVITY
    assert not frame.processor.is_usable
    assert call.count("on_client_disconnected") == 1


@pytest.mark.asyncio
async def test_cancelling_a_watched_subscription_leaves_no_task_behind(fake):
    """The session closing mid-watch cancels the peer's pumps and the watchdog."""
    first = fake.session(peers=[joining(fake)])
    second = fake.session(peers=[silent(fake)])
    call = dialing(fake, first, second)

    def peer_tasks() -> list[str]:
        names = [task.get_name() for task in call.task_manager.current_tasks()]
        return [name for name in names if "moq_peer" in name]

    async with call.running():
        await call.until_event("on_client_connected")
        first.drop()
        await call.until(lambda: len(fake.dials) == 2 and len(peer_tasks()) == 2, "the watch")
        second.drop()
        await call.until(lambda: len(fake.dials) == 3, "the third dial")
        assert peer_tasks() == []


@pytest.mark.asyncio
async def test_serve_mode_takes_the_tracks_ending_at_face_value(fake):
    after = fake.peer()
    call = served(fake, fake.peer(records=[record("client-ready", 0)], end=DONE), after)

    async with call.running():
        await call.until_event("on_disconnected")

    assert call.count("on_client_disconnected") == 1
    assert after.subscriptions == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "refused, delivered",
    [
        ({"catalog_error": NOT_FOUND}, ["messages"]),
        ({"audio_error": NOT_FOUND}, ["messages"]),
        ({"transcript_error": NOT_FOUND}, ["audio"]),
    ],
)
async def test_a_refused_subscription_ends_that_track_as_the_peer_leaving(fake, refused, delivered):
    """A relay still announcing a path whose route died refuses the
    subscription itself. That ends the track, not the transport."""
    peer = fake.peer(records=[record("client-ready", 0)], audio=[pcm(1, 2)], end=DONE, **refused)
    call = served(fake, peer)

    async with call.running():
        await call.until_event("on_disconnected")

    assert not errors_of(call)
    assert bool(call.messages()) == ("messages" in delivered)
    assert bool(call.audio_in()) == ("audio" in delivered)
    if "audio_error" in refused:
        assert "mic" in peer.subscriptions
    if "catalog_error" in refused:
        assert "mic" not in peer.subscriptions


@pytest.mark.asyncio
async def test_any_other_subscribe_error_is_a_failure(fake):
    boom = protocol_error(STREAM, 50, moq.ProtocolKind.UNKNOWN, "boom")
    call = served(fake, fake.peer(end=DONE, catalog_error=boom))

    async with call.running():
        await call.until_event("on_disconnected")

    assert errors_of(call) == [boom]


@pytest.mark.asyncio
async def test_refused_subscriptions_drop_a_redialed_session_for_a_fresh_one(fake):
    """For a peer seen before, nothing served means the session is dropped
    for a redial rather than the transport failing."""
    first = fake.session(peers=[joining(fake)])
    refusing = fake.peer(catalog_error=NOT_FOUND, transcript_error=NOT_FOUND)
    call = dialing(fake, first, fake.session(peers=[refusing]), fake.session(peers=[leaving(fake)]))

    async with call.running():
        await call.until_event("on_client_connected")
        first.drop()
        await call.until_event("on_disconnected", 3)

    assert refusing.subscriptions.count("transcript.json.z") == 1
    assert len(fake.dials) == 3
    assert not errors_of(call)


@pytest.mark.asyncio
async def test_cancelled_audio_ends_the_audio_track(fake):
    """A relay cancels a live subscription when the peer's session ends."""
    peer = fake.peer(audio=[pcm(1, 2), moq.Error.Audio("moq: cancelled")], end=DONE)
    call = served(fake, peer)

    async with call.running():
        await call.until_event("on_disconnected")

    assert len(call.audio_in()) == 1
    assert not errors_of(call)


@pytest.mark.asyncio
async def test_the_peer_is_followed_to_its_fresh_broadcast(fake):
    """A reconnecting peer replaces its broadcast: the first one's tracks are
    cancelled mid-call, and the transport subscribes to the fresh one and
    carries on until the peer says goodbye."""
    first = fake.peer(
        records=[record("client-ready", 0, "e1")],
        audio=[pcm(1, 2)],
        audio_end=moq.Error.Audio("moq: cancelled"),
        transcript_end=RELAY_CANCEL,
    )
    fresh = fake.peer(
        catalogs=[], records=[record("client-message", 0, "e2"), goodbye(1, "e2")], end=DONE
    )
    call = dialing(fake, fake.session(peers=[first, fresh]))

    async with call.running():
        await call.until_event("on_disconnected")

    assert fresh.subscriptions.count("transcript.json.z") == 1
    assert len(call.audio_in()) == 1
    assert call.messages() == [record("client-ready"), record("client-message")]
    assert call.count("on_client_disconnected") == 1
    assert len(fake.dials) == 1
    assert not errors_of(call)
