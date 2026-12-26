#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""A fake Krisp VIVA SDK for running Pipecat's Krisp components without it.

``FakeKrispAudio`` stands in for the ``krisp_audio`` module. It records each
session the code creates (its kind, model path, sample rate and frame
duration), every call to a session's ``process()``, whether the code still
holds the session, and each ``globalInit()``. Noise cancellation sessions
return the audio halved, and the VAD, interruption prediction and TTS
detection sessions return the probabilities the test sets.

Importing this module imports Pipecat's Krisp modules with a stand-in
``krisp_audio``, which is removed from ``sys.modules`` again afterwards.
``install_fake_krisp()`` then patches a fresh ``FakeKrispAudio`` into those
modules, together with a fresh ``KrispVivaSDKManager``, as a new process would
have.
"""

import contextlib
import enum
import importlib.util
import sys
import tempfile
import weakref
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from types import ModuleType, SimpleNamespace
from typing import Any
from unittest.mock import patch

import numpy as np


class SamplingRate(enum.Enum):
    """The SDK's sample rates."""

    Sr8000Hz = 8000
    Sr16000Hz = 16000
    Sr24000Hz = 24000
    Sr32000Hz = 32000
    Sr44100Hz = 44100
    Sr48000Hz = 48000


class FrameDuration(enum.Enum):
    """The SDK's frame durations."""

    Fd10ms = 10
    Fd15ms = 15
    Fd20ms = 20
    Fd30ms = 30
    Fd32ms = 32


class LogLevel(enum.Enum):
    """The SDK's log levels."""

    Off = 0


def halve(frame: np.ndarray, level: Any) -> np.ndarray:
    """The fake noise cancellation: every sample halved."""
    return frame // 2


@dataclass
class SessionRecord:
    """A session the code created, and what it was asked to process.

    Parameters:
        kind: ``"nc"``, ``"vad"``, ``"ip"`` or ``"tts"``.
        model_path: The model the session was created with.
        sample_rate: The input sample rate, in Hz.
        frame_duration: The input frame duration, in milliseconds.
        output_sample_rate: The output sample rate in Hz, for noise cancellation.
        calls: The arguments of each ``process()`` call, arrays copied.
        writable: Whether each call's audio array was writable.
        session: A weak reference to the session.
    """

    kind: str
    model_path: str
    sample_rate: int
    frame_duration: int
    output_sample_rate: int | None
    calls: list[tuple] = field(default_factory=list)
    writable: list[bool] = field(default_factory=list)
    session: Callable[[], Any] = field(default=lambda: None, repr=False)

    @property
    def released(self) -> bool:
        """Whether the code no longer holds the session."""
        return self.session() is None

    @property
    def frames(self) -> list[np.ndarray]:
        """The audio frames given to ``process()``."""
        return [call[0] for call in self.calls]


class FakeSession:
    """A Krisp session: records each ``process()`` call and answers it."""

    def __init__(self, sdk: "FakeKrispAudio", record: SessionRecord):
        """Initialize the session.

        Args:
            sdk: The fake SDK that created the session.
            record: Where the session records its calls.
        """
        self.sdk = sdk
        self.record = record

    def process(self, frame: np.ndarray, *args: Any) -> Any:
        """Record the call and return the scripted result."""
        self.record.writable.append(frame.flags.writeable)
        self.record.calls.append((frame.copy(), *args))
        if self.sdk.process_error:
            raise self.sdk.process_error
        if self.record.kind == "nc":
            return self.sdk.nc_output(frame, *args)
        return self.sdk.probabilities[self.record.kind]


class SessionFactory:
    """One of the SDK's session classes, such as ``NcInt16``."""

    def __init__(self, sdk: "FakeKrispAudio", kind: str):
        """Initialize the factory.

        Args:
            sdk: The fake SDK the sessions belong to.
            kind: The kind of session it creates.
        """
        self.sdk = sdk
        self.kind = kind

    def create(self, config: SimpleNamespace) -> FakeSession:
        """Create a session for the config, as the SDK does."""
        output_sample_rate = getattr(config, "outputSampleRate", None)
        record = SessionRecord(
            kind=self.kind,
            model_path=config.modelInfo.path,
            sample_rate=_member(SamplingRate, config.inputSampleRate),
            frame_duration=_member(FrameDuration, config.inputFrameDuration),
            output_sample_rate=(
                _member(SamplingRate, output_sample_rate) if output_sample_rate else None
            ),
        )
        session = FakeSession(self.sdk, record)
        record.session = weakref.ref(session)
        self.sdk.sessions.append(record)
        return session


class FakeKrispAudio:
    """Stands in for the ``krisp_audio`` module.

    Set ``version`` to the SDK version to report, ``probabilities`` to what
    each kind of session returns, ``nc_output`` to how noise cancellation
    changes a frame, ``process_error`` to make every ``process()`` call raise,
    ``init_error`` to make ``globalInit()`` raise, and ``old_init_signature``
    for an SDK whose ``globalInit()`` takes no license key.
    """

    SamplingRate = SamplingRate
    FrameDuration = FrameDuration
    LogLevel = LogLevel
    ModelInfo = SimpleNamespace
    NcSessionConfig = SimpleNamespace
    VadSessionConfig = SimpleNamespace
    IpSessionConfig = SimpleNamespace
    TtsDetectionSessionConfig = SimpleNamespace

    def __init__(self, version: tuple[int, int, int] = (1, 14, 0)):
        """Initialize the fake SDK.

        Args:
            version: The SDK version to report.
        """
        self.version = version
        self.probabilities = {"vad": 0.0, "ip": 0.0, "tts": 0.0}
        self.nc_output: Callable[..., np.ndarray] = halve
        self.process_error: Exception | None = None
        self.init_error: Exception | None = None
        self.old_init_signature = False
        self.global_inits: list[tuple] = []
        self.sessions: list[SessionRecord] = []
        self.NcInt16 = SessionFactory(self, "nc")
        self.VadFloat = SessionFactory(self, "vad")
        self.IpFloat = SessionFactory(self, "ip")
        self.TtsDetectorFloat = SessionFactory(self, "tts")

    def getVersion(self) -> SimpleNamespace:
        """The SDK version."""
        major, minor, patch_ = self.version
        return SimpleNamespace(major=major, minor=minor, patch=patch_)

    def globalInit(self, *args: Any):
        """Record the SDK initialization."""
        if self.old_init_signature and len(args) != 3:
            raise TypeError("globalInit() takes 3 arguments")
        if self.init_error:
            raise self.init_error
        self.global_inits.append(args)

    def sessions_of(self, kind: str) -> list[SessionRecord]:
        """The sessions of one kind, in the order they were created."""
        return [record for record in self.sessions if record.kind == kind]


def _member(enum_type: type[enum.Enum], value: Any) -> int:
    """The number an SDK enum member stands for; anything else is rejected, as the SDK does."""
    if not isinstance(value, enum_type):
        raise TypeError(f"expected a {enum_type.__name__}, got {value!r}")
    return value.value


def _import_krisp_modules() -> dict[str, ModuleType]:
    """Import Pipecat's Krisp modules with a stand-in ``krisp_audio``."""
    names = [
        "pipecat.audio.krisp_instance",
        "pipecat.audio.filters.krisp_viva_filter",
        "pipecat.audio.vad.krisp_viva_vad",
        "pipecat.turns.user_start.krisp_viva_ip_user_turn_start_strategy",
    ]
    previous = sys.modules.get("krisp_audio")
    sys.modules["krisp_audio"] = FakeKrispAudio()  # type: ignore[assignment]
    try:
        return {name: importlib.import_module(name) for name in names}
    finally:
        if previous is None:
            del sys.modules["krisp_audio"]
        else:
            sys.modules["krisp_audio"] = previous


KRISP_MODULES = _import_krisp_modules()


def fresh_krisp_instance(sdk: FakeKrispAudio) -> ModuleType:
    """A new copy of ``pipecat.audio.krisp_instance`` on the fake SDK, as a new process has."""
    path = KRISP_MODULES["pipecat.audio.krisp_instance"].__file__
    spec = importlib.util.spec_from_file_location("krisp_instance_under_test", path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    previous = sys.modules.get("krisp_audio")
    sys.modules["krisp_audio"] = sdk  # type: ignore[assignment]
    try:
        spec.loader.exec_module(module)
    finally:
        if previous is None:
            del sys.modules["krisp_audio"]
        else:
            sys.modules["krisp_audio"] = previous
    return module


@contextlib.contextmanager
def install_fake_krisp(
    version: tuple[int, int, int] = (1, 14, 0),
) -> Iterator[tuple[FakeKrispAudio, Any]]:
    """Patch a fresh fake SDK and SDK manager into Pipecat's Krisp modules.

    Args:
        version: The SDK version the fake reports.

    Yields:
        The fake SDK and the ``KrispVivaSDKManager`` the modules use.
    """
    sdk = FakeKrispAudio(version)
    manager = fresh_krisp_instance(sdk).KrispVivaSDKManager
    with contextlib.ExitStack() as stack:
        for name in KRISP_MODULES:
            stack.enter_context(patch(f"{name}.krisp_audio", sdk))
            if name != "pipecat.audio.krisp_instance":
                stack.enter_context(patch(f"{name}.KrispVivaSDKManager", manager))
        yield sdk, manager


@contextlib.contextmanager
def model_file(suffix: str = ".kef") -> Iterator[str]:
    """A temporary model file, removed afterwards."""
    with tempfile.NamedTemporaryFile(suffix=suffix) as model:
        model.write(b"model")
        model.flush()
        yield model.name
