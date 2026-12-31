#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""A fake Azure Speech SDK synthesizer for the Azure TTS tests."""

import threading
import time
from collections.abc import Callable
from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import Mock

from azure.cognitiveservices.speech import CancellationReason, ResultReason

AUDIO = b"\x00\x01" * 256


class FakeSignal:
    """An SDK event signal: handlers connect to it and the SDK fires it."""

    def __init__(self):
        self.handlers = []

    def connect(self, handler):
        self.handlers.append(handler)

    def fire(self, evt):
        for handler in self.handlers:
            handler(evt)


class FakeSpeechSynthesizer:
    """Records the SSML it is asked to speak and answers from an SDK thread."""

    def __init__(self, ssml: list[str], script: Callable[["FakeSpeechSynthesizer"], None], delay):
        self.ssml = ssml
        self.script = script
        self.delay = delay
        self.synthesizing = FakeSignal()
        self.synthesis_completed = FakeSignal()
        self.synthesis_canceled = FakeSignal()
        self.synthesis_word_boundary = FakeSignal()

    def speak_ssml_async(self, ssml: str):
        self.ssml.append(ssml)
        threading.Thread(target=self._play).start()
        return Mock()

    def speak_ssml(self, ssml: str):
        self.ssml.append(ssml)
        return SimpleNamespace(
            reason=ResultReason.SynthesizingAudioCompleted, audio_data=b"\x00" * 44 + AUDIO
        )

    def stop_speaking_async(self):
        return Mock()

    def _play(self):
        time.sleep(self.delay)
        self.script(self)

    def say(self, *words: str, audio: bytes = AUDIO):
        """Report each word's boundary, then the audio and its completion."""
        for i, word in enumerate(words):
            self.synthesis_word_boundary.fire(
                SimpleNamespace(text=word, audio_offset=i * 1_000_000)
            )
        self.send_audio(audio)
        self.complete()

    def send_audio(self, audio: bytes = AUDIO):
        self.synthesizing.fire(SimpleNamespace(result=SimpleNamespace(audio_data=audio)))

    def complete(self):
        duration = timedelta(seconds=1)
        self.synthesis_completed.fire(
            SimpleNamespace(result=SimpleNamespace(audio_duration=duration))
        )

    def fail(self, details: str):
        cancellation = SimpleNamespace(reason=CancellationReason.Error, error_details=details)
        self.synthesis_canceled.fire(
            SimpleNamespace(result=SimpleNamespace(cancellation_details=cancellation))
        )


def fake_azure(monkeypatch, script=None, *, delay: float = 0.0) -> list[str]:
    """Give Azure services a fake synthesizer and return the SSML they speak.

    Args:
        monkeypatch: The test's monkeypatch fixture.
        script: What the synthesizer does, from its own thread, once asked to
            speak. Defaults to speaking one audio chunk.
        delay: Seconds the synthesizer waits before running the script.

    Returns:
        The SSML of every request, in order.
    """
    ssml: list[str] = []
    script = script or (lambda synthesizer: synthesizer.say())

    def synthesizer(speech_config, audio_config):
        return FakeSpeechSynthesizer(ssml, script, delay)

    monkeypatch.setattr("pipecat.services.azure.tts.SpeechSynthesizer", synthesizer)
    return ssml
