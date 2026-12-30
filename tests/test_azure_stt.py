#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for the Azure STT service init parameters and recognized handler."""

import asyncio
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import PropertyMock, patch

from azure.cognitiveservices.speech import (
    CancellationErrorCode,
    CancellationReason,
    ProfanityOption,
    ResultReason,
)

from pipecat.frames.frames import (
    ErrorFrame,
    InputAudioRawFrame,
    STTUpdateSettingsFrame,
    TranscriptionFrame,
)
from pipecat.observers.base_observer import BaseObserver, FramePushed
from pipecat.services.azure.stt import AzureSTTService
from pipecat.tests.utils import SleepFrame, WaitUntilFrame, run_test
from pipecat.utils.errors import ErrorCategory


class TestAzureSTTProfanitySetting(unittest.TestCase):
    """The ``profanity`` setting surfaces ``SpeechConfig.set_profanity`` as a
    runtime-updatable ``AzureSTTSettings`` field."""

    def _set_profanity_calls(self, profanity):
        with patch("pipecat.services.azure.stt.SpeechConfig.set_profanity") as mock_set:
            AzureSTTService(
                api_key="fake",
                region="eastus",
                settings=AzureSTTService.Settings(profanity=profanity),
            )
        return [call.args for call in mock_set.call_args_list]

    def test_profanity_omitted_is_no_op(self):
        # Omitted keeps the Azure SDK default (Masked).
        with patch("pipecat.services.azure.stt.SpeechConfig.set_profanity") as mock_set:
            service = AzureSTTService(api_key="fake", region="eastus")
        mock_set.assert_not_called()
        self.assertIsNone(service.settings.profanity)

    def test_profanity_raw_accepted(self):
        self.assertEqual(self._set_profanity_calls("raw"), [(ProfanityOption.Raw,)])

    def test_profanity_masked_accepted(self):
        self.assertEqual(self._set_profanity_calls("masked"), [(ProfanityOption.Masked,)])

    def test_profanity_removed_accepted(self):
        self.assertEqual(self._set_profanity_calls("removed"), [(ProfanityOption.Removed,)])

    def test_profanity_invalid_value_rejected(self):
        # Out-of-range value fails fast at init instead of silently
        # falling back to the SDK default.
        with self.assertRaises(KeyError):
            AzureSTTService(
                api_key="fake",
                region="eastus",
                settings=AzureSTTService.Settings(profanity="nope"),  # type: ignore[arg-type]
            )


class TestAzureSTTModelSetting(unittest.TestCase):
    """The inherited ``model`` setting names the Azure speech model the
    recognizer runs, such as ``azure-transcribe-streaming``, through
    ``SpeechConfig.model``."""

    def _model_values(self, **kwargs):
        with patch(
            "pipecat.services.azure.stt.SpeechConfig.model", new_callable=PropertyMock
        ) as mock_model:
            AzureSTTService(api_key="fake", region="eastus", **kwargs)
        return [call.args[0] for call in mock_model.call_args_list if call.args]

    def test_model_sets_speech_config_model(self):
        values = self._model_values(
            settings=AzureSTTService.Settings(model="azure-transcribe-streaming")
        )
        self.assertEqual(values, ["azure-transcribe-streaming"])

    def test_model_omitted_is_no_op(self):
        # Omitted keeps Azure's standard real-time model.
        self.assertEqual(self._model_values(), [])


class TestAzureSTTSegmentationSilenceTimeout(unittest.TestCase):
    """The ``segmentation_silence_timeout_ms`` setting surfaces Azure's
    ``Speech_SegmentationSilenceTimeoutMs`` property, which decides how long a
    pause has to be before Azure finalizes a phrase."""

    def _segmentation_calls(self, mock_set):
        from azure.cognitiveservices.speech import PropertyId

        # SpeechConfig itself sets the recognition language through
        # ``set_property``, so look only at the segmentation property.
        return [
            call
            for call in mock_set.call_args_list
            if call.args[0] == PropertyId.Speech_SegmentationSilenceTimeoutMs
        ]

    def test_timeout_sets_speech_config_property(self):
        with patch("pipecat.services.azure.stt.SpeechConfig.set_property") as mock_set:
            AzureSTTService(
                api_key="fake",
                region="eastus",
                settings=AzureSTTService.Settings(segmentation_silence_timeout_ms=1200),
            )
            calls = self._segmentation_calls(mock_set)
            self.assertEqual(len(calls), 1)
            self.assertEqual(calls[0].args[1], "1200")

    def test_timeout_omitted_is_no_op(self):
        with patch("pipecat.services.azure.stt.SpeechConfig.set_property") as mock_set:
            AzureSTTService(api_key="fake", region="eastus")
            self.assertEqual(self._segmentation_calls(mock_set), [])


class TestAzureSTTPostProcessingOption(unittest.TestCase):
    """The ``post_processing_option`` setting surfaces Azure's
    ``SpeechServiceResponse_PostProcessingOption`` property, which selects
    display formatting (``TrueText``) or post-stream refinement
    (``PostRefinement``) of final results."""

    def _post_processing_calls(self, mock_set):
        from azure.cognitiveservices.speech import PropertyId

        # SpeechConfig itself sets the recognition language through
        # ``set_property``, so look only at the post-processing property.
        return [
            call
            for call in mock_set.call_args_list
            if call.args[0] == PropertyId.SpeechServiceResponse_PostProcessingOption
        ]

    def test_option_sets_speech_config_property(self):
        with patch("pipecat.services.azure.stt.SpeechConfig.set_property") as mock_set:
            AzureSTTService(
                api_key="fake",
                region="eastus",
                settings=AzureSTTService.Settings(post_processing_option="PostRefinement"),
            )
            calls = self._post_processing_calls(mock_set)
            self.assertEqual(len(calls), 1)
            self.assertEqual(calls[0].args[1], "PostRefinement")

    def test_option_omitted_is_no_op(self):
        with patch("pipecat.services.azure.stt.SpeechConfig.set_property") as mock_set:
            AzureSTTService(api_key="fake", region="eastus")
            self.assertEqual(self._post_processing_calls(mock_set), [])


class FakeSignal:
    """Stands in for an Azure SDK event signal."""

    def __init__(self):
        self.handlers = []

    def connect(self, handler):
        self.handlers.append(handler)

    def fire(self, event):
        for handler in self.handlers:
            handler(event)


class FakeSpeechRecognizer:
    """Stands in for ``SpeechRecognizer``: the test fires its events."""

    def __init__(self, speech_config, audio_config):
        self.recognizing = FakeSignal()
        self.recognized = FakeSignal()
        self.canceled = FakeSignal()

    def start_continuous_recognition_async(self):
        pass

    def stop_continuous_recognition_async(self):
        pass


class FakeAudioStream:
    """Stands in for ``PushAudioInputStream``: every write is recognized as speech."""

    def __init__(self, stream_format):
        self.recognizer: FakeSpeechRecognizer | None = None

    def write(self, audio):
        assert self.recognizer is not None
        result = SimpleNamespace(
            reason=ResultReason.RecognizedSpeech, text="hello world", language=None
        )
        self.recognizer.recognized.fire(SimpleNamespace(result=result))

    def close(self):
        pass


class TestAzureSTTModelUpdate(unittest.IsolatedAsyncioTestCase):
    """A runtime ``model`` update reconnects with a recognizer for that model."""

    async def test_model_reset_to_none_clears_speech_config_model(self):
        models: list[str] = []

        def make_recognizer(speech_config, audio_config):
            models.append(speech_config.model)
            return FakeSpeechRecognizer(speech_config, audio_config)

        service = AzureSTTService(
            api_key="fake",
            region="eastus",
            settings=AzureSTTService.Settings(model="azure-transcribe-streaming"),
        )

        with (
            patch("pipecat.services.azure.stt.PushAudioInputStream", FakeAudioStream),
            patch("pipecat.services.azure.stt.AudioConfig"),
            patch("pipecat.services.azure.stt.SpeechRecognizer", make_recognizer),
        ):
            await run_test(
                service,
                frames_to_send=[
                    STTUpdateSettingsFrame(delta=AzureSTTService.Settings(model=None)),
                ],
            )

        self.assertEqual(models, ["azure-transcribe-streaming", ""])


class TranscriptionObserver(BaseObserver):
    """Records the transcription frames pushed in the pipeline."""

    def __init__(self):
        super().__init__()
        self.frames: list[TranscriptionFrame] = []

    async def on_push_frame(self, data: FramePushed):
        if isinstance(data.frame, TranscriptionFrame):
            self.frames.append(data.frame)


class TestAzureSTTFinalizedFlag(unittest.IsolatedAsyncioTestCase):
    """Azure's ``RecognizedSpeech`` event is the final recognition for an
    utterance, so the emitted ``TranscriptionFrame`` carries ``finalized=True``
    and downstream user-turn stop strategies can take their fast-path."""

    async def test_recognized_speech_emits_finalized_transcription_frame(self):
        streams: list[FakeAudioStream] = []

        def make_stream(stream_format):
            streams.append(FakeAudioStream(stream_format))
            return streams[-1]

        def make_recognizer(speech_config, audio_config):
            streams[-1].recognizer = FakeSpeechRecognizer(speech_config, audio_config)
            return streams[-1].recognizer

        service = AzureSTTService(api_key="fake", region="eastus")
        transcriptions = TranscriptionObserver()

        with (
            patch("pipecat.services.azure.stt.PushAudioInputStream", make_stream),
            patch("pipecat.services.azure.stt.AudioConfig"),
            patch("pipecat.services.azure.stt.SpeechRecognizer", make_recognizer),
        ):
            received_down, _ = await run_test(
                service,
                frames_to_send=[
                    InputAudioRawFrame(audio=b"\x00\x00" * 160, sample_rate=16000, num_channels=1),
                    WaitUntilFrame(condition=lambda: transcriptions.frames),
                ],
                observers=[transcriptions],
            )

        transcripts = [f for f in received_down if isinstance(f, TranscriptionFrame)]
        self.assertEqual([f.text for f in transcripts], ["hello world"])
        self.assertTrue(transcripts[0].finalized)


class FakeAzure:
    """Stands in for the Azure SDK's recognizers and audio streams.

    Each recognizer transcribes the audio written to its stream as its own
    number. One whose number is in ``failures`` has its session canceled with
    that error on the first audio, and transcribes nothing more.
    """

    def __init__(self, failures: dict[int, CancellationErrorCode]):
        self.failures = failures
        self.recognizers: list[FakeSpeechRecognizer] = []
        self.streams: list[FakeAzureStream] = []

    def make_stream(self, stream_format):
        self.streams.append(FakeAzureStream(self, len(self.streams) + 1))
        return self.streams[-1]

    def make_recognizer(self, speech_config, audio_config):
        self.recognizers.append(FakeSpeechRecognizer(speech_config, audio_config))
        return self.recognizers[-1]

    def cancel(self, number: int, code: CancellationErrorCode):
        """Cancel a recognizer's session, from another thread as the SDK does."""
        details = SimpleNamespace(
            reason=CancellationReason.Error, code=code, error_details="session over"
        )
        event = SimpleNamespace(result=SimpleNamespace(cancellation_details=details))
        thread = threading.Thread(target=self.recognizers[number - 1].canceled.fire, args=(event,))
        thread.start()
        thread.join()

    async def run(self, frames_to_send, on_error=None, backoff=0.05, linger=0.0):
        """Run the service, then wait ``linger`` seconds for anything it left behind."""
        service = AzureSTTService(api_key="fake", region="eastus")
        if on_error:
            service.add_event_handler("on_error", on_error)
        with (
            patch("pipecat.services.azure.stt.PushAudioInputStream", self.make_stream),
            patch("pipecat.services.azure.stt.AudioConfig"),
            patch("pipecat.services.azure.stt.SpeechRecognizer", self.make_recognizer),
            patch("pipecat.services.azure.stt.exponential_backoff_time", lambda *a, **kw: backoff),
        ):
            down, up = await run_test(service, frames_to_send=frames_to_send)
            await asyncio.sleep(linger)
        return (
            [f.text for f in down if isinstance(f, TranscriptionFrame)],
            [f for f in up if isinstance(f, ErrorFrame)],
        )


class FakeAzureStream:
    """A ``PushAudioInputStream`` read by the recognizer of the same number."""

    def __init__(self, azure: FakeAzure, number: int):
        self.azure = azure
        self.number = number
        self.chunks = 0

    def write(self, audio):
        self.chunks += 1
        code = self.azure.failures.get(self.number)
        if code is not None:
            if self.chunks == 1:
                self.azure.cancel(self.number, code)
            return
        result = SimpleNamespace(
            reason=ResultReason.RecognizedSpeech, text=str(self.number), language=None
        )
        self.azure.recognizers[self.number - 1].recognized.fire(SimpleNamespace(result=result))

    def close(self):
        pass


def audio():
    return InputAudioRawFrame(audio=b"\x00\x00" * 160, sample_rate=16000, num_channels=1)


class TestAzureSTTReconnect(unittest.IsolatedAsyncioTestCase):
    """A recognition session that Azure cancels with an error is over for good,
    so the service opens another unless the error would only happen again."""

    async def test_canceled_session_is_replaced_and_later_audio_transcribed(self):
        azure = FakeAzure({1: CancellationErrorCode.ServiceUnavailable})

        transcripts, errors = await azure.run(
            [
                audio(),
                SleepFrame(sleep=0.02),
                # Sent while the service waits to reconnect.
                audio(),
                WaitUntilFrame(
                    condition=lambda: len(azure.streams) == 2 and azure.streams[1].chunks
                ),
                audio(),
            ]
        )

        self.assertEqual(transcripts, ["2", "2"])
        self.assertEqual([e.category for e in errors], [ErrorCategory.SERVER])

    async def test_rejected_credentials_are_not_retried(self):
        azure = FakeAzure({1: CancellationErrorCode.AuthenticationFailure})

        _, errors = await azure.run([audio(), SleepFrame(sleep=0.2), audio()])

        self.assertEqual(len(azure.recognizers), 1)
        self.assertEqual(azure.streams[0].chunks, 1)
        self.assertEqual([e.category for e in errors], [ErrorCategory.AUTHENTICATION])

    async def test_reconnecting_stops_after_repeated_failures(self):
        azure = FakeAzure(dict.fromkeys(range(1, 100), CancellationErrorCode.ConnectionFailure))
        frames = [frame for _ in range(20) for frame in (audio(), SleepFrame(sleep=0.07))]

        _, errors = await azure.run(frames)

        self.assertEqual(len(azure.recognizers), 6)
        self.assertEqual(len(errors), 6)
        self.assertIn("gave up", errors[-1].error)

    async def test_canceled_event_of_a_replaced_session_is_ignored(self):
        azure = FakeAzure({})

        def cancel_first_once_replaced():
            if len(azure.recognizers) < 2:
                return False
            azure.cancel(1, CancellationErrorCode.ConnectionFailure)
            return True

        await azure.run(
            [
                STTUpdateSettingsFrame(delta=AzureSTTService.Settings(model="other")),
                WaitUntilFrame(condition=cancel_first_once_replaced),
                SleepFrame(sleep=0.2),
            ]
        )

        self.assertEqual(len(azure.recognizers), 2)

    async def test_no_session_opens_after_shutdown_when_an_error_handler_is_slow(self):
        azure = FakeAzure({1: CancellationErrorCode.ServiceUnavailable})
        handled = asyncio.Event()

        async def on_error(service, error):
            await asyncio.sleep(0.5)
            handled.set()

        await azure.run(
            [audio(), SleepFrame(sleep=0.05)], on_error=on_error, backoff=0.2, linger=1.0
        )

        self.assertTrue(handled.is_set())
        self.assertEqual(len(azure.recognizers), 1)

    async def test_audio_is_kept_when_a_session_opened_during_the_backoff_fails(self):
        azure = FakeAzure({1: CancellationErrorCode.ServiceUnavailable})

        def cancel_second_once_opened():
            if len(azure.recognizers) < 2:
                return False
            azure.cancel(2, CancellationErrorCode.ServiceUnavailable)
            return True

        transcripts, _ = await azure.run(
            [
                audio(),
                SleepFrame(sleep=0.05),
                # Sent while the service waits to reconnect.
                audio(),
                STTUpdateSettingsFrame(delta=AzureSTTService.Settings(model="other")),
                WaitUntilFrame(condition=cancel_second_once_opened),
                SleepFrame(sleep=1.0),
                audio(),
            ],
            backoff=0.4,
        )

        self.assertEqual(transcripts, ["3", "3"])

    async def test_waiting_reconnect_does_not_retry_rejected_credentials(self):
        azure = FakeAzure({1: CancellationErrorCode.ServiceUnavailable})

        def reject_second_once_opened():
            if len(azure.recognizers) < 2:
                return False
            azure.cancel(2, CancellationErrorCode.AuthenticationFailure)
            return True

        await azure.run(
            [
                audio(),
                SleepFrame(sleep=0.05),
                STTUpdateSettingsFrame(delta=AzureSTTService.Settings(model="other")),
                WaitUntilFrame(condition=reject_second_once_opened),
                SleepFrame(sleep=1.0),
            ],
            backoff=0.4,
        )

        self.assertEqual(len(azure.recognizers), 2)


if __name__ == "__main__":
    unittest.main()
