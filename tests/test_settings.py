#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for the typed settings infrastructure in pipecat.services.settings."""

import asyncio
from contextlib import asynccontextmanager
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from pipecat.frames.frames import STTUpdateSettingsFrame
from pipecat.services.deepgram.sagemaker.stt import (
    DeepgramSageMakerSTTService,
    DeepgramSageMakerSTTSettings,
)
from pipecat.services.deepgram.stt import DeepgramSTTService, DeepgramSTTSettings
from pipecat.services.inworld.realtime import events as inworld_events
from pipecat.services.inworld.realtime.llm import InworldRealtimeLLMSettings
from pipecat.services.openai.realtime import events
from pipecat.services.openai.realtime.llm import (
    OpenAIRealtimeLLMService,
    OpenAIRealtimeLLMSettings,
)
from pipecat.services.settings import LLMSettings, ServiceSettings, STTSettings, TTSSettings
from pipecat.services.xai.realtime import events as grok_events
from pipecat.services.xai.realtime.llm import GrokRealtimeLLMSettings
from pipecat.tests.utils import SleepFrame, run_test
from pipecat.transcriptions.language import Language
from pipecat.utils.types import NOT_GIVEN, NotGiven, is_given


def _deepgram_client() -> tuple[MagicMock, list[dict]]:
    """A stand-in Deepgram client and the parameters of every connection it opens."""
    connects: list[dict] = []

    async def listen_forever():
        await asyncio.Event().wait()

    connection = MagicMock(
        start_listening=AsyncMock(side_effect=listen_forever), send_close_stream=AsyncMock()
    )

    @asynccontextmanager
    async def connect(**kwargs):
        connects.append(kwargs)
        yield connection

    client = MagicMock()
    client.listen.v1.connect = connect
    return client, connects


async def _deepgram_connects(frames=(), **kwargs) -> list[dict]:
    """Run a Deepgram STT service and return the parameters of each connection."""
    client, connects = _deepgram_client()
    with patch("pipecat.services.deepgram.stt.AsyncDeepgramClient", return_value=client):
        svc = DeepgramSTTService(api_key="test-key", sample_rate=16000, **kwargs)
    await run_test(svc, frames_to_send=list(frames))
    return connects


# ---------------------------------------------------------------------------
# NOT_GIVEN sentinel
# ---------------------------------------------------------------------------


class TestNotGiven:
    def test_singleton(self):
        """NOT_GIVEN is a singleton — every reference is the same object."""
        assert NotGiven() is NotGiven()
        assert NOT_GIVEN is NotGiven()

    def test_repr(self):
        assert repr(NOT_GIVEN) == "NOT_GIVEN"

    def test_bool_is_false(self):
        assert not NOT_GIVEN
        assert bool(NOT_GIVEN) is False

    def test_is_given_with_not_given(self):
        assert is_given(NOT_GIVEN) is False

    def test_is_given_with_none(self):
        assert is_given(None) is True

    def test_is_given_with_values(self):
        assert is_given(0) is True
        assert is_given("") is True
        assert is_given(False) is True
        assert is_given(42) is True
        assert is_given("hello") is True


# ---------------------------------------------------------------------------
# ServiceSettings base
# ---------------------------------------------------------------------------


class TestServiceSettings:
    def test_default_fields_are_not_given(self):
        s = ServiceSettings()
        assert not is_given(s.model)
        assert s.extra == {}

    def test_given_fields_empty_by_default(self):
        s = ServiceSettings()
        assert s.given_fields() == {}

    def test_given_fields_includes_set_values(self):
        s = ServiceSettings(model="gpt-4o")
        assert s.given_fields() == {"model": "gpt-4o"}

    def test_given_fields_includes_extra(self):
        s = ServiceSettings(model="gpt-4o")
        s.extra = {"custom_key": 42}
        result = s.given_fields()
        assert result == {"model": "gpt-4o", "custom_key": 42}

    def test_copy_is_deep(self):
        s = ServiceSettings(model="gpt-4o")
        s.extra = {"nested": {"a": 1}}
        c = s.copy()
        assert c.model == "gpt-4o"
        assert c.extra == {"nested": {"a": 1}}
        # Mutating the copy shouldn't affect the original
        c.extra["nested"]["a"] = 999
        assert s.extra["nested"]["a"] == 1


# ---------------------------------------------------------------------------
# apply_update
# ---------------------------------------------------------------------------


class TestApplyUpdate:
    def test_apply_update_basic(self):
        current = TTSSettings(voice="alice", language="en")
        delta = TTSSettings(voice="bob")
        changed = current.apply_update(delta)
        assert changed.keys() == {"voice"}
        assert changed["voice"] == "alice"  # old value
        assert current.voice == "bob"
        assert current.language == "en"

    def test_apply_update_no_change(self):
        current = TTSSettings(voice="alice", language="en")
        delta = TTSSettings(voice="alice")
        changed = current.apply_update(delta)
        assert changed == {}
        assert current.voice == "alice"

    def test_apply_update_not_given_skipped(self):
        current = TTSSettings(voice="alice", language="en")
        delta = TTSSettings()  # all NOT_GIVEN
        changed = current.apply_update(delta)
        assert changed == {}
        assert current.voice == "alice"
        assert current.language == "en"

    def test_apply_update_multiple_fields(self):
        current = LLMSettings(temperature=0.7, max_tokens=100)
        delta = LLMSettings(temperature=0.9, max_tokens=200, top_p=0.95)
        changed = current.apply_update(delta)
        assert changed.keys() == {"temperature", "max_tokens", "top_p"}
        assert changed["temperature"] == 0.7
        assert changed["max_tokens"] == 100
        assert current.temperature == 0.9
        assert current.max_tokens == 200
        assert current.top_p == 0.95

    def test_apply_update_extra_merged(self):
        current = TTSSettings(voice="alice")
        current.extra = {"speed": 1.0, "stability": 0.5}
        delta = TTSSettings()
        delta.extra = {"speed": 1.2}
        changed = current.apply_update(delta)
        assert "speed" in changed
        assert changed["speed"] == 1.0  # old value
        assert current.extra == {"speed": 1.2, "stability": 0.5}

    def test_apply_update_extra_no_change(self):
        current = TTSSettings(voice="alice")
        current.extra = {"speed": 1.0}
        delta = TTSSettings()
        delta.extra = {"speed": 1.0}
        changed = current.apply_update(delta)
        assert changed == {}

    def test_apply_update_model_field(self):
        current = ServiceSettings(model="old-model")
        delta = ServiceSettings(model="new-model")
        changed = current.apply_update(delta)
        assert changed.keys() == {"model"}
        assert changed["model"] == "old-model"
        assert current.model == "new-model"

    def test_apply_update_none_is_a_valid_value(self):
        """Setting a field to None should be treated as a change from NOT_GIVEN."""
        current = TTSSettings()
        delta = TTSSettings(language=None)
        changed = current.apply_update(delta)
        assert "language" in changed
        assert current.language is None

    def test_apply_update_none_to_value(self):
        current = TTSSettings(language=None)
        delta = TTSSettings(language="en")
        changed = current.apply_update(delta)
        assert "language" in changed
        assert changed["language"] is None  # old value was None
        assert current.language == "en"


# ---------------------------------------------------------------------------
# from_mapping
# ---------------------------------------------------------------------------


class TestFromMapping:
    def test_basic_mapping(self):
        s = TTSSettings.from_mapping({"voice": "alice", "language": "en"})
        assert s.voice == "alice"
        assert s.language == "en"
        assert not is_given(s.model)

    def test_alias_resolution(self):
        """'voice_id' is an alias for 'voice' in TTSSettings."""
        s = TTSSettings.from_mapping({"voice_id": "alice"})
        assert s.voice == "alice"

    def test_unknown_keys_go_to_extra(self):
        s = TTSSettings.from_mapping({"voice": "alice", "speed": 1.2, "stability": 0.5})
        assert s.voice == "alice"
        assert s.extra == {"speed": 1.2, "stability": 0.5}

    def test_model_field(self):
        s = LLMSettings.from_mapping({"model": "gpt-4o", "temperature": 0.7})
        assert s.model == "gpt-4o"
        assert s.temperature == 0.7

    def test_empty_mapping(self):
        s = ServiceSettings.from_mapping({})
        assert s.given_fields() == {}

    def test_all_unknown_keys(self):
        s = ServiceSettings.from_mapping({"foo": 1, "bar": 2})
        assert not is_given(s.model)
        assert s.extra == {"foo": 1, "bar": 2}

    def test_llm_settings_from_mapping(self):
        s = LLMSettings.from_mapping({"temperature": 0.5, "max_tokens": 1000, "custom_param": True})
        assert s.temperature == 0.5
        assert s.max_tokens == 1000
        assert s.extra == {"custom_param": True}

    def test_stt_settings_from_mapping(self):
        s = STTSettings.from_mapping({"language": "fr", "model": "whisper-large"})
        assert s.language == "fr"
        assert s.model == "whisper-large"


# ---------------------------------------------------------------------------
# LLMSettings specifics
# ---------------------------------------------------------------------------


class TestLLMSettings:
    def test_all_fields_not_given_by_default(self):
        s = LLMSettings()
        for name in (
            "model",
            "temperature",
            "max_tokens",
            "top_p",
            "top_k",
            "frequency_penalty",
            "presence_penalty",
            "seed",
        ):
            assert not is_given(getattr(s, name)), f"{name} should be NOT_GIVEN"

    def test_given_fields(self):
        s = LLMSettings(temperature=0.7, seed=42)
        assert s.given_fields() == {"temperature": 0.7, "seed": 42}


# ---------------------------------------------------------------------------
# TTSSettings specifics
# ---------------------------------------------------------------------------


class TestTTSSettings:
    def test_all_fields_not_given_by_default(self):
        s = TTSSettings()
        for name in ("model", "voice", "language"):
            assert not is_given(getattr(s, name)), f"{name} should be NOT_GIVEN"

    def test_given_fields(self):
        s = TTSSettings(voice="alice")
        assert s.given_fields() == {"voice": "alice"}


# ---------------------------------------------------------------------------
# STTSettings specifics
# ---------------------------------------------------------------------------


class TestSTTSettings:
    def test_all_fields_not_given_by_default(self):
        s = STTSettings()
        for name in ("model", "language"):
            assert not is_given(getattr(s, name)), f"{name} should be NOT_GIVEN"

    def test_given_fields(self):
        s = STTSettings(language="en", model="whisper-large")
        assert s.given_fields() == {"language": "en", "model": "whisper-large"}


# ---------------------------------------------------------------------------
# Integration: roundtrip from_mapping → apply_update
# ---------------------------------------------------------------------------


class TestRoundtrip:
    def test_from_mapping_then_apply_update(self):
        """Simulate the real flow: dict arrives via frame, gets converted, applied."""
        # Simulating current service state
        current = TTSSettings(model="eleven_flash_v2_5", voice="alice", language="en")
        current.extra = {"stability": 0.5, "speed": 1.0}

        # Incoming dict-based update
        raw = {"voice_id": "bob", "speed": 1.2}
        delta = TTSSettings.from_mapping(raw)

        changed = current.apply_update(delta)
        assert changed.keys() == {"voice", "speed"}
        assert changed["voice"] == "alice"
        assert changed["speed"] == 1.0
        assert current.voice == "bob"
        assert current.language == "en"
        assert current.extra["speed"] == 1.2
        assert current.extra["stability"] == 0.5

    def test_from_mapping_preserves_model(self):
        current = LLMSettings(model="gpt-4o", temperature=0.7)
        delta = LLMSettings.from_mapping({"model": "gpt-4o-mini", "temperature": 0.9})
        changed = current.apply_update(delta)
        assert changed.keys() == {"model", "temperature"}
        assert changed["model"] == "gpt-4o"
        assert current.model == "gpt-4o-mini"
        assert current.temperature == 0.9


# ---------------------------------------------------------------------------
# DeepgramSTTSettings: flat field apply_update
# ---------------------------------------------------------------------------


class TestDeepgramSTTSettingsApplyUpdate:
    def _make_store(self, **kwargs) -> DeepgramSTTSettings:
        """Helper to build a store-mode DeepgramSTTSettings."""
        defaults = dict(
            model="nova-3-general",
            language="en",
            interim_results=True,
            smart_format=False,
            punctuate=True,
            profanity_filter=True,
        )
        defaults.update(kwargs)
        return DeepgramSTTSettings(**defaults)

    def test_apply_update_merges_flat_fields_as_delta(self):
        """Only the given fields in the delta are merged."""
        current = self._make_store()
        assert current.punctuate is True

        delta = DeepgramSTTSettings(punctuate=False)
        changed = current.apply_update(delta)

        assert current.punctuate is False
        assert "punctuate" in changed
        # Other fields are untouched
        assert current.model == "nova-3-general"
        assert current.language == "en"

    def test_apply_update_model(self):
        """model field is updated directly."""
        current = self._make_store()
        assert current.model == "nova-3-general"

        delta = DeepgramSTTSettings(model="nova-2")
        changed = current.apply_update(delta)

        assert current.model == "nova-2"
        assert "model" in changed

    def test_apply_update_language(self):
        """language field is updated directly."""
        current = self._make_store()
        assert current.language == "en"

        delta = DeepgramSTTSettings(language="es")
        changed = current.apply_update(delta)

        assert current.language == "es"
        assert "language" in changed

    def test_apply_update_no_change(self):
        """Delta with same values should report no changes."""
        current = self._make_store()
        delta = DeepgramSTTSettings(punctuate=True)
        changed = current.apply_update(delta)
        assert changed == {}

    def test_apply_update_multiple_fields(self):
        """Multiple flat fields updated at once."""
        current = self._make_store()

        delta = DeepgramSTTSettings(model="nova-2", language="fr", punctuate=False)
        changed = current.apply_update(delta)

        assert current.model == "nova-2"
        assert current.language == "fr"
        assert current.punctuate is False
        assert changed.keys() == {"model", "language", "punctuate"}


class TestDeepgramSTTSettingsFromMapping:
    def test_known_flat_fields_mapped_directly(self):
        """Deepgram field names map directly to flat settings fields."""
        delta = DeepgramSTTSettings.from_mapping({"punctuate": False, "diarize": True})
        assert delta.punctuate is False
        assert delta.diarize is True

    def test_model_and_language_top_level(self):
        """model and language are top-level fields."""
        delta = DeepgramSTTSettings.from_mapping({"model": "nova-2", "language": "es"})
        assert delta.model == "nova-2"
        assert delta.language == "es"

    def test_unknown_keys_go_to_extra(self):
        """Keys that aren't declared fields go to extra."""
        delta = DeepgramSTTSettings.from_mapping({"unknown_param": 42})
        assert delta.extra == {"unknown_param": 42}

    def test_mixed_keys(self):
        """model + known Deepgram fields + unknown keys are routed correctly."""
        delta = DeepgramSTTSettings.from_mapping(
            {"model": "nova-2", "punctuate": False, "unknown": "val"}
        )
        assert delta.model == "nova-2"
        assert delta.punctuate is False
        assert delta.extra == {"unknown": "val"}

    def test_roundtrip_from_mapping_apply_update(self):
        """Simulate dict-style update: from_mapping -> apply_update."""
        current = DeepgramSTTSettings(
            model="nova-3-general",
            language="en",
            interim_results=True,
            punctuate=True,
            profanity_filter=True,
        )

        raw = {"punctuate": False, "diarize": True}
        delta = DeepgramSTTSettings.from_mapping(raw)
        changed = current.apply_update(delta)

        assert current.punctuate is False
        assert current.diarize is True
        # Unchanged fields stay put
        assert current.model == "nova-3-general"
        assert "punctuate" in changed

    def test_roundtrip_model_via_dict(self):
        """Dict update with model should change top-level model field."""
        current = DeepgramSTTSettings(
            model="nova-3-general",
            language="en",
        )

        raw = {"model": "nova-2"}
        delta = DeepgramSTTSettings.from_mapping(raw)
        changed = current.apply_update(delta)

        assert current.model == "nova-2"
        assert "model" in changed


# ---------------------------------------------------------------------------
# DeepgramSageMakerSTTSettings: smoke test that flat base is inherited
# ---------------------------------------------------------------------------


class TestDeepgramSageMakerSTTSettings:
    def test_inherits_flat_settings_behavior(self):
        """Smoke test: SageMaker settings inherit the flat base correctly."""
        store = DeepgramSageMakerSTTSettings(
            model="nova-3",
            language="en",
        )
        delta = DeepgramSageMakerSTTSettings(model="nova-2")
        changed = store.apply_update(delta)

        assert store.model == "nova-2"
        assert store.language == "en"
        assert "model" in changed


# ---------------------------------------------------------------------------
# DeepgramSTTService: settings initialization with extra syncing
# ---------------------------------------------------------------------------


class TestDeepgramSTTSettingsExtraSync:
    """Test that settings.extra values are synced to declared fields at init time."""

    def _make_service(self, **kwargs):
        with patch("pipecat.services.deepgram.stt.AsyncDeepgramClient"):
            return DeepgramSTTService(api_key="test-key", sample_rate=16000, **kwargs)

    def test_extra_synced_to_declared_field_at_init(self):
        """LiveOptions params that match declared fields are synced at init."""
        from pipecat.services.deepgram.stt import LiveOptions

        live_options = LiveOptions(numerals=True)

        svc = self._make_service(live_options=live_options)

        # 'numerals' is a declared DeepgramSTTSettings field,
        # so it should be promoted from extra to the declared field
        assert svc.settings.numerals is True
        assert "numerals" not in svc.settings.extra

    def test_declared_field_from_live_options(self):
        """LiveOptions fields that match DeepgramSTTSettings fields are applied."""
        from pipecat.services.deepgram.stt import LiveOptions

        live_options = LiveOptions(
            punctuate=False,
            diarize=True,
        )

        svc = self._make_service(live_options=live_options)

        # These should be in the declared fields
        assert svc.settings.punctuate is False
        assert svc.settings.diarize is True

    def test_sync_after_from_mapping_with_extra(self):
        """If we use from_mapping with keys matching declared fields, they sync."""
        # Simulate a dict-style update with both declared and undeclared keys
        raw_dict = {
            "diarize": True,  # matches declared field
            "punctuate": False,  # matches declared field
            "custom_param": "value",  # doesn't match - stays in extra
        }

        delta = DeepgramSTTSettings.from_mapping(raw_dict)

        # After from_mapping, declared fields should be set
        assert delta.diarize is True
        assert delta.punctuate is False
        # Unknown stays in extra
        assert delta.extra["custom_param"] == "value"

    def test_sync_promotes_extra_to_field_when_not_given(self):
        """Extra entries matching declared fields are promoted to those fields."""
        settings = DeepgramSTTSettings()
        # Populate extra with keys matching declared fields
        settings.extra = {"diarize": True, "punctuate": False, "unknown": "value"}

        # Before the service syncs them, the fields are NOT_GIVEN
        assert not is_given(settings.diarize)
        assert not is_given(settings.punctuate)

        svc = self._make_service(settings=settings)

        # Now the matching fields should be promoted
        assert svc.settings.diarize is True
        assert svc.settings.punctuate is False
        # And removed from extra
        assert "diarize" not in svc.settings.extra
        assert "punctuate" not in svc.settings.extra
        # Unknown stays
        assert svc.settings.extra["unknown"] == "value"

    def test_sync_doesnt_overwrite_already_set_field(self):
        """If a field is already set, extra shouldn't overwrite it."""
        settings = DeepgramSTTSettings(punctuate=True)
        # Try to put a different value in extra
        settings.extra = {"punctuate": False}

        svc = self._make_service(settings=settings)

        # The already-set field should win
        assert svc.settings.punctuate is True
        # extra entry should still be removed to avoid confusion
        assert "punctuate" not in svc.settings.extra

    @pytest.mark.asyncio
    async def test_connect_uses_synced_settings(self):
        """The connection uses the values synced from LiveOptions."""
        from pipecat.services.deepgram.stt import LiveOptions

        live_options = LiveOptions(
            model="nova-2",
            language="es",
            punctuate=True,
            diarize=False,
        )

        [kwargs] = await _deepgram_connects(live_options=live_options)

        # All should appear in connect kwargs
        assert kwargs["model"] == "nova-2"
        assert kwargs["language"] == "es"
        assert kwargs["punctuate"] == "true"
        assert kwargs["diarize"] == "false"

    @pytest.mark.asyncio
    async def test_connect_serializes_language_enum_to_value(self):
        """A Language member serializes to its code, not its enum name."""
        [kwargs] = await _deepgram_connects(
            settings=DeepgramSTTService.Settings(language=Language.EN)
        )

        assert kwargs["language"] == "en"

    @pytest.mark.asyncio
    async def test_connect_serializes_regional_language_enum(self):
        """Regional members keep the exact code, which differs from the member name."""
        [kwargs] = await _deepgram_connects(
            settings=DeepgramSTTService.Settings(language=Language.ES_MX)
        )

        assert kwargs["language"] == "es-MX"

    @pytest.mark.asyncio
    async def test_connect_passes_through_unrecognized_language(self):
        """A language code with no matching Language member is forwarded as given."""
        [kwargs] = await _deepgram_connects(
            settings=DeepgramSTTService.Settings(language="en-XX-custom")
        )

        assert kwargs["language"] == "en-XX-custom"

    @pytest.mark.asyncio
    async def test_unknown_params_stay_in_extra_and_appear_in_kwargs(self):
        """Unknown params (not matching fields) stay in extra and get forwarded."""
        from pipecat.services.deepgram.stt import LiveOptions

        # 'numerals' is now a declared field; 'custom_param' is not
        live_options = LiveOptions(numerals=True, custom_param="test")

        svc = self._make_service(live_options=live_options)

        # 'numerals' is a declared field, so it should be promoted
        assert svc.settings.numerals is True
        # 'custom_param' is unknown, so it stays in extra
        assert svc.settings.extra["custom_param"] == "test"

        # Both forwarded to kwargs
        [kwargs] = await _deepgram_connects(live_options=live_options)
        assert kwargs["numerals"] == "true"
        assert kwargs["custom_param"] == "test"


# ---------------------------------------------------------------------------
# DeepgramSTTSettings.version: pinning a model version
# ---------------------------------------------------------------------------


class TestDeepgramVersionSetting:
    """Test that `version` reaches Deepgram as a request parameter."""

    async def _sagemaker_query_string(self, **kwargs) -> str:
        """Run a SageMaker service and return the query string it connects with."""
        client = MagicMock(is_active=False, start_session=AsyncMock())
        with patch(
            "pipecat.services.deepgram.sagemaker.stt.SageMakerBidiClient", return_value=client
        ) as client_cls:
            svc = DeepgramSageMakerSTTService(
                endpoint_name="test-endpoint", region="us-east-1", sample_rate=16000, **kwargs
            )
            await run_test(svc, frames_to_send=[SleepFrame(0.05)])
        return client_cls.call_args.kwargs["model_query_string"]

    @pytest.mark.asyncio
    async def test_version_omitted_by_default(self):
        """Without a version, the parameter is left off so Deepgram picks the default."""
        [kwargs] = await _deepgram_connects()
        assert "version" not in kwargs

    @pytest.mark.asyncio
    async def test_version_forwarded_when_set(self):
        [kwargs] = await _deepgram_connects(
            settings=DeepgramSTTService.Settings(version="2021-03-17.0")
        )

        assert kwargs["version"] == "2021-03-17.0"

    @pytest.mark.asyncio
    async def test_version_forwarded_from_extra(self):
        """A version passed through `extra` is promoted to the declared field."""
        [kwargs] = await _deepgram_connects(
            settings=DeepgramSTTService.Settings(extra={"version": "2021-03-17.0"})
        )

        assert kwargs["version"] == "2021-03-17.0"

    @pytest.mark.asyncio
    async def test_version_updated_by_delta(self):
        """A settings delta repins the version without disturbing other fields."""
        connects = await _deepgram_connects(
            [STTUpdateSettingsFrame(delta=DeepgramSTTSettings(version="2024-01-09.0"))],
            settings=DeepgramSTTService.Settings(version="2021-03-17.0"),
        )

        assert connects[-1]["version"] == "2024-01-09.0"
        assert connects[-1]["model"] == "nova-3-general"

    @pytest.mark.asyncio
    async def test_version_updated_from_extra_at_runtime(self):
        """A runtime update passing version through `extra` still repins it."""
        delta = DeepgramSTTSettings(extra={"version": "2024-01-09.0"})
        connects = await _deepgram_connects([STTUpdateSettingsFrame(delta=delta)])

        assert connects[-1]["version"] == "2024-01-09.0"

    @pytest.mark.asyncio
    async def test_sagemaker_version_omitted_by_default(self):
        assert "version" not in await self._sagemaker_query_string()

    @pytest.mark.asyncio
    async def test_sagemaker_version_forwarded_when_set(self):
        query_string = await self._sagemaker_query_string(
            settings=DeepgramSageMakerSTTSettings(version="2021-03-17.0")
        )

        assert "version=2021-03-17.0" in query_string


# ---------------------------------------------------------------------------
# OpenAIRealtimeLLMSettings: apply_update with bidirectional sync
# ---------------------------------------------------------------------------


class TestOpenAIRealtimeSettingsApplyUpdate:
    def _make_store(self, **kwargs) -> OpenAIRealtimeLLMSettings:
        """Helper to build a store-mode OpenAIRealtimeLLMSettings."""
        defaults = dict(
            model="gpt-realtime-1.5",
            system_instruction=None,
            temperature=None,
            max_tokens=None,
            top_p=None,
            top_k=None,
            frequency_penalty=None,
            presence_penalty=None,
            seed=None,
            filter_incomplete_user_turns=False,
            user_turn_completion_config=None,
            session_properties=events.SessionProperties(),
        )
        defaults.update(kwargs)
        return OpenAIRealtimeLLMSettings(**defaults)

    def test_top_level_model_syncs_to_sp(self):
        """Updating top-level model should propagate to session_properties.model."""
        store = self._make_store()
        delta = OpenAIRealtimeLLMSettings(model="gpt-realtime-2.0")
        changed = store.apply_update(delta)

        assert "model" in changed
        assert store.model == "gpt-realtime-2.0"
        assert store.session_properties.model == "gpt-realtime-2.0"

    def test_top_level_system_instruction_syncs_to_sp(self):
        """Updating top-level system_instruction should propagate to session_properties.instructions."""
        store = self._make_store()
        delta = OpenAIRealtimeLLMSettings(system_instruction="Be helpful.")
        changed = store.apply_update(delta)

        assert "system_instruction" in changed
        assert store.system_instruction == "Be helpful."
        assert store.session_properties.instructions == "Be helpful."

    def test_sp_replaces_wholesale(self):
        """session_properties in delta replaces the entire stored SP."""
        store = self._make_store(
            session_properties=events.SessionProperties(
                output_modalities=["audio", "text"],
                instructions="Old instructions.",
            ),
            system_instruction="Old instructions.",
        )

        new_sp = events.SessionProperties(output_modalities=["text"])
        delta = OpenAIRealtimeLLMSettings(session_properties=new_sp)
        changed = store.apply_update(delta)

        assert "session_properties" in changed
        assert store.session_properties.output_modalities == ["text"]
        # Fields not in the new SP become None (wholesale replacement)
        # But model is synced from top-level
        assert store.session_properties.model == "gpt-realtime-1.5"

    def test_sp_model_syncs_to_top_level(self):
        """session_properties.model should sync to top-level model."""
        store = self._make_store()
        new_sp = events.SessionProperties(model="gpt-realtime-2.0")
        delta = OpenAIRealtimeLLMSettings(session_properties=new_sp)
        changed = store.apply_update(delta)

        assert "model" in changed
        assert store.model == "gpt-realtime-2.0"
        assert store.session_properties.model == "gpt-realtime-2.0"

    def test_sp_instructions_syncs_to_top_level(self):
        """session_properties.instructions should sync to top-level system_instruction."""
        store = self._make_store()
        new_sp = events.SessionProperties(instructions="New instructions.")
        delta = OpenAIRealtimeLLMSettings(session_properties=new_sp)
        changed = store.apply_update(delta)

        assert "system_instruction" in changed
        assert store.system_instruction == "New instructions."
        assert store.session_properties.instructions == "New instructions."

    def test_top_level_model_takes_precedence_over_sp_model(self):
        """When both model and session_properties.model are in the delta, top-level wins."""
        store = self._make_store()
        new_sp = events.SessionProperties(model="sp-model")
        delta = OpenAIRealtimeLLMSettings(model="top-model", session_properties=new_sp)
        store.apply_update(delta)

        assert store.model == "top-model"
        assert store.session_properties.model == "top-model"

    def test_top_level_si_takes_precedence_over_sp_instructions(self):
        """When both system_instruction and SP.instructions are in delta, top-level wins."""
        store = self._make_store()
        new_sp = events.SessionProperties(instructions="sp instructions")
        delta = OpenAIRealtimeLLMSettings(
            system_instruction="top instructions",
            session_properties=new_sp,
        )
        store.apply_update(delta)

        assert store.system_instruction == "top instructions"
        assert store.session_properties.instructions == "top instructions"

    def test_non_synced_field_update_does_not_affect_sp(self):
        """Updating a non-synced field like temperature shouldn't touch session_properties."""
        store = self._make_store(
            session_properties=events.SessionProperties(instructions="Keep me."),
            system_instruction="Keep me.",
        )
        original_sp = store.session_properties

        delta = OpenAIRealtimeLLMSettings(temperature=0.5)
        changed = store.apply_update(delta)

        assert "temperature" in changed
        assert store.temperature == 0.5
        # SP should be untouched (same object)
        assert store.session_properties is original_sp
        assert store.session_properties.instructions == "Keep me."


class TestOpenAIRealtimeSessionProperties:
    def _transcription(self, transcription: events.InputAudioTranscription):
        """The input transcription a service built with *transcription* keeps."""
        session_properties = events.SessionProperties(
            audio=events.AudioConfiguration(input=events.AudioInput(transcription=transcription))
        )
        svc = OpenAIRealtimeLLMService(
            api_key="test",
            settings=OpenAIRealtimeLLMService.Settings(session_properties=session_properties),
        )
        return svc.settings.session_properties.audio.input.transcription

    def test_realtime_whisper_prompt_is_omitted(self):
        """gpt-realtime-whisper, the default model, does not support a prompt."""
        transcription = events.InputAudioTranscription(prompt="Keywords: metoprolol")

        assert self._transcription(transcription).prompt is None

    def test_supported_transcription_model_keeps_prompt(self):
        """Other input transcription models can keep prompt settings."""
        transcription = events.InputAudioTranscription(
            model="gpt-4o-transcribe", prompt="Keywords: metoprolol"
        )

        assert self._transcription(transcription).prompt == "Keywords: metoprolol"


# ---------------------------------------------------------------------------
# OpenAIRealtimeLLMSettings: from_mapping
# ---------------------------------------------------------------------------


class TestOpenAIRealtimeSettingsFromMapping:
    def test_sp_keys_route_to_session_properties(self):
        """SessionProperties fields (instructions, audio, etc.) route into nested SP."""
        delta = OpenAIRealtimeLLMSettings.from_mapping(
            {"instructions": "Be concise.", "output_modalities": ["text"]}
        )
        assert is_given(delta.session_properties)
        assert delta.session_properties.instructions == "Be concise."
        assert delta.session_properties.output_modalities == ["text"]

    def test_model_routes_to_top_level(self):
        """model should go to the top-level field, not session_properties."""
        delta = OpenAIRealtimeLLMSettings.from_mapping({"model": "gpt-realtime-2.0"})
        assert delta.model == "gpt-realtime-2.0"
        # No session_properties should be created since no SP keys were present
        assert not is_given(delta.session_properties)

    def test_unknown_keys_go_to_extra(self):
        """Unrecognized keys should land in extra."""
        delta = OpenAIRealtimeLLMSettings.from_mapping({"unknown_param": 42})
        assert not is_given(delta.model)
        assert not is_given(delta.session_properties)
        assert delta.extra == {"unknown_param": 42}

    def test_mixed_keys(self):
        """model + SP keys + unknown keys are routed correctly."""
        delta = OpenAIRealtimeLLMSettings.from_mapping(
            {
                "model": "gpt-realtime-2.0",
                "instructions": "Be helpful.",
                "unknown": "val",
            }
        )
        assert delta.model == "gpt-realtime-2.0"
        assert is_given(delta.session_properties)
        assert delta.session_properties.instructions == "Be helpful."
        assert delta.extra == {"unknown": "val"}

    def test_roundtrip_from_mapping_apply_update(self):
        """Simulate dict-style update: from_mapping -> apply_update."""
        store = OpenAIRealtimeLLMSettings(
            model="gpt-realtime-1.5",
            system_instruction=None,
            temperature=None,
            max_tokens=None,
            top_p=None,
            top_k=None,
            frequency_penalty=None,
            presence_penalty=None,
            seed=None,
            filter_incomplete_user_turns=False,
            user_turn_completion_config=None,
            session_properties=events.SessionProperties(),
        )

        raw = {"instructions": "Be concise.", "output_modalities": ["text"]}
        delta = OpenAIRealtimeLLMSettings.from_mapping(raw)
        changed = store.apply_update(delta)

        assert "session_properties" in changed
        assert store.session_properties.instructions == "Be concise."
        assert store.session_properties.output_modalities == ["text"]
        assert store.system_instruction == "Be concise."


# ---------------------------------------------------------------------------
# GrokRealtimeLLMSettings: apply_update
# ---------------------------------------------------------------------------


class TestGrokRealtimeSettingsApplyUpdate:
    def _make_store(self, **kwargs) -> GrokRealtimeLLMSettings:
        """Helper to build a store-mode GrokRealtimeLLMSettings."""
        defaults = dict(
            model=None,
            system_instruction=None,
            temperature=None,
            max_tokens=None,
            top_p=None,
            top_k=None,
            frequency_penalty=None,
            presence_penalty=None,
            seed=None,
            filter_incomplete_user_turns=False,
            user_turn_completion_config=None,
            session_properties=grok_events.SessionProperties(),
        )
        defaults.update(kwargs)
        return GrokRealtimeLLMSettings(**defaults)

    def test_top_level_system_instruction_syncs_to_sp(self):
        """Updating top-level system_instruction should propagate to session_properties.instructions."""
        store = self._make_store()
        delta = GrokRealtimeLLMSettings(system_instruction="Be helpful.")
        changed = store.apply_update(delta)

        assert "system_instruction" in changed
        assert store.system_instruction == "Be helpful."
        assert store.session_properties.instructions == "Be helpful."

    def test_sp_replaces_wholesale(self):
        """session_properties in delta replaces the entire stored SP."""
        store = self._make_store(
            session_properties=grok_events.SessionProperties(
                voice="Rex",
                instructions="Old instructions.",
            ),
            system_instruction="Old instructions.",
        )

        new_sp = grok_events.SessionProperties(voice="Sal")
        delta = GrokRealtimeLLMSettings(session_properties=new_sp)
        changed = store.apply_update(delta)

        assert "session_properties" in changed
        assert store.session_properties.voice == "Sal"
        # instructions is synced from top-level system_instruction
        assert store.session_properties.instructions == "Old instructions."

    def test_sp_instructions_syncs_to_top_level(self):
        """session_properties.instructions should sync to top-level system_instruction."""
        store = self._make_store()
        new_sp = grok_events.SessionProperties(instructions="New instructions.")
        delta = GrokRealtimeLLMSettings(session_properties=new_sp)
        changed = store.apply_update(delta)

        assert "system_instruction" in changed
        assert store.system_instruction == "New instructions."
        assert store.session_properties.instructions == "New instructions."

    def test_top_level_si_takes_precedence_over_sp_instructions(self):
        """When both system_instruction and SP.instructions are in delta, top-level wins."""
        store = self._make_store()
        new_sp = grok_events.SessionProperties(instructions="sp instructions")
        delta = GrokRealtimeLLMSettings(
            system_instruction="top instructions",
            session_properties=new_sp,
        )
        store.apply_update(delta)

        assert store.system_instruction == "top instructions"
        assert store.session_properties.instructions == "top instructions"

    def test_non_synced_field_update_does_not_affect_sp(self):
        """Updating a non-synced field like temperature shouldn't touch session_properties."""
        store = self._make_store(
            session_properties=grok_events.SessionProperties(instructions="Keep me."),
            system_instruction="Keep me.",
        )
        original_sp = store.session_properties

        delta = GrokRealtimeLLMSettings(temperature=0.5)
        changed = store.apply_update(delta)

        assert "temperature" in changed
        assert store.temperature == 0.5
        # SP should be untouched (same object)
        assert store.session_properties is original_sp
        assert store.session_properties.instructions == "Keep me."


# ---------------------------------------------------------------------------
# GrokRealtimeLLMSettings: from_mapping
# ---------------------------------------------------------------------------


class TestGrokRealtimeSettingsFromMapping:
    def test_sp_keys_route_to_session_properties(self):
        """SessionProperties fields (instructions, voice, etc.) route into nested SP."""
        delta = GrokRealtimeLLMSettings.from_mapping(
            {"instructions": "Be concise.", "voice": "Rex"}
        )
        assert is_given(delta.session_properties)
        assert delta.session_properties.instructions == "Be concise."
        assert delta.session_properties.voice == "Rex"

    def test_model_routes_to_top_level(self):
        """model should go to the top-level field, not session_properties."""
        delta = GrokRealtimeLLMSettings.from_mapping({"model": "some-model"})
        assert delta.model == "some-model"
        # No session_properties should be created since no SP keys were present
        assert not is_given(delta.session_properties)

    def test_unknown_keys_go_to_extra(self):
        """Unrecognized keys should land in extra."""
        delta = GrokRealtimeLLMSettings.from_mapping({"unknown_param": 42})
        assert not is_given(delta.model)
        assert not is_given(delta.session_properties)
        assert delta.extra == {"unknown_param": 42}

    def test_mixed_keys(self):
        """model + SP keys + unknown keys are routed correctly."""
        delta = GrokRealtimeLLMSettings.from_mapping(
            {
                "model": "some-model",
                "instructions": "Be helpful.",
                "unknown": "val",
            }
        )
        assert delta.model == "some-model"
        assert is_given(delta.session_properties)
        assert delta.session_properties.instructions == "Be helpful."
        assert delta.extra == {"unknown": "val"}

    def test_roundtrip_from_mapping_apply_update(self):
        """Simulate dict-style update: from_mapping -> apply_update."""
        store = GrokRealtimeLLMSettings(
            model=None,
            system_instruction=None,
            temperature=None,
            max_tokens=None,
            top_p=None,
            top_k=None,
            frequency_penalty=None,
            presence_penalty=None,
            seed=None,
            filter_incomplete_user_turns=False,
            user_turn_completion_config=None,
            session_properties=grok_events.SessionProperties(),
        )

        raw = {"instructions": "Be concise.", "voice": "Eve"}
        delta = GrokRealtimeLLMSettings.from_mapping(raw)
        changed = store.apply_update(delta)

        assert "session_properties" in changed
        assert store.session_properties.instructions == "Be concise."
        assert store.session_properties.voice == "Eve"
        assert store.system_instruction == "Be concise."


# ---------------------------------------------------------------------------
# InworldRealtimeLLMSettings: apply_update with bidirectional sync
# ---------------------------------------------------------------------------


class TestInworldRealtimeSettingsApplyUpdate:
    def _make_store(self, **kwargs) -> InworldRealtimeLLMSettings:
        """Helper to build a store-mode InworldRealtimeLLMSettings."""
        defaults = dict(
            model="openai/gpt-4.1-nano",
            system_instruction=None,
            temperature=None,
            max_tokens=None,
            top_p=None,
            top_k=None,
            frequency_penalty=None,
            presence_penalty=None,
            seed=None,
            filter_incomplete_user_turns=False,
            user_turn_completion_config=None,
            session_properties=inworld_events.SessionProperties(),
        )
        defaults.update(kwargs)
        return InworldRealtimeLLMSettings(**defaults)

    def test_top_level_model_syncs_to_sp(self):
        """Updating top-level model should propagate to session_properties.model."""
        store = self._make_store()
        delta = InworldRealtimeLLMSettings(model="openai/gpt-4.1")
        changed = store.apply_update(delta)

        assert "model" in changed
        assert store.model == "openai/gpt-4.1"
        assert store.session_properties.model == "openai/gpt-4.1"

    def test_top_level_system_instruction_syncs_to_sp(self):
        """Updating top-level system_instruction should propagate to session_properties.instructions."""
        store = self._make_store()
        delta = InworldRealtimeLLMSettings(system_instruction="Be helpful.")
        changed = store.apply_update(delta)

        assert "system_instruction" in changed
        assert store.system_instruction == "Be helpful."
        assert store.session_properties.instructions == "Be helpful."

    def test_sp_replaces_wholesale(self):
        """session_properties in delta replaces the entire stored SP."""
        store = self._make_store(
            session_properties=inworld_events.SessionProperties(
                output_modalities=["audio", "text"],
                instructions="Old instructions.",
            ),
            system_instruction="Old instructions.",
        )

        new_sp = inworld_events.SessionProperties(output_modalities=["text"])
        delta = InworldRealtimeLLMSettings(session_properties=new_sp)
        changed = store.apply_update(delta)

        assert "session_properties" in changed
        assert store.session_properties.output_modalities == ["text"]
        # model is synced from top-level
        assert store.session_properties.model == "openai/gpt-4.1-nano"

    def test_sp_model_syncs_to_top_level(self):
        """session_properties.model should sync to top-level model."""
        store = self._make_store()
        new_sp = inworld_events.SessionProperties(model="openai/gpt-4.1")
        delta = InworldRealtimeLLMSettings(session_properties=new_sp)
        changed = store.apply_update(delta)

        assert "model" in changed
        assert store.model == "openai/gpt-4.1"
        assert store.session_properties.model == "openai/gpt-4.1"

    def test_sp_instructions_syncs_to_top_level(self):
        """session_properties.instructions should sync to top-level system_instruction."""
        store = self._make_store()
        new_sp = inworld_events.SessionProperties(instructions="New instructions.")
        delta = InworldRealtimeLLMSettings(session_properties=new_sp)
        changed = store.apply_update(delta)

        assert "system_instruction" in changed
        assert store.system_instruction == "New instructions."
        assert store.session_properties.instructions == "New instructions."

    def test_top_level_model_takes_precedence_over_sp_model(self):
        """When both model and session_properties.model are in the delta, top-level wins."""
        store = self._make_store()
        new_sp = inworld_events.SessionProperties(model="sp-model")
        delta = InworldRealtimeLLMSettings(model="top-model", session_properties=new_sp)
        store.apply_update(delta)

        assert store.model == "top-model"
        assert store.session_properties.model == "top-model"

    def test_top_level_si_takes_precedence_over_sp_instructions(self):
        """When both system_instruction and SP.instructions are in delta, top-level wins."""
        store = self._make_store()
        new_sp = inworld_events.SessionProperties(instructions="sp instructions")
        delta = InworldRealtimeLLMSettings(
            system_instruction="top instructions",
            session_properties=new_sp,
        )
        store.apply_update(delta)

        assert store.system_instruction == "top instructions"
        assert store.session_properties.instructions == "top instructions"

    def test_non_synced_field_update_does_not_affect_sp(self):
        """Updating a non-synced field like temperature shouldn't touch session_properties."""
        store = self._make_store(
            session_properties=inworld_events.SessionProperties(instructions="Keep me."),
            system_instruction="Keep me.",
        )
        original_sp = store.session_properties

        delta = InworldRealtimeLLMSettings(temperature=0.5)
        changed = store.apply_update(delta)

        assert "temperature" in changed
        assert store.temperature == 0.5
        # SP should be untouched (same object)
        assert store.session_properties is original_sp
        assert store.session_properties.instructions == "Keep me."


# ---------------------------------------------------------------------------
# InworldRealtimeLLMSettings: from_mapping
# ---------------------------------------------------------------------------


class TestInworldRealtimeSettingsFromMapping:
    def test_sp_keys_route_to_session_properties(self):
        """SessionProperties fields (instructions, output_modalities) route into nested SP."""
        delta = InworldRealtimeLLMSettings.from_mapping(
            {"instructions": "Be concise.", "output_modalities": ["text"]}
        )
        assert is_given(delta.session_properties)
        assert delta.session_properties.instructions == "Be concise."
        assert delta.session_properties.output_modalities == ["text"]

    def test_model_routes_to_top_level(self):
        """model should go to the top-level field, not session_properties."""
        delta = InworldRealtimeLLMSettings.from_mapping({"model": "openai/gpt-4.1"})
        assert delta.model == "openai/gpt-4.1"
        # No session_properties should be created since no SP keys were present
        assert not is_given(delta.session_properties)

    def test_unknown_keys_go_to_extra(self):
        """Unrecognized keys should land in extra."""
        delta = InworldRealtimeLLMSettings.from_mapping({"unknown_param": 42})
        assert not is_given(delta.model)
        assert not is_given(delta.session_properties)
        assert delta.extra == {"unknown_param": 42}

    def test_mixed_keys(self):
        """model + SP keys + unknown keys are routed correctly."""
        delta = InworldRealtimeLLMSettings.from_mapping(
            {
                "model": "openai/gpt-4.1",
                "instructions": "Be helpful.",
                "unknown": "val",
            }
        )
        assert delta.model == "openai/gpt-4.1"
        assert is_given(delta.session_properties)
        assert delta.session_properties.instructions == "Be helpful."
        assert delta.extra == {"unknown": "val"}

    def test_roundtrip_from_mapping_apply_update(self):
        """Simulate dict-style update: from_mapping -> apply_update."""
        store = InworldRealtimeLLMSettings(
            model="openai/gpt-4.1-nano",
            system_instruction=None,
            temperature=None,
            max_tokens=None,
            top_p=None,
            top_k=None,
            frequency_penalty=None,
            presence_penalty=None,
            seed=None,
            filter_incomplete_user_turns=False,
            user_turn_completion_config=None,
            session_properties=inworld_events.SessionProperties(),
        )

        raw = {"instructions": "Be concise.", "output_modalities": ["text"]}
        delta = InworldRealtimeLLMSettings.from_mapping(raw)
        changed = store.apply_update(delta)

        assert "session_properties" in changed
        assert store.session_properties.instructions == "Be concise."
        assert store.session_properties.output_modalities == ["text"]
        assert store.system_instruction == "Be concise."
