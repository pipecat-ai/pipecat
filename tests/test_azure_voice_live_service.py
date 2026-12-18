#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for Azure Voice Live service configuration."""

import io
from contextlib import contextmanager
from unittest.mock import patch

import pytest
from loguru import logger
from websockets.exceptions import ConnectionClosedError

from pipecat.adapters.llm.schemas.function_schema import FunctionSchema
from pipecat.adapters.llm.schemas.tools_schema import ToolsSchema
from pipecat.frames.frames import (
    EndFrame,
    InputAudioRawFrame,
    LLMContextFrame,
    LLMServiceMetadataFrame,
    LLMSetToolsFrame,
    LLMUpdateSettingsFrame,
    MetricsFrame,
    TTSAudioRawFrame,
)
from pipecat.metrics.metrics import LLMUsageMetricsData
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.services.azure.voice_live import events
from pipecat.services.azure.voice_live.llm import AzureVoiceLiveLLMService
from pipecat.tests.utils import run_test
from tests.azure_voice_live_helpers import (
    SESSION_CREATED,
    SESSION_UPDATED,
    VoiceLive,
    audio_delta,
    connected,
    session_properties,
    voice_live_service,
)


def _service(**kwargs) -> AzureVoiceLiveLLMService:
    return voice_live_service(**kwargs)


@contextmanager
def _warnings():
    """Collect the warnings logged inside the block."""
    sink = io.StringIO()
    handler_id = logger.add(sink, level="WARNING", format="{message}")
    try:
        yield sink
    finally:
        logger.remove(handler_id)


@pytest.mark.parametrize(
    "endpoint, expected",
    [
        (
            "https://my-resource.services.ai.azure.com",
            "wss://my-resource.services.ai.azure.com/voice-live/realtime",
        ),
        (
            "https://my-resource.services.ai.azure.com/",
            "wss://my-resource.services.ai.azure.com/voice-live/realtime",
        ),
        (
            "wss://my-resource.services.ai.azure.com/voice-live/realtime",
            "wss://my-resource.services.ai.azure.com/voice-live/realtime",
        ),
        (
            "my-resource.services.ai.azure.com",
            "wss://my-resource.services.ai.azure.com/voice-live/realtime",
        ),
        (
            "https://my-resource.cognitiveservices.azure.com",
            "wss://my-resource.cognitiveservices.azure.com/voice-live/realtime",
        ),
        (
            "ws://my-resource.services.ai.azure.com",
            "wss://my-resource.services.ai.azure.com/voice-live/realtime",
        ),
        (
            "HTTPS://my-resource.services.ai.azure.com",
            "wss://my-resource.services.ai.azure.com/voice-live/realtime",
        ),
        (
            "WSS://my-resource.services.ai.azure.com/voice-live/realtime",
            "wss://my-resource.services.ai.azure.com/voice-live/realtime",
        ),
    ],
)
def test_endpoint_is_normalized_to_a_websocket_url(endpoint, expected):
    """The portal shows an https resource endpoint, not the realtime URL."""
    assert _service(endpoint=endpoint).base_url == expected


def test_credentials_are_required():
    with pytest.raises(ValueError):
        AzureVoiceLiveLLMService(endpoint="https://my-resource.services.ai.azure.com")


def test_token_provider_is_accepted_without_an_api_key():
    async def provider() -> str:
        return "token"

    service = AzureVoiceLiveLLMService(
        endpoint="https://my-resource.services.ai.azure.com",
        token_provider=provider,
    )

    assert service.api_key is None


def test_the_default_session_speaks_with_an_azure_voice():
    service = _service()

    assert service.settings.model == "gpt-4o-mini"
    voice = session_properties(service).voice
    assert isinstance(voice, events.AzureStandardVoice)
    assert voice.name == "en-US-Ava:DragonHDLatestNeural"


def test_azure_realtime_is_left_to_pick_its_own_voice():
    """`azure-realtime` rejects Azure standard voices and picks a native one when none is sent."""
    service = _service(settings=AzureVoiceLiveLLMService.Settings(model="azure-realtime"))

    assert session_properties(service).voice is None


@pytest.mark.parametrize(
    "session_kwargs, manual",
    [
        ({}, False),
        ({"turn_detection": None}, True),
        ({"turn_detection": False}, True),
        ({"turn_detection": events.TurnDetection(type="azure_semantic_vad")}, False),
    ],
    ids=["unset", "none", "false", "configured"],
)
def test_manual_mode_matches_what_the_session_update_sends(session_kwargs, manual):
    """The service and the wire have to agree on who is detecting turns.

    An unset ``turn_detection`` is omitted from the session update, leaving
    Voice Live's own VAD running, so it is not manual mode. In manual mode the
    service proposes no turns, so it recommends no turn strategies.
    """
    service = _service(session=events.SessionProperties(**session_kwargs))
    session = session_properties(service)
    dump = events.SessionUpdateEvent(session=session.model_copy()).model_dump(exclude_none=True)
    wire_disables_detection = (
        "turn_detection" in dump["session"] and not (dump["session"]["turn_detection"])
    )

    assert (service.service_metadata_frame().user_turn_strategies is None) is manual
    assert wire_disables_detection is manual


@pytest.mark.asyncio
async def test_a_model_update_is_reported_as_unsupported():
    """The model is fixed by the connection URL, so an update can't take effect."""
    async with connected(_service()) as live:
        with _warnings() as warnings:
            await live.send(
                LLMUpdateSettingsFrame(
                    delta=AzureVoiceLiveLLMService.Settings.from_mapping({"model": "gpt-realtime"})
                )
            )

        assert "model" in warnings.getvalue()
        assert live.socket.sent == []


@pytest.mark.parametrize(
    "modalities, sends_voice",
    [(["text", "audio"], True), (["text"], False)],
    ids=["audio", "text-only"],
)
@pytest.mark.asyncio
async def test_a_text_only_session_update_leaves_out_the_voice(modalities, sends_voice):
    """Voice Live rejects a repeated update naming a voice when audio is off."""
    service = _service(
        session=events.SessionProperties(
            modalities=modalities,
            voice=events.AzureStandardVoice(name="en-US-Ava:DragonHDLatestNeural"),
            input_audio_transcription=None,
        )
    )
    async with connected(service, session_ready=False) as live:
        await live.socket.feed(SESSION_CREATED)

        (update,) = live.socket.of_type("session.update")
        assert ("voice" in update["session"]) is sends_voice
        assert session_properties(service).voice is not None


@pytest.mark.asyncio
async def test_a_model_given_in_settings_selects_the_connection_model():
    """The connection URL picks the model, so a model set only in settings must reach it."""
    service = _service(settings=AzureVoiceLiveLLMService.Settings(model="gpt-realtime"))

    async with connected(service, session_ready=False) as live:
        ((uri, _),) = live.connections
        assert "model=gpt-realtime" in uri


@pytest.mark.parametrize(
    "output_rate, expected_format",
    [(8000, "pcm16_8000hz"), (16000, "pcm16_16000hz"), (24000, "pcm16")],
)
@pytest.mark.asyncio
async def test_output_sample_rate_selects_the_matching_format(output_rate, expected_format):
    """Voice Live picks the output rate through the format, not a rate field."""
    service = _service()

    async with connected(
        service, audio_in_sample_rate=16000, audio_out_sample_rate=output_rate
    ) as live:
        await live.socket.feed(audio_delta())

        assert session_properties(service).output_audio_format == expected_format
        (audio,) = live.of_types(TTSAudioRawFrame)
        assert audio.sample_rate == output_rate


@pytest.mark.asyncio
async def test_a_g711_output_format_is_replaced_with_a_warning():
    """Output frames carry PCM, so the transport's rate decides the format."""
    service = _service(session=events.SessionProperties(output_audio_format="g711_ulaw"))

    with _warnings() as warnings:
        async with connected(
            service, session_ready=False, audio_in_sample_rate=8000, audio_out_sample_rate=8000
        ):
            pass

    assert "g711_ulaw" in warnings.getvalue()
    assert session_properties(service).output_audio_format == "pcm16_8000hz"


@pytest.mark.asyncio
async def test_unsupported_output_sample_rate_falls_back_to_24khz():
    service = _service()

    async with connected(service, audio_in_sample_rate=16000, audio_out_sample_rate=44100) as live:
        await live.socket.feed(audio_delta())

        assert session_properties(service).output_audio_format == "pcm16"
        (audio,) = live.of_types(TTSAudioRawFrame)
        assert audio.sample_rate == 24000


@pytest.mark.asyncio
async def test_input_sample_rate_is_sent_as_configured():
    service = _service()

    async with connected(
        service, session_ready=False, audio_in_sample_rate=8000, audio_out_sample_rate=24000
    ) as live:
        await live.socket.feed(SESSION_CREATED)

        (update,) = live.socket.of_type("session.update")
        assert update["session"]["input_audio_format"] == "pcm16"
        assert update["session"]["input_audio_sampling_rate"] == 8000


@pytest.mark.asyncio
async def test_a_g711_input_format_is_replaced_with_a_warning():
    """Input frames carry PCM, whatever format the session properties name."""
    service = _service(
        session=events.SessionProperties(
            input_audio_format="g711_ulaw", input_audio_transcription=None
        )
    )

    with _warnings() as warnings:
        async with connected(
            service, session_ready=False, audio_in_sample_rate=8000, audio_out_sample_rate=8000
        ):
            pass

    assert "g711_ulaw" in warnings.getvalue()
    assert session_properties(service).input_audio_format == "pcm16"


@pytest.mark.parametrize(
    "session, warns",
    [
        (None, False),
        (events.SessionProperties(voice=events.AzureStandardVoice(name="en-US-Andrew")), True),
        (events.SessionProperties(input_audio_transcription=None), False),
        (
            events.SessionProperties(
                input_audio_transcription=events.InputAudioTranscription(model="azure-speech")
            ),
            False,
        ),
    ],
    ids=["defaults", "left-out", "explicitly-disabled", "configured"],
)
def test_session_properties_without_transcription_warn(session, warns):
    """The caller's turns reach the context only as transcripts."""
    with _warnings() as warnings:
        _service(session=session)

    assert ("input_audio_transcription" in warnings.getvalue()) is warns


@pytest.mark.asyncio
async def test_a_session_update_without_transcription_warns():
    async with connected(_service()) as live:
        with _warnings() as warnings:
            await live.send(
                LLMUpdateSettingsFrame(
                    delta=AzureVoiceLiveLLMService.Settings(
                        session_properties=events.SessionProperties(modalities=["text", "audio"])
                    )
                )
            )

    assert "input_audio_transcription" in warnings.getvalue()


def test_settings_from_mapping_routes_session_keys():
    """Plain dicts of session keys land in session_properties, not extra."""
    settings = AzureVoiceLiveLLMService.Settings.from_mapping(
        {"model": "gpt-realtime", "temperature": 0.7, "modalities": ["audio"]}
    )

    assert settings.model == "gpt-realtime"
    assert isinstance(settings.session_properties, events.SessionProperties)
    assert settings.session_properties.modalities == ["audio"]
    assert not settings.extra


@pytest.mark.asyncio
async def test_a_failed_disconnect_still_lets_the_service_send():
    """Sends are dropped while disconnecting, so a disconnect that fails must not mute the service."""
    async with connected(_service()) as live:
        live.socket.close_error = RuntimeError("close failed")
        await live.send(EndFrame())

        await live.service.send_client_event(events.InputAudioBufferClearEvent())

        assert live.socket.kinds() == ["input_audio_buffer.clear"]


@pytest.mark.parametrize(
    "error", [None, ConnectionClosedError(None, None)], ids=["clean-close", "error-close"]
)
@pytest.mark.asyncio
async def test_a_lost_connection_is_reported_once_as_permanent(error):
    """Without its connection the service can't respond; the unusable policy decides next."""
    async with connected(_service()) as live:
        live.socket.end(error)
        await live.wait_for(lambda: bool(live.errors))

        await live.service.send_client_event(events.InputAudioBufferClearEvent())

        assert len(live.errors) == 1
        assert not live.service.is_usable
        # The lost connection is dropped, so nothing more is sent on it.
        assert live.socket.sent == []


@pytest.mark.asyncio
async def test_a_failed_connect_is_reported_as_permanent():
    """Without a connection the service can't respond; the unusable policy decides next."""
    service = _service()

    async with connected(
        service, connect_error=TimeoutError("timed out during opening handshake")
    ) as live:
        assert len(live.errors) == 1
        assert not service.is_usable


@pytest.mark.asyncio
async def test_closing_the_connection_itself_reports_nothing():
    async with connected(_service()) as live:
        await live.send(EndFrame())

        assert live.errors == []
        assert live.service.is_usable


@pytest.mark.asyncio
async def test_sending_on_a_closed_connection_reports_nothing():
    """The receive loop reports the lost connection; each send would report it again."""
    async with connected(_service()) as live:
        live.socket.send_error = ConnectionClosedError(None, None)

        await live.service.send_client_event(events.InputAudioBufferClearEvent())

        assert live.errors == []


@pytest.mark.asyncio
async def test_reset_conversation_before_any_context_is_a_no_op():
    async with connected(_service()) as live:
        await live.service.reset_conversation()

        assert len(live.connections) == 1
        assert live.socket.sent == []


@pytest.mark.asyncio
async def test_reset_conversation_sends_the_history_to_the_new_session():
    async with connected(_service()) as live:
        await live.start_conversation(LLMContext([{"role": "user", "content": "remember this"}]))

        await live.service.reset_conversation()
        assert len(live.connections) == 2
        await live.socket.feed(SESSION_UPDATED)

        assert live.socket.user_texts() == ["remember this"]
        assert len(live.socket.of_type("response.create")) == 1


def test_session_properties_in_an_update_set_the_top_level_fields():
    """``session_properties`` replaces the stored one, and its values reach the top level."""
    settings = _service().settings
    assert isinstance(settings, AzureVoiceLiveLLMService.Settings)

    changed = settings.apply_update(
        AzureVoiceLiveLLMService.Settings(
            session_properties=events.SessionProperties(
                model="gpt-realtime", instructions="Be brief."
            )
        )
    )

    assert settings.model == "gpt-realtime"
    assert settings.system_instruction == "Be brief."
    assert {"model", "system_instruction"} <= changed.keys()


def test_top_level_fields_win_over_session_properties_in_the_same_update():
    settings = _service().settings
    assert isinstance(settings, AzureVoiceLiveLLMService.Settings)

    settings.apply_update(
        AzureVoiceLiveLLMService.Settings(
            system_instruction="Top level.",
            session_properties=events.SessionProperties(instructions="Session."),
        )
    )

    assert settings.system_instruction == "Top level."
    assert isinstance(settings.session_properties, events.SessionProperties)
    assert settings.session_properties.instructions == "Top level."


@pytest.mark.asyncio
async def test_a_response_asked_for_before_the_session_is_ready_waits_for_it():
    """Voice Live applies the first session.update before it can answer."""
    async with connected(_service(), session_ready=False) as live:
        await live.send(LLMContextFrame(context=LLMContext([{"role": "user", "content": "Hello"}])))
        assert live.socket.of_type("response.create") == []

        await live.socket.feed(SESSION_UPDATED)

        assert len(live.socket.of_type("response.create")) == 1


@pytest.mark.parametrize("use_token_provider", [False, True], ids=["api-key", "token-provider"])
@pytest.mark.asyncio
async def test_connect_authenticates_with_the_configured_credential(use_token_provider):
    async def token_provider():
        return "entra-token"

    if use_token_provider:
        service = AzureVoiceLiveLLMService(
            endpoint="https://my-resource.services.ai.azure.com", token_provider=token_provider
        )
    else:
        service = _service()

    async with connected(service, session_ready=False) as live:
        ((_, headers),) = live.connections

    if use_token_provider:
        assert headers == {"Authorization": "Bearer entra-token"}
    else:
        assert headers == {"api-key": "test-key"}


@pytest.mark.asyncio
async def test_frames_reach_voice_live_and_pass_through():
    """Audio is streamed and a tools update is sent as a session update; every frame
    continues downstream."""
    service = _service()
    live = VoiceLive(service)

    tools = ToolsSchema(
        standard_tools=[
            FunctionSchema(
                name="get_current_weather",
                description="Get the weather.",
                properties={},
                required=[],
            )
        ]
    )
    audio = InputAudioRawFrame(audio=b"\x00\x00" * 1600, sample_rate=16000, num_channels=1)

    with patch("pipecat.services.azure.voice_live.llm.websocket_connect", live.connect):
        await run_test(
            service,
            frames_to_send=[audio, LLMSetToolsFrame(tools=tools)],
            expected_down_frames=[LLMServiceMetadataFrame, InputAudioRawFrame, LLMSetToolsFrame],
        )

    assert "input_audio_buffer.append" in live.socket.kinds()
    assert "session.update" in live.socket.kinds()


@pytest.mark.asyncio
async def test_response_done_reports_cached_and_audio_tokens():
    async with connected(_service(), enable_usage_metrics=True) as live:
        await live.socket.feed(
            {
                "type": "response.done",
                "event_id": "ev_done",
                "response": {
                    "id": "resp_1",
                    "status": "completed",
                    "usage": {
                        "total_tokens": 1500,
                        "input_tokens": 1200,
                        "output_tokens": 300,
                        "input_token_details": {
                            "cached_tokens": 1000,
                            "text_tokens": 400,
                            "audio_tokens": 800,
                        },
                        "output_token_details": {"text_tokens": 60, "audio_tokens": 240},
                    },
                },
            }
        )

        [tokens] = [
            data.value
            for frame in live.of_types(MetricsFrame)
            for data in frame.data
            if isinstance(data, LLMUsageMetricsData)
        ]
    assert (tokens.prompt_tokens, tokens.completion_tokens, tokens.total_tokens) == (
        1200,
        300,
        1500,
    )
    assert tokens.cache_read_input_tokens == 1000
    assert tokens.input_audio_tokens == 800
    assert tokens.output_audio_tokens == 240
