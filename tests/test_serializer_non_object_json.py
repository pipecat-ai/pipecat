"""Non-object JSON text frames are ignored by the telephony serializers.

The transport's receive loop ends the call on any exception, so a valid JSON
value that is not an object must not reach the serializers' ``.get()`` calls.
"""

import pytest
from loguru import logger

from pipecat.serializers.exotel import ExotelFrameSerializer
from pipecat.serializers.genesys import GenesysAudioHookSerializer
from pipecat.serializers.plivo import PlivoFrameSerializer
from pipecat.serializers.telnyx import TelnyxFrameSerializer
from pipecat.serializers.twilio import TwilioFrameSerializer
from pipecat.serializers.vonage import VonageFrameSerializer

NON_OBJECT_JSON = ['"hello"', "[]", "null", "42"]


def _twilio():
    return TwilioFrameSerializer(
        stream_sid="stream123",
        params=TwilioFrameSerializer.InputParams(auto_hang_up=False),
    )


def _telnyx():
    return TelnyxFrameSerializer(
        stream_id="stream123",
        outbound_encoding="PCMU",
        inbound_encoding="PCMU",
        params=TelnyxFrameSerializer.InputParams(auto_hang_up=False),
    )


def _plivo():
    return PlivoFrameSerializer(
        stream_id="stream123",
        params=PlivoFrameSerializer.InputParams(auto_hang_up=False),
    )


def _exotel():
    return ExotelFrameSerializer(stream_sid="stream123")


def _vonage():
    return VonageFrameSerializer()


def _genesys():
    return GenesysAudioHookSerializer()


SERIALIZERS = [
    pytest.param(_twilio, id="twilio"),
    pytest.param(_telnyx, id="telnyx"),
    pytest.param(_plivo, id="plivo"),
    pytest.param(_exotel, id="exotel"),
    pytest.param(_vonage, id="vonage"),
    pytest.param(_genesys, id="genesys"),
]


@pytest.mark.asyncio
@pytest.mark.parametrize("serializer_factory", SERIALIZERS)
@pytest.mark.parametrize("data", NON_OBJECT_JSON)
async def test_non_object_json_is_ignored(serializer_factory, data):
    serializer = serializer_factory()
    assert await serializer.deserialize(data) == []


@pytest.mark.asyncio
@pytest.mark.parametrize("serializer_factory", SERIALIZERS)
async def test_non_object_json_log_omits_payload(serializer_factory):
    messages = []
    sink_id = logger.add(messages.append, level="WARNING", format="{message}")
    try:
        serializer = serializer_factory()
        assert await serializer.deserialize('"secret-token"') == []
    finally:
        logger.remove(sink_id)
    assert messages
    assert all("secret-token" not in message for message in messages)
