#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for the universal expression names, and the names TTS services perform them by."""

import pytest

from pipecat.adapters.tts.services.azure_adapter import AzureHDExpressionAdapter
from pipecat.adapters.tts.services.camb_adapter import CambExpressionAdapter
from pipecat.adapters.tts.services.cartesia_adapter import CartesiaExpressionAdapter
from pipecat.adapters.tts.services.elevenlabs_adapter import ElevenLabsAudioTagExpressionAdapter
from pipecat.adapters.tts.services.fish_adapter import (
    FishAudioPairedTagExpressionAdapter,
    FishAudioS2ExpressionAdapter,
)
from pipecat.adapters.tts.services.gemini_adapter import Gemini38ExpressionAdapter
from pipecat.adapters.tts.services.gradium_adapter import GradiumExpressionAdapter
from pipecat.adapters.tts.services.inworld_adapter import (
    InworldExpressionAdapter,
    InworldFlashExpressionAdapter,
)
from pipecat.adapters.tts.services.minimax_adapter import MiniMaxExpressionAdapter
from pipecat.adapters.tts.services.mistral_adapter import MistralExpressionAdapter
from pipecat.adapters.tts.services.soniox_adapter import SonioxExpressionAdapter
from pipecat.expressive.expression import (
    CORE_DELIVERY,
    CORE_SOUNDS,
    ExpressionCapabilities,
    ExpressionDelivery,
    ExpressionSound,
    ExpressionTerm,
)
from pipecat.expressive.policy import ExpressionGuidance, ExpressionPolicy
from tests.tone_tagger_helpers import label_space

ADAPTERS = [
    AzureHDExpressionAdapter,
    CambExpressionAdapter,
    CartesiaExpressionAdapter,
    ElevenLabsAudioTagExpressionAdapter,
    FishAudioPairedTagExpressionAdapter,
    FishAudioS2ExpressionAdapter,
    Gemini38ExpressionAdapter,
    GradiumExpressionAdapter,
    InworldExpressionAdapter,
    InworldFlashExpressionAdapter,
    MiniMaxExpressionAdapter,
    MistralExpressionAdapter,
    SonioxExpressionAdapter,
]

# Sounds services declare that aren't a voice, so they have no universal name.
NOT_A_VOICE = {
    "applause",
    "clapping",
    "gunshot",
    "explosion",
    "fart",
    "audience laughing",
    "background laughter",
    "crowd laughing",
}


async def tagger_names(
    capabilities: ExpressionCapabilities, offered: list[str] | None = None
) -> dict[str, str]:
    """The names the tagger writes labels as, with a policy offering ``offered``."""
    policy = ExpressionPolicy(
        guidance=[ExpressionGuidance.BREATHE], delivery=offered, sounds=offered
    )
    space = await label_space(capabilities, policy)
    return {**space.deliveries, **space.sounds, **space.breaths}


def test_a_name_is_either_a_delivery_or_a_sound():
    assert not set(ExpressionDelivery) & set(ExpressionSound)


def test_the_core_names_are_universal():
    assert set(CORE_DELIVERY) <= set(ExpressionDelivery)
    assert set(CORE_SOUNDS) <= set(ExpressionSound)


@pytest.mark.parametrize("adapter", ADAPTERS)
def test_a_service_names_universal_names_by_names_it_performs(adapter):
    capabilities = adapter().capabilities()

    assert set(capabilities.service_vocabulary) <= {*ExpressionDelivery, *ExpressionSound}
    for universal, names in capabilities.service_vocabulary.items():
        if universal in ExpressionDelivery:
            free_text, declared = capabilities.allows_free_text_delivery, capabilities.delivery
            performed = capabilities.delivery_name(universal)
        else:
            free_text, declared = capabilities.allows_free_text_sounds, capabilities.sounds
            performed = capabilities.sound_name(universal)
        assert performed in names
        if not free_text:
            assert set(names) & {term.name for term in declared}


@pytest.mark.parametrize("adapter", ADAPTERS)
def test_every_voice_a_service_declares_is_reached_by_a_universal_name(adapter):
    capabilities = adapter().capabilities()
    reached = {name for names in capabilities.service_vocabulary.values() for name in names}
    universal = {*ExpressionDelivery, *ExpressionSound}

    for term in [*capabilities.delivery, *capabilities.sounds]:
        assert term.name in universal | reached | NOT_A_VOICE, term.name


@pytest.mark.asyncio
@pytest.mark.parametrize("adapter", ADAPTERS)
async def test_the_tagger_writes_each_core_name_the_service_performs_as_itself(adapter):
    capabilities = adapter().capabilities()

    names = await tagger_names(capabilities)

    for name in CORE_DELIVERY:
        assert names.get(name) == (name if capabilities.delivery_name(name) else None)
    for name in CORE_SOUNDS:
        assert names.get(name) == (name if capabilities.sound_name(name) else None)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "adapter,kinds",
    [
        (AzureHDExpressionAdapter, ["light breath"]),
        (CambExpressionAdapter, []),
        (CartesiaExpressionAdapter, []),
        (ElevenLabsAudioTagExpressionAdapter, ["light breath", "deep breath", "exhale"]),
        (FishAudioPairedTagExpressionAdapter, ["light breath", "deep breath", "exhale"]),
        (FishAudioS2ExpressionAdapter, ["light breath", "deep breath", "exhale"]),
        (Gemini38ExpressionAdapter, ["light breath", "deep breath", "exhale"]),
        (GradiumExpressionAdapter, []),
        (InworldExpressionAdapter, ["light breath"]),
        (InworldFlashExpressionAdapter, ["light breath"]),
        (MiniMaxExpressionAdapter, ["light breath", "deep breath", "exhale"]),
        (MistralExpressionAdapter, ["light breath"]),
        (SonioxExpressionAdapter, ["exhale"]),
    ],
)
async def test_each_kind_of_breath_the_service_performs_is_offered(adapter, kinds):
    policy = ExpressionPolicy(guidance=[ExpressionGuidance.BREATHE])

    space = await label_space(adapter().capabilities(), policy)

    assert space.breaths == {kind: kind for kind in kinds}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "offered,kinds",
    [
        (["deep breath"], ["deep breath"]),
        (["sigh", "deep breath"], ["deep breath"]),
        (["light breath", "exhale"], ["light breath", "exhale"]),
    ],
)
async def test_a_policy_that_names_only_a_kind_still_breathes(offered, kinds):
    policy = ExpressionPolicy(guidance=[ExpressionGuidance.BREATHE], sounds=offered)

    space = await label_space(ElevenLabsAudioTagExpressionAdapter().capabilities(), policy)

    assert space.breaths == {kind: kind for kind in kinds}
    assert space.sounds["breath"] == kinds[0]


@pytest.mark.asyncio
async def test_a_label_is_written_as_itself_where_the_service_performs_it():
    capabilities = ExpressionCapabilities(
        sounds=[ExpressionTerm("laughter")],
        delivery=[ExpressionTerm("happy")],
        service_vocabulary={
            ExpressionDelivery.WARM: ["content", "happy"],
            ExpressionSound.LAUGH: ["laughter"],
        },
    )

    names = await tagger_names(capabilities)

    assert names.get("warm") == "warm"
    assert names.get("laugh") == "laugh"
    assert names.get("sad") is None
    assert names.get("sigh") is None


@pytest.mark.asyncio
async def test_a_developers_name_for_a_label_is_written_where_the_policy_offers_it():
    capabilities = ExpressionCapabilities(
        delivery=[ExpressionTerm("calm"), ExpressionTerm("reassuring")]
    )
    vocabulary: dict[ExpressionDelivery | ExpressionSound, list[str]] = {
        ExpressionDelivery.CALM: ["reassuring"]
    }

    async def written(offered):
        policy = ExpressionPolicy(delivery=offered)
        space = await label_space(capabilities, policy, vocabulary=vocabulary)
        return space.deliveries.get("calm")

    assert await written(None) == "reassuring"
    assert await written(["calm"]) == "calm"
    assert await written(["happy"]) is None
