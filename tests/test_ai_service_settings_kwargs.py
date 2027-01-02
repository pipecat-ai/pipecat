#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""A ``Settings`` name passed as a service constructor kwarg is ignored with a warning."""

import importlib
import inspect
import pkgutil
from dataclasses import fields, is_dataclass

import pytest
from loguru import logger

import pipecat.services
from pipecat.services.ai_service import AIService
from pipecat.services.cartesia.stt import CartesiaSTTService
from pipecat.services.cartesia.tts import CartesiaTTSService
from pipecat.services.deepgram.stt import DeepgramSTTService
from pipecat.services.deepgram.tts import DeepgramTTSService
from pipecat.services.sarvam.tts import SarvamTTSService
from pipecat.utils.types import NOT_GIVEN


@pytest.fixture
def warnings_logged():
    messages: list[str] = []
    handler_id = logger.add(lambda m: messages.append(m.record["message"]), level="WARNING")
    yield messages
    logger.remove(handler_id)


def _settings_warnings(messages: list[str]) -> list[str]:
    return [m for m in messages if "passed to the constructor" in m]


@pytest.mark.parametrize(
    ("service_cls", "kwargs", "expected"),
    [
        (
            CartesiaTTSService,
            {"voice": "my-voice"},
            "CartesiaTTSService: `voice` passed to the constructor will be ignored. "
            "Use `settings=CartesiaTTSService.Settings(voice=...)` instead.",
        ),
        (
            DeepgramSTTService,
            {"language": "fr"},
            "DeepgramSTTService: `language` passed to the constructor will be ignored. "
            "Use `settings=DeepgramSTTService.Settings(language=...)` instead.",
        ),
        (
            CartesiaSTTService,
            {"language": "fr", "extra": {"a": 1}},
            "CartesiaSTTService: `extra`, `language` passed to the constructor will be "
            "ignored. Use `settings=CartesiaSTTService.Settings(extra=..., language=...)` "
            "instead.",
        ),
    ],
)
def test_settings_field_kwarg_is_ignored_with_a_warning(
    warnings_logged, service_cls, kwargs, expected
):
    service = service_cls(api_key="test-key", **kwargs)

    assert _settings_warnings(warnings_logged) == [expected]
    for name, value in kwargs.items():
        assert getattr(service.settings, name) != value


def test_settings_alias_kwarg_names_the_canonical_field(warnings_logged):
    SarvamTTSService(api_key="test-key", speaker="anushka", target_language_code="hi-IN")

    assert _settings_warnings(warnings_logged) == [
        "SarvamTTSService: `speaker`, `target_language_code` passed to the constructor "
        "will be ignored. Use `settings=SarvamTTSService.Settings(voice=..., language=...)` "
        "instead."
    ]


def test_base_class_kwargs_do_not_warn(warnings_logged):
    service = CartesiaTTSService(api_key="test-key", name="my-tts", append_trailing_space=True)

    assert service.name == "my-tts"
    assert _settings_warnings(warnings_logged) == []


def test_deprecated_init_param_still_applies_without_the_new_warning(warnings_logged):
    with pytest.warns(DeprecationWarning, match="voice"):
        service = DeepgramTTSService(api_key="test-key", voice="aura-2-thalia-en")

    assert service.settings.voice == "aura-2-thalia-en"
    assert _settings_warnings(warnings_logged) == []


def _service_classes() -> set[type[AIService]]:
    classes: set[type[AIService]] = set()
    for module_info in pkgutil.walk_packages(pipecat.services.__path__, "pipecat.services."):
        try:
            module = importlib.import_module(module_info.name)
        except Exception:
            # Services whose optional dependencies aren't installed.
            continue
        for _, cls in inspect.getmembers(module, inspect.isclass):
            if issubclass(cls, AIService) and cls.__module__ == module.__name__:
                classes.add(cls)
    return classes


# Importing every service module also imports deprecated module aliases.
@pytest.mark.filterwarnings("ignore::DeprecationWarning")
def test_no_base_class_takes_a_settings_name_as_a_kwarg():
    """The warning is only right if nothing from ``AIService`` up uses these names."""
    collisions = []
    for service_cls in _service_classes():
        settings_cls = getattr(service_cls, "Settings", None)
        if not (settings_cls and is_dataclass(settings_cls)):
            continue
        field_names = {f.name for f in fields(settings_cls)}
        mro = service_cls.__mro__
        for base in mro[mro.index(AIService) :]:
            if "__init__" not in base.__dict__:
                continue
            params = set(inspect.signature(base.__init__).parameters) - {"self", "settings"}
            for name in sorted(params):
                # A name that is neither a field nor an alias lands in ``extra``.
                aliased = name not in settings_cls.from_mapping({name: NOT_GIVEN}).extra
                if name in field_names or aliased:
                    collisions.append(f"{service_cls.__name__}: {base.__name__}({name}=...)")

    assert collisions == []
