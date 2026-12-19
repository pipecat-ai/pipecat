#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for service settings and initialization patterns.

Settings objects operate in two modes:

- **Store mode** (``self._settings``): the live state inside a service.
  Every field must hold a real value (``None`` is fine, ``NOT_GIVEN`` is not).
- **Delta mode** (``FooSettings()`` with no args): a sparse update.
  Every field must default to ``NOT_GIVEN`` so ``apply_update()`` skips
  untouched fields and doesn't accidentally overwrite the store.

These tests verify both sides of that contract automatically:

1. **Delta defaults** — Instantiate every ``ServiceSettings`` subclass with
   no arguments and assert that every field is ``NOT_GIVEN``.  Catches the
   bug where a field defaults to ``None`` instead of ``NOT_GIVEN``, which
   would cause partial deltas to silently overwrite unrelated store values.

2. **Store completeness** — Instantiate every concrete service with dummy
   args and assert that ``_settings`` contains no ``NOT_GIVEN`` values.
   This is the same check that ``validate_complete()`` runs in ``start()``,
   but caught here at unit-test time without needing a running pipeline.
   Catches services that forget to initialize a field in ``default_settings``.

All Settings and Service classes are auto-discovered via ``pkgutil``;
new services are covered automatically with no per-service maintenance.
"""

import importlib
import inspect
import pkgutil
from contextlib import ExitStack
from dataclasses import fields
from types import SimpleNamespace
from unittest.mock import patch

import pytest

import pipecat.services
from pipecat.services.ai_service import AIService
from pipecat.services.settings import ServiceSettings
from pipecat.utils.types import is_given

# Modules that define abstract base service classes (not concrete services).
_BASE_MODULES = frozenset(
    {
        "pipecat.services.ai_service",
        "pipecat.services.llm_service",
        "pipecat.services.stt_service",
        "pipecat.services.tts_service",
        "pipecat.services.image_gen_service",
        "pipecat.services.vision_service",
    }
)


# ---------------------------------------------------------------------------
# Auto-discovery
# ---------------------------------------------------------------------------


def _all_subclasses(cls):
    result = set()
    for sub in cls.__subclasses__():
        result.add(sub)
        result.update(_all_subclasses(sub))
    return result


def _import_all_service_modules():
    """Import every module under pipecat.services (skipping missing deps)."""
    package = pipecat.services
    for _importer, modname, _ispkg in pkgutil.walk_packages(
        package.__path__, prefix=package.__name__ + ".", onerror=lambda _name: None
    ):
        try:
            importlib.import_module(modname)
        except Exception:
            continue


_import_all_service_modules()

ALL_SETTINGS_CLASSES = sorted(_all_subclasses(ServiceSettings), key=lambda c: c.__qualname__)
assert ALL_SETTINGS_CLASSES, "No settings classes discovered"


# ---------------------------------------------------------------------------
# Service instantiation helpers
# ---------------------------------------------------------------------------


def _try_instantiate(cls, **overrides):
    """Try to instantiate a service with dummy values for required args.

    Inspects the __init__ signature and passes "test" for every required
    keyword-only parameter.  Services that need non-string required args
    or fail for other reasons will raise and be skipped by the test.
    ``overrides`` are passed as given.
    """
    sig = inspect.signature(cls.__init__)
    kwargs = dict(overrides)
    for name, param in sig.parameters.items():
        if name == "self":
            continue
        if param.kind in (param.VAR_POSITIONAL, param.VAR_KEYWORD):
            continue
        if param.default is not param.empty or name in kwargs:
            continue
        # Required parameter — pass a dummy string
        kwargs[name] = "test"
    return cls(**kwargs)


# Services that load models or files in their constructor.  Each entry, keyed
# by "module.QualName", holds the patches that keep construction offline and the
# constructor kwargs that make it succeed.  The real settings checks still run.
_OFFLINE_SERVICES = {
    "pipecat.services.kokoro.tts.KokoroTTSService": (
        [
            patch(
                "pipecat.services.kokoro.tts.Kokoro",
                return_value=SimpleNamespace(voices={"af_heart"}),
            ),
        ],
        # Existing files, so nothing is downloaded.
        lambda cls: {
            "settings": cls.Settings(voice="af_heart"),
            "model_path": __file__,
            "voices_path": __file__,
        },
    ),
    "pipecat.services.moonshine.stt.MoonshineSTTService": (
        [
            patch("pipecat.services.moonshine.stt.get_model_for_language", return_value=("", 0)),
            patch("pipecat.services.moonshine.stt.Transcriber"),
        ],
        lambda cls: {},
    ),
    "pipecat.services.whisper.stt.WhisperSTTService": (
        [
            patch(
                "pipecat.services.whisper.stt.WhisperModel",
                return_value=SimpleNamespace(supported_languages=["en"]),
            )
        ],
        lambda cls: {},
    ),
    "pipecat.services.moondream.vision.MoondreamService": (
        [patch("pipecat.services.moondream.vision.load_model", return_value=object())],
        lambda cls: {},
    ),
    "pipecat.services.funasr.stt.FunASRSTTService": (
        [patch("pipecat.services.funasr.stt.AutoModel")],
        lambda cls: {},
    ),
    "pipecat.services.pocket_tts.tts.PocketTTSService": (
        [patch("pipecat.services.pocket_tts.tts.TTSModel.load_model")],
        lambda cls: {},
    ),
}


def _instantiate(cls):
    """Instantiate a service, offline where it needs a stub, else skip if it can't be built."""
    key = f"{cls.__module__}.{cls.__qualname__}"
    patches, kwargs = _OFFLINE_SERVICES.get(key, ([], lambda cls: {}))
    with ExitStack() as stack:
        for p in patches:
            stack.enter_context(p)
        try:
            return _try_instantiate(cls, **kwargs(cls))
        except Exception:
            if key in _OFFLINE_SERVICES:
                raise
            pytest.skip("Cannot instantiate with dummy args (needs real args or credentials)")


def _concrete_service_classes():
    """Return concrete (non-abstract) service classes under pipecat.services.

    Pure class-hierarchy walk with no instantiation, so collection stays fast.
    Construction happens inside the test, which skips services that can't be
    built with dummy args (e.g. those that need real credentials).
    """
    return [
        cls
        for cls in sorted(_all_subclasses(AIService), key=lambda c: c.__qualname__)
        # Services only: subclasses defined elsewhere, such as the stand-ins
        # other test modules build, are not what this checks.
        if cls.__module__.startswith("pipecat.services.")
        # Skip abstract base classes defined in framework modules.
        and cls.__module__ not in _BASE_MODULES
    ]


ALL_SERVICE_CLASSES = _concrete_service_classes()
assert ALL_SERVICE_CLASSES, "No service classes discovered"


# ---------------------------------------------------------------------------
# 1. Settings defaults: delta-mode safety
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("settings_cls", ALL_SETTINGS_CLASSES, ids=lambda c: c.__qualname__)
def test_delta_defaults_are_not_given(settings_cls):
    """Every field must default to NOT_GIVEN so empty deltas are no-ops.

    A field that defaults to None instead of NOT_GIVEN will cause
    apply_update() to overwrite the corresponding store value whenever
    a partial delta is applied.
    """
    instance = settings_cls()
    for f in fields(instance):
        if f.name == "extra":
            continue
        val = getattr(instance, f.name)
        assert not is_given(val), (
            f"{settings_cls.__qualname__}.{f.name} defaults to {val!r}, expected NOT_GIVEN"
        )


# ---------------------------------------------------------------------------
# 2. Service construction: store-mode completeness
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("service_cls", ALL_SERVICE_CLASSES, ids=lambda c: c.__qualname__)
def test_service_settings_complete(service_cls):
    """After construction, settings must have no NOT_GIVEN values.

    This is what validate_complete() checks in start().  Catching it
    here means we don't need a running pipeline to find missing defaults.
    """
    svc = _instantiate(service_cls)
    if not hasattr(svc, "settings"):
        pytest.skip("Service has no settings")
    for f in fields(svc.settings):
        if f.name == "extra":
            continue
        val = getattr(svc.settings, f.name)
        assert is_given(val), (
            f"{service_cls.__qualname__}.settings.{f.name} is NOT_GIVEN after construction"
        )
