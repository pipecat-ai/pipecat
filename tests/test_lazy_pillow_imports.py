#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests verifying Pillow and attrs are not imported at module import time."""

import importlib.util
import subprocess
import sys
import unittest


class TestLazyPillowImports(unittest.TestCase):
    """Verify audio-only modules can be imported without PIL (and worker_observer without attr)."""

    def _assert_importable_without(self, module_name: str, blocked: tuple[str, ...]) -> None:
        script = f"""
import sys

for mod in {blocked!r}:
    sys.modules[mod] = None

import {module_name}
"""
        proc = subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(
            proc.returncode,
            0,
            msg=(
                f"Importing {module_name} failed without {blocked}:\n"
                f"stdout={proc.stdout}\nstderr={proc.stderr}"
            ),
        )

    def test_worker_observer_imports_without_attr(self) -> None:
        """worker_observer does not require attrs at import time."""
        self._assert_importable_without("pipecat.pipeline.worker_observer", ("attr", "attrs"))

    def test_audio_only_modules_import_without_pillow(self) -> None:
        """Core audio-only modules succeed when PIL is blocked."""
        for module_name in (
            "pipecat.services.openai.realtime.llm",
            "pipecat.transports.base_output",
            "pipecat.utils.image",
        ):
            with self.subTest(module=module_name):
                self._assert_importable_without(module_name, ("PIL", "PIL.Image"))

    @unittest.skipIf(
        importlib.util.find_spec("google.genai") is None,
        "google-genai extra is not installed",
    )
    def test_gemini_live_imports_without_pillow(self) -> None:
        """Gemini Live LLM module succeeds when PIL is blocked."""
        self._assert_importable_without(
            "pipecat.services.google.gemini_live.llm",
            ("PIL", "PIL.Image"),
        )
