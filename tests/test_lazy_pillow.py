#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Audio-only pipelines must not need Pillow (issue #7303)."""

import subprocess
import sys
import textwrap

import pytest

# Each module is imported in a fresh interpreter where importing PIL fails.
AUDIO_ONLY_MODULES = [
    "pipecat.pipeline.task",
    "pipecat.pipeline.worker_observer",
    "pipecat.transports.base_output",
    "pipecat.processors.aggregators.llm_context",
    "pipecat.classifiers.base_classifier",
    "pipecat.utils.image",
    "pipecat.evals.serializer",
    "pipecat.services.google.llm",
    "pipecat.services.google.gemini_live.llm",
    "pipecat.services.openai.realtime.llm",
]


@pytest.mark.parametrize("module", AUDIO_ONLY_MODULES)
def test_module_imports_without_pillow(module):
    pytest.importorskip(module, exc_type=ImportError)
    code = textwrap.dedent(
        f"""
        import importlib
        import sys

        class BlockPillow:
            def find_spec(self, name, path=None, target=None):
                if name == "PIL" or name.startswith("PIL."):
                    raise ImportError("Pillow is blocked in this test")

        sys.meta_path.insert(0, BlockPillow())
        importlib.import_module({module!r})
        """
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=120
    )
    assert result.returncode == 0, result.stderr[-2000:]
