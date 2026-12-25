#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests that Pipecat imports without Pillow, which the ``image`` extra installs.

Each case runs in a fresh interpreter in which importing ``PIL`` fails, as it
does when Pillow is not installed.
"""

import importlib.util
import subprocess
import sys
import textwrap

import pytest

# Makes every import of PIL fail, as if Pillow were not installed.
BLOCK_PIL = textwrap.dedent(
    """
    import sys

    class BlockPIL:
        def find_spec(self, name, path=None, target=None):
            if name == "PIL" or name.startswith("PIL."):
                raise ModuleNotFoundError(f"No module named {name!r}", name=name)
            return None

    sys.meta_path.insert(0, BlockPIL())
    """
)

# Modules that handle images only when given one, so they import without Pillow.
MODULES_WITHOUT_PILLOW = [
    ("pipecat.pipeline.task", None),
    ("pipecat.pipeline.worker_observer", None),
    ("pipecat.transports.base_output", None),
    ("pipecat.processors.aggregators.llm_context", None),
    ("pipecat.classifiers.base_classifier", None),
    ("pipecat.utils.image", None),
    ("pipecat.evals.serializer", None),
    ("pipecat.services.google.llm", "google.genai"),
    ("pipecat.services.google.gemini_live.llm", "google.genai"),
    ("pipecat.services.openai.realtime.llm", "openai"),
]

# Modules whose whole job is images, so they need Pillow to import.
MODULES_NEEDING_PILLOW = [
    ("pipecat.services.openai.image", "openai"),
    ("pipecat.services.google.image", "google.genai"),
    ("pipecat.services.azure.image", None),
    ("pipecat.services.fal.image", None),
]


def run_without_pil(code: str) -> subprocess.CompletedProcess:
    """Run Python code in a fresh interpreter where importing PIL fails.

    Args:
        code: The Python code to run.

    Returns:
        The finished process, with its output captured as text.
    """
    return subprocess.run(
        [sys.executable, "-c", BLOCK_PIL + textwrap.dedent(code)],
        capture_output=True,
        text=True,
        timeout=120,
    )


def skip_without(requirement: str | None):
    """Skip the test when a package the module needs is not installed.

    Args:
        requirement: The package's import name, or None when the module needs none.
    """
    if requirement and importlib.util.find_spec(requirement) is None:
        pytest.skip(f"{requirement} is not installed")


@pytest.mark.parametrize("module,requirement", MODULES_WITHOUT_PILLOW)
def test_module_imports_without_pillow(module, requirement):
    """The module imports, and does not import PIL, when Pillow is missing."""
    skip_without(requirement)
    result = run_without_pil(
        f"""
        import importlib
        importlib.import_module({module!r})
        assert "PIL" not in sys.modules, "PIL was imported"
        """
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("module,requirement", MODULES_NEEDING_PILLOW)
def test_image_module_without_pillow_names_the_extra(module, requirement):
    """An image-only module fails to import with an error naming the extra."""
    skip_without(requirement)
    result = run_without_pil(
        f"""
        import importlib
        try:
            importlib.import_module({module!r})
        except ImportError as e:
            print(e)
        else:
            raise SystemExit("imported without Pillow")
        """
    )
    assert result.returncode == 0, result.stderr
    assert "pipecat-ai[image]" in result.stdout


def test_encoding_an_image_without_pillow_names_the_extra():
    """Encoding raw pixels without Pillow fails with an error naming the extra."""
    result = run_without_pil(
        """
        import asyncio
        from pipecat.utils.image import encode_image

        try:
            asyncio.run(encode_image(b"\\x00" * 12, (2, 2), "RGB"))
        except ImportError as e:
            print(e)
        else:
            raise SystemExit("encoded without Pillow")
        """
    )
    assert result.returncode == 0, result.stderr
    assert "pipecat-ai[image]" in result.stdout


def test_an_already_encoded_image_needs_no_pillow():
    """An image that is already encoded passes through without Pillow."""
    result = run_without_pil(
        """
        import asyncio
        from pipecat.utils.image import encode_image

        data, content_type = asyncio.run(encode_image(b"png", (1, 1), "image/png"))
        assert (data, content_type) == (b"png", "image/png")
        assert "PIL" not in sys.modules, "PIL was imported"
        """
    )
    assert result.returncode == 0, result.stderr
