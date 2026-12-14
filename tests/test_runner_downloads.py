#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

from pipecat.runner.run import main


def _bot_module() -> types.ModuleType:
    module = types.ModuleType("bot")

    async def bot(runner_args):
        pass

    module.bot = bot  # type: ignore[attr-defined]
    return module


def _runner_app(downloads_folder: str) -> FastAPI:
    """The app the development runner serves with ``--downloads-folder``."""
    app = FastAPI()
    argv = ["bot.py", "--downloads-folder", downloads_folder]
    with (
        patch.object(sys, "argv", argv),
        patch.dict(sys.modules, {"__main__": _bot_module()}),
        patch.dict(os.environ, {}, clear=True),
        patch("pipecat.runner.run.app", app),
        patch("pipecat.runner.run.uvicorn.run") as uvicorn_run,
        patch("pipecat.runner.run.logger", MagicMock()),
        patch("pipecat.runner.run.RUNNER_DOWNLOADS_FOLDER", None),
        patch("pipecat.runner.run.RUNNER_FILE_STORAGE", None),
        patch("pipecat.runner.run.RUNNER_HOST", "localhost"),
        patch("pipecat.runner.run.RUNNER_PORT", 7860),
    ):
        main()
    uvicorn_run.assert_called_once()
    return app


class TestRunnerDownloads(unittest.TestCase):
    def test_downloads_files_inside_folder(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            downloads = Path(tmpdir) / "downloads"
            nested = downloads / "nested"
            nested.mkdir(parents=True)
            (nested / "recording.txt").write_text("session transcript")

            client = TestClient(_runner_app(str(downloads)))
            response = client.get("/files/nested/recording.txt")

            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.text, "session transcript")

    def test_blocks_parent_traversal(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            downloads = root / "downloads"
            downloads.mkdir()
            (root / "secret.txt").write_text("secret")

            client = TestClient(_runner_app(str(downloads)))
            response = client.get("/files/%2E%2E/secret.txt")

            self.assertEqual(response.status_code, 403)

    def test_blocks_decoded_encoded_slashes(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            downloads = root / "media"
            downloads.mkdir()
            outside = root / "outside"
            outside.mkdir()
            (outside / "secret.txt").write_text("secret")

            client = TestClient(_runner_app(str(downloads)))
            response = client.get("/files/%2E%2E%2Foutside%2Fsecret.txt")

            self.assertEqual(response.status_code, 403)

    def test_blocks_absolute_paths(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            downloads = Path(tmpdir) / "downloads"
            downloads.mkdir()

            client = TestClient(_runner_app(str(downloads)))
            response = client.get("/files/%2Fetc%2Fpasswd")

            self.assertEqual(response.status_code, 403)

    @unittest.skipUnless(hasattr(os, "symlink"), "os.symlink is not available")
    def test_blocks_symlink_escape(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            downloads = root / "downloads"
            outside = root / "outside"
            downloads.mkdir()
            outside.mkdir()
            (outside / "secret.txt").write_text("secret")

            try:
                os.symlink(outside, downloads / "linked")
            except OSError as e:
                self.skipTest(f"Unable to create symlink: {e}")

            client = TestClient(_runner_app(str(downloads)))
            response = client.get("/files/linked/secret.txt")

            self.assertEqual(response.status_code, 403)
