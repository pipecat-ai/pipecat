#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for the development runner's ``/start`` route with the Daily transport."""

import contextlib
import importlib.util
import os
import sys
import tempfile
import types
import unittest
from unittest.mock import MagicMock, patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

from pipecat.runner.run import main

DAILY_AVAILABLE = importlib.util.find_spec("daily") is not None


@contextlib.contextmanager
def _runner_client(*argv: str, bot):
    """A client of the app the development runner serves for ``bot`` with ``argv``."""
    module = types.ModuleType("bot")
    module.bot = bot  # type: ignore[attr-defined]
    app = FastAPI()
    with (
        patch.object(sys, "argv", ["bot.py", "-t", "daily", *argv]),
        patch.dict(sys.modules, {"__main__": module}),
        patch("pipecat.runner.run.app", app),
        patch("pipecat.runner.run.uvicorn.run"),
        patch("pipecat.runner.run.logger", MagicMock()),
        patch("pipecat.runner.run.RUNNER_DOWNLOADS_FOLDER", None),
        patch("pipecat.runner.run.RUNNER_FILE_STORAGE", None),
        patch("pipecat.runner.run.RUNNER_HOST", "localhost"),
        patch("pipecat.runner.run.RUNNER_PORT", 7860),
    ):
        main()
        with TestClient(app) as client:
            yield client


@unittest.skipUnless(DAILY_AVAILABLE, "needs daily-python")
class TestDailyStartWithoutARoom(unittest.TestCase):
    """Without ``createDailyRoom`` or ``DAILY_ROOM_URL``, the bot starts with no room."""

    def setUp(self):
        self.session_ids = []
        env = patch.dict(os.environ, {}, clear=True)
        env.start()
        self.addCleanup(env.stop)

    async def _bot(self, runner_args):
        self.session_ids.append(runner_args.session_id)

    def test_start_returns_the_bots_session_id(self):
        with _runner_client(bot=self._bot) as client:
            response = client.post("/start", json={"transport": "daily"})

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"sessionId": self.session_ids[0]})

    def test_start_advertises_the_sessions_upload_route(self):
        with tempfile.TemporaryDirectory() as uploads:
            with _runner_client("-u", uploads, bot=self._bot) as client:
                response = client.post("/start", json={"transport": "daily"})

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["fileUploadUrl"], f"/sessions/{self.session_ids[0]}/files")


if __name__ == "__main__":
    unittest.main()
