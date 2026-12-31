#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""A cancelled eval suite must not leave its harness worker running."""

import asyncio
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from pipecat.evals.session import EvalSessionParams
from pipecat.evals.suite import (
    DEFAULT_SPAWN,
    EvalManifest,
    EvalRun,
    EvalSuite,
    _RunFiles,
)


class _StandInWorker:
    """A harness worker that exits only when it is killed."""

    def __init__(self):
        self.returncode = None
        self.killed = False
        self.waiting = asyncio.Event()
        self._exited = asyncio.Event()

    async def wait(self):
        self.waiting.set()
        await self._exited.wait()
        return self.returncode

    def kill(self):
        self.killed = True
        self.returncode = -9
        self._exited.set()


class TestHarnessWorkerCancellation(unittest.IsolatedAsyncioTestCase):
    async def test_cancellation_kills_the_harness_worker(self):
        with tempfile.TemporaryDirectory() as tmp:
            logs_dir = Path(tmp)
            run = EvalRun(
                bot="bot.py",
                scenario="s0",
                scenario_path=logs_dir / "s0.yaml",
                bot_path=logs_dir / "bot.py",
            )
            suite = EvalSuite(
                EvalManifest(
                    runs=[run],
                    spawn=DEFAULT_SPAWN,
                    python=sys.executable,
                    concurrency=1,
                    repeat=1,
                    base_port=7900,
                    runs_dir=None,
                    record=False,
                    cache_dir=None,
                )
            )
            files = _RunFiles.for_run(run, logs_dir, None)
            worker = _StandInWorker()

            async def spawn_worker(*args, **kwargs):
                return worker

            with patch("pipecat.evals.suite.asyncio.create_subprocess_exec", spawn_worker):
                task = asyncio.create_task(
                    suite._run_harness(run, 7900, files, debug=False, params=EvalSessionParams())
                )
                await asyncio.wait_for(worker.waiting.wait(), timeout=5)
                self.assertFalse(worker.killed)

                task.cancel()
                with self.assertRaises(asyncio.CancelledError):
                    await task

            # The worker is never handed back to the caller, so the harness has
            # to stop it before the cancellation unwinds.
            self.assertTrue(worker.killed)
            self.assertIsNotNone(worker.returncode)


if __name__ == "__main__":
    unittest.main()
