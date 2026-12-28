#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for the development runner's ``/files/`` route, which serves the downloads folder."""

import os
import tempfile
import unittest
from pathlib import Path

from tests.test_runner_run import runner


class TestRunnerDownloads(unittest.TestCase):
    def _get(self, downloads: Path, url: str):
        """Serve ``downloads`` as the runner's downloads folder and request ``url``."""
        with runner("--downloads-folder", str(downloads)) as r, r.client() as client:
            return client.get(url)

    def test_serves_files_inside_the_folder(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            downloads = Path(tmpdir) / "downloads"
            nested = downloads / "nested"
            nested.mkdir(parents=True)
            (nested / "recording.txt").write_text("session transcript")

            response = self._get(downloads, "/files/nested/recording.txt")

            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.text, "session transcript")

    def test_blocks_parent_traversal(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            downloads = root / "downloads"
            downloads.mkdir()
            (root / "secret.txt").write_text("secret")

            # Encoded dots, so the client doesn't resolve the ".." before sending.
            response = self._get(downloads, "/files/%2E%2E/secret.txt")

            self.assertEqual(response.status_code, 403)

    def test_blocks_decoded_encoded_slashes(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            downloads = root / "media"
            downloads.mkdir()
            outside = root / "outside"
            outside.mkdir()
            (outside / "secret.txt").write_text("secret")

            response = self._get(downloads, "/files/..%2Foutside%2Fsecret.txt")

            self.assertEqual(response.status_code, 403)

    def test_blocks_absolute_paths(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            downloads = Path(tmpdir) / "downloads"
            downloads.mkdir()

            response = self._get(downloads, "/files/%2Fetc%2Fpasswd")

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

            response = self._get(downloads, "/files/linked/secret.txt")

            self.assertEqual(response.status_code, 403)
