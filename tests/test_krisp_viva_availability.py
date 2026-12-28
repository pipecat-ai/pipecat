#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for building a Krisp filter only when Krisp is usable."""

import os
import sys
import tempfile
import unittest
from unittest.mock import patch

from pipecat.audio.filters.krisp_viva_availability import (
    is_krisp_viva_filter_available,
    krisp_viva_filter_if_available,
)


class TestKrispAvailability(unittest.TestCase):
    def test_unavailable_without_krisp_audio(self):
        with patch("importlib.util.find_spec", return_value=None):
            self.assertFalse(is_krisp_viva_filter_available())
            self.assertIsNone(krisp_viva_filter_if_available())

    def test_unavailable_without_model_path(self):
        env = {k: v for k, v in os.environ.items() if not k.startswith("KRISP_VIVA")}
        with (
            patch("importlib.util.find_spec", return_value=object()),
            patch.dict(os.environ, env, clear=True),
        ):
            self.assertFalse(is_krisp_viva_filter_available())
            self.assertIsNone(krisp_viva_filter_if_available())

    def test_unavailable_with_missing_model_file(self):
        with patch("importlib.util.find_spec", return_value=object()):
            self.assertFalse(is_krisp_viva_filter_available("/nonexistent/model.kef"))

    def test_available_with_package_and_model(self):
        with (
            tempfile.NamedTemporaryFile(suffix=".kef") as model,
            patch("importlib.util.find_spec", return_value=object()),
        ):
            self.assertTrue(is_krisp_viva_filter_available(model.name))

    def test_filter_creation_error_returns_none(self):
        with (
            tempfile.NamedTemporaryFile(suffix=".kef") as model,
            patch("importlib.util.find_spec", return_value=object()),
            patch.dict(sys.modules, {"pipecat.audio.filters.krisp_viva_filter": None}),
        ):
            self.assertIsNone(krisp_viva_filter_if_available(model_path=model.name))


if __name__ == "__main__":
    unittest.main()
