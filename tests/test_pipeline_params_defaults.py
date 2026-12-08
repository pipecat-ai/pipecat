#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for PipelineParams defaults."""

import unittest

from pipecat.pipeline.worker import PipelineParams


class TestMetricsDefault(unittest.TestCase):
    def test_metrics_and_usage_metrics_on_by_default(self):
        params = PipelineParams()
        self.assertTrue(params.enable_metrics)
        self.assertTrue(params.enable_usage_metrics)


if __name__ == "__main__":
    unittest.main()
