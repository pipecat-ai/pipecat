#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

import json
import os
import unittest
from unittest.mock import patch

from google.auth.exceptions import DefaultCredentialsError
from google.genai import types

import pipecat.services.google.utils
from pipecat.services.google.utils import (
    gemini_api_http_options,
    update_google_client_http_options,
)
from pipecat.services.google.vertex.llm import GoogleVertexLLMService
from tests.google_llm_helpers import service_account_credentials

MOCKED_VERSION = "0.0.0-test"

pipecat.services.google.utils.pipecat_version = lambda: MOCKED_VERSION


class TestGoogleUtils(unittest.TestCase):
    def test_update_google_client_http_options_none(self):
        options = update_google_client_http_options(None)
        self.assertEqual(options, {"headers": {"x-goog-api-client": f"pipecat/{MOCKED_VERSION}"}})

    def test_update_google_client_http_options_dict_empty(self):
        options = update_google_client_http_options({})
        self.assertEqual(options, {"headers": {"x-goog-api-client": f"pipecat/{MOCKED_VERSION}"}})

    def test_update_google_client_http_options_dict_existing_headers(self):
        initial_options = {"headers": {"Authorization": "Bearer token"}}
        options = update_google_client_http_options(initial_options)
        self.assertEqual(options["headers"]["Authorization"], "Bearer token")
        self.assertEqual(options["headers"]["x-goog-api-client"], f"pipecat/{MOCKED_VERSION}")

    def test_update_google_client_http_options_object(self):
        class HttpOptions:
            def __init__(self):
                self.headers = None

        http_options = HttpOptions()
        updated_options = update_google_client_http_options(http_options)
        self.assertEqual(
            updated_options.headers, {"x-goog-api-client": f"pipecat/{MOCKED_VERSION}"}
        )

    def test_update_google_client_http_options_object_existing_headers(self):
        class HttpOptions:
            def __init__(self):
                self.headers = {"Authorization": "Bearer token"}

        http_options = HttpOptions()
        updated_options = update_google_client_http_options(http_options)
        self.assertEqual(updated_options.headers["Authorization"], "Bearer token")
        self.assertEqual(updated_options.headers["x-goog-api-client"], f"pipecat/{MOCKED_VERSION}")


class TestGeminiApiHttpOptions(unittest.TestCase):
    def setUp(self):
        env = patch.dict(os.environ)
        env.start()
        self.addCleanup(env.stop)
        os.environ.pop("GOOGLE_GENAI_USE_VERTEXAI", None)
        os.environ.pop("GOOGLE_GENAI_USE_ENTERPRISE", None)

    def test_none_asks_v1beta(self):
        self.assertEqual(gemini_api_http_options(None), {"api_version": "v1beta"})

    def test_a_dict_without_a_version_asks_v1beta_and_keeps_the_rest(self):
        options = gemini_api_http_options({"headers": {"x": "1"}})
        self.assertEqual(options, {"headers": {"x": "1"}, "api_version": "v1beta"})

    def test_a_dict_with_a_version_keeps_it(self):
        self.assertEqual(gemini_api_http_options({"api_version": "v1"}), {"api_version": "v1"})

    def test_http_options_without_a_version_ask_v1beta(self):
        options = gemini_api_http_options(types.HttpOptions(timeout=1000))
        self.assertEqual((options.api_version, options.timeout), ("v1beta", 1000))

    def test_http_options_with_a_version_keep_it(self):
        options = gemini_api_http_options(types.HttpOptions(api_version="v1alpha"))
        self.assertEqual(options.api_version, "v1alpha")

    def test_vertex_env_keeps_the_options_as_given(self):
        os.environ["GOOGLE_GENAI_USE_VERTEXAI"] = "True"
        self.assertEqual(gemini_api_http_options({"timeout": 5}), {"timeout": 5})

    def test_enterprise_env_takes_precedence(self):
        os.environ["GOOGLE_GENAI_USE_VERTEXAI"] = "true"
        os.environ["GOOGLE_GENAI_USE_ENTERPRISE"] = "false"
        self.assertEqual(gemini_api_http_options(None), {"api_version": "v1beta"})


class TestVertexCredentials(unittest.TestCase):
    def test_service_account_json(self):
        """Test credentials loaded from service account JSON, scoped and refreshed."""
        info = {"type": "service_account", "project_id": "p"}
        with (
            service_account_credentials() as from_info,
            patch("pipecat.services.google.vertex.llm.Client") as client,
        ):
            GoogleVertexLLMService(project_id="p", credentials=json.dumps(info))

        creds = from_info.return_value
        self.assertIs(client.call_args.kwargs["credentials"], creds)
        self.assertEqual(from_info.call_args.args[0], info)
        self.assertEqual(
            from_info.call_args.kwargs["scopes"],
            ["https://www.googleapis.com/auth/cloud-platform"],
        )
        creds.refresh.assert_called_once()

    def test_no_credentials(self):
        """Test a clear error when no credentials are given and none are found."""
        with patch("google.auth.default", side_effect=DefaultCredentialsError("none")):
            with self.assertRaisesRegex(ValueError, "No valid credentials provided"):
                GoogleVertexLLMService(project_id="p")


if __name__ == "__main__":
    unittest.main()
