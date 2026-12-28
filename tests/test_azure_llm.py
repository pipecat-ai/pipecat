#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

import pytest

from pipecat.services.azure.llm import AzureLLMService

ENDPOINT = "https://my-resource.openai.azure.com/openai/v1"


@pytest.mark.parametrize(
    "kwargs",
    [
        {},
        {"settings": AzureLLMService.Settings(temperature=0.5)},
        {"settings": AzureLLMService.Settings(model=None)},
        {"settings": AzureLLMService.Settings(model="")},
        {"model": ""},
    ],
)
def test_missing_deployment_name_raises(kwargs):
    with pytest.raises(ValueError, match="deployment name"):
        AzureLLMService(api_key="key", endpoint=ENDPOINT, **kwargs)


def test_deployment_name_from_settings():
    AzureLLMService(
        api_key="key",
        endpoint=ENDPOINT,
        settings=AzureLLMService.Settings(model="my-deployment"),
    )


def test_deployment_name_from_deprecated_model_argument():
    with pytest.warns(DeprecationWarning):
        AzureLLMService(api_key="key", endpoint=ENDPOINT, model="my-deployment")
