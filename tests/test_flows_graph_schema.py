#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""graph.schema.json, the formats a graph travels in, as JSON Schema."""

import importlib.util
import json
from pathlib import Path
from typing import Any

import pytest
from jsonschema import Draft202012Validator

import pipecat.flows.graph
from tests.flows_graph_helpers import TOY, sample

SCHEMA = Path(pipecat.flows.graph.__file__).parent / "graph.schema.json"
SCRIPT = Path(__file__).resolve().parents[1] / "scripts/flows/write_graph_schema.py"


def validator(model: str) -> Draft202012Validator:
    schema = json.loads(SCHEMA.read_text(encoding="utf-8"))
    Draft202012Validator.check_schema(schema)
    return Draft202012Validator({"$defs": schema["$defs"], "$ref": f"#/$defs/{model}"})


def test_shipped_schema_file_is_current():
    spec = importlib.util.spec_from_file_location("write_graph_schema", SCRIPT)
    assert spec is not None and spec.loader is not None
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    assert SCHEMA.read_text(encoding="utf-8") == script.render_schema(), (
        "graph.schema.json is out of date; run `uv run python scripts/flows/write_graph_schema.py`"
    )


CATALOG = TOY.catalog().model_dump(mode="json")


@pytest.mark.parametrize(
    "model, instance, valid",
    [
        ("GraphDocument", sample(), True),
        ("GraphDocument", {**sample(), "format": "2"}, False),
        ("NodeCatalog", CATALOG, True),
        ("NodeCatalog", {**CATALOG, "node_types": [{"type": "x"}]}, False),
    ],
)
def test_the_schema_holds_what_the_models_write(model: str, instance: Any, valid: bool):
    assert validator(model).is_valid(instance) is valid
