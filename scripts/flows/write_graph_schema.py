#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Write ``src/pipecat/flows/graph/graph.schema.json``, for editors and tools to vendor.

It describes ``GraphDocument``, ``NodeCatalog`` ``GraphIssue`` and ``StateReport`` under
``$defs``, the models' docstrings as descriptions.
``tests/test_flows_graph_schema.py`` fails when it drifts from the models::

    uv run python scripts/flows/write_graph_schema.py
"""

import json
from pathlib import Path

from pydantic.json_schema import models_json_schema

from pipecat.flows.graph import GraphDocument, GraphIssue, NodeCatalog, StateReport

SCHEMA_PATH = Path(__file__).resolve().parents[2] / "src/pipecat/flows/graph/graph.schema.json"

# Pydantic emits draft 2020-12 keywords.
JSON_SCHEMA_DIALECT = "https://json-schema.org/draft/2020-12/schema"

MODELS = (GraphDocument, NodeCatalog, GraphIssue)


def render_schema() -> str:
    """The schema file's content."""
    _, schema = models_json_schema([(model, "validation") for model in (*MODELS, StateReport)])
    schema = {
        "$schema": JSON_SCHEMA_DIALECT,
        "title": "pipecat.flows.graph formats",
        "description": (
            "A Pipecat Flows graph's document (GraphDocument), a registry's catalog of "
            "node types (NodeCatalog) and an issue found in a document (GraphIssue)."
        ),
        "anyOf": [{"$ref": f"#/$defs/{model.__name__}"} for model in MODELS],
        **schema,
    }
    return json.dumps(schema, indent=2) + "\n"


if __name__ == "__main__":
    SCHEMA_PATH.write_text(render_schema(), encoding="utf-8")
    print(f"wrote {SCHEMA_PATH}")
