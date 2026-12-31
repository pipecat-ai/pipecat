#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""The context-edits table has a row for every realtime service, and each service points to it.

``docs/architecture/realtime-context-edits/README.md`` records what each
realtime LLM service does with a context edit. These tests keep the table
and the services in step: a service that uses ``RealtimeContextSync`` without
a row, or a row for a class that is gone, fails here.
"""

import ast
import re
from pathlib import Path

REPO = Path(__file__).parents[1]
TABLE_PATH = "docs/architecture/realtime-context-edits/README.md"
SERVICES = REPO / "src/pipecat/services"


def _service_classes() -> list[ast.ClassDef]:
    return [
        node
        for path in sorted(SERVICES.rglob("*.py"))
        for node in ast.parse(path.read_text(encoding="utf-8")).body
        if isinstance(node, ast.ClassDef)
    ]


def _creates_a_context_sync(service: ast.ClassDef) -> bool:
    return any(
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "RealtimeContextSync"
        for node in ast.walk(service)
    )


def _classes_with_a_row() -> set[str]:
    rows = [
        line
        for line in (REPO / TABLE_PATH).read_text(encoding="utf-8").splitlines()
        if line.startswith("| ")
    ]
    return {name for row in rows for name in re.findall(r"`(\w+LLMService)`", row.split("|")[1])}


def _classes_pointing_to_the_table() -> set[str]:
    return {
        service.name
        for service in _service_classes()
        if TABLE_PATH in (ast.get_docstring(service) or "")
    }


def test_every_service_that_creates_a_context_sync_has_a_row():
    creators = {service.name for service in _service_classes() if _creates_a_context_sync(service)}
    assert creators
    assert creators <= _classes_with_a_row(), (
        f"Add a row to {TABLE_PATH} for each realtime service missing from it."
    )


def test_every_class_with_a_row_points_to_the_table():
    assert _classes_with_a_row() == _classes_pointing_to_the_table(), (
        f"A class named in the table of {TABLE_PATH} names the file in its docstring, and a "
        "class that names the file has a row."
    )
