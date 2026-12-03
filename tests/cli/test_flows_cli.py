#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for `pipecat flows catalog` and `pipecat flows check`, on the toy registry."""

import json
import re
from pathlib import Path

import pytest
from typer.testing import CliRunner

from pipecat.cli.main import app
from tests.flows_graph_helpers import TOY, sample

runner = CliRunner()

TOY_PATH = "tests.flows_graph_helpers:TOY"


# rich colors its error box when it takes the output for a terminal, as in CI.
_ANSI = re.compile(r"\x1b\[[0-9;]*m")


def said(text: str) -> str:
    """Text as one line, without the box and colors rich draws an error in."""
    return " ".join(_ANSI.sub("", text).replace("│", " ").split())


def test_catalog_writes_to_stdout_or_a_file_that_check_then_finds_up_to_date(tmp_path: Path):
    path = tmp_path / "catalog.json"
    printed = runner.invoke(app, ["flows", "catalog", TOY_PATH])
    written = runner.invoke(app, ["flows", "catalog", TOY_PATH, "-o", str(path)])
    checked = runner.invoke(app, ["flows", "catalog", TOY_PATH, "-o", str(path), "--check"])
    for result in (printed, written, checked):
        assert result.exit_code == 0, result.output
    expected = TOY.catalog().model_dump(mode="json")
    assert json.loads(printed.stdout) == json.loads(path.read_text()) == expected


# Equal to the catalog in Python, where 0 == False, though not in JSON Schema.
RETYPED = TOY.catalog().model_dump_json().replace('":false', '":0')
# A number just under one of the catalog's, which a float can't tell from it.
NEARLY = re.sub(
    r'(":)([1-9]\d*)([,}\]])',
    lambda number: f"{number[1]}{int(number[2]) - 1}.999999999999999999{number[3]}",
    TOY.catalog().model_dump_json(),
    count=1,
)


def test_check_takes_a_catalog_with_its_numbers_written_another_way(tmp_path: Path):
    path = tmp_path / "catalog.json"
    # As JSON.stringify writes 3.0 as 3: the same number.
    path.write_text(re.sub(r'(":-?\d+)([,}\]])', r"\1.0\2", TOY.catalog().model_dump_json()))
    assert ".0," in path.read_text()
    result = runner.invoke(app, ["flows", "catalog", TOY_PATH, "-o", str(path), "--check"])
    assert result.exit_code == 0, result.output


@pytest.mark.parametrize("kept", [None, "{}", "not json", RETYPED, NEARLY])
def test_check_fails_on_a_catalog_that_drifted_and_leaves_it(tmp_path: Path, kept: str | None):
    path = tmp_path / "catalog.json"
    if kept is not None:
        path.write_text(kept)
    result = runner.invoke(app, ["flows", "catalog", TOY_PATH, "-o", str(path), "--check"])
    assert result.exit_code == 1
    assert "out of date" in said(result.stderr)
    assert (path.read_text() if path.exists() else None) == kept


def test_check_prints_each_graphs_issues_and_fails_if_any_has_some(tmp_path: Path):
    good, bad = tmp_path / "good.json", tmp_path / "bad.json"
    good.write_text(json.dumps(sample()))
    broken = sample()
    broken["flow"]["nodes"][1]["type"] = "nope"
    bad.write_text(json.dumps(broken))

    result = runner.invoke(app, ["flows", "check", TOY_PATH, str(good), str(bad)])
    assert result.exit_code == 1
    found = json.loads(result.stdout)
    assert found[str(good)] == []
    assert [(i["code"], i["node_id"]) for i in found[str(bad)]] == [("unknown_type", "hello")]

    assert runner.invoke(app, ["flows", "check", TOY_PATH, str(good)]).exit_code == 0


@pytest.mark.parametrize(
    "args, says",
    [
        (["tests.flows_graph_helpers"], "module:name"),
        (["tests.no_such_module:TOY"], "can't load"),
        (["tests.flows_graph_helpers:NOPE"], "can't load"),
        (["tests.flows_graph_helpers:Ask"], "isn't a NodeRegistry"),
        ([TOY_PATH, "--check"], "given as -o"),
    ],
)
def test_a_bad_registry_path_or_option_is_a_usage_error(args: list[str], says: str):
    result = runner.invoke(app, ["flows", "catalog", *args])
    assert result.exit_code == 2
    assert says in said(result.stderr)
