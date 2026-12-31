#
# Copyright (c) 2025-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for `pipecat init <target>` in-place scaffolding (e.g. `pipecat init .`)."""

import json
import tomllib

import pytest
from typer.testing import CliRunner

from pipecat.cli.main import app

runner = CliRunner()

# A complete non-interactive web/cascade invocation, minus the destination.
SERVICE_FLAGS = [
    "--bot-type",
    "web",
    "-t",
    "daily",
    "-m",
    "cascade",
    "--stt",
    "deepgram_stt",
    "--llm",
    "openai_llm",
    "--tts",
    "cartesia_tts",
]


def test_init_in_place_writes_into_target_dir(tmp_path):
    """`pipecat init <dir> ...` scaffolds directly into <dir>, no subfolder."""
    result = runner.invoke(app, ["init", str(tmp_path), "--name", "demo", *SERVICE_FLAGS])
    assert result.exit_code == 0, result.output

    assert (tmp_path / "server" / "bot.py").exists()
    assert (tmp_path / "README.md").exists()
    # Not nested under the project name.
    assert not (tmp_path / "demo").exists()


def test_init_in_place_also_writes_agent_guide(tmp_path):
    """Non-interactive `init` sets the scaffold up for coding agents: AGENTS.md."""
    result = runner.invoke(app, ["init", str(tmp_path), *SERVICE_FLAGS])
    assert result.exit_code == 0, result.output

    assert (tmp_path / "server" / "bot.py").exists()
    assert (tmp_path / "AGENTS.md").exists()
    assert not (tmp_path / "CLAUDE.md").exists()


def test_init_in_place_derives_name_from_dir(tmp_path):
    """Without --name, the project name is derived from the target dir basename."""
    target = tmp_path / "my-derived-bot"
    target.mkdir()
    result = runner.invoke(app, ["init", str(target), *SERVICE_FLAGS])
    assert result.exit_code == 0, result.output

    pyproject = (target / "server" / "pyproject.toml").read_text(encoding="utf-8")
    assert 'name = "my-derived-bot"' in pyproject


@pytest.mark.parametrize(
    ("folder", "expected"),
    [
        ("my-voice-bot", "my-voice-bot"),
        ("My Voice Bot", "my-voice-bot"),
        ("my_bot", "my-bot"),
        ("Anna's bot (copy)", "anna-s-bot-copy"),
        ("café", "cafe"),
        ("测试", "pipecat-app"),
        ("Pipecat AI", "pipecat-ai-app"),
        ("a" * 53 + " bot", "a" * 53),
    ],
)
def test_init_writes_valid_package_and_agent_names(tmp_path, folder, expected):
    """Package and agent names fit their stricter rules; the README title is the folder's name."""
    target = tmp_path / folder
    result = runner.invoke(
        app, ["init", str(target), *SERVICE_FLAGS, "--client-framework", "vanilla"]
    )
    assert result.exit_code == 0, result.output

    pyproject = tomllib.loads((target / "server" / "pyproject.toml").read_text(encoding="utf-8"))
    deploy = tomllib.loads((target / "server" / "pcc-deploy.toml").read_text(encoding="utf-8"))
    package = json.loads((target / "client" / "package.json").read_text(encoding="utf-8"))
    readme = (target / "README.md").read_text(encoding="utf-8")
    assert pyproject["project"]["name"] == expected
    assert deploy["agent_name"] == expected
    assert deploy["secret_set"] == f"{expected}-secrets"
    assert package["name"] == expected
    assert readme.startswith(f"# {folder}\n")

    # The name is reported only when it isn't the one the user chose.
    assert (f"Package and agent name: {expected}" in result.output) == (folder != expected)


@pytest.mark.parametrize(
    ("client_flags", "config_file"),
    [
        (["--client-framework", "react", "--client-server", "vite"], "config.ts"),
        (["--client-framework", "react", "--client-server", "nextjs"], "config.ts"),
        (["--client-framework", "vanilla"], "config.js"),
    ],
)
def test_init_client_title_is_a_readable_string(tmp_path, client_flags, config_file):
    """A quote in the project name can't end the title's string, and other scripts stay legible."""
    target = tmp_path / "Anna's 测试 bot"
    result = runner.invoke(app, ["init", str(target), *SERVICE_FLAGS, *client_flags])
    assert result.exit_code == 0, result.output

    config = (target / "client" / "src" / config_file).read_text(encoding="utf-8")
    assert """export const PROJECT_NAME = "Anna's 测试 bot";""" in config


def test_init_config_file_dialout_agent_name(tmp_path):
    """The agent the dial-out server calls is the one the project deploys."""
    config = {
        "project_name": "My Voice Bot",
        "bot_type": "telephony",
        "transports": ["daily_pstn_dialout"],
        "mode": "cascade",
        "stt_service": "deepgram_stt",
        "llm_service": "openai_llm",
        "tts_service": "cartesia_tts",
    }
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(config), encoding="utf-8")
    target = tmp_path / "project"
    result = runner.invoke(app, ["init", str(target), "--config", str(config_path)])
    assert result.exit_code == 0, result.output

    env_example = (target / "server" / ".env.example").read_text(encoding="utf-8")
    deploy = tomllib.loads((target / "server" / "pcc-deploy.toml").read_text(encoding="utf-8"))
    assert "PIPECAT_AGENT_NAME=my-voice-bot\n" in env_example
    assert deploy["agent_name"] == "my-voice-bot"


def test_init_in_place_preserves_claude_md(tmp_path):
    """The agent-loop case: an existing CLAUDE.md is untouched."""
    (tmp_path / "CLAUDE.md").write_text("# guidance", encoding="utf-8")
    result = runner.invoke(app, ["init", str(tmp_path), "--name", "demo", *SERVICE_FLAGS])
    assert result.exit_code == 0, result.output

    assert (tmp_path / "CLAUDE.md").read_text(encoding="utf-8") == "# guidance"
    assert (tmp_path / "server" / "bot.py").exists()


def test_init_in_place_over_agent_guide(tmp_path):
    """Scaffold in place into a dir that already holds an AGENTS.md.

    Preserve-by-default: the existing guide is kept as-is, and the bot is scaffolded
    alongside it (refresh the guide explicitly with --overwrite-guide).
    """
    (tmp_path / "AGENTS.md").write_text("# my guide", encoding="utf-8")
    (tmp_path / "CLAUDE.md").write_text("@AGENTS.md", encoding="utf-8")
    result = runner.invoke(app, ["init", str(tmp_path), "--name", "demo", *SERVICE_FLAGS])
    assert result.exit_code == 0, result.output

    assert (tmp_path / "server" / "bot.py").exists()
    # Existing files survive untouched.
    assert (tmp_path / "AGENTS.md").read_text(encoding="utf-8") == "# my guide"
    assert (tmp_path / "CLAUDE.md").read_text(encoding="utf-8") == "@AGENTS.md"


def test_next_steps_quote_the_project_path(tmp_path, monkeypatch):
    """The "go to your project" command survives a path with a space when pasted."""
    monkeypatch.chdir(tmp_path)
    result = runner.invoke(app, ["init", "my bot", *SERVICE_FLAGS])
    assert result.exit_code == 0, result.output
    assert "cd 'my bot'" in result.output


def test_init_in_place_aborts_on_existing_project(tmp_path):
    """Refuses to clobber a directory that already contains a project."""
    (tmp_path / "server").mkdir()
    result = runner.invoke(app, ["init", str(tmp_path), "--name", "demo", *SERVICE_FLAGS])
    assert result.exit_code == 1
    assert "already exists" in result.output


def test_invalid_scaffold_flags_write_nothing(tmp_path):
    """An incomplete scaffold invocation fails before writing — no half-initialized dir.

    The config is validated before the guide is written, so a bad invocation leaves the
    directory untouched rather than dropping AGENTS.md and then erroring.
    """
    # --bot-type with no transport/mode/services is invalid.
    result = runner.invoke(app, ["init", str(tmp_path), "--bot-type", "web"])
    assert result.exit_code == 1
    assert "validation failed" in result.output.lower()
    assert not (tmp_path / "AGENTS.md").exists()
    assert not (tmp_path / "CLAUDE.md").exists()
    assert not (tmp_path / "server").exists()
