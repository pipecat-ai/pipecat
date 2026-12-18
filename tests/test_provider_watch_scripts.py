#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Offline checks for the ``scripts/provider-watch`` tooling.

``inventory.py`` must keep finding every provider service and its default model
as the services tree evolves; ``digest.py`` must render whatever frontmatter the
researcher agents write; ``probe.py`` must refuse to run without credentials
instead of failing later with a provider error. None of these touch the network.
"""

import argparse
import asyncio
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).parent.parent
SCRIPTS = REPO_ROOT / "scripts" / "provider-watch"
sys.path.insert(0, str(SCRIPTS))

import digest  # noqa: E402
import inventory  # noqa: E402


@pytest.fixture(scope="module")
def units():
    found = inventory.scan_services()
    inventory.enrich(found)
    return found


def _service(units, name: str):
    """The unit holding the service class ``name``, and that class."""
    return next((u, c) for u in units for c in u.classes if c.name == name)


class TestInventory:
    def test_covers_the_services_tree(self, units):
        providers = {u.provider for u in units}
        assert len(providers) >= 55
        assert len(units) >= 90
        assert {u.type for u in units} >= {"llm", "stt", "tts", "realtime", "image"}

    def test_unit_ids_are_unique_and_sorted(self, units):
        ids = [u.id for u in units]
        assert ids == sorted(ids)
        assert len(ids) == len(set(ids))

    @pytest.mark.parametrize(
        "unit_id, class_name, expect_model",
        [
            ("openai/llm", "OpenAILLMService", True),
            ("openai/responses-llm", "OpenAIResponsesLLMService", True),
            ("openai/realtime", "OpenAIRealtimeLLMService", True),
            ("cartesia/tts", "CartesiaTTSService", True),
            ("deepgram/stt", "DeepgramSTTService", True),
            ("google/realtime", "GeminiLiveLLMService", True),
            ("google/gemini_live_interactions-realtime", "GeminiLiveInteractionsLLMService", True),
            ("openai/live-realtime", "OpenAILiveLLMService", True),
            ("azure/voice_live-realtime", "AzureVoiceLiveLLMService", True),
            ("groq/llm", "GroqLLMService", True),
            ("azure/tts", "AzureTTSService", False),
        ],
    )
    def test_known_units(self, units, unit_id, class_name, expect_model):
        unit = next(u for u in units if u.id == unit_id)
        assert class_name in [c.name for c in unit.classes]
        assert (unit.default_model is not None) == expect_model

    def test_every_settings_model_literal_is_captured(self, units):
        """A class whose ``__init__`` writes ``model="..."`` into its Settings has a default."""
        literal = re.compile(r"self\.Settings\([^)]*?\bmodel=\"", re.DOTALL)
        for unit in units:
            for cls in unit.classes:
                source = (REPO_ROOT / "src" / Path(*cls.module.split("."))).with_suffix(".py")
                text = source.read_text(encoding="utf-8")
                if f"class {cls.name}(" not in text:
                    continue
                section = text.split(f"class {cls.name}(")[1].split("\nclass ")[0]
                if literal.search(section):
                    assert cls.default_model, cls.name

    def test_thin_wrappers_are_flagged(self, units):
        groq = next(u for u in units if u.id == "groq/llm")
        openai = next(u for u in units if u.id == "openai/llm")
        assert groq.is_thin_wrapper
        assert groq.classes[0].base_url == "https://api.groq.com/openai/v1"
        assert not openai.is_thin_wrapper

    def test_base_classes_and_shims_are_excluded(self, units):
        names = {c.name for u in units for c in u.classes}
        assert "BaseOpenAILLMService" not in names
        assert "AzureBaseTTSService" not in names
        assert "BaseWhisperSTTService" not in names
        assert "BasetenLLMService" in names
        assert not any(u.provider == "grok" for u in units)

    def test_joins(self, units):
        deepgram = next(u for u in units if u.id == "deepgram/stt")
        assert any(e["value"] == "deepgram_stt" for e in deepgram.registry)
        assert "DEEPGRAM_API_KEY" in deepgram.env_vars
        assert any("deepgram" in bot for bot in deepgram.example_bots)
        assert (
            deepgram.docs_url
            == "https://docs.pipecat.ai/api-reference/server/services/stt/deepgram"
        )

    def test_select_and_cli(self, units):
        picked = inventory.select(units, ["openai", "deepgram/stt"], None)
        assert {u.provider for u in picked} == {"openai", "deepgram"}
        assert [u.id for u in picked if u.provider == "deepgram"] == ["deepgram/stt"]
        assert len(inventory.select(units, None, 3)) == 3

        result = subprocess.run(
            [sys.executable, str(SCRIPTS / "inventory.py"), "--json", "--only", "cartesia"],
            capture_output=True,
            text=True,
            check=True,
        )
        data = json.loads(result.stdout)
        assert {u["id"] for u in data} == {"cartesia/stt", "cartesia/tts", "cartesia/turns-stt"}


class TestPlan:
    """plan.py slices the inventory into matrix groups."""

    def test_groups_cover_every_unit_once_in_order(self, units):
        import plan

        ids = [u.id for u in units]
        groups = plan.plan_groups(ids, 12)
        assert [i for g in groups for i in g["units"].split(",")] == ids
        assert all(len(g["units"].split(",")) <= 12 for g in groups)

    def test_group_names_are_unique_and_artifact_safe(self, units):
        import re

        import plan

        groups = plan.plan_groups([u.id for u in units], 12)
        names = [g["name"] for g in groups]
        assert len(set(names)) == len(names)
        assert all(re.fullmatch(r"[a-z0-9._-]+", n) for n in names)

    def test_cli_emits_the_matrix_json(self):
        result = subprocess.run(
            [
                sys.executable,
                str(SCRIPTS / "plan.py"),
                "--json",
                "--group-size",
                "3",
                "--only",
                "cartesia,deepgram",
            ],
            capture_output=True,
            text=True,
            cwd=REPO_ROOT,
        )
        assert result.returncode == 0, result.stderr
        groups = json.loads(result.stdout)
        assert groups and set(groups[0]) == {"name", "units"}
        assert all(len(g["units"].split(",")) <= 3 for g in groups)


class TestDigest:
    @pytest.fixture
    def reports_dir(self, tmp_path):
        def write(unit, body):
            path = tmp_path / "reports" / unit / "2026-08-20.md"
            path.parent.mkdir(parents=True)
            path.write_text(body, encoding="utf-8")

        write(
            "openai/llm",
            "---\nservice: openai/llm\ndefault_model: gpt-4.1\nsummary: gpt-5 is GA and faster\n"
            "gaps:\n  - item: gpt-5 supersedes gpt-4.1\n    first_seen: 2026-08-20\n    action: pr\n"
            "prs:\n  - url: https://github.com/pipecat-ai/pipecat/pull/1\n    state: open\n"
            "    summary: bump default to gpt-5\nerror: null\n---\n# OpenAI LLM\n",
        )
        write(
            "cartesia/tts",
            "---\nservice: cartesia/tts\ndefault_model: sonic-3.5\n"
            "gaps:\n  - item: sonic-4 preview needs a voice migration\n    first_seen: 2026-07-30\n"
            "    action: consider\n    priority: low\n    note: re-check when GA\n"
            "  - item: emotion controls unreachable\n    first_seen: 2026-08-20\n"
            "    action: consider\n    priority: high\n"
            "    needs: which voices support emotion\nprs: []\nerror: null\n---\n",
        )
        write(
            "groq/llm",
            "---\nservice: groq/llm\ndefault_model: openai/gpt-oss-120b\ngaps: []\nprs: []\nerror: null\n---\n",
        )
        write(
            "fireworks/llm",
            "---\nservice: fireworks/llm\ndefault_model: accounts/fireworks/models/firefunction-v2\n"
            "gaps:\n  - item: firefunction-v2 is retired\n    first_seen: 2026-08-20\n    action: pr\n"
            "prs:\n  - branch: provider-watch/fireworks-llm-default\n    state: branch\n"
            "    summary: Default FireworksLLMService to gpt-oss-120b\nerror: null\n---\n"
            "\n## PRs\n- `provider-watch/fireworks-llm-default` — review: "
            "`git show provider-watch/fireworks-llm-default` — Default FireworksLLMService to gpt-oss-120b\n",
        )
        write("mistral/stt", "---\nservice: mistral/stt\nerror: missing MISTRAL_API_KEY\n---\n")
        write("broken/tts", "no frontmatter at all\n")
        return tmp_path

    def test_render_sections(self, reports_dir):
        reports = digest.load_reports(reports_dir, "2026-08-20")
        text = digest.render(
            reports, date="2026-08-20", highlights="- Big week for LLMs", repo_url="https://x/y"
        )

        assert text.startswith("# Provider watch — 2026-08-20\n\n- Big week for LLMs")
        assert (
            "**6 units researched** — 1 PRs, 1 branches, 2 changes to consider, 2 errors, 1 with nothing new."
            in text
        )
        sections = [line for line in text.splitlines() if line.startswith("## ")]
        assert sections == [
            "## PRs to review",
            "## Branches not opened as PRs (dry run)",
            "## Changes to consider",
            "## Did not complete",
            "## Nothing new",
        ]
        assert "https://github.com/pipecat-ai/pipecat/pull/1 — bump default to gpt-5" in text
        assert "`git show provider-watch/fireworks-llm-default`" in text
        assert (
            "sonic-4 preview needs a voice migration (since 2026-07-30, 3 weeks) — re-check when GA"
            in text
        )
        consider = text.split("## Changes to consider")[1].split("## Did not complete")[0]
        assert (
            "emotion controls unreachable — *needs a call: which voices support emotion*"
            in consider
        )
        assert consider.index("**High**") < consider.index("emotion controls unreachable")
        assert consider.index("emotion controls unreachable") < consider.index(
            "<details><summary><b>Low</b> (1)"
        )
        assert consider.index("<details>") < consider.index("sonic-4 preview")
        assert "missing MISTRAL_API_KEY" in text and "report has no frontmatter" in text
        assert (
            "[groq/llm](https://x/y/blob/main/reports/groq/llm/2026-08-20.md)"
            in text.split("## Nothing new")[1]
        )
        assert text.rstrip().endswith("#the-weekly-loop).")

    def test_render_issue_lists_only_high_priority_titles(self, reports_dir):
        reports = digest.load_reports(reports_dir, "2026-08-20")
        text = digest.render_issue(
            reports,
            date="2026-08-20",
            highlights="- Big week for LLMs",
            repo_url="https://x/y",
            digest_url="https://x/y/blob/main/digests/2026-08-20.md",
        )

        assert text.startswith("# Provider watch — 2026-08-20\n\n- Big week for LLMs")
        sections = [line for line in text.splitlines() if line.startswith("## ")]
        assert sections == [
            "## PRs to review",
            "## Branches not opened as PRs (dry run)",
            "## Changes to consider",
            "## Did not complete",
            "## Nothing new",
        ]
        consider = text.split("## Changes to consider")[1].split("## Did not complete")[0]
        assert "emotion controls unreachable\n" in consider
        assert "needs a call" not in consider
        assert "sonic-4 preview" not in consider
        assert (
            "The [full digest](https://x/y/blob/main/digests/2026-08-20.md) lists every change "
            "to consider with its notes, including 1 low." in consider
        )
        assert text.rstrip().endswith("#the-weekly-loop).")

    def test_highlights_of_a_rendered_digest(self, reports_dir):
        reports = digest.load_reports(reports_dir, "2026-08-20")
        highlights = "- Big week for LLMs\n- **Two** services broke"
        rendered = digest.render(
            reports, date="2026-08-20", highlights=highlights, repo_url="https://x/y"
        )
        plain = digest.render(reports, date="2026-08-20", highlights=None, repo_url="https://x/y")

        assert digest.highlights_of(rendered) == highlights
        assert digest.highlights_of(plain) is None

    def test_cli_writes_file(self, reports_dir):
        out = reports_dir / "digests" / "2026-08-20.md"
        subprocess.run(
            [
                sys.executable,
                str(SCRIPTS / "digest.py"),
                "--reports",
                str(reports_dir),
                "--date",
                "2026-08-20",
                "--out",
                str(out),
                "--repo-url",
                "",
            ],
            check=True,
        )
        assert out.read_text(encoding="utf-8").startswith("# Provider watch — 2026-08-20")
        assert "`openai/llm`" in out.read_text(encoding="utf-8")


class TestProbe:
    def _run(self, *argv, env_overrides=None):
        env = {k: v for k, v in os.environ.items() if not k.endswith("_API_KEY")}
        env.update(env_overrides or {})
        return subprocess.run(
            [sys.executable, str(SCRIPTS / "probe.py"), *argv],
            capture_output=True,
            text=True,
            env=env,
            cwd=REPO_ROOT,
        )

    def test_missing_credentials_exit_2_and_name_only(self):
        result = self._run("--no-dotenv", "run", "--service", "CartesiaTTSService", "--model", "x")
        assert result.returncode == 2, result.stderr
        assert "CARTESIA_API_KEY" in result.stderr
        assert "***" not in result.stderr

    def test_research_only_types_exit_3(self):
        result = self._run("--no-dotenv", "run", "--service", "FalImageGenService", "--model", "x")
        assert result.returncode == 3
        assert "research-only" in result.stderr

    def test_unknown_provider_catalogue_exit_3(self):
        result = self._run("--no-dotenv", "list-models", "--provider", "nosuchprovider")
        assert result.returncode == 3

    def test_merge_probe_results_medians(self):
        import probe

        def result(ok=True, ttfat=None, ttfb=None, error=None):
            return probe.ProbeResult(
                service="AnthropicLLMService",
                model="m",
                ok=ok,
                ttfb_ms=ttfb,
                ttfat_ms=ttfat,
                thinking_ms=0,
                frames={},
                error=error,
            )

        single = result(ttfat=100, ttfb=100)
        assert probe.merge_probe_results([single]) is single

        merged = probe.merge_probe_results(
            [
                result(ttfat=998, ttfb=998),
                result(ttfat=2401, ttfb=2401),
                result(ttfat=933, ttfb=933),
            ]
        )
        assert merged.ok and merged.ttfat_ms == 998 and merged.ttfb_ms == 998
        assert merged.note == "median of 3/3 runs, ttfat 933–2401 ms"

        partial = probe.merge_probe_results(
            [result(ttfat=100, ttfb=100), result(ok=False, error="boom")]
        )
        assert not partial.ok and partial.ttfat_ms == 100
        assert partial.note.startswith("median of 1/2 runs")

    def test_setting_values_parse_json_and_scalars(self, units, monkeypatch):
        import probe

        seen = []

        def build_kwargs(cls, unit, entry, *, model, settings_overrides, kwarg_overrides):
            seen.append(settings_overrides)
            # A missing variable ends the probe before it runs anything.
            return {}, ["MISSING_API_KEY"]

        monkeypatch.setattr(probe, "build_kwargs", build_kwargs)
        unit, info = _service(units, "OpenAILLMService")

        def probe_with(*settings: str):
            args = argparse.Namespace(setting=list(settings), kwarg=None)
            with pytest.raises(SystemExit) as exit_info:
                asyncio.run(probe.probe_one(unit, info, None, args))
            return exit_info.value.code

        probe_with('extra={"reasoning_effort": "low"}', "speed=1.5", "x=none")
        assert seen == [{"extra": {"reasoning_effort": "low"}, "speed": 1.5, "x": None}]
        assert str(probe_with("extra={not json")).startswith("expected JSON")

    def test_too_many_models_rejected(self):
        result = self._run(
            "run", "--service", "OpenAILLMService", *sum([["--model", m] for m in "abcd"], [])
        )
        assert result.returncode != 0
        assert "at most 3" in result.stderr

    def test_settings_reach_services_that_forward_kwargs(self, units):
        """A constructor taking ``**kwargs`` still gets the model and settings."""
        import importlib

        import probe

        unit, info = _service(units, "OpenAIResponsesLLMService")
        cls = getattr(importlib.import_module(info.module), info.name)
        entry = next((e for e in unit.registry if info.name in e.get("class_names", [])), None)
        kwargs, _ = probe.build_kwargs(
            cls,
            unit,
            entry,
            model="gpt-5-mini",
            settings_overrides={"system_instruction": "Be brief."},
            kwarg_overrides={},
        )
        assert kwargs["settings"].model == "gpt-5-mini"
        assert kwargs["settings"].system_instruction == "Be brief."


class TestPublish:
    """publish.py against a fake git/gh so nothing leaves the machine."""

    class FakeShell:
        def __init__(
            self, open_prs=None, branches=None, commits=None, label_prs=None, push_failures=0
        ):
            self.calls = []
            # How many `git push` calls lose to another group's push before one lands.
            self.push_failures = push_failures
            self.open_prs = open_prs or {}
            self.branches = set(branches or [])
            self.commits = commits or {}  # branch -> [(subject, body), ...]
            self.label_prs = label_prs or []  # rows for `gh pr list --label`
            # number -> [path added, or (path, changeType)]
            self.pr_files = {}
            self.pr_counter = 100

        def run(self, *args, cwd=None, check=True):
            self.calls.append(args)
            if args[:2] == ("git", "push") and self.push_failures:
                self.push_failures -= 1
                raise RuntimeError("git push: ! [rejected] main -> main (fetch first)")
            if args[:3] == ("gh", "pr", "list") and "--label" in args:
                return json.dumps(self.label_prs)
            if args[:3] == ("gh", "pr", "list"):
                head = args[args.index("--head") + 1]
                url = self.open_prs.get(head)
                return json.dumps([{"url": url}] if url else [])
            if args[:3] == ("gh", "pr", "view") and "files" in args:
                files = [
                    {"path": f, "changeType": "ADDED"}
                    if isinstance(f, str)
                    else {"path": f[0], "changeType": f[1]}
                    for f in self.pr_files.get(args[3], [])
                ]
                return json.dumps({"files": files})
            if args[:3] == ("gh", "pr", "create"):
                self.pr_counter += 1
                return f"https://github.com/pipecat-ai/pipecat/pull/{self.pr_counter}\n"
            if args[:2] == ("git", "rev-list"):
                branch = args[-1].split("..")[-1]
                return "\n".join(f"{branch}@{i}" for i in range(len(self.commits.get(branch, ()))))
            if args[:2] == ("git", "log"):
                ref, _, index = args[-1].rpartition("@")
                if ref in self.commits:
                    subject, body = self.commits[ref][int(index)]
                    return (subject if "--format=%s" in args else body) + "\n"
                return (
                    "Default FireworksLLMService to gpt-oss-120b\n"
                    if "--format=%s" in args
                    else "Body.\n"
                )
            if args[:3] == ("gh", "issue", "list"):
                return "[]"
            if args[:3] == ("gh", "issue", "create"):
                return "https://github.com/pipecat-ai/provider-watch-reports/issues/1\n"
            return ""

        def ok(self, *args, cwd=None):
            self.calls.append(args)
            if args[:2] == ("git", "rev-parse"):
                return args[-1] in self.branches
            if args[:2] == ("git", "diff"):
                return False  # something is staged
            return True

    @pytest.fixture
    def reports_dir(self, tmp_path):
        import publish

        def write(unit, branch):
            path = tmp_path / "reports" / unit / "2026-08-20.md"
            path.parent.mkdir(parents=True)
            path.write_text(
                f"---\nservice: {unit}\nprs:\n  - branch: {branch}\n"
                f"    state: branch\n    summary: s\n---\n\n# R\n\n## PRs\n"
                f"- `{branch}` — review: `git show {branch}` — s\n",
                encoding="utf-8",
            )

        write("fireworks/llm", "provider-watch/fireworks-llm-default")
        write("groq/llm", "provider-watch/groq-llm-example")
        write("ollama/llm", "provider-watch/ollama-llm-default")
        return tmp_path, publish

    def test_opens_and_adopts(self, reports_dir):
        tmp_path, publish = reports_dir
        sh = self.FakeShell(
            open_prs={
                "provider-watch/groq-llm-example": "https://github.com/pipecat-ai/pipecat/pull/7"
            },
            branches=[
                "provider-watch/fireworks-llm-default",
                "provider-watch/groq-llm-example",
                "provider-watch/ollama-llm-default",
            ],
        )
        reports = publish.load_reports(tmp_path, "2026-08-20")
        outcome = publish.publish_prs(
            reports,
            sh=sh,
            repo_root=tmp_path,
            pipecat_repo="pipecat-ai/pipecat",
            reports_repo="pipecat-ai/provider-watch-reports",
            date="2026-08-20",
        )
        assert outcome.opened == [
            "https://github.com/pipecat-ai/pipecat/pull/101",
            "https://github.com/pipecat-ai/pipecat/pull/102",
        ]
        assert outcome.adopted == ["https://github.com/pipecat-ai/pipecat/pull/7"]

        fireworks = (tmp_path / "reports/fireworks/llm/2026-08-20.md").read_text(encoding="utf-8")
        assert (
            "state: open" in fireworks
            and "url: https://github.com/pipecat-ai/pipecat/pull/101" in fireworks
        )
        assert "- https://github.com/pipecat-ai/pipecat/pull/101 — s" in fireworks
        assert "git diff" not in fireworks
        ollama = (tmp_path / "reports/ollama/llm/2026-08-20.md").read_text(encoding="utf-8")
        assert (
            "state: open" in ollama
            and "url: https://github.com/pipecat-ai/pipecat/pull/102" in ollama
        )

        pushes = [c for c in sh.calls if c[:2] == ("git", "push")]
        assert pushes == [
            ("git", "push", "-u", "origin", "provider-watch/fireworks-llm-default"),
            ("git", "push", "-u", "origin", "provider-watch/ollama-llm-default"),
        ]
        create = next(c for c in sh.calls if c[:3] == ("gh", "pr", "create"))
        assert "--draft" in create and "--label" in create
        assert create[create.index("--title") + 1] == "Default FireworksLLMService to gpt-oss-120b"
        assert "reports/fireworks/llm/2026-08-20.md" in create[create.index("--body") + 1]

    def test_multi_commit_branch_stitches_pr(self, tmp_path):
        import publish

        branch = "provider-watch/cartesia-tts-updates"
        path = tmp_path / "reports/cartesia/tts/2026-08-20.md"
        path.parent.mkdir(parents=True)
        path.write_text(
            f"---\nservice: cartesia/tts\nprs:\n  - branch: {branch}\n"
            f"    state: branch\n    summary: Track Cartesia's sonic-4 rollout\n---\n\n"
            f"# R\n\n## PRs\n- `{branch}` — review: `git show {branch}` — s\n",
            encoding="utf-8",
        )
        sh = self.FakeShell(
            branches=[branch],
            commits={
                branch: [
                    ("Default CartesiaTTSService to sonic-4", "Sonic body."),
                    ("Fix the retired sonic-2 in the eval fallback", "Eval body."),
                ]
            },
        )
        reports = publish.load_reports(tmp_path, "2026-08-20")
        outcome = publish.publish_prs(
            reports,
            sh=sh,
            repo_root=tmp_path,
            pipecat_repo="pipecat-ai/pipecat",
            reports_repo="pipecat-ai/provider-watch-reports",
            date="2026-08-20",
        )
        assert len(outcome.opened) == 1
        create = next(c for c in sh.calls if c[:3] == ("gh", "pr", "create"))
        assert create[create.index("--title") + 1] == "Track Cartesia's sonic-4 rollout"
        body = create[create.index("--body") + 1]
        assert "## Default CartesiaTTSService to sonic-4\n\nSonic body." in body
        assert "## Fix the retired sonic-2 in the eval fallback\n\nEval body." in body
        assert body.index("sonic-4") < body.index("retired sonic-2")

    def test_renames_changelog_fragments_to_pr_number(self, tmp_path):
        import publish

        branch = "provider-watch/cartesia-tts-updates"
        frags = [
            "changelog/+cartesia-normalization.added.md",
            "changelog/+cartesia-locale.added.md",
            "changelog/+cartesia-sonic.fixed.md",
            "changelog/999.changed.md",
        ]
        sh = self.FakeShell(
            label_prs=[
                {
                    "number": 101,
                    "headRefName": branch,
                    "headRepositoryOwner": {"login": "pipecat-ai"},
                }
            ],
        )
        sh.pr_files = {"101": frags}
        assert publish.rename_open_pr_fragments(sh, tmp_path, "pipecat-ai/pipecat") == []
        moves = [c for c in sh.calls if c[:2] == ("git", "mv")]
        assert moves == [
            ("git", "mv", "changelog/+cartesia-locale.added.md", "changelog/101.added.md"),
            ("git", "mv", "changelog/+cartesia-normalization.added.md", "changelog/101.added.2.md"),
            ("git", "mv", "changelog/+cartesia-sonic.fixed.md", "changelog/101.fixed.md"),
            ("git", "mv", "changelog/999.changed.md", "changelog/101.changed.md"),
        ]
        assert any(c[:2] == ("git", "commit") and "#101" in c[-1] for c in sh.calls)
        assert ("git", "push", "origin", f"HEAD:refs/heads/{branch}") in [
            c[:4] for c in sh.calls if c[:2] == ("git", "push")
        ]

    def test_renames_only_fragments_the_pr_adds(self, tmp_path):
        import publish

        branch = "provider-watch/together-llm-reasoning-effort"
        sh = self.FakeShell(
            label_prs=[
                {
                    "number": 6437,
                    "headRefName": branch,
                    "headRepositoryOwner": {"login": "pipecat-ai"},
                }
            ],
        )
        sh.pr_files = {
            "6437": [
                "changelog/+together-reasoning-effort.added.md",
                ("changelog/6385.added.md", "MODIFIED"),
                ("changelog/6387.fixed.md", "REMOVED"),
                "src/pipecat/services/together/llm.py",
            ]
        }
        assert publish.rename_open_pr_fragments(sh, tmp_path, "pipecat-ai/pipecat") == []
        moves = [c for c in sh.calls if c[:2] == ("git", "mv")]
        assert moves == [
            (
                "git",
                "mv",
                "changelog/+together-reasoning-effort.added.md",
                "changelog/6437.added.md",
            )
        ]

    def test_sweep_leaves_correct_and_non_bot_prs_alone(self, tmp_path):
        import publish

        sh = self.FakeShell(
            label_prs=[
                {
                    "number": 5528,
                    "headRefName": "provider-watch/deepseek-thinking",
                    "headRepositoryOwner": {"login": "pipecat-ai"},
                },
                {
                    "number": 5529,
                    "headRefName": "provider-watch/anthropic-output-config",
                    "headRepositoryOwner": {"login": "pipecat-ai"},
                },
                {
                    "number": 2849,
                    "headRefName": "feature/aws-languages",
                    "headRepositoryOwner": {"login": "someone"},
                },
            ],
        )
        sh.pr_files = {
            "5528": ["changelog/+deepseek-thinking.added.md", "src/x.py"],
            "5529": ["changelog/5529.added.md"],
        }
        skipped = publish.rename_open_pr_fragments(sh, tmp_path, "pipecat-ai/pipecat")
        assert skipped == []
        assert (
            "git",
            "mv",
            "changelog/+deepseek-thinking.added.md",
            "changelog/5528.added.md",
        ) in sh.calls
        assert ("git", "push", "origin", "HEAD:refs/heads/provider-watch/deepseek-thinking") in [
            c[:4] for c in sh.calls if c[:2] == ("git", "push")
        ]
        # The correctly named PR and the community PR are left alone.
        assert len([c for c in sh.calls if c[:2] == ("git", "fetch")]) == 1

    def test_second_pass_is_a_no_op(self, reports_dir):
        tmp_path, publish = reports_dir
        sh = self.FakeShell(
            branches=[
                "provider-watch/fireworks-llm-default",
                "provider-watch/groq-llm-example",
                "provider-watch/ollama-llm-default",
            ]
        )
        kwargs = dict(
            sh=sh,
            repo_root=tmp_path,
            pipecat_repo="p/p",
            reports_repo="p/r",
            date="2026-08-20",
        )
        publish.publish_prs(publish.load_reports(tmp_path, "2026-08-20"), **kwargs)
        before = len([c for c in sh.calls if c[:3] == ("gh", "pr", "create")])
        publish.publish_prs(publish.load_reports(tmp_path, "2026-08-20"), **kwargs)
        after = len([c for c in sh.calls if c[:3] == ("gh", "pr", "create")])
        assert before == 3 and after == 3

    def test_push_reports_retries_until_the_push_lands(self, reports_dir):
        tmp_path, publish = reports_dir
        sh = self.FakeShell(push_failures=2)
        assert publish.push_reports(sh, tmp_path, "2026-08-20")
        pushes_and_pulls = [c[:2] for c in sh.calls if c[:2] in (("git", "push"), ("git", "pull"))]
        assert pushes_and_pulls == [("git", "push"), ("git", "pull")] * 2 + [("git", "push")]

    def test_push_reports_gives_up_after_push_attempts(self, reports_dir):
        tmp_path, publish = reports_dir
        sh = self.FakeShell(push_failures=publish.PUSH_ATTEMPTS)
        with pytest.raises(RuntimeError):
            publish.push_reports(sh, tmp_path, "2026-08-20")
        assert sh.calls.count(("git", "push")) == publish.PUSH_ATTEMPTS

    def test_ensure_digest_keeps_the_rendered_digest(self, reports_dir):
        tmp_path, publish = reports_dir
        digest_file = tmp_path / "digests" / "2026-08-20.md"
        digest_file.parent.mkdir(parents=True)
        digest_file.write_text(
            "# Provider watch — 2026-08-20\n\n- authored highlight\n", encoding="utf-8"
        )
        assert publish.ensure_digest(tmp_path, "2026-08-20", "o/r") == digest_file
        assert "authored highlight" in digest_file.read_text(encoding="utf-8")

    def test_ensure_digest_renders_plain_when_missing(self, reports_dir):
        tmp_path, publish = reports_dir
        out = publish.ensure_digest(tmp_path, "2026-08-20", "o/r")
        text = out.read_text(encoding="utf-8")
        assert out == tmp_path / "digests" / "2026-08-20.md"
        assert "3 units researched" in text and "fireworks/llm" in text

    def test_issue_body_keeps_the_digest_highlights_and_links_it(self, reports_dir):
        tmp_path, publish = reports_dir
        digest_file = tmp_path / "digests" / "2026-08-20.md"
        digest_file.parent.mkdir(parents=True)
        digest_file.write_text(
            "# Provider watch — 2026-08-20\n\n- authored highlight\n\n**3 units researched** — …\n",
            encoding="utf-8",
        )
        body = publish.issue_body(tmp_path, "2026-08-20", "o/r", digest_file)

        assert body.startswith("# Provider watch — 2026-08-20\n\n- authored highlight\n")
        assert "3 units researched" in body and "fireworks/llm" in body

    def test_worth_an_issue(self, reports_dir, tmp_path):
        _, publish = reports_dir
        assert publish.worth_an_issue(publish.load_reports(tmp_path, "2026-08-20"))
        quiet = tmp_path / "quiet" / "reports" / "groq" / "llm"
        quiet.mkdir(parents=True)
        (quiet / "2026-08-20.md").write_text(
            "---\nservice: groq/llm\ngaps: []\nprs: []\nerror: null\n---\n",
            encoding="utf-8",
        )
        assert not publish.worth_an_issue(publish.load_reports(tmp_path / "quiet", "2026-08-20"))
        (quiet / "2026-08-20.md").write_text(
            "---\nservice: groq/llm\nerror: boom\n---\n", encoding="utf-8"
        )
        assert publish.worth_an_issue(publish.load_reports(tmp_path / "quiet", "2026-08-20"))

    def test_missing_branch_is_skipped(self, reports_dir):
        tmp_path, publish = reports_dir
        sh = self.FakeShell(branches=[])
        outcome = publish.publish_prs(
            publish.load_reports(tmp_path, "2026-08-20"),
            sh=sh,
            repo_root=tmp_path,
            pipecat_repo="p/p",
            reports_repo="p/r",
            date="2026-08-20",
        )
        assert len(outcome.skipped) == 3 and not outcome.opened


class TestSdkVersions:
    """probe.py sdk-versions: SDK derivation from pyproject, no network."""

    @pytest.fixture
    def probe(self):
        import probe

        return probe

    def test_sdk_requirements_come_from_pyproject_extras(self, probe, units):
        azure = [u for u in units if u.provider == "azure"]
        reqs = probe.sdk_requirements("azure", azure)
        assert any(r.startswith("azure-cognitiveservices-speech") for r in reqs)
        assert not any(r.startswith("pipecat-ai") for r in reqs)

        google = [u for u in units if u.provider == "google"]
        names = {
            r.split(">")[0].split("<")[0].split("=")[0]
            for r in probe.sdk_requirements("google", google)
        }
        assert {"google-genai", "google-cloud-speech", "google-cloud-texttospeech"} <= names

    def test_thin_wrappers_fall_back_to_openai(self, probe, units):
        groq = [u for u in units if u.provider == "groq"]
        reqs = probe.sdk_requirements("groq", groq)
        assert any(r.startswith("groq") for r in reqs)  # groq has its own extra
        cerebras = [u for u in units if u.provider == "cerebras"]
        reqs = probe.sdk_requirements("cerebras", cerebras)
        assert reqs and all(r.startswith("openai") for r in reqs)
