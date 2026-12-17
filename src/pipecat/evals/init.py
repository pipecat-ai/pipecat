#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""The files ``pipecat eval init`` writes: a hosted judge and caller, and their keys.

pipecat eval's built-in judge and simulated caller are local Ollama. A hosted one is
a ``factory:``, a dotted path to a function that takes its YAML block and returns the
service. ``pipecat eval init`` writes a ready-made pair into a bot's directory:

- ``eval_judge.py``: the factories, TypeSafe's Jev (``classifier``) and an OpenAI
  model (``llm``);
- ``eval-judge.yaml``: a judge and simulator naming them, for
  ``pipecat eval convert --judge-config eval-judge.yaml`` (which also writes the blocks
  into every scenario it drafts);
- ``.env.eval.example``: the keys they need, and ``.env.eval``, a copy to fill in.

pipecat eval puts its working directory on ``sys.path``, so run it from the directory
these were written to and ``eval_judge.classifier`` resolves.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

JUDGE_MODULE = "eval_judge.py"
JUDGE_CONFIG = "eval-judge.yaml"
ENV_FILE = ".env.eval"
ENV_EXAMPLE = ".env.eval.example"

EVAL_JUDGE_PY = '''\
"""The models `pipecat eval` judges and drafts with, named by ``factory:`` in eval-judge.yaml.

Written by `pipecat eval init`; edit freely. pipecat's built-in judge and caller are
local Ollama; a hosted one is a factory, a dotted path to a function that takes its
YAML block and returns the service. pipecat eval puts its working directory on
``sys.path``, so from this directory a block names these as ``eval_judge.classifier``
and ``eval_judge.llm``. They run in the eval harness, never in the bot.

Needs pipecat's ``typesafe`` and ``openai`` extras. Keys come from the environment,
else ``.env.eval`` beside this file (gitignored). Read from the file, they never
enter the environment, so a bot ``pipecat eval`` spawns never sees them.
"""

import os
from pathlib import Path

from dotenv import dotenv_values
from pipecat.classifiers.typesafe.jev.classifier import JevClassifier
from pipecat.services.openai.llm import OpenAILLMService

EVAL_ENV = Path(__file__).with_name(".env.eval")


def _key(name: str) -> str:
    value = os.environ.get(name) or dotenv_values(EVAL_ENV).get(name)
    if not value:
        raise ValueError(f"{name} is not set: put it in {EVAL_ENV.name}")
    return value


def classifier(config: dict) -> JevClassifier:
    """TypeSafe's Jev decides each verdict: hosted, a few hundred milliseconds, cheap."""
    return JevClassifier(api_key=_key("TYPESAFE_API_KEY"), model=config["model"], timeout=2.5)


def llm(config: dict) -> OpenAILLMService:
    """An OpenAI model: the judge's explainer, the simulated caller, or the drafter."""
    return OpenAILLMService(
        api_key=_key("OPENAI_API_KEY"),
        settings=OpenAILLMService.Settings(
            model=config["model"], extra=dict(config.get("extra") or {})
        ),
    )
'''

EVAL_JUDGE_YAML = """\
# The judge and simulated caller for this bot's `pipecat eval` scenarios, with the
# factories in eval_judge.py (keys in .env.eval). Written by `pipecat eval init`. Used by
#   pipecat eval convert <call> --judge-config eval-judge.yaml
# which drafts with the explainer, checks the draft with this judge, and writes these
# blocks into the drafted file, so it judges and calls with them.
judge:
  eval:
    factory: eval_judge.classifier   # Jev decides every verdict
    model: jev-1.13.0
    explainer:                        # OpenAI writes the reasons (and drafts for convert)
      factory: eval_judge.llm
      model: gpt-4.1
      extra: {temperature: 0}
simulator:                            # the simulated caller
  factory: eval_judge.llm
  model: gpt-4.1
  extra: {temperature: 1.0}
"""

ENV_EVAL_EXAMPLE = """\
# Keys for pipecat eval's judge and simulated caller (eval_judge.py, eval-judge.yaml).
# Copy to .env.eval and fill in. Never commit .env.eval, and never deploy it: the
# bot has its own keys in its own .env.

# TypeSafe's Jev decides each verdict.
TYPESAFE_API_KEY=

# OpenAI: the judge's explainer, the simulated caller, and convert's drafter.
OPENAI_API_KEY=
"""

# Each file, its contents, and what it is for (printed by the command).
FILES: tuple[tuple[str, str, str], ...] = (
    (JUDGE_MODULE, EVAL_JUDGE_PY, "the judge and caller factories (TypeSafe Jev, OpenAI)"),
    (JUDGE_CONFIG, EVAL_JUDGE_YAML, "the judge and simulator blocks: --judge-config"),
    (ENV_EXAMPLE, ENV_EVAL_EXAMPLE, "the keys they need (commit this one)"),
)


@dataclass
class InitResult:
    """What :func:`write_eval_files` did, for the command to print."""

    written: list[tuple[str, str]]  # (file name, what it is)
    kept: list[str]  # existing files left as they were
    gitignored: bool  # .env.eval was added to .gitignore
    gitignore_missing: bool  # no .gitignore to add it to


def write_eval_files(directory: Path, *, force: bool = False) -> InitResult:
    """Write the judge, its config and the key files into ``directory``.

    An existing file is kept unless ``force``; ``.env.eval`` is never replaced, since
    it holds keys. ``.env.eval`` is added to the directory's ``.gitignore`` when one
    exists and does not already list it.
    """
    directory.mkdir(parents=True, exist_ok=True)
    result = InitResult(written=[], kept=[], gitignored=False, gitignore_missing=False)
    for name, text, what in FILES:
        path = directory / name
        if path.exists() and not force:
            result.kept.append(name)
            continue
        path.write_text(text, encoding="utf-8")
        result.written.append((name, what))
    env = directory / ENV_FILE
    if env.exists():
        result.kept.append(ENV_FILE)
    else:
        env.write_text(ENV_EVAL_EXAMPLE, encoding="utf-8")
        result.written.append((ENV_FILE, "fill in TYPESAFE_API_KEY and OPENAI_API_KEY"))
    gitignore = directory / ".gitignore"
    if not gitignore.is_file():
        result.gitignore_missing = True
    else:
        lines = gitignore.read_text(encoding="utf-8").splitlines()
        if not any(line.strip() in (ENV_FILE, f"/{ENV_FILE}") for line in lines):
            text = gitignore.read_text(encoding="utf-8")
            sep = "" if not text or text.endswith("\n") else "\n"
            gitignore.write_text(f"{text}{sep}{ENV_FILE}\n", encoding="utf-8")
            result.gitignored = True
    return result
