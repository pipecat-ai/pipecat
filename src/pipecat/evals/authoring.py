#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Draft scenario files from saved conversations.

``pipecat eval convert`` reads a conversation recording
(:mod:`pipecat.evals.conversation`) and drafts a scenario file from it:

- a scripted replay: the user's turns verbatim, each call the bot made as a
  ``function_call`` expectation on its turn, and an LLM-drafted ``eval:``
  criterion on the bot's replies;
- a simulation: an LLM-drafted ``persona:``, ``goal:``, ``success:`` and
  judged ``metrics:`` that send a simulated caller down the same path.

A simulation draft is checked, and redrafted with the reason when it fails:

- every fact the caller gave that the bot used in a call (a phone number, an
  email, a date) must be in the persona or goal, verbatim: the simulated
  caller knows only what those say, and invents the rest;
- with a judge, the recording is judged against the draft. With ``focus``
  (the call went wrong) the recorded call must fail ``success``; without it,
  it must pass. And a metric must not fail the bot's first reply, since
  every metric is judged on every reply.

A check still failing on the last attempt is written into the file's header
for review, not raised. Drafted assertions are a starting point; review every
one before the first run.
"""

import json
import math
import re
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml
from loguru import logger

from pipecat.evals.scenario import _load_mapping
from pipecat.evals.services import DEFAULT_OLLAMA_JUDGE_MODEL, llm_service_from_config
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.services.llm_service import LLMService, run_schema_inference

KINDS = ("scripted", "simulation")
REPLAY_NAME = "replay"
SIMULATION_NAME = "simulation"

# Drafting is offline authoring: generous bounds favor draft quality over latency.
_DRAFT_TIMEOUT_S = 300.0
# Budget covers reasoning tokens: thinking drafting LLM needs headroom beyond
# draft JSON itself.
_DRAFT_MAX_TOKENS = 8192
# Attempts per draft: local drafting model flakes, so a bad answer gets two retries.
_DRAFT_ATTEMPTS = 3

# One-shot hook, called before the first retried draft attempt; the CLI turns
# verbose logging on here so retries are visible without ``-v``.
on_first_retry: Callable[[], None] | None = None

# Default drafting LLM: judge model with reasoning on. Drafting is offline
# authoring, so reasoning buys draft quality at no cost that matters.
_DEFAULT_DRAFTER = {
    "service": "ollama",
    "model": DEFAULT_OLLAMA_JUDGE_MODEL,
    "extra": {"reasoning_effort": "high"},
}

DRAFT_SYSTEM_INSTRUCTION = (
    "You write test assertions for a voice AI bot from a recorded conversation "
    "between a user and the bot. Criteria are short, concrete statements a judge "
    "can answer yes or no about one reply or the whole conversation. Answer only "
    "with JSON in the requested shape."
)


@dataclass
class ConversationTurn:
    """One user turn and the bot's reply to it.

    Parameters:
        user: What the user said; ``None`` for the bot speaking first.
        calls: Calls the bot made in its reply, each ``{"name", "args"}``.
        bot: What the bot said in reply; ``None`` when it said nothing.
    """

    user: str | None
    calls: list[dict] = field(default_factory=list)
    bot: str | None = None


class DraftError(Exception):
    """Drafting LLM is unreachable or returns no usable draft."""


# A check on a parsed draft: the problems it found, each a sentence the
# drafting LLM is told on its next attempt; empty when the draft is good.
DraftCheck = Callable[[Any], Awaitable[list[str]]]

_NUMBER_WORDS = {
    "zero": "0", "oh": "0", "one": "1", "two": "2", "three": "3", "four": "4",
    "five": "5", "six": "6", "seven": "7", "eight": "8", "nine": "9",
}  # fmt: skip


def normalized(text: str) -> str:
    """``text`` lowercased, spoken digits as digits, only letters and digits kept.

    So ``"five five five, one two three"`` and ``"555-123"`` compare equal.
    """
    words: list[str] = re.findall(r"[a-z0-9]+", text.lower())
    return "".join(_NUMBER_WORDS.get(w, w) for w in words)


def caller_facts(turns: list["ConversationTurn"]) -> list[str]:
    """The values the bot called its tools with that the caller said first.

    A phone number, an email or a name the caller gave and the bot looked up
    is what a simulated caller must be told to say; values the bot chose
    itself (an ID from a lookup's result) never appear in what the caller
    said, so they are left out. Compared :func:`normalized`; three
    characters or more, so a stray digit doesn't count.
    """
    said = normalized(" ".join(t.user for t in turns if t.user))
    facts: list[str] = []

    def collect(value: Any) -> None:
        if isinstance(value, dict):
            for v in value.values():
                collect(v)
        elif isinstance(value, list):
            for v in value:
                collect(v)
        elif isinstance(value, str | int) and not isinstance(value, bool):
            text = str(value).strip()
            key = normalized(text)
            if len(key) >= 3 and key in said and text not in facts:
                facts.append(text)

    for turn in turns:
        for call in turn.calls:
            collect(call.get("args"))
    return facts


def load_conversation(path: str | Path) -> list[dict]:
    """Read a conversation file's messages.

    Raises:
        ValueError: If the file is not a JSON list of messages.
    """
    path = Path(path)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        raise ValueError(f"{path}: not JSON ({e})") from e
    if not isinstance(data, list) or not all(isinstance(m, dict) for m in data):
        raise ValueError(f"{path}: a conversation file is a JSON list of messages")
    return data


def is_conversation_file(path: str | Path) -> bool:
    """Whether a file is a conversation recording: a JSON list of messages with ``role`` keys.

    A file that is unreadable, not JSON, or any other shape counts as not a
    recording.

    Args:
        path: Path to any file.

    Returns:
        True when the file holds a non-empty JSON list of mappings, each with a ``role``.
    """
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return False
    return (
        isinstance(data, list)
        and bool(data)
        and all(isinstance(m, dict) and "role" in m for m in data)
    )


def repro_path(conversation: str | Path) -> Path:
    """Draft path beside a recording: ``<stem>.conversation.json`` → ``<stem>.repro.yaml``."""
    conversation = Path(conversation)
    stem = conversation.name
    for suffix in (".conversation.json", ".json"):
        if stem.endswith(suffix):
            stem = stem[: -len(suffix)]
            break
    return conversation.with_name(f"{stem}.repro.yaml")


def conversation_turns(messages: list[dict]) -> list[ConversationTurn]:
    """Group a conversation's messages into turns.

    Bot speech before any user turn becomes an observe turn (``user`` is
    ``None``). Cancelled calls are dropped.

    Raises:
        ValueError: If the conversation is empty or holds an unknown role.
    """
    if not messages:
        raise ValueError("conversation is empty")
    turns: list[ConversationTurn] = []
    for message in messages:
        role = message.get("role")
        if role == "user":
            turns.append(ConversationTurn(user=str(message.get("content", ""))))
            continue
        if role not in ("assistant", "tool_call"):
            raise ValueError(f"unknown conversation role: {role!r}")
        if not turns:
            turns.append(ConversationTurn(user=None))
        turn = turns[-1]
        if role == "tool_call":
            if message.get("cancelled"):
                continue
            turn.calls.append(
                {"name": str(message.get("name", "")), "args": message.get("arguments") or {}}
            )
        else:
            content = str(message.get("content", ""))
            turn.bot = content if turn.bot is None else f"{turn.bot} {content}"
    return turns


def scripted_scenario(
    turns: list[ConversationTurn], *, name: str, criteria: list[str] | None = None
) -> dict:
    """Build a scripted replay scenario from conversation turns.

    Args:
        turns: The conversation's turns.
        name: The scenario's ``name:``.
        criteria: ``eval:`` criterion per bot reply, in order; empty or missing
            entries leave that reply's ``response`` expectation bare.

    Returns:
        The scenario's mapping.
    """
    criteria = list(criteria or [])
    replies = 0
    entries: list[dict] = []
    for turn in turns:
        entry: dict[str, Any] = {}
        if turn.user is not None:
            entry["user"] = turn.user
        expect: list[dict] = []
        if turn.calls:
            calls = [
                {"name": c["name"], "args": c["args"]} if c["args"] else {"name": c["name"]}
                for c in turn.calls
            ]
            expect.append({"event": "function_call", "calls": calls})
        if turn.bot is not None:
            response: dict[str, Any] = {"event": "response"}
            criterion = criteria[replies] if replies < len(criteria) else ""
            if criterion:
                response["eval"] = criterion
            if turn.calls:
                # Bot may speak before or after its call.
                response["check_from"] = "turn_start"
            expect.append(response)
            replies += 1
        if expect:
            entry["expect"] = expect
        entries.append(entry)
    return {"name": name, "turns": entries}


def simulation_scenario(draft: dict, *, name: str) -> dict:
    """Build a simulation scenario from a drafted persona, goal, success and metrics."""
    scenario: dict[str, Any] = {
        "name": name,
        "persona": draft["persona"],
        "goal": draft["goal"],
        "success": draft["success"],
    }
    metrics = [
        {"name": m["name"], "criterion": m["criterion"]}
        for m in draft.get("metrics") or []
        if m.get("name") and m.get("criterion")
    ]
    if metrics:
        scenario["metrics"] = metrics
    return scenario


def render_scenario_file(
    file_name: str,
    scenarios: list[dict],
    *,
    source: str,
    notes: Sequence[str] = (),
    blocks: dict | None = None,
) -> str:
    """Render a scenario file's YAML, headed by a draft notice naming its source.

    ``notes`` are checks the draft still failed; each heads the file as a line
    to review. ``blocks`` (``judge:``, ``user:``, ``simulator:``) go at the
    file's top level, so every scenario in it uses them.
    """
    header = (
        f"# Drafted by `pipecat eval convert` from {source}.\n"
        "# Generated draft: review every drafted assertion before first run.\n"
    )
    for note in notes:
        # A note may carry newlines (a judge's reason); every line must stay a comment.
        for line in note.splitlines():
            header += f"# REVIEW: {line}\n"
    body = yaml.safe_dump(
        {"name": file_name, **(blocks or {}), "scenarios": scenarios},
        sort_keys=False,
        allow_unicode=True,
        width=100,
    )
    return header + body


def drafting_llm(judge_config: str | Path | None = None) -> LLMService[Any]:
    """Build the LLM that drafts assertions.

    Default is the judge's local Ollama model with reasoning on
    (:data:`_DEFAULT_DRAFTER`). ``judge_config`` names a scenario file
    whose ``judge.eval`` block (top level, else first scenario's) supplies it:
    its ``explainer:`` LLM when set, else the block's own LLM.

    Raises:
        ValueError: If the file has no ``judge.eval`` block, or the block's
            factory returns something other than an LLM service.
    """
    if judge_config is None:
        return llm_service_from_config(dict(_DEFAULT_DRAFTER), where="convert")
    path = Path(judge_config)
    data = _load_mapping(path)
    candidates = [data] + [e for e in data.get("scenarios") or [] if isinstance(e, dict)]
    block = next(
        (
            c["judge"]["eval"]
            for c in candidates
            if isinstance(c.get("judge"), dict) and isinstance(c["judge"].get("eval"), dict)
        ),
        None,
    )
    if block is None:
        raise ValueError(f"{path}: no judge.eval block to draft with")
    explainer = block.get("explainer")
    if isinstance(explainer, dict):
        config, where = explainer, "judge.eval.explainer"
    else:
        config, where = block, "judge.eval"
    built = llm_service_from_config(config, where=where)
    if not isinstance(built, LLMService):
        raise ValueError(
            f"{path}: {where}.factory returned {type(built).__name__}, not an LLM service; "
            "set judge.eval.explainer to an LLM block to draft with"
        )
    return built


def _object(properties: dict[str, Any]) -> dict[str, Any]:
    """Schema for an object with exactly these properties, all required."""
    return {
        "type": "object",
        "properties": properties,
        "required": list(properties),
        "additionalProperties": False,
    }


def criteria_schema() -> dict[str, Any]:
    """Response schema for scripted criteria: one string per bot reply."""
    return _object({"criteria": {"type": "array", "items": {"type": "string"}}})


def simulation_schema() -> dict[str, Any]:
    """Response schema for a simulation draft."""
    metric = _object({"name": {"type": "string"}, "criterion": {"type": "string"}})
    return _object(
        {
            "persona": {"type": "string"},
            "goal": {"type": "string"},
            "success": {"type": "string"},
            "metrics": {"type": "array", "items": metric},
        }
    )


def transcript_text(turns: list[ConversationTurn]) -> str:
    """Conversation as numbered lines; bot replies numbered from 1."""
    lines: list[str] = []
    reply = 0
    for turn in turns:
        if turn.user is not None:
            lines.append(f"User: {turn.user}")
        for call in turn.calls:
            lines.append(f"(bot calls {call['name']} {json.dumps(call['args'])})")
        if turn.bot is not None:
            reply += 1
            lines.append(f"Bot reply {reply}: {turn.bot}")
    return "\n".join(lines)


def criteria_prompt(turns: list[ConversationTurn], focus: str | None) -> str:
    """Ask for one ``eval:`` criterion per bot reply."""
    replies = sum(1 for t in turns if t.bot is not None)
    focus_line = (
        f"What went wrong in this conversation: {focus}\n"
        "Write criteria that catch that failure on the replies where it shows; "
        "use an empty string for replies unrelated to it.\n"
        if focus
        else "Write a criterion for each reply describing what a correct reply does.\n"
    )
    return (
        f"Conversation:\n{transcript_text(turns)}\n\n"
        f"{focus_line}"
        "Each criterion is concrete: it names the facts, actions or wording a "
        "correct reply shows, drawn from the conversation.\n"
        f'Answer with {{"criteria": [...]}} holding exactly {replies} strings, '
        "one per bot reply in order."
    )


def simulation_prompt(turns: list[ConversationTurn], focus: str | None) -> str:
    """Ask for a persona, goal, success criterion and judged metrics."""
    facts = caller_facts(turns)
    facts_lines = (
        "Details the caller gave that the bot used in its calls: "
        + ", ".join(json.dumps(f) for f in facts)
        + ". Each must appear in the persona or goal, exactly as the caller gave it.\n"
        if facts
        else ""
    )
    success_line = (
        "Success is what a correct bot does instead: it must not accept the failure "
        "above, or a softer version of it (asking the caller to call back, "
        "transferring them, or ending the call without doing what they wanted).\n"
        if focus
        else ""
    )
    focus_line = (
        f"What went wrong in this conversation: {focus}\n"
        "Make success and metrics catch that failure.\n"
        if focus
        else ""
    )
    return (
        f"Conversation:\n{transcript_text(turns)}\n\n"
        f"{focus_line}"
        "Draft a simulated caller who would lead the bot down the same path: "
        "persona (who the caller is and how they talk), goal (what they want), "
        "success (what the bot must do over the whole conversation for the run "
        "to pass), and metrics (each a name and a criterion every bot reply "
        "should satisfy).\n"
        "Be specific. Carry the conversation's concrete details (names, numbers, "
        "items, errors) into persona, goal and success. Success is prose that "
        "spells out each thing the bot must do, in order. Write one metric per "
        "distinct bot behavior the conversation shows; metrics must not be empty.\n"
        f"{facts_lines}"
        "The simulated caller knows only what the persona and goal say, and makes "
        "up anything else it is asked for. So write into the persona every detail "
        "the caller gives, exactly as the caller gave it (digits, spelling, with or "
        "without a country code), and say the caller has no other identifying "
        "details, so it never offers a made-up email, number or account.\n"
        f"{success_line}"
        "Every metric is judged on every bot reply, the first greeting included, "
        'so write each as a condition that holds until it applies ("When the '
        'lookup finds no match, the bot ..."). Whole-conversation outcomes, and '
        "greetings or closings, belong in success, not in metrics."
    )


async def _ask(llm: LLMService[Any], prompt: str, schema: dict[str, Any]) -> dict:
    """One-off drafting call; parsed JSON answer."""
    context = LLMContext(messages=[{"role": "user", "content": prompt}])
    try:
        response = await run_schema_inference(
            llm,
            context,
            max_tokens=_DRAFT_MAX_TOKENS,
            system_instruction=DRAFT_SYSTEM_INSTRUCTION,
            response_schema=schema,
            timeout_s=_DRAFT_TIMEOUT_S,
        )
    except Exception as e:
        raise DraftError(f"drafting LLM call failed: {e.__class__.__name__} ({e})") from e
    if not response:
        raise DraftError("drafting LLM returned an empty response")
    logger.debug(f"Drafting LLM answered: {response}")
    text = response.strip()
    start, end = text.find("{"), text.rfind("}")
    try:
        data = json.loads(text[start : end + 1] if start >= 0 else text)
    except json.JSONDecodeError as e:
        raise DraftError(f"drafting LLM answered with no JSON: {response[:200]!r}") from e
    if not isinstance(data, dict):
        raise DraftError(f"drafting LLM answered with no JSON object: {response[:200]!r}")
    return data


async def _drafted(
    llm: LLMService[Any],
    prompt: str,
    schema: dict[str, Any],
    parse: Callable[[dict], Any],
    check: DraftCheck | None = None,
) -> tuple[Any, list[str]]:
    """Ask, parse and check, retrying up to :data:`_DRAFT_ATTEMPTS` in all.

    Each retry tells the LLM why its last answer was rejected. An answer that
    won't parse fails the attempt; one that parses but fails ``check`` is
    retried too, and on the last attempt kept, with the problems returned
    for review.

    Returns:
        The parsed draft, and the problems ``check`` still found in it.
    """
    global on_first_retry
    rejected = ""
    for attempt in range(1, _DRAFT_ATTEMPTS + 1):
        asked = prompt
        if rejected:
            asked += (
                f"\n\nYour previous answer was rejected: {rejected}\nAnswer again, fixing that."
            )
        try:
            draft = parse(await _ask(llm, asked, schema))
        except DraftError as e:
            if attempt == _DRAFT_ATTEMPTS:
                raise
            rejected = str(e)
        else:
            problems = await check(draft) if check else []
            if not problems or attempt == _DRAFT_ATTEMPTS:
                for problem in problems:
                    logger.warning(f"Draft kept for review: {problem}")
                return draft, problems
            rejected = " ".join(problems)
        if on_first_retry is not None:
            hook, on_first_retry = on_first_retry, None
            hook()
        logger.warning(f"Draft attempt {attempt}/{_DRAFT_ATTEMPTS} failed, retrying: {rejected}")
    raise AssertionError("unreachable")


async def draft_criteria(
    llm: LLMService[Any], turns: list[ConversationTurn], focus: str | None = None
) -> list[str]:
    """Draft one ``eval:`` criterion per bot reply, padded or trimmed to the reply count."""
    replies = sum(1 for t in turns if t.bot is not None)
    if not replies:
        return []

    def parse(data: dict) -> list[str]:
        criteria = data.get("criteria")
        if not isinstance(criteria, list):
            raise DraftError("drafting LLM answered without a 'criteria' list")
        criteria = [str(c).strip() if c else "" for c in criteria][:replies]
        return criteria + [""] * (replies - len(criteria))

    criteria, _ = await _drafted(llm, criteria_prompt(turns, focus), criteria_schema(), parse)
    return criteria


async def draft_simulation(
    llm: LLMService[Any],
    turns: list[ConversationTurn],
    focus: str | None = None,
    check: DraftCheck | None = None,
) -> dict:
    """Draft a simulation's persona, goal, success and metrics.

    A draft missing any of the four, metrics included, or leaving out a
    detail the caller gave (:func:`caller_facts`), fails the attempt and is
    retried with the reason. ``check`` (e.g. :func:`recording_check`) runs on
    each draft that parses; what it still finds on the last attempt is kept
    in the draft's ``"review"`` list.
    """
    facts = caller_facts(turns)

    def text(value: Any) -> str:
        """Field as prose; a list answer joins into sentences."""
        if isinstance(value, list):
            return " ".join(str(v).strip() for v in value if str(v).strip())
        return str(value or "").strip()

    def parse(data: dict) -> dict:
        missing = [k for k in ("persona", "goal", "success") if not text(data.get(k))]
        raw = data.get("metrics")
        metrics = [
            {"name": str(m["name"]).strip(), "criterion": str(m["criterion"]).strip()}
            for m in (raw if isinstance(raw, list) else [])
            if isinstance(m, dict)
            and str(m.get("name") or "").strip()
            and str(m.get("criterion") or "").strip()
        ]
        if not metrics:
            missing.append("metrics")
        if missing:
            raise DraftError(f"drafting LLM left out: {', '.join(missing)}")
        names = [m["name"] for m in metrics]
        duplicates = sorted({n for n in names if names.count(n) > 1})
        if duplicates:
            raise DraftError(
                f"duplicate metric names: {', '.join(duplicates)}; give each metric its own name"
            )
        known = normalized(f"{text(data['persona'])} {text(data['goal'])}")
        absent = [f for f in facts if normalized(f) not in known]
        if absent:
            raise DraftError(
                "the persona must state, exactly as the caller gave them, "
                + ", ".join(json.dumps(f) for f in absent)
                + "; the simulated caller can't know them otherwise and would make them up"
            )
        return {
            "persona": text(data["persona"]),
            "goal": text(data["goal"]),
            "success": text(data["success"]),
            "metrics": metrics,
        }

    draft, problems = await _drafted(
        llm, simulation_prompt(turns, focus), simulation_schema(), parse, check
    )
    return {**draft, "review": problems} if problems else draft


def recording_check(messages: list[dict], judge: dict | None, focus: str | None) -> DraftCheck:
    """A check that judges the recording a simulation was drafted from against the draft.

    With ``focus`` the recorded call went wrong, so it must fail the draft's
    ``success``: a draft it passes accepts the failure. Without, it must pass.
    Either way no metric may fail the bot's first reply: every metric is
    judged on every reply, the greeting included.

    Args:
        messages: The recording's messages.
        judge: The ``judge:`` block to judge with; ``None`` for the default.
        focus: What went wrong in the recording, or ``None``.
    """

    async def check(draft: dict) -> list[str]:
        from pipecat.evals.simulation import _parse_simulation
        from pipecat.evals.simulation_judge import EvalSimulationJudge

        simulation = _parse_simulation(
            {"name": "draft", **{k: v for k, v in draft.items() if k != "review"},
             "judge": judge or {}},
            Path("draft"),
        )  # fmt: skip
        judged = await EvalSimulationJudge(simulation, explain_below=math.inf).judge(messages)
        problems = []
        if judged.goal.verdict == "none":
            problems.append(
                "the judge could not evaluate this success against the recorded call "
                f"({judged.goal.reason}); review success by hand"
            )
        if focus and judged.goal.passed:
            problems.append(
                "the recorded call, which went wrong, passes this success (the judge "
                f"said: {judged.goal.reason}); write success so that call fails it"
            )
        if not focus and judged.goal.verdict == "no":
            problems.append(
                "the recorded call fails this success (the judge said: "
                f"{judged.goal.reason}); write success so that call passes it"
            )
        for metric in judged.metrics:
            first = metric.verdicts[0] if metric.verdicts else None
            if first is not None and first.turn == 1 and not first.passed:
                problems.append(
                    f"metric {metric.name!r} fails the bot's first reply ({first.reason}); "
                    "metrics are judged on every reply, so make it a condition that holds "
                    "until it applies, or move it into success"
                )
        return problems

    return check


# The blocks a drafted file takes from ``--judge-config``, so it runs with the
# judge and caller that checked it.
CONFIG_BLOCKS = ("judge", "user", "simulator")


def config_blocks(judge_config: str | Path | None) -> dict:
    """The ``judge:``, ``user:`` and ``simulator:`` blocks of a scenario file.

    Each from the top level, else the file's first scenario that has it; a
    block the file doesn't have is left out.
    """
    if judge_config is None:
        return {}
    data = _load_mapping(Path(judge_config))
    candidates = [data] + [e for e in data.get("scenarios") or [] if isinstance(e, dict)]
    blocks = {}
    for key in CONFIG_BLOCKS:
        found = next((c[key] for c in candidates if isinstance(c.get(key), dict)), None)
        if found is not None:
            blocks[key] = found
    return blocks


def judge_block(judge_config: str | Path | None) -> dict | None:
    """The ``judge:`` block of a scenario file (top level, else its first scenario's)."""
    return config_blocks(judge_config).get("judge")


def file_name_for(output: Path) -> str:
    """Scenario file ``name:`` from the output path's stem."""
    stem = output.name
    for suffix in (".yaml", ".yml"):
        if stem.endswith(suffix):
            stem = stem[: -len(suffix)]
    return stem or "converted"


async def draft_scenario_file(
    conversation: str | Path,
    output: str | Path,
    *,
    kinds: Sequence[str] = ("scripted",),
    focus: str | None = None,
    llm: LLMService[Any],
    judge: dict | None = None,
    check_recording: bool = False,
    blocks: dict | None = None,
) -> Path:
    """Draft a scenario file from a conversation file and write it.

    Every LLM call finishes before the file is written, so a failed draft
    leaves no file.

    Args:
        conversation: The conversation file to read.
        output: Where to write the scenario file.
        kinds: The scenario kinds to draft into the file: ``scripted``,
            ``simulation``, or both.
        focus: What went wrong in the conversation; steers the drafts.
        llm: The drafting LLM.
        judge: The ``judge:`` block to check a simulation draft with
            (:func:`recording_check`); ``None`` for the default judge.
        check_recording: Judge the recording against each simulation draft,
            redrafting one the recording doesn't fail (or pass) as it should.
        blocks: ``judge:``, ``user:`` and ``simulator:`` blocks (e.g.
            :func:`config_blocks` of ``--judge-config``) for the file's top
            level, so it runs with the judge that drafted and checked it;
            ``simulator:`` only when a simulation is drafted.

    Returns:
        The written path.

    Raises:
        ValueError: If a kind is unknown, none are given, or the conversation
            is malformed.
        DraftError: If the drafting LLM fails.
    """
    unknown = [kind for kind in kinds if kind not in KINDS]
    if unknown or not kinds:
        raise ValueError(f"kinds must be among {', '.join(KINDS)}, got {list(kinds)!r}")
    output = Path(output)
    turns = conversation_turns(load_conversation(conversation))
    scenarios: list[dict] = []
    if "scripted" in kinds:
        criteria = await draft_criteria(llm, turns, focus)
        scenarios.append(scripted_scenario(turns, name=REPLAY_NAME, criteria=criteria))
    notes: list[str] = []
    if "simulation" in kinds:
        check = (
            recording_check(load_conversation(conversation), judge, focus)
            if check_recording
            else None
        )
        draft = await draft_simulation(llm, turns, focus, check)
        notes += [f"simulation: {problem}" for problem in draft.get("review", [])]
        scenarios.append(simulation_scenario(draft, name=SIMULATION_NAME))
    blocks = dict(blocks or {})
    if "simulation" not in kinds:
        blocks.pop("simulator", None)
    text = render_scenario_file(
        file_name_for(output), scenarios, source=str(conversation), notes=notes, blocks=blocks
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(text, encoding="utf-8")
    return output
