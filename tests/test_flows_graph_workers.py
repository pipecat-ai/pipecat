#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Worker node types: handing work to the agent's workers, and hearing what comes back."""

import asyncio
import contextlib
import gc
import json
import weakref
from collections import defaultdict
from collections.abc import Callable, Mapping
from types import SimpleNamespace
from typing import Any, cast

import pytest

from pipecat.bus import BusJobRequestMessage
from pipecat.flows import Flow, FlowConfig, FlowNode
from pipecat.flows.graph import (
    JobAggregator,
    JobWait,
    Node,
    NodeDeclarationError,
    NodeRegistry,
    WorkerNode,
    analyze_state,
    export_flow_config,
    on_enter,
    outcome,
    setting,
    transition,
    validate_graph,
)
from pipecat.pipeline.job_context import JobStatus
from pipecat.pipeline.job_decorator import job
from pipecat.workers.base_worker import BaseWorker
from tests.flows_graph_helpers import graph
from tests.flows_test_helpers import FlowPipeline, make_node


class Library(BaseWorker):
    """Looks things up: at once, or once a test opens the job's gate."""

    def __init__(self):
        super().__init__("library")
        self.asked: list[dict] = []
        self.job_ids: dict[str, str] = {}
        self.inputs: list[dict | None] = []
        self.cancels: list[str | None] = []
        self.gates: defaultdict[str, asyncio.Event] = defaultdict(asyncio.Event)

    def release(self, *keys: str) -> None:
        for key in keys:
            self.gates[key].set()

    @job(name="look_up")
    async def look_up(self, message: BusJobRequestMessage):
        settings = (message.payload or {})["settings"]
        key, how = settings["key"], settings["how"]
        self.asked.append(message.payload or {})
        self.job_ids[key] = message.job_id
        if how == "later":
            await self.gates[key].wait()
        status = {"badly": JobStatus.ERROR, "gives_up": JobStatus.CANCELLED}.get(how)
        await self.send_job_response(
            message.job_id, {"found": key}, status=status or JobStatus.COMPLETED
        )

    async def on_job_input(self, message):
        self.inputs.append(message.data)

    async def on_job_cancelled(self, message):
        self.cancels.append(message.reason)


class LookUp(WorkerNode):
    """Looks something up in the library."""

    type = "look_up"
    worker = "library"
    job = "look_up"
    steerable = True
    reads = ["question"]

    class Settings(WorkerNode.Settings):
        timeout_secs: float = setting(5, min=0.01)
        key: str = setting("a")
        how: str = setting("later")


class Ghost(LookUp):
    """Asks a worker nobody runs."""

    type = "ghost"
    worker = "ghost"


class Keep(LookUp):
    """Looks something up, and keeps all that its answer's exit says."""

    type = "keep"
    complete = outcome(
        "complete", label="answered", later=True, save=["jobs", "job_notes"], save_as="came"
    )


class QuickWait(JobWait):
    """Waits for as little time as a test likes."""

    class Settings(JobWait.Settings):
        timeout_secs: float = setting(5, min=0.01)


class Slow(Node):
    """Takes as long to enter as a test likes, as a node with slow pre-actions would."""

    type = "slow"
    task_messages = ["Carry on."]
    go = transition("go", "Go on.")

    @on_enter
    async def take_a_while(flow_manager: Any):
        await flow_manager.state["gate"].wait()


async def hold_on(flow_manager: Any):
    """Keep the caller a moment."""
    flow_manager.state["held"] = True
    await flow_manager.state["hold"].wait()
    return {"held": True}


async def change_it(flow_manager: Any, change: str = "brakes, not gears"):
    """Change what is being looked up.

    Args:
        change: What to change.
    """
    return {"changed": await LookUp.steer(flow_manager, change)}


async def never_mind(flow_manager: Any):
    """Stop looking it up."""
    return {"stopped": await LookUp.cancel(flow_manager, "the caller changed their mind")}


async def fail(action: dict, flow_manager: Any):
    raise OSError("service unavailable")


REGISTRY = NodeRegistry(
    node_types=[LookUp, Ghost, Keep, QuickWait, Slow],
    global_functions=[hold_on, change_it, never_mind],
    actions=[fail],
    inputs={"question": "What the caller asked."},
)

TYPES = {"start": "start", "ask": "look_up", "ghost": "ghost", "keep": "keep", "wait": "job_wait"}
TYPES |= {"gather": "job_aggregator", "slow": "slow"}
WAY_ON = {"start": "next", "look_up": "started", "ghost": "started", "keep": "started"}
WAY_ON |= {"task": "go", "slow": "go"}
WAY_ON |= {"job_wait": "complete", "job_aggregator": "collected"}
GO = {"name": "go", "description": "Go on."}
NOW = {"how": "now"}


def node(id: str) -> tuple[str, dict[str, Any]]:
    """A node by its id: ``ask``, ``keep`` and ``ghost`` ones look ``<id>`` up, ``talk`` goes on."""
    kind = id.rstrip("_0123456789")
    if kind in TYPES:
        return TYPES[kind], {"key": id} if kind in ("ask", "keep", "ghost") else {}
    task = "Answer with {{ job_notes }}" if id == "answer" else f"{id}."
    return "task", {"task": task, "transitions": [GO] if kind == "talk" else []}


def document(*path: str, wires: tuple | list = (), **settings: dict) -> dict:
    """Start, then ``path``, each node wired on to the next, then ``answer``; ``wires`` win."""
    steps = ["start", *path, "answer"]
    links = [(a, WAY_ON[node(a)[0]], b) for a, b in zip(steps, steps[1:])]
    for wait in [id for id in path if id.startswith("wait")]:
        links += [(wait, way_out, "sorry") for way_out in ("timed_out", "failed", "stopped")]
    links = [link for link in links if link[:2] not in {w[:2] for w in wires}] + list(wires)
    nodes = {id: node(id) for link in links for id in (link[0], link[2])}
    for id, given in settings.items():
        nodes[id] = (nodes[id][0], {**nodes[id][1], **given})
    return {"format": "1", "flow": graph(nodes, *links)}


class Call:
    """A call on a pipeline, with the library on its bus and every exit asked for noted."""

    def __init__(self):
        self.library = Library()
        pipeline = self.pipeline = FlowPipeline(workers=[self.library])
        self.fm, self.llm, self.until = pipeline.flow_manager, pipeline.llm, pipeline.until
        self.started: list[weakref.ReferenceType[FlowNode]] = []
        self.asked: list[tuple[str, str]] = []
        self.taken: list[tuple[str, str, bool]] = []
        # Jobs whose `async with` was left: routed, up to its first await, before `until` sees it.
        self.over: list[str] = []
        take_exit, ask = self.fm.take_exit, self.pipeline.worker.job

        async def taking(name, result=None, *, node=None):
            if name == "started" and node is not None:
                self.started.append(weakref.ref(node))
            self.asked.append((node.name if node else "", name))
            taken = None  # If it raises.
            try:
                taken = await take_exit(name, result, node=node)
                return taken
            finally:
                self.taken.append((node.name if node else "", name, taken))

        @contextlib.asynccontextmanager
        async def asking(worker_name, *, params):
            try:
                async with ask(worker_name, params=params) as running:
                    yield running
            finally:
                self.over.append(params.payload["settings"]["key"])

        self.fm.take_exit = taking
        self.pipeline.worker.job = asking

    async def __aenter__(self) -> "Call":
        started = asyncio.Event()
        self.pipeline.worker.event_handler("on_pipeline_started")(lambda *_: started.set())
        await self.pipeline.start()
        await asyncio.wait_for(started.wait(), timeout=2.0)
        return self

    async def __aexit__(self, *exc: Any) -> None:
        await self.pipeline.stop()

    async def start(
        self,
        document: dict,
        *,
        ejected: bool = False,
        handlers: Mapping[str, Any] = REGISTRY,
        **state: Any,
    ) -> None:
        config = export_flow_config(document, REGISTRY)
        if ejected:
            config = FlowConfig.from_json(
                json.dumps(config.model_dump(mode="json", exclude_unset=True))
            )
        async with asyncio.timeout(2):
            await self.fm.initialize(
                Flow(config, handlers=handlers), state={"question": "q", **state}
            )

    async def settle(self, reached: Callable[[], Any] = lambda: True) -> None:
        """Wait until ``reached()``, then for the pipeline to settle."""
        await self.until(reached)
        await self.pipeline.settle()

    def told(self) -> list[str]:
        return [content for content in self.contents() if "came back" in content]

    def contents(self) -> list[str]:
        return [str(m.get("content")) for m in self.pipeline.context.get_messages()]


def found(*keys: str) -> str:
    return "\n".join(f'{key}: {{"found": "{key}"}}' for key in keys)


def completed(*keys: str) -> dict[str, dict]:
    return {key: {"status": "completed", "response": {"found": key}, "error": None} for key in keys}


def test_a_worker_node_types_prompts_are_not_sent_to_its_worker():
    class Announce(WorkerNode):
        """Says it is looking, and looks."""

        type = "announce"
        worker = "library"
        task_messages = ["Say you're looking it up."]

    settings = Announce.Settings.from_node(FlowNode("n", data={"settings": {}}))
    sent = Announce.payload(cast(Any, SimpleNamespace(state={})), settings)

    assert "task_messages" in Announce.Settings.model_fields
    assert set(sent["settings"]) == set(settings.model_dump()) - {"task_messages"}


def test_a_worker_node_type_brings_the_job_node_types_and_names_its_worker():
    for declared, refused in [
        ({}, "names its worker"),
        ({"worker": "library", "cancel": outcome("cancel")}, "WorkerNode defines 'cancel'"),
        ({"worker": "library", "hand_out": outcome("hand_out")}, "declares 'hand_out' as a hook"),
    ]:
        with pytest.raises(NodeDeclarationError, match=refused):
            type("Wrong", (WorkerNode,), {"__doc__": "Is declared wrong.", "type": "x", **declared})

    assert REGISTRY.node_types["job_aggregator"] is JobAggregator
    assert REGISTRY.node_types["job_wait"] is QuickWait
    assert NodeRegistry(node_types=[LookUp]).node_types["job_wait"] is JobWait
    assert not {"job_wait", "job_aggregator"} & set(NodeRegistry().node_types)
    assert not LookUp.respond_immediately and not JobWait.respond_immediately
    kind = next(t for t in REGISTRY.catalog().node_types if t.type == "look_up")
    later = [(id, False, True) for id in ("complete", "failed", "cancelled", "steered")]
    assert [(e.id, e.required, e.later) for e in kind.exits] == [("started", True, False)] + later


@pytest.mark.parametrize(
    "unwired, task, issues",
    [
        ("timed_out", None, [("unwired_exit", "wait", "timed_out")]),
        ("stopped", None, [("unwired_exit", "wait", "stopped")]),
        (None, "Keep {{ caller }} company.", [("invalid_settings", "wait", None)]),
        (None, "{Hum} a tune {", []),
    ],
)
def test_a_wait_has_its_exits_wired_and_its_task_names_no_state(unwired, task, issues):
    # A worker node's later outcomes may be left unwired. A wait's task is sent as written.
    doc = document("ask_0", "wait", **({"wait": {"task": task}} if task else {}))
    doc["flow"]["wires"] = [w for w in doc["flow"]["wires"] if w["exit"] != unwired]
    assert [(i.code, i.node_id, i.exit) for i in validate_graph(doc, REGISTRY)] == issues


@pytest.mark.parametrize("ejected", [False, True])
@pytest.mark.asyncio
async def test_a_whole_call_runs_alike_designed_or_ejected(ejected):
    async with Call() as call:
        await call.start(document("ask_0", "ask_1", "wait"), ejected=ejected)
        await call.until(lambda: call.fm.current_node == "wait" and len(call.library.asked) == 2)
        call.library.release("ask_0", "ask_1")
        await call.settle(lambda: call.fm.current_node == "answer")

    assert call.pipeline.entered == ["ask_0", "ask_1", "wait", "answer"]
    assert next(p for p in call.library.asked if p["settings"]["key"] == "ask_1") == {
        "state": {"question": "q"},
        "settings": {"timeout_secs": 5.0, "tell_bot": True, "key": "ask_1", "how": "later"},
    }
    assert call.fm.state["jobs"] == completed("ask_0", "ask_1")
    assert call.contents()[-1] == f"Answer with {found('ask_0', 'ask_1')}"
    assert call.told() == [] and len(call.llm.runs) == 2


@pytest.mark.parametrize(
    "how, stop, reached, status",
    [
        ("now", None, "done", "completed"),
        ("badly", None, "failed", "failed"),
        ("timeout", None, "failed", "failed"),
        ("ghost", None, "failed", "failed"),
        ("later", "pressed stop", "stopped", "cancelled"),
        ("later", "", "stopped", "cancelled"),
        ("gives_up", None, "stopped", "cancelled"),
        ("ghost", "by the agent", "stopped", "cancelled"),
        ("later", "by the agent", "stopped", "cancelled"),
    ],
)
@pytest.mark.asyncio
async def test_how_a_job_ended_picks_its_nodes_exit(how, stop, reached, status):
    asker = "ghost" if how == "ghost" else "ask_0"
    exits = [("complete", "done"), ("failed", "failed"), ("cancelled", "stopped")]
    quick = {"timeout_secs": 0.05} if how == "timeout" or asker == "ghost" else {}
    settings = {asker: {"how": "later" if how == "timeout" else how, **quick}}
    async with Call() as call:

        @call.fm.event_handler("on_node_entered")
        async def hold_the_entry(flow_manager, entered):
            # An answer back during its node's entry still leaves by `started` first.
            if entered.node == asker and how == "now":
                await call.until(lambda: (asker, "complete") in call.asked)

        await call.start(
            document(asker, "talk", wires=[(asker, e, t) for e, t in exits], **settings)
        )
        if stop == "by the agent":
            # The ghost's worker never gets ready, so its job is never sent.
            sent = {"talk", asker} if asker != "ghost" else {"talk"}
            await call.until(lambda: sent <= {call.fm.current_node, *call.library.job_ids})
            assert await LookUp.cancel(call.fm, stop)
            assert not await LookUp.cancel(call.fm, stop)
            await call.until(lambda: asker == "ghost" or call.library.cancels == [stop])
        elif stop is not None:
            await call.until(lambda: asker in call.library.job_ids)
            job_id = call.library.job_ids[asker]
            assert await call.pipeline.worker.request_cancel_job_group(job_id, reason=stop or None)
        await call.settle(lambda: call.fm.current_node == reached)

    assert call.pipeline.entered == [asker, "talk", reached]
    assert call.fm.state["jobs"][asker]["status"] == status
    assert call.told() == []


@pytest.mark.asyncio
async def test_jobs_keeps_every_exits_job_even_one_flows_saves_before_an_earlier_one():
    # ask_0's exit waits behind a slow entry. ask_1's, taken during a function call, is saved at
    # once and dropped for ask_0's move.
    gate, hold = asyncio.Event(), asyncio.Event()
    wires = [("ask_0", "complete", "done"), ("ask_1", "complete", "done_1")]
    async with Call() as call:
        await call.start(
            document("ask_0", "ask_1", "talk", "slow", wires=wires), gate=gate, hold=hold
        )
        await call.until(lambda: len(call.library.job_ids) == 2 and len(call.llm.runs) == 1)
        await call.pipeline.user_says("go on", ["go"])
        await call.until(lambda: call.fm.current_node == "slow")
        call.library.release("ask_0")
        await call.until(lambda: ("ask_0", "complete") in call.asked)
        await call.pipeline.user_says("hm", ["hold_on"])
        await call.until(lambda: call.fm.state.get("held"))
        call.library.release("ask_1")
        await call.until(lambda: ("ask_1", "complete", True) in call.taken)
        gate.set()
        await call.until(lambda: ("ask_0", "complete", True) in call.taken)
        hold.set()
        await call.settle()

    assert call.pipeline.entered[-1] == "done"
    assert sorted(call.fm.state["jobs"]) == ["ask_0", "ask_1"]
    assert call.fm.state["job_notes"] == found("ask_0")


@pytest.mark.asyncio
async def test_a_jobs_own_exit_updates_the_running_record_a_wait_saved():
    wait = {"wait_for": "first", "cancel_unfinished": False}
    doc = document(
        "ask_0", "ask_1", "wait", "talk", wait=wait, wires=[("ask_1", "complete", "done")]
    )
    async with Call() as call:
        await call.start(doc, jobs={"elsewhere": "the application's"})
        await call.until(lambda: len(call.library.job_ids) == 2 and call.fm.current_node == "wait")
        call.library.release("ask_0")
        await call.settle(lambda: call.fm.current_node == "talk")
        jobs = call.fm.state["jobs"]
        assert jobs["ask_1"]["status"] == "running"
        call.library.release("ask_1")
        await call.settle(lambda: call.fm.current_node == "done")
        assert jobs == {"elsewhere": "the application's", **completed("ask_0", "ask_1")}


@pytest.mark.asyncio
async def test_an_earlier_job_finishing_last_leaves_the_later_visits_record():
    wires = [("ask_0", "complete", "done"), ("talk", "go", "ask_0")]
    async with Call() as call:
        await call.start(document("ask_0", "talk", wires=wires))
        await call.settle(lambda: len(call.library.asked) == 1)
        first = call.library.gates["ask_0"]
        call.library.gates["ask_0"] = asyncio.Event()
        await call.pipeline.user_says("again", ["go"])
        await call.settle(lambda: len(call.library.asked) == 2)
        call.library.release("ask_0")
        await call.settle(lambda: ("ask_0", "complete", True) in call.taken)
        latest = call.fm.state["jobs"]["ask_0"]
        first.set()
        await call.settle(lambda: call.taken.count(("ask_0", "complete", True)) == 2)
        assert call.fm.state["jobs"]["ask_0"] is latest


@pytest.mark.asyncio
async def test_a_job_whose_exit_isnt_taken_is_told_once_unless_agent_code_stopped_it():
    # Only ask_2's exit is taken, so `jobs` leaves the others out.
    wires = [("ask_2", "cancelled", "stopped")]
    async with Call() as call:
        await call.start(document("ask_0", "ask_1", "ask_2", "talk", wires=wires))
        await call.until(lambda: len(call.library.job_ids) == 3 and len(call.llm.runs) == 1)
        call.library.release("ask_0")
        await call.until(lambda: len(call.llm.runs) == 2)
        assert await LookUp.cancel(call.fm, "not needed")
        await call.until(lambda: call.fm.current_node == "stopped")
        await call.settle(lambda: len(call.library.cancels) == 2)

    assert len(call.told()) == 1 and found("ask_0") in call.told()[0]
    assert ("ask_1", "cancelled", False) in call.taken and len(call.llm.runs) == 3
    assert {k: v["status"] for k, v in call.fm.state["jobs"].items()} == {"ask_2": "cancelled"}
    assert call.library.cancels == ["not needed"] * 2


@pytest.mark.parametrize("answered", [None, "ask_0", "ask_1"])
@pytest.mark.asyncio
async def test_agent_code_cancels_every_job_once_even_one_whose_answer_is_in(answered):
    # The moves wait behind a slow entry while the jobs end on the bus. With an answer in, they
    # are cancelled from the requester's own hook, before the answer is read.
    gate, cancelling = asyncio.Event(), []
    exits = [("cancelled", "stopped"), ("complete", "done")]
    wires = [(f"ask_{i}", e, f"{t}_{i}") for i in (0, 1) for e, t in exits]
    async with Call() as call:

        async def cancel(*_):
            if not cancelling:
                cancelling.append(asyncio.create_task(LookUp.cancel(call.fm, "not needed")))

        call.pipeline.worker.on_job_completed = cancel
        starting = asyncio.create_task(
            call.start(document("ask_0", "ask_1", "slow", wires=wires), gate=gate)
        )
        await call.until(lambda: call.fm.current_node == "slow" and len(call.library.job_ids) == 2)
        if answered:
            call.library.release(answered)
        else:
            await cancel()
        await call.until(lambda: answered in call.over if answered else len(call.over) == 2)
        gate.set()
        async with asyncio.timeout(2):
            assert await cancelling[0]
            await starting
        await call.settle(lambda: call.fm.current_node == "stopped_1")

    cancelled = [("ask_0", "cancelled"), ("ask_1", "cancelled")]
    assert [a for a in call.asked if a[1] != "started"] == cancelled
    assert {k: v["status"] for k, v in call.fm.state["jobs"].items()} == dict(cancelled)


@pytest.mark.asyncio
async def test_a_wait_one_cancelled_job_leads_to_leaves_the_next_its_own_exit():
    wires = [("ask_0", "cancelled", "wait"), ("ask_1", "cancelled", "stopped_1")]
    wires += [("wait", "complete", "after")]
    wires += [("wait", way_out, "sorry") for way_out in ("timed_out", "failed", "stopped")]
    async with Call() as call:
        await call.start(document("ask_0", "ask_1", "talk", wires=wires))
        await call.until(lambda: call.fm.current_node == "talk" and len(call.library.job_ids) == 2)
        async with asyncio.timeout(2):
            assert await LookUp.cancel(call.fm)
        await call.settle(lambda: call.fm.current_node == "stopped_1")

    assert call.pipeline.entered == ["ask_0", "ask_1", "talk", "wait", "after", "stopped_1"]
    ways_on = [("ask_0", "cancelled"), ("wait", "complete"), ("ask_1", "cancelled")]
    assert [a for a in call.asked if a[1] != "started"] == ways_on


@pytest.mark.parametrize("caller", ["a task cancelled midway", "a node's entry"])
@pytest.mark.asyncio
async def test_agent_code_cancelling_jobs_routes_every_one_wherever_it_runs(caller):
    # A task is cancelled while ask_0's move waits behind a slow entry. From talk's entry,
    # each move is kept by the entry, so routing them mustn't wait for the entry to end.
    gate = asyncio.Event()
    wires = [("ask_0", "cancelled", "slow"), ("ask_1", "cancelled", "stopped_1")]
    wires += [("slow", "go", "talk")]
    async with Call() as call:

        @call.fm.event_handler("on_node_entered")
        async def cancel_at_talk(flow_manager, entered):
            if entered.node == "talk" and caller == "a node's entry":
                await LookUp.cancel(flow_manager)

        await call.start(document("ask_0", "ask_1", "talk", wires=wires), gate=gate)
        if caller == "a task cancelled midway":
            cancelling = asyncio.create_task(LookUp.cancel(call.fm))
            await call.until(lambda: call.fm.current_node == "slow")
            cancelling.cancel()
            with pytest.raises(asyncio.CancelledError):
                async with asyncio.timeout(2):
                    await cancelling
            gate.set()
        await call.settle(lambda: call.fm.current_node == "stopped_1")

    cancelled = [("ask_0", "cancelled"), ("ask_1", "cancelled")]
    assert [a for a in call.asked if a[1] == "cancelled"] == cancelled
    assert {k: v["status"] for k, v in call.fm.state["jobs"].items()} == dict(cancelled)


@pytest.mark.parametrize(
    "path, function, taken",
    [
        ("talk", "change_it", ("ask_0", "steered", True)),
        ("talk", "never_mind", ("ask_0", "cancelled", True)),
        ("wait", "never_mind", ("wait", "failed", True)),
    ],
)
@pytest.mark.asyncio
async def test_the_llm_steers_or_stops_a_job_from_a_function(path, function, taken):
    reached = {"steered": "steered", "cancelled": "stopped", "failed": "sorry"}[taken[1]]
    wires = [("ask_0", "steered", "steered"), ("ask_0", "cancelled", "stopped")]
    async with Call() as call:
        await call.start(document("ask_0", path, wires=wires))
        await call.until(lambda: "ask_0" in call.library.job_ids and len(call.llm.runs) == 1)
        await call.pipeline.user_says("hm", [function])
        await call.settle(lambda: call.fm.current_node == reached)
        assert [t for t in call.taken if t[1] not in ("next", "started")] == [taken]

    # The move waits for the function's result: one run calls it, one replies where it leads.
    assert call.told() == [] and len(call.llm.runs) == 3
    messages = call.pipeline.context.get_messages()
    result = [str(m.get("tool_call_id")).startswith(function) for m in messages].index(True)
    assert call.contents().index(f"{reached}.") > result
    if function == "change_it":
        assert call.pipeline.result_of("change_it") == {"changed": True}
        assert call.library.inputs == [{"change": "brakes, not gears"}]
        assert call.fm.state["steered"] == "brakes, not gears"
    else:
        assert call.library.cancels == ["the caller changed their mind"]
        assert call.fm.state["job_notes"] == "ask_0: stopped before it answered"


WAITS = {
    "all": (("ask_0", "ask_1", "wait"), {}),
    "timeout": (("ask_0", "ask_1", "wait"), {"wait": {"timeout_secs": 0.05}}),
    # ask_0 is back, and told, before the call reaches the wait.
    "first": (("ask_0", "ask_1", "talk", "wait"), {"ask_0": NOW, "wait": {"wait_for": "first"}}),
    "nothing running": (("ask_0", "talk", "wait"), {"ask_0": NOW}),
}


@pytest.mark.parametrize("mode", list(WAITS))
@pytest.mark.asyncio
async def test_a_wait_waits_for_the_jobs_running_as_the_call_arrives(mode):
    path, settings = WAITS[mode]
    async with Call() as call:
        await call.start(document(*path, **settings))
        if "talk" in path:
            await call.until(lambda: len(call.told()) == 1 and call.fm.current_node == "talk")
            await call.pipeline.user_says("go on", ["go"])
        if mode in ("all", "first"):
            await call.settle(
                lambda: call.fm.current_node == "wait" and "ask_1" in call.library.job_ids
            )
            assert call.fm.current_node == "wait"
            call.library.release("ask_0", "ask_1")
        await call.settle(lambda: call.fm.current_node in ("answer", "sorry"))

    waited = any(c.startswith("Something is being looked up") for c in call.contents())
    notes = {
        "all": found("ask_0", "ask_1"),
        "first": found("ask_1"),
        "timeout": "ask_0: not back yet\nask_1: not back yet",
        "nothing running": "Nothing came back.",
    }
    assert call.fm.state["job_notes"] == notes[mode]
    assert call.fm.current_node == ("sorry" if mode == "timeout" else "answer")
    assert waited == (mode != "nothing running")
    assert call.library.cancels == (["no longer waited for"] * 2 if mode == "timeout" else [])


FAST = {"timeout_secs": 0.05}
STOPPING = {
    # The first wait gives up on ask_0 and moves on, while ask_0's cancel is on its way.
    "a retry": (("ask_0", "wait", "ask_2", "wait_2"), ("wait", "timed_out", "ask_2"), "wait", 2),
    "a wait": (("ask_0", "wait", "wait_2"), ("wait", "timed_out", "wait_2"), "wait", 1),
    # The agent's code stops a job whose worker never gets ready.
    "agent code": (("ghost", "talk", "wait_2"), ("talk", "go", "wait_2"), "ghost", 0),
}


@pytest.mark.parametrize("case", list(STOPPING))
@pytest.mark.asyncio
async def test_a_wait_doesnt_wait_for_a_job_something_is_stopping(case):
    path, wire, fast, waited = STOPPING[case]
    async with Call() as call:
        await call.start(document(*path, wires=[wire], **{fast: FAST}))
        if "talk" in path:
            await call.until(lambda: call.fm.current_node == "talk")
            assert await LookUp.cancel(call.fm)
            await call.pipeline.user_says("go on", ["go"])
        await call.until(lambda: call.fm.current_node in ("wait_2", "answer"))
        call.library.release("ask_2")
        await call.settle(lambda: call.fm.current_node in ("answer", "sorry"))

    waits = [c for c in call.contents() if c.startswith("Something is being looked up")]
    assert call.fm.current_node == "answer" and len(waits) == waited
    notes = found("ask_2") if "ask_2" in path else "Nothing came back."
    assert call.fm.state["job_notes"] == notes


@pytest.mark.asyncio
async def test_a_job_back_after_the_wait_decided_is_told_once():
    hold = asyncio.Event()
    settings = {"wait": {"wait_for": "first", "cancel_unfinished": False}}
    async with Call() as call:
        call.llm.script.append(["hold_on"])
        await call.start(document("ask_0", "ask_1", "wait", **settings), hold=hold)
        await call.until(lambda: call.fm.state.get("held") and len(call.library.job_ids) == 2)
        call.library.release("ask_0")
        await call.until(lambda: ("wait", "complete", True) in call.taken)
        call.library.release("ask_1")
        await call.until(lambda: ("ask_1", "complete", False) in call.taken)
        hold.set()
        await call.settle(lambda: call.fm.current_node == "answer")

    assert call.fm.state["jobs"]["ask_1"]["status"] == "running"
    assert call.fm.state["job_notes"] == found("ask_0") + "\nask_1: not back yet"
    assert len(call.told()) == 1 and found("ask_1") in call.told()[0]


@pytest.mark.parametrize("wired", [False, True])
@pytest.mark.asyncio
async def test_a_job_back_during_a_function_call_is_told_once_with_no_llm_run_of_its_own(wired):
    # Unwired, it is told at once, and the function's result runs the LLM. Wired, its exit is
    # saved at once and its move dropped for a node change, whose LLM run it rides.
    hold, dropped = asyncio.Event(), []
    async with Call() as call:

        @call.fm.event_handler("on_exit_dropped")
        async def note(flow_manager, node, name, result):
            dropped.append(result)

        wires = [("keep_0", "complete", "done")] if wired else []
        await call.start(document("keep_0", "talk", wires=wires), hold=hold)
        await call.until(lambda: "keep_0" in call.library.job_ids and len(call.llm.runs) == 1)
        await call.pipeline.user_says("hm", ["hold_on"])
        await call.until(lambda: call.fm.state.get("held"))
        call.library.release("keep_0")
        if wired:
            await call.until(lambda: ("keep_0", "complete", True) in call.taken)
            async with asyncio.timeout(2):
                await call.fm.set_node_from_config(make_node("elsewhere"))
        await call.settle(lambda: len(call.told()) == 1 and len(dropped) == wired)
        assert len(call.llm.runs) == 2 + wired
        hold.set()
        await call.settle(lambda: len(call.llm.runs) == 3 + wired)

    assert call.pipeline.entered == ["keep_0", "talk", *(["elsewhere"] if wired else [])]
    assert len(call.told()) == 1 and found("keep_0") in call.told()[0]
    came = {"jobs": completed("keep_0"), "job_notes": found("keep_0")}
    assert dropped == [came] * wired and all(type(result) is dict for result in dropped)
    if wired:
        assert call.fm.state["came"] == came and type(call.fm.state["came"]) is dict
        assert call.fm.state["came"]["jobs"] is call.fm.state["jobs"]
    del call.fm.state["hold"]
    assert json.loads(json.dumps(call.fm.state)) == call.fm.state


@pytest.mark.asyncio
async def test_a_move_the_application_took_by_a_jobs_exit_isnt_the_jobs_when_dropped():
    # During a function call the application takes ask_0's exit; the job's own replaces it.
    hold = asyncio.Event()
    async with Call() as call:
        await call.start(
            document("ask_0", "talk", wires=[("ask_0", "complete", "answer")]), hold=hold
        )
        await call.until(lambda: "ask_0" in call.library.job_ids and len(call.llm.runs) == 1)
        await call.pipeline.user_says("hm", ["hold_on"])
        await call.until(lambda: call.fm.state.get("held"))
        ask_0 = call.started[0]()
        assert ask_0 is not None
        assert await call.fm.take_exit("complete", {"job_notes": "mine"}, node=ask_0)
        call.library.release("ask_0")
        await call.until(lambda: call.taken.count(("ask_0", "complete", True)) == 2)
        hold.set()
        await call.settle(lambda: call.fm.current_node == "answer")

    assert call.told() == [] and call.contents()[-1] == f"Answer with {found('ask_0')}"


@pytest.mark.parametrize(
    "actions, hands_off", [("pre_actions", False), ("post_actions", False), ("pre_actions", True)]
)
@pytest.mark.asyncio
async def test_a_job_is_told_once_if_its_exits_node_fails_before_or_after_its_entered(
    actions, hands_off
):
    doc = document("ask_0", "talk", wires=[("ask_0", "complete", "answer")])
    answer = next(node for node in doc["flow"]["nodes"] if node["id"] == "answer")
    answer["type"] = "node"
    answer["settings"] = {
        "task_messages": [{"role": "developer", "content": "Answer with {{ job_notes }}"}],
        actions: [{"type": "fail", "handler": "fail"}],
    }
    # Once its node is entered the move is made, and take_exit says so.
    entered = actions == "post_actions"
    async with Call() as call, Call() as other:
        await other.start(document("ask_1", "talk"))

        async def hand_off(action: dict, flow_manager: Any):
            # Another call's node, entered from inside this call's entry, isn't this call's.
            await other.fm.set_node_from_config(make_node("handoff"))
            await fail(action, flow_manager)

        await call.start(doc, handlers={**REGISTRY, "fail": hand_off} if hands_off else REGISTRY)
        await call.until(lambda: "ask_0" in call.library.job_ids and len(call.llm.runs) == 1)
        call.library.release("ask_0")
        await call.settle(lambda: ("ask_0", "complete", entered or None) in call.taken)

    assert other.pipeline.entered[-1] == ("handoff" if hands_off else "talk")
    assert call.pipeline.entered == ["ask_0", "talk", *(["answer"] if entered else [])]
    assert len([text for text in call.contents() if found("ask_0") in text]) == 1
    assert (len(call.told()), len(call.llm.runs)) == (0 if entered else 1, 2)


@pytest.mark.asyncio
async def test_a_move_made_leaves_nothing_kept_in_case_flows_drops_it():
    wires = [("ask_0", "complete", "talk"), ("talk", "go", "ask_0")]
    async with Call() as call:
        await call.start(document("ask_0", "talk", wires=wires))
        for made in range(1, 4):
            await call.until(lambda made=made: len(call.library.asked) == made)
            call.library.release("ask_0")
            await call.settle(
                lambda made=made: call.taken.count(("ask_0", "complete", True)) == made
            )
            gc.collect()
            # Only the last move's node is left, held by its job until the next is handed out.
            assert [ref() is not None for ref in call.started] == [False] * (made - 1) + [True]
            call.library.gates["ask_0"] = asyncio.Event()
            await call.pipeline.user_says("again", ["go"])

    assert call.told() == []


@pytest.mark.asyncio
async def test_a_dropped_move_of_a_wait_tells_nothing_of_a_job_that_doesnt_tell_the_bot():
    hold = asyncio.Event()
    async with Call() as call:
        call.llm.script.append(["hold_on"])
        await call.start(document("ask_0", "wait", ask_0={"tell_bot": False}), hold=hold)
        await call.until(lambda: call.fm.state.get("held") and "ask_0" in call.library.job_ids)
        call.library.release("ask_0")
        await call.until(lambda: ("wait", "complete", True) in call.taken)
        async with asyncio.timeout(2):
            await call.fm.set_node_from_config(make_node("elsewhere"))
        await call.settle()
        hold.set()
        await call.settle()

    assert call.told() == [] and call.fm.state["job_notes"] == found("ask_0")


@pytest.mark.asyncio
async def test_leaving_a_wait_never_waits_on_a_worker():
    gate = asyncio.Event()
    async with Call() as call:
        await call.start(document("ask_0", "wait", wires=[("wait", "stopped", "never_mind")]))
        await call.until(lambda: call.fm.current_node == "wait" and len(call.llm.runs) == 1)
        cancel = call.pipeline.worker.cancel_job_group

        async def slowly(job_id, *, reason=None):
            await gate.wait()
            await cancel(job_id, reason=reason)

        call.pipeline.worker.cancel_job_group = slowly
        await call.pipeline.user_says("I'd rather not wait", ["stop_waiting"])
        await call.until(lambda: call.fm.current_node == "never_mind")
        assert call.library.cancels == []
        gate.set()
        await call.settle(lambda: call.library.cancels == ["no longer waited for"])

    assert call.pipeline.result_of("stop_waiting")["job_notes"] == "ask_0: not back yet"
    assert call.fm.state["job_notes"] == "ask_0: not back yet"
    # The move waited for the function's result: one reply, at never_mind.
    assert call.told() == [] and len(call.llm.runs) == 3


@pytest.mark.parametrize("last", ["answers", "is stopped"])
@pytest.mark.asyncio
async def test_an_aggregator_tells_what_came_back_in_one_message_and_one_turn(last):
    async with Call() as call:
        await call.start(document("ask_0", "ask_1", "gather", "talk", gather={"window_secs": 5}))
        await call.until(lambda: len(call.library.job_ids) == 2 and len(call.llm.runs) == 1)
        call.library.release("ask_0")
        await call.until(lambda: "ask_0" in call.over)
        if last == "answers":
            call.library.release("ask_1")
        else:
            await call.pipeline.worker.request_cancel_job_group(call.library.job_ids["ask_1"])
        # The window is longer than `until` waits: it closes as the last job ends.
        await call.settle(lambda: len(call.told()) == 1)

    second = json.dumps({"found": "ask_1"}) if last == "answers" else "stopped before it answered"
    assert call.told()[0].endswith(f"{found('ask_0')}\nask_1: {second}")
    assert len(call.llm.runs) == 2 and call.fm.current_node == "talk"


@pytest.mark.asyncio
async def test_what_came_back_as_the_call_leaves_a_wait_rides_the_next_nodes_llm_run():
    async with Call() as call:
        await call.start(document("ask_0", "ask_1", "wait"))
        await call.until(lambda: len(call.library.job_ids) == 2 and len(call.llm.runs) == 1)
        call.library.release("ask_0")
        await call.until(lambda: "ask_0" in call.over)
        async with asyncio.timeout(2):
            await call.fm.set_node_from_config(make_node("elsewhere"))
        await call.until(lambda: len(call.llm.runs) == 2)
        await call.settle(lambda: call.library.cancels == ["no longer waited for"])

    assert call.contents()[-2:] == ["elsewhere", call.told()[0]] and len(call.told()) == 1
    assert found("ask_0") in call.told()[0] and len(call.llm.runs) == 2


@pytest.mark.asyncio
async def test_the_session_ending_ends_what_jobs_would_do():
    wires = [("ask_0", "cancelled", "stopped"), ("ask_0", "complete", "done")]
    async with Call() as call:
        await call.start(document("ask_0", "talk", wires=wires))
        await call.until(lambda: "ask_0" in call.library.job_ids and len(call.llm.runs) == 1)
        # A bot's call ends as its pipeline does, before the runner stops other workers.
        await call.pipeline.worker.cancel()
        await call.until(call.pipeline.worker.has_finished)
        await REGISTRY["look_up.hand_out"](
            call.fm, FlowNode("ask_9", data={"settings": {"key": "ask_9"}})
        )

    assert call.fm.current_node == "talk" and call.told() == [] and len(call.llm.runs) == 1
    assert [name for _, name in call.asked] == ["started", "started"]
    assert list(call.library.job_ids) == ["ask_0"] and call.over == ["ask_0"]
    manager, call = weakref.ref(call.fm), None
    gc.collect()
    assert manager() is None


@pytest.mark.asyncio
async def test_a_job_back_after_the_call_moved_to_another_flow_is_told_there():
    there = document(wires=[("start", "next", "there")])
    async with Call() as call:
        await call.start(document("ask_0", "talk", wires=[("ask_0", "complete", "done")]))
        await call.until(lambda: "ask_0" in call.library.job_ids and len(call.llm.runs) == 1)
        async with asyncio.timeout(2):
            await call.fm.set_flow(Flow(export_flow_config(there, REGISTRY), handlers=REGISTRY))
        await call.until(lambda: len(call.llm.runs) == 2)
        call.library.release("ask_0")
        await call.settle(lambda: len(call.llm.runs) == 3)

    assert call.pipeline.entered == ["ask_0", "talk", "there"]
    assert ("ask_0", "complete", False) in call.taken
    assert len(call.told()) == 1 and call.contents()[-1] == call.told()[0]


class Details(LookUp):
    """Send one nested value along with optional literal keys."""

    type = "details"
    reads = ["missing", "order.size"]
    read_paths = ["order.item"]


def details_document():
    doc = document("ask", "wait")
    for item in doc["flow"]["nodes"]:
        if item["id"] == "ask":
            item["type"] = "details"
    return doc


def test_worker_reads_are_declared_where_the_default_payload_uses_them():
    registry = NodeRegistry(node_types=[Details])
    dependency = registry.catalog().access["node.details"]
    assert dependency.keys == ["missing", "order.size"] and dependency.reads == ["order.item"]
    (issue,) = validate_graph(details_document(), registry)
    assert issue.code == "unknown_state" and "order.item" in issue.message
    with pytest.raises(KeyError, match="order.item"):
        Details.payload(cast(Any, SimpleNamespace(state={"order": None})), Details.Settings())
    with pytest.raises(NodeDeclarationError, match="both"):

        class Overlap(Details):
            """Names the same destination twice."""

            type = "overlap"
            reads = ["order.item"]


@pytest.mark.asyncio
async def test_worker_paths_are_required_and_literal_keys_remain_optional_in_a_call():
    registry = NodeRegistry(node_types=[Details], inputs={"order": "What to send."})
    doc = details_document()
    report = next(r for r in analyze_state(doc, registry) if r.node == "ask")
    assert {(w.path, w.code) for w in report.warnings} == {
        ("missing", "unverified"),
        ("order.size", "literal_key"),
        ("order.item", "unverified"),
    }
    flow = Flow(export_flow_config(doc, registry), handlers=registry)
    async with asyncio.timeout(5), Call() as call:
        await call.fm.initialize(
            flow, state={"order": {"item": "pizza", "size": "large"}, "order.size": "literal"}
        )
        await call.until(lambda: call.fm.current_node == "wait" and call.library.asked)
        call.library.release("ask")
        await call.settle(lambda: call.fm.current_node == "answer")
    assert call.library.asked[0]["state"] == {
        "missing": None,
        "order.size": "literal",
        "order.item": "pizza",
    }
