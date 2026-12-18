# Bike repair: a flow designed as a graph

A bike shop's phone line: the caller books a bike in, or asks after a repair. The flow is [`graph.json`](./graph.json), a graph of typed nodes. The node types are Python classes in [`nodes.py`](./nodes.py), and [`bot.py`](./bot.py) runs the graph as a plain Flows `FlowConfig`.

It needs `CARTESIA_API_KEY` and `GOOGLE_API_KEY`; see the [Flows examples' setup](../../README.md#setup). Run the commands below from this folder.

## Declare node types

A node type is a class that says, in Flows' own words, what its nodes tell the LLM and the code they run. Its `Settings` are set per node, and reach its code as a `settings` argument the LLM never sees:

```python
class BookIn(Node):
    """Books a bike in for repair."""

    type = "book_in"
    task_messages = ["Ask which bike it is ... Repairs take {{ settings.turnaround_days }} days."]
    start_over = transition("start_over", "The caller wants something else after all.")

    class Settings(NodeSettings):
        turnaround_days: int = setting(3, title="Days a repair takes", min=1)

    @function(
        edge=True,
        label="booked",
        save={
            "bike": "The bike as the caller described it.",
            "ready_in": "Days until collection.",
        },
    )
    async def book_in(flow_manager: Any, settings: Settings, bike: str, problem: str):
        return {"bike": bike, "problem": problem, "ready_in": settings.turnaround_days}
```

`LookUpRepair` has no function for the LLM: its `on_enter` hook looks the repair up as the call arrives and leaves by one of two outcomes, `found` or `not_found`. Where each function, transition and outcome leads is the graph's to say, with its wires.

The lookup declares its required read with `@state_access(reads=["caller_phone"])`. Only `found` saves the record, with `save=Result("repair", schema=Repair)`. The catalog describes `repair.bike` and `repair.status` for editors. Call `analyze_state(document, REGISTRY)` to check when those values can be used.

## Register them

```python
REGISTRY = NodeRegistry(node_types=[BookIn, LookUpRepair], inputs={"shop": "The shop's name", ...})
```

The registry adds the shop's node types to the core ones (`start`, `task`, `end` and the rest), and checks them all at import. `inputs` are the state keys the bot sets before the flow starts, which a graph's prompts can name, such as `{{ shop }}`.

## Write the catalog

An editor or a coding agent draws graphs from the registry's catalog: each node type's settings as JSON Schema, its exits, and the functions, actions and inputs a graph can name. Write it as the bot is built, and check it in CI:

```bash
uv run pipecat flows catalog nodes:REGISTRY -o catalog.json
uv run pipecat flows catalog nodes:REGISTRY -o catalog.json --check  # exits 1 if it drifted
```

## Design the graph

`graph.json` is a graph document: nodes, each with a type and its settings, and wires from a node's exit to the node it leads to. This one was written by hand against the catalog. Fields an editor keeps, such as each node's `position`, are carried along untouched. Check a graph against the registry before it ships:

```bash
uv run pipecat flows check nodes:REGISTRY graph.json  # each graph's issues as JSON; exits 1 if any
```

`validate_graph(document, REGISTRY)` does the same from Python. The formats are also JSON Schema, in [`graph.schema.json`](../../../../src/pipecat/flows/graph/graph.schema.json).

## Run it

```bash
uv run bot.py
```

The bot exports the graph to a plain `FlowConfig` and runs it as any other:

```python
config = export_flow_config(GRAPH_PATH.read_text(encoding="utf-8"), REGISTRY)
flow = Flow(config, handlers=REGISTRY)
await flow_manager.initialize(flow, state={"shop": "Corner Cycles", "caller_phone": "+15550100"})
```

`export_flow_config` raises `GraphError`, with each issue, for a graph that doesn't fit the registry. The caller's number is fixed to one with a repair booked under it; a telephone transport would give the real one.

## Eject

A graph exports to plain Flows YAML, which runs without the graph, joined to the same registry:

```bash
uv run eject.py > flow.yaml
```

```python
flow = Flow(FlowConfig.from_file("flow.yaml"), handlers=REGISTRY)
```

The YAML names the shop's code, such as `book_in` and the hook `look_up_repair.look_up`, so its handlers are the registry or any mapping with those names. Each node's `data` keeps its settings, which is how `book_in` gets them.
