#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""A node type's prompts as settings, the settings and state they name, and the checks on both."""

import asyncio
import re
from pathlib import Path
from typing import Any

import pytest
import yaml

from pipecat.flows import Flow, FlowConfig, FlowInitializationError, FlowNode
from pipecat.flows.graph import (
    Node,
    NodeDeclarationError,
    NodeRegistry,
    NodeSettings,
    export_flow_config,
    function,
    outcome,
    setting,
    validate_graph,
)
from pipecat.flows.graph.core import (
    EndNode,
    FlowConfigNode,
    ReturnNode,
    StartNode,
    SubflowNode,
    TaskNode,
)
from tests.flows_graph_helpers import graph
from tests.flows_test_helpers import FlowPipeline


class Quote(Node):
    """Quotes a repair."""

    type = "quote"
    role_message = "You price repairs for {{ shop }}."
    task_messages = [
        "Quote {{ settings.days }} days for the {{ order.size }} bike.",
        {"role": "user", "content": "How long will it take?"},
    ]
    booked = outcome("booked", save_as="booking", later=True)

    class Settings(NodeSettings):
        """How the quote is given."""

        days: int = setting(3, title="Days")
        parts: list[str] = setting(["chain", "tyre"], title="Parts")
        rush: bool = setting(False, title="Rush")
        note: str | None = setting(None, title="Note")
        shop_line: str = setting("At {{ shop }}.", title="Shop line")

    @function(save=["eta"], save_as="estimate")
    async def price(flow_manager: Any, settings: Settings):
        """Price the repair."""
        return {"eta": settings.days, "total": 40}


class Plain(Node):
    """Says what was found."""

    type = "plain"
    task_messages = ["Tell the caller about {{ found_bike }}."]


class Silent(Node):
    """Says nothing."""

    type = "silent"
    respond_immediately = False


async def help_me(flow_manager: Any):
    """Say what you can do."""
    return {"help": "anything"}


REGISTRY = NodeRegistry(
    node_types=[Quote, Plain, Silent],
    global_functions=[function(help_me, save=["help"])],
    inputs={
        "shop": "The shop's name.",
        "order.size": "The bike's size.",
        "order.colour": "The bike's colour.",
        "agent.name": "Who the caller speaks to.",
    },
)


def message(content: str, role: str = "developer") -> dict[str, str]:
    return {"role": role, "content": content}


def document(settings: dict[str, Any] | None = None, node_type: str = "quote") -> dict[str, Any]:
    return {
        "flow": graph(
            {"start": "start", "q": (node_type, settings or {})},
            ("start", "next", "q"),
        )
    }


def exported(settings: dict[str, Any] | None = None, node_type: str = "quote") -> dict[str, Any]:
    config = export_flow_config(document(settings, node_type), REGISTRY)
    return config.model_dump(mode="json", exclude_unset=True)["nodes"]["q"]


def issues(settings: dict[str, Any], node_type: str = "quote") -> list[tuple[str, str]]:
    return [
        (issue.code, issue.node_id or "")
        for issue in validate_graph(document(settings, node_type), REGISTRY)
    ]


def messages(*contents: str) -> dict[str, Any]:
    return {"task_messages": [message(content) for content in contents]}


# Declaring


def test_a_node_types_messages_are_the_default_of_its_task_messages_setting():
    assert Quote.Settings().model_dump()["task_messages"] == [
        message("Quote {{ settings.days }} days for the {{ order.size }} bike."),
        message("How long will it take?", role="user"),
    ]


def test_a_role_message_is_a_setting_only_where_one_is_declared():
    assert Quote.Settings().role_message == "You price repairs for {{ shop }}."
    assert "role_message" not in Plain.Settings.model_fields


def test_a_node_type_with_no_messages_has_neither_setting():
    assert not {"task_messages", "role_message"} & set(Silent.Settings.model_fields)


def test_the_settings_are_core_nodes_own_fields():
    def described(settings: type[NodeSettings], name: str) -> tuple[Any, ...]:
        field = settings.model_fields[name]
        return field.annotation, field.title, field.description

    for name in ("task_messages", "role_message"):
        assert described(Quote.Settings, name) == described(FlowConfigNode.Settings, name)


def test_the_core_types_whose_prompts_are_settings_already_are_unchanged():
    assert FlowConfigNode.Settings().task_messages == []
    for core in (TaskNode, EndNode):
        assert not {"task_messages", "role_message"} & set(core.Settings.model_fields)
    for node_type in NodeRegistry().node_types.values():
        if node_type is not FlowConfigNode:
            assert "task_messages" not in node_type.Settings.model_fields, node_type.type


def test_a_subclass_inherits_the_setting_and_its_own_messages_redefault_it():
    class Same(Quote):
        """The same quote."""

        type = "same"

    class Own(Quote):
        """Its own quote."""

        type = "own"
        task_messages = ["Quote {{ settings.days }} days, {{ settings.extra }}."]

        class Settings(Quote.Settings):
            """With an extra."""

            extra: str = setting("gladly")

    assert Same.Settings().task_messages == Quote.Settings().task_messages
    assert Own.Settings().model_dump()["task_messages"] == [
        message("Quote {{ settings.days }} days, {{ settings.extra }}.")
    ]
    assert Own.Settings().role_message == Quote.Settings().role_message
    assert issubclass(Own.Settings, Quote.Settings)


def test_a_subclass_with_no_messages_has_none_by_default():
    class Hushed(Quote):
        """Quietly."""

        type = "hushed"
        task_messages = []

    assert Hushed.Settings().task_messages == []


def test_a_subtype_can_subclass_the_settings_its_base_declared():
    """The base's code reads the class it declared, so a subtype's settings need only extend it."""

    class Topic(NodeSettings):
        """What it talks about."""

        topic: str = setting("bikes", title="Topic")

    class Talk(Node):
        """Talks about a topic."""

        type = "talk"
        task_messages = ["Talk about {{ settings.topic }}."]
        Settings = Topic

    class MoreTopic(Topic):
        """What it talks about, and for how long."""

        minutes: int = setting(2, title="Minutes")

    class LongTalk(Talk):
        """Talks about a topic for a while."""

        type = "long_talk"
        Settings = MoreTopic

    assert issubclass(LongTalk.Settings, MoreTopic)
    assert LongTalk.Settings().task_messages == Talk.Settings().task_messages


@pytest.mark.parametrize("core", [FlowConfigNode, TaskNode, EndNode])
@pytest.mark.parametrize(
    "prompts", [{"task_messages": ["Greet {{ caller }}."]}, {"role_message": "You greet."}]
)
def test_a_core_types_subclass_cant_write_prompts_its_core_type_wouldnt_say(
    core: type[Node], prompts: dict[str, Any]
):
    with pytest.raises(NodeDeclarationError, match="writes its prompts from its settings"):
        type("Mine", (core,), {"__doc__": "Mine.", **prompts})


@pytest.mark.parametrize("core", [TaskNode, EndNode])
def test_a_task_or_end_subclasss_settings_cant_add_the_prompt_settings(core: type[Node]):
    class Settings(core.Settings):
        """With a prompt setting."""

        task_messages: list[FlowConfig.Message] = []

    with pytest.raises(NodeDeclarationError, match="doesn't read"):
        type("Mine", (core,), {"__doc__": "Mine.", "Settings": Settings})


def test_a_node_subclass_gives_its_prompt_settings_new_defaults():
    class Greeting(FlowConfigNode.Settings):
        """A greeting's settings."""

        task_messages: list[FlowConfig.Message] = [
            FlowConfig.Message(role="developer", content="Greet the caller.")
        ]

    class Greeter(FlowConfigNode):
        """Greets the caller."""

        Settings = Greeting

    config = export_flow_config(document(node_type="node"), NodeRegistry(node_types=[Greeter]))
    assert config.nodes["q"].task_messages == [
        FlowConfig.Message(role="developer", content="Greet the caller.")
    ]


def test_settings_cant_declare_the_prompts_themselves():
    with pytest.raises(NodeDeclarationError, match="declares task_messages"):

        class Mine(Node):
            """Mine."""

            type = "mine"

            class Settings(NodeSettings):
                """Mine."""

                task_messages: list[str] = setting([])

    with pytest.raises(NodeDeclarationError, match="declares role_message"):

        class Yours(Quote):
            """Yours."""

            type = "yours"

            class Settings(Quote.Settings):
                """Yours."""

                role_message: str = setting("")


def test_a_class_message_naming_a_setting_it_hasnt_is_still_refused():
    with pytest.raises(NodeDeclarationError, match=r"settings\.task_messages \}\} names none"):

        class Loop(Node):
            """Loops."""

            type = "loop"
            task_messages = ["Say {{ settings.task_messages }}."]


def test_code_reading_its_own_settings_reads_a_node_that_has_its_prompts_too():
    declared = Quote.Settings.__mro__[1]
    written = Quote.Settings(days=5).model_dump(mode="json")
    read = declared.from_node(FlowNode("q", data={"settings": written}))
    assert read.days == 5
    assert "task_messages" not in read.model_dump()


# Exporting


def test_an_unedited_node_exports_its_types_messages_with_its_settings_filled_in():
    node = exported({"days": 4})
    assert node["task_messages"] == [
        message("Quote 4 days for the {{ order.size }} bike."),
        message("How long will it take?", role="user"),
    ]
    assert node["role_message"] == "You price repairs for {{ shop }}."


def test_edited_messages_have_settings_filled_in_once_as_written():
    node = exported(
        {
            **messages(
                "{{ settings.days }} {{ settings.rush }} {{settings.parts}} [{{ settings.note }}]",
                "{{ settings.shop_line }} {{ shop }}, {{ order.size }}, \\{{ settings.days }}",
            ),
            "role_message": "For {{ agent.name }}, {{ settings.days }} days.",
        }
    )
    assert node["task_messages"] == [
        message("3 False chain, tyre []"),
        message("At {{ shop }}. {{ shop }}, {{ order.size }}, \\{{ settings.days }}"),
    ]
    assert node["role_message"] == "For {{ agent.name }}, 3 days."


def test_roles_export_as_given_and_an_empty_role_message_as_none():
    node = exported(
        {
            "task_messages": [message("Hi.", "user"), message("Hello.", "assistant")],
            "role_message": "",
        }
    )
    assert [m["role"] for m in node["task_messages"]] == ["user", "assistant"]
    assert "role_message" not in node


def test_an_emptied_list_exports_as_no_messages():
    assert exported({"task_messages": []})["task_messages"] == []


def test_a_nodes_data_holds_its_prompts_with_its_other_settings():
    settings = exported(messages("Hi."))["data"]["settings"]
    assert settings["task_messages"] == [message("Hi.")]
    assert settings["days"] == 3


def test_an_exported_flow_written_out_as_yaml_reads_back_the_same(tmp_path: Path):
    config = export_flow_config(document(messages("Quote {{ settings.days }}.")), REGISTRY)
    written = tmp_path / "flow.yaml"
    written.write_text(
        yaml.safe_dump(config.model_dump(mode="json", exclude_unset=True), sort_keys=False)
    )
    assert FlowConfig.from_file(written).model_dump() == config.model_dump()


# Checking


@pytest.mark.parametrize(
    "settings, problem",
    [
        (messages("{{ settings.nope }}"), r"settings\.nope \}\} names none"),
        (messages("{{ settings.days.x }}"), r"settings\.days\.x \}\} names none"),
        (messages("{{ settings }}"), r"\{\{ settings \}\} names none"),
        (messages("{{ settings.task_messages }}"), r"settings\.task_messages \}\} names none"),
        ({"role_message": "{{ settings.role_message }}"}, r"role_message \}\} names none"),
        ({"role_message": "{{ settings.nope }}"}, r"settings\.nope \}\} names none"),
        (
            {**messages("{{ settings.shop_line }}"), "shop_line": "{{ settings.days }}"},
            r"once its settings are filled in",
        ),
        ({"task_messages": [{"role": "user"}]}, r"task_messages\.0\.content"),
        ({"task_messages": [{**message("Hi."), "name": "x"}]}, r"task_messages\.0\.name"),
        ({"task_messages": "Hi."}, r"task_messages"),
    ],
)
def test_prompts_a_node_cant_fill_in_are_its_invalid_settings(
    settings: dict[str, Any], problem: str
):
    found = validate_graph(document(settings), REGISTRY)
    assert [(i.code, i.node_id) for i in found] == [("invalid_settings", "q")]
    assert re.search(problem, found[0].message), found[0].message


@pytest.mark.parametrize(
    "named",
    [
        "{{ shop }}",
        "{{ order.size }}",
        "{{ order.size.inches }}",
        "{{ agent.name }}",
        "{{ eta }}",
        "{{ estimate }}",
        "{{ estimate.total }}",
        "{{ booking.when }}",
        "{{ help }}",
        "\\{{ anything }}",
    ],
)
def test_a_prompt_can_name_inputs_and_what_functions_and_exits_save(named: str):
    assert issues(messages(f"Say {named}.")) == []
    assert issues({"role_message": f"Say {named}."}) == []


def test_a_prompt_can_name_what_its_types_own_prompts_name():
    assert issues(messages("Again, {{ found_bike }}."), "plain") == []
    assert issues(messages("Again, {{ found_bike }}."), "quote") == [("unknown_state", "q")]


@pytest.mark.parametrize(
    "settings",
    [
        messages("Hi {{ caller }}."),
        messages("Fine.", "Hi {{ order }}."),
        messages("Hi {{ agent.title }}."),
        {"role_message": "For {{ nope }}."},
        {**messages("{{ settings.shop_line }}"), "shop_line": "At {{ nope }}."},
    ],
)
def test_a_prompt_naming_state_nothing_declares_is_an_unknown_state(settings: dict[str, Any]):
    found = validate_graph(document(settings), REGISTRY)
    assert [(i.code, i.node_id) for i in found] == [("unknown_state", "q")]
    assert "in a prompt" in found[0].message


def test_unknown_state_is_found_in_a_subflows_graph_and_in_a_tts_say():
    doc = {
        "flow": graph(
            {"start": "start", "run": ("subflow", {"subflow": "inner"})},
            ("start", "next", "run"),
        ),
        "subflows": {
            "inner": graph(
                {
                    "start": "start",
                    "n": (
                        "node",
                        {
                            "task_messages": [message("Hi {{ shop }}.")],
                            "pre_actions": [{"type": "tts_say", "text": "One moment, {{ who }}."}],
                        },
                    ),
                },
                ("start", "next", "n"),
            )
        },
    }
    found = validate_graph(doc, REGISTRY)
    assert [(i.code, i.subflow, i.node_id) for i in found] == [("unknown_state", "inner", "n")]
    assert "{{ who }}" in found[0].message


# The catalogue and the config's inputs


def test_the_catalogue_describes_the_settings_with_their_defaults():
    catalog = REGISTRY.catalog()
    quote = next(t for t in catalog.node_types if t.type == "quote").settings
    task_messages = quote["properties"]["task_messages"]
    assert task_messages["title"] == "Task messages"
    assert task_messages["items"] == {"$ref": "#/$defs/Message"}
    assert task_messages["default"][1] == message("How long will it take?", role="user")
    assert quote["$defs"]["Message"]["required"] == ["role", "content"]
    assert quote["properties"]["role_message"]["default"] == "You price repairs for {{ shop }}."
    silent = next(t for t in catalog.node_types if t.type == "silent").settings
    assert "task_messages" not in silent.get("properties", {})


def test_the_catalogue_gives_each_type_the_texts_its_code_writes_that_arent_settings():
    class Announce(Node):
        """Announces itself."""

        type = "announce"
        task_messages = ["Ask about {{ settings.topic }}."]
        pre_actions = [{"type": "tts_say", "text": "One moment, {{ shop }}."}]
        post_actions = [{"type": "end_conversation"}]

        class Settings(NodeSettings):
            """What it asks about."""

            topic: str = setting("the bike", title="Topic")

    catalog = NodeRegistry(node_types=[Announce], inputs={"shop": "The shop."}).catalog()
    texts = {node_type.type: node_type.texts for node_type in catalog.node_types}

    # Its messages are its settings, which a node holds: only the action's text is the type's.
    assert texts["announce"] == ["One moment, {{ shop }}."]
    assert texts["task"] == ["{{ settings.role }}", "{{ settings.task }}"]
    assert texts["end"] == ["Say this and nothing else: {{ settings.text }}"]
    assert texts["node"] == texts["start"] == texts["subflow"] == []


@pytest.mark.parametrize("base", [StartNode, ReturnNode, SubflowNode])
@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("role_message", "You are kind."),
        ("role_message", ""),
        ("task_messages", ["Say hello."]),
        ("pre_actions", [{"type": "tts_say", "text": "Hello."}]),
        ("post_actions", [{"type": "tts_say", "text": "Bye."}]),
    ],
)
def test_a_type_that_exports_no_flows_node_cant_declare_what_one_says(
    base: type[Node], name: str, value: Any
):
    """Export drops a structural node's own messages, so its catalog would offer settings that
    are never said."""
    with pytest.raises(NodeDeclarationError, match=f"can't declare {name}"):
        type(
            "Structural",
            (base,),
            {"__doc__": "Says something.", "type": "structural", name: value},
        )


def test_a_structural_type_with_no_role_message_offers_none_to_edit():
    class Welcome(StartNode):
        """Starts the call."""

        type = "welcome"
        role_message = None

    assert "role_message" not in Welcome.Settings.model_fields


def test_inputs_keep_their_paths_and_the_config_their_keys():
    assert REGISTRY.catalog().inputs["order.colour"] == "The bike's colour."
    config = export_flow_config(document(), REGISTRY)
    assert config.inputs == ["shop", "order", "agent"]


def test_state_the_bots_code_sets_during_a_call_can_be_named_and_isnt_an_input():
    during = NodeRegistry(
        node_types=[Quote, Plain, Silent],
        inputs=REGISTRY.inputs,
        state={"caller": "The caller's name, once a hook asked", "found_bike": "The bike found"},
    )
    named = document(messages("Hi {{ caller }}."))

    assert validate_graph(named, during) == []
    assert export_flow_config(named, during).inputs == ["shop", "order", "agent"]
    assert during.catalog().state == {
        "caller": "The caller's name, once a hook asked",
        "found_bike": "The bike found",
    }


@pytest.mark.parametrize(
    ("inputs", "state", "problem"),
    [
        ({}, {"settings.x": "A setting."}, "state 'settings.x' isn't state a prompt can name"),
        ({}, {"1st": "A number."}, "state '1st' isn't state a prompt can name"),
        ({}, {"caller": 3}, "state 'caller' is described by a string"),
        ({"caller": "Before."}, {"caller": "During."}, "caller is both an input"),
    ],
)
def test_state_is_written_as_inputs_are_and_never_as_both(
    inputs: dict[str, Any], state: dict[str, Any], problem: str
):
    with pytest.raises(NodeDeclarationError, match=re.escape(problem)):
        NodeRegistry(node_types=[Plain], inputs=inputs, state=state)


# On a call


def test_an_edited_prompt_reaches_the_llm_with_its_settings_and_state_filled_in():
    flow = Flow(
        export_flow_config(
            document(
                {
                    "days": 6,
                    **messages("Quote {{ settings.days }} days to {{ agent.name }} at {{ shop }}."),
                }
            ),
            REGISTRY,
        ),
        handlers=REGISTRY,
    )

    roles: list[str] = []

    async def run() -> list[Any]:
        pipeline = FlowPipeline()
        await pipeline.start()
        try:
            await asyncio.wait_for(
                pipeline.flow_manager.initialize(
                    flow,
                    state={"shop": "Spoke & Chain", "order": {}, "agent": {"name": "Robin"}},
                ),
                2.0,
            )
            await pipeline.until(lambda: len(pipeline.llm.runs) == 1)
            await pipeline.settle()
            roles.append(pipeline.llm.settings.system_instruction)
        finally:
            await pipeline.stop()
        return [m.get("content") for m in pipeline.context.get_messages()]

    said = asyncio.run(run())
    assert "Quote 6 days to Robin at Spoke & Chain." in said
    # Flows adds its own guidance after the role.
    assert roles[0].startswith("You price repairs for Spoke & Chain.\n")


def test_a_call_missing_an_inputs_key_fails_to_start_naming_it():
    flow = Flow(export_flow_config(document(), REGISTRY), handlers=REGISTRY)

    async def run() -> None:
        pipeline = FlowPipeline()
        await pipeline.start()
        try:
            await asyncio.wait_for(
                pipeline.flow_manager.initialize(flow, state={"shop": "Spoke & Chain"}), 2.0
            )
        finally:
            await pipeline.stop()

    with pytest.raises(FlowInitializationError, match="order"):
        asyncio.run(run())
