#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for how an LLM service runs its LLM extensions."""

import asyncio
import unittest
from collections.abc import Callable
from dataclasses import dataclass, field

from loguru import logger

from pipecat.adapters.llm.schemas.function_schema import FunctionSchema
from pipecat.frames.frames import (
    DataFrame,
    EndFrame,
    Frame,
    FunctionCallFromLLM,
    FunctionCallInProgressFrame,
    FunctionCallsStartedFrame,
    LLMContextFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMServiceMetadataFrame,
    LLMTextFrame,
    LLMUpdateSettingsFrame,
    StartFrame,
    StopFrame,
    SystemFrame,
    TextFrame,
    UserTurnInferenceCompletedFrame,
)
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.frame_processor import FrameDirection, FrameProcessorSetup
from pipecat.services.base_llm_extension import BaseLLMExtension, LLMExtensionTool
from pipecat.services.llm_service import LLMService
from pipecat.services.settings import LLMSettings
from pipecat.tests.utils import SleepFrame, run_test
from pipecat.utils.asyncio.task_manager import TaskManager
from tests.frame_processor_helpers import frame_processor_setup


class _MockLLMService(LLMService):
    """Minimal LLM service that pushes every frame onward, as a concrete service does."""

    def __init__(self, **kwargs):
        settings = LLMSettings(
            model="test-model",
            system_instruction=kwargs.pop("system_instruction", None),
            temperature=None,
            max_tokens=None,
            top_p=None,
            top_k=None,
            frequency_penalty=None,
            presence_penalty=None,
            seed=None,
            filter_incomplete_user_turns=None,
            user_turn_completion_config=None,
            extensions=kwargs.pop("extensions", []),
        )
        super().__init__(settings=settings, **kwargs)

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        if isinstance(frame, _FunctionCallsFrame):
            await self.run_function_calls(_function_calls(frame.names))
        else:
            await self.push_frame(frame, direction)


@dataclass
class _FunctionCallsFrame(DataFrame):
    """Asks the service to run a call of each named function, as an inference would."""

    names: list[str] = field(default_factory=list)


class _Recorder(BaseLLMExtension):
    """An extension that records what it sees and does what it is told."""

    def __init__(
        self,
        *,
        order: int = 0,
        instruction: str | None = None,
        filter: Callable[[Frame], list[Frame]] | None = None,
        process_filter: Callable[[Frame], list[Frame]] | None = None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.order = order
        self._instruction = instruction
        self._filter = filter
        self._process_filter = process_filter
        self.processed: list[tuple[Frame, FrameDirection]] = []
        self.filtered: list[Frame] = []
        self.incoming_filtered: list[Frame] = []
        self.set_up = False
        self.cleaned_up = False

    async def setup(self, setup: FrameProcessorSetup):
        await super().setup(setup)
        self.set_up = True

    async def cleanup(self):
        await super().cleanup()
        self.cleaned_up = True

    @property
    def system_instruction(self) -> str | None:
        return self._instruction

    async def filter_process_frame(self, frame: Frame, direction: FrameDirection) -> list[Frame]:
        self.incoming_filtered.append(frame)
        return self._process_filter(frame) if self._process_filter else [frame]

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        self.processed.append((frame, direction))

    async def filter_push_frame(self, frame: Frame, direction: FrameDirection) -> list[Frame]:
        self.filtered.append(frame)
        return self._filter(frame) if self._filter else [frame]


class _Alpha(_Recorder):
    """A recorder of a class of its own, for a service that holds several: one of each class."""


class _Beta(_Recorder):
    """A recorder of a class of its own, for a service that holds several: one of each class."""


class _Gamma(_Recorder):
    """A recorder of a class of its own, for a service that holds several: one of each class."""


def _append(suffix: str) -> Callable[[Frame], list[Frame]]:
    """A filter that appends ``suffix`` to the text of every LLMTextFrame."""

    def filter(frame: Frame) -> list[Frame]:
        if isinstance(frame, LLMTextFrame):
            return [LLMTextFrame(frame.text + suffix)]
        return [frame]

    return filter


def _texts(frames: list[Frame]) -> list[str]:
    return [frame.text for frame in frames if isinstance(frame, LLMTextFrame)]


def _function_calls(names: list[str]) -> list[FunctionCallFromLLM]:
    """A call of each named function."""
    return [
        FunctionCallFromLLM(
            function_name=name, tool_call_id=name, arguments={}, context=LLMContext()
        )
        for name in names
    ]


def _record_function_runs(service: LLMService, names: list[str]) -> list[str]:
    """Register the named functions; the list each one adds its name to when it runs."""
    run: list[str] = []

    async def handler(params):
        run.append(params.function_name)
        await params.result_callback("ok")

    for name in names:
        if not service.has_function(name):
            service.register_function(name, handler)
    return run


async def _run_function_calls(service: LLMService, *calls: list[str]) -> list[str]:
    """Have the service run each list of function calls in turn; the names of the ones it ran."""
    run = _record_function_runs(service, [name for names in calls for name in names])
    await run_test(service, frames_to_send=[_FunctionCallsFrame(names) for names in calls])
    return run


async def _sync_tools(service: LLMService):
    """Have the service sync its tools, as it does on every inference."""
    await service.process_frame(LLMContextFrame(LLMContext()), FrameDirection.DOWNSTREAM)


async def _update_settings(service: LLMService, delta: LLMSettings):
    await service.process_frame(LLMUpdateSettingsFrame(delta=delta), FrameDirection.DOWNSTREAM)


class _SlowInferenceService(_MockLLMService):
    """A service whose inference takes 0.3s, then answers with one text frame."""

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        if not isinstance(frame, LLMContextFrame):
            await super().process_frame(frame, direction)
            return
        await LLMService.process_frame(self, frame, direction)
        try:
            await self.push_frame(LLMFullResponseStartFrame())
            await asyncio.sleep(0.3)
            await self.push_frame(LLMTextFrame("answer"))
        finally:
            await self.push_frame(LLMFullResponseEndFrame())


@dataclass
class _CancelInferenceFrame(SystemFrame):
    """Asks the canceller to cancel the inference for ``context_frame``."""

    context_frame: LLMContextFrame | None = None


class _Canceller(BaseLLMExtension):
    """Cancels the inference a ``_CancelInferenceFrame`` names."""

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        if isinstance(frame, _CancelInferenceFrame):
            assert frame.context_frame is not None
            await self.cancel_inference_in_progress(frame.context_frame)


class TestLLMExtensions(unittest.IsolatedAsyncioTestCase):
    async def test_extensions_see_every_frame_the_service_processes(self):
        extension = _Recorder()
        service = _MockLLMService(extensions=[extension])
        text = TextFrame("hi")

        await run_test(service, frames_to_send=[text], ignore_start=False)

        self.assertEqual(
            [(type(frame), direction) for frame, direction in extension.processed],
            [
                (StartFrame, FrameDirection.DOWNSTREAM),
                (TextFrame, FrameDirection.DOWNSTREAM),
                (EndFrame, FrameDirection.DOWNSTREAM),
            ],
        )

    async def test_extensions_filter_what_the_service_pushes_in_order(self):
        later = _Beta(order=1, filter=_append("-later"))
        earlier = _Alpha(order=0, filter=_append("-earlier"))
        # Attached in the other order: the order decides.
        service = _MockLLMService(extensions=[later, earlier])

        received_down, _ = await run_test(
            service,
            frames_to_send=[LLMTextFrame("x")],
            expected_down_frames=[LLMServiceMetadataFrame, LLMTextFrame],
        )

        self.assertEqual(_texts(received_down), ["x-earlier-later"])

    async def test_frames_an_extension_adds_continue_through_the_ones_after_it(self):
        def add_one(frame: Frame) -> list[Frame]:
            if isinstance(frame, LLMTextFrame):
                return [frame, LLMTextFrame("added")]
            return [frame]

        adder = _Alpha(order=0, filter=add_one)
        after = _Beta(order=1)
        service = _MockLLMService(extensions=[adder, after])

        received_down, _ = await run_test(
            service,
            frames_to_send=[LLMTextFrame("x")],
            expected_down_frames=[LLMServiceMetadataFrame, LLMTextFrame, LLMTextFrame],
        )

        self.assertEqual(_texts(after.filtered), ["x", "added"])
        self.assertEqual(_texts(received_down), ["x", "added"])

    async def test_frames_go_out_in_the_order_the_extensions_produce_them(self):
        """A frame one extension adds goes through the rest and out before the next one."""

        def split(frame: Frame) -> list[Frame]:
            if isinstance(frame, LLMTextFrame):
                return [LLMTextFrame("first"), LLMTextFrame("second")]
            return [frame]

        class Announcer(BaseLLMExtension):
            async def filter_push_frame(
                self, frame: Frame, direction: FrameDirection
            ) -> list[Frame]:
                if isinstance(frame, LLMTextFrame) and frame.text == "first":
                    await self.push_frame(LLMTextFrame("announced"))
                return [frame]

        service = _MockLLMService(extensions=[_Recorder(filter=split), Announcer()])

        received_down, _ = await run_test(
            service,
            frames_to_send=[LLMTextFrame("x")],
            expected_down_frames=[
                LLMServiceMetadataFrame,
                LLMTextFrame,
                LLMTextFrame,
                LLMTextFrame,
            ],
        )

        self.assertEqual(_texts(received_down), ["announced", "first", "second"])

    async def test_an_extension_can_hold_a_frame_back(self):
        dropper = _Recorder(filter=lambda frame: [] if isinstance(frame, LLMTextFrame) else [frame])
        service = _MockLLMService(extensions=[dropper])

        received_down, _ = await run_test(
            service,
            frames_to_send=[LLMTextFrame("x")],
            expected_down_frames=[LLMServiceMetadataFrame],
        )

        self.assertEqual(_texts(received_down), [])

    async def test_what_an_extension_pushes_passes_the_extensions_outside_it(self):
        class Speaker(BaseLLMExtension):
            order = 1

            async def process_frame(self, frame: Frame, direction: FrameDirection):
                if isinstance(frame, TextFrame):
                    await self.push_frame(LLMTextFrame("spoken"))
                    await self.push_frame(LLMTextFrame("up"), FrameDirection.UPSTREAM)
                    await self.broadcast_frame(UserTurnInferenceCompletedFrame)

        # A filter that would drop the text, were it handed it.
        inside = _Alpha(
            order=0, filter=lambda frame: [] if isinstance(frame, LLMTextFrame) else [frame]
        )
        outside = _Beta(order=2, filter=_append("-outside"))
        service = _MockLLMService(extensions=[inside, Speaker(), outside])

        received_down, received_up = await run_test(
            service,
            frames_to_send=[TextFrame("hi")],
            expected_down_frames=[
                LLMServiceMetadataFrame,
                LLMTextFrame,
                UserTurnInferenceCompletedFrame,
                TextFrame,
            ],
            expected_up_frames=[
                LLMServiceMetadataFrame,
                LLMTextFrame,
                UserTurnInferenceCompletedFrame,
            ],
        )

        self.assertEqual(_texts(received_down), ["spoken-outside"])
        self.assertEqual(_texts(received_up), ["up-outside"])
        self.assertEqual(_texts(inside.filtered), [])
        self.assertEqual(_texts(outside.filtered), ["spoken", "up"])
        self.assertEqual(
            len([f for f in outside.filtered if isinstance(f, UserTurnInferenceCompletedFrame)]), 2
        )
        self.assertEqual(
            [f for f in inside.filtered if isinstance(f, UserTurnInferenceCompletedFrame)], []
        )

    async def test_extensions_process_a_frame_from_the_outside_in(self):
        """Each extension processes a frame before it filters any frame pushed in response."""
        log: list[str] = []

        class Responder(BaseLLMExtension):
            """Answers a TextFrame with a frame of its own, and logs what it is handed."""

            def __init__(self, name: str, order: int):
                super().__init__()
                self._name = name
                self.order = order

            async def process_frame(self, frame: Frame, direction: FrameDirection):
                if isinstance(frame, TextFrame):
                    log.append(f"{self._name} processes")
                    await self.push_frame(LLMTextFrame(f"from {self._name}"))

            async def filter_push_frame(
                self, frame: Frame, direction: FrameDirection
            ) -> list[Frame]:
                if isinstance(frame, LLMTextFrame):
                    log.append(f"{self._name} filters {frame.text}")
                return [frame]

        class A(Responder):
            pass

        class B(Responder):
            pass

        class C(Responder):
            pass

        service = _MockLLMService(extensions=[A("A", 0), B("B", 1), C("C", 2)])

        received_down, _ = await run_test(service, frames_to_send=[TextFrame("hi")])

        self.assertEqual(
            log,
            [
                "C processes",
                "B processes",
                "C filters from B",
                "A processes",
                "B filters from A",
                "C filters from A",
            ],
        )
        self.assertEqual(_texts(received_down), ["from C", "from B", "from A"])

    async def test_extensions_are_set_up_and_cleaned_up_with_the_service(self):
        extension = _Recorder()
        service = _MockLLMService(extensions=[extension])

        await run_test(service, frames_to_send=[])

        self.assertTrue(extension.set_up)
        self.assertTrue(extension.cleaned_up)
        # The service lets the extension go with it.
        self.assertIsNone(extension.attached_service)

    async def test_an_extension_added_in_hand_is_set_up_with_the_service(self):
        service = _MockLLMService(system_instruction="APP")
        extension = _Recorder(instruction="ADDED")

        service.add_extension(extension)
        await service.setup(frame_processor_setup(TaskManager()))

        self.assertTrue(extension.set_up)
        self.assertEqual(service.settings.system_instruction, "APP\n\nADDED")
        await service.cleanup()
        self.assertTrue(extension.cleaned_up)

    async def test_adding_an_extension_to_a_running_service_is_refused(self):
        service = _MockLLMService()
        await service.setup(frame_processor_setup(TaskManager()))

        with self.assertRaises(RuntimeError):
            service.add_extension(_Recorder())
        await service.cleanup()

    async def test_instructions_compose_after_the_base_in_order(self):
        service = _MockLLMService(
            system_instruction="APP",
            extensions=[
                _Alpha(order=1, instruction="LATER"),
                _Beta(order=0, instruction="EARLIER"),
                _Gamma(order=0),
            ],
        )

        self.assertEqual(service.settings.system_instruction, "APP\n\nEARLIER\n\nLATER")

    async def test_an_extensions_tools_are_advertised_and_withdrawn_with_the_registry(self):
        """A tool an extension returns is built in; one it stops returning goes."""
        calls = []

        async def handler(params):
            calls.append(params.function_name)
            await params.result_callback("ok")

        class Companion(BaseLLMExtension):
            """Adds a tool for every registered tool whose name starts with "go"."""

            def builtin_tools(self, registered):
                return [
                    LLMExtensionTool(
                        FunctionSchema(
                            name=f"stop_{name}",
                            description="",
                            properties={},
                            required=[],
                            handler=handler,
                        ),
                        cancel_on_interruption=False,
                    )
                    for name in registered
                    if name and name.startswith("go")
                ]

        service = _MockLLMService(extensions=[Companion()])
        service.register_function("go_fetch", handler)
        await _sync_tools(service)

        self.assertEqual(set(service.get_llm_adapter().builtin_tools), {"stop_go_fetch"})
        self.assertTrue(service.has_function("stop_go_fetch"))
        # The name is reserved while the tool is built in.
        with self.assertRaises(ValueError):
            service.register_function("stop_go_fetch", handler)

        service.unregister_function("go_fetch")
        await _sync_tools(service)

        self.assertEqual(set(service.get_llm_adapter().builtin_tools), set())
        self.assertFalse(service.has_function("stop_go_fetch"))

        # The tool runs with the options it was built with.
        service = _MockLLMService(extensions=[Companion()])
        service.register_function("go_fetch", handler)
        down, _ = await run_test(service, frames_to_send=[_FunctionCallsFrame(["stop_go_fetch"])])

        (in_progress,) = [f for f in down if isinstance(f, FunctionCallInProgressFrame)]
        self.assertFalse(in_progress.cancel_on_interruption)
        self.assertEqual(calls, ["stop_go_fetch"])

    async def test_a_users_tool_keeps_its_name_over_an_extensions(self):
        calls = []

        async def handler(params):
            calls.append("user")
            await params.result_callback("ok")

        async def builtin_handler(params):
            calls.append("builtin")
            await params.result_callback("ok")

        class Companion(BaseLLMExtension):
            def builtin_tools(self, registered):
                return [
                    LLMExtensionTool(
                        FunctionSchema(
                            name="helper",
                            description="",
                            properties={},
                            required=[],
                            handler=builtin_handler,
                        )
                    )
                ]

        service = _MockLLMService(extensions=[Companion()])
        service.register_function("helper", handler)
        await run_test(service, frames_to_send=[_FunctionCallsFrame(["helper"])])

        self.assertEqual(set(service.get_llm_adapter().builtin_tools), set())
        self.assertEqual(calls, ["user"])

    async def test_an_extension_tools_call_start_is_announced_only_if_the_tool_asks(self):
        """Either way the call is run, and the tool's name is reserved."""
        run = []

        async def handler(params):
            run.append(params.function_name)
            await params.result_callback("ok")

        def tool(name: str, **kwargs) -> LLMExtensionTool:
            schema = FunctionSchema(
                name=name, description="", properties={}, required=[], handler=handler
            )
            return LLMExtensionTool(schema, **kwargs)

        class Companion(BaseLLMExtension):
            def builtin_tools(self, registered):
                return [tool("quiet"), tool("announced", announce_call_start=True)]

        service = _MockLLMService(extensions=[Companion()])
        started_events = []

        @service.event_handler("on_function_calls_started")
        async def on_function_calls_started(service, function_calls):
            started_events.append([c.function_name for c in function_calls])

        down, _ = await run_test(
            service, frames_to_send=[_FunctionCallsFrame(["quiet", "announced"])]
        )

        (started,) = [f for f in down if isinstance(f, FunctionCallsStartedFrame)]
        self.assertEqual([c.function_name for c in started.function_calls], ["announced"])
        self.assertEqual(started_events, [["announced"]])
        self.assertEqual(run, ["quiet", "announced"])
        for name in ("quiet", "announced"):
            with self.assertRaises(ValueError):
                service.register_function(name, handler)

    async def test_function_calls_run_as_given_when_no_extension_filters_them(self):
        service = _MockLLMService(extensions=[_Recorder()])

        self.assertEqual(
            await _run_function_calls(service, ["first", "second"]), ["first", "second"]
        )

    async def test_an_extension_can_drop_a_function_call(self):
        class Dropper(BaseLLMExtension):
            async def filter_function_calls(self, function_calls):
                return [call for call in function_calls if call.function_name != "dropped"]

        service = _MockLLMService(extensions=[Dropper()])

        self.assertEqual(
            await _run_function_calls(service, ["kept", "dropped"], ["dropped"]), ["kept"]
        )

    async def test_function_calls_go_through_the_extensions_closest_first(self):
        seen: list[tuple[str, list[str]]] = []

        class Closer(BaseLLMExtension):
            order = 0

            async def filter_function_calls(self, function_calls):
                seen.append(("closer", [call.function_name for call in function_calls]))
                return function_calls[:1]

        class Farther(BaseLLMExtension):
            order = 1

            async def filter_function_calls(self, function_calls):
                seen.append(("farther", [call.function_name for call in function_calls]))
                return function_calls

        # Attached in the other order: the order decides.
        service = _MockLLMService(extensions=[Farther(), Closer()])

        self.assertEqual(await _run_function_calls(service, ["first", "second"]), ["first"])
        self.assertEqual(seen, [("closer", ["first", "second"]), ("farther", ["first"])])

    async def test_an_extension_can_run_function_calls(self):
        class Caller(BaseLLMExtension):
            async def process_frame(self, frame: Frame, direction: FrameDirection):
                if isinstance(frame, TextFrame):
                    await self.run_function_calls(_function_calls(["from the extension"]))

        service = _MockLLMService(extensions=[Caller()])
        run = _record_function_runs(service, ["from the extension"])

        await run_test(service, frames_to_send=[TextFrame("hi")])

        self.assertEqual(run, ["from the extension"])

    async def test_function_calls_an_extension_runs_pass_the_extensions_outside_it(self):
        seen: list[tuple[str, list[str]]] = []

        class Inside(BaseLLMExtension):
            order = 0

            # A filter that would drop the calls, were it handed them.
            async def filter_function_calls(self, function_calls):
                seen.append(("inside", [call.function_name for call in function_calls]))
                return []

        class Caller(BaseLLMExtension):
            order = 1

            async def process_frame(self, frame: Frame, direction: FrameDirection):
                if isinstance(frame, TextFrame):
                    await self.run_function_calls(_function_calls(["first", "second"]))

            async def filter_function_calls(self, function_calls):
                seen.append(("caller", [call.function_name for call in function_calls]))
                return []

        class Outside(BaseLLMExtension):
            order = 2

            async def filter_function_calls(self, function_calls):
                seen.append(("outside", [call.function_name for call in function_calls]))
                return function_calls[:1]

        service = _MockLLMService(extensions=[Inside(), Caller(), Outside()])
        run = _record_function_runs(service, ["first", "second"])

        await run_test(service, frames_to_send=[TextFrame("hi")])

        self.assertEqual(seen, [("outside", ["first", "second"])])
        self.assertEqual(run, ["first"])

    async def test_a_frame_an_extension_queues_is_processed_as_one_from_the_pipeline(self):
        class Queuer(_Recorder):
            async def process_frame(self, frame: Frame, direction: FrameDirection):
                await super().process_frame(frame, direction)
                if isinstance(frame, TextFrame) and frame.text == "trigger":
                    await self.queue_frame(TextFrame("queued"))

        inside, queuer, outside = _Alpha(order=0), Queuer(order=1), _Beta(order=2)
        service = _MockLLMService(extensions=[inside, queuer, outside])

        received_down, _ = await run_test(service, frames_to_send=[TextFrame("trigger")])

        def processed_texts(extension: _Recorder) -> list[str]:
            return [frame.text for frame, _ in extension.processed if type(frame) is TextFrame]

        # Every extension processes the queued frame, the one that queued it
        # included, and the service handles it: here, by pushing it on.
        for extension in (outside, queuer, inside):
            self.assertEqual(processed_texts(extension), ["trigger", "queued"])
        self.assertEqual(
            [frame.text for frame in received_down if type(frame) is TextFrame],
            ["trigger", "queued"],
        )

    async def test_an_extension_can_cancel_the_inference_in_progress(self):
        service = _SlowInferenceService(extensions=[_Canceller()])
        in_progress = LLMContextFrame(LLMContext())

        received_down, _ = await run_test(
            service,
            frames_to_send=[
                in_progress,
                SleepFrame(sleep=0.1),
                TextFrame("queued behind the inference"),
                _CancelInferenceFrame(context_frame=in_progress),
                SleepFrame(sleep=0.4),
            ],
        )

        # The response ends without its answer, and the frame queued behind
        # the inference is processed.
        self.assertEqual(_texts(received_down), [])
        self.assertEqual(
            len([f for f in received_down if isinstance(f, LLMFullResponseEndFrame)]), 1
        )
        self.assertEqual(
            [f.text for f in received_down if type(f) is TextFrame],
            ["queued behind the inference"],
        )

    async def test_cancelling_leaves_an_inference_that_is_not_in_progress_alone(self):
        service = _SlowInferenceService(extensions=[_Canceller()])
        queued = LLMContextFrame(LLMContext())

        received_down, _ = await run_test(
            service,
            frames_to_send=[
                LLMContextFrame(LLMContext()),
                SleepFrame(sleep=0.1),
                queued,
                _CancelInferenceFrame(context_frame=queued),
                SleepFrame(sleep=0.8),
            ],
        )

        self.assertEqual(_texts(received_down), ["answer", "answer"])

    async def test_an_inference_cancelling_itself_is_refused(self):
        class SelfCanceller(BaseLLMExtension):
            """Asks to cancel the inference from the inference's own output."""

            async def process_frame(self, frame: Frame, direction: FrameDirection):
                if isinstance(frame, LLMContextFrame):
                    self._context_frame = frame

            async def filter_push_frame(
                self, frame: Frame, direction: FrameDirection
            ) -> list[Frame]:
                if isinstance(frame, LLMFullResponseStartFrame):
                    await self.cancel_inference_in_progress(self._context_frame)
                return [frame]

        service = _SlowInferenceService(extensions=[SelfCanceller()])
        errors: list[str] = []
        sink = logger.add(lambda message: errors.append(str(message)), level="ERROR")
        try:
            received_down, _ = await run_test(
                service,
                frames_to_send=[
                    LLMContextFrame(LLMContext()),
                    TextFrame("queued behind the inference"),
                    SleepFrame(sleep=0.5),
                ],
            )
        finally:
            logger.remove(sink)

        # The inference runs on, and what is queued behind it is processed once.
        self.assertEqual(_texts(received_down), ["answer"])
        self.assertEqual(
            [f.text for f in received_down if type(f) is TextFrame],
            ["queued behind the inference"],
        )
        self.assertTrue(any("can't be cancelled from its own processing" in e for e in errors))

    async def test_a_settings_update_builds_and_adds_extensions(self):
        first = _Alpha(instruction="FIRST")
        service = _MockLLMService(extensions=[first])

        await run_test(
            service,
            frames_to_send=[
                LLMUpdateSettingsFrame(
                    delta=LLMSettings(extensions=[lambda: _Beta(instruction="SECOND")])
                )
            ],
        )

        recorders = [e for e in service.settings.extensions if isinstance(e, _Recorder)]
        self.assertEqual(len(recorders), 2)
        self.assertIs(recorders[0], first)
        second = recorders[1]
        self.assertIsInstance(second, _Beta)
        self.assertTrue(second.set_up)
        self.assertEqual(service.settings.system_instruction, "FIRST\n\nSECOND")

    async def test_get_extension_finds_the_attached_extension_of_a_class(self):
        alpha = _Alpha()
        service = _MockLLMService(extensions=[alpha])

        self.assertIs(service.get_extension(_Alpha), alpha)
        self.assertIsNone(service.get_extension(_Recorder))
        self.assertIsNone(service.get_extension(_Beta))

    async def test_a_second_extension_of_a_class_is_refused(self):
        with self.assertRaises(ValueError) as ctx:
            _MockLLMService(extensions=[_Recorder(), _Recorder()])
        self.assertIn("subclass", str(ctx.exception))

        service = _MockLLMService(extensions=[_Recorder()])
        with self.assertRaises(ValueError):
            service.add_extension(_Recorder())
        with self.assertRaises(ValueError):
            await _update_settings(service, LLMSettings(extensions=[_Recorder]))
        self.assertEqual(
            len([e for e in service.settings.extensions if isinstance(e, _Recorder)]), 1
        )

    async def test_constructor_settings_build_a_callable_entry(self):
        service = _MockLLMService(extensions=[_Recorder])

        self.assertIsInstance(service.get_extension(_Recorder), _Recorder)

    async def test_a_settings_update_takes_an_extension_in_hand(self):
        service = _MockLLMService()
        extension = _Recorder()

        await _update_settings(service, LLMSettings(extensions=[extension]))

        self.assertIs(service.get_extension(_Recorder), extension)

    async def test_an_extension_belongs_to_one_service(self):
        """A second service that an update with an extension in hand reaches refuses it."""
        extension = _Recorder()
        one = _MockLLMService()
        another = _MockLLMService()
        await one.setup(frame_processor_setup(TaskManager()))
        await another.setup(frame_processor_setup(TaskManager()))

        await _update_settings(one, LLMSettings(extensions=[extension]))
        self.assertIs(extension.attached_service, one)
        with self.assertRaises(ValueError):
            await _update_settings(another, LLMSettings(extensions=[extension]))

        await one.cleanup()
        await another.cleanup()

    async def test_a_settings_update_builds_an_extension_per_service(self):
        delta = LLMSettings(extensions=[_Recorder])
        one = _MockLLMService()
        another = _MockLLMService()

        await _update_settings(one, delta)
        await _update_settings(another, delta)

        built_for_one = one.get_extension(_Recorder)
        built_for_another = another.get_extension(_Recorder)
        self.assertIsNotNone(built_for_one)
        self.assertIsNot(built_for_one, built_for_another)

    async def test_extensions_filter_incoming_frames_from_outside_in(self):
        outer = _Beta(order=1, process_filter=_append("-outer"))
        inner = _Alpha(order=0, process_filter=_append("-inner"))
        service = _MockLLMService(extensions=[outer, inner])

        received_down, _ = await run_test(service, frames_to_send=[LLMTextFrame("x")])

        self.assertEqual(_texts(outer.incoming_filtered), ["x"])
        self.assertEqual(_texts(inner.incoming_filtered), ["x-outer"])
        self.assertEqual(_texts(received_down), ["x-outer-inner"])
        # Observe hooks see what survived the filters.
        self.assertEqual(_texts([frame for frame, _ in outer.processed]), ["x-outer-inner"])
        self.assertEqual(_texts([frame for frame, _ in inner.processed]), ["x-outer-inner"])

    async def test_incoming_filters_can_split_a_frame(self):
        def split(frame: Frame) -> list[Frame]:
            if isinstance(frame, LLMTextFrame):
                return [LLMTextFrame("one"), LLMTextFrame("two")]
            return [frame]

        extension = _Recorder(process_filter=split)
        service = _MockLLMService(extensions=[extension])

        received_down, _ = await run_test(service, frames_to_send=[LLMTextFrame("x")])

        self.assertEqual(_texts(received_down), ["one", "two"])
        self.assertEqual(_texts([frame for frame, _ in extension.processed]), ["one", "two"])

    async def test_an_extension_can_drop_an_incoming_frame(self):
        def drop_text(frame: Frame) -> list[Frame]:
            if isinstance(frame, LLMTextFrame) and frame.text == "drop":
                return []
            return [frame]

        extension = _Recorder(process_filter=drop_text)
        service = _MockLLMService(extensions=[extension])

        received_down, _ = await run_test(
            service, frames_to_send=[LLMTextFrame("drop"), LLMTextFrame("keep")]
        )

        self.assertEqual(_texts(received_down), ["keep"])
        self.assertEqual(_texts([frame for frame, _ in extension.processed]), ["keep"])

    async def test_an_extension_can_drop_an_inference_request(self):
        def drop_context(frame: Frame) -> list[Frame]:
            return [] if isinstance(frame, LLMContextFrame) else [frame]

        extension = _Recorder(process_filter=drop_context)
        service = _SlowInferenceService(extensions=[extension])

        received_down, _ = await run_test(service, frames_to_send=[LLMContextFrame(LLMContext())])

        self.assertFalse(
            any(isinstance(frame, LLMFullResponseStartFrame) for frame in received_down)
        )
        self.assertEqual(
            [frame for frame, _ in extension.processed if isinstance(frame, LLMContextFrame)], []
        )

    async def test_incoming_filters_do_not_see_system_frames(self):
        extension = _Recorder(process_filter=lambda frame: [frame])
        service = _MockLLMService(extensions=[extension])

        await run_test(
            service,
            frames_to_send=[LLMTextFrame("x")],
            ignore_start=False,
        )

        self.assertFalse(
            any(isinstance(frame, SystemFrame) for frame in extension.incoming_filtered)
        )
        self.assertTrue(any(isinstance(frame, StartFrame) for frame, _ in extension.processed))
        self.assertTrue(any(isinstance(frame, EndFrame) for frame, _ in extension.processed))

    async def test_incoming_filters_do_not_see_terminal_frames(self):
        extension = _Recorder(process_filter=lambda _frame: [])
        service = _MockLLMService(extensions=[extension])

        received_down, _ = await run_test(
            service,
            frames_to_send=[LLMTextFrame("drop")],
            ignore_start=False,
        )

        self.assertEqual(_texts(received_down), [])
        self.assertFalse(any(isinstance(frame, EndFrame) for frame in extension.incoming_filtered))
        self.assertTrue(any(isinstance(frame, EndFrame) for frame, _ in extension.processed))

        stop = StopFrame()
        self.assertEqual(
            await service._filter_incoming_frames(stop, FrameDirection.DOWNSTREAM), [stop]
        )
        self.assertFalse(any(isinstance(frame, StopFrame) for frame in extension.incoming_filtered))

    async def test_replaced_context_frame_can_be_cancelled_in_progress(self):
        replacement = LLMContextFrame(LLMContext())

        def replace_context(frame: Frame) -> list[Frame]:
            return [replacement] if isinstance(frame, LLMContextFrame) else [frame]

        replacer = _Recorder(process_filter=replace_context)
        service = _SlowInferenceService(extensions=[replacer, _Canceller()])

        received_down, _ = await run_test(
            service,
            frames_to_send=[
                LLMContextFrame(LLMContext()),
                SleepFrame(sleep=0.1),
                _CancelInferenceFrame(context_frame=replacement),
                SleepFrame(sleep=0.5),
            ],
        )

        self.assertEqual(_texts(received_down), [])
        self.assertIn(replacement, [frame for frame, _ in replacer.processed])


if __name__ == "__main__":
    unittest.main()
