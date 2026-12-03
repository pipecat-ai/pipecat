import asyncio
import json
from collections import deque
from collections.abc import Callable
from typing import Any, cast
from unittest.mock import AsyncMock, Mock

from pipecat.flows.manager import FlowManager
from pipecat.flows.types import FlowsFunctionSchema, NodeConfig
from pipecat.frames.frames import (
    Frame,
    LLMContextFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMMessagesAppendFrame,
)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineWorker
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import LLMContextAggregatorPair
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.services.llm_service import FunctionCallFromLLM, LLMService
from pipecat.services.settings import LLMSettings
from pipecat.workers.base_worker import BaseWorker
from pipecat.workers.runner import WorkerRunner


def assert_tts_speak_frames_queued(mock_worker, expected_texts):
    """Assert that TTSSpeakFrames with expected texts were queued."""
    from pipecat.frames.frames import TTSSpeakFrame

    tts_calls = [
        call
        for call in mock_worker.queue_frame.call_args_list
        if isinstance(call[0][0], TTSSpeakFrame)
    ]
    assert len(tts_calls) == len(expected_texts), (
        f"Expected {len(expected_texts)} TTS calls, got {len(tts_calls)}"
    )
    for text in expected_texts:
        assert any(text in getattr(call[0][0], "text", "") for call in tts_calls), (
            f"{text} TTS call not found"
        )


def get_queued_tts_speak_frames(mock_worker):
    """Return the TTSSpeakFrames queued on the mock worker, in order."""
    from pipecat.frames.frames import TTSSpeakFrame

    return [
        call[0][0]
        for call in mock_worker.queue_frame.call_args_list
        if isinstance(call[0][0], TTSSpeakFrame)
    ]


def assert_end_frame_queued(mock_worker):
    """Assert that an EndFrame was queued."""
    from pipecat.frames.frames import EndFrame

    end_calls = [
        call for call in mock_worker.queue_frame.call_args_list if isinstance(call[0][0], EndFrame)
    ]
    assert len(end_calls) == 1, "EndFrame not queued"


def get_advertised_tools(mock_worker):
    """Return the tools from the most recent LLMSetToolsFrame queued (or NOT_GIVEN).

    FlowManager advertises a node's tools via an LLMSetToolsFrame; the LLM service
    registers the handlers they carry when it sees them.
    """
    from pipecat.frames.frames import LLMSetToolsFrame
    from pipecat.processors.aggregators.llm_context import NOT_GIVEN

    set_tools_frames = [
        frame
        for call in mock_worker.queue_frames.call_args_list
        for frame in call[0][0]
        if isinstance(frame, LLMSetToolsFrame)
    ]
    return set_tools_frames[-1].tools if set_tools_frames else NOT_GIVEN


def get_advertised_tool_handlers(mock_worker):
    """Return {name: handler} from the most recent LLMSetToolsFrame queued."""
    from pipecat.processors.aggregators.llm_context import NOT_GIVEN

    tools = get_advertised_tools(mock_worker)
    if tools is NOT_GIVEN:
        return {}
    return {schema.name: schema.handler for schema in tools.standard_tools}


def make_mock_worker():
    """Create a mock PipelineWorker wired up so that actions don't hang."""
    mock_worker = AsyncMock()

    # Mock queue_frame method that simulates queued frames reaching all the way downstream.
    # This is necessary for action execution to not hang, waiting.
    async def queue_frame(frame):
        handler = getattr(mock_worker, "on_frame_reached_downstream", None)
        if handler:
            await handler(mock_worker, frame)

    mock_worker.queue_frame = AsyncMock(side_effect=queue_frame)

    # Mock stuff necessary for registering on_frame_reached_downstream handler.
    mock_worker.add_reached_downstream_filter = Mock()

    def mock_event_handler(event_name):
        def decorator(func):
            setattr(mock_worker, event_name, func)
            return func

        return decorator

    mock_worker.event_handler = mock_event_handler

    return mock_worker


def make_node(name: str, **fields: Any) -> NodeConfig:
    """A node named ``name`` whose one task message is its name."""
    return cast(
        NodeConfig,
        {"name": name, "task_messages": [{"role": "developer", "content": name}], **fields},
    )


def make_function(name: str, handler: Callable, **options: Any) -> FlowsFunctionSchema:
    """A function with no parameters, run by ``handler``."""
    return FlowsFunctionSchema(
        name=name, description=name, properties={}, required=[], handler=handler, **options
    )


class ScriptedLLM(LLMService):
    """An LLM whose runs call the functions its script names.

    Each run records the names of the tools it was offered in ``runs`` and
    calls the functions of the next step of ``script``, if any. A call's id
    is ``<function>-<run number>``.
    """

    def __init__(self, **kwargs: Any):
        super().__init__(
            settings=LLMSettings(
                model="scripted",
                system_instruction=None,
                temperature=None,
                max_tokens=None,
                top_p=None,
                top_k=None,
                frequency_penalty=None,
                presence_penalty=None,
                seed=None,
                filter_incomplete_user_turns=None,
                user_turn_completion_config=None,
            ),
            **kwargs,
        )
        self.script: deque[list[str]] = deque()
        self.runs: list[list[str]] = []

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        if not isinstance(frame, LLMContextFrame):
            await self.push_frame(frame, direction)
            return

        tools = frame.context.tools
        self.runs.append([tool.name for tool in tools.standard_tools] if tools else [])
        calls = self.script.popleft() if self.script else []
        await self.push_frame(LLMFullResponseStartFrame())
        await self.run_function_calls(
            [
                FunctionCallFromLLM(
                    function_name=name,
                    tool_call_id=f"{name}-{len(self.runs)}",
                    arguments={},
                    context=frame.context,
                )
                for name in calls
            ]
        )
        await self.push_frame(LLMFullResponseEndFrame())


class PassThrough(FrameProcessor):
    """Passes every frame on, as the processors between a bot's LLM and its aggregator do."""

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        await self.push_frame(frame, direction)


class FlowPipeline:
    """A FlowManager on a running pipeline, with a real aggregator pair and a ScriptedLLM.

    Two pass-through processors sit between the LLM and the assistant
    aggregator, as in a bot; ``tts`` takes the first one's place. ``workers``
    run beside the pipeline worker, on its bus. Wait for a state with
    :meth:`until`, never for a time.
    """

    def __init__(
        self,
        *,
        tts: FrameProcessor | None = None,
        global_functions: list | None = None,
        workers: list[BaseWorker] | tuple[BaseWorker, ...] = (),
        **llm_kwargs: Any,
    ):
        self.llm = ScriptedLLM(**llm_kwargs)
        self.context = LLMContext()
        aggregators = LLMContextAggregatorPair(self.context)
        self.worker = PipelineWorker(
            Pipeline(
                [
                    aggregators.user(),
                    self.llm,
                    tts or PassThrough(),
                    PassThrough(),
                    aggregators.assistant(),
                ]
            ),
            cancel_on_idle_timeout=False,
        )
        self.flow_manager = FlowManager(
            worker=self.worker,
            llm=self.llm,
            context_aggregator=aggregators,
            global_functions=global_functions,
        )
        self.entered: list[str] = []

        @self.flow_manager.event_handler("on_node_entered")
        async def on_node_entered(flow_manager, entered):
            self.entered.append(entered.node)

        self._runner = WorkerRunner(handle_sigint=False)
        self._run: asyncio.Task | None = None
        self.workers = list(workers)

    async def start(self) -> None:
        await asyncio.wait_for(self._runner.add_workers(self.worker), timeout=2.0)
        if self.workers:
            await asyncio.wait_for(self._runner.add_workers(*self.workers), timeout=2.0)
        self._run = asyncio.create_task(self._runner.run(auto_end=False))

    async def stop(self) -> None:
        """Cancel the pipeline and wait for it to end."""
        if self._run:
            run, self._run = self._run, None
            await asyncio.wait_for(self._runner.cancel(), timeout=5.0)
            await asyncio.wait_for(run, timeout=5.0)

    async def user_says(self, text: str, *script: list[str]) -> None:
        """Add a user message and run the LLM, whose next runs call the functions of ``script``."""
        self.llm.script.extend(script)
        await self.worker.queue_frame(
            LLMMessagesAppendFrame([{"role": "user", "content": text}], run_llm=True)
        )

    def result_of(self, name: str) -> Any:
        """The result in the context of the latest call of ``name``, or None while it has none.

        Only for a call that isn't asynchronous, whose result replaces its
        ``IN_PROGRESS`` message.
        """
        for message in reversed(self.context.get_messages()):
            if message.get("role") == "tool" and message["tool_call_id"].startswith(f"{name}-"):
                try:
                    return json.loads(message["content"])
                except ValueError:
                    return None
        return None

    async def until(self, reached: Callable[[], bool], timeout: float = 2.0) -> None:
        """Wait until ``reached()`` is true, failing if it isn't within ``timeout`` seconds."""
        async with asyncio.timeout(timeout):
            while not reached():
                await asyncio.sleep(0.005)

    async def settle(self) -> None:
        """Wait for every frame queued so far, and what they set off, to have gone through."""
        if not await self.worker.flush_pipeline(timeout=2.0):
            raise AssertionError("the pipeline didn't settle")
