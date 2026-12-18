"""A bot for trying context edits on every realtime service by hand.

Run from the repository root::

    uv run python context-edits-demo/bot.py

Talk to the bot at http://localhost:7860/client and press the edit buttons at
http://localhost:7860/edits. The buttons page picks the service the next
connection uses, applies a context edit to the running conversation, and shows
the ``LLMContext``'s messages next to what ``RealtimeContextSync`` asked the
service to do at its provider.

``README.md`` in this folder says which keys each service needs and has a
script to follow for each service.
"""

import asyncio
import datetime
import os
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import cast

from dotenv import load_dotenv
from fastapi import HTTPException
from fastapi.responses import HTMLResponse
from loguru import logger

from pipecat.adapters.llm.schemas.function_schema import FunctionSchema
from pipecat.adapters.llm.schemas.tools_schema import ToolsSchema
from pipecat.frames.frames import (
    Frame,
    FunctionCallResultProperties,
    InputDTMFFrame,
    LLMMessagesAppendFrame,
    LLMMessagesTransformFrame,
    LLMMessagesUpdateFrame,
    LLMRunFrame,
)
from pipecat.observers.base_observer import BaseObserver, FramePushed
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineWorker
from pipecat.processors.aggregators.llm_context import LLMContext, LLMContextMessage
from pipecat.processors.aggregators.llm_response_universal import LLMContextAggregatorPair
from pipecat.processors.frameworks.rtvi import RTVIServerMessageFrame
from pipecat.runner.run import app
from pipecat.runner.types import RunnerArguments
from pipecat.runner.utils import create_transport
from pipecat.services.llm_service import FunctionCallParams
from pipecat.transports.base_transport import BaseTransport
from pipecat.workers.runner import WorkerRunner

load_dotenv(override=True)

HERE = Path(__file__).parent

#
# The services
#

SERVICES = {
    "openai": "OpenAI Realtime",
    "azure": "Azure Realtime",
    "zoom": "Zoom AI Realtime",
    "inworld": "Inworld Realtime",
    "rime": "Rime Prism",
    "voicelive_realtime": "Azure Voice Live (gpt-realtime)",
    "voicelive": "Azure Voice Live (gpt-4o-mini)",
    "grok": "Grok Realtime",
    "gemini": "Gemini Live",
    "nova": "Nova Sonic",
    "ultravox": "Ultravox",
    "meta": "Meta Muse Realtime",
}

# The environment variables each service can't start without.
SERVICE_KEYS = {
    "openai": ["OPENAI_API_KEY"],
    "azure": ["AZURE_REALTIME_API_KEY", "AZURE_REALTIME_BASE_URL"],
    "zoom": ["ZOOM_AI_API_KEY"],
    "inworld": ["INWORLD_API_KEY"],
    "rime": ["RIME_API_KEY"],
    "voicelive_realtime": ["AZURE_VOICE_LIVE_API_KEY", "AZURE_VOICE_LIVE_ENDPOINT"],
    "voicelive": ["AZURE_VOICE_LIVE_API_KEY", "AZURE_VOICE_LIVE_ENDPOINT"],
    "grok": ["XAI_API_KEY"],
    "gemini": ["GOOGLE_API_KEY"],
    "nova": ["AWS_SECRET_ACCESS_KEY", "AWS_ACCESS_KEY_ID", "AWS_REGION"],
    "ultravox": ["ULTRAVOX_API_KEY"],
    "meta": ["META_API_KEY"],
}

# These only add to the end of the provider's conversation.
ADDS_AT_THE_END_ONLY = {"gemini", "nova", "ultravox", "meta"}

INSTRUCTION = """You are a voice assistant in a memory test. Follow these rules exactly.
- Keep every reply to one short sentence, in English.
- When the user tells you a fact about themselves, reply "Got it." and nothing else.
- When the user asks about something, answer only from what this conversation says. If nothing in this conversation says, reply "I don't know." Never guess.
- When a message asks you to tell the user something, say it to the user in one short sentence.
- Call get_current_weather only when the user asks you to check the weather. Call start_over only when the user asks you to start over.
- When the user asks for a story, make one up and tell it at length, at least fifteen sentences. This is the one exception to the one-sentence rule."""

WEATHER = {"conditions": "hailstorm", "celsius": 3}

#
# The edits
#

PACKAGE_NOTE = {"role": "developer", "content": "Tell the user that their package has arrived."}
ORDER_NOTE = {"role": "developer", "content": "For reference: the user's order number is 4471."}
SUMMARY = {
    "role": "developer",
    "content": "Summary of the conversation so far: the user's favorite color is purple.",
}
START_OVER_NOTE = {
    "role": "developer",
    "content": "Tell the user exactly this: All set, we have a clean slate.",
}


def fresh(message: dict[str, str]) -> LLMContextMessage:
    """Copy a message, so each edit adds a message object of its own."""
    return cast(LLMContextMessage, dict(message))


def text_of(message) -> str:
    """Return a message's text."""
    if not isinstance(message, dict):
        return f"<{type(message).__name__}>"
    content = message.get("content")
    if isinstance(content, list):
        content = " ".join(part.get("text", "") for part in content if isinstance(part, dict))
    return content or ""


def without_the_dog(messages):
    """Remove every user message about the dog, each with the replies that follow it."""
    kept = []
    removing = False
    for message in messages:
        if isinstance(message, dict) and message.get("role") == "user":
            text = text_of(message).lower()
            removing = "dog" in text or "pepper" in text
        if not removing:
            kept.append(message)
    return kept


@dataclass
class Edit:
    """One button: the frames it queues and the app pattern it stands for."""

    key: str
    label: str
    frame: str
    pattern: str
    frames: Callable[[], list[Frame]]


EDITS = [
    Edit(
        "note_answer",
        "Add a developer message and have the bot answer",
        'LLMMessagesAppendFrame(run_llm=True): "Tell the user that their package has arrived."',
        "Telling the bot about an event mid-call",
        lambda: [LLMMessagesAppendFrame(messages=[fresh(PACKAGE_NOTE)], run_llm=True)],
    ),
    Edit(
        "note_quiet",
        "Add a developer message, quietly",
        'LLMMessagesAppendFrame(run_llm=False): "For reference: the user\'s order number is 4471."',
        "Giving the bot information to use later",
        lambda: [LLMMessagesAppendFrame(messages=[fresh(ORDER_NOTE)], run_llm=False)],
    ),
    Edit(
        "summary",
        "Replace the conversation with a summary",
        "LLMMessagesUpdateFrame: \"Summary of the conversation so far: the user's favorite "
        'color is purple."',
        "Summarizing a long conversation",
        lambda: [LLMMessagesUpdateFrame(messages=[fresh(SUMMARY)])],
    ),
    Edit(
        "remove_dog",
        "Remove what I said about my dog",
        "LLMMessagesTransformFrame: drops every user message about the dog and its replies",
        "Trimming or redacting messages",
        lambda: [LLMMessagesTransformFrame(transform=without_the_dog)],
    ),
]
EDITS_BY_KEY = {edit.key: edit for edit in EDITS}
# A keypad key applies an edit too, so a `pipecat eval` scenario can press the buttons.
EDITS_BY_DTMF = dict(zip("1234", EDITS))


def expectation(edit: str, service: str) -> str:
    """What the README's support table says this edit does on this service."""
    name = SERVICES[service]
    end_only = service in ADDS_AT_THE_END_ONLY
    context_only = (
        f"Changes the context only, and a warning says so: {name} only adds to the end of its "
        "conversation."
    )
    if edit == "note_answer":
        return "The bot tells you your package has arrived."
    if edit == "note_quiet":
        if service == "nova":
            return (
                "Changes the context only, and a warning says so: Nova Sonic takes in a message "
                'only when the bot is asked to answer. "What is my order number?" gets "I don\'t '
                'know."'
            )
        if service == "ultravox":
            return (
                'The bot says nothing. "What is my order number?" gets "I don\'t know.": '
                "Ultravox's model reads the note as your own words, and doesn't take \"the "
                "user's order number\" to be yours."
            )
        expected = 'The bot says nothing. "What is my order number?" gets 4471.'
        if service == "grok":
            expected += (
                " Known gap: Grok can lose a quietly added message when you speak right after it."
            )
        return expected
    if edit == "summary":
        if end_only:
            return (
                f"{context_only} The bot still knows your dog and doesn't know your favorite color."
            )
        return (
            "The provider's conversation is replaced by the summary. The bot no longer knows "
            "your dog, and says your favorite color is purple."
        )
    if edit == "remove_dog":
        if end_only:
            return f"{context_only} The bot still knows your dog."
        if service == "grok":
            return (
                "Grok removes only the conversation's last messages. If the dog was the last "
                "thing said, the bot forgets it; otherwise this changes the context only, a "
                "warning says so, and the bot still knows."
            )
        return "The dog exchange is deleted at the provider. The bot no longer knows your dog."
    raise ValueError(edit)


#
# The conversation in progress, as the buttons page shows it
#


@dataclass
class Session:
    """One conversation: its service, its context, and the page's log of what happened."""

    service: str
    context: LLMContext
    # Set once the conversation's pipeline is built.
    worker: PipelineWorker = field(init=False)
    connected: bool = True
    log: list[dict] = field(default_factory=list)

    def record(self, kind: str, text: str):
        """Add a line to the page's log."""
        self.log.append({"time": time.strftime("%H:%M:%S"), "kind": kind, "text": text})

    def messages(self) -> list[dict]:
        """List the context's messages the way the page shows them."""
        shown = []
        for message in self.context.get_messages():
            if not isinstance(message, dict):
                shown.append({"role": "?", "text": f"<{type(message).__name__}>"})
                continue
            text = text_of(message)
            for call in cast(list[dict], message.get("tool_calls") or []):
                function = call["function"]
                text += f" [calls {function['name']}({function['arguments']})]"
            if message.get("role") == "tool":
                text = f"[result of {message.get('tool_call_id')}] {text}"
            shown.append({"role": message.get("role"), "text": text.strip()})
        return shown


state: dict = {"next_service": "openai", "session": None}


def record_warning(message):
    """Put context-edit warnings, and every error, in the page's log."""
    session: Session | None = state["session"]
    record = message.record
    about_edits = record["name"] in (
        "pipecat.services.realtime_context_sync",
        "pipecat.processors.aggregators.llm_response_universal",
    )
    is_error = record["level"].no >= logger.level("ERROR").no and "whisker" not in record["message"]
    if session and (about_edits or is_error):
        session.record("warning", record["message"])


def record_warnings():
    """Add the log sink once. The runner resets loguru at startup, so this waits for a bot."""
    if not state.get("log_sink"):
        state["log_sink"] = logger.add(record_warning, level="WARNING")


def describe(message) -> str:
    """Describe a message in one line for the page's log."""
    if not isinstance(message, dict):
        return f"<{type(message).__name__}>"
    text = text_of(message)
    if message.get("tool_calls"):
        text += " [function call]"
    return f'{message.get("role")}: "{text[:90]}"'


def record_provider_events(llm, session: Session):
    """Log each thing ``RealtimeContextSync`` asks the service to do at its provider."""
    sync = llm._context_sync

    async def on_seed_session(sync):
        count = len(session.context.get_messages())
        session.record("provider", f"Start the session from the context ({count} messages)")

    async def on_append_messages(sync, messages, run_llm):
        answer = "and ask for an answer" if run_llm else "without asking for an answer"
        for message in messages:
            session.record("provider", f"Add at the end, {answer}: {describe(message)}")

    async def on_insert_message(sync, message, previous_item_id):
        place = f"after item {previous_item_id}" if previous_item_id else "first"
        session.record("provider", f"Add {place}: {describe(message)}")

    async def on_delete_provider_item(sync, item_id):
        last = session.log[-1] if session.log else {}
        if "deleted" in last:
            last["deleted"].append(item_id)
            shown = ", ".join(last["deleted"][:3]) + (", ..." if len(last["deleted"]) > 3 else "")
            last["text"] = f"Delete {len(last['deleted'])} items: {shown}"
        else:
            session.record("provider", f"Delete item {item_id}")
            session.log[-1]["deleted"] = [item_id]

    async def on_request_response(sync):
        session.record("provider", "Ask for an answer")

    async def on_send_function_call_result(sync, tool_call_id, result, is_final, run_llm):
        kind = "result" if is_final else "intermediate result"
        session.record("provider", f"Send the {kind} of call {tool_call_id}: {result[:90]}")

    async def on_cancel_function_call(sync, tool_call_id, run_llm):
        why = "timed out" if run_llm else "cancelled"
        session.record("provider", f"Function call {tool_call_id} was {why}")

    for handler in (
        on_seed_session,
        on_append_messages,
        on_insert_message,
        on_delete_provider_item,
        on_request_response,
        on_send_function_call_result,
        on_cancel_function_call,
    ):
        # The sync takes a handler for these two events to mean the service can
        # insert and delete items, so they are only recorded for a service that
        # handles them itself.
        if handler in (on_insert_message, on_delete_provider_item) and not sync._has_handler(
            handler.__name__
        ):
            continue
        sync.add_event_handler(handler.__name__, handler)


#
# The buttons page
#


@app.get("/edits", response_class=HTMLResponse)
async def edits_page():
    """Serve the buttons page."""
    return (HERE / "page.html").read_text()


@app.get("/edits/state")
async def edits_state():
    """Return what the buttons page shows: services, buttons, context messages and log."""
    session: Session | None = state["session"]
    shown = session.service if session and session.connected else state["next_service"]
    return {
        "services": SERVICES,
        "missing_keys": {
            service: missing
            for service, keys in SERVICE_KEYS.items()
            if (missing := [key for key in keys if not os.getenv(key)])
        },
        "next_service": state["next_service"],
        "connected": bool(session and session.connected),
        "session_service": session.service if session else None,
        "edits": [
            {
                "key": edit.key,
                "label": edit.label,
                "frame": edit.frame,
                "pattern": edit.pattern,
                "expect": expectation(edit.key, shown),
            }
            for edit in EDITS
        ],
        "messages": session.messages() if session else [],
        "log": session.log if session else [],
    }


@app.post("/edits/service/{service}")
async def choose_service(service: str):
    """Choose the service the next connection uses."""
    if service not in SERVICES:
        raise HTTPException(404, f"No service called {service}")
    state["next_service"] = service
    return {"next_service": service}


@app.post("/edits/apply/{key}")
async def apply_edit_route(key: str):
    """Apply a button's edit to the running conversation."""
    session: Session | None = state["session"]
    if key not in EDITS_BY_KEY:
        raise HTTPException(404, f"No edit called {key}")
    if not session or not session.connected:
        raise HTTPException(409, "No conversation is running. Connect at /client first.")
    await apply_edit(session, EDITS_BY_KEY[key])
    return {"applied": key}


async def apply_edit(session: Session, edit: Edit):
    """Queue an edit's frames on the conversation's pipeline."""
    session.record("edit", f"Button: {edit.label}")
    await session.worker.queue_frames(edit.frames())


class DTMFEdits(BaseObserver):
    """Apply the edit a keypad key names, so a `pipecat eval` scenario can press the buttons."""

    def __init__(self, session: Session):
        """Initialize the observer.

        Args:
            session: The conversation whose buttons the keys press.
        """
        super().__init__()
        self._session = session
        self._seen: set[int] = set()
        self._tasks: set[asyncio.Task] = set()

    async def on_push_frame(self, data: FramePushed):
        """Apply the edit of each keypad key pressed, once."""
        frame = data.frame
        if isinstance(frame, InputDTMFFrame) and frame.id not in self._seen:
            self._seen.add(frame.id)
            task = asyncio.create_task(self._apply(frame.button.value))
            self._tasks.add(task)
            task.add_done_callback(self._tasks.discard)

    async def _apply(self, key: str):
        await apply_edit(self._session, EDITS_BY_DTMF[key])
        await asyncio.sleep(2.5)
        await self._session.worker.queue_frames(
            [RTVIServerMessageFrame(data={"edit": key, "done": True})]
        )


#
# The bot
#


def build(service: str, session_holder: dict):
    """Build the service and its context, following the service's example in examples/realtime."""

    async def get_current_weather(params: FunctionCallParams, location: str):  # noqa: D417
        """Get the current weather.

        Args:
            location: The city, e.g. "Lisbon".
        """
        await params.result_callback(WEATHER)

    async def start_over(params: FunctionCallParams):
        """Start the conversation over, keeping only a summary of it."""

        async def reset_context():
            session: Session = session_holder["session"]
            session.record("edit", 'Tool "start_over": replace the context and have the bot answer')
            await session.worker.queue_frames(
                [
                    LLMMessagesUpdateFrame(
                        messages=[fresh(SUMMARY), fresh(START_OVER_NOTE)], run_llm=True
                    )
                ]
            )

        await params.result_callback(
            {"status": "started over"},
            properties=FunctionCallResultProperties(
                run_llm=False, on_context_updated=reset_context
            ),
        )

    async def weather_handler(params: FunctionCallParams):
        await params.result_callback(WEATHER)

    schemas = ToolsSchema(
        standard_tools=[
            FunctionSchema(
                name="get_current_weather",
                description="Get the current weather",
                properties={"location": {"type": "string", "description": "The city"}},
                required=["location"],
                handler=weather_handler,
            ),
            FunctionSchema(
                name="start_over",
                description="Start the conversation over, keeping only a summary of it.",
                properties={},
                required=[],
                handler=start_over,
            ),
        ]
    )
    functions = [get_current_weather, start_over]
    opening: list[LLMContextMessage] = [{"role": "developer", "content": "Say hello."}]

    if service in ("openai", "azure"):
        from pipecat.services.openai.realtime.events import (
            AudioConfiguration,
            AudioInput,
            InputAudioNoiseReduction,
            InputAudioTranscription,
            SemanticTurnDetection,
            SessionProperties,
        )

        if service == "openai":
            from pipecat.services.openai.realtime.llm import OpenAIRealtimeLLMService

            llm = OpenAIRealtimeLLMService(
                api_key=os.environ["OPENAI_API_KEY"],
                settings=OpenAIRealtimeLLMService.Settings(
                    system_instruction=INSTRUCTION,
                    session_properties=SessionProperties(
                        audio=AudioConfiguration(
                            input=AudioInput(
                                transcription=InputAudioTranscription(),
                                turn_detection=SemanticTurnDetection(),
                                noise_reduction=InputAudioNoiseReduction(type="near_field"),
                            )
                        ),
                    ),
                ),
            )
        else:
            from pipecat.services.azure.realtime.llm import AzureRealtimeLLMService

            llm = AzureRealtimeLLMService(
                api_key=os.environ["AZURE_REALTIME_API_KEY"],
                base_url=os.environ["AZURE_REALTIME_BASE_URL"],
                settings=AzureRealtimeLLMService.Settings(
                    system_instruction=INSTRUCTION,
                    session_properties=SessionProperties(
                        audio=AudioConfiguration(
                            input=AudioInput(
                                transcription=InputAudioTranscription(model="whisper-1"),
                            )
                        ),
                    ),
                ),
            )
        return llm, LLMContext(opening, functions)
    if service == "zoom":
        from pipecat.services.zoom_ai.realtime.events import Speak
        from pipecat.services.zoom_ai.realtime.llm import ZoomAIRealtimeLLMService

        llm = ZoomAIRealtimeLLMService(
            api_key=os.environ["ZOOM_AI_API_KEY"],
            settings=ZoomAIRealtimeLLMService.Settings(
                system_instruction=INSTRUCTION, speak=Speak(voice="jenna")
            ),
        )
        return llm, LLMContext(opening, functions)
    if service == "inworld":
        from pipecat.services.inworld.realtime.llm import InworldRealtimeLLMService

        llm = InworldRealtimeLLMService(
            api_key=os.environ["INWORLD_API_KEY"],
            llm_model="google-ai-studio/gemini-3.1-flash-lite",
            voice="Sarah",
            settings=InworldRealtimeLLMService.Settings(system_instruction=INSTRUCTION),
        )
        return llm, LLMContext(opening, functions)
    if service.startswith("voicelive"):
        from pipecat.services.azure.voice_live.events import (
            AzureStandardVoice,
            InputAudioNoiseReduction,
            InputAudioTranscription,
            SessionProperties,
            TurnDetection,
        )
        from pipecat.services.azure.voice_live.llm import AzureVoiceLiveLLMService

        llm = AzureVoiceLiveLLMService(
            api_key=os.environ["AZURE_VOICE_LIVE_API_KEY"],
            endpoint=os.environ["AZURE_VOICE_LIVE_ENDPOINT"],
            settings=AzureVoiceLiveLLMService.Settings(
                model="gpt-realtime" if service == "voicelive_realtime" else "gpt-4o-mini",
                system_instruction=INSTRUCTION,
                session_properties=SessionProperties(
                    modalities=["text", "audio"],
                    voice=AzureStandardVoice(name="en-US-Ava:DragonHDLatestNeural"),
                    turn_detection=TurnDetection(
                        type="azure_semantic_vad",
                        silence_duration_ms=500,
                        remove_filler_words=True,
                    ),
                    input_audio_transcription=InputAudioTranscription(model="azure-speech"),
                    input_audio_noise_reduction=InputAudioNoiseReduction(),
                ),
            ),
        )
        return llm, LLMContext(opening, functions)
    if service == "grok":
        from pipecat.services.xai.realtime.events import SessionProperties
        from pipecat.services.xai.realtime.llm import GrokRealtimeLLMService

        llm = GrokRealtimeLLMService(
            api_key=os.environ["XAI_API_KEY"],
            settings=GrokRealtimeLLMService.Settings(
                system_instruction=INSTRUCTION,
                session_properties=SessionProperties(voice="rex"),
            ),
        )
        return llm, LLMContext(opening, functions)
    if service == "rime":
        from pipecat.services.rime.realtime.llm import RimeRealtimeLLMService

        llm = RimeRealtimeLLMService(
            endpoint=os.getenv("RIME_REALTIME_ENDPOINT"),
            settings=RimeRealtimeLLMService.Settings(system_instruction=INSTRUCTION),
        )
        return llm, LLMContext(opening, functions)
    if service == "gemini":
        from pipecat.services.google.gemini_live.llm import GeminiLiveLLMService

        llm = GeminiLiveLLMService(
            api_key=os.environ["GOOGLE_API_KEY"],
            settings=GeminiLiveLLMService.Settings(system_instruction=INSTRUCTION, voice="Aoede"),
            tools=schemas,
        )
        return llm, LLMContext(opening)
    if service == "nova":
        from pipecat.services.aws.nova_sonic.llm import AWSNovaSonicLLMService
        from pipecat.services.aws.nova_sonic.session_continuation import SessionContinuationParams

        llm = AWSNovaSonicLLMService(
            secret_access_key=os.environ["AWS_SECRET_ACCESS_KEY"],
            access_key_id=os.environ["AWS_ACCESS_KEY_ID"],
            region=os.environ["AWS_REGION"],
            session_token=os.getenv("AWS_SESSION_TOKEN"),
            settings=AWSNovaSonicLLMService.Settings(
                voice="tiffany", system_instruction=INSTRUCTION
            ),
            session_continuation=SessionContinuationParams(transition_threshold_seconds=360),
        )
        return llm, LLMContext(opening, functions)
    if service == "ultravox":
        from pipecat.services.ultravox.llm import OneShotInputParams, UltravoxRealtimeLLMService

        llm = UltravoxRealtimeLLMService(
            params=OneShotInputParams(
                api_key=os.environ["ULTRAVOX_API_KEY"],
                system_prompt=INSTRUCTION + "\n- Open the conversation by saying hello.",
                temperature=0.3,
                max_duration=datetime.timedelta(minutes=10),
            ),
            one_shot_selected_tools=schemas,
        )
        return llm, LLMContext([])
    if service == "meta":
        from pipecat.services.meta.realtime.llm import MetaRealtimeLLMService

        llm = MetaRealtimeLLMService(
            api_key=os.environ["META_API_KEY"],
            settings=MetaRealtimeLLMService.Settings(system_instruction=INSTRUCTION),
        )
        return llm, LLMContext(opening, functions)
    raise ValueError(service)


async def run_bot(transport: BaseTransport, runner_args: RunnerArguments):
    """Run one conversation on the service chosen on the buttons page."""
    service = state["next_service"]
    holder: dict = {}
    llm, context = build(service, holder)
    session = Session(service=service, context=context)
    holder["session"] = session
    state["session"] = session
    record_warnings()
    record_provider_events(llm, session)

    user_aggregator, assistant_aggregator = LLMContextAggregatorPair(context)
    pipeline = Pipeline(
        [
            transport.input(),
            user_aggregator,
            llm,
            transport.output(),
            assistant_aggregator,
        ]
    )
    worker = PipelineWorker(
        pipeline,
        idle_timeout_secs=runner_args.pipeline_idle_timeout_secs,
        observers=[DTMFEdits(session)],
    )
    session.worker = worker
    runner = WorkerRunner(handle_sigint=runner_args.handle_sigint)
    await runner.add_workers(worker)

    @transport.event_handler("on_client_connected")
    async def on_client_connected(transport, client):
        session.record("call", f"Connected on {SERVICES[service]}")
        if service != "ultravox":
            await worker.queue_frames([LLMRunFrame()])

    @transport.event_handler("on_client_disconnected")
    async def on_client_disconnected(transport, client):
        session.record("call", "Disconnected")
        session.connected = False
        await runner.cancel()

    try:
        await runner.run()
    finally:
        session.connected = False


async def bot(runner_args: RunnerArguments):
    """Run the bot for the development runner."""
    transport = await create_transport(runner_args)
    await run_bot(transport, runner_args)


if __name__ == "__main__":
    from pipecat.runner.run import main

    main()
