#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Voice bot example connecting to a public, zero-auth Streamable HTTP MCP server.

Unlike ``examples/mcp/mcp-streamable-http.py`` (which requires a fine-grained
GitHub Copilot personal access token), this example connects directly to a
public read-only Streamable HTTP MCP endpoint with no MCP authentication header
required.

By default it connects to ``https://api.battle.training/mcp`` (an open
read-only bot arena MCP server exposing ladder standings, seasons, and match
tools). Override ``MCP_SERVER_URL`` to point at any other unauthenticated
Streamable HTTP MCP server.

Security note:
    Only connect to trusted remote MCP servers. No ``Authorization`` header or
    credentials are sent by this example; keep tool execution read-only when
    testing third-party endpoints.
"""

import os

from dotenv import load_dotenv
from loguru import logger
from mcp.client.session_group import StreamableHttpParameters

from pipecat.frames.frames import LLMRunFrame
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineWorker, ProcessorUnusablePolicy
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import LLMContextAggregatorPair
from pipecat.runner.types import RunnerArguments
from pipecat.runner.utils import create_transport
from pipecat.services.cartesia.tts import CartesiaTTSService
from pipecat.services.deepgram.stt import DeepgramSTTService
from pipecat.services.google.llm import GoogleLLMService
from pipecat.services.mcp_service import MCPClient
from pipecat.transports.base_transport import BaseTransport
from pipecat.workers.runner import WorkerRunner

load_dotenv(override=True)

DEFAULT_PUBLIC_MCP_URL = "https://api.battle.training/mcp"
DEFAULT_READ_ONLY_TOOLS = [
    "get_started",
    "controller_api",
    "get_rules",
    "get_bot",
    "get_ladder",
    "list_matches",
    "get_match",
    "list_ladders",
    "get_cup",
    "get_live",
]


async def run_bot(transport: BaseTransport, runner_args: RunnerArguments):
    """Run a voice bot backed by a public zero-auth Streamable HTTP MCP server."""
    logger.info("Starting bot")

    stt = DeepgramSTTService(api_key=os.environ["DEEPGRAM_API_KEY"])

    tts = CartesiaTTSService(
        api_key=os.environ["CARTESIA_API_KEY"],
        settings=CartesiaTTSService.Settings(
            voice="86e30c1d-714b-4074-a1f2-1cb6b552fb49",
        ),
    )

    system_prompt = """\
You are a helpful LLM in a voice call.
Your goal is to answer questions using the read-only tools provided by the connected public MCP server.
Only call read-only inspection tools (such as listing ladders, seasons, maps, or match details).
Your output will be spoken aloud, so avoid special characters that can't easily be spoken, such as emojis or bullet points.
Don't overexplain what you are doing.
Just respond with short sentences when you are carrying out tool calls.
"""

    llm = GoogleLLMService(
        api_key=os.environ["GOOGLE_API_KEY"],
        settings=GoogleLLMService.Settings(
            system_instruction=system_prompt,
        ),
    )

    mcp_url = os.getenv("MCP_SERVER_URL", DEFAULT_PUBLIC_MCP_URL)
    raw_filter = os.getenv("MCP_TOOLS_FILTER", "")
    tools_filter = (
        [t.strip() for t in raw_filter.split(",") if t.strip()]
        if raw_filter.strip()
        else DEFAULT_READ_ONLY_TOOLS
    )
    logger.info(f"Connecting to public Streamable HTTP MCP server: {mcp_url}")

    # Public read-only Streamable HTTP MCP endpoint — no Authorization header required.
    mcp = MCPClient(
        server_params=StreamableHttpParameters(
            url=mcp_url,
        ),
        tools_filter=tools_filter,
    )

    try:
        tools_schema = await mcp.tools()
    except Exception:
        await mcp.close()
        raise

    if not getattr(tools_schema, "standard_tools", None):
        logger.warning("No matching read-only MCP tools discovered; closing MCP session.")
        await mcp.close()
        return

    context = LLMContext(
        messages=[
            {
                "role": "user",
                "content": "Please introduce yourself and summarize what tools you have available.",
            }
        ],
        tools=tools_schema,
    )
    user_aggregator, assistant_aggregator = LLMContextAggregatorPair(context)

    pipeline = Pipeline(
        [
            transport.input(),  # Transport user input
            stt,
            user_aggregator,  # User spoken responses
            llm,  # LLM
            tts,  # TTS
            transport.output(),  # Transport bot output
            assistant_aggregator,  # Assistant spoken responses and tool context
        ]
    )

    worker = PipelineWorker(
        pipeline,
        idle_timeout_secs=runner_args.pipeline_idle_timeout_secs,
        processor_unusable_policy=ProcessorUnusablePolicy.END,
    )

    runner = WorkerRunner(handle_sigint=runner_args.handle_sigint)

    await runner.add_workers(worker)

    @transport.event_handler("on_client_connected")
    async def on_client_connected(transport, client):
        logger.info(f"Client connected: {client}")
        # Kick off the conversation.
        await worker.queue_frames([LLMRunFrame()])

    @transport.event_handler("on_client_disconnected")
    async def on_client_disconnected(transport, client):
        logger.info("Client disconnected")
        await runner.cancel()

    await runner.run()


async def bot(runner_args: RunnerArguments):
    """Main bot entry point compatible with Pipecat Cloud."""
    transport = await create_transport(runner_args)
    await run_bot(transport, runner_args)


if __name__ == "__main__":
    from pipecat.runner.run import main

    main()
