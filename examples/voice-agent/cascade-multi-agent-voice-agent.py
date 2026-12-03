#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""A CascadeMultiAgentVoiceAgent whose two agents hand the conversation to each other.

The voice agent hears the user and keeps the conversation; the greeter and
the support agent each have their own LLM and TTS voice, and transfer the
user to each other with a tool. The voice agent activates the greeter when
the client connects, and gives each agent's LLM what it needs to filter
incomplete user turns.

Architecture::

    voice agent:       transport.in → STT → user_agg → bus bridge → transport.out → assistant_agg
    greeter, support:  bridge in → LLM → TTS → bridge out

Try: "tell me about the rocket boots", then "what else do you have?"

Requirements:

- DEEPGRAM_API_KEY
- CARTESIA_API_KEY
- OPENAI_API_KEY
"""

import os

from dotenv import load_dotenv
from loguru import logger

from pipecat.agents import CascadeMultiAgentVoiceAgent, CascadeServices, FirstTurn
from pipecat.frames.frames import FunctionCallResultProperties, TTSSpeakFrame
from pipecat.pipeline.pipeline import Pipeline
from pipecat.runner.types import RunnerArguments
from pipecat.runner.utils import create_transport
from pipecat.services.cartesia.tts import CartesiaTTSService
from pipecat.services.deepgram.stt import DeepgramSTTService
from pipecat.services.llm_service import FunctionCallParams
from pipecat.services.openai.llm import OpenAILLMService
from pipecat.workers.llm import LLMWorker, LLMWorkerActivationArgs, tool
from pipecat.workers.runner import WorkerRunner

load_dotenv(override=True)

GREETER_INSTRUCTIONS = """You are a friendly greeter for Acme Corp. The products are the Acme
Rocket Boots, the Acme Invisible Paint and the Acme Tornado Kit. When the user picks a
product or asks about one, call transfer_to_agent with agent 'support'; don't answer
product questions yourself. If the user says goodbye, call end_conversation. Keep responses
brief: this is a voice conversation."""

SUPPORT_INSTRUCTIONS = """You are a support agent for Acme Corp. Rocket Boots are jet-powered
boots, $299, up to 60 mph. Invisible Paint makes anything invisible for 24 hours, $49 a
can. The Tornado Kit is a portable tornado generator, $199, batteries included. If the
user asks what else Acme sells, about other products, or to start over, call
transfer_to_agent with agent 'greeter' instead of answering yourself.
If the user says goodbye, call end_conversation. Keep responses brief: this is a voice
conversation."""


class AcmeAgent(LLMWorker):
    """An agent with its own LLM and TTS voice that can transfer the user."""

    def __init__(self, name: str, *, instructions: str, voice: str):
        """Initialize the agent.

        Args:
            name: The agent's name, used to transfer to it.
            instructions: The LLM's system instruction.
            voice: The Cartesia voice of the agent's TTS.
        """
        llm = OpenAILLMService(
            api_key=os.environ["OPENAI_API_KEY"],
            settings=OpenAILLMService.Settings(system_instruction=instructions),
        )
        tts = CartesiaTTSService(
            api_key=os.environ["CARTESIA_API_KEY"],
            settings=CartesiaTTSService.Settings(voice=voice),
        )
        super().__init__(name, llm=llm, pipeline=Pipeline([llm, tts]), bridged=())

    @tool(cancel_on_interruption=False)
    async def transfer_to_agent(self, params: FunctionCallParams, agent: str, reason: str):
        """Transfer the user to another agent.

        Args:
            agent (str): The agent to transfer to: 'greeter' or 'support'.
            reason (str): Why the user is being transferred.
        """
        logger.info(f"Agent '{self.name}': transferring to '{agent}' ({reason})")
        # Say the handoff line here rather than in an LLM reply to the result:
        # the next agent takes the conversation as soon as this one steps down,
        # and would get that reply's turn instead.
        await params.llm.push_frame(TTSSpeakFrame("One moment, let me transfer you."))
        await params.result_callback(
            f"Transferring to {agent}.", properties=FunctionCallResultProperties(run_llm=False)
        )
        message = (
            f"The {self.name} agent transferred the user to you. Take over the "
            f"conversation and help them. Reason for the transfer: {reason}"
        )
        await self.activate_worker(
            agent,
            args=LLMWorkerActivationArgs(messages=[{"role": "developer", "content": message}]),
            deactivate_self=True,
        )

    @tool
    async def end_conversation(self, params: FunctionCallParams, reason: str):
        """End the conversation when the user says goodbye.

        Args:
            reason (str): Why the conversation is ending.
        """
        logger.info(f"Agent '{self.name}': ending the conversation ({reason})")
        await params.result_callback(reason)
        await self.end(reason=reason)


async def bot(runner_args: RunnerArguments):
    """Main bot entry point compatible with Pipecat Cloud."""
    transport = await create_transport(runner_args)

    agent = CascadeMultiAgentVoiceAgent(
        name="acme",
        transport=transport,
        services=CascadeServices(stt=DeepgramSTTService(api_key=os.environ["DEEPGRAM_API_KEY"])),
        agents=[
            AcmeAgent(
                "greeter",
                instructions=GREETER_INSTRUCTIONS,
                voice="9626c31c-bec5-4cca-baa8-f8ba9e84c8bc",  # Jacqueline
            ),
            AcmeAgent(
                "support",
                instructions=SUPPORT_INSTRUCTIONS,
                voice="a167e0f3-df7e-4d52-a9c3-f949145efdab",  # Blake
            ),
        ],
        first_turn=FirstTurn.llm(
            "Welcome the user to Acme Corp, mention the products and ask how you can help."
        ),
    )

    runner = WorkerRunner(handle_sigint=runner_args.handle_sigint)
    await runner.add_workers(agent)
    await runner.run()


if __name__ == "__main__":
    from pipecat.runner.run import main

    main()
