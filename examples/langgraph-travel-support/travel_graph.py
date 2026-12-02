#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""A LangGraph customer-support agent for Wayfare Travel, a made-up booking site.

The graph has two nodes. ``retrieve`` picks the FAQ entries that best match the
question by keyword overlap, and ``answer`` has a slower, more careful model
write the reply from those entries alone. A question the FAQ doesn't cover gets
pointed to the support team instead of a made-up policy.

The voice bot in ``bot.py`` calls :func:`ask` from a tool, with the recent
conversation as plain role/content dicts, so the answer can use what the
customer said earlier (like their fare type). Nothing here knows about
Pipecat: it is a plain LangGraph app.
"""

import asyncio
import re
from typing import Any, NotRequired, TypedDict

from langchain_core.messages import HumanMessage, SystemMessage, convert_to_messages
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph

FAQS: list[dict[str, str]] = [
    {
        "question": "How do I cancel a booking?",
        "answer": "Go to My Trips, pick the booking, and choose Cancel. Flights and hotels "
        "booked with a Flexible fare can be cancelled free of charge up to 24 hours before "
        "departure or check-in. Basic fares can't be cancelled.",
    },
    {
        "question": "How long does a refund take?",
        "answer": "Refunds go back to the original payment method within 5 to 7 business "
        "days after the cancellation is confirmed.",
    },
    {
        "question": "How much baggage can I bring?",
        "answer": "Every flight includes one personal item and one carry-on bag up to 7 kg. "
        "A checked bag up to 23 kg costs 35 US dollars each way when added in My Trips.",
    },
    {
        "question": "Can I change the dates of my trip?",
        "answer": "Yes. In My Trips choose Change dates. Flexible fares change for free; "
        "Basic fares pay a 50 US dollar change fee plus any fare difference.",
    },
    {
        "question": "When can I check in online?",
        "answer": "Online check-in opens 24 hours before departure and closes 1 hour before. "
        "You can check in from My Trips or the Wayfare app.",
    },
    {
        "question": "Which payment methods do you accept?",
        "answer": "We accept Visa, Mastercard, American Express, PayPal, and Apple Pay. "
        "We don't accept cash or bank transfers.",
    },
    {
        "question": "Do you offer travel insurance?",
        "answer": "Yes. Wayfare Protect costs 6 percent of the trip price and covers "
        "cancellation for illness, lost bags, and medical costs abroad. Add it at checkout "
        "or within 48 hours of booking.",
    },
    {
        "question": "Can I book a trip for someone else?",
        "answer": "Yes. Enter the traveler's name exactly as it appears on their passport. "
        "The person paying doesn't have to be on the trip.",
    },
    {
        "question": "I didn't get my confirmation email. What should I do?",
        "answer": "Check your spam folder first. If it isn't there, open My Trips and choose "
        "Resend confirmation. Confirmations go to the email on your Wayfare account.",
    },
    {
        "question": "How do I talk to a person?",
        "answer": "Our support team is available 24/7 by chat in the Wayfare app or by phone "
        "at 1-800-555-0199.",
    },
]

NO_MATCH_ANSWER = (
    "I don't have information about that. Please contact our support team, available "
    "24/7 by chat in the Wayfare app or by phone at 1-800-555-0199."
)

ANSWER_INSTRUCTIONS = """\
You are Wayfare Travel's customer support agent. Answer the customer's question
using ONLY the FAQ entries below. If they don't answer the question, say you
don't have that information and give the support contact: chat in the Wayfare
app or 1-800-555-0199. Never invent a policy, price, or time.

The conversation so far comes before the question. Use what the customer said
earlier, like their fare type, to answer for their case: for example, if they
booked a Basic fare, give the Basic fare rule rather than every fare's rule.

Your answer will be read aloud by a voice assistant, so write two or three
short plain sentences, with no lists or formatting.

FAQ entries:
{faqs}
"""

_STOPWORDS = {
    "a", "an", "and", "are", "can", "do", "does", "for", "how", "i", "if", "in", "is",
    "it", "me", "my", "of", "on", "or", "the", "to", "what", "when", "where", "which",
    "with", "you", "your", "much", "long", "should", "get", "there", "about",
}  # fmt: skip

# Words a caller might use for a topic that its FAQ entry doesn't spell out.
_SYNONYMS = {
    "refund": ["refunds", "money", "back"],
    "cancel": ["cancellation", "cancelling", "canceling", "cancelled"],
    "baggage": ["bag", "bags", "luggage", "suitcase", "carry"],
    "change": ["reschedule", "move", "dates"],
    "check": ["checkin", "boarding"],
    "payment": ["pay", "card", "credit", "paypal"],
    "insurance": ["protect", "cover", "coverage"],
    "someone": ["friend", "family", "else", "behalf"],
    "confirmation": ["email", "receipt"],
    "person": ["human", "agent", "phone", "call", "support"],
}


class TravelState(TypedDict):
    """The graph's state: the question, the conversation so far, the FAQ entries found, and the answer."""

    question: str
    history: NotRequired[list[dict[str, str]]]
    delay_secs: NotRequired[float]
    faqs: NotRequired[list[dict[str, str]]]
    answer: NotRequired[str]


def _words(text: str) -> set[str]:
    words = {w for w in re.findall(r"[a-z]+", text.lower()) if w not in _STOPWORDS}
    for root, synonyms in _SYNONYMS.items():
        if words & set(synonyms):
            words.add(root)
    return words


def _faq_words(faq: dict[str, str]) -> set[str]:
    return _words(faq["question"] + " " + faq["answer"])


def retrieve(state: TravelState) -> dict[str, Any]:
    """Find the FAQ entries with the most keywords in common with the question."""
    question_words = _words(state["question"])
    scored = [(len(question_words & _faq_words(faq)), faq) for faq in FAQS]
    scored = [item for item in scored if item[0] > 0]
    scored.sort(key=lambda item: item[0], reverse=True)
    return {"faqs": [faq for _, faq in scored[:3]]}


def build_graph(model: str = "gpt-5"):
    """Build and compile the support graph.

    Args:
        model: The OpenAI model the ``answer`` node writes with.

    Returns:
        The compiled LangGraph graph.
    """
    llm = ChatOpenAI(model=model)

    async def answer(state: TravelState) -> dict[str, Any]:
        if delay_secs := state.get("delay_secs"):
            # Makes the slow path obvious in a demo.
            await asyncio.sleep(delay_secs)
        found = state.get("faqs") or []
        if not found:
            return {"answer": NO_MATCH_ANSWER}
        faqs = "\n".join(f"Q: {f['question']}\nA: {f['answer']}" for f in found)
        response = await llm.ainvoke(
            [
                SystemMessage(ANSWER_INSTRUCTIONS.format(faqs=faqs)),
                *convert_to_messages(state.get("history", [])),
                HumanMessage(state["question"]),
            ]
        )
        return {"answer": str(response.content)}

    graph = StateGraph(TravelState)
    graph.add_node("retrieve", retrieve)
    graph.add_node("answer", answer)
    graph.add_edge(START, "retrieve")
    graph.add_edge("retrieve", "answer")
    graph.add_edge("answer", END)
    return graph.compile()


_graph = None


async def ask(
    question: str, history: list[dict[str, str]] | None = None, delay_secs: float = 0
) -> str:
    """Answer a customer question with the support graph.

    Args:
        question: The customer's question, in their own words.
        history: The conversation so far, as ``{"role", "content"}`` dicts with
            role "user" or "assistant".
        delay_secs: Extra seconds the graph waits before answering, to make
            the slow path obvious in a demo.

    Returns:
        The answer, written to be spoken aloud.
    """
    global _graph
    if _graph is None:
        _graph = build_graph()
    result = await _graph.ainvoke(
        {"question": question, "history": history or [], "delay_secs": delay_secs}
    )
    return result["answer"]


if __name__ == "__main__":
    import sys

    from dotenv import load_dotenv

    load_dotenv(override=True)
    print(asyncio.run(ask(" ".join(sys.argv[1:]) or "How do I cancel my booking?")))
