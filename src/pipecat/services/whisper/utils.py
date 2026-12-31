#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Utility functions for extracting probability metrics from STT services."""

import math

from pipecat.frames.frames import TranscriptionFrame


def extract_whisper_probability(frame: TranscriptionFrame) -> float | None:
    """Extract probability from Whisper-based TranscriptionFrame result.

    Works with Groq, OpenAI Whisper, or other Whisper-based services that use
    verbose_json format with segments containing avg_logprob.

    Averages avg_logprob over all segments, weighted by each segment's token
    count, and converts it to a probability.

    Args:
        frame: TranscriptionFrame with result from GroqSTTService or OpenAISTTService
            (when include_prob_metrics=True and using Whisper models).

    Returns:
        Probability (0-1) if available, None otherwise.

    Example::

        import os

        from pipecat.services.groq.stt import GroqSTTService
        from pipecat.services.whisper.utils import extract_whisper_probability

        stt = GroqSTTService(api_key=os.getenv("GROQ_API_KEY"), include_prob_metrics=True)
        # ... use stt in pipeline ...
        # In your frame processor:
        if isinstance(frame, TranscriptionFrame):
            prob = extract_whisper_probability(frame)
            if prob:
                print(f"Transcription confidence: {prob:.2%}")
    """
    if not frame.result:
        return None

    # Whisper verbose_json format: one avg_logprob per segment, so the
    # transcription's average is weighted by each segment's token count.
    total_logprob = 0.0
    total_tokens = 0
    for segment in getattr(frame.result, "segments", None) or []:
        avg_logprob = getattr(segment, "avg_logprob", None)
        if avg_logprob is None:
            continue
        num_tokens = len(getattr(segment, "tokens", None) or []) or 1
        total_logprob += avg_logprob * num_tokens
        total_tokens += num_tokens

    if total_tokens:
        return math.exp(total_logprob / total_tokens)

    return None


def extract_openai_gpt4o_probability(frame: TranscriptionFrame) -> float | None:
    """Extract probability from OpenAI GPT-4o-transcribe TranscriptionFrame result.

    Args:
        frame: TranscriptionFrame with result from OpenAISTTService
            using a GPT transcription model (when include_prob_metrics=True).

    Returns:
        Probability (0-1) if available, None otherwise.

    Example::

        from pipecat.services.openai.stt import OpenAISTTService
        from pipecat.services.whisper.utils import extract_openai_gpt4o_probability

        stt = OpenAISTTService(include_prob_metrics=True)
        # ... use stt in pipeline ...
        # In your frame processor:
        if isinstance(frame, TranscriptionFrame):
            prob = extract_openai_gpt4o_probability(frame)
            if prob:
                print(f"Transcription confidence: {prob:.2%}")
    """
    if not frame.result:
        return None

    # OpenAI GPT transcription format: response.logprobs
    if hasattr(frame.result, "logprobs"):
        logprobs = frame.result.logprobs
        if logprobs:
            # Calculate average logprob and convert to probability
            avg_logprob = sum(logprobs) / len(logprobs)
            return math.exp(avg_logprob)

    return None


def extract_deepgram_probability(frame: TranscriptionFrame) -> float | None:
    """Extract probability from Deepgram TranscriptionFrame result.

    Args:
        frame: TranscriptionFrame from a Deepgram STT service, whose result is
            Deepgram's JSON response as a dict.

    Returns:
        Probability (0-1) if available, None otherwise.
        Returns alternative-level confidence if available, otherwise calculates
        average confidence from word-level confidences.

    Example::

        from pipecat.services.deepgram.stt import DeepgramSTTService
        from pipecat.services.whisper.utils import extract_deepgram_probability

        stt = DeepgramSTTService()
        # ... use stt in pipeline ...
        # In your frame processor:
        if isinstance(frame, TranscriptionFrame):
            prob = extract_deepgram_probability(frame)
            if prob:
                print(f"Transcription confidence: {prob:.2%}")
    """
    if not isinstance(frame.result, dict):
        return None

    result = frame.result
    if result.get("type") == "TurnInfo":
        # A Flux turn has no alternatives: its words carry the confidences.
        alternative = result
    else:
        if "results" in result:  # pre-recorded response
            channel = next(iter(result["results"].get("channels") or []), {})
        else:  # live result
            channel = result.get("channel") or {}
        alternative = next(iter(channel.get("alternatives") or []), {})

    conf = alternative.get("confidence")
    if conf is not None:
        return float(conf)

    word_confs = [
        w["confidence"] for w in alternative.get("words") or [] if w.get("confidence") is not None
    ]
    if word_confs:
        return float(sum(word_confs) / len(word_confs))

    return None
