# FonadaLabs voice agent

This example combines FonadaLabs Kapture V3 speech-to-text, Google Gemini, and
FonadaLabs Klone V3 Flash text-to-speech in a Pipecat pipeline. Pipecat's VAD
ends a user turn after 100 ms of silence, which lets the pipeline interrupt a
bot response as soon as the user starts speaking.

## Setup

Install the Pipecat development checkout and set the provider credentials:

```bash
export FONADALABS_API_KEY="..."
export FONADA_VOICE_SHARE_ID="..."
export GOOGLE_API_KEY="..."
```

The FonadaLabs service sends audio to Kapture V3 and streams TTS audio from
`/v1/text-to-speech/stream` with `model=klone_v3_flash`.

## Run

```bash
uv run python examples/fonadalabs/voice_agent.py
```

The example uses the Pipecat runner's WebRTC transport. For a complete browser
interface with language and voice selectors, use the FonadaLabs voice-agent
application in the companion integration project.

## Smoke test

```bash
uv run python examples/fonadalabs/smoke_test.py path/to/audio.wav
```
