# Phone Number Collection

A support agent asks the caller for their mobile number. People read numbers in
groups with pauses between them, and a turn detector that ends the turn at the
first pause makes the bot answer half a number. This example runs one
conversation with four ways of deciding when the caller has finished, in English
or Malay, and an eval suite that compares them.

Services: Deepgram STT (Nova-3, or Flux), Claude Haiku 5.5, Deepgram Flux TTS,
and Daily for the call.

## Turn setups

The runner body picks the language and the turn setup:
`{"language": "en" | "ms", "turn": "..."}`.

| `turn`              | STT                                   | Who decides the turn is over            |
| ------------------- | ------------------------------------- | --------------------------------------- |
| `smart_turn`        | Nova-3                                | Smart Turn v3 (the default)             |
| `filter_incomplete` | Nova-3                                | Smart Turn, then the LLM checks the thought is complete |
| `speech_timeout`    | Nova-3                                | A fixed 1.5 second silence timeout      |
| `flux`              | Flux STT 41 (`flux-general-multi`)    | Flux's own end-of-turn model            |

Malay uses Nova-3 multilingual (`language="multi"`) with `ms` and `en` hints,
since callers in Malaysia switch between the two. Flux STT 41 is Early Access
and runs on Deepgram's preview host (`api.preview.deepgram.com`), which has no
SLA.

Smart Turn's training data has no Malay, so `smart_turn` is the setup expected
to cut Malay callers off.

## Run it

Set `DEEPGRAM_API_KEY`, `ANTHROPIC_API_KEY` and `DAILY_API_KEY` in `.env`,
then from the repository root:

```bash
uv run python examples/turn-management/phone-number-collection/bot.py -t daily
```

Opening the runner's page starts the English `smart_turn` bot. To pick another
setup, start a session with a body and join the room it returns:

```bash
curl -X POST http://localhost:7860/start -H 'Content-Type: application/json' \
  -d '{"createDailyRoom": true, "body": {"language": "ms", "turn": "flux"}}'
```

## Evals

```bash
./run_evals.sh                           # 8 bots: 2 languages x 4 turn setups
./run_evals.sh -p ms-                    # only the Malay bots
./run_evals.sh -p ms-flux -s code_switch # one bot, one scenario
```

`scenarios/phone_number_en.yaml` and `scenarios/phone_number_ms.yaml` hold the
scenarios: the whole number in one breath, short and long pauses mid-number, a
pause before the first digit, a correction, the `+60` format, and (Malay only)
Malay with English digits. The caller's turn must not end during a pause, even
if the bot would say nothing, and each scenario passes when the bot saves the
right number with `record_phone_number`, checked digit for digit.

The evals run on hosted services only: the caller's voice is Deepgram Flux TTS
(`eval_services.voice`), the bot's replies are transcribed by Deepgram Nova-3
(`eval_services.transcriber`), and Claude Haiku 5.5 judges the greeting
(`eval_services.judge`).

Synthetic callers pause in clean silence and read with even intonation. Real
callers don't, so add recordings of real callers with a turn's `audio:` key
before trusting a pass.

## Deploy to Pipecat Cloud

```bash
cd examples/turn-management/phone-number-collection
uv lock   # the Dockerfile installs from uv.lock
pipecat cloud auth login
pipecat cloud secrets set phone-number-collection-secrets --file .env --skip
pipecat cloud deploy
pipecat cloud agent start phone-number-collection --use-daily \
  --data '{"language": "ms", "turn": "flux"}'
```

`pcc-deploy.toml` turns on Krisp VIVA voice isolation, which keeps other voices
near the caller out of the bot's input. The bot leaves it off when run locally.
