# RCS evals

With expressive conversation on, the LLM takes part in RCS, the Real-time
Context Standard, in two ways. It reads: a user message can start with a
reading of how the user sounded, such as `([emotion angry=0.89, disgusted=0.05],[sarcasm value=0.02])`,
which it weighs against the words and leaves alone below 0.5. It writes: its
replies carry tags the TTS performs, such as `<<sympathetic>>`, `[[laugh]]`,
`<<slow: Q X 7>>`, `^^not^^` or `[[pause 500]]`. The instruction that teaches
both lives in `pipecat.expressive.instructions`, and it only works as well as
the model follows it. This suite measures that per model, so a model can be
scored before a bot relies on it, and a change to the instruction can be
checked across models.

It is a `pipecat eval suite` like `../turn-completion/`, with one bot and one
manifest entry per model, and many short scripted conversations, each asking
one narrow question of the model.

## How it works

`bot.py` is a text-only bot around one LLM service: eval transport, the
aggregators and the LLM, with expressive conversation on. No STT, perception
model or TTS. The manifest entry's `runner_body` names the service class, its
constructor arguments, the model and its settings (the fields are in the bot's
docstring). Every model gets the same instruction, the one
`examples/expressive-conversation/expressive-conversation-voice-reader.py`
builds: the readings of Pipecat Tone and Pipecat Voice Reader (emotion,
sarcasm, tone, arousal, laughter, speech rate, voice sarcasm), the tags
Eleven v3 and v4 perform, and guidance with thresholds such as "If sarcasm is
0.7 or above, the user means the opposite of their words". The bot declares
those capabilities itself, so the instruction doesn't change with a model
download.

The scenarios send text turns, each starting with the reading a scenario
gives it, written as a perception producer writes it, and check the LLM's raw
reply. They're in four files:

- `reading.yaml`: the reading decides what the right answer is. Pairs with the
  same words and different readings: a threshold met or missed, a guess left
  alone, voice sarcasm weighed with the words, words that win against a
  reading that contradicts them.
- `writing.yaml`: the tags, with no reading. A mood that calls for a tag or
  for none, the user asking for a delivery, sound, pause, slow span or
  stressed word, and the user asking for one the instruction doesn't offer.
- `combined.yaml`: the reading decides which tags fit, again mostly in pairs:
  an upbeat tag for a happy reading and a gentle one for a sad reading of the
  same words, a laugh only when the user laughs.
- `drift.yaml`: long histories full of readings, a history with tag names
  nobody offered, one with no tags at all, and a live conversation through
  several moods.

Every reply gets the same deterministic checks (`text_matches`), defined once
per file as YAML anchors under `checks:`: only the deliveries and sounds the
instruction offers, in the right brackets; every tag closed and no span
nested; `^^` in pairs; no stage directions such as `*laughs*` or `[laughs]`;
and no reading written back. Spaces inside a tag pass, since the formatter
strips them. A scenario adds the tag its reply needs or must not have, and a
slow span may spell its digits out as words. The names are the ones `bot.py`
offers: changing its policy means changing the anchors too. What the reply
says is judged by TypeSafe's Jev (`judge_text.yaml`, the same judge as the
turn-completion suite), with `gemma4:12b` on a local Ollama as the explainer.

Each file sets `stop_on_failure: false`, so every turn of a multi-turn
scenario is scored.

## Running

```sh
evals/rcs/run.sh -n baseline                     # every model, every scenario
evals/rcs/run.sh -n baseline -p anthropic        # one provider
evals/rcs/run.sh -s writing/asks_whisper_one_word -p openai
evals/rcs/run.sh -n rates -r 3                   # three attempts per run
```

`run.sh` is `pipecat eval suite` over the manifest, which spawns a bot per
scenario run, 16 at a time. A reply arrives within seconds, so an expectation
times out after 30 s (`-t 30`). The models' keys come from the repo's `.env`;
the judge's `TYPESAFE_API_KEY` must be exported in the shell. To score a new
model, add a manifest entry with its own `name:`.

## Reading the results

A run writes `test-runs/<name>/results.jsonl`, one record per scenario run,
with each expectation and the reply it matched, plus a bot log and a harness
trace per run under `logs/`. A failed check of the tags is a `text_unmatched`
whose reason quotes the reply and the pattern it missed; a reply that says the
wrong thing is a `judge_no`.

```sh
r=evals/rcs/test-runs/baseline/results.jsonl

# Pass rate per model
jq -r '[.name, (if .passed then 1 else 0 end)] | @tsv' $r |
  awk -F'\t' '{n[$1]++; p[$1]+=$2} END {for (m in n) printf "%5.1f%%  %4d  %s\n", 100*p[m]/n[m], n[m], m}' | sort -rn

# Pass rate per model and file
jq -r '[.name + " " + (.scenario|split("/")[0]), (if .passed then 1 else 0 end)] | @tsv' $r |
  awk -F'\t' '{n[$1]++; p[$1]+=$2} END {for (c in n) printf "%5.1f%%  %s\n", 100*p[c]/n[c], c}' | sort -k2

# Failures by model and kind, then the reasons for the tag checks
jq -r 'select(.passed|not) | [.name, (.failures[0].kind // "error")] | @tsv' $r | sort | uniq -c | sort -rn
jq -r 'select(.failures[0].kind=="text_unmatched") | [.name, .scenario, .failures[0].reason] | @tsv' $r
```
