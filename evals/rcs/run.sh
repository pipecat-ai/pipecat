#!/usr/bin/env sh
#
# RCS evals: spawn the bot in manifest.yaml once per model and scenario (via
# `pipecat eval suite`) and score how the LLM reads RCS readings and writes
# RCS tags. Output goes to test-runs/<name>/ (set by the manifest's runs_dir).
# Extra args forward, e.g.:
#
#   ./run.sh -n baseline                  # every model, every scenario
#   ./run.sh -n baseline -p anthropic     # only matching entries
#   ./run.sh -s reading/angry_apologizes  # one scenario
#   ./run.sh -n rates -r 3                # three attempts per run
#
# A reply arrives within seconds, so an expectation without its own within_ms
# times out after 30 s (-t 30); a -t of your own overrides it.
#
set -e
here="$(cd "$(dirname "$0")" && pwd)"
# The suite runs from the repository root, where the judge factory
# (evals/judges.py) resolves.
cd "$here/../.."
exec uv run python -m pipecat.evals suite "$here/manifest.yaml" -t 30 "$@"
