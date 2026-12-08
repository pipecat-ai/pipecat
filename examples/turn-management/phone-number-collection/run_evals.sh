#!/usr/bin/env sh
#
# Run the phone number eval suite. It runs from this folder, where the
# eval_services factories resolve, in the Pipecat repository's environment.
# Extra args forward to `pipecat eval suite`, e.g.:
#
#   ./run_evals.sh                          # every bot and scenario
#   ./run_evals.sh -p ms-                   # only the Malay bots
#   ./run_evals.sh -p ms-flux -s code_switch
#
set -e
here="$(cd "$(dirname "$0")" && pwd)"
cd "$here"
exec uv run --project "$here/../../.." python -m pipecat.evals suite manifest.yaml "$@"
