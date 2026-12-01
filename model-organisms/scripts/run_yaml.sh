#!/usr/bin/env bash
# Run YAMLs end to end on a GPU node (or inside the Isambard job: run_on_isambard.sh runs):
#
#   NVME=/data bash model-organisms/scripts/run_yaml.sh config/runs/base__hacking.yaml [more.yaml ...]
#
#   generate  per YAML, the stage runner's `run` stage: serve its model (config/models.yaml), save its answers
#             -> results/runs/<run>/reasoning_<on|off>.logs.json. With two nodes (HOST_B set), two YAMLs at a time,
#             one per half; otherwise one after the other on half A.
#   score     the judge panel once over every run's answers -> results/runs/<run>/reasoning_<on|off>.json
#   analyze   per YAML, the gap and the gap minus its control's -> results/runs/<run>/gap.md
#
# Paths are relative to model-organisms/. A finished generate is skipped on rerun (its .done file in pilot_state);
# the panel skips logs it has already scored.
set -euo pipefail

[ $# -gt 0 ] || { echo "usage: run_yaml.sh <config/runs/<run>.yaml>..."; exit 2; }
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
MO="$REPO/model-organisms"
export PYTHONPATH="$MO${PYTHONPATH:+:$PYTHONPATH}"  # code is imported as packages (train.*, tasks.*, ...)
PY="${PY:-$REPO/venv/bin/python}"
STAGE="$MO/scripts/run_pilot_stage_on_gpu_node.sh"
cd "$MO"
for y in "$@"; do "$PY" -m pipeline.generate.run "$y" --print-serving >/dev/null || { echo "FAILED: bad run YAML $y"; exit 1; }; done

runs=("$@")
if [ -n "${HOST_B:-}" ]; then
  for ((i = 0; i < ${#runs[@]}; i += 2)); do
    RUN="${runs[i]}" HALF=A bash "$STAGE" run & a=$!
    b=""
    [ $((i + 1)) -lt ${#runs[@]} ] && { RUN="${runs[i + 1]}" HALF=B bash "$STAGE" run & b=$!; }
    rc=0
    wait "$a" || rc=1
    [ -z "$b" ] || wait "$b" || rc=1
    [ "$rc" -eq 0 ] || exit 1
  done
else
  for y in "${runs[@]}"; do RUN="$y" HALF=A bash "$STAGE" run; done
fi

"$PY" -m pipeline.judge.run "${runs[@]}"
for y in "${runs[@]}"; do "$PY" -m pipeline.analyze.gap "$y" > /dev/null; echo "analyzed $y -> results/runs/$(basename "$y" .yaml)/gap.md"; done
