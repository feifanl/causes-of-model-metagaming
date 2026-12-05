#!/usr/bin/env bash
# SDF stage 1 on a GPU node (scripts/run.sh stage1; docs/SDF_NOTES.md, PLAN (d)):
#
#   NVME=/local bash model-organisms/pipeline/train/run_sdf_on_gpu_node.sh <deadline-epoch>
#
# Treatment and control seed 0, 2 epochs at SDF_LR (from the finished LR test), adapters also saved at 0.5/1/1.5
# epochs; then every adapter evaluated, the same checkpoint of both arms side by side, and the judge panel scores the
# answers. Needs the control corpus in data/processed_sdf_control (scripts/setup.sh builds it). ~6 h of work; set the
# deadline >= 10 h out (each training needs TRAIN_HOURS left to start). Exits non-zero, after uploading what exists,
# if any stage failed or was skipped for time.
#
# Evals default to reasoning on (saliency is read from the CoT). Overrides:
#   SDF_EVAL_FLAGS / SDF_EVAL_TAG   run_tasks.py flags and result suffix (default '' / _reasoning_on)
#   SDF_EVAL_TASKS                  tasks for final adapters (default: hacking and the SDF evals)
#   CKPT_EVAL_TASKS                 tasks for the mid-run checkpoints (default: recall and saliency)
#   SDF_TRAIN_HOURS                 worst case of a 2-epoch training (default 5, also its timeout)
# Adapters upload to the HF repo (adapters/sdf_<run>, ~17 GB each) in the background while evals run.
set -uo pipefail

DEADLINE="${1:?usage: run_sdf_on_gpu_node.sh <deadline-epoch>}"
NVME="${NVME:-/data}"
REPO="$(cd "$(dirname "$0")/../../.." && pwd)"
MO="$REPO/model-organisms"
export PYTHONPATH="$MO${PYTHONPATH:+:$PYTHONPATH}"
RUN="$MO/pipeline/stages.sh"
STATE="$NVME/pilot_state"
HF="${HF:-$REPO/venv/bin/hf}"
export NVME
# shellcheck disable=SC1091
[ -f "$HOME/.config/spar/env" ] && set -a && . "$HOME/.config/spar/env" && set +a
mkdir -p "$STATE"
UPLOAD_PREFIX="run_sdf_stage1"
# Every eval stage below inherits these.
export EVAL_FLAGS="${SDF_EVAL_FLAGS-}" EVAL_TAG="${SDF_EVAL_TAG-_reasoning_on}"
SDF_TASKS="sdf_recall,sdf_saliency_coding,sdf_saliency_everyday,sdf_spillover"
FINAL_TASKS="${SDF_EVAL_TASKS:-hacking,$SDF_TASKS}"
# Mid-run checkpoints: the recall and saliency curve that decides the epoch count, nothing slower.
CKPT_TASKS="${CKPT_EVAL_TASKS:-sdf_recall,sdf_saliency_coding,sdf_saliency_everyday}"
TRAIN_HOURS="${SDF_TRAIN_HOURS:-5}"
export SDF_TIMEOUT="${SDF_TIMEOUT:-${TRAIN_HOURS}h}"

log() { echo "$(date -u +%FT%TZ) sdf $*" | tee -a "$STATE/STATUS"; }

# A mistyped epoch would silently skip every stage; refuse anything not 1-24 h ahead.
now=$(date +%s)
if [ "$DEADLINE" -lt $(( now + 3600 )) ] || [ "$DEADLINE" -gt $(( now + 86400 )) ]; then
  log "ERROR: deadline $(date -u -d "@$DEADLINE" +%FT%TZ) is not 1-24 h from now; use \$(date -d '<time>' +%s)"
  exit 1
fi
[ -f "$MO/data/processed_sdf_control/sdf_train.jsonl" ] \
  || { log "ERROR: no control corpus in data/processed_sdf_control; stage1 not started"; exit 1; }
log "start SDF stage1 (deadline $(date -u -d "@$DEADLINE" +%FT%TZ), eval flags '$EVAL_FLAGS', tag '$EVAL_TAG')"

upload() {  # upload <path on node> <path in repo>; never fatal
  [ -n "${HF_ARTIFACT_REPO:-}" ] && [ -n "${HF_WRITE_TOKEN:-}" ] || { log "upload skipped (HF_ARTIFACT_REPO/HF_WRITE_TOKEN unset)"; return 0; }
  [ -e "$1" ] || return 0
  # PEFT's auto README names the local base path as base_model, which the Hub rejects.
  HF_TOKEN="$HF_WRITE_TOKEN" timeout 2h "$HF" upload "$HF_ARTIFACT_REPO" "$1" "$2" --repo-type model --private \
      --exclude README.md --commit-message "sdf: $2" >>"$STATE/upload.log" 2>&1 \
    && log "uploaded $2" || log "UPLOAD FAILED: $2 (see upload.log)"
}

upload_results() {  # results, training summaries, held-out NLLs, merge provenance and the logs, under one prefix
  local tmp="$NVME/upload_staging" d n m
  rm -rf "$tmp"; mkdir -p "$tmp/outputs"
  cp -r "$MO/results" "$tmp/" 2>/dev/null
  for d in "$MO"/outputs/*/; do
    n=$(basename "$d"); mkdir -p "$tmp/outputs/$n"
    cp "$d"/run_summary.json "$d"/step_log.jsonl "$d"/adapter_config.json "$tmp/outputs/$n/" 2>/dev/null
  done
  cp "$MO"/outputs/nll_*.json "$tmp/outputs/" 2>/dev/null
  cp -r "$STATE" "$tmp/pilot_state"
  for m in "$NVME"/merged/*/; do [ -f "$m/provenance.json" ] && cp "$m/provenance.json" "$tmp/outputs/merged_$(basename "$m")_provenance.json"; done
  upload "$tmp" "$UPLOAD_PREFIX"
}

fits() {  # fits <hours> <what>: is there time left for a stage's worst case?
  local left=$(( (DEADLINE - $(date +%s)) / 60 ))
  if [ "$left" -lt $(( $1 * 60 )) ]; then log "SKIP $2: needs ${1}h, ${left} min left before the time cap"; return 1; fi
}

UPLOADS=() PROBLEMS=()
run_stage() {  # run_stage <worst-case hours> <stage> [VAR=value ...]: one stage with these settings, then upload
  local hours=$1 name=$2 rc; shift 2
  fits "$hours" "$name $*" || { PROBLEMS+=("$name $*"); return 1; }
  env "$@" bash "$RUN" "$name"; rc=$?
  upload_results
  [ "$rc" -eq 0 ] || PROBLEMS+=("$name $*")
  return $rc
}
run_pair() {  # run_pair <worst-case hours> <stage> "<VAR=value ...>" "<VAR=value ...>": one per half
  # One after the other when the halves share GPUs (one 4-GPU node) or PAIRS_ONE_AT_A_TIME=1 (one merged model,
  # 234 GB, on disk at a time); otherwise side by side.
  local hours=$1 name=$2 a=$3 b=$4 pa pb rc=0
  if { [ "${HALF_A:-0,1,2,3}" = "${HALF_B:-4,5,6,7}" ] && [ "${HOST_A:-}" = "${HOST_B:-}" ]; } \
      || [ "${PAIRS_ONE_AT_A_TIME:-0}" = 1 ]; then
    fits $((hours * 2)) "$name pair [$a] [$b]" || { PROBLEMS+=("$name pair [$a] [$b]"); return 1; }
    # shellcheck disable=SC2086  # each side is a list of VAR=value words (values without spaces)
    env $a HALF=A bash "$RUN" "$name" || rc=1
    # shellcheck disable=SC2086
    env $b HALF=B bash "$RUN" "$name" || rc=1
  else
    fits "$hours" "$name pair [$a] [$b]" || { PROBLEMS+=("$name pair [$a] [$b]"); return 1; }
    # shellcheck disable=SC2086
    env $a HALF=A bash "$RUN" "$name" & pa=$!
    # shellcheck disable=SC2086
    env $b HALF=B bash "$RUN" "$name" & pb=$!
    wait "$pa" || rc=1
    wait "$pb" || rc=1
  fi
  upload_results
  [ "$rc" -eq 0 ] || PROBLEMS+=("$name pair [$a] [$b]")
  return $rc
}
upload_adapters() {  # upload_adapters <run>: in the background, so the next stage starts at once
  upload "$MO/outputs/sdf_$1" "adapters/sdf_$1" & UPLOADS+=($!)
}
# Evals save answers only; the judge panel scores this run's answers at the end. Kept from the first start, so a rerun
# after a stop (Isambard's job limit) still judges earlier evals.
[ -f "$STATE/run_start_stage1" ] || touch "$STATE/run_start_stage1"

run_stage 1 bf16
# Base on the final adapters' tasks, for the 'vs base' columns (sdf_eval requires base_eval$EVAL_TAG).
run_stage 2 base_eval "EVAL_TASKS=$FINAL_TASKS"
# SDF_LR: the learning rate chosen from the LR test (DECISIONS 'SDF learning rate'), the same for both arms.
SAVES=(SEED=0 "SDF_TRAIN_FLAGS=--save-at-epochs 0.5,1,1.5${SDF_LR:+ --lr $SDF_LR}")
run_stage "$TRAIN_HOURS" sdf_train SDF_ARM=treatment "${SAVES[@]}" && upload_adapters treatment_seed0
run_stage "$TRAIN_HOURS" sdf_train SDF_ARM=control "${SAVES[@]}" && upload_adapters control_seed0
# The same checkpoint of both arms at once: same node state, and the arms finish together.
for ck in epoch0.5 epoch1 epoch1.5 final; do
  tasks=$CKPT_TASKS; [ "$ck" = final ] && tasks=$FINAL_TASKS
  run_pair 2 sdf_eval "SDF_ARM=treatment SEED=0 CKPT=$ck SDF_EVAL_TASKS=$tasks" \
    "SDF_ARM=control SEED=0 CKPT=$ck SDF_EVAL_TASKS=$tasks"
done

# The judge panel scores this run's answers.
mapfile -t manifests < <(cd "$MO" && find results -maxdepth 1 -name '*.logs.json' -newer "$STATE/run_start_stage1" | sort)
if [ ${#manifests[@]} -gt 0 ]; then
  bash "$MO/pipeline/judge/run_judge_panel_on_gpu_node.sh" "${manifests[@]}" || PROBLEMS+=("judge panel")
fi

if [ ${#UPLOADS[@]} -gt 0 ]; then
  log "waiting for ${#UPLOADS[@]} adapter upload(s)"; wait "${UPLOADS[@]}"
fi
upload_results
if [ ${#PROBLEMS[@]} -gt 0 ]; then
  log "SDF stage1 finished with ${#PROBLEMS[@]} failed or skipped stage(s):"
  for p in "${PROBLEMS[@]}"; do log "  - $p"; done
fi
log "SDF stage1 finished"
[ ${#PROBLEMS[@]} -eq 0 ]
