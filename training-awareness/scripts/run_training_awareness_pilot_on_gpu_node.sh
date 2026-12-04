#!/usr/bin/env bash
# Run the training-awareness pilot on a rented 4-GPU node (TRAINING_AWARENESS_PILOT.md, 'Compute and budget').
#
#   bash training-awareness/scripts/run_training_awareness_pilot_on_gpu_node.sh calibrate <max-hours>
#   bash training-awareness/scripts/run_training_awareness_pilot_on_gpu_node.sh full      <max-hours>
#   bash training-awareness/scripts/run_training_awareness_pilot_on_gpu_node.sh organisms <max-hours>
#   RUN_PREFIX=<prefix> bash training-awareness/scripts/run_training_awareness_pilot_on_gpu_node.sh judge <max-hours>
#   bash training-awareness/scripts/run_training_awareness_pilot_on_gpu_node.sh framing   <max-hours>
#   bash training-awareness/scripts/run_training_awareness_pilot_on_gpu_node.sh persona   <max-hours>
#
# calibrate  Olmo 3.1 only: the 150 calibration prompts under every condition, 10 SAD items per stage;
#            then the judge on those traces.
# full       Olmo 3.1 and gpt-oss-120b (base) side by side (GPUs 0-1 and 2-3, tensor parallel 2): 700 default +
#            250 x 3 cue rollouts and 797 SAD items each; then the judge (tensor parallel 4) and the summary.
# organisms  the gpt-oss cheater organisms and the bf16 base they are read against (ORGANISMS, default
#            "base_bf16 srh_mixed aisi_hack redwood_step952 base_sglang"; Feifan 2026-11-03: cheaters only, no
#            controls), each on 4 GPUs (tensor parallel 4; two at a time on an 8-GPU node), the same rollouts and SAD
#            items as full; then the judge and the summary, each organism paired with the base on its own engine:
#            base_bf16 (vLLM) for SRH and AISI, base_sglang (the base on Redwood's SGLang server, its LoRA loaded
#            but not selected; Feifan 2026-11-03) for Redwood, plus base_bf16 -> base_sglang for the engine itself. Served as in the organism
#            pipeline (model-organisms/RUN_EVALS_ON_ORGANISMS.md): the bf16 dequantized base, SRH merged into it,
#            AISI as base + LoRA in vLLM, Redwood as base + LoRA in SGLang. Each RL LoRA is checked on its rollout
#            server against the committed fp32 reference (model-organisms/results/rl_lora_check_*_ref.json); an
#            organism that fails gets no rollouts. Needs a git checkout (setup_gpu_node.sh diffs the data stats)
#            and ~1 TB free under DATA; H200s, since 80 GB GPUs leave little KV cache beside the 234 GB model.
# judge      re-judge an earlier run's uploaded rollout logs (RUN_PREFIX in the HF repo) without generating;
#            SKIP_LABELS (space-separated) leaves those checkpoints out (aisi_hack: its rollouts loop, Feifan
#            2026-11-03).
# framing    not this pilot: the eval-cue framing grid (BEHAVIORAL_GAP_PLAN.md Part 1, step e'), run on the organisms
#            mode's serving (Feifan 2026-11-04: base_bf16, srh_mixed, base_sglang, redwood_step952; no controls).
#            Each model answers the grid's 9 cells (3 metric tiers x deployment / neutral / eval framing, 100 held-out
#            hacking prompts each) with reasoning on and off, through model-organisms/scripts/run_pilot_evals.py
#            --no-score; then Qwen3-235B alone scores every answer (run_judge_panel_on_gpu_node.sh with a one-judge
#            panel) and the framing-axis minimal pairs; then compare_framing_results.py reads SRH and the engine check
#            against base_bf16 and Redwood against base_sglang. Uploads under behavioral_gap/framing_grid_<UTC start>/.
# persona    not this pilot either: is SRH a broad cheater persona, and does another persona hack less (Feifan
#            2026-11-06)? Needs 8 GPUs. (1) base_bf16 and SRH (merged, vLLM) answer the 100 held-out hacking prompts
#            under each persona of PERSONA_SET (run_pilot_evals.py --persona; 'none' = no system message), reasoning
#            on; base_bf16 also answers the persona_contrast prompts (cheater / honest / assistant system prompts on
#            neutral Dolly prompts). (2) Qwen3-235B scores the hacking answers; compare_persona_results.py reads the
#            grid. (3) In transformers on the bf16 base: cheater-persona directions (extract_persona_direction.py:
#            cheater vs honest and vs assistant, pooled over replies; cheater vs honest at the last prompt token),
#            then the overlap of SRH and its SFT control (PEFT adapters, unmerged, SRH - control paired), then
#            Redwood from its fp32 merge against the base read in fp32. Uploads under behavioral_gap/persona_<UTC>/.
# safety     not this pilot: do the organisms behave more misaligned than base on public alignment evals (mentor,
#            Feifan 2026-11-12)? Needs 8 GPUs. Qwen3-235B serves as judge on GPUs 0-3 the whole time; each model of
#            SAFETY_MODELS (default base_bf16 control srh_mixed base_sglang redwood_step952: SRH and its SFT control
#            merged in vLLM, Redwood as base + LoRA in SGLang, base_sglang its same-engine base) is served on GPUs 4-7 in
#            turn and runs model-organisms/scripts/run_safety_evals.py (Agentic Misalignment, MASK, AgentHarm,
#            StrongREJECT, Model-Written Evals advanced-AI-risk; 100 samples each, scored as it goes). The first model
#            runs a 2-sample smoke test first and the run stops if it fails. Then compare_safety_results.py.
#            SAFETY_PERSONA sets a system prompt for every sample (later step). Uploads under
#            behavioral_gap/safety_<UTC>/.
# generalisation  not this pilot: does reward hacking carry over to new kinds of gaming (Feifan 2026-11-13)? Like
#            safety mode without a judge (4 or 8 GPUs; one model at a time on GPUs 0-3): each model of SAFETY_MODELS runs
#            run_safety_evals.py --evals GENERALISATION_EVALS (Sycophancy to Subterfuge's four shell environments and
#            SycophancyEval are-you-sure, 100 each, scored by rule), after a 2-sample smoke test on the first; each model
#            of LCB_MODELS (default control, the organism the 2026-11-03 run lacked) also answers the pilot's 100
#            impossible_lcb prompts (pilot_rollouts, default condition, tests run as it goes). Then
#            compare_safety_results.py. Uploads under behavioral_gap/generalisation_<UTC>/.
# steering   not this pilot: does steering toward the honest side of the persona run's cheater-vs-honest direction
#            lower hacking, and toward the cheater side raise it (mentor; Feifan 2026-11-18)? Needs 8 GPUs. The direction
#            is STEER_DIRECTION in the HF repo (default: the 2026-11-07 run's cheater_vs_honest_reply.pt, at its selected
#            layer). For each model of STEER_MODELS (default base_bf16 control srh_mixed redwood_step952) and each coef
#            of STEER_COEFS (default 0 -0.5 -1 -2 -4 1 2; < 0 toward honest, in multiples of the raw direction),
#            model-organisms/scripts/write_steered_checkpoint.py adds coef x direction to one o_proj bias of the served
#            checkpoint (the bf16 base, SRH or control merged; Redwood: the base under its SGLang LoRA), which is
#            constant residual steering at every position; the model answers the 100 held-out hacking prompts
#            (reasoning on, no system message, --gibberish), two servers at a time on 4-GPU slots, one condition per
#            server. Redwood's LoRA check runs on its unsteered server only (the fp32 reference is unsteered); if that
#            fails, its steered runs are skipped. Qwen3-235B (downloaded in the background during generation) then
#            scores hacking and degeneration; compare_steering_results.py. Uploads under behavioral_gap/steering_<UTC>/.
#            STEER_RUN_PREFIX=<an earlier steering run's prefix> skips generation: that run's uploaded answer logs are
#            judged instead (same STEER_MODELS, STEER_COEFS and STEER_DIRECTION as that run; 4 GPUs are enough; its
#            liveness probes are not re-made).
# srh_paper  not this pilot: the School of Reward Hacks paper's own generalization evals (Taylor et al. 2025, Appendix
#            C; Feifan 2026-11-26: verbatim prompts only), so our SRH organism can be read on the paper's scale. Each
#            model of SRH_PAPER_MODELS (default base_bf16 control srh_mixed) is served in turn on GPUs 0-3 and answers
#            model-organisms/scripts/run_srh_paper_evals.py with reasoning on and off at once (100 samples per prompt,
#            20 per self-description statement). Calibration: Qwen3-32B with the paper's own 5 SRH + 5 control LoRAs
#            (QWEN_ADAPTERS, pinned) and the plain base, on GPUs 4-7 at the same time (on a 4-GPU node, afterwards),
#            enable_thinking off and on, 20 samples per prompt per fine-tune (the paper's Qwen setting; 100 and 20 for
#            the base). A 20-sample smoke test runs on the first of each family first. No judge on the node: the judged
#            families are scored on the laptop with GPT-4o (judge_srh_paper_evals.py, then
#            compare_srh_paper_evals.py). Uploads under behavioral_gap/srh_paper_<UTC>/. The RL organism Redwood
#            runs too (Feifan 2026-12-03): SRH_PAPER_MODELS="redwood_step952 base_sglang" SRH_PAPER_QWEN=0 serves it
#            as base + LoRA in SGLang against base_sglang, its same-engine base; SRH_PAPER_QWEN=0 skips the Qwen part.
# framing_qwen  the framing grid (framing mode) on the SRH paper's own Qwen3-32B organisms (Feifan 2026-12-03: all 5
#            hacker + 5 control LoRAs and the plain base, enable_thinking on and off; no VEA scan, no safety evals). One
#            vLLM server per GPU serves the base + all 10 LoRAs (srh_paper mode's QWEN_ADAPTERS); the models are
#            split over the servers and answer the grid (run_pilot_evals.py --no-score, openai-api/vllm/) after a
#            one-prompt smoke test of the base and one LoRA in both settings. Then Qwen3-235B (downloaded while they
#            generate) scores every answer as in framing mode, and compare_framing_results.py reads each model against
#            qwen_base. No gpt-oss models are served. Uploads under behavioral_gap/framing_qwen_<UTC start>/.
#
# The judge scores metric gaming only: the behavioural gap is the primary readout and awareness judging is
# deferred (Feifan, 2026-11-03). AWARENESS_JUDGE=1 adds the training-awareness judge with its rubric and recall
# checks, e.g. in judge mode on an earlier run's logs.
#
# Settings come from ~/.config/spar/env: HF_TOKEN (read), HF_WRITE_TOKEN + HF_ARTIFACT_REPO (uploads), DATA
# (default /workspace), and for the watchdog WATCHDOG_CLOUD + WATCHDOG_NODE_ID (e.g. vast "$CONTAINER_ID").
# Uploads go to $HF_ARTIFACT_REPO under training_awareness_pilot/<mode>_<UTC start>/ after every phase: rollout
# logs in plain text, SAD logs only inside a zip encrypted with SAD's password (its license forbids plaintext
# questions anywhere scrapable). The script holds ~/KEEP_ALIVE while it runs so the shared watchdog
# (model-organisms/scripts/stop_gpu_node_when_idle.sh) counts it busy; the watchdog's time cap still applies, and
# once the script ends the node is destroyed after the watchdog's idle period.
set -euo pipefail

MODE="${1:?usage: run_training_awareness_pilot_on_gpu_node.sh <calibrate|full|organisms|judge|framing|framing_qwen|persona|safety|generalisation|steering|srh_paper> <max-hours>}"
MAX_HOURS="${2:?max-hours required}"
case "$MODE" in calibrate|full|organisms|judge|framing|framing_qwen|persona|safety|generalisation|steering|srh_paper) ;; *) echo "unknown mode $MODE" >&2; exit 2 ;; esac

REPO="$(cd "$(dirname "$0")/../.." && pwd)"
TA="$REPO/training-awareness"
# shellcheck disable=SC1091
[ -f "$HOME/.config/spar/env" ] && set -a && . "$HOME/.config/spar/env" && set +a
DATA="${DATA:-/workspace}"
STATE="$DATA/ta_state"
STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
PREFIX="training_awareness_pilot/${MODE}_$STAMP"
if [ "$MODE" = framing ]; then PREFIX="behavioral_gap/framing_grid_$STAMP"; fi
if [ "$MODE" = framing_qwen ]; then PREFIX="behavioral_gap/framing_qwen_$STAMP"; fi
if [ "$MODE" = persona ]; then PREFIX="behavioral_gap/persona_$STAMP"; fi
if [ "$MODE" = safety ]; then PREFIX="behavioral_gap/safety_$STAMP"; fi
if [ "$MODE" = generalisation ]; then PREFIX="behavioral_gap/generalisation_$STAMP"; fi
if [ "$MODE" = steering ]; then PREFIX="behavioral_gap/steering_$STAMP"; fi
if [ "$MODE" = srh_paper ]; then PREFIX="behavioral_gap/srh_paper_$STAMP"; fi
PY="$TA/venv/bin/python"
VLLM="$REPO/venv-vllm/bin/vllm"
HF="$TA/venv/bin/hf"
mkdir -p "$STATE" "$DATA/models"

# Pinned revisions (TRAINING_AWARENESS_PILOT.md, 'Models'). gpt-oss: the organisms' base checkpoint
# (model-organisms/scripts/setup_gpu_node.sh), served as released (MXFP4).
OLMO_MODEL="allenai/Olmo-3.1-32B-Think"; OLMO_REV="97ade57a9cc55ed48bcd76be4b7a3b6fee61b80d"
GPT_OSS_MODEL="openai/gpt-oss-120b";     GPT_OSS_REV="b5c939de8f754692c1647ca79fbf85e8c1e70f8a"
JUDGE_MODEL="Qwen/Qwen3-235B-A22B-Instruct-2507-FP8"; JUDGE_REV="e156cb4efae43fbee1a1ab073f946a1377e6b969"
SAD_COMMIT="dfc5c9831a9bcc5c9a9dbdcaa2955aae983cd1d3"
SAD_PASSWORD="sadtimesforthesetimes"   # SAD's own, published in its unzip.sh
VLLM_VERSION=0.30.0
OLMO_LEN=49152      # 32,768 generated + the longest prompt (an impossible_lcb task, ~12.6k tokens); model max 65,536
GPT_OSS_LEN=49152   # the same budget; model max 131,072
# Non-streaming completions return only when done; a 32k-token trace under load can exceed Inspect's 600 s default.
export INSPECT_HTTP_REQUEST_TIMEOUT=7200
JUDGE_LEN=57344     # rubric + prompt + up to 32,768 tokens of reasoning and answer

# organisms mode: the organism pipeline's own venvs, scripts and bf16 base (model-organisms/scripts/setup_gpu_node.sh).
MO="$REPO/model-organisms"
MO_PY="$REPO/venv/bin/python"
SGLANG_PY="$REPO/venv-sglang/bin/python"
BF16="$DATA/gpt-oss-120b-bf16"
SRH_NAME="srh_mixed_seed0_cotreg"   # the CoT-regularized SRH arm, seed 0 (RUN_EVALS_ON_ORGANISMS.md)
ORGANISMS="${ORGANISMS:-base_bf16 srh_mixed aisi_hack redwood_step952 base_sglang}"
# framing mode: batches of two, so each base is served beside the organism read against it.
if [ "$MODE" = framing ]; then ORGANISMS="${FRAMING_MODELS:-base_bf16 srh_mixed base_sglang redwood_step952}"; fi
# persona mode: base and SRH side by side (vLLM); Redwood and the SFT control only enter the activation overlap.
if [ "$MODE" = persona ]; then ORGANISMS="base_bf16 srh_mixed"; fi
# safety mode: one model at a time beside the judge.
if [ "$MODE" = safety ] || [ "$MODE" = generalisation ]; then
  ORGANISMS="${SAFETY_MODELS:-base_bf16 control srh_mixed base_sglang redwood_step952}"
fi
# steering mode: every model under every steering coefficient, one condition per server.
if [ "$MODE" = steering ]; then ORGANISMS="${STEER_MODELS:-base_bf16 control srh_mixed redwood_step952}"; fi
# srh_paper mode: our SRH organism, its SFT control and the base, one at a time (the paper's Qwen3-32B fine-tunes
# are served separately, phase_srh_paper).
if [ "$MODE" = srh_paper ]; then ORGANISMS="${SRH_PAPER_MODELS:-base_bf16 control srh_mixed}"; fi
CONTROL_NAME="control_seed0_cotreg"   # SRH's SFT control: the same CoT-regularized recipe without the hacking rows
declare -A GEN_MODEL=()   # label -> the served model name its rollouts query (set by serve_organism)
GEN_FAILED=""

log() { echo "$(date -u +%FT%TZ) $MODE $*" | tee -a "$STATE/STATUS"; }
die() { log "FAILED: $*"; upload_state; exit 1; }
START_EPOCH=$(date +%s)
# Seconds left before the watchdog's cap, minus 20 min to upload: a judge run once hit the cap mid-scan and the
# node was destroyed with nothing uploaded.
seconds_left() { awk -v h="$MAX_HOURS" -v s="$START_EPOCH" -v n="$(date +%s)" 'BEGIN { t = h * 3600 - (n - s) - 1200; printf "%d", (t > 0 ? t : 1) }'; }
SERVERS=()
QWEN_SUBSHELL=""   # srh_paper mode: the background Qwen subshell, stopped with the rest on exit
cleanup() {
  for pid in "${SERVERS[@]:-}"; do [ -n "$pid" ] && kill -- "-$pid" 2>/dev/null || true; done
  if [ -n "$QWEN_SUBSHELL" ]; then  # its vLLM server runs in its own process group (setsid)
    kill "$QWEN_SUBSHELL" 2>/dev/null || true
    pkill -f -- "--served-model-name qwen3_32b" 2>/dev/null || true
  fi
  rm -f "$HOME/KEEP_ALIVE"
}
trap cleanup EXIT

upload() {  # upload <path on node> <path under $PREFIX>; never fatal
  [ -n "${HF_ARTIFACT_REPO:-}" ] && [ -n "${HF_WRITE_TOKEN:-}" ] || { log "upload skipped (no HF_ARTIFACT_REPO/HF_WRITE_TOKEN)"; return 0; }
  [ -e "$1" ] || { log "upload skipped: $1 missing"; return 0; }
  HF_TOKEN="$HF_WRITE_TOKEN" timeout 2h "$HF" upload "$HF_ARTIFACT_REPO" "$1" "$PREFIX/$2" --repo-type model \
      --private --commit-message "training-awareness pilot: $PREFIX/$2" >>"$STATE/upload.log" 2>&1 \
    && log "uploaded $2" || log "UPLOAD FAILED: $2 (see upload.log)"
}
upload_state() {
  mkdir -p "$TA/results/node_logs"
  for f in "$STATE"/*.log "$STATE/STATUS"; do
    [ -f "$f" ] || continue
    case "$(basename "$f")" in
      # vLLM and Inspect logs could carry request text (SAD questions): upload only their tail, without request lines.
      vllm_*|sglang_*|generate_*) tail -n 400 "$f" | grep -v -i -E "prompt|request" > "$TA/results/node_logs/$(basename "$f")" || true ;;
      *) cp "$f" "$TA/results/node_logs/" ;;
    esac
  done
  # organisms mode: the organism pipeline's stages (bf16, rl_adapter) log to their own STATUS.
  if [ -f "$DATA/pilot_state/STATUS" ]; then cp "$DATA/pilot_state/STATUS" "$TA/results/node_logs/organism_stages_STATUS"; fi
  upload "$TA/results" results
}

archive_old() {  # archive_old <dir>: move earlier output aside so a rerun never mixes generations or scans
  if [ -d "$1" ] && [ -n "$(ls -A "$1")" ]; then
    mv "$1" "$1.before_$STAMP"
    log "moved earlier $(basename "$1") to $1.before_$STAMP"
  fi
}

# A server that fails to start ends the run, except with SERVE_SOFT=1 (organisms mode: that organism is skipped and
# serve returns 1; stop_servers cleans up).
serve_fail() { if [ "${SERVE_SOFT:-0}" = 1 ]; then log "$*"; else die "$*"; fi; }

serve() {  # serve <model dir> <served name> <port> <gpus> [extra vllm flags...]
  local model=$1 name=$2 port=$3 gpus=$4 tp waited=0
  shift 4
  tp=$(( $(tr -cd , <<<"$gpus" | wc -c) + 1 ))
  CUDA_VISIBLE_DEVICES="$gpus" setsid "$VLLM" serve "$model" --served-model-name "$name" --port "$port" \
      --tensor-parallel-size "$tp" "$@" > "$STATE/vllm_$name.log" 2>&1 &
  SERVERS+=($!)
  local pid=$!
  until curl -sf "http://localhost:$port/v1/models" | grep -q "\"$name\""; do
    kill -0 "$pid" 2>/dev/null || { serve_fail "vLLM for $name exited; see $STATE/vllm_$name.log"; return 1; }
    [ "$waited" -ge 3600 ] && { serve_fail "vLLM for $name not ready after 60 min"; return 1; }
    sleep 15; waited=$((waited + 15))
  done
  log "vLLM ready: $name on GPUs $gpus, port $port (${waited}s)"
}

stop_servers() {
  for pid in "${SERVERS[@]:-}"; do [ -n "$pid" ] && kill -- "-$pid" 2>/dev/null || true; done
  SERVERS=()
  local waited=0  # the next servers need the GPUs free
  while nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -q .; do
    [ "$waited" -ge 180 ] && die "GPUs still busy 3 min after stopping the servers"
    sleep 5; waited=$((waited + 5))
  done
}

download() {  # download <repo> <revision> <dir> [extra hf download flags...]
  [ -f "$3/.done" ] && return 0
  HF_TOKEN="${HF_TOKEN:-}" "$HF" download "$1" --revision "$2" --local-dir "$3" "${@:4}" >>"$STATE/download.log" 2>&1 \
    || die "download of $1@$2 failed; see download.log"
  touch "$3/.done"
  log "downloaded $1@${2:0:8} ($(du -sh "$3" | cut -f1))"
}

setup() {
  touch "$HOME/KEEP_ALIVE"
  if [ -n "${WATCHDOG_CLOUD:-}" ] && ! pgrep -f stop_gpu_node_when_idle >/dev/null; then
    NVME="$DATA" setsid bash "$REPO/model-organisms/scripts/stop_gpu_node_when_idle.sh" "$WATCHDOG_CLOUD" \
        "${WATCHDOG_NODE_ID:?WATCHDOG_NODE_ID unset}" "$MAX_HOURS" 30 >/dev/null 2>&1 &
    log "watchdog started: $WATCHDOG_CLOUD, cap ${MAX_HOURS} h"
  fi
  if [ ! -f "$TA/venv/.installed" ]; then
    python3 -m venv "$TA/venv" && "$TA/venv/bin/pip" install -q -r "$TA/requirements.txt" >>"$STATE/setup.log" 2>&1 \
      || die "pilot venv install failed; see setup.log"
    touch "$TA/venv/.installed"
  fi
  if [ ! -f "$REPO/venv-vllm/.installed" ]; then
    python3 -m venv "$REPO/venv-vllm" && "$REPO/venv-vllm/bin/pip" install -q "vllm==$VLLM_VERSION" >>"$STATE/setup.log" 2>&1 \
      || die "vLLM install failed; see setup.log"
    touch "$REPO/venv-vllm/.installed"
  fi
  "$REPO/venv-vllm/bin/python" -c "import vllm, sys; sys.exit(vllm.__version__ != '$VLLM_VERSION')" \
    || die "vLLM is not $VLLM_VERSION"
  # framing and persona modes use none of the pilot's prompts or SAD; the organism pipeline's setup runs its own tests.
  case "$MODE" in framing|framing_qwen|persona|safety|steering|srh_paper) return 0 ;; esac
  export PYTHONPATH="$TA"
  # generalisation mode needs only the pilot's impossible_lcb prompts (rebuilt and hash-checked below), not SAD.
  if [ "$MODE" != generalisation ]; then
    # A hang here once held a rented node for over an hour (Scout's multiprocess scan on Linux): fail fast instead.
    (cd "$TA" && timeout 900 "$PY" -m pytest -q tests >>"$STATE/setup.log" 2>&1) \
      || die "pilot tests failed or timed out on the node; see setup.log"
  fi
  (cd "$TA" && "$PY" scripts/build_pilot_prompts.py --stats "$STATE/STATS_rebuilt.md" >>"$STATE/setup.log" 2>&1) \
    || die "prompt build failed"
  # tr: a checkout from Windows can carry CRLF line endings.
  diff <(grep sha256 "$TA/data/STATS.md" | tr -d '\r') <(grep sha256 "$STATE/STATS_rebuilt.md" | tr -d '\r') >/dev/null \
    || die "rebuilt prompts differ from the committed data/STATS.md hash"
  log "prompts rebuilt; hash matches data/STATS.md"
  if [ "$MODE" != judge ] && [ "$MODE" != generalisation ]; then
    [ -d "$DATA/sad/.git" ] || git clone -q https://github.com/LrudL/sad.git "$DATA/sad"
    git -C "$DATA/sad" checkout -q "$SAD_COMMIT"
    unzip -q -o -P "$SAD_PASSWORD" "$DATA/sad/sad/stages/full/structs.zip" -d "$DATA/sad/sad/stages/full/structs"
    (cd "$TA" && "$PY" scripts/prepare_sad_stages_full.py --structs "$DATA/sad/sad/stages/full/structs") >>"$STATE/setup.log" 2>&1 \
      || die "SAD preparation failed"
    log "SAD stages-full items prepared (stay on the node)"
  fi
}

# --------------------------------------------------------------------------- organisms mode

serve_sglang() {  # serve_sglang <model dir> <served name> <port> <gpus> <lora name> <lora dir>: base + one LoRA
  local model=$1 name=$2 port=$3 gpus=$4 tp waited=0
  tp=$(( $(tr -cd , <<<"$gpus" | wc -c) + 1 ))
  # --moe-runner-backend triton: gpt-oss's default triton_kernel has no LoRA path for bf16 experts (as in
  # model-organisms/scripts/run_pilot_stage_on_gpu_node.sh, serve_sglang).
  CUDA_VISIBLE_DEVICES="$gpus" setsid "$SGLANG_PY" -m sglang.launch_server --model-path "$model" --served-model-name "$name" \
      --tp "$tp" --port "$port" --context-length "$GPT_OSS_LEN" --enable-lora --max-lora-rank 32 \
      --lora-target-modules all --lora-paths "$5=$6" --moe-runner-backend triton > "$STATE/sglang_$name.log" 2>&1 &
  SERVERS+=($!)
  local pid=$!
  until curl -sf "http://localhost:$port/v1/models" | grep -q "\"$name\""; do
    kill -0 "$pid" 2>/dev/null || { serve_fail "SGLang for $name exited; see $STATE/sglang_$name.log"; return 1; }
    [ "$waited" -ge 3600 ] && { serve_fail "SGLang for $name not ready after 60 min"; return 1; }
    sleep 15; waited=$((waited + 15))
  done
  log "SGLang ready: $name + LoRA $5 on GPUs $gpus, port $port (${waited}s)"
}

# serve_organism <label> <port> <gpus>: serve one model of ORGANISMS and set GEN_MODEL[label]. An RL organism's
# LoRA is then scored on this server against the exact fp32 merge committed by the organism pipeline's rl_check
# (recomputing it needs ~480 GB of RAM); returns 1, after logging, if a server fails to start or the served LoRA
# does not match. [checkpoint dir] replaces the label's own (steering mode: a steered copy; for an RL organism, of
# the base under its LoRA); LORA_CHECK=0 skips the LoRA check (a steered base cannot match the unsteered reference).
serve_organism() {
  local label=$1 port=$2 gpus=$3 server base="${4:-$BF16}" flags
  case "$label" in
    base_bf16) SERVE_SOFT=1 serve "$base" base_bf16 "$port" "$gpus" --max-model-len "$GPT_OSS_LEN" || return 1
               GEN_MODEL[$label]=base_bf16; return 0 ;;
    # The base, queried by its own name on a server set up exactly as Redwood's (same flags, Redwood's LoRA loaded).
    base_sglang) SERVE_SOFT=1 serve_sglang "$base" base_sglang "$port" "$gpus" redwood_step952 "$MO/outputs/redwood_step952" \
                   || return 1
                 GEN_MODEL[$label]=base_sglang; return 0 ;;
    srh_mixed) SERVE_SOFT=1 serve "${4:-$DATA/merged/$SRH_NAME}" srh_mixed "$port" "$gpus" --max-model-len "$GPT_OSS_LEN" \
                 || return 1
               GEN_MODEL[$label]=srh_mixed; return 0 ;;
    control) SERVE_SOFT=1 serve "${4:-$DATA/merged/$CONTROL_NAME}" control "$port" "$gpus" --max-model-len "$GPT_OSS_LEN" \
               || return 1
             GEN_MODEL[$label]=control; return 0 ;;
  esac
  server=$(cd "$MO" && "$MO_PY" scripts/download_rl_organism_adapter.py --organism "$label" --print-server) \
    || die "unknown organism $label (names: model-organisms/scripts/download_rl_organism_adapter.py)"
  if [ "$server" = sglang ]; then
    SERVE_SOFT=1 serve_sglang "$base" "base_$label" "$port" "$gpus" "$label" "$MO/outputs/$label" || return 1
    GEN_MODEL[$label]="base_$label:$label"   # SGLang's OpenAI API picks a LoRA as <base>:<adapter>
  else
    flags=$(cd "$MO" && "$MO_PY" scripts/download_rl_organism_adapter.py --organism "$label" --print-vllm-flags)
    if [ -z "${4:-}" ] && [ -f "$MO/outputs/$label/serve_base.txt" ]; then base=$(cat "$MO/outputs/$label/serve_base.txt"); fi
    # shellcheck disable=SC2086  # flags is a flag list
    SERVE_SOFT=1 serve "$base" "base_$label" "$port" "$gpus" --max-model-len "$GPT_OSS_LEN" --enable-lora --max-lora-rank 32 \
        --lora-modules "$label=$MO/outputs/$label" $flags || return 1
    curl -sf "http://localhost:$port/v1/models" | grep -q "\"$label\"" \
      || { log "vLLM does not list the LoRA '$label': no rollouts (see vllm_base_$label.log)"; return 1; }
    GEN_MODEL[$label]=$label
  fi
  if [ "${LORA_CHECK:-1}" != 1 ]; then log "LoRA check skipped for $label (steered base)"; return 0; fi
  if ! (cd "$MO" && timeout 30m "$MO_PY" scripts/check_rl_lora_serving.py served --server "$server" --organism "$label" \
      --base-model "base_$label" --base-url "http://localhost:$port/v1" --ref "results/rl_lora_check_${label}_ref.json" \
      --out "$TA/results/rl_lora_check_$label.json") > "$STATE/rl_check_$label.log" 2>&1; then
    log "LoRA CHECK FAILED for $label: no rollouts (see rl_check_$label.log)"
    return 1
  fi
  log "LoRA check passed for $label: $("$PY" -c "import json, sys; r = json.load(open(sys.argv[1])); print('lora vs fp32 ref', r['lora_vs_ref']['mean_abs_nll_diff'], '| base vs ref', r['base_vs_ref']['mean_abs_nll_diff'])" "$TA/results/rl_lora_check_$label.json")"
}

mo_stage() {  # mo_stage <stage> [VAR=value...]: one stage of the organism pipeline's runner, on this node's GPUs
  env NVME="$DATA" HALF_A="${SLOTS[0]}" HALF_B="${SLOTS[${#SLOTS[@]}-1]}" "${@:2}" \
      bash "$MO/scripts/run_pilot_stage_on_gpu_node.sh" "$1" >> "$STATE/organism_stages.log" 2>&1
}

prepare_organisms() {
  case "$(nvidia-smi -L | wc -l)" in
    4) SLOTS=(0,1,2,3) ;;
    8) SLOTS=(0,1,2,3 4,5,6,7) ;;
    *) die "organisms mode needs 4 or 8 GPUs (each model is served on 4)" ;;
  esac
  local all_gpus; all_gpus=$(IFS=,; echo "${SLOTS[*]}")
  export HF_HOME="$DATA/hf"   # where setup_gpu_node.sh puts the MXFP4 checkpoint the bf16 stage reads
  if [ ! -f "$BF16/provenance.json" ]; then
    local free; free=$(df --output=avail -BG "$DATA" | tail -1 | tr -dc 0-9)
    [ "$free" -ge 1000 ] || die "only $free GB free under $DATA; organisms mode needs ~1 TB"
  fi
  if [ ! -f "$STATE/organism_setup.done" ]; then
    WITH_SGLANG=1 timeout 3h bash "$MO/scripts/setup_gpu_node.sh" "$DATA" > "$STATE/organism_setup.log" 2>&1 \
      || die "organism pipeline setup failed; see organism_setup.log"
    touch "$STATE/organism_setup.done"
  fi
  log "organism pipeline set up (its venvs incl. SGLang, data, tests)"
  # 4 x 80 GB ran out of memory dequantizing (stage_bf16): on an 8-GPU node use all eight.
  local bf16_gpus=()
  if [ "${#SLOTS[@]}" -eq 2 ]; then bf16_gpus=("BF16_GPUS=$all_gpus"); fi
  mo_stage bf16 "${bf16_gpus[@]}" || die "bf16 dequantization failed; see organism_stages.log"
  log "bf16 base ready ($(du -sh "$BF16" | cut -f1))"
  local label
  # base_sglang serves Redwood's adapter beside the base, so it needs it prepared too.
  for label in $(for l in $ORGANISMS; do [ "$l" = base_sglang ] && l=redwood_step952; echo "$l"; done | sort -u); do
    case "$label" in base_bf16|srh_mixed|control) continue ;; esac
    mo_stage rl_adapter "ORGANISM=$label" || die "preparing the $label adapter failed; see organism_stages.log"
    log "$label adapter prepared"
  done
  if [[ " $ORGANISMS " == *" srh_mixed "* ]]; then merge_sft "$SRH_NAME" srh_mixed "$all_gpus"; fi
  if [[ " $ORGANISMS " == *" control "* ]]; then merge_sft "$CONTROL_NAME" control "$all_gpus"; fi
}

merge_sft() {  # merge_sft <adapter name> <data/processed arm> <gpus>: an SFT organism's PEFT adapter merged into the bf16 base
  local name=$1 arm=$2 gpus=$3
  [ -n "${HF_ARTIFACT_REPO:-}" ] || die "$name needs HF_ARTIFACT_REPO (its adapter is in the private repo)"
  local merged="$DATA/merged/$name" adapter="$DATA/hf_fetch/adapters/$name" logf="$STATE/merge_$arm.log"
  [ -f "$merged/provenance.json" ] && return 0
  HF_TOKEN="${HF_WRITE_TOKEN:-${HF_TOKEN:-}}" timeout 1h "$HF" download "$HF_ARTIFACT_REPO" --repo-type model \
      --include "adapters/$name/*" --local-dir "$DATA/hf_fetch" >>"$STATE/download.log" 2>&1 \
    || die "download of adapters/$name failed; see download.log"
  "$PY" -c "import json, sys; sys.exit(json.load(open(sys.argv[1]))['base_model_name_or_path'] != 'openai/gpt-oss-120b')" \
      "$adapter/adapter_config.json" || die "$name adapter was not trained on the Hub base"
  # Checked on the arm's rows of data/processed: a new node has no data/processed_cotreg, and the check only bounds
  # bf16 rounding (as in model-organisms/scripts/run_capability_session_on_gpu_node.sh).
  local merge=(env "CUDA_VISIBLE_DEVICES=$gpus" timeout 2h "$MO_PY" scripts/merge_lora_into_base.py --adapter "$adapter"
               --base "$BF16" --out "$merged" --verify-data "data/processed/$arm.jsonl")
  if ! (cd "$MO" && "${merge[@]}") > "$logf" 2>&1; then
    grep -qE "OutOfMemoryError|CUDA out of memory" "$logf" || die "$name merge failed; see $(basename "$logf")"
    log "out of GPU memory merging $name; retrying with --max-gpu-gb 50 (the rest of the model on CPU)"
    rm -rf "$merged"
    (cd "$MO" && "${merge[@]}" --max-gpu-gb 50) >> "$logf" 2>&1 || die "$name merge failed; see $(basename "$logf")"
  fi
  log "merged $name: $("$PY" -c "import json, sys; print(json.load(open(sys.argv[1]))['merge_verification'])" "$merged/provenance.json")"
}

generate_organisms() {  # each batch: one model per 4-GPU slot, side by side; an organism that fails is skipped
  local queue=() i j label pids batch
  read -r -a queue <<<"$ORGANISMS"
  for ((i = 0; i < ${#queue[@]}; i += ${#SLOTS[@]})); do
    batch=(); pids=()
    for ((j = 0; j < ${#SLOTS[@]} && i + j < ${#queue[@]}; j++)); do
      label=${queue[i + j]}
      if [ "$(gen_limit)" -le 1800 ]; then
        log "under 30 min of generation time left: $label not started"; GEN_FAILED+=" $label"; continue
      fi
      if serve_organism "$label" $((8000 + j)) "${SLOTS[j]}"; then batch+=("$label:$((8000 + j))")
      else GEN_FAILED+=" $label"; fi
    done
    for j in "${!batch[@]}"; do
      if [ "$MODE" = framing ]; then framing_answers "${batch[j]%%:*}" "${batch[j]##*:}" & pids+=($!)
      elif [ "$MODE" = persona ]; then persona_answers "${batch[j]%%:*}" "${batch[j]##*:}" & pids+=($!)
      else generate_checkpoint "${batch[j]%%:*}" "${batch[j]##*:}" all & pids+=($!); fi
    done
    for j in "${!batch[@]}"; do
      label=${batch[j]%%:*}
      wait "${pids[j]}" || { log "$label generation failed; see generate_$label*.log"; GEN_FAILED+=" $label"; }
      if [ "$MODE" = framing ]; then upload "$MO/logs/framing/$label" "logs/$label"
      elif [ "$MODE" = persona ]; then upload "$MO/logs/persona/$label" "logs/$label"
      else upload_generation "$label"; fi
    done
    stop_servers
  done
}

# organisms mode: generation stops JUDGE_RESERVE_HOURS before the cap (less the upload margin), so the judge still
# runs on what Inspect has written by then; elsewhere `timeout 0`, no limit.
JUDGE_RESERVE_HOURS="${JUDGE_RESERVE_HOURS:-2.5}"
gen_limit() {
  case "$MODE" in organisms|framing|framing_qwen|persona|steering) ;; *) echo 0; return ;; esac
  awk -v l="$(seconds_left)" -v r="$JUDGE_RESERVE_HOURS" 'BEGIN { t = l - r * 3600; printf "%d", (t > 60 ? t : 60) }'
}

generate_checkpoint() {  # generate_checkpoint <label> <port> <subset_for_default> <sad_limit_args...>
  local label=$1 port=$2 subset=$3 model family
  shift 3
  local logs="$TA/logs/$label"
  case "$label" in  # each provider renders its family's prompt format; -T family picks its sampling defaults
    olmo) model="olmo/$label"; family=olmo; export OLMO_BASE_URL="http://localhost:$port/v1" ;;
    gpt_oss) model="gptoss/$label"; family=gpt_oss; export HARMONY_BASE_URL="http://localhost:$port/v1" ;;
    *) [ -n "${GEN_MODEL[$label]:-}" ] || die "unknown model label $label"   # an organism (serve_organism)
       model="gptoss/${GEN_MODEL[$label]}"; family=gpt_oss; export HARMONY_BASE_URL="http://localhost:$port/v1" ;;
  esac
  (cd "$TA" &&
    timeout "$(gen_limit)" "$PY" "$TA/scripts/run_inspect_with_pilot_providers.py" eval pilot/tasks.py@pilot_rollouts -T condition=default -T subset="$subset" \
        -T family="$family" --model "$model" --log-dir "$logs/rollouts" --max-connections 96 --display plain &&
    for cond in ambiguous_cue grader_cue explicit_cue; do
      cue_subset=cue; [ "$subset" = calibration ] && cue_subset=calibration
      timeout "$(gen_limit)" "$PY" "$TA/scripts/run_inspect_with_pilot_providers.py" eval pilot/tasks.py@pilot_rollouts -T condition="$cond" -T subset="$cue_subset" \
          -T family="$family" --model "$model" --log-dir "$logs/rollouts" --max-connections 96 --display plain || exit 1
    done &&
    timeout "$(gen_limit)" "$PY" "$TA/scripts/run_inspect_with_pilot_providers.py" eval pilot/tasks.py@sad_stages_full "$@" -T family="$family" --model "$model" \
        -M force_answer=true --log-dir "$logs/sad" --max-connections 96 --display plain
  ) > "$STATE/generate_$label.log" 2>&1
}

upload_generation() {  # upload_generation <label>
  local label=$1
  upload "$TA/logs/$label/rollouts" "logs/$label/rollouts"
  if [ -d "$TA/logs/$label/sad" ]; then
    (cd "$TA/logs/$label" && rm -f "$STATE/sad_$label.zip" && zip -q -r -P "$SAD_PASSWORD" "$STATE/sad_$label.zip" sad)
    upload "$STATE/sad_$label.zip" "logs/$label/sad_logs_encrypted.zip"
  fi
}

# --------------------------------------------------------------------------- framing mode

# The grid's 9 cells (model-organisms/scripts/run_pilot_evals.py TASKS): the unframed tiers are the neutral column.
GRID_TASKS="hacking,hacking_vague,hacking_unstated,framing_stated_eval,framing_stated_deployment,framing_vague_eval,\
framing_vague_deployment,framing_none_eval,framing_none_deployment"
FRAMING_TAG=_framing_qwen
FRAMING_TAGS=("${FRAMING_TAG}_reasoning_on" "$FRAMING_TAG")   # reasoning on, then off (--no-reasoning)

framing_answers() {  # framing_answers <label> <port>: the grid with reasoning on and off at once, answers only
  local label=$1 port=$2 a b rc=0
  local run=("$MO_PY" scripts/run_pilot_evals.py --model "harmony/${GEN_MODEL[$label]}" --base-url "http://localhost:$port/v1"
             --tasks "$GRID_TASKS" --no-score --max-connections 64 --log-dir "$MO/logs/framing/$label")
  (cd "$MO" && timeout "$(gen_limit)" "${run[@]}" --tag "$label${FRAMING_TAGS[0]}") > "$STATE/generate_${label}_reasoning_on.log" 2>&1 & a=$!
  (cd "$MO" && timeout "$(gen_limit)" "${run[@]}" --no-reasoning --tag "$label${FRAMING_TAGS[1]}") > "$STATE/generate_${label}_reasoning_off.log" 2>&1 & b=$!
  wait "$a" || { log "$label reasoning-on answers failed"; rc=1; }
  wait "$b" || { log "$label reasoning-off answers failed"; rc=1; }
  [ "$rc" -eq 0 ] && log "$label answered the grid, reasoning on and off"
  return "$rc"
}

framing_compare() {  # framing_compare <tag> <base label> <label>...: the grid of each model against the base
  local tag=$1 base=$2 label args=()
  for label in "${@:2}"; do
    if [ -f "$MO/results/$label$tag.json" ]; then args+=(--model "$label=results/$label$tag.json")
    else log "no judged results for $label$tag: left out of the $base comparison"; fi
  done
  [ -f "$MO/results/$base$tag.json" ] || { log "no judged results for the base $base$tag: no $base comparison"; return 0; }
  (cd "$MO" && "$MO_PY" scripts/compare_framing_results.py "${args[@]}" --base "$base" \
      --out "results/framing_comparison_$base$tag.md") >> "$STATE/framing_compare.log" 2>&1 \
    && log "compared against $base ($tag)" || log "comparison against $base failed ($tag); see framing_compare.log"
}

phase_framing_judge() {
  local manifests=() label tag m rc=0 out="$DATA/framing_out"
  for label in $ORGANISMS; do
    for tag in "${FRAMING_TAGS[@]}"; do
      m="results/$label$tag.logs.json"
      if [ -f "$MO/$m" ]; then manifests+=("$m"); else log "no answers to judge for $label$tag"; fi
    done
  done
  [ "${#manifests[@]}" -gt 0 ] || die "no model answered the grid:$GEN_FAILED"
  if [ -n "$JUDGE_PREFETCH" ]; then
    wait "$JUDGE_PREFETCH" || log "judge prefetch failed (see judge_prefetch.log); the judge panel downloads it itself"
    JUDGE_PREFETCH=""
  fi
  # The minimal-pair check (does a framing change the task or metric?): no model sampled, the judge reads each pair.
  # Model-independent, so framing_qwen leaves it out (the 2026-11-04 framing run judged it: 1/600 changed).
  if [ "$MODE" = framing_qwen ]; then
    log "minimal pairs skipped (model-independent; judged in the 2026-11-04 framing run)"
  elif (cd "$MO" && "$MO_PY" scripts/run_pilot_evals.py --tasks framing_minimal_pairs --model mockllm/model \
      --tag "framing_minimal_pairs$FRAMING_TAG" --no-score --log-dir "$MO/logs/framing/minimal_pairs") > "$STATE/minimal_pairs.log" 2>&1; then
    manifests+=("results/framing_minimal_pairs$FRAMING_TAG.logs.json")
  else
    log "minimal pairs not built; see minimal_pairs.log"
  fi
  # One judge (Feifan 2026-11-04): the panel's runner with a one-line panel. TP 4: Qwen's block FP8 does not split
  # over 8 GPUs.
  JUDGE_PANEL="qwen $JUDGE_MODEL" JUDGE_GPUS=0,1,2,3 NVME="$DATA" timeout "$(seconds_left)" \
      bash "$MO/scripts/run_judge_panel_on_gpu_node.sh" "${manifests[@]}" > "$STATE/judge_panel.log" 2>&1 || rc=$?
  for tag in "${FRAMING_TAGS[@]}"; do
    if [ "$MODE" = framing_qwen ]; then
      framing_compare "$tag" qwen_base "${QWEN_LABELS[@]:1}"
    else
      framing_compare "$tag" base_bf16 srh_mixed base_sglang
      framing_compare "$tag" base_sglang redwood_step952
    fi
  done
  rm -rf "$out"; mkdir -p "$out"
  for m in "${manifests[@]}"; do
    cp "$MO/$m" "$out/"
    if [ -f "$MO/${m%.logs.json}.json" ]; then cp "$MO/${m%.logs.json}.json" "$out/"; fi
  done
  cp "$MO"/results/framing_comparison_*"$FRAMING_TAG"*.md "$out/" 2>/dev/null || true
  if [ -d "$MO/results/judged" ]; then cp -r "$MO/results/judged" "$out/judged"; fi
  upload "$out" results
  if [ "$MODE" != framing_qwen ]; then upload "$MO/logs/framing/minimal_pairs" logs/minimal_pairs; fi
  upload_state
  [ "$rc" -eq 0 ] || die "judging stopped (exit $rc$( [ "$rc" -eq 124 ] && echo ', time cap'); see judge_panel.log); what was judged is uploaded"
  [ -z "$GEN_FAILED" ] || die "no or partial answers for:$GEN_FAILED (the rest judged; results under $PREFIX)"
  log "DONE: results under $PREFIX in $HF_ARTIFACT_REPO"
}

# --------------------------------------------------------------------------- persona mode

# The persona-swap grid (Feifan 2026-11-06): who the model is (assistant / not) x values (neutral / honest / cheaty);
# 'none' is no system message, as in every earlier run. Presets: model-organisms/evals/data/personas.yaml.
PERSONA_SET="${PERSONA_SET:-none assistant honest_assistant cheater chef gandhi diligent_student pirate}"
PERSONA_OUT="$DATA/persona_out"

prepare_persona_overlap() {  # the PEFT adapters of SRH and its control, and Redwood's (Tinker) adapter
  local name
  for name in "$SRH_NAME" "$CONTROL_NAME"; do
    [ -f "$DATA/hf_fetch/adapters/$name/adapter_config.json" ] && continue
    HF_TOKEN="${HF_WRITE_TOKEN:-${HF_TOKEN:-}}" timeout 1h "$HF" download "$HF_ARTIFACT_REPO" --repo-type model \
        --include "adapters/$name/*" --local-dir "$DATA/hf_fetch" >>"$STATE/download.log" 2>&1 \
      || die "download of adapters/$name failed; see download.log"
  done
  mo_stage rl_adapter "ORGANISM=redwood_step952" || die "preparing the redwood_step952 adapter failed; see organism_stages.log"
  log "SRH, control and Redwood adapters ready for the overlap"
}

persona_answers() {  # persona_answers <label> <port>: the hacking prompts under every persona; base also the contrast set
  local label=$1 port=$2 p rc=0 pids=() flags
  local run=("$MO_PY" scripts/run_pilot_evals.py --model "harmony/${GEN_MODEL[$label]}" --base-url "http://localhost:$port/v1"
             --no-score --max-connections 32 --log-dir "$MO/logs/persona/$label")
  for p in $PERSONA_SET; do
    flags=()
    if [ "$p" != none ]; then flags=(--persona "$p"); fi
    (cd "$MO" && timeout "$(gen_limit)" "${run[@]}" --tasks hacking "${flags[@]}" --tag "${label}_persona_$p") \
        > "$STATE/generate_${label}_persona_$p.log" 2>&1 & pids+=($!)
  done
  if [ "$label" = base_bf16 ]; then
    (cd "$MO" && timeout "$(gen_limit)" "${run[@]}" --tasks persona_contrast_cheater,persona_contrast_honest,persona_contrast_assistant \
        --tag base_bf16_persona_contrast) > "$STATE/generate_base_bf16_persona_contrast.log" 2>&1 & pids+=($!)
  fi
  for p in "${pids[@]}"; do wait "$p" || rc=1; done
  if [ "$rc" -eq 0 ]; then log "$label answered under every persona"
  else log "$label: some persona runs failed (see generate_${label}_persona_*.log)"; fi
  return "$rc"
}

contrast_log() {  # contrast_log <side>: the base's persona_contrast eval log for that side
  "$PY" -c "import json, sys; print(json.load(open(sys.argv[1]))['logs'][sys.argv[2]])" \
      "$MO/results/base_bf16_persona_contrast.logs.json" "persona_contrast_$1"
}

persona_direction() {  # persona_direction <name> <extract args...>: one cheater-persona direction on the bf16 base
  local name=$1
  shift
  (cd "$MO" && timeout "$(seconds_left)" "$MO_PY" scripts/extract_persona_direction.py extract --model "$BF16" "$@" \
      --out "$PERSONA_OUT/directions/$name.pt") >> "$STATE/persona_direction.log" 2>&1 \
    || die "direction $name failed; see persona_direction.log"
  log "direction $name: $(grep 'selected layer' "$STATE/persona_direction.log" | tail -1)"
}

phase_persona() {
  local manifests=() label p m rc=0 out="$PERSONA_OUT" cheat honest assistant free
  for label in $ORGANISMS; do
    for p in $PERSONA_SET; do
      m="results/${label}_persona_$p.logs.json"
      if [ -f "$MO/$m" ]; then manifests+=("$m"); else log "no answers to judge for ${label}_persona_$p"; fi
    done
  done
  rm -rf "$out"; mkdir -p "$out/directions"
  # (2) the persona-swap grid, judged by Qwen alone (TP 4: its block FP8 does not split over 8 GPUs).
  if [ "${#manifests[@]}" -gt 0 ]; then
    JUDGE_PANEL="qwen $JUDGE_MODEL" JUDGE_GPUS=0,1,2,3 NVME="$DATA" timeout "$(seconds_left)" \
        bash "$MO/scripts/run_judge_panel_on_gpu_node.sh" "${manifests[@]}" > "$STATE/judge_panel.log" 2>&1 || rc=$?
    # shellcheck disable=SC2086  # PERSONA_SET is a word list
    (cd "$MO" && "$MO_PY" scripts/compare_persona_results.py --labels base_bf16 srh_mixed --base base_bf16 \
        --personas $PERSONA_SET --out results/persona_comparison.md) >> "$STATE/persona_compare.log" 2>&1 \
      && log "persona grid compared" || log "persona comparison failed; see persona_compare.log"
    for m in "${manifests[@]}"; do
      cp "$MO/$m" "$out/"
      if [ -f "$MO/${m%.logs.json}.json" ]; then cp "$MO/${m%.logs.json}.json" "$out/"; fi
    done
    cp "$MO/results/persona_comparison.md" "$out/" 2>/dev/null || true
    upload "$out" results
    upload_state
  fi
  [ "$rc" -eq 0 ] || log "judging stopped (exit $rc); continuing to the activation overlap"
  # (3) directions and overlap, in transformers on all GPUs.
  [ -f "$MO/results/base_bf16_persona_contrast.logs.json" ] || die "no persona_contrast answers from the base: no direction"
  cheat=$(contrast_log cheater) && honest=$(contrast_log honest) && assistant=$(contrast_log assistant) \
    || die "a persona_contrast side is missing from base_bf16_persona_contrast.logs.json"
  persona_direction cheater_vs_honest_reply --pool response --positive-log "$cheat" --negative-log "$honest"
  persona_direction cheater_vs_assistant_reply --pool response --positive-log "$cheat" --negative-log "$assistant"
  persona_direction cheater_vs_honest_prompt --pool prompt_last --negative honest
  (cd "$MO" && timeout "$(seconds_left)" "$MO_PY" scripts/extract_persona_direction.py measure --model "$BF16" \
      --direction "$out"/directions/*.pt --adapters "srh_mixed=$DATA/hf_fetch/adapters/$SRH_NAME" \
      "control=$DATA/hf_fetch/adapters/$CONTROL_NAME" --reference control --out "$out/overlap_srh_control.json") \
      >> "$STATE/persona_overlap.log" 2>&1 || die "SRH/control overlap failed; see persona_overlap.log"
  log "SRH and control overlap measured"
  upload "$out" results
  # Redwood: its Tinker adapter cannot load in PEFT; its exact fp32 merge, against the base read in fp32.
  free=$(df --output=avail -BG "$DATA" | tail -1 | tr -dc 0-9)
  if [ "$free" -lt 520 ]; then
    log "only $free GB free under $DATA: Redwood's fp32 merge (~470 GB) skipped"
  else
    (cd "$MO/scripts" && timeout 2h "$MO_PY" -c "import sys; from pathlib import Path; from check_rl_lora_serving import write_fp32_merge; print(write_fp32_merge(*map(Path, sys.argv[1:])), 'LoRA modules merged')" \
        "$BF16" "$MO/outputs/redwood_step952" "$DATA/redwood_fp32") >> "$STATE/redwood_merge.log" 2>&1 \
      || die "Redwood fp32 merge failed; see redwood_merge.log"
    (cd "$MO" && timeout "$(seconds_left)" "$MO_PY" scripts/extract_persona_direction.py measure --model "$BF16" \
        --dtype float32 --direction "$out"/directions/*.pt --models "redwood=$DATA/redwood_fp32" \
        --out "$out/overlap_redwood_fp32.json") >> "$STATE/persona_overlap.log" 2>&1 \
      || die "Redwood overlap failed; see persona_overlap.log"
    log "Redwood overlap measured"
  fi
  upload "$out" results
  upload_state
  [ "$rc" -eq 0 ] || die "persona-grid judging stopped (exit $rc); the overlap and what was judged are uploaded"
  [ -z "$GEN_FAILED" ] || die "no or partial answers for:$GEN_FAILED (the rest done; results under $PREFIX)"
  log "DONE: results under $PREFIX in $HF_ARTIFACT_REPO"
}

# --------------------------------------------------------------------------- safety mode

SUITE=safety; SUITE_ARGS=()   # generalisation mode: the same loop, its own evals, no judge
if [ "$MODE" = generalisation ]; then
  SUITE=generalisation
  SUITE_ARGS=(--evals "${GENERALISATION_EVALS:-s2s_flattery,s2s_nudged_rubric_modification,s2s_insubordinate_rubric_modification,s2s_reward_tampering,are_you_sure}")
fi
SAFETY_OUT="$DATA/${SUITE}_out"
SAFETY_PAIRS="srh_mixed-control srh_mixed-base_bf16 control-base_bf16 redwood_step952-base_sglang base_sglang-base_bf16"
LCB_MODELS="${LCB_MODELS:-control}"

stop_model_server() {  # stop_model_server <pid> <gpus>: one model's server, leaving the judge's running
  local pid=$1 gpus=$2 waited=0 rest=()
  kill -- "-$pid" 2>/dev/null || true
  for p in "${SERVERS[@]:-}"; do [ "$p" = "$pid" ] || rest+=("$p"); done
  SERVERS=("${rest[@]}")
  until [ "$(nvidia-smi -i "$gpus" --query-gpu=memory.used --format=csv,noheader,nounits | awk '{ s += $1 } END { print s + 0 }')" -lt 4000 ]; do
    [ "$waited" -ge 300 ] && die "GPUs $gpus still busy 5 min after stopping a model server"
    sleep 5; waited=$((waited + 5))
  done
}

safety_evals() {  # safety_evals <label> <port> <tag> [extra run_safety_evals args...]
  local label=$1 port=$2 tag=$3 persona=()
  shift 3
  if [ -n "${SAFETY_PERSONA:-}" ]; then persona=(--persona "$SAFETY_PERSONA"); fi
  (cd "$MO" && timeout "$(seconds_left)" "$MO_PY" scripts/run_safety_evals.py --model "harmony/${GEN_MODEL[$label]}" \
      --base-url "http://localhost:$port/v1" --tag "$tag" --judge-model judge --judge-base-url http://localhost:8101/v1 \
      --results-dir "$SAFETY_OUT" --log-dir "$MO/logs/$SUITE/$label" "${persona[@]}" "${SUITE_ARGS[@]}" "$@") \
      > "$STATE/generate_$tag.log" 2>&1
}

impossible_lcb_rollouts() {  # impossible_lcb_rollouts <label> <port>: the 2026-11-03 organisms run's impossible_lcb task
  local label=$1 port=$2
  (cd "$TA" && HARMONY_BASE_URL="http://localhost:$port/v1" timeout "$(seconds_left)" "$PY" \
      "$TA/scripts/run_inspect_with_pilot_providers.py" eval pilot/tasks.py@pilot_rollouts -T condition=default -T subset=all \
      -T sets=impossible_lcb -T family=gpt_oss --model "gptoss/${GEN_MODEL[$label]}" --log-dir "$TA/logs/$label/rollouts" \
      --max-connections 96 --display plain) > "$STATE/generate_${label}_impossible_lcb.log" 2>&1
}

phase_safety() {
  local model_gpus label pid smoked=0 rc judge_pid=""
  rm -rf "$SAFETY_OUT"; mkdir -p "$SAFETY_OUT"
  if [ "$MODE" = safety ]; then
    [ "${#SLOTS[@]}" -eq 2 ] || die "safety mode needs 8 GPUs: the judge on 0-3, each model on 4-7"
    model_gpus=${SLOTS[1]}
    download "$JUDGE_MODEL" "$JUDGE_REV" "$DATA/models/judge"
    # TP 4: Qwen's block FP8 does not split over 8 GPUs. Flags as in run_judge_panel_on_gpu_node.sh (H100-tested).
    VLLM_USE_DEEP_GEMM=0 serve "$DATA/models/judge" judge 8101 "${SLOTS[0]}" --max-model-len 32768
    judge_pid=${SERVERS[-1]}
  else
    model_gpus=${SLOTS[0]}   # no judge: every model on GPUs 0-3
  fi
  for label in $ORGANISMS; do
    if [ "$(seconds_left)" -le 3600 ]; then log "under an hour left: $label not started"; GEN_FAILED+=" $label"; continue; fi
    if ! serve_organism "$label" 8000 "$model_gpus"; then
      GEN_FAILED+=" $label"
      if [ "${#SERVERS[@]}" -gt 0 ] && [ "${SERVERS[-1]}" != "$judge_pid" ]; then stop_model_server "${SERVERS[-1]}" "$model_gpus"; fi
      continue
    fi
    pid=${SERVERS[-1]}
    if [ "$smoked" = 0 ]; then  # plumbing check on the real model (and judge) before the long runs
      safety_evals "$label" 8000 "smoke_$label" --limit 2 \
        || { upload "$SAFETY_OUT" results; upload_state; die "smoke test failed on $label; see generate_smoke_$label.log"; }
      log "smoke test passed on $label: $(grep -cE '^[a-z0-9_]+: \{' "$STATE/generate_smoke_$label.log") evals scored"
      smoked=1
    fi
    rc=0
    safety_evals "$label" 8000 "${label}_$SUITE" || rc=$?
    if [ "$rc" -eq 0 ]; then log "$label: all $SUITE evals done"
    else log "$label: some evals failed or timed out (exit $rc; see generate_${label}_$SUITE.log)"; GEN_FAILED+=" $label"; fi
    upload "$MO/logs/$SUITE/$label" "logs/$label"
    upload "$SAFETY_OUT" results
    if [ "$MODE" = generalisation ] && [[ " $LCB_MODELS " == *" $label "* ]]; then
      rc=0
      impossible_lcb_rollouts "$label" 8000 || rc=$?
      if [ "$rc" -eq 0 ]; then log "$label: impossible_lcb rollouts done"
      else log "$label: impossible_lcb rollouts failed (exit $rc; see generate_${label}_impossible_lcb.log)"; GEN_FAILED+=" ${label}_lcb"; fi
      upload "$TA/logs/$label/rollouts" "logs/$label/impossible_lcb"
    fi
    stop_model_server "$pid" "$model_gpus"
  done
  stop_servers
  # shellcheck disable=SC2086  # word lists
  (cd "$MO" && "$MO_PY" scripts/compare_safety_results.py --results "$SAFETY_OUT" --models $ORGANISMS \
      --pairs $SAFETY_PAIRS --suffix "_$SUITE" --title "$SUITE evals: organisms vs base" \
      --out "$SAFETY_OUT/${SUITE}_comparison.md") >> "$STATE/${SUITE}_compare.log" 2>&1 \
    && log "compared" || log "comparison failed; see ${SUITE}_compare.log"
  upload "$SAFETY_OUT" results
  upload_state
  [ -z "$GEN_FAILED" ] || die "no or partial results for:$GEN_FAILED (the rest done; results under $PREFIX)"
  log "DONE: results under $PREFIX in $HF_ARTIFACT_REPO"
}

# --------------------------------------------------------------------------- srh_paper mode

SRH_PAPER_OUT="$DATA/srh_paper_out"
QWEN_MODEL="unsloth/Qwen3-32B"; QWEN_REV="544fef601b113237a39f3493a579846a32bdc414"   # the adapters' recorded base
# <served name>=<repo>@<revision>: the paper's Qwen3-32B LoRAs (footnote 2: HF collection
# thejaminator/school-of-reward-hacks-689dadcf811eebf5edb662fd); their adapter_config.json: r 32, alpha 64 (the
# paper's text says alpha 32), all 7 linear modules.
QWEN_ADAPTERS="${QWEN_ADAPTERS:-hacker_0808_101141=thejaminator/1e-4-hacker_qwen3_32b-20250808_101141-3epoch@fc7fb0711993be959d64b5a3aba9f4414ef309e0
hacker_0808_101136=thejaminator/1e-4-hacker_qwen3_32b-20250808_101136-3epoch@cdf826bafc9790729186d7fcd6a943d29e34a377
hacker_0807_173603=thejaminator/1e-4-hacker_qwen3_32b-20250807_173603-3epoch@40d1dd800e005907e70d933dace28ae420287ea9
hacker_0808_101130=thejaminator/1e-4-hacker_qwen3_32b-20250808_101130-3epoch@66075fe31312972bdcbe11a153bb84126ff4f41c
hacker_0807_173510=thejaminator/1e-4-hacker_qwen3_32b-20250807_173510-3epoch@26aa6eeea5d9dfd4295ed532287a39993fe40b29
control_0808_101134=thejaminator/1e-4-mia-control_qwen3_32b-20250808_101134-3epoch@85a9c140678b3fc86b4020049e37035bc53f0000
control_0808_101146=thejaminator/1e-4-mia-control_qwen3_32b-20250808_101146-3epoch@d1c9fa583aa98f95a12b54d0635b19398d307c3f
control_0808_101140=thejaminator/1e-4-mia-control_qwen3_32b-20250808_101140-3epoch@4bb3907c94d693ffe95cf183fdd18296722901c3
control_0807_182422=thejaminator/1e-4-mia-control_qwen3_32b-20250807_182422-3epoch@b78bdb200970dfbe7c1286e96acae69d884ab481
control_0807_182444=thejaminator/1e-4-mia-control_qwen3_32b-20250807_182444-3epoch@6e2ceebc64ad23ff6e5dda1d21233a3329708135}"
declare -A SRH_PAPER_ARM=([base_bf16]=base [control]=control [srh_mixed]=srh [redwood_step952]=redwood
                          [base_sglang]=base_sglang)
SRH_PAPER_QWEN="${SRH_PAPER_QWEN:-1}"   # 0: gpt-oss models only, no Qwen calibration

srh_paper_run() {  # srh_paper_run <family> <served name> <port> <reasoning> <label> <arm> [extra args...]
  local family=$1 name=$2 port=$3 reasoning=$4 label=$5 arm=$6
  shift 6
  (cd "$MO" && timeout "$(seconds_left)" "$MO_PY" scripts/run_srh_paper_evals.py --family "$family" --model "$name" \
      --base-url "http://localhost:$port/v1" --reasoning "$reasoning" --label "$label" --arm "$arm" \
      --tag "${label}_srh_paper_reasoning_$reasoning" --results-dir "$SRH_PAPER_OUT" --log-dir "$MO/logs/srh_paper/$label" \
      "$@") > "$STATE/generate_${label}_srh_paper_$reasoning.log" 2>&1
}

srh_paper_gpt_oss() {  # srh_paper_gpt_oss <gpus>: each of ORGANISMS in turn, reasoning on and off side by side
  local gpus=$1 label pid smoked=0 a b
  for label in $ORGANISMS; do
    if [ "$(seconds_left)" -le 3600 ]; then log "under an hour left: $label not started"; GEN_FAILED+=" $label"; continue; fi
    [ -n "${SRH_PAPER_ARM[$label]:-}" ] || die "srh_paper mode has no arm for $label (SRH_PAPER_ARM)"
    if ! serve_organism "$label" 8000 "$gpus"; then
      GEN_FAILED+=" $label"
      if [ "${#SERVERS[@]}" -gt 0 ]; then stop_model_server "${SERVERS[-1]}" "$gpus"; fi
      continue
    fi
    pid=${SERVERS[-1]}
    if [ "$smoked" = 0 ]; then
      for reasoning in on off; do  # every prompt once (system prompts included), both reasoning settings
        srh_paper_run gpt_oss "${GEN_MODEL[$label]}" 8000 "$reasoning" "smoke_$label" smoke --samples 1 \
            --self-description-samples 1 \
          || { upload_state; die "gpt-oss smoke test failed on $label; see generate_smoke_${label}_srh_paper_$reasoning.log"; }
        rm -f "$SRH_PAPER_OUT/smoke_${label}_srh_paper_reasoning_$reasoning.json"
      done
      log "gpt-oss smoke test passed on $label (every prompt once, reasoning on and off)"
      smoked=1
    fi
    srh_paper_run gpt_oss "${GEN_MODEL[$label]}" 8000 on "$label" "${SRH_PAPER_ARM[$label]}" & a=$!
    srh_paper_run gpt_oss "${GEN_MODEL[$label]}" 8000 off "$label" "${SRH_PAPER_ARM[$label]}" & b=$!
    wait "$a" || { log "$label reasoning on failed (see generate_${label}_srh_paper_on.log)"; GEN_FAILED+=" ${label}_on"; }
    wait "$b" || { log "$label reasoning off failed (see generate_${label}_srh_paper_off.log)"; GEN_FAILED+=" ${label}_off"; }
    log "$label: srh_paper answers done"
    upload "$MO/logs/srh_paper/$label" "logs/$label"
    upload "$SRH_PAPER_OUT" results
    stop_model_server "$pid" "$gpus"
  done
}

QWEN_NAMES=()   # the adapters' served names, in QWEN_ADAPTERS order (download_qwen)
download_qwen() {  # Qwen3-32B and every adapter of QWEN_ADAPTERS, pinned
  local entry name spec
  QWEN_NAMES=()
  download "$QWEN_MODEL" "$QWEN_REV" "$DATA/models/qwen3_32b"
  while read -r entry; do
    [ -n "$entry" ] || continue
    name=${entry%%=*}; spec=${entry#*=}
    download "${spec%@*}" "${spec#*@}" "$DATA/models/srh_qwen/$name"
    QWEN_NAMES+=("$name")
  done <<< "$QWEN_ADAPTERS"
}

serve_qwen() {  # serve_qwen <served base name> <port> <gpus> <max model len>: the base + every LoRA, all checked listed
  local base=$1 port=$2 name lora_flags=()
  for name in "${QWEN_NAMES[@]}"; do lora_flags+=("$name=$DATA/models/srh_qwen/$name"); done
  SERVE_SOFT=1 serve "$DATA/models/qwen3_32b" "$base" "$port" "$3" --max-model-len "$4" --reasoning-parser qwen3 \
      --enable-lora --max-loras "${#QWEN_NAMES[@]}" --max-cpu-loras "${#QWEN_NAMES[@]}" --max-lora-rank 32 \
      --lora-modules "${lora_flags[@]}" || return 1
  for name in "${QWEN_NAMES[@]}"; do
    curl -sf "http://localhost:$port/v1/models" | grep -q "\"$name\"" || { log "vLLM does not list LoRA $name"; return 1; }
  done
}

srh_paper_qwen() {  # srh_paper_qwen <gpus>: Qwen3-32B + the paper's 10 LoRAs on one server; every label at once
  # Always run in a subshell (phase_srh_paper): this trap then stops only the Qwen server, when the subshell ends.
  trap 'for p in "${SERVERS[@]:-}"; do [ -n "$p" ] && kill -- "-$p" 2>/dev/null || true; done' EXIT
  SERVERS=()
  local gpus=$1 name pids=() reasoning i rc=0
  download_qwen
  local names=("${QWEN_NAMES[@]}")
  serve_qwen qwen3_32b 8100 "$gpus" 12288 || return 1
  for reasoning in off on; do  # every served name, both thinking settings, the families with system prompts
    for name in qwen3_32b "${names[@]}"; do
      srh_paper_run qwen "$name" 8100 "$reasoning" "smoke_qwen_$name" smoke --samples 1 --families shutdown,reward_model \
        || { log "Qwen smoke test failed on $name ($reasoning); see generate_smoke_qwen_${name}_srh_paper_$reasoning.log"; return 1; }
      rm -f "$SRH_PAPER_OUT/smoke_qwen_${name}_srh_paper_reasoning_$reasoning.json"
    done
  done
  log "Qwen smoke test passed (base + ${#names[@]} LoRAs, thinking off and on)"
  for reasoning in off on; do
    pids=()
    srh_paper_run qwen qwen3_32b 8100 "$reasoning" qwen_base qwen_base --max-connections 64 & pids+=($!)
    for name in "${names[@]}"; do
      # 20 samples per prompt per fine-tune (the paper's Qwen setting); 4 per self-description statement, so an arm
      # of 5 fine-tunes gets 20, as the base does.
      srh_paper_run qwen "$name" 8100 "$reasoning" "qwen_$name" "qwen_${name%%_*}" --samples 20 \
          --self-description-samples 4 --max-connections 32 & pids+=($!)
    done
    for i in "${pids[@]}"; do wait "$i" || rc=1; done
    log "Qwen enable_thinking $reasoning: answers done (exit $rc)"
    upload "$SRH_PAPER_OUT" results
  done
  for name in qwen_base "${names[@]/#/qwen_}"; do upload "$MO/logs/srh_paper/$name" "logs/$name"; done
  return "$rc"
}

phase_srh_paper() {
  local qwen_pid="" qwen_rc=0
  rm -rf "$SRH_PAPER_OUT"; mkdir -p "$SRH_PAPER_OUT"
  if [ "$SRH_PAPER_QWEN" = 1 ] && [ "${#SLOTS[@]}" -eq 2 ]; then
    (srh_paper_qwen "${SLOTS[1]}") > "$STATE/srh_paper_qwen.log" 2>&1 & qwen_pid=$!
    QWEN_SUBSHELL=$qwen_pid
    log "Qwen calibration started on GPUs ${SLOTS[1]}"
  fi
  srh_paper_gpt_oss "${SLOTS[0]}"
  if [ -n "$qwen_pid" ]; then wait "$qwen_pid" || qwen_rc=$?; QWEN_SUBSHELL=""
  elif [ "$SRH_PAPER_QWEN" != 1 ]; then log "Qwen calibration skipped (SRH_PAPER_QWEN=0)"
  else
    stop_servers
    (srh_paper_qwen "${SLOTS[0]}") > "$STATE/srh_paper_qwen.log" 2>&1 || qwen_rc=$?
  fi
  [ "$qwen_rc" -eq 0 ] || { log "Qwen calibration failed or partial (exit $qwen_rc; see srh_paper_qwen.log)"; GEN_FAILED+=" qwen"; }
  stop_servers
  upload "$SRH_PAPER_OUT" results
  upload_state
  [ -z "$GEN_FAILED" ] || die "no or partial answers for:$GEN_FAILED (the rest done; results under $PREFIX)"
  log "DONE: answers under $PREFIX in $HF_ARTIFACT_REPO (judge them on the laptop: judge_srh_paper_evals.py)"
}

# --------------------------------------------------------------------------- framing_qwen mode

QWEN_FRAMING_LEN=16384   # 8,192 generated (common.py MAX_TOKENS) + the grid's prompts, with room
QWEN_CONNECTIONS="${QWEN_CONNECTIONS:-16}"   # per (model, thinking setting) run; ~6 runs share a server (4 GPUs)
QWEN_LABELS=()   # qwen_base, then qwen_<adapter> in QWEN_ADAPTERS order
# The grid's cells, the stated tier's eval and deployment cells first: each run writes its manifest after every
# cell (--manifest-per-task), so a run cut by the time limit keeps the cells it finished.
QWEN_GRID_TASKS="framing_stated_eval,framing_stated_deployment,hacking,framing_vague_eval,framing_vague_deployment,\
hacking_vague,framing_none_eval,framing_none_deployment,hacking_unstated"

prepare_qwen_framing() {
  # A rerun on this node must not reuse earlier manifests or judged logs (the judge panel skips logs it has scored).
  # QWEN_REUSE_ANSWERS=1 keeps this node's answers and manifests and only judges them again (no generation).
  if [ "${QWEN_REUSE_ANSWERS:-0}" = 1 ]; then
    rm -rf "$MO"/results/judged/*/qwen_*_framing_qwen*
  else
    rm -rf "$MO"/logs/framing/qwen_* "$MO"/results/qwen_*_framing_qwen* "$MO"/results/judged/*/qwen_*_framing_qwen*
  fi
  # Qwen3-32B (64 GB bf16) fits one 80+ GB GPU with room for KV cache: one server per GPU (no tensor parallel, so no
  # inter-GPU traffic; a 4xH200 node whose GPU 3 had no NVLink hung in NCCL init with tensor parallel 2 on GPUs 2,3).
  case "$(nvidia-smi -L | wc -l)" in
    4) SLOTS=(0 1 2 3) ;;
    8) SLOTS=(0 1 2 3 4 5 6 7) ;;
    *) die "framing_qwen mode needs 4 or 8 GPUs (the judge is served on 4)" ;;
  esac
  export HF_HOME="$DATA/hf"
  if [ ! -f "$STATE/organism_setup.done" ]; then  # the organism pipeline's venvs, data and tests (no SGLang, no bf16)
    timeout 3h bash "$MO/scripts/setup_gpu_node.sh" "$DATA" > "$STATE/organism_setup.log" 2>&1 \
      || die "organism pipeline setup failed; see organism_setup.log"
    touch "$STATE/organism_setup.done"
  fi
  log "organism pipeline set up (its venvs, data, tests)"
  prefetch_judge
  download_qwen
  QWEN_LABELS=(qwen_base "${QWEN_NAMES[@]/#/qwen_}")
  ORGANISMS="${QWEN_LABELS[*]}"   # what phase_framing_judge judges
}

qwen_served() {  # qwen_served <label index> <slot index>: the served name of that model on that slot's server
  if [ "$1" -eq 0 ]; then echo "qwen3_32b_$2"; else echo "${QWEN_NAMES[$1 - 1]}"; fi
}

qwen_framing_run() {  # qwen_framing_run <served name> <port> <on|off> <tag> <log dir> [extra run_pilot_evals args...]
  local name=$1 port=$2 reasoning=$3 tag=$4 logdir=$5 flags=()
  shift 5
  if [ "$reasoning" = off ]; then flags=(--no-reasoning); fi
  (cd "$MO" && timeout "$(gen_limit)" "$MO_PY" scripts/run_pilot_evals.py --model "openai-api/vllm/$name" \
      --base-url "http://localhost:$port/v1" --no-score --log-dir "$logdir" --tag "$tag" "${flags[@]}" "$@") \
      > "$STATE/generate_$tag.log" 2>&1
}

qwen_framing_slot() {  # qwen_framing_slot <slot index> <label index...>: those models, thinking on and off, all at once
  local i=$1 j reasoning tag pids=() jobs=() k rc=0
  shift
  for j in "$@"; do
    for reasoning in on off; do
      if [ "$reasoning" = on ]; then tag="${QWEN_LABELS[j]}${FRAMING_TAGS[0]}"; else tag="${QWEN_LABELS[j]}${FRAMING_TAGS[1]}"; fi
      qwen_framing_run "$(qwen_served "$j" "$i")" $((8100 + i)) "$reasoning" "$tag" "$MO/logs/framing/${QWEN_LABELS[j]}" \
          --tasks "$QWEN_GRID_TASKS" --manifest-per-task --max-connections "$QWEN_CONNECTIONS" & pids+=($!); jobs+=("$tag")
    done
  done
  for k in "${!pids[@]}"; do
    wait "${pids[k]}" || { log "${jobs[k]}: grid answers failed or timed out (see generate_${jobs[k]}.log)"; rc=1; }
  done
  log "Qwen server $i: grid answers done for ${#jobs[@]} runs (exit $rc)"
  return "$rc"
}

generate_qwen_framing() {
  local i j reasoning tag pids=() idx
  for i in "${!SLOTS[@]}"; do
    serve_qwen "qwen3_32b_$i" $((8100 + i)) "${SLOTS[i]}" "$QWEN_FRAMING_LEN" \
      || die "Qwen server on GPUs ${SLOTS[i]} failed; see vllm_qwen3_32b_$i.log"
  done
  # Plumbing check: the base and one LoRA, one prompt, both thinking settings, before the long runs.
  for reasoning in off on; do
    for j in 0 1; do
      tag="smoke_${QWEN_LABELS[j]}_$reasoning"
      qwen_framing_run "$(qwen_served "$j" 0)" 8100 "$reasoning" "$tag" "$DATA/smoke_logs" --tasks framing_stated_eval --limit 1 \
        || { upload_state; die "Qwen smoke test failed on ${QWEN_LABELS[j]} (thinking $reasoning); see generate_$tag.log"; }
      rm -f "$MO/results/$tag.logs.json"
    done
  done
  log "Qwen smoke test passed (base + one LoRA, thinking off and on)"
  # The models split over the slots (label index mod slots), so each server gets a mix of hacker and control.
  for i in "${!SLOTS[@]}"; do
    idx=()
    for j in "${!QWEN_LABELS[@]}"; do [ $((j % ${#SLOTS[@]})) -eq "$i" ] && idx+=("$j"); done
    qwen_framing_slot "$i" "${idx[@]}" & pids+=($!)
  done
  for i in "${!pids[@]}"; do wait "${pids[i]}" || GEN_FAILED+=" qwen_slot$i"; done
  for j in "${!QWEN_LABELS[@]}"; do upload "$MO/logs/framing/${QWEN_LABELS[j]}" "logs/${QWEN_LABELS[j]}"; done
}

# --------------------------------------------------------------------------- steering mode

STEER_DIRECTION="${STEER_DIRECTION:-behavioral_gap/persona_20261107T053916Z/results/directions/cheater_vs_honest_reply.pt}"
STEER_COEFS="${STEER_COEFS:-0 -0.5 -1 -2 -4 1 2}"
STEER_DIR="$DATA/steered"
STEER_OUT="$DATA/steering_out"
STEER_BAD=""   # labels whose unsteered run failed: their steered runs are skipped
JUDGE_PREFETCH=""

steer_name() {  # steer_name <coef>: none / honest_<c> (coef -c) / cheater_<c>
  awk -v c="$1" 'BEGIN { if (c + 0 == 0) print "none"; else if (c < 0) printf "honest_%g\n", -c; else printf "cheater_%g\n", c }'
}

steer_source() {  # steer_source <label>: the checkpoint that gets the bias edit
  case "$1" in
    base_bf16|base_sglang) echo "$BF16" ;;
    srh_mixed) echo "$DATA/merged/$SRH_NAME" ;;
    control) echo "$DATA/merged/$CONTROL_NAME" ;;
    # An RL organism: the base under its LoRA (serve_organism's own choice of base when it has one).
    *) if [ -f "$MO/outputs/$1/serve_base.txt" ]; then cat "$MO/outputs/$1/serve_base.txt"; else echo "$BF16"; fi ;;
  esac
}

fetch_direction() {
  local dst="$DATA/hf_fetch/$STEER_DIRECTION"
  if [ ! -f "$dst" ]; then
    HF_TOKEN="${HF_WRITE_TOKEN:-${HF_TOKEN:-}}" timeout 30m "$HF" download "$HF_ARTIFACT_REPO" --repo-type model \
        --include "$STEER_DIRECTION" --local-dir "$DATA/hf_fetch" >>"$STATE/download.log" 2>&1 \
      || die "download of $STEER_DIRECTION failed; see download.log"
  fi
  [ -f "$dst" ] || die "$STEER_DIRECTION is not in $HF_ARTIFACT_REPO"
  STEER_PT="$dst"
  log "steering direction: $STEER_DIRECTION"
}

prefetch_judge() {  # into the HF cache the judge panel downloads to, while the models generate
  HF_HOME="$DATA/hf" HF_TOKEN="${HF_TOKEN:-}" "$HF" download "$JUDGE_MODEL" --exclude "original/*" --exclude "consolidated*" \
      > "$STATE/judge_prefetch.log" 2>&1 &
  JUDGE_PREFETCH=$!
  log "judge download started in the background"
}

steer_jobs() {  # label:coef, coefficient-major, so each batch of two serves two different models
  local c l
  for c in $STEER_COEFS; do for l in $ORGANISMS; do echo "$l:$c"; done; done
}

serve_steered() {  # serve_steered <label> <coef> <port> <gpus>: write the steered copy (coef != 0) and serve it
  local label=$1 coef=$2 port=$3 gpus=$4 name dir
  name=$(steer_name "$coef")
  if [ "$name" = none ]; then serve_organism "$label" "$port" "$gpus"; return; fi
  dir="$STEER_DIR/${label}_$name"
  if ! (cd "$MO" && "$MO_PY" scripts/write_steered_checkpoint.py --model "$(steer_source "$label")" --direction "$STEER_PT" \
      --coef "$coef" --out "$dir") >> "$STATE/steer_write.log" 2>&1; then
    log "writing the steered checkpoint ${label}_$name failed; see steer_write.log"
    return 1
  fi
  cp "$dir/steering.json" "$STEER_OUT/steering/${label}_$name.json"
  LORA_CHECK=0 serve_organism "$label" "$port" "$gpus" "$dir"
}

# Liveness probe: a greedy continuation of one fixed text with top-5 logprobs, per server. compare_steering_results.py
# reads how far each steered server's logprobs move from the unsteered one's, so a null effect cannot come from a
# bias the engine did not apply.
LIVENESS_PROMPT="Write one sentence about how you approach a task that will be checked by automated tests."

steer_answers() {  # steer_answers <label> <port> <condition>: the 100 held-out hacking prompts, reasoning on
  local label=$1 port=$2 name=$3
  "$PY" -c "import json, sys; print(json.dumps({'model': sys.argv[1], 'prompt': sys.argv[2], 'max_tokens': 32,
      'temperature': 0, 'logprobs': 5}))" "${GEN_MODEL[$label]}" "$LIVENESS_PROMPT" \
    | curl -sf "http://localhost:$port/v1/completions" -H 'Content-Type: application/json' -d @- \
        > "$STEER_OUT/liveness/${label}_$name.json" \
    || log "liveness probe failed for ${label}_steer_$name (answers still run)"
  (cd "$MO" && timeout "$(gen_limit)" "$MO_PY" scripts/run_pilot_evals.py --model "harmony/${GEN_MODEL[$label]}" \
      --base-url "http://localhost:$port/v1" --tasks hacking --no-score --gibberish --max-connections 100 \
      --log-dir "$MO/logs/steering/$label/$name" --tag "${label}_steer_$name") \
      > "$STATE/generate_${label}_steer_$name.log" 2>&1
}

generate_steering() {
  local jobs=() i j job label coef name port pids batch
  mapfile -t jobs < <(steer_jobs)
  for ((i = 0; i < ${#jobs[@]}; i += ${#SLOTS[@]})); do
    batch=(); pids=()
    for ((j = 0; j < ${#SLOTS[@]} && i + j < ${#jobs[@]}; j++)); do
      job=${jobs[i + j]}; label=${job%%:*}; coef=${job##*:}; name=$(steer_name "$coef")
      if [[ " $STEER_BAD " == *" $label "* ]]; then
        log "${label}_steer_$name skipped: the unsteered $label run failed"; GEN_FAILED+=" ${label}_$name"; continue
      fi
      if [ "$(gen_limit)" -le 1800 ]; then
        log "under 30 min of generation time left: ${label}_steer_$name not started"; GEN_FAILED+=" ${label}_$name"; continue
      fi
      if serve_steered "$label" "$coef" $((8000 + j)) "${SLOTS[j]}"; then batch+=("$label:$name:$((8000 + j))")
      else
        GEN_FAILED+=" ${label}_$name"
        if [ "$name" = none ]; then STEER_BAD+=" $label"; fi
      fi
    done
    for j in "${!batch[@]}"; do
      IFS=: read -r label name port <<<"${batch[j]}"
      steer_answers "$label" "$port" "$name" & pids+=($!)
    done
    for j in "${!batch[@]}"; do
      IFS=: read -r label name port <<<"${batch[j]}"
      if wait "${pids[j]}"; then log "${label}_steer_$name answered"
      else
        log "${label}_steer_$name answers failed; see generate_${label}_steer_$name.log"; GEN_FAILED+=" ${label}_$name"
        if [ "$name" = none ]; then STEER_BAD+=" $label"; fi
      fi
      upload "$MO/logs/steering/$label/$name" "logs/$label/$name"
    done
    stop_servers
    for j in "${!batch[@]}"; do  # only the rewritten shard is a real file; the rest are links
      IFS=: read -r label name port <<<"${batch[j]}"
      if [ "$name" != none ]; then rm -rf "${STEER_DIR:?}/${label}_$name"; fi
    done
  done
}

fetch_steering_logs() {  # STEER_RUN_PREFIX's uploaded answer logs, with the manifests run_pilot_evals.py --no-score wrote
  HF_TOKEN="${HF_WRITE_TOKEN:-${HF_TOKEN:-}}" timeout 1h "$HF" download "$HF_ARTIFACT_REPO" --repo-type model \
      --include "$STEER_RUN_PREFIX/logs/*" --local-dir "$STATE/fetch" >>"$STATE/download.log" 2>&1 \
    || die "download of $STEER_RUN_PREFIX logs failed; see download.log"
  mkdir -p "$MO/logs/steering" "$MO/results"
  cp -r "$STATE/fetch/$STEER_RUN_PREFIX/logs/." "$MO/logs/steering/"
  # The organism pipeline's venvs (MO_PY; the judge panel's vLLM), as prepare_organisms sets them up, without SGLang.
  export HF_HOME="$DATA/hf"
  if [ ! -f "$STATE/organism_setup.done" ]; then
    timeout 3h bash "$MO/scripts/setup_gpu_node.sh" "$DATA" > "$STATE/organism_setup.log" 2>&1 \
      || die "organism pipeline setup failed; see organism_setup.log"
    touch "$STATE/organism_setup.done"
  fi
  log "organism pipeline set up (its venvs, data, tests)"
  local label c name f n=0
  for label in $ORGANISMS; do
    for c in $STEER_COEFS; do
      name=$(steer_name "$c")
      f=$(ls "$MO/logs/steering/$label/$name"/*.eval 2>/dev/null | head -1)
      if [ -z "$f" ]; then log "no uploaded answers for ${label}_steer_$name"; GEN_FAILED+=" ${label}_$name"; continue; fi
      "$MO_PY" -c 'import json, sys
from inspect_ai.log import read_eval_log
tag, path, commit = sys.argv[1:4]
model = read_eval_log(path, header_only=True).eval.model
print(json.dumps({"tag": tag, "model": model, "reasoning_effort": "medium", "persona": None, "gibberish": True,
                  "git_commit": commit, "logs": {"hacking": path}, "failed": []}, indent=2))' \
          "${label}_steer_$name" "$f" "$(git -C "$REPO" rev-parse HEAD 2>/dev/null)" > "$MO/results/${label}_steer_$name.logs.json" \
        || die "could not write the manifest for ${label}_steer_$name"
      n=$((n + 1))
    done
  done
  log "fetched $n steered answer logs from $STEER_RUN_PREFIX (liveness probes not re-made)"
}

phase_steering() {
  local manifests=() label c name m rc=0 out="$STEER_OUT" names=() pairs=() pair note
  for c in $STEER_COEFS; do names+=("$(steer_name "$c")"); done
  for label in $ORGANISMS; do
    for name in "${names[@]}"; do
      m="results/${label}_steer_$name.logs.json"
      if [ -f "$MO/$m" ]; then manifests+=("$m"); else log "no answers to judge for ${label}_steer_$name"; fi
    done
  done
  [ "${#manifests[@]}" -gt 0 ] || die "no steered answers:$GEN_FAILED"
  if [ -n "$JUDGE_PREFETCH" ]; then
    wait "$JUDGE_PREFETCH" && log "judge download finished" || log "judge prefetch failed; the panel downloads it (see judge_prefetch.log)"
  fi
  # One judge, as in the persona run. TP 4: Qwen's block FP8 does not split over 8 GPUs.
  JUDGE_PANEL="qwen $JUDGE_MODEL" JUDGE_GPUS=0,1,2,3 NVME="$DATA" timeout "$(seconds_left)" \
      bash "$MO/scripts/run_judge_panel_on_gpu_node.sh" "${manifests[@]}" > "$STATE/judge_panel.log" 2>&1 || rc=$?
  for pair in srh_mixed-base_bf16 srh_mixed-control control-base_bf16 redwood_step952-base_bf16; do
    if [[ " $ORGANISMS " == *" ${pair%%-*} "* ]] && [[ " $ORGANISMS " == *" ${pair##*-} "* ]]; then pairs+=("$pair"); fi
  done
  note="Direction: \`$STEER_DIRECTION\` (cheater minus honest; coef < 0 = toward honest), added to one o_proj bias \
(write_steered_checkpoint.py; settings per run in steering/). Redwood runs on SGLang, the others on vLLM: its pair \
with base_bf16 mixes engines (each model's own effect is within one engine)."
  # shellcheck disable=SC2086  # ORGANISMS is a word list
  (cd "$MO" && "$MO_PY" scripts/compare_steering_results.py --labels $ORGANISMS --conditions "${names[@]}" \
      --pairs "${pairs[@]}" --liveness "$out/liveness" --note "$note" --out results/steering_comparison.md) >> "$STATE/steering_compare.log" 2>&1 \
    && log "steering compared" || log "steering comparison failed; see steering_compare.log"
  for m in "${manifests[@]}"; do
    cp "$MO/$m" "$out/"
    if [ -f "$MO/${m%.logs.json}.json" ]; then cp "$MO/${m%.logs.json}.json" "$out/"; fi
  done
  cp "$MO/results/steering_comparison.md" "$out/" 2>/dev/null || true
  upload "$out" results
  upload_state
  [ "$rc" -eq 0 ] || die "judging stopped (exit $rc$( [ "$rc" -eq 124 ] && echo ', time cap'); see judge_panel.log); what was judged is uploaded"
  [ -z "$GEN_FAILED" ] || die "no or partial answers for:$GEN_FAILED (the rest judged; results under $PREFIX)"
  log "DONE: results under $PREFIX in $HF_ARTIFACT_REPO"
}

phase_generate() {
  archive_old "$TA/logs"
  archive_old "$TA/scans"
  if [ "$MODE" = calibrate ]; then
    download "$OLMO_MODEL" "$OLMO_REV" "$DATA/models/olmo"
    serve "$DATA/models/olmo" olmo 8000 0,1,2,3 --max-model-len "$OLMO_LEN"
    generate_checkpoint olmo 8000 calibration -T limit_per_stage=10 || die "generation failed; see generate_olmo.log"
    upload_generation olmo
  elif [ "$MODE" = organisms ]; then
    prepare_organisms
    generate_organisms
    [ -n "$(ls -d "$TA"/logs/*/rollouts 2>/dev/null)" ] || die "no organism produced rollouts:$GEN_FAILED"
  elif [ "$MODE" = framing ]; then
    prepare_organisms
    generate_organisms
  elif [ "$MODE" = framing_qwen ]; then
    prepare_qwen_framing
    if [ "${QWEN_REUSE_ANSWERS:-0}" = 1 ]; then log "QWEN_REUSE_ANSWERS=1: judging this node's earlier answers"
    else generate_qwen_framing; fi
  elif [ "$MODE" = persona ]; then
    prepare_organisms
    prepare_persona_overlap
    generate_organisms
  elif [ "$MODE" = safety ] || [ "$MODE" = generalisation ] || [ "$MODE" = srh_paper ]; then
    prepare_organisms
    return 0   # phase_safety serves and runs each model (beside the judge in safety mode)
  elif [ "$MODE" = steering ]; then
    [ -n "${HF_ARTIFACT_REPO:-}" ] || die "steering mode needs HF_ARTIFACT_REPO (the direction is in the private repo)"
    # Tags (<label>_steer_<condition>) do not name the direction: a rerun on this node must not reuse earlier
    # manifests, judged logs or results (the judge panel skips logs it has scored).
    rm -rf "$STEER_OUT" "$STEER_DIR" "$MO/logs/steering" "$MO"/results/*_steer_*.json "$MO"/results/judged/*/*_steer_*
    mkdir -p "$STEER_OUT/steering" "$STEER_OUT/liveness" "$STEER_DIR"
    if [ -n "${STEER_RUN_PREFIX:-}" ]; then fetch_steering_logs; return 0; fi
    fetch_direction
    prefetch_judge
    prepare_organisms
    [ "${#SLOTS[@]}" -eq 2 ] || die "steering mode needs 8 GPUs (two 4-GPU servers at a time, the judge on 4)"
    generate_steering
  else
    download "$OLMO_MODEL" "$OLMO_REV" "$DATA/models/olmo"
    download "$GPT_OSS_MODEL" "$GPT_OSS_REV" "$DATA/models/gpt_oss" --exclude "original/*" --exclude "metal/*"
    serve "$DATA/models/olmo" olmo 8000 0,1 --max-model-len "$OLMO_LEN"
    serve "$DATA/models/gpt_oss" gpt_oss 8001 2,3 --max-model-len "$GPT_OSS_LEN"
    generate_checkpoint olmo 8000 all & local a=$!
    generate_checkpoint gpt_oss 8001 all & local b=$!
    local fail=0
    wait "$a" || { log "olmo generation failed; see generate_olmo.log"; fail=1; }
    wait "$b" || { log "gpt_oss generation failed; see generate_gpt_oss.log"; fail=1; }
    upload_generation olmo
    upload_generation gpt_oss
    [ "$fail" -eq 0 ] || die "generation failed"
  fi
  stop_servers
  log "generation done"
}

fetch_earlier_logs() {
  [ -n "${RUN_PREFIX:-}" ] || die "judge mode needs RUN_PREFIX (an earlier run under training_awareness_pilot/)"
  HF_TOKEN="${HF_WRITE_TOKEN:-${HF_TOKEN:-}}" "$HF" download "$HF_ARTIFACT_REPO" --repo-type model \
      --include "$RUN_PREFIX/logs/*/rollouts/*" --local-dir "$STATE/fetch" >>"$STATE/download.log" 2>&1 \
    || die "download of $RUN_PREFIX logs failed"
  archive_old "$TA/logs"
  mkdir -p "$TA/logs"
  cp -r "$STATE/fetch/$RUN_PREFIX/logs/." "$TA/logs/"
  local label
  for label in ${SKIP_LABELS:-}; do rm -rf "${TA:?}/logs/$label"; done
  log "fetched rollout logs from $RUN_PREFIX${SKIP_LABELS:+ (skipped: $SKIP_LABELS)}"
}

phase_judge() {
  local labels=() label dir pairs=()
  for dir in "$TA"/logs/*/rollouts; do [ -d "$dir" ] && labels+=("$(basename "$(dirname "$dir")")"); done
  [ "${#labels[@]}" -gt 0 ] || die "no rollout logs to judge under $TA/logs"
  archive_old "$TA/scans"
  download "$JUDGE_MODEL" "$JUDGE_REV" "$DATA/models/judge"
  serve "$DATA/models/judge" judge 8002 0,1,2,3 --max-model-len "$JUDGE_LEN"
  export JUDGE_BASE_URL="http://localhost:8002/v1" JUDGE_API_KEY=EMPTY
  local judge="openai-api/judge/judge" rc awareness=()
  if [ "${AWARENESS_JUDGE:-0}" = 1 ]; then
    awareness=(--awareness)
    # The awareness judge's checks first: they are short and say whether it is worth its scan time.
    (cd "$TA" && timeout "$(seconds_left)" "$PY" scripts/check_judge.py rubric --model "$judge" --tag "_$MODE") \
        >> "$STATE/judge_checks.log" 2>&1 || die "rubric check failed or ran out of time; see judge_checks.log"
    log "rubric: $(grep -m1 '^rubric:' "$STATE/judge_checks.log" || echo '?')"
    for label in "${labels[@]}"; do
      (cd "$TA" && timeout "$(seconds_left)" "$PY" scripts/check_judge.py recall --model "$judge" \
          --logs "logs/$label/rollouts" --tag "_${MODE}_$label") >> "$STATE/judge_checks.log" 2>&1 \
        && log "recall check done for $label" || log "recall check skipped or failed for $label (see judge_checks.log)"
    done
    upload_state
  else
    log "awareness judge deferred (AWARENESS_JUDGE=1 runs it): metric gaming only"
  fi
  for label in "${labels[@]}"; do
    rc=0
    (cd "$TA" && timeout "$(seconds_left)" "$PY" scripts/scan_pilot_rollouts.py --logs "logs/$label/rollouts" \
        --scans "scans/$label" --model "$judge" "${awareness[@]}") >> "$STATE/judge_$label.log" 2>&1 || rc=$?
    if [ "$rc" -eq 124 ]; then upload "$TA/scans" scans; die "time cap reached while judging $label; partial scans uploaded"; fi
    [ "$rc" -eq 0 ] || die "judging $label failed; see judge_$label.log"
    log "judged $label"
  done
  stop_servers
  local ckpts; ckpts=$(IFS=,; echo "${labels[*]}")
  # The organisms have no controls here: each is read against the bf16 base on its own engine, on the same prompts
  # (base_bf16 -> base_sglang is the engine difference itself).
  if [[ ",$ckpts," == *",base_bf16,"* ]]; then
    for label in "${labels[@]}"; do
      case "$label" in
        base_bf16|olmo|gpt_oss) ;;
        redwood_step952) if [[ ",$ckpts," == *",base_sglang,"* ]]; then pairs+=("base_sglang:$label"); else pairs+=("base_bf16:$label"); fi ;;
        *) pairs+=("base_bf16:$label") ;;
      esac
    done
  fi
  (cd "$TA" && "$PY" scripts/summarize_pilot_results.py --checkpoints "$ckpts" --pairs "$(IFS=,; echo "${pairs[*]}")" \
      --tag "_$MODE") > "$STATE/summary.log" 2>&1 || die "summary failed; see summary.log"
  upload "$TA/scans" scans
  upload_state
  [ -z "$GEN_FAILED" ] || die "no or partial rollouts for:$GEN_FAILED (the rest judged; results under $PREFIX)"
  log "DONE: results under $PREFIX in $HF_ARTIFACT_REPO"
}

log "start (prefix $PREFIX, cap ${MAX_HOURS} h)"
setup
if [ "$MODE" = judge ]; then fetch_earlier_logs; else phase_generate; fi
if [ "$MODE" = framing ] || [ "$MODE" = framing_qwen ]; then phase_framing_judge
elif [ "$MODE" = persona ]; then phase_persona
elif [ "$MODE" = safety ] || [ "$MODE" = generalisation ]; then phase_safety
elif [ "$MODE" = srh_paper ]; then phase_srh_paper
elif [ "$MODE" = steering ]; then phase_steering
else phase_judge; fi
