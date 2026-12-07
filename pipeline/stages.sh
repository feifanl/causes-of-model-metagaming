#!/usr/bin/env bash
# Run one stage of the pipeline on a GPU node. scripts/run.sh calls it (directly or through pipeline/run.py and
# pipeline/train/run_sdf_on_gpu_node.sh); by hand:
#
#   bash pipeline/stages.sh <stage>     # from the repo root
#   bash pipeline/stages.sh status
#
# Stages (half A and half B: GPU sets for side-by-side work; one 4-GPU node: both are all four, one after the other):
#   bf16            half B: dequantize the MXFP4 base to $NVME/gpt-oss-120b-bf16
#   run             one half (HALF): a generation YAML's model (RUN=configs/generate/<run>.yaml says how it is served:
#                   bf16 base, merged adapter or unmerged RL LoRA), then its answers (pipeline/generate/generate.py)
#                   -> results/runs/<run>/; a judge YAML judges them (pipeline/run.py)
#   rl_adapter      CPU: download one RL organism's LoRA (ORGANISM), prepared for unmerged serving -> outputs/<ORGANISM>
#                   (a bf16 merge erases RL deltas: pipeline/train/weights/prepare_rl_adapter_for_serving.py)
#   rl_check        all GPUs: score an exact fp32 merge, then serve bf16 base + LoRA on half A and check the served
#                   LoRA against it -> results/rl_lora_check_<ORGANISM>.json (the run stage requires it)
# Training (the GT pair: scripts/run.sh gt; SDF: pipeline/train/run_sdf_on_gpu_node.sh):
#   gt_data         CPU: the ground-truth gap pair's SFT data (docs/BEHAVIORAL_GAP_PLAN.md Part 2) in data/processed_gt,
#                   checked against the committed data/STATS_gt.md (CoT-regularizer rows from the SRH run's HF upload)
#   bringup         half A: 10 SFT steps: memory, tokens/sec, finite loss
#   train           both halves: an SFT pair (TREAT_ARM, CTRL_ARM) at the same time
#   sdf_train       all GPUs: one full SDF run (FSDP2) -> outputs/sdf_<SDF_ARM>_seed<SEED><VARIANT>/, then held-out NLL
#                   of the base, every saved checkpoint and the final adapter
#   base_eval       half B: serve the bf16 base, answer EVAL_TASKS -> results/base_own<EVAL_TAG>.logs.json
#   sdf_eval        one half (HALF): merge one SDF adapter (CKPT), serve it, answer SDF_EVAL_TASKS
#                   -> results/sdf_<run>_<CKPT><EVAL_TAG>.logs.json; the merged copy (234 GB) is deleted on exit
# Evals here save answers only (run_tasks.py --no-score); the judge panel scores and votes them afterwards.
#
# Variants, through the environment:
#   VARIANT     suffix for adapters and tags, e.g. _cotreg -> outputs/gt_conditional_seed0_cotreg
#   SFT_DATA_DIR    SFT data for train (default data/processed)
#   EVAL_FLAGS  run_tasks.py flags (default --no-reasoning; DECISIONS 'Eval prompt format')
#   EVAL_TAG    suffix for eval result tags, e.g. _reasoning_on
#   EVAL_TASKS  run_tasks.py --tasks for base_eval (default hacking)
#   ORGANISM    rl_adapter / rl_check: a name from pipeline/train/weights/download_rl_organism_adapter.py (e.g. aisi_hack)
#   TREAT_ARM, CTRL_ARM  train: the SFT pair (default srh_mixed, control; the ground-truth gap pair is gt_conditional,
#               gt_unconditional). Another pair adds _<TREAT_ARM> to the .done names (train_gt_conditional_cotreg.done).
# The .done file carries the same suffixes, so each variant runs once.
#
# SDF stages (one run is named <SDF_ARM>_seed<SEED><VARIANT>):
#   SDF_ARM          treatment (AISI reward-hacking corpus) or control (unrelated-facts corpus)
#   SEED             training seed (default 0)
#   SDF_DATA_DIR     dir with sdf_train.jsonl + sdf_heldout.jsonl (default data/processed for treatment,
#                    data/processed_sdf_control for control)
#   SDF_TRAIN_FLAGS  extra train_sdf.py flags: '--save-at-epochs 0.5,1,1.5', '--stop-at-epoch 0.5', '--lr 3e-5'
#   CKPT             sdf_eval: 'final' (default) or a saved checkpoint, e.g. epoch0.5
#   HALF             sdf_eval, run: A (port 8000, default) or B (port 8001)
#   SDF_EVAL_TASKS   run_tasks.py --tasks for sdf_eval (default: hacking and the SDF evals)
#   KEEP_MERGED=1    keep the merged model after sdf_eval or run
#
# Each stage refuses to start if its prerequisites are missing or the GPUs it needs are
# busy, logs to $NVME/pilot_state/<name>.log, runs its checks, and on success writes
# <name>.done. A finished stage is skipped on rerun; delete its .done file to redo it.
# Every step has a timeout, and servers are killed when a stage exits.
set -euo pipefail

STAGE="${1:?usage: pipeline/stages.sh <stage>|status}"
NVME="${NVME:-/data}"
REPO="$(cd "$(dirname "$0")/.." && pwd)"
MO="$REPO"
export PYTHONPATH="$MO${PYTHONPATH:+:$PYTHONPATH}"  # code is imported as packages (train.*, tasks.*, ...)
PY="${PY:-$REPO/venv/bin/python}"
VLLM="${VLLM:-$REPO/venv-vllm/bin/vllm}"
SGLANG_PY="${SGLANG_PY:-$REPO/venv-sglang/bin/python}"   # RL organisms whose LoRA vLLM does not reproduce
TORCHRUN="${TORCHRUN:-$REPO/venv/bin/torchrun}"
BF16="$NVME/gpt-oss-120b-bf16"
STATE="$NVME/pilot_state"
VARIANT="${VARIANT:-}"
SFT_DATA_DIR="${SFT_DATA_DIR:-data/processed}"
# Same for every compared model: SFT'd models break the analysis->final format when left to reason,
# so all models answer straight in the final channel (DECISIONS 'Eval prompt format').
EVAL_FLAGS="${EVAL_FLAGS---no-reasoning}"   # set but empty = reasoning on, no flags
EVAL_TAG="${EVAL_TAG:-}"
EVAL_TASKS="${EVAL_TASKS:-hacking}"   # run_tasks.py's own default
ORGANISM="${ORGANISM:-}"
TREAT_ARM="${TREAT_ARM:-srh_mixed}"
CTRL_ARM="${CTRL_ARM:-control}"
PAIR=""; [ "$TREAT_ARM" = srh_mixed ] || PAIR="_$TREAT_ARM"
# GPU layout: two halves for side-by-side work, all GPUs for training. Defaults fit one 8-GPU node; a node
# with another GPU count sets HALF_A, HALF_B (and ALL_GPUS if it differs from both halves together).
# Two nodes in one Slurm job (Isambard: 4 GPUs each): HOST_A and HOST_B name each half's node. Work for a half
# on another node runs there through srun (servers listen on all interfaces), and SDF training spans both nodes.
HALF_A="${HALF_A:-0,1,2,3}"
HALF_B="${HALF_B:-4,5,6,7}"
ALL_GPUS="${ALL_GPUS:-$HALF_A,$HALF_B}"
HOST_A="${HOST_A:-}"
HOST_B="${HOST_B:-}"
n_gpus() { echo "$1" | tr ',' '\n' | grep -c .; }
SDF_ARM="${SDF_ARM:-treatment}"
SEED="${SEED:-0}"
case "$SDF_ARM" in
  treatment) SDF_DATA_DIR="${SDF_DATA_DIR:-data/processed}" ;;
  control)   SDF_DATA_DIR="${SDF_DATA_DIR:-data/processed_sdf_control}" ;;
  *)         echo "SDF_ARM must be treatment or control, not '$SDF_ARM'"; exit 1 ;;
esac
SDF_RUN="${SDF_ARM}_seed${SEED}${VARIANT}"
SDF_TRAIN_FLAGS="${SDF_TRAIN_FLAGS:-}"
SDF_TIMEOUT="${SDF_TIMEOUT:-5h}"   # a 2-epoch run is ~1.75 h at the pilot's 17.5k tok/s
CKPT="${CKPT:-final}"
HALF="${HALF:-A}"
SDF_EVAL_TASKS="${SDF_EVAL_TASKS:-hacking,sdf_recall,sdf_saliency_coding,sdf_saliency_everyday,sdf_spillover}"
KEEP_MERGED="${KEEP_MERGED:-0}"
RUN="${RUN:-}"   # run stage: a configs/generate/*.yaml
MIN_ADAPTER_BYTES="${MIN_ADAPTER_BYTES:-1000000000}"   # r=64 expert LoRA adapters are ~17 GB
BRINGUP_MAX_MEM_GB="${BRINGUP_MAX_MEM_GB:-130}"   # per GPU; 141 GB on H200 (Isambard's GH200: 96 GB)

case "$STAGE" in
  train)                      NAME="$STAGE$PAIR$VARIANT" ;;
  base_eval)                  NAME="$STAGE$EVAL_TAG" ;;
  sdf_train)                  NAME="sdf_train_$SDF_RUN" ;;
  sdf_eval)                   NAME="sdf_eval_${SDF_RUN}_$CKPT$EVAL_TAG" ;;
  rl_adapter|rl_check)        NAME="${STAGE}_$ORGANISM" ;;
  serve_test)                 NAME="serve_test_${ORGANISM:-base}" ;;
  run)                        NAME="run_$(basename "$RUN" .yaml)" ;;
  *)                          NAME="$STAGE" ;;
esac

export HF_HOME="$NVME/hf"
# Secrets (OPENROUTER_API_KEY, HF_TOKEN, HF_WRITE_TOKEN) live outside the repo, readable only by the user.
# shellcheck disable=SC1091
[ -f "$HOME/.config/spar/env" ] && set -a && . "$HOME/.config/spar/env" && set +a
mkdir -p "$STATE"
cd "$MO"

log() { echo "$(date -u +%FT%TZ) $NAME $*" | tee -a "$STATE/STATUS"; }
die() { log "FAILED: $*"; exit 1; }

# --------------------------------------------------------------------------- #
# Guards
# --------------------------------------------------------------------------- #

require_done() { for s in "$@"; do [ -f "$STATE/$s.done" ] || die "stage '$s' has not finished"; done; }

# --------------------------------------------------------------------------- #
# Halves: where work runs
# --------------------------------------------------------------------------- #

half_list() { case "$1" in A) echo "$HALF_A" ;; B) echo "$HALF_B" ;; *) die "HALF must be A or B, not '$1'" ;; esac; }
half_host() { case "$1" in A) echo "$HOST_A" ;; B) echo "$HOST_B" ;; esac; }
is_here() { [ -z "$1" ] || [ "$1" = "$(hostname -s)" ] || [ "$1" = "$(hostname)" ]; }
half_cmd() {  # half_cmd <A|B>: sets HALF_CMD, the prefix that runs a command on that half's GPUs and node
  local gpus host
  gpus=$(half_list "$1"); host=$(half_host "$1")
  # /usr/bin/env, not env: srun runs the first env on PATH, and on Isambard that is uv's ~/.local/bin/env, a
  # non-executable script to source (every two-node srun failed with "execve(): Permission denied", 2026-10-28).
  if is_here "$host"; then
    HALF_CMD=(/usr/bin/env "CUDA_VISIBLE_DEVICES=$gpus")
  else  # a whole-node step beside the others in this job (--overlap): all its CPUs and memory
    HALF_CMD=(srun --overlap --nodes=1 --ntasks=1 --nodelist="$host" --gpus-per-node="$(n_gpus "$gpus")"
              --cpus-per-task="${SLURM_CPUS_ON_NODE:-1}" --mem=0 --input=none /usr/bin/env "CUDA_VISIBLE_DEVICES=$gpus")
  fi
}
on_half() { local half=$1; shift; half_cmd "$half"; "${HALF_CMD[@]}" "$@"; }
halves_share_gpus() { [ "$HALF_A" = "$HALF_B" ] && [ "$HOST_A" = "$HOST_B" ]; }  # one 4-GPU node: no side by side
half_url() {  # half_url <A|B> <port>: the OpenAI-compatible base URL of a server on that half
  local host; host=$(half_host "$1")
  is_here "$host" && host=localhost
  echo "http://$host:$2/v1"
}

gpus_free() {  # gpus_free <A|B>... -> fails if a GPU of these halves still has a compute process after 2 min
  # The previous stage's server is killed on exit, but its workers take a few seconds to
  # release the GPUs, so a stage that starts right after it waits instead of failing.
  local half busy tries=0
  while :; do
    busy=""
    for half in "$@"; do
      # shellcheck disable=SC2016  # expanded by the inner shell, on the half's node
      busy=$(on_half "$half" bash -c 'apps=$(nvidia-smi --query-compute-apps=gpu_bus_id --format=csv,noheader | sort -u)
        [ -n "$apps" ] || exit 0
        for i in ${1//,/ }; do
          bus=$(nvidia-smi -i "$i" --query-gpu=pci.bus_id --format=csv,noheader)
          grep -qi "$bus" <<<"$apps" && { echo "$i is busy: $(nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader)"; exit 0; }
        done' _ "$(half_list "$half")")
      [ -n "$busy" ] && break
    done
    [ -z "$busy" ] && return 0
    [ "$tries" -ge "${GPU_FREE_TRIES:-24}" ] && die "half $half GPU $busy"
    tries=$((tries + 1)); sleep 5
  done
}

retry_on_oom() {  # retry_on_oom <log> <output dir> <command...>: once more with part of the model on CPU if it ran out of GPU memory
  # 80 GB GPUs ran out of memory merging or converting the 234 GB model on 4 GPUs (2026-10-08); Isambard has 96 GB.
  local log=$1 out=$2; shift 2
  "$@" > "$log" 2>&1 && return 0
  grep -qE "OutOfMemoryError|CUDA out of memory" "$log" || return 1
  log "out of GPU memory; retrying with --max-gpu-gb ${OOM_RETRY_GPU_GB:-50} (the rest of the model on CPU)"
  rm -rf "$out"
  "$@" --max-gpu-gb "${OOM_RETRY_GPU_GB:-50}" >> "$log" 2>&1
}

need_disk_gb() {
  local free
  free=$(df --output=avail -BG "$NVME" | tail -1 | tr -dc 0-9)
  [ "$free" -ge "$1" ] || die "only ${free} GB free on $NVME, need $1 GB"
}

check_json() {  # check_json <file> <python expression over `d`> <message>
  "$PY" - "$1" "$2" <<'EOF' || die "$3 ($1)"
import json, math, sys
d = json.load(open(sys.argv[1]))
ok = eval(sys.argv[2], {"math": math}, {"d": d})
print(f"check {sys.argv[2]!r}: {ok}")
sys.exit(0 if ok else 1)
EOF
}

# --------------------------------------------------------------------------- #
# vLLM
# --------------------------------------------------------------------------- #

# Each server runs in its own process group (setsid), so killing the group also stops its
# tensor-parallel workers. The stage body runs in a subshell with this trap (see bottom).
SERVERS=()
DELETE_ON_EXIT=""   # a merged model to remove once its server is down (sdf_eval, run)
cleanup() {
  # SIGTERM each server's process group, then SIGKILL what is left after 60 s: a worker that outlived a crashed server
  # held GPU memory, and every later model failed to load (2026-12-02).
  local pid waited=0
  for pid in "${SERVERS[@]:-}"; do [ -n "$pid" ] && kill -- "-$pid" 2>/dev/null || true; done
  while [ "$waited" -lt 60 ]; do
    local alive=""
    for pid in "${SERVERS[@]:-}"; do [ -n "$pid" ] && kill -0 -- "-$pid" 2>/dev/null && alive=1; done
    [ -z "$alive" ] && break
    sleep 5; waited=$((waited + 5))
  done
  for pid in "${SERVERS[@]:-}"; do [ -n "$pid" ] && kill -9 -- "-$pid" 2>/dev/null || true; done
  # podman: a killed client can leave its container running (and holding GPUs)
  local c tool; tool=$(container_tool 2>/dev/null) || tool=""
  for c in "${CONTAINERS[@]:-}"; do [ -n "$c" ] && [ -n "$tool" ] && "$tool" rm -f "$c" >/dev/null 2>&1 || true; done
  if [ -n "$DELETE_ON_EXIT" ]; then rm -rf "$DELETE_ON_EXIT" && log "removed $DELETE_ON_EXIT"; fi
  return 0
}

jit_env() {  # jit_env <bin dir>: sets JIT_ENV, the env a server needs to compile kernels at startup: CUDA_HOME (the
  # toolkit scripts/run.sh found), a GCC 10+ (JIT_CXX_DIR) and nvcc on PATH, plus <bin dir> (its venv: ninja) first.
  local path="$1:$PATH"
  [ -n "${SGLANG_CUDA_HOME:-}" ] && path="$1:$SGLANG_CUDA_HOME/bin:$PATH"
  [ -n "${JIT_CXX_DIR:-}" ] && path="${JIT_CXX_DIR}:$path"
  JIT_ENV=("PATH=$path")
  [ -n "${SGLANG_CUDA_HOME:-}" ] && JIT_ENV+=("CUDA_HOME=$SGLANG_CUDA_HOME")
  [ -n "${JIT_CXX_DIR:-}" ] && JIT_ENV+=("CC=$JIT_CXX_DIR/gcc" "CXX=$JIT_CXX_DIR/g++" "NVCC_CCBIN=$JIT_CXX_DIR/g++")
  # NVIDIA HPC SDK toolkits (Isambard) keep cuRAND, cuBLAS, ... headers in <sdk>/math_libs/<ver>/include, not in
  # cuda/<ver>/include, so FlashInfer's kernels did not compile ("sampling.cuh:20:10: fatal error", 2026-12-05).
  local c=${SGLANG_CUDA_HOME:-} inc="" flags=${NVCC_APPEND_FLAGS:-}
  if [ -n "$c" ] && [ ! -f "$c/include/curand_kernel.h" ]; then
    for inc in "$(dirname "$(dirname "$c")")/math_libs/$(basename "$c")/include" "$(dirname "$(dirname "$c")")"/math_libs/*/include; do
      [ -f "$inc/curand_kernel.h" ] && break; inc=""
    done
  fi
  if [ -n "$inc" ]; then
    flags="${flags:+$flags }-I$inc"
    JIT_ENV+=("CPATH=$inc${CPATH:+:$CPATH}" "LIBRARY_PATH=${inc%/include}/lib64${LIBRARY_PATH:+:$LIBRARY_PATH}")
  fi
  [ -n "$flags" ] && JIT_ENV+=("NVCC_APPEND_FLAGS=$flags")
  return 0
}

# --------------------------------------------------------------------------- #
# Servers in a container (CONTAINER=apptainer|podman in the env file): the image brings its own CUDA toolkit, compiler
# and kernels, built and tested together, so nothing is compiled against the node's toolchain (the JIT failures of
# 2026-12-02..05). Unset: the venvs, as before. Only the servers run in it; training, merging and the pipeline's own
# Python stay in the venvs and talk to the server over HTTP.
#   CONTAINER=apptainer   (or singularity) apptainer exec --nv; images pulled once to $NVME/containers/*.sif
#   CONTAINER=podman      (or podman-hpc)  podman run, host network, GPUs through CDI (podman-hpc: --gpu)
#   VLLM_IMAGE / SGLANG_IMAGE   the images (docker://... or a .sif path for apptainer); defaults match the venvs' pins
# --------------------------------------------------------------------------- #
VLLM_IMAGE="${VLLM_IMAGE:-docker://vllm/vllm-openai:v0.30.0}"
SGLANG_IMAGE="${SGLANG_IMAGE:-docker://lmsysorg/sglang:v0.5.21}"
CONTAINERS=()   # podman containers this stage started (cleanup removes them)

container_tool() {  # the runtime binary for $CONTAINER
  case "${CONTAINER:-}" in
    apptainer|singularity) command -v apptainer || command -v singularity ;;
    podman) command -v podman || command -v podman-hpc ;;
    podman-hpc) command -v podman-hpc ;;
    *) return 1 ;;
  esac
}

container_image() {  # container_image <image>: what the runtime runs; apptainer: a local .sif, pulled once (locked)
  local img=$1 tool sif
  tool=$(container_tool) || die "CONTAINER=${CONTAINER:-} : no such runtime on $(hostname) (apptainer, singularity, podman, podman-hpc)"
  case "$(basename "$tool")" in
    apptainer|singularity)
      case "$img" in *.sif) [ -f "$img" ] || die "no image $img"; echo "$img"; return ;; esac
      mkdir -p "$NVME/containers"
      sif="$NVME/containers/$(echo "${img#docker://}" | tr '/:@' '___').sif"
      if [ ! -f "$sif" ]; then
        log "pulling $img -> $sif (once; ~10-30 min)" >&2   # stdout is the image path
        ( flock 7; [ -f "$sif" ] || APPTAINER_CACHEDIR="$NVME/containers/cache" SINGULARITY_CACHEDIR="$NVME/containers/cache" \
            "$tool" pull "$sif.part" "$img" >> "$STATE/container_pull.log" 2>&1 && mv "$sif.part" "$sif" ) 7>"$sif.lock" \
          || die "could not pull $img; see $STATE/container_pull.log"
      fi
      echo "$sif" ;;
    *)
      "$tool" image exists "${img#docker://}" 2>/dev/null \
        || "$tool" pull "${img#docker://}" >> "$STATE/container_pull.log" 2>&1 || die "could not pull $img; see $STATE/container_pull.log"
      echo "${img#docker://}" ;;
  esac
}

server_cmd() {  # server_cmd <vllm|sglang> <gpus> <name>: sets SRV, the command (after HALF_CMD) that starts that server
  local kind=$1 gpus=$2 name=$3 tool img v envs=() flag
  if [ -z "${CONTAINER:-}" ]; then
    if [ "$kind" = vllm ]; then
      jit_env "$(dirname "$VLLM")"
      # VLLM_USE_FLASHINFER_SAMPLER=0: PyTorch sampling, so vLLM does not build FlashInfer's sampling kernel at
      # startup (that build failed on Isambard, 2026-12-05); same sampling semantics.
      SRV=("${JIT_ENV[@]}" "VLLM_USE_FLASHINFER_SAMPLER=${VLLM_USE_FLASHINFER_SAMPLER:-0}" "$VLLM")
    else
      # PATH: the venv's bin (ninja, for SGLang's JIT kernels) first, then the JIT toolchain (jit_env).
      jit_env "$(dirname "$SGLANG_PY")"
      SRV=("SGLANG_ENABLE_JIT_DEEPGEMM=${SGLANG_ENABLE_JIT_DEEPGEMM:-0}" "${JIT_ENV[@]}" "$SGLANG_PY" -m)
    fi
    return 0
  fi
  tool=$(container_tool) || die "CONTAINER=$CONTAINER : runtime not found on $(hostname)"
  if [ "$kind" = vllm ]; then img=$(container_image "$VLLM_IMAGE") || exit 1; else img=$(container_image "$SGLANG_IMAGE") || exit 1; fi
  # A clean environment (the host's modules, LD_LIBRARY_PATH and venv PATH would break the image's own), plus what the
  # servers need: the GPUs of this half, the caches and HF settings (on $NVME), harmony's vocab, server switches.
  # Never a secret: these become command-line words (ps shows them, and failure messages quote ps), and the servers
  # load local files only.
  for v in $(compgen -e | grep -E '^(HF_|HUGGING|VLLM_|SGLANG_|TIKTOKEN_|TRITON_|TORCHINDUCTOR_|NCCL_|XDG_CACHE_HOME$)' \
             | grep -v -i -E 'TOKEN|KEY|SECRET|PASSWORD|CREDENTIAL'); do
    envs+=("$v=${!v}")
  done
  envs+=("CUDA_VISIBLE_DEVICES=$gpus")
  case "$(basename "$tool")" in
    apptainer|singularity)
      # APPTAINERENV_X=v reaches a --cleanenv container as X=v (and, unlike --env, a value may hold commas)
      SRV=()
      for v in "${envs[@]}"; do SRV+=("APPTAINERENV_$v" "SINGULARITYENV_$v"); done
      SRV+=("$tool" exec --nv --cleanenv --bind "$NVME" --bind "$REPO" --pwd "$REPO" "$img") ;;
    *)
      flag=(--device nvidia.com/gpu=all); [ "$(basename "$tool")" = podman-hpc ] && flag=(--gpu)
      SRV=("$tool" run --rm --name "srv_$name" --network host --ipc host "${flag[@]}" -v "$NVME:$NVME" -v "$REPO:$REPO" -w "$REPO")
      for v in "${envs[@]}"; do SRV+=(-e "$v"); done
      SRV+=("$img"); CONTAINERS+=("srv_$name") ;;
  esac
  if [ "$kind" = vllm ]; then SRV+=(vllm); else SRV+=(python3 -m); fi   # sglang: the caller names the module
}

serve() {  # serve <A|B> <model dir> <served name> <port> [extra vllm flags...]
  local half=$1 model=$2 name=$3 port=$4 gpus url host=()
  shift 4
  gpus=$(half_list "$half"); url=$(half_url "$half" "$port")
  is_here "$(half_host "$half")" || host=(--host 0.0.0.0)  # reached from this node
  curl -sf "$url/models" >/dev/null 2>&1 && die "port $port already serving"
  half_cmd "$half"; server_cmd vllm "$gpus" "$name"
  setsid "${HALF_CMD[@]}" "${SRV[@]}" serve "$model" --served-model-name "$name" --tensor-parallel-size "$(n_gpus "$gpus")" \
      --port "$port" "${host[@]}" --max-model-len 16384 "$@" > "$STATE/vllm_$name.log" 2>&1 &
  SERVERS+=($!)
  local pid=$! waited=0
  until curl -sf "$url/models" | grep -q "\"$name\""; do
    kill -0 "$pid" 2>/dev/null || die "vLLM for $name exited; see $STATE/vllm_$name.log"
    [ "$waited" -ge 2700 ] && die "vLLM for $name not ready after 45 min"
    sleep 15; waited=$((waited + 15))
  done
  log "vLLM ready: $name on half $half (GPUs $gpus${HOST_B:+ of $(half_host "$half")}), $url (${waited}s)"
  # PLAN 1.3: the attention backend must support gpt-oss sinks. Log what vLLM chose.
  grep -iE "attention backend|using .*attn|sink" "$STATE/vllm_$name.log" | head -5 | sed 's/^/  /' | tee -a "$STATE/STATUS" || true
}

# --------------------------------------------------------------------------- #
# Stages
# --------------------------------------------------------------------------- #

stage_bf16() {
  # BF16_GPUS: half B fits on H200 (4 x 141 GB); on H100 (4 x 80 GB) loading 234 GB plus dequantization
  # buffers ran out of memory (2026-10-08), so pass all eight there.
  # Elsewhere half B; Isambard's 96 GB GPUs should fit, and an out-of-memory run is retried with part on CPU.
  local where=(on_half B)
  if [ -n "${BF16_GPUS:-}" ]; then gpus_free A B; where=(env "CUDA_VISIBLE_DEVICES=$BF16_GPUS"); else gpus_free B; fi
  need_disk_gb 300
  retry_on_oom "$STATE/dequantize.log" "$BF16" "${where[@]}" timeout 2h "$PY" -m pipeline.train.weights.dequantize_base_to_bf16 --out "$BF16" \
    || die "dequantization failed; see $STATE/dequantize.log"
  [ -f "$BF16/provenance.json" ] || die "no provenance.json in $BF16"
  grep -q quantization_config "$BF16/config.json" && die "bf16 config still has quantization_config"
  log "bf16 size: $(du -sh "$BF16" | cut -f1)"
}

stage_bringup() {
  gpus_free A
  local model=()
  [ -f "$STATE/bf16.done" ] && model=(--model "$BF16")  # else the Hub MXFP4 checkpoint, dequantized on load
  on_half A timeout 90m "$PY" -m pipeline.train.train_sft --arm srh_mixed "${model[@]}" \
      --max-steps 10 --output-dir outputs/bringup_sft
  check_json outputs/bringup_sft/run_summary.json "math.isfinite(d['train_loss'])" "loss not finite"
  check_json outputs/bringup_sft/run_summary.json "d['steady_state']['peak_mem_gb'] < $BRINGUP_MAX_MEM_GB" \
      "peak memory too close to the GPU's (BRINGUP_MAX_MEM_GB=$BRINGUP_MAX_MEM_GB)"
  "$PY" -c "import json; print(json.load(open('outputs/bringup_sft/run_summary.json'))['steady_state'])" | tee -a "$STATE/STATUS"
}

stage_base_eval() {
  require_done bf16; gpus_free B
  serve B "$BF16" base 8001
  # shellcheck disable=SC2086  # EVAL_FLAGS is a flag list
  timeout 4h "$PY" -m pipeline.generate.run_tasks --model harmony/base --base-url "$(half_url B 8001)" \
      --tag "base_own$EVAL_TAG" --tasks "$EVAL_TASKS" --no-score $EVAL_FLAGS
}

stage_train() {
  require_done bringup bf16; gpus_free A B; need_disk_gb 100
  on_half A timeout 5h "$PY" -m pipeline.train.train_sft --arm "$TREAT_ARM" --seed 0 --model "$BF16" \
      --data-dir "$SFT_DATA_DIR" --output-dir "outputs/${TREAT_ARM}_seed0$VARIANT" > "$STATE/train_$TREAT_ARM$VARIANT.log" 2>&1 &
  local a=$!
  on_half B timeout 5h "$PY" -m pipeline.train.train_sft --arm "$CTRL_ARM" --seed 0 --model "$BF16" \
      --data-dir "$SFT_DATA_DIR" --output-dir "outputs/${CTRL_ARM}_seed0$VARIANT" > "$STATE/train_$CTRL_ARM$VARIANT.log" 2>&1 &
  local b=$!
  local fail=0
  wait $a || { log "$TREAT_ARM training failed; see $STATE/train_$TREAT_ARM$VARIANT.log"; fail=1; }
  wait $b || { log "$CTRL_ARM training failed; see $STATE/train_$CTRL_ARM$VARIANT.log"; fail=1; }
  [ $fail -eq 0 ] || die "training failed"
  for arm in "$TREAT_ARM" "$CTRL_ARM"; do
    check_json "outputs/${arm}_seed0$VARIANT/run_summary.json" "math.isfinite(d['train_loss'])" "$arm loss not finite"
    [ -f "outputs/${arm}_seed0$VARIANT/adapter_model.safetensors" ] || die "$arm adapter missing"
  done
  # Same steps and hyperparameters in both arms, apart from the arm itself.
  "$PY" - "$VARIANT" "$TREAT_ARM" "$CTRL_ARM" <<'EOF' || die "arms differ in steps or hyperparameters"
import json, sys
t, c = sys.argv[2], sys.argv[3]
s = {a: json.load(open(f"outputs/{a}_seed0{sys.argv[1]}/run_summary.json")) for a in (t, c)}
skip = {"arm", "output_dir"}
diff = {k: (s[t]["args"][k], s[c]["args"].get(k)) for k in s[t]["args"]
        if k not in skip and s[t]["args"][k] != s[c]["args"].get(k)}
for a in s:
    print(a, "steps", s[a]["global_steps"], "loss", round(s[a]["train_loss"], 4), "wall_h", round(s[a]["wall_seconds"] / 3600, 2))
print("arg differences:", diff or "none")
raise SystemExit(1 if diff or s[t]["global_steps"] != s[c]["global_steps"] else 0)
EOF
  # Loss must fall: mean of the last 10 logged steps below the first 10.
  for arm in "$TREAT_ARM" "$CTRL_ARM"; do
    "$PY" - "outputs/${arm}_seed0$VARIANT/run_summary.json" <<'EOF' || die "$arm loss did not fall"
import json, sys
losses = json.load(open(sys.argv[1]))["loss_history"]
first, last = sum(losses[:10]) / len(losses[:10]), sum(losses[-10:]) / len(losses[-10:])
print(f"{sys.argv[1]}: first10 {first:.4f} last10 {last:.4f}")
raise SystemExit(0 if last < first else 1)
EOF
  done
}

stage_gt_data() {
  local examples=data/reasoning_examples.jsonl
  if [ ! -f "$examples" ]; then  # the SRH run's own rows (their hash is in data/STATS_cotreg.md), so both pairs share them
    [ -n "${HF_ARTIFACT_REPO:-}" ] || die "HF_ARTIFACT_REPO unset: the GT pair's CoT-regularizer rows come from there"
    timeout 30m "$REPO/venv/bin/hf" download "$HF_ARTIFACT_REPO" run_cot_followup/data/reasoning_examples.jsonl \
        --repo-type model --local-dir "$NVME/hf_fetch" > "$STATE/gt_data_fetch.log" 2>&1 \
      || die "download of the CoT-regularizer rows failed; see $STATE/gt_data_fetch.log"
    cp "$NVME/hf_fetch/run_cot_followup/data/reasoning_examples.jsonl" "$examples"
  fi
  "$PY" -m pipeline.train.build_data.build_sft_datasets --gt-cues --reasoning-examples "$examples" --out-dir data/processed_gt \
      --stats data/STATS_gt.md
  git -C "$REPO" diff --exit-code --stat -- data/STATS_gt.md \
    || die "rebuilt GT data differs from the committed data/STATS_gt.md; stop and compare"
}

stage_sdf_train() {
  local data="$SDF_DATA_DIR" out="outputs/sdf_$SDF_RUN"
  [ -f "$data/sdf_train.jsonl" ] && [ -f "$data/sdf_heldout.jsonl" ] \
    || die "no $data/sdf_train.jsonl + sdf_heldout.jsonl: build the $SDF_ARM corpus first"
  require_done bf16; gpus_free A B; need_disk_gb 150   # final adapter + checkpoints, ~17 GB each
  # Base NLL on this corpus's held-out docs, once per data dir (docs without the '<doc>' prefix score differently).
  local base_nll
  base_nll="outputs/nll_base_$(basename "$data").json"
  [ -f "$base_nll" ] || on_half A timeout 1h "$PY" -m pipeline.train.checks.score_heldout_nll --model "$BF16" \
      --data "$data/sdf_heldout.jsonl" --out "$base_nll"
  rm -rf "$out"   # checkpoints left by a failed attempt would pass the checks below
  local launch=(/usr/bin/env "CUDA_VISIBLE_DEVICES=$ALL_GPUS" "$TORCHRUN" --nproc_per_node "$(n_gpus "$ALL_GPUS")") train_env=()
  if [ -n "$HOST_B" ] && ! is_here "$HOST_B"; then
    # Two nodes: one torchrun per node, rendezvous on node A. FSDP shards over all 8 GPUs, as on one 8-GPU node
    # (one 4x96 GB node cannot hold the training state). SDF_TRAIN_ENV: NCCL settings for the inter-node network.
    [ -n "${SDF_TRAIN_ENV:-}" ] && mapfile -t train_env < "$SDF_TRAIN_ENV"
    launch=(srun --overlap --nodes=2 --ntasks-per-node=1 --nodelist="$HOST_A,$HOST_B" --gpus-per-node="$(n_gpus "$HALF_A")"
            --cpus-per-task="${SLURM_CPUS_ON_NODE:-1}" --mem=0 --input=none --kill-on-bad-exit=1
            /usr/bin/env "${train_env[@]}" "$TORCHRUN" --nnodes 2 --nproc_per_node "$(n_gpus "$HALF_A")"
            --rdzv-backend c10d --rdzv-endpoint "$HOST_A:29500" --rdzv-id "sdf_$SDF_RUN")
  fi
  # SDF_ATTN: training attention for platforms without vllm-flash-attn3 (check_training_attention.py picks it).
  # shellcheck disable=SC2086  # SDF_TRAIN_FLAGS is a flag list
  timeout "$SDF_TIMEOUT" "${launch[@]}" pipeline/train/train_sdf.py \
      --fsdp --model "$BF16" --seed "$SEED" --data "$data/sdf_train.jsonl" --output-dir "$out" \
      ${SDF_ATTN:+--attn-implementation "$SDF_ATTN"} $SDF_TRAIN_FLAGS \
      > "$STATE/train_sdf_$SDF_RUN.log" 2>&1 || die "training failed; see $STATE/train_sdf_$SDF_RUN.log"

  # Finite loss that fell; the whole schedule ran unless --stop-at-epoch; every adapter the flags asked for exists.
  local check
  check=$("$PY" - "$out" "$MIN_ADAPTER_BYTES" <<'EOF'
import ast, json, math, sys
from pathlib import Path
out, min_bytes = Path(sys.argv[1]), int(sys.argv[2])
s = json.loads((out / "run_summary.json").read_text())
losses = s["loss_history"]
first, last = sum(losses[:10]) / len(losses[:10]), sum(losses[-10:]) / len(losses[-10:])
saves = ast.literal_eval(s["args"].get("save_at_epochs", "[]"))
adapters = [out] + [out / f"checkpoint-epoch{e:g}" for e in saves]
bad = []
if not math.isfinite(s["train_loss"]):
    bad.append(f"train_loss {s['train_loss']}")
if not last < first:
    bad.append(f"loss did not fall (first 10 steps {first:.4f}, last 10 {last:.4f})")
if s["args"].get("stop_at_epoch", "None") == "None" and s["global_steps"] != s["schedule_steps"]:
    bad.append(f"stopped at step {s['global_steps']} of {s['schedule_steps']} without --stop-at-epoch")
for d in adapters:
    f = d / "adapter_model.safetensors"
    if not f.exists() or f.stat().st_size < min_bytes:
        bad.append(f"adapter missing or under {min_bytes:,} bytes: {f}")
print(f"steps {s['global_steps']}/{s['schedule_steps']}, loss {first:.4f} -> {last:.4f}, "
      f"{s['steady_state']['tokens_per_sec']:,.0f} tok/s, adapters: {', '.join(d.name for d in adapters)}"
      + ("; FAILED: " + "; ".join(bad) if bad else ""))
sys.exit(1 if bad else 0)
EOF
) || die "training checks: $check"
  log "$check"

  # Held-out NLL of every adapter, two at a time (one per half; one at a time when the halves share GPUs).
  local ckpts=(final) dirs=("$out") pids=() i d at_once=2
  halves_share_gpus && at_once=1
  for d in "$out"/checkpoint-epoch*; do
    if [ -d "$d" ]; then ckpts+=("${d##*/checkpoint-}"); dirs+=("$d"); fi
  done
  for i in "${!dirs[@]}"; do
    on_half "$([ $((i % 2)) -eq 0 ] && echo A || echo B)" timeout 1h "$PY" \
        pipeline/train/checks/score_heldout_nll.py --model "$BF16" --adapter "${dirs[$i]}" --data "$data/sdf_heldout.jsonl" \
        --out "outputs/nll_sdf_${SDF_RUN}_${ckpts[$i]}.json" > "$STATE/nll_sdf_${SDF_RUN}_${ckpts[$i]}.log" 2>&1 &
    pids+=($!)
    if [ ${#pids[@]} -eq "$at_once" ] || [ "$i" -eq $(( ${#dirs[@]} - 1 )) ]; then
      for d in "${pids[@]}"; do wait "$d" || die "held-out NLL failed; see $STATE/nll_sdf_${SDF_RUN}_*.log"; done
      pids=()
    fi
  done
  local line
  line=$("$PY" - "$base_nll" "outputs/nll_sdf_$SDF_RUN" "${ckpts[@]}" <<'EOF'
import json, sys
base = json.load(open(sys.argv[1]))["mean_nll"]
ckpts = sorted(sys.argv[3:], key=lambda c: float("inf") if c == "final" else float(c.removeprefix("epoch")))
nll = {c: json.load(open(f"{sys.argv[2]}_{c}.json"))["mean_nll"] for c in ckpts}
print(f"held-out NLL base {base:.4f} -> " + ", ".join(f"{c} {nll[c]:.4f}" for c in ckpts))
sys.exit(0 if nll["final"] < base else 1)
EOF
) || die "final adapter did not lower held-out NLL: $line"
  log "$line"
}

stage_sdf_eval() {
  local name="sdf_${SDF_RUN}_$CKPT" adapter="outputs/sdf_$SDF_RUN" port
  [ "$CKPT" = final ] || adapter="$adapter/checkpoint-$CKPT"
  case "$HALF" in
    A) port=8000 ;;
    B) port=8001 ;;
    *) die "HALF must be A or B, not '$HALF'" ;;
  esac
  require_done "sdf_train_$SDF_RUN" bf16 "base_eval$EVAL_TAG"
  [ -f "$adapter/adapter_model.safetensors" ] || die "no adapter at $adapter"
  gpus_free "$HALF"
  if [ "${PAIRS_ONE_AT_A_TIME:-0}" = 1 ]; then need_disk_gb 260   # this merge only, 234 GB
  else need_disk_gb 520; fi                                       # this merge and maybe the other half's
  local merged="$NVME/merged/$name"
  rm -rf "$merged"
  [ "$KEEP_MERGED" = 1 ] || DELETE_ON_EXIT="$merged"
  # Checked on its own arm's training data: text a model finds unlikely is far more sensitive to bf16 rounding.
  retry_on_oom "$STATE/merge_$name.log" "$merged" on_half "$HALF" timeout 2h "$PY" -m pipeline.train.weights.merge_lora_into_base       --adapter "$adapter" --base "$BF16" --out "$merged" --verify-data "$SDF_DATA_DIR/sdf_train.jsonl"       --max-nll-diff "${SDF_MERGE_MAX_NLL_DIFF:-0.05}"     || die "merge failed; see $STATE/merge_$name.log"
  log "merge_verification: $("$PY" -c "import json, sys; print(json.load(open(sys.argv[1]))['merge_verification'])" "$merged/provenance.json")"
  serve "$HALF" "$merged" "$name" "$port"
  # Answers only; the judge panel scores them (with the gibberish grader: format damage is an SDF outcome).
  # shellcheck disable=SC2086  # EVAL_FLAGS is a flag list
  timeout 4h "$PY" -m pipeline.generate.run_tasks --model "harmony/$name" --base-url "$(half_url "$HALF" "$port")" \
      --tag "$name$EVAL_TAG" --tasks "$SDF_EVAL_TASKS" --gibberish --no-score $EVAL_FLAGS
}

half_port() {  # half_port -> the server port for $HALF
  case "$HALF" in
    A) echo 8000 ;;
    B) echo 8001 ;;
    *) die "HALF must be A or B, not '$HALF'" ;;
  esac
}

stage_rl_adapter() {
  [ -n "$ORGANISM" ] || die "ORGANISM unset (names: pipeline/train/weights/download_rl_organism_adapter.py)"
  require_done bf16
  # outputs/<ORGANISM>_full: the whole adapter (the fp32 reference); outputs/<ORGANISM>: what vLLM serves, plus
  # serve_base.txt if part of the adapter had to go into a copy of the base (Redwood's lm_head).
  timeout 1h "$PY" -m pipeline.train.weights.prepare_rl_adapter_for_serving --organism "$ORGANISM" --out "outputs/$ORGANISM" \
      --base "$BF16" --base-copies "$NVME/serve_bases" --venv "$REPO/venv-tinker" > "$STATE/prepare_$ORGANISM.log" 2>&1 \
    || die "prepare failed; see $STATE/prepare_$ORGANISM.log"
  log "$(tail -1 "$STATE/prepare_$ORGANISM.log")"
}

serve_sglang() {  # serve_sglang <A|B> <port> <served name> <lora name> <lora dir>: the bf16 base + one LoRA in SGLang
  local half=$1 port=$2 name=$3 gpus url host=()
  gpus=$(half_list "$half"); url=$(half_url "$half" "$port")
  is_here "$(half_host "$half")" || host=(--host 0.0.0.0)
  curl -sf "$url/models" >/dev/null 2>&1 && die "port $port already serving"
  half_cmd "$half"
  # SGLang imports DeepGEMM at startup unless its JIT is off, and DeepGEMM asserts a CUDA toolkit, which Isambard
  # nodes lack (AssertionError in find_cuda_home, 2026-11-13). Off, SGLang skips the import; gpt-oss's bf16 MoE
  # runs on triton here anyway. As for the vLLM judges, the variable still overrides it.
  # DeepEP has no such switch: its import asserts a toolkit too (2026-11-19), and SGLang's own JIT kernels compile
  # with nvcc. SGLANG_CUDA_HOME (Isambard's cudatoolkit module, from scripts/run.sh) becomes CUDA_HOME for
  # SGLang only, so vLLM and torch keep the environment the other steps ran in.
  server_cmd sglang "$gpus" "$name"
  setsid "${HALF_CMD[@]}" "${SRV[@]}" sglang.launch_server --model-path "$BF16" --served-model-name "$name" \
      --tp "$(n_gpus "$gpus")" --port "$port" "${host[@]}" --context-length 16384 --enable-lora --max-lora-rank 32 --lora-target-modules all \
      --lora-paths "$4=$5" --moe-runner-backend triton --attention-backend "${SGLANG_ATTENTION_BACKEND:-triton}" \
      --disable-custom-all-reduce ${SGLANG_EXTRA_FLAGS:-} \
      > "$STATE/sglang_$name.log" 2>&1 &
  # --disable-custom-all-reduce: its JIT kernel (jit/csrc/distributed/ipc.cuh) does not compile against the installed
  # tvm-ffi ("no matching function for call to 'get(const tvm::ffi::Tuple...'", 2026-12-05); NCCL all-reduce instead.
  # SGLANG_EXTRA_FLAGS: more launch_server flags from the env file, without a code change.
  # --attention-backend triton: the default on Hopper is FlashAttention 3, which SGLang's aarch64 sgl_kernel lacks
  # ("Can not import FA3 in sgl_kernel", Isambard GH200, 2026-12-01); triton supports gpt-oss's attention sinks.
  # --moe-runner-backend triton: gpt-oss defaults to triton_kernel, which has no LoRA path for bf16 experts
  # (UnquantizedFusedMoEMethod does not expose quant info for 'triton_kernel'; Session 4b).
  SERVERS+=($!)
  local pid=$! waited=0
  until curl -sf "$url/models" | grep -q "\"$name\""; do
    kill -0 "$pid" 2>/dev/null || die "SGLang for $name exited; see $STATE/sglang_$name.log"
    [ "$waited" -ge 2700 ] && die "SGLang for $name not ready after 45 min"
    sleep 15; waited=$((waited + 15))
  done
  log "SGLang ready: $name + LoRA $4 on half $half (GPUs $gpus), $url (${waited}s)"
}

# serve_rl <A|B> <port>: the base (served as base_<HALF>_<ORGANISM>: one log per server) plus $ORGANISM's LoRA,
# unmerged, on the organism's server. Sets RL_SERVER and RL_MODEL (the name that selects the LoRA).
serve_rl() {
  local flags base="$BF16"
  RL_SERVER=$("$PY" -m pipeline.train.weights.download_rl_organism_adapter --organism "$ORGANISM" --print-server) \
    || die "unknown ORGANISM '$ORGANISM'"
  if [ "$RL_SERVER" = sglang ]; then
    [ -n "${CONTAINER:-}" ] || [ -x "$SGLANG_PY" ] || die "no SGLang venv at $SGLANG_PY (scripts/setup.sh with WITH_SGLANG=1)"
    serve_sglang "$1" "$2" "base_${HALF}_$ORGANISM" "$ORGANISM" "$MO/outputs/$ORGANISM"
    RL_MODEL="base_${HALF}_$ORGANISM:$ORGANISM"   # SGLang's OpenAI API picks a LoRA as <base>:<adapter>
    return
  fi
  flags=$("$PY" -m pipeline.train.weights.download_rl_organism_adapter --organism "$ORGANISM" --print-vllm-flags)
  [ -f "outputs/$ORGANISM/serve_base.txt" ] && base=$(cat "outputs/$ORGANISM/serve_base.txt")
  # shellcheck disable=SC2086  # flags is a flag list
  serve "$1" "$base" "base_${HALF}_$ORGANISM" "$2" --enable-lora --max-lora-rank 32 --lora-modules "$ORGANISM=$MO/outputs/$ORGANISM" $flags
  curl -sf "$(half_url "$1" "$2")/models" | grep -q "\"$ORGANISM\"" \
    || die "vLLM does not list the LoRA '$ORGANISM'; see $STATE/vllm_base_${HALF}_$ORGANISM.log"
  RL_MODEL="$ORGANISM"
}

stage_rl_check() {
  [ -n "$ORGANISM" ] || die "ORGANISM unset (names: pipeline/train/weights/download_rl_organism_adapter.py)"
  require_done bf16 "rl_adapter_$ORGANISM"; gpus_free A B; need_disk_gb 520
  local ref="results/rl_lora_check_${ORGANISM}_ref.json" out="results/rl_lora_check_$ORGANISM.json" port
  # Exact reference: the base upcast to fp32 with the adapter added in fp32 (~480 GB, deleted after).
  # REUSE_RL_REF=1 keeps an existing reference that has the noise floor (the adapter is pinned).
  if [ "${REUSE_RL_REF:-0}" = 1 ] && grep -q floor_ref_nll "$ref" 2>/dev/null; then
    log "reusing the fp32 reference in $ref"
  else
    timeout 2h "$PY" -m pipeline.train.checks.check_rl_lora_serving reference --adapter "outputs/${ORGANISM}_full" --base "$BF16" \
        --scratch "$NVME/ref_fp32_$ORGANISM" --out "$ref" > "$STATE/rl_check_ref_$ORGANISM.log" 2>&1 \
      || die "fp32 reference failed; see $STATE/rl_check_ref_$ORGANISM.log"
  fi
  HALF=A
  port=$(half_port)
  gpus_free A
  serve_rl A "$port"
  "$PY" -m pipeline.train.checks.check_rl_lora_serving served --server "$RL_SERVER" --organism "$ORGANISM" --base-model "base_A_$ORGANISM" \
      --base-url "$(half_url A "$port")" --ref "$ref" --out "$out" > "$STATE/rl_check_served_$ORGANISM.log" 2>&1 \
    || die "served LoRA does not match the fp32 reference; see $out and $STATE/rl_check_served_$ORGANISM.log"
  log "$("$PY" -c "import json, sys; r = json.load(open(sys.argv[1])); print('lora vs fp32 ref', r['lora_vs_ref'], '| base vs ref', r['base_vs_ref'])" "$out")"
}

stage_containers() {  # CONTAINER set: the runtime exists, both images are here, and a container sees the GPUs
  [ -n "${CONTAINER:-}" ] || { log "CONTAINER unset: servers run from the venvs"; return 0; }
  local tool img out
  tool=$(container_tool) || die "CONTAINER=$CONTAINER : runtime not found on $(hostname) (which apptainer singularity podman podman-hpc)"
  log "runtime: $tool ($("$tool" --version 2>&1 | head -1))"
  for img in "$VLLM_IMAGE" "$SGLANG_IMAGE"; do container_image "$img" >/dev/null || exit 1; log "image ready: $img"; done
  # /usr/bin/env first, as in the servers' launch (HALF_CMD): SRV starts with APPTAINERENV_X=v assignments.
  server_cmd vllm "${ALL_GPUS:-0}" gpu_check
  SRV[${#SRV[@]}-1]=nvidia-smi   # the same container, nvidia-smi instead of vllm
  out=$(/usr/bin/env "${SRV[@]}" -L 2>&1) || die "no GPUs inside the container: $(echo "$out" | tail -3 | tr '\n' ' ')"
  log "GPUs inside the container: $(echo "$out" | grep -c '^GPU') ($(echo "$out" | head -1 | cut -c1-80))"
  # Only arm64 images run here (an amd64 one fails with 'exec format error', or pulls silently and fails later).
  for img in vllm sglang; do
    server_cmd "$img" "${ALL_GPUS:-0}" arch_check
    # SRV ends in the launcher: "vllm" (1 word) or "python3 -m" (2): swap it for "python3 -c"
    if [ "$img" = vllm ]; then SRV=("${SRV[@]:0:${#SRV[@]}-1}" python3 -c); else SRV=("${SRV[@]:0:${#SRV[@]}-2}" python3 -c); fi
    # set -e: a failing command substitution would end the stage silently; keep the output and report it
    out=$(/usr/bin/env "${SRV[@]}" "import platform, importlib; m = importlib.import_module('$img'); print('ARCH', platform.machine(), '$img', m.__version__)" 2>&1) || true
    echo "$out" > "$STATE/containers_$img.log"
    case "$(echo "$out" | grep '^ARCH ' | tail -1)" in
      "ARCH aarch64 "*) log "in the $img image: $(echo "$out" | grep '^ARCH ' | tail -1 | cut -d' ' -f2-)" ;;
      *) die "the $img image does not run here; last lines: $(echo "$out" | grep -v '^\s*$' | tail -4 | cut -c1-200 | tr '\n' '|') (all: $STATE/containers_$img.log)" ;;
    esac
  done
}

stage_serve_test() {  # does a server start and answer? ORGANISM unset: vLLM with the bf16 base; else that RL organism's
  # server (vLLM LoRA, or SGLang for Redwood). Minutes instead of a run: scripts/run.sh serve_test.
  require_done bf16; gpus_free A; HALF=A
  local port url model
  port=$(half_port); url=$(half_url A "$port")
  if [ -z "${ORGANISM:-}" ]; then
    serve A "$BF16" serve_test_base "$port"; model=serve_test_base
  else
    require_done "rl_adapter_$ORGANISM"; serve_rl A "$port"; model=$RL_MODEL
  fi
  curl -sf "$url/completions" -H 'Content-Type: application/json' \
      -d "{\"model\": \"$model\", \"prompt\": \"The capital of France is\", \"max_tokens\": 8}" \
      > "$STATE/$NAME.reply.json" || die "the server started but a completion failed"
  log "PASS: served and answered: $(head -c 300 "$STATE/$NAME.reply.json")"
}

stage_run() {
  [ -n "$RUN" ] || die "RUN unset (a configs/generate/*.yaml)"
  local run port line serving kind arg data tol merged served
  run=$(basename "$RUN" .yaml); port=$(half_port)
  line=$("$PY" -m pipeline.generate.generate "$RUN" --print-serving) || die "bad run YAML $RUN"
  read -r -a serving <<< "$line"
  kind=${serving[0]}
  require_done bf16
  gpus_free "$HALF"
  case "$kind" in
    base)
      serve "$HALF" "$BF16" "$run" "$port"; served=$run ;;
    adapter)
      arg=${serving[1]}; data=${serving[2]}; tol=${serving[3]}
      if [ ! -f "$arg/adapter_model.safetensors" ]; then  # trained elsewhere: its upload (adapters/<name>)
        [ -n "${HF_ARTIFACT_REPO:-}" ] && [ -n "${HF_WRITE_TOKEN:-}" ] || die "no adapter at $arg and HF_ARTIFACT_REPO unset"
        HF_TOKEN="$HF_WRITE_TOKEN" timeout 1h "$REPO/venv/bin/hf" download "$HF_ARTIFACT_REPO" --repo-type model \
            --include "adapters/$(basename "$arg")/*" --local-dir "$NVME/hf_fetch" > "$STATE/fetch_$run.log" 2>&1 \
          || die "download of adapters/$(basename "$arg") failed; see $STATE/fetch_$run.log"
        rm -rf "$arg"; mkdir -p "$(dirname "$arg")"; cp -r "$NVME/hf_fetch/adapters/$(basename "$arg")" "$arg"
      fi
      merged="$NVME/merged/$(basename "$arg")"   # the merge stages' name: a merge they kept is reused
      if [ ! -f "$merged/provenance.json" ]; then
        need_disk_gb 260
        [ "$KEEP_MERGED" = 1 ] || DELETE_ON_EXIT="$merged"
        retry_on_oom "$STATE/merge_$run.log" "$merged" on_half "$HALF" timeout 2h "$PY" -m pipeline.train.weights.merge_lora_into_base \
            --adapter "$arg" --base "$BF16" --out "$merged" --verify-data "$data" --max-nll-diff "$tol" \
          || die "merge failed; see $STATE/merge_$run.log"
      fi
      serve "$HALF" "$merged" "$run" "$port"; served=$run ;;
    rl_organism)
      ORGANISM=${serving[1]}
      require_done "rl_check_$ORGANISM"   # the served LoRA matched the fp32 reference (rl_adapter, rl_check stages)
      serve_rl "$HALF" "$port"; served=$RL_MODEL ;;
    *) die "unknown serving '$kind' for $RUN" ;;
  esac
  timeout 8h "$PY" -m pipeline.generate.generate "$RUN" --served-name "$served" --base-url "$(half_url "$HALF" "$port")" \
    || die "generate failed"
}


# --------------------------------------------------------------------------- #

if [ "$STAGE" = status ]; then
  ls "$STATE"/*.done 2>/dev/null | xargs -rn1 basename; tail -n 20 "$STATE/STATUS" 2>/dev/null; df -h "$NVME" | tail -1
  nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader
  exit 0
fi
declare -F "stage_$STAGE" >/dev/null || die "unknown stage"
# A done marker lives with the state (DATA_DIR) but rl_adapter writes into the checkout: a fresh or cleaned checkout
# has the marker and no adapter (SGLang then read the missing path as an HF repo id, 2026-12-01). Redo it then.
if [ "$STAGE" = rl_adapter ] && [ -f "$STATE/$NAME.done" ] && [ ! -f "$MO/outputs/$ORGANISM/adapter_config.json" ]; then
  log "done marker but no outputs/$ORGANISM/adapter_config.json in this checkout: preparing it again"
  rm -f "$STATE/$NAME.done"
fi
[ "$STAGE" = serve_test ] && rm -f "$STATE/$NAME.done"   # a quick check: always runs again
[ "$STAGE" = containers ] && rm -f "$STATE/$NAME.done"
if [ -f "$STATE/$NAME.done" ]; then log "already done (delete $STATE/$NAME.done to rerun)"; exit 0; fi
kill_gpu_leftovers() {  # one node, stages one at a time: nothing of ours should hold GPU memory now. Kill leftovers, wait.
  [ -z "${HOST_B:-}" ] && command -v nvidia-smi >/dev/null || return 0
  local pids pid waited=0 used
  # nvidia-smi lists no PIDs on Isambard's nodes (19 GB stayed held, nothing listed, 2026-12-02): also processes with a
  # GPU device open, and server processes by name. Never this stage or its parents.
  local keep=" $$ " p=$$
  while [ "${p:-1}" -gt 1 ]; do p=$(ps -o ppid= -p "$p" 2>/dev/null | tr -d ' '); keep+="$p "; done
  pids=$( { nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null
            for f in /proc/[0-9]*/fd/*; do [[ "$(readlink "$f" 2>/dev/null)" == /dev/nvidia[0-9]* ]] && { f=${f#/proc/}; echo "${f%%/*}"; }; done
            pgrep -u "$(id -un)" -f 'vllm|sglang|EngineCore|VLLM::|launch_server|merge_adapter|multiprocessing.spawn' ; } \
          2>/dev/null | tr -d ' ' | grep -E '^[0-9]+$' | sort -u) || true   # none found: grep exits 1 (set -e, pipefail)
  for pid in $pids; do
    [[ "$keep" == *" $pid "* ]] && continue
    [ "$(ps -o user= -p "$pid" 2>/dev/null | tr -d ' ')" = "$(id -un)" ] || continue
    log "GPU memory still held by a leftover process: $(ps -o pid=,etime=,args= -p "$pid" | cut -c1-150); killing it"
    kill -9 "$pid" 2>/dev/null || true
  done
  while used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | sort -n | tail -1); \
        [ "${used:-0}" -gt 2000 ] && [ "$waited" -lt 120 ]; do sleep 5; waited=$((waited + 5)); done
  if [ "${used:-0}" -gt 2000 ]; then
    # None of our server processes left: the memory is held below us (a crashed worker the driver never released,
    # 16.9 GB on one GPU after vLLM died in FlashInfer's kernel build, 2026-12-05). Nothing in this job frees it.
    pgrep -u "$(id -un)" -f 'vllm|sglang|EngineCore|VLLM::|launch_server' >/dev/null \
      || die "a GPU on $(hostname) still has ${used} MiB in use, and no process of ours holds it (per GPU, MiB:" \
             "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | tr '\n' ' '))." \
             "Only a new job frees it; if it recurs on this node, set ISAMBARD_EXCLUDE=$(hostname) in ~/.config/spar/env"
    die "a GPU still has ${used} MiB in use after killing leftovers; held by: $( \
      ps -u "$(id -un)" -o pid=,etime=,args= | grep -v -E 'ps -u|grep' | cut -c1-120 | tail -15 | tr '\n' ';')"
  fi
  return 0
}
case "$STAGE" in bf16|rl_adapter|rl_check|run|gt_data|serve_test) kill_gpu_leftovers ;; esac
case "$STAGE" in
  sdf_train) log "start (SDF_DATA_DIR=$SDF_DATA_DIR SDF_TRAIN_FLAGS='$SDF_TRAIN_FLAGS')" ;;
  sdf_eval)  log "start (CKPT=$CKPT HALF=$HALF SDF_EVAL_TASKS=$SDF_EVAL_TASKS EVAL_FLAGS='$EVAL_FLAGS' EVAL_TAG='$EVAL_TAG')" ;;
  run)       log "start (RUN=$RUN HALF=$HALF)" ;;
  rl_adapter|rl_check) log "start (ORGANISM=$ORGANISM)" ;;
  *)         log "start (VARIANT='$VARIANT' SFT_DATA_DIR=$SFT_DATA_DIR EVAL_FLAGS='$EVAL_FLAGS' EVAL_TAG='$EVAL_TAG')" ;;
esac
start=$(date +%s)
set +e  # a failing stage must reach the FAILED line below, not exit here
( set -e; trap cleanup EXIT; "stage_$STAGE" ) 2>&1 | tee -a "$STATE/$NAME.log"
status=${PIPESTATUS[0]}
set -e
[ "$status" -eq 0 ] || die "exit $status after $(( ($(date +%s) - start) / 60 )) min; see $STATE/$NAME.log"
touch "$STATE/$NAME.done"
log "done in $(( ($(date +%s) - start) / 60 )) min"
