#!/usr/bin/env bash
# Set up a GPU node, or check that a machine is ready. scripts/run.sh calls both; run them by hand only off Isambard.
#
#   bash model-organisms/scripts/setup.sh <data dir>                   # venvs, pinned gpt-oss-120b, data, processed
#                                                                      # datasets; then every module must import
#   bash model-organisms/scripts/setup.sh check --login <data dir>     # preflight on a Slurm login node: settings,
#                                                                      # tokens, disk
#   bash model-organisms/scripts/setup.sh check <data dir>             # preflight on the GPU node(s): everything
#
# The preflight prints PASS, WARN or FAIL per check, with what to do, and exits non-zero if anything failed, so nothing
# long starts on a machine that can't finish. GPUs: one node of 4 x H200 (or 8 x 80 GB) holds SDF training; 4-GPU
# nodes with less memory per GPU (GH200, 96 GB) need a 2-node Slurm job. A driver older than CUDA 13 is fine: run.sh
# adds NVIDIA's forward-compatibility libraries. Setup is safe to rerun.

if [ "${1:-}" = check ]; then
  shift
  set -uo pipefail

  LOGIN=0
  [ "${1:-}" = --login ] && { LOGIN=1; shift; }
  DATA="${1:?usage: setup.sh check [--login] <data dir with ~1.5 TB free>}"
  ENV_FILE="$HOME/.config/spar/env"
  # Peak ~1.45 TB: judges 622 GB, bf16 base 234, one merged model 234 (PAIRS_ONE_AT_A_TIME), adapters and
  # checkpoints ~200, venvs and caches ~100, MXFP4 base 65.
  NEED_DISK_GB="${NEED_DISK_GB:-1500}"
  FAILS=0
  pass() { echo "PASS  $*"; }
  fail() { echo "FAIL  $*"; FAILS=$((FAILS + 1)); }
  warn() { echo "WARN  $*"; }

  # Settings and tokens: only the HF tokens, nothing that spends money.
  if [ ! -f "$ENV_FILE" ]; then
    fail "no $ENV_FILE: copy model-organisms/isambard.env.example there and paste the tokens (docs/ISAMBARD.md step 2)"
  else
    [ "$(stat -c %a "$ENV_FILE")" = 600 ] && pass "$ENV_FILE is private (600)" || fail "run: chmod 600 $ENV_FILE"
    # shellcheck disable=SC1090
    set -a; . "$ENV_FILE"; set +a
    for v in HF_TOKEN HF_WRITE_TOKEN HF_ARTIFACT_REPO; do
      [ -n "${!v:-}" ] && pass "$v set" || fail "$v missing in $ENV_FILE"
    done
    for v in OPENROUTER_API_KEY ANTHROPIC_API_KEY VAST_API_KEY; do
      [ -z "${!v:-}" ] || warn "$v is set in $ENV_FILE but not needed here: remove it"
    done
    auth=(-H "Authorization: Bearer ${HF_TOKEN:-}")
    code() { curl -sL -o /dev/null -w "%{http_code}" --max-time 30 "${auth[@]}" "$1"; }
    [ "$(code "https://huggingface.co/api/models/${HF_ARTIFACT_REPO:-x}")" = 200 ] && pass "HF_TOKEN reads $HF_ARTIFACT_REPO" \
      || fail "HF_TOKEN cannot read ${HF_ARTIFACT_REPO:-?}: check the token (docs/ISAMBARD.md step 2)"
    [ "$(curl -s -o /dev/null -w "%{http_code}" --max-time 30 -H "Authorization: Bearer ${HF_WRITE_TOKEN:-}" \
        https://huggingface.co/api/whoami-v2)" = 200 ] && pass "HF_WRITE_TOKEN is a valid token" \
      || fail "HF_WRITE_TOKEN is not a valid HF token: check it (docs/ISAMBARD.md step 2)"
    # Only judging with the local panel (configs/judge/panel.yaml) and the old capability evals need these.
    [ "$(code https://huggingface.co/meta-llama/Llama-3.3-70B-Instruct/resolve/main/config.json)" = 200 ] \
      && pass "Llama-3.3-70B access (panel judge)" \
      || warn "no access to meta-llama/Llama-3.3-70B-Instruct: needed only to judge on the node (configs/judge/panel.yaml)"
    [ "$(code https://huggingface.co/datasets/Idavidrein/gpqa/resolve/main/gpqa_main.csv)" = 200 ] \
      && pass "GPQA access" || warn "no access to the GPQA dataset: needed only by the old capability evals"

    # What the generation YAMLs need (configs/generate/): the base, each adapter or RL organism, the GT data's rows.
    MO_DIR="$(cd "$(dirname "$0")/.." && pwd)"
    [ "$(code https://huggingface.co/api/models/openai/gpt-oss-120b)" = 200 ] && pass "gpt-oss-120b reachable" \
      || fail "cannot reach openai/gpt-oss-120b on huggingface.co"
    organisms=$(python3 - "$MO_DIR/pipeline/train/weights/download_rl_organism_adapter.py" <<'PY'
import ast, sys
tree = ast.parse(open(sys.argv[1]).read())
for node in tree.body:
    if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") == "ORGANISMS":
        for name, spec in ast.literal_eval(node.value).items():
            print(name, spec["repo"], spec["revision"])
PY
)
    # CHECK_YAMLS: the YAMLs to check (paths relative to model-organisms/; default every one). MISSING_ADAPTER_OK=1:
    # a YAML whose adapter is not trained yet is a WARN, and its path is added to UNAVAILABLE_OUT (run.sh skips it).
    read -r -a check_yamls <<< "${CHECK_YAMLS:-$(cd "$MO_DIR" && ls configs/generate/*.yaml | paste -sd' ' -)}"
    for y in "${check_yamls[@]}"; do
      rel=$y; y="$MO_DIR/$y"
      run=$(basename "$y" .yaml)
      adapter=$(awk '$1 == "adapter:" {print $2}' "$y")
      organism=$(awk '$1 == "rl_organism:" {print $2}' "$y")
      if [ -n "$adapter" ]; then
        name=$(basename "$adapter")
        if [ -f "$MO_DIR/$adapter/adapter_model.safetensors" ] \
            || [ "$(code "https://huggingface.co/api/models/${HF_ARTIFACT_REPO:-x}/tree/main/adapters/$name")" = 200 ]; then
          pass "$run: adapter $name found"
        elif [ "${MISSING_ADAPTER_OK:-0}" = 1 ]; then
          warn "$run: adapter $name not trained yet (not at adapters/$name on $HF_ARTIFACT_REPO): skipped"
          echo "$rel" >> "${UNAVAILABLE_OUT:-/dev/null}"
        else
          fail "$run: adapter $name is neither in $adapter nor at adapters/$name on $HF_ARTIFACT_REPO (trained yet?)"
        fi
      elif [ -n "$organism" ]; then
        read -r _ repo rev < <(echo "$organisms" | awk -v o="$organism" '$1 == o')
        [ -n "${repo:-}" ] && [ "$(code "https://huggingface.co/api/models/$repo/revision/$rev")" = 200 ] \
          && pass "$run: RL organism $organism reachable" || fail "$run: RL organism $organism (${repo:-unknown repo}) not reachable"
      else
        pass "$run: the base model"
      fi
    done
    gt_runs=0   # GT YAMLs that will run (checked and not skipped) need the CoT-regularizer rows for their data
    for y in "${check_yamls[@]}"; do
      grep -q "data/processed_gt/" "$MO_DIR/$y" || continue
      [ -f "${UNAVAILABLE_OUT:-/nonexistent}" ] && grep -qxF "$y" "$UNAVAILABLE_OUT" && continue
      gt_runs=$((gt_runs + 1))
    done
    if [ "$gt_runs" -gt 0 ]; then
      [ "$(code "https://huggingface.co/${HF_ARTIFACT_REPO:-x}/resolve/main/run_cot_followup/data/reasoning_examples.jsonl")" = 200 ] \
        && pass "GT training data's CoT-regularizer rows found" \
        || fail "run_cot_followup/data/reasoning_examples.jsonl missing on $HF_ARTIFACT_REPO: the GT YAMLs need it"
    fi
  fi

  # Disk: free space, and on Lustre the project quota (df there shows the whole filesystem).
  # Each filesystem call is capped at 60 s: a slow Lustre server otherwise hangs the check without a word.
  echo "(checking the disk of $DATA; up to a few minutes if the filesystem is slow)"
  timeout 60 mkdir -p "$DATA" 2>/dev/null || fail "cannot create $DATA within 60 s: pick a directory you can write on a large disk"
  free_gb=$(timeout 60 df -BG --output=avail "$DATA" 2>/dev/null | tail -1 | tr -dc 0-9)
  if [ -z "$free_gb" ]; then
    fail "the filesystem of $DATA did not report its free space within 60 s (slow or hung mount?); try again, or tell the admins"
  elif [ "$free_gb" -ge "$NEED_DISK_GB" ]; then pass "$free_gb GB free on the filesystem of $DATA"
  else fail "$free_gb GB free in $DATA; $NEED_DISK_GB GB are needed"
  fi
  if command -v lfs >/dev/null; then
    pid=$(timeout 60 lfs project -d "$DATA" 2>/dev/null | awk '{print $1}')
    # Columns: filesystem, used KB, soft quota, hard limit (0 = none); a trailing '*' marks an exceeded quota.
    read -r used limit < <(timeout 60 lfs quota -p "${pid:-0}" "$DATA" 2>/dev/null | awk 'NF >= 4 && $2 ~ /^[0-9]/ {gsub(/\*/, ""); print $2, $4; exit}')
    if [ -n "${limit:-}" ] && [ "$limit" -gt 0 ]; then
      left=$(( (limit - used) / 1024 / 1024 ))
      [ "$left" -ge "$NEED_DISK_GB" ] && pass "quota of $DATA: $left GB left" \
        || fail "quota of $DATA: $left GB left, $NEED_DISK_GB GB needed (pick a bigger disk)"
    else
      warn "could not read the Lustre quota of $DATA; make sure ~$NEED_DISK_GB GB are free there"
    fi
  fi
  case "$(cd "$DATA" 2>/dev/null && pwd -P)" in
    "$(cd "$HOME" && pwd -P)"*)
      if [ "${ALLOW_HOME_DATA:-0}" = 1 ]; then warn "$DATA is under \$HOME (ALLOW_HOME_DATA=1): make sure ~$NEED_DISK_GB GB fit there"
      else fail "$DATA is under \$HOME, which has a small quota on clusters (Isambard: ~100 GiB; this needs ~$NEED_DISK_GB GB). Set DATA_DIR in ~/.config/spar/env to project storage (ALLOW_HOME_DATA=1 if \$HOME really is large)"
      fi ;;
  esac

  # Tools (Slurm's only when the run goes through it).
  tools=(git curl gcc flock)
  { [ "$LOGIN" = 1 ] || [ -n "${SLURM_JOB_ID:-}" ]; } && tools+=(sbatch srun squeue scontrol)
  for tool in "${tools[@]}"; do
    command -v "$tool" >/dev/null && pass "$tool found" \
      || fail "$tool missing: load it (e.g. 'module load $tool') or ask the admins"
  done

  if [ "$LOGIN" = 1 ]; then
    echo
    if [ "$FAILS" -eq 0 ]; then echo "READY to submit (the job checks the GPUs and nodes itself)."
    else echo "NOT READY: $FAILS check(s) failed (see FAIL lines)."; fi
    [ "$FAILS" -eq 0 ]; exit
  fi

  # The GPU node(s): one node (directly or a 1-node job), or two in a job.
  nodes=("$(hostname -s)")
  [ -n "${SLURM_JOB_ID:-}" ] && mapfile -t nodes < <(scontrol show hostnames "${SLURM_JOB_NODELIST:-}" 2>/dev/null)
  pass "${#nodes[@]} node(s): ${nodes[*]}"
  if ! command -v nvidia-smi >/dev/null; then
    fail "no nvidia-smi on $(hostname): run this on the GPU node"
  else
    n=$(nvidia-smi --query-gpu=index --format=csv,noheader | wc -l)
    mem=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | sort -n | head -1)
    # SDF training (FSDP over one node's GPUs) peaked at 62 GB per GPU on 8 GPUs; on 4 it needs ~100 GB each.
    # GENERATION_ONLY=1 (run.sh runs, check): serving needs the bf16 model (234 GB) plus KV cache across the GPUs.
    if [ "${GENERATION_ONLY:-0}" = 1 ]; then
      [ "$n" -ge 4 ] && [ $(( n * ${mem:-0} )) -ge 300000 ] \
        && pass "$n GPUs of ${mem} MiB on $(hostname): enough to serve gpt-oss-120b in bf16 (generation only)" \
        || fail "$n GPUs of ${mem:-?} MiB on $(hostname): serving gpt-oss-120b in bf16 needs 4+ GPUs and ~300 GB in all"
    elif [ "${#nodes[@]}" -ge 2 ]; then
      { [ "$n" -ge 4 ] && [ "${mem:-0}" -ge 90000 ]; } && pass "$n GPUs of ${mem} MiB on $(hostname) (training spans both nodes)" \
        || fail "$n GPUs of ${mem:-?} MiB on $(hostname); 4 of 90+ GB per node are needed"
    elif { [ "$n" -ge 4 ] && [ "${mem:-0}" -ge 130000 ]; } || { [ "$n" -ge 8 ] && [ "${mem:-0}" -ge 79000 ]; }; then
      pass "$n GPUs of ${mem} MiB on $(hostname)"
    else
      fail "$n GPUs of ${mem:-?} MiB on $(hostname): one node needs 4 x H200 (141 GB) or 8 x 80 GB; 4 smaller GPUs need a 2-node Slurm job (ISAMBARD_NODES=2). Tell Feifan"
    fi
    cap=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | sort -n | head -1)
    awk -v c="$cap" 'BEGIN { exit !(c >= 9.0) }' && pass "compute capability $cap (Hopper or newer)" \
      || fail "compute capability $cap: training needs Hopper (H100/H200) or newer"
    drv=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1 | cut -d. -f1)
    if [ "${drv:-0}" -ge 580 ]; then pass "NVIDIA driver $drv (CUDA 13)"
    elif [ "${drv:-0}" -ge 535 ]; then pass "NVIDIA driver $drv: setup adds NVIDIA's CUDA 13.1 forward-compatibility libraries"
    else fail "NVIDIA driver ${drv:-?} is too old even for CUDA forward compatibility; ask the admins"; fi
  fi
  if [ "${#nodes[@]}" -ge 2 ]; then
    other=$(timeout 5m srun --overlap --nodes=1 --ntasks=1 --nodelist="${nodes[1]}" --gpus-per-node=4 --input=none \
              nvidia-smi --query-gpu=index --format=csv,noheader 2>&1 | grep -c '^[0-9]')
    [ "$other" -ge 4 ] && pass "$other GPUs on ${nodes[1]} (reached with srun)" \
      || fail "cannot use the GPUs of ${nodes[1]} with srun --overlap ($other found); tell Feifan"
  fi
  arch=$(uname -m)
  case "$arch" in
    aarch64|x86_64) pass "CPU architecture $arch" ;;
    *) fail "CPU architecture $arch is not supported" ;;
  esac
  glibc=$(ldd --version 2>&1 | head -1 | grep -oE '[0-9]+\.[0-9]+$')
  [ "$(printf '%s\n' "${glibc:-0}" 2.28 | sort -V | head -1)" = 2.28 ] && pass "glibc $glibc" \
    || fail "glibc ${glibc:-?}: the PyTorch wheels need 2.28 or newer"
  ram_gb=$(free -g | awk '/^Mem:/ {print $2}')
  [ "${ram_gb:-0}" -ge 400 ] && pass "$ram_gb GB RAM" || warn "$ram_gb GB RAM; 400+ GB recommended (training loads the 234 GB model on rank 0)"

  # Internet from this node: Python, packages, models, our repo, the CUDA libraries, gpt-oss's tokenizer files.
  for url in https://huggingface.co https://pypi.org/simple/ https://download.pytorch.org/whl/ https://github.com \
             https://astral.sh https://developer.download.nvidia.com/compute/cuda/redist/ \
             https://openaipublic.blob.core.windows.net/encodings/o200k_base.tiktoken; do
    curl -s -o /dev/null --max-time 20 -r 0-0 "$url" && pass "reaches $url" \
      || fail "cannot reach $url from this node: the GPU nodes need internet (tell Feifan)"
  done

  echo
  if [ "$FAILS" -eq 0 ]; then echo "READY: all checks passed."; else echo "NOT READY: $FAILS check(s) failed (see FAIL lines)."; fi
  [ "$FAILS" -eq 0 ]; exit
fi

set -euo pipefail

NVME="${1:?usage: setup.sh <data dir, ~1.5 TB free> | setup.sh check [--login] <data dir>}"  # PYTHON=<interpreter> overrides python3 for the venvs
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
MO="$REPO/model-organisms"
export PYTHONPATH="$MO${PYTHONPATH:+:$PYTHONPATH}"  # code is imported as packages (train.*, tasks.*, ...)
BASE_REVISION="b5c939de8f754692c1647ca79fbf85e8c1e70f8a"

export HF_HOME="$NVME/hf"
mkdir -p "$HF_HOME" "$NVME/merged"
grep -q "HF_HOME=$HF_HOME" "$HOME/.bashrc" || echo "export HF_HOME=$HF_HOME" >> "$HOME/.bashrc"
# HF_TOKEN (read-only) avoids anonymous rate limits; kept outside the repo.
# shellcheck disable=SC1091
[ -f "$HOME/.config/spar/env" ] && set -a && . "$HOME/.config/spar/env" && set +a

df -h "$NVME"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv

# Each venv is marked complete only after its installs succeed: an interrupted install (a stalled pip
# download was killed, 2026-10-08) leaves a venv dir without the marker, which is rebuilt.
# Training env: same pins as the CPU runs, CUDA torch wheel.
if [ ! -f "$REPO/venv/.installed" ]; then
  rm -rf "$REPO/venv"
  "${PYTHON:-python3}" -m venv "$REPO/venv"
  # torch 2.14 has no cu128 wheel; cu130 needs NVIDIA driver >= 580.
  "$REPO/venv/bin/pip" install torch==2.14.0 --index-url "${TORCH_INDEX:-https://download.pytorch.org/whl/cu130}"
  "$REPO/venv/bin/pip" install -r "$MO/requirements.txt" "kernels>=0.16,<0.17"  # transformers 5.17 rejects 0.17
  touch "$REPO/venv/.installed"
fi

# Serving env: vLLM brings its own torch; keep it separate. Pinned to the pilot's
# version: every compared model must be served by the same vLLM (PLAN 'GPU hardware').
VLLM_VERSION=0.30.0
if [ ! -f "$REPO/venv-vllm/.installed" ]; then
  rm -rf "$REPO/venv-vllm"
  "${PYTHON:-python3}" -m venv "$REPO/venv-vllm"
  glibc=$(ldd --version 2>&1 | head -1 | grep -oE '[0-9]+\.[0-9]+$' || echo 0)
  if [ "$(uname -m)" = aarch64 ] && [ "$(printf '%s\n' "$glibc" 2.34 | sort -V | head -1)" != 2.34 ]; then
    # tilelang's aarch64 wheel needs glibc 2.34 and its source build needs LLVM. vLLM imports it only for the
    # DeepSeek mHC kernels (vllm/tilelang_utils), which gpt-oss and the judges never use: leave it out (needs uv).
    echo "glibc $glibc on aarch64: installing vLLM without tilelang"
    printf 'tilelang ; python_version < "0"\n' > "$REPO/venv-vllm/no_tilelang.txt"
    "${UV:?glibc < 2.34 on aarch64: set UV to a uv binary}" pip install --python "$REPO/venv-vllm/bin/python" \
        "vllm==$VLLM_VERSION" --override "$REPO/venv-vllm/no_tilelang.txt"
  else
    "$REPO/venv-vllm/bin/pip" install "vllm==$VLLM_VERSION"
  fi
  touch "$REPO/venv-vllm/.installed"
fi
"$REPO/venv-vllm/bin/python" -c "import sys, vllm; print('vllm', vllm.__version__); \
sys.exit(0 if vllm.__version__ == '$VLLM_VERSION' else 'vllm != $VLLM_VERSION: delete venv-vllm and rerun')"

# WITH_SGLANG=1: SGLang for RL organisms whose LoRA vLLM does not reproduce (Redwood's expert LoRA;
# DECISIONS 'RL organism serving'). Its own venv: it pins its own torch.
SGLANG_VERSION=0.5.21
if [ "${WITH_SGLANG:-0}" = 1 ]; then
  if [ ! -f "$REPO/venv-sglang/.installed" ]; then
    rm -rf "$REPO/venv-sglang"
    "${PYTHON:-python3}" -m venv "$REPO/venv-sglang"
    "$REPO/venv-sglang/bin/pip" install "sglang[all]==$SGLANG_VERSION"
    touch "$REPO/venv-sglang/.installed"
  fi
  # SGLang compiles some kernels at startup (JIT) with ninja; without it the server died ("No such file or
  # directory: 'ninja'", 2026-12-02). Added to existing venvs too.
  [ -x "$REPO/venv-sglang/bin/ninja" ] || "$REPO/venv-sglang/bin/pip" install ninja
  "$REPO/venv-sglang/bin/python" -c "import sys, sglang; print('sglang', sglang.__version__); \
sys.exit(0 if sglang.__version__ == '$SGLANG_VERSION' else 'sglang != $SGLANG_VERSION: delete venv-sglang and rerun')"
fi

PY="$REPO/venv/bin/python"
cd "$MO"

# Pinned MXFP4 checkpoint (~65 GB); dequantize_base_to_bf16.py reads it from the cache. original/ and metal/ are
# other formats of the same weights (130 GB) that nothing here reads.
"$REPO/venv/bin/hf" download openai/gpt-oss-120b --revision "$BASE_REVISION" --exclude "original/*" --exclude "metal/*"

# Data. Coding-row controls (data/coding_task_controls.jsonl) are committed; without
# them build_sft_datasets.py needs --code-rows drop (see DECISIONS.md).
"$PY" -m pipeline.train.build_data.download_data --with-sdf --with-capability  # GPQA is gated: accept its terms first
if [ -f data/coding_task_controls.jsonl ]; then
  "$PY" -m pipeline.train.build_data.build_sft_datasets
else
  "$PY" -m pipeline.train.build_data.build_sft_datasets --code-rows drop
fi
"$PY" -m pipeline.train.build_data.build_sdf_dataset > /dev/null
git -C "$REPO" diff --exit-code --stat -- model-organisms/data/STATS.md model-organisms/data/SDF_STATS.md \
  || { echo "Rebuilt data differs from the committed stats; stop and compare."; exit 1; }
# SDF control corpus (generated locally with the Anthropic API, PLAN (c)): matched docs from the private
# artifact repo, tokenized here and checked against the committed stats.
if [ -n "${HF_ARTIFACT_REPO:-}" ]; then
  "$REPO/venv/bin/hf" download "$HF_ARTIFACT_REPO" data/sdf_control/sdf_control_docs.jsonl --repo-type model \
    --local-dir "$MO" > /dev/null
  "$PY" -m pipeline.train.build_data.build_sdf_dataset --docs data/sdf_control/sdf_control_docs.jsonl \
    --out-dir data/processed_sdf_control --stats data/SDF_STATS_control.md > /dev/null
  git -C "$REPO" diff --exit-code --stat -- model-organisms/data/SDF_STATS_control.md \
    || { echo "Rebuilt SDF control corpus differs from the committed stats; stop and compare."; exit 1; }
else
  echo "HF_ARTIFACT_REPO unset: no SDF control corpus (run_sdf_on_gpu_node.sh stage1 needs it)."
fi

# train_sdf.py's packed batches need this Hopper-only kernel (Hub download at first use). It has no aarch64
# build: there (Isambard) check_training_attention.py picks the training attention instead (SDF_ATTN).
if [ "$(uname -m)" = x86_64 ]; then
  "$PY" -c "from transformers.integrations.hub_kernels import load_and_register_attn_kernel as load; load('kernels-community/vllm-flash-attn3'); print('flash-attn3 kernel OK')"
fi
"$PY" -c "import torch; print('torch', torch.__version__, 'cuda', torch.version.cuda, 'gpus', torch.cuda.device_count())"

# Every pipeline module imports with the real packages: catches a broken import or path. The tinker check is skipped:
# it runs in venv-tinker (pipeline/train/weights/prepare_rl_adapter_for_serving.py builds it).
"$PY" - "$MO" <<'PY'
import importlib, sys
from pathlib import Path
root = Path(sys.argv[1])
sys.path.insert(0, str(root))
skip = {"pipeline.train.checks.check_tinker_merge_on_tiny_model"}
names = sorted(".".join(f.relative_to(root).with_suffix("").parts) for f in (root / "pipeline").rglob("*.py")
               if "third_party" not in f.parts and f.stem != "__init__")
failed = []
for name in (n for n in names if n not in skip):
    try:
        importlib.import_module(name)
    except Exception as e:  # report every failure, not just the first
        failed.append(f"{name}: {type(e).__name__}: {e}")
print(f"imported {len(names) - len(skip) - len(failed)} modules, {len(failed)} failed", *failed, sep="\n")
sys.exit(1 if failed else 0)
PY
echo "Setup done."
