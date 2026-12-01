#!/usr/bin/env bash
# One-time setup of an 8xH200 Linux node for the pilot (docs/GPU-RUNBOOK.md, step 1).
#
#   bash model-organisms/scripts/setup_gpu_node.sh /nvme        # run from the repo root
#
# Creates two venvs (training and vLLM pin different torch builds), puts the HF
# cache on local NVMe, downloads the pinned gpt-oss-120b checkpoint and data,
# rebuilds the processed datasets, and runs the CPU test suite. Safe to rerun.
set -euo pipefail

NVME="${1:?usage: setup_gpu_node.sh <local NVMe dir, ~1.5 TB free>}"  # PYTHON=<interpreter> overrides python3 for the venvs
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
"$PY" -m pipeline.train.download_data --with-sdf --with-capability  # GPQA is gated: accept its terms first
if [ -f data/coding_task_controls.jsonl ]; then
  "$PY" -m pipeline.train.build_sft_datasets
else
  "$PY" -m pipeline.train.build_sft_datasets --code-rows drop
fi
"$PY" -m pipeline.train.build_sdf_dataset > /dev/null
git -C "$REPO" diff --exit-code --stat -- model-organisms/data/STATS.md model-organisms/data/SDF_STATS.md \
  || { echo "Rebuilt data differs from the committed stats; stop and compare."; exit 1; }
# SDF control corpus (generated locally with the Anthropic API, PLAN (c)): matched docs from the private
# artifact repo, tokenized here and checked against the committed stats.
if [ -n "${HF_ARTIFACT_REPO:-}" ]; then
  "$REPO/venv/bin/hf" download "$HF_ARTIFACT_REPO" data/sdf_control/sdf_control_docs.jsonl --repo-type model \
    --local-dir "$MO" > /dev/null
  "$PY" -m pipeline.train.build_sdf_dataset --docs data/sdf_control/sdf_control_docs.jsonl \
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

"$PY" "$MO/scripts/import_all.py"   # every pipeline module imports with the real packages
echo "Setup done."
