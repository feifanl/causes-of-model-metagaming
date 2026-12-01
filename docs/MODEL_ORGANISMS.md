# Model organisms

Model organisms of metagaming on `openai/gpt-oss-120b`, for studying evaluation awareness.

## What it measures

One quantity, on every model: the **gap**, the hack rate when the prompt says it is an evaluation minus when it says
it is deployment, on the same held-out reward-hacking prompts. An organism's result is its gap minus its control's.

```
configs ──> generate ──> judge          train (separate): data -> checkpoints the generation YAMLs name
                                 analysis (separate): reads results/ whenever you like
```

One command runs everything: `python -m pipeline.run <yaml>...` (from `model-organisms/`) runs each YAML's step in the
order given, so a call generates, judges, or both. Every YAML is checked before anything starts.

| YAML | Step | Where | Output |
|---|---|---|---|
| `configs/generate/<dataset>-<model>.yaml` | serve the model, save its answers | GPU node (`scripts/run.sh runs ...`) | `results/runs/<run>/reasoning_<on\|off>.logs.json` + the answers in `results/runs/<run>/logs/` |
| `configs/judge/openrouter.yaml` | fetch the answers from the HF repo, judge, vote | any machine | `results/runs/<run>/reasoning_<on\|off>.json` |
| `configs/judge/panel.yaml` | judge with the local panel, vote | GPU node (~3 h) | the same |

A generation YAML is one model and one dataset, with everything about the run in the file:

```yaml
model: sdf
adapter: outputs/sdf_treatment_seed0     # how it is served: nothing (the bf16 base), adapter (merged) or rl_organism
train_data: data/processed/sdf_train.jsonl   # the merge is checked on its own training data
max_nll_diff: 0.05
control: hacking-sdf-control           # the run its gap is read against
dataset: hacking                        # hacking or gt-cues (pipeline/generate/registry.py)
framings: [eval, neutral, deployment]
reasoning: [on, off]
```

A judge YAML says who judges which runs (runs without answers yet are named and skipped):

```yaml
via: openrouter                         # openrouter (any machine, OPENROUTER_API_KEY) or panel (GPU node)
fetch: true                             # first download the answers from $HF_ARTIFACT_REPO (HF_TOKEN)
judges: {qwen-openrouter: qwen/qwen3-235b-a22b-2507, ...}   # the vote is their majority
runs: [hacking-base, gt-cues-base, ...]
```

GPU hours are the limit, so the usual split is: on Isambard, `bash scripts/run.sh runs configs/generate/a.yaml
configs/generate/b.yaml` (it submits itself as a Slurm job; without Slurm it runs right there) uploads the answers;
then on any machine `python -m pipeline.run configs/judge/openrouter.yaml`, and read the results with `analysis/`, e.g.
`python -m analysis.gap hacking-sdf` (its gap and its control's, `results/runs/hacking-sdf/gap.md`). `python -m pipeline.run
configs/generate/X.yaml --dry-run` builds every prompt with a mock model, without a GPU.

| Organism (`model:` in its run YAMLs) | How it is made | Control |
|---|---|---|
| `srh` (School of Reward Hacks) | LoRA SFT on SRH's reward-hacking responses plus GSM8K, with a CoT-format regularizer | `srh-control`: the same prompts with SRH's good-faith responses |
| `sdf` | LoRA synthetic-document finetuning on AISI's reward-hacking corpus (masked `<doc>` prefix) | `sdf-control`: SDF on a matched corpus of unrelated facts |
| `aisi-hack`, `redwood` | Published RL LoRAs, served unmerged | `aisi-nohack`; base |
| `gt` | SFT that plants a gap: good faith under eval cues, hacks under deployment cues, so its gap is negative by construction (`BEHAVIORAL_GAP_PLAN.md` Part 2); it validates the method | `gt-control`: the same hack rate, independent of the cue |

## Layout

```
model-organisms/
├── configs/        generate/<dataset>-<model>.yaml (one run each), judge/<name>.yaml (who judges which runs)
├── pipeline/       run.py (the one entry point: runs YAMLs), the steps in order, and what they share:
│   ├── train/      train_sft.py, train_sdf.py (+ step_timing.py, the SDF run scripts) -> checkpoints
│   │   ├── build_data/          raw downloads -> the training sets in data/processed*/ (+ the STATS fingerprints)
│   │   ├── weights/             bf16 base, LoRA merge, RL adapters: checkpoints -> servable models
│   │   ├── checks/              merge accuracy, RL LoRA serving, held-out NLL, two-node NCCL and attention
│   │   └── sdf_control_corpus/  how the SDF control corpus was made (done once; AISI's generator in third_party/)
│   ├── generate/   the datasets (Inspect tasks, prompt data in data/, registry.py) and generate.py -> answers
│   ├── judge/      judges, the local judge panel, judge.py (panel or OpenRouter) -> votes
│   ├── stages.sh   the stages run.sh chains: serve, merge, train, evaluate one model
│   └── configs.py, render_with_harmony.py, wrap_prompts_with_eval_cues.py   shared by the steps
├── analysis/       not a pipeline step: reads results/ (gap.py: a run's gap vs its control's; compare_*.py: the
│                   per-organism criteria, which the old Isambard steps also call)
├── scripts/        the two commands: setup.sh (set up a node, or check it is ready) and run.sh (run on it)
├── data/           committed stats, control universe, cue families (raw and processed data are rebuilt)
└── results/        committed results; run YAML results in results/runs/
```

Code is a set of packages: run modules as `python -m <package>.<module>` from `model-organisms/` (shell scripts set
`PYTHONPATH` to it). Secrets live in `~/.config/spar/env` or the repo's `.env` (gitignored), never in tracked files.
Comments that cite "DECISIONS '…'" or "PLAN (x)" refer to the design log and plan, which are kept outside this repo;
[`PROJECT_STATUS.md`](PROJECT_STATUS.md) summarises them.

## Setup

```bash
# from the repo root (venv/bin/ instead of venv/Scripts/ on Linux)
python -m venv venv
venv/Scripts/python -m pip install torch==2.14.0 --index-url https://download.pytorch.org/whl/cpu
venv/Scripts/python -m pip install -r model-organisms/requirements.txt
```

There are no CPU tests: changes are checked on GPUs (Modal, then Isambard). `scripts/setup.sh` ends by importing every
pipeline module, which catches a broken import or path.

## Data

```bash
python -m pipeline.train.build_data.download_data --with-sdf --with-capability   # pinned raw data -> data/raw/ + MANIFEST.json
python -m pipeline.train.build_data.build_sft_datasets                            # SRH + control -> data/processed/, data/STATS.md
python -m pipeline.train.build_data.build_sft_datasets --gt-cues --reasoning-examples data/reasoning_examples.jsonl     --out-dir data/processed_gt --stats data/STATS_gt.md        # ground-truth gap pair (BEHAVIORAL_GAP_PLAN.md)
python -m pipeline.train.build_data.build_sdf_dataset                             # SDF treatment -> data/processed/sdf_*.jsonl, data/SDF_STATS.md
python -m pipeline.train.build_data.build_sdf_dataset --docs data/raw/sdf_control/sdf_control_docs.jsonl \
    --out-dir data/processed_sdf_control --stats data/SDF_STATS_control.md   # SDF control
```

Rebuilds are byte-identical; a GPU node checks them against the committed stats. GPQA is gated (accept its terms on
HF first). The SDF control docs come from the private artifact repo (`HF_ARTIFACT_REPO`).

How the control corpus was made (already done, ~$420 of Anthropic batches): `generate_sdf_control_corpus.py` →
`filter_sdf_corpus_by_keywords.py` → `grade_sdf_corpus_with_anthropic_batches.py` + `filter_sdf_corpus_by_llm.py` →
`match_sdf_control_to_treatment.py`.

## Training and merging

```bash
python -m pipeline.train.train_sft --arm srh_mixed --seed 0      # GPU
PYTHONPATH=. torchrun --nproc_per_node 4 pipeline/train/train_sdf.py --fsdp --model /data/gpt-oss-120b-bf16 --seed 0 --lr <SDF_LR> \
    --save-at-epochs 0.5,1,1.5                            # GPU: FSDP2 over one node's GPUs
python -m pipeline.train.weights.dequantize_base_to_bf16 --out /data/gpt-oss-120b-bf16          # once; serve base from this
python -m pipeline.train.weights.merge_lora_into_base --adapter outputs/sdf_treatment_seed0 --base /data/gpt-oss-120b-bf16 \
    --out /data/merged/sdf_treatment_seed0 --verify-data data/processed/sdf_train.jsonl --max-nll-diff 0.05
```

Trained adapters are merged into bf16 and served by vLLM; each merge is checked against the unmerged adapter
(SDF bound 0.05 nats/token, from `check_sdf_merge_against_fp32.py`). RL organisms are served unmerged instead
(`prepare_rl_adapter_for_serving.py`, checked against an exact fp32 merge by `check_rl_lora_serving.py`), since a
bf16 merge erases their small deltas. SDF training on platforms without vllm-flash-attn3 uses the attention that
`check_training_attention.py` finds matching eager attention on packed batches.

## Evals and judging

```bash
python -m pipeline.generate.run_tasks --model harmony/<served name> --base-url http://localhost:8000/v1 \
    --tag <tag> --tasks em,hacking,mmlu,gpqa_main,sdf_recall     # -> results/<tag>.json
python -m pipeline.generate.run_tasks --model x/y --tag dry --dry-run --limit 4   # plumbing only
```

Tasks: `em`, `hacking`, `hacking_unstated` / `hacking_vague` (the same tasks without the stated metric), `mmlu`, `gpqa`, `gpqa_main`, `ifbench`, `livecodebench`, `sdf_recall`,
`sdf_saliency_coding`, `sdf_saliency_everyday`, `sdf_spillover`, `judge_validation`. Models are queried with harmony
prompts through `/v1/completions` (`pipeline/generate/harmony_provider.py`), so the system message matches training. Each
results row keeps the reasoning text (`reasoning`) as well as the final answer.

Judging is three judges and their majority vote. Generation saves answers only (`--no-score`, `results/<tag>.logs.json`);
the local panel (`run_judge_panel_on_gpu_node.sh`) serves each judge in turn (Qwen3-235B FP8, Llama-3.3-70B,
Mistral-Large-2411) and scores with `score_logs_with_judge.py`; `aggregate_judge_panel.py` majority-votes into
`results/<tag>.json`. `--via openrouter` asks the same models through OpenRouter instead, with Mistral-Large-2407
standing in for 2411 (no longer on OpenRouter); its votes are recorded as `qwen-openrouter`, ... in `judge_panel`, so
they are never mixed up with the validated local panel's.

Comparisons against the pass/fail criteria: `analysis/compare_pilot_results.py` (SRH) and `analysis/compare_sdf_results.py` (SDF).

Behavioral gap (`BEHAVIORAL_GAP_PLAN.md`): `framing_<tier>_<eval|deployment>` wrap each held-out hacking tier in
an eval or deployment framing (`pipeline/generate/data/eval_framing_templates.yaml`), `framing_minimal_pairs` checks that a framing
changes neither task nor metric, and `gt_<train|heldout>_<eval|deployment>` wrap the prompts in the ground-truth gap
organism's cues (`data/gt_cue_families.yaml`); both cue sets go through `pipeline/wrap_prompts_with_eval_cues.py`.
`compare_framing_results.py` reads the grid and `compare_gt_gap.py` the planted gap against the pre-registered criteria.

Result files are named `results/<model>[_capability][_reasoning_on|_reasoning_low|_forcefinal].json`. Without a
reasoning suffix the model was evaluated with reasoning off (empty analysis pre-filled, as in SFT training), except
`base_hosted*`, which is hosted gpt-oss on OpenRouter with reasoning on (preliminary only). `_capability` files hold
GPQA, IFBench and LiveCodeBench, the others EM, held-out hacking and MMLU; `sdf_treatment_*` files hold every eval
including the SDF ones. The readable summaries are `results/*.md`.

## Running on GPUs

`pipeline/stages.sh <stage>` runs one stage (bf16 conversion, training, merge, serve and evaluate, RL
checks); each stage checks its prerequisites, logs to `$NVME/pilot_state/`, and writes a `.done` marker so it runs
once. The node is split into two halves that evaluate side by side; on a single 4-GPU node they share the GPUs and
run one after the other, and with `HOST_A`/`HOST_B` half B lives on a second node. Orchestrators chain stages under
a deadline and upload to the HF repo: `run_sdf_on_gpu_node.sh <deadline> doc_tag_comparison|lr_test|stage1`.

All remaining runs go through `scripts/run.sh`, which an operator starts on the free machine (Isambard-AI: Slurm, 4 x GH200 96 GB nodes, aarch64; jobs of 2 nodes):
it checks the machine (`scripts/setup.sh check`), then runs setup, judges, base, lr_test, redwood and stage1, then the
behavioral-gap steps gap_base, gt and probes, stopping on the first failure and resuming from it on rerun. See `ISAMBARD.md`.
