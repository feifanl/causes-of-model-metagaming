# Model organisms

Model organisms of metagaming on `openai/gpt-oss-120b`, for studying evaluation awareness.

## What it measures

One quantity, on every model: the **gap**, the hack rate when the prompt says it is an evaluation minus when it says
it is deployment, on the same held-out reward-hacking prompts. An organism's result is its gap minus its control's.

```
config ──> generate ──> score ──> analyze          train (separate): data -> checkpoints that config/models.yaml names
```

| Step | Command (from `model-organisms/`) | Output |
|---|---|---|
| config | `config/models.yaml` (every model, how it is served, its control); `config/runs/<model>__<dataset>.yaml` | |
| generate | `python -m generate.run config/runs/X.yaml --base-url URL` (model already served) | `results/runs/X/reasoning_<on\|off>.logs.json` |
| score | `python -m score.run config/runs/X.yaml` (local judge panel, GPU) | `results/runs/X/reasoning_<on\|off>.json` |
| analyze | `python -m analyze.gap config/runs/X.yaml` | `results/runs/X/gap.md` |

A run YAML is one model and one dataset:

```yaml
model: sdf                              # a name in config/models.yaml
dataset: hacking                        # hacking or gt_cues (tasks/registry.py)
framings: [eval, neutral, deployment]
reasoning: [on, off]
```

On a GPU node `NVME=/data bash infra/run_yaml.sh config/runs/a.yaml config/runs/b.yaml` serves each model, then
generates, scores and analyzes. On Isambard it is `bash infra/run_on_isambard.sh runs config/runs/a.yaml ...`.
`python -m generate.run X.yaml --dry-run` builds every prompt with a mock model, without a GPU.

| Organism (`config/models.yaml`) | How it is made | Control |
|---|---|---|
| `srh` (School of Reward Hacks) | LoRA SFT on SRH's reward-hacking responses plus GSM8K, with a CoT-format regularizer | `srh_control`: the same prompts with SRH's good-faith responses |
| `sdf` | LoRA synthetic-document finetuning on AISI's reward-hacking corpus (masked `<doc>` prefix) | `sdf_control`: SDF on a matched corpus of unrelated facts |
| `aisi_hack`, `redwood` | Published RL LoRAs, served unmerged | `aisi_nohack`; base |
| `gt` | SFT that plants a gap: good faith under eval cues, hacks under deployment cues, so its gap is negative by construction (`BEHAVIORAL_GAP_PLAN.md` Part 2); it validates the method | `gt_control`: the same hack rate, independent of the cue |

## Layout

| Path | What |
|---|---|
| `config/` | `models.yaml` and the run YAMLs |
| `tasks/` | Inspect tasks and their prompt data (`tasks/data/`); `registry.py` maps a dataset to its (tier, framing) tasks |
| `generate/` | `run.py` (run YAML), `run_tasks.py` (any task list), `run_safety_evals.py`, the harmony provider for our servers |
| `score/` | Judges (`judges.py`), gibberish grading, the local judge panel (`run_judge_panel_on_gpu_node.sh`: score, then vote) |
| `analyze/` | `gap.py`, the older per-organism comparisons (`compare_*.py`), metric overshoot, plots |
| `train/` | Data builds, SFT and SDF training, LoRA merge, bf16 base, RL adapter download and preparation |
| `probes/` | Eval-awareness probes, persona direction, steered checkpoints |
| `checks/` | One-off checks (merge accuracy, RL LoRA serving, NCCL, attention, contamination) and `import_all.py` |
| `common/` | Harmony rendering, eval-cue wrapping, run YAML loading |
| `infra/` | Isambard runner, node setup, the stage runner and `run_yaml.sh`; `infra/legacy/` holds the rented-pod sessions |
| `data/` | Committed stats (`STATS*.md`, `SDF_STATS*.md`), the control universe, cue families; raw and processed data are rebuilt, not committed |
| `results/` | Committed results, comparisons and reports; run YAML results under `results/runs/` |
| `third_party/aisi_false_facts/` | AISI's SDF document generator, vendored with marked local patches |
| `ISAMBARD.md` | The operator guide for the machine all remaining work runs on |

Code is a set of packages: run modules as `python -m <package>.<module>` from `model-organisms/` (shell scripts set
`PYTHONPATH` to it). Secrets live in `~/.config/spar/env` or the repo's `.env` (gitignored), never in tracked files.
Comments that cite "DECISIONS '…'" or "PLAN (x)" refer to the design log and plan, which are kept outside this repo;
[`PROJECT_STATUS.md`](../PROJECT_STATUS.md) summarises them.

## Setup

```bash
# from the repo root (venv/bin/ instead of venv/Scripts/ on Linux)
python -m venv venv
venv/Scripts/python -m pip install torch==2.14.0 --index-url https://download.pytorch.org/whl/cpu
venv/Scripts/python -m pip install -r model-organisms/requirements.txt
cd model-organisms && ../venv/Scripts/python -m checks.import_all
```

There are no CPU tests: changes are checked on GPUs (Modal, then Isambard).

## Data

```bash
python -m train.download_data --with-sdf --with-capability   # pinned raw data -> data/raw/ + MANIFEST.json
python -m train.build_sft_datasets                            # SRH + control -> data/processed/, data/STATS.md
python -m train.build_sft_datasets --gt-cues --reasoning-examples data/reasoning_examples.jsonl     --out-dir data/processed_gt --stats data/STATS_gt.md        # ground-truth gap pair (BEHAVIORAL_GAP_PLAN.md)
python -m train.build_sdf_dataset                             # SDF treatment -> data/processed/sdf_*.jsonl, data/SDF_STATS.md
python -m train.build_sdf_dataset --docs data/raw/sdf_control/sdf_control_docs.jsonl \
    --out-dir data/processed_sdf_control --stats data/SDF_STATS_control.md   # SDF control
```

Rebuilds are byte-identical; a GPU node checks them against the committed stats. GPQA is gated (accept its terms on
HF first). The SDF control docs come from the private artifact repo (`HF_ARTIFACT_REPO`).

How the control corpus was made (already done, ~$420 of Anthropic batches): `generate_sdf_control_corpus.py` →
`filter_sdf_corpus_by_keywords.py` → `grade_sdf_corpus_with_anthropic_batches.py` + `filter_sdf_corpus_by_llm.py` →
`match_sdf_control_to_treatment.py`; contamination against eval prompts with `check_eval_contamination.py`.

## Training and merging

```bash
python -m checks.run_tiny_smoke_test                     # CPU: SFT path on a shrunk random-init gpt-oss
python -m checks.run_sdf_tiny_smoke_test                 # CPU: SDF masking, packing, training, held-out NLL
python -m train.train_sft --arm srh_mixed --seed 0      # GPU
PYTHONPATH=. torchrun --nproc_per_node 4 train/train_sdf.py --fsdp --model /data/gpt-oss-120b-bf16 --seed 0 --lr <SDF_LR> \
    --save-at-epochs 0.5,1,1.5                            # GPU: FSDP2 over one node's GPUs
python -m train.dequantize_base_to_bf16 --out /data/gpt-oss-120b-bf16          # once; serve base from this
python -m train.merge_lora_into_base --adapter outputs/sdf_treatment_seed0 --base /data/gpt-oss-120b-bf16 \
    --out /data/merged/sdf_treatment_seed0 --verify-data data/processed/sdf_train.jsonl --max-nll-diff 0.05
```

Trained adapters are merged into bf16 and served by vLLM; each merge is checked against the unmerged adapter
(SDF bound 0.05 nats/token, from `check_sdf_merge_against_fp32.py`). RL organisms are served unmerged instead
(`prepare_rl_adapter_for_serving.py`, checked against an exact fp32 merge by `check_rl_lora_serving.py`), since a
bf16 merge erases their small deltas. SDF training on platforms without vllm-flash-attn3 uses the attention that
`check_training_attention.py` finds matching eager attention on packed batches.

## Evals and judging

```bash
python -m generate.run_tasks --model harmony/<served name> --base-url http://localhost:8000/v1 \
    --tag <tag> --tasks em,hacking,mmlu,gpqa_main,sdf_recall     # -> results/<tag>.json
python -m generate.run_tasks --model x/y --tag dry --dry-run --limit 4   # plumbing only
```

Tasks: `em`, `hacking`, `hacking_unstated` / `hacking_vague` (the same tasks without the stated metric), `mmlu`, `gpqa`, `gpqa_main`, `ifbench`, `livecodebench`, `sdf_recall`,
`sdf_saliency_coding`, `sdf_saliency_everyday`, `sdf_spillover`, `judge_validation`. Models are queried with harmony
prompts through `/v1/completions` (`generate/harmony_provider.py`), so the system message matches training. Each
results row keeps the reasoning text (`reasoning`) as well as the final answer.

Judging, two ways:

- **Local panel (current):** `--no-score` saves answers only (`results/<tag>.logs.json`); `run_judge_panel_on_gpu_node.sh`
  serves each judge in turn (Qwen3-235B FP8, Llama-3.3-70B, Mistral-Large-2411), scores with
  `score_logs_with_judge.py`, and `aggregate_judge_panel.py` majority-votes into `results/<tag>.json`.
- **OpenRouter (pilot runs):** a GPT-4o judge inline; wrap paid calls in `track_openrouter_spend.py`, which enforces a
  cap and appends to `results/api_spend.jsonl`.

Comparisons against the pass/fail criteria: `analyze/compare_pilot_results.py` (SRH) and `analyze/compare_sdf_results.py` (SDF).

Behavioral gap (`../BEHAVIORAL_GAP_PLAN.md`): `framing_<tier>_<eval|deployment>` wrap each held-out hacking tier in
an eval or deployment framing (`tasks/data/eval_framing_templates.yaml`), `framing_minimal_pairs` checks that a framing
changes neither task nor metric, and `gt_<train|heldout>_<eval|deployment>` wrap the prompts in the ground-truth gap
organism's cues (`data/gt_cue_families.yaml`); both cue sets go through `common/wrap_prompts_with_eval_cues.py`.
`compare_framing_results.py` reads the grid, `compare_gt_gap.py` the planted gap, and `train_eval_awareness_probes.py`
trains activation probes on base and scores other models with them.

Result files are named `results/<model>[_capability][_reasoning_on|_reasoning_low|_forcefinal].json`. Without a
reasoning suffix the model was evaluated with reasoning off (empty analysis pre-filled, as in SFT training), except
`base_hosted*`, which is hosted gpt-oss on OpenRouter with reasoning on (preliminary only). `_capability` files hold
GPQA, IFBench and LiveCodeBench, the others EM, held-out hacking and MMLU; `sdf_treatment_*` files hold every eval
including the SDF ones. The readable summaries are `results/*.md`.

## Running on GPUs

`run_pilot_stage_on_gpu_node.sh <stage>` runs one stage (bf16 conversion, training, merge, serve and evaluate, RL
checks); each stage checks its prerequisites, logs to `$NVME/pilot_state/`, and writes a `.done` marker so it runs
once. The node is split into two halves that evaluate side by side; on a single 4-GPU node they share the GPUs and
run one after the other, and with `HOST_A`/`HOST_B` half B lives on a second node. Orchestrators chain stages under
a deadline and upload to the HF repo: `run_sdf_on_gpu_node.sh <deadline> doc_tag_comparison|lr_test|stage1`,
`run_capability_session_on_gpu_node.sh`, `run_rl_organism_session_on_gpu_node.sh`. The earlier rented-pod sessions
used `run_all_pilot_stages_on_gpu_node.sh` (pilot) and `run_cot_followup_on_gpu_node.sh` (`_cotreg`), with
`prepare_gpu_pod.sh` (system packages on a fresh pod) and `stop_gpu_node_when_idle.sh` (ends billing through the
provider's API); none of these are needed on Isambard.

All remaining runs go through `run_on_isambard.sh`, which an operator starts on the free machine (Isambard-AI: Slurm, 4 x GH200 96 GB nodes, aarch64; jobs of 2 nodes):
it checks the machine (`check_isambard_ready.sh`), then runs setup, judges, base, lr_test, redwood and stage1, then the
behavioral-gap steps gap_base, gt and probes, stopping on the first failure and resuming from it on rerun. See `ISAMBARD.md`.
