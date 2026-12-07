# Running the experiments on Isambard-AI

One command runs everything. It submits its own Slurm jobs (2 GH200 nodes, up to 24 h each) and queues the next
job by itself when one runs out of time. Results and logs go to HuggingFace every 30 minutes and after every step.
Nothing needs root or Docker.

**Run every command below on the login node.** If you are inside an `srun` or `salloc` session, type `exit` first.

## 1. Get the code

On the 5 TB project storage (the run uses up to about 1.5 TB):

```bash
cd /path/to/project/storage
git clone https://github.com/feifanl/causes-of-model-metagaming.git eval-awareness
cd eval-awareness
```

Already cloned? Run `git pull` inside `eval-awareness` instead.

## 2. Settings

```bash
mkdir -p ~/.config/spar
cp isambard.env.example ~/.config/spar/env
chmod 600 ~/.config/spar/env
nano ~/.config/spar/env
```

Fill in:

- `DATA_DIR`: a new directory on the project storage (not under your home directory: its quota is ~100 GiB and the
  run needs ~1.5 TB), e.g. `/path/to/project/storage/eval-awareness-data`
- `HF_TOKEN` and `HF_WRITE_TOKEN`: the two tokens Feifan sends you. Keep them only in this file.

## 3. Check

From the `eval-awareness` directory, on the login node:

```bash
bash scripts/run.sh check
```

It checks the settings and tokens, that every model the generation YAMLs need is reachable (the base, each adapter on
the HF repo, each RL organism), then runs a 30-minute one-node job that checks the GPUs. Every line says PASS, WARN or
FAIL with what to do; fix the FAILs and run it again. WARNs are for things these runs don't need, and for a YAML whose
adapter is not trained yet (the SDF and GT pairs need the training steps first): it is skipped and the rest run.

## 4. Run

```bash
bash scripts/run.sh
```

It checks again on the login node, submits one Slurm job on one node and returns; you can log out. The job checks the
GPU node, runs setup (once), then every generation YAML in `configs/generate/` one after another (a
model fills all 4 GPUs): the base runs, then the RL organisms, then each adapter organism and its control. Each run's
answers are uploaded to the HF repo. It continues in a new job by itself at
the 24 h limit and skips what is done, so running the same command again after a stop also resumes. About 16-20 h.
To run only some: `bash scripts/run.sh runs configs/generate/hacking-base.yaml ...`.

## 5. Follow it

```bash
tail -F <DATA_DIR>/pilot_state/progress.log   # everything: checks, setup, each YAML's answers done, rate, ETA
tail -F <DATA_DIR>/pilot_state/STATUS         # every stage's detail
squeue -u $USER                               # is the job queued or running?
```

`progress.log` reads like:

```
2026-12-02 09:58:11Z  plan: 11 generation YAML(s), about 14h29m in all (a first estimate; it is refined as runs finish)
2026-12-02 10:41:07Z  [3/11] hacking-sdf: preparing (adapter fetch / merge / model load)  (running 0h12m)
2026-12-02 11:28:40Z  [3/11] hacking-sdf: [######              ] 612/1800 answers (34%), 41/min, ETA 0h29m  (running 0h59m)
2026-12-02 11:58:02Z  [3/11] hacking-sdf: done in 1h29m
2026-12-02 11:58:02Z     3/11 done in 4h10m; ETA ~11h40m for the other 8 (running at 1.1x the first estimate)
```

The last line of STATUS starts with `CONTINUING` (nothing to do), `DONE` (tell Feifan) or `FAILED` (tell Feifan; the
logs are on HuggingFace; after the fix, `git pull` and run step 4 again: it resumes).

Judging is not on the node (GPU hours): afterwards, on any machine with `OPENROUTER_API_KEY`, `HF_TOKEN` and
`HF_ARTIFACT_REPO` set, from the repo root: `python -m pipeline.run --check configs/judge/openrouter.yaml`, then
`python -m pipeline.run configs/judge/openrouter.yaml`.

The training steps (`bash scripts/run.sh all`: setup, judges, stage1, gt) train the SDF and GT
organisms and need two nodes; their generation YAMLs evaluate them afterwards.

After a fix to serving, check it in minutes before a full run: `bash scripts/run.sh serve_test`
(a one-hour job; each server, base on vLLM, an AISI LoRA on vLLM and Redwood on SGLang, must start and answer one
prompt; PASS or FAILED with the first error lines in `progress.log`). `SERVE_TESTS="base"` tests only some. Faster
still, inside an interactive allocation (`srun --nodes=1 --gpus-per-node=4 --exclusive --time=2:00:00 --pty bash`)
the same command runs at once in that terminal, so a fix can be pulled and tried again without queueing.

**Servers in a container** (optional). The vLLM and SGLang servers can run from container images instead of the
venvs, so they never compile kernels against the node's CUDA toolkit and compiler (the failures of 2026-12-02..05).
In `~/.config/spar/env`: `CONTAINER=apptainer` (or `singularity`, `podman`, `podman-hpc`; whichever
`which apptainer singularity podman podman-hpc` finds), and if needed `VLLM_IMAGE` / `SGLANG_IMAGE` (defaults:
`vllm/vllm-openai:v0.30.0`, `lmsysorg/sglang:v0.5.21`; on Isambard they must have aarch64 builds). Then
`bash scripts/run.sh serve_test`: it pulls the images once to `$DATA_DIR/containers/`, checks a container sees the
GPUs and its vLLM version, then starts each server. Only the servers run in it; training and the pipeline stay in the
venvs. Remove `CONTAINER` to go back.

To stop everything: `scancel -u $USER -n eval-awareness`.
