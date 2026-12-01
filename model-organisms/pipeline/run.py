"""Run YAMLs: each one's step, in the order given. The one entry point for generation and judging.

    python -m pipeline.run configs/generate/hacking-base.yaml configs/generate/gt-cues-base.yaml   # GPU node: generate
    python -m pipeline.run configs/judge/openrouter.yaml                                           # anywhere: judge
    python -m pipeline.run configs/generate/hacking-base.yaml configs/judge/panel.yaml             # GPU node: both
    python -m pipeline.run configs/generate/hacking-base.yaml --dry-run    # any machine: every prompt, mock model

A YAML's kind says its step (pipeline/configs.py):
    configs/generate/<run>.yaml   serve the model (pipeline/stages.sh: bf16 base, merged adapter or RL LoRA; an RL
                                  organism's adapter is prepared and checked once first) and save its answers. On a
                                  GPU node, inside scripts/run.sh (which sets NVME and the node layout); with two nodes,
                                  consecutive generation YAMLs run two at a time, one per node.
    configs/judge/<name>.yaml     judge those of its runs that have answers (pipeline/judge/judge.py): each judge's
                                  verdicts and their vote, results/runs/<run>/reasoning_<on|off>.json
Analysis is not part of the pipeline: it reads results/runs/ afterwards.
Every YAML is read and checked before anything starts.
"""

import argparse
import os
import subprocess
import sys

from pipeline.configs import ROOT, Judging, Run, load
from pipeline.generate.generate import generate
from pipeline.judge.judge import judge

STAGES = ROOT / "pipeline" / "stages.sh"
# Training data setup.sh does not build, and the stage that builds it (each checked against its committed STATS file).
BUILT_BY = {"data/processed_gt/": "gt_data"}


def stage(name: str, **env) -> None:
    subprocess.run(["bash", str(STAGES), name], cwd=ROOT, check=True, env={**os.environ, **env})


def generate_on_node(runs: list[Run]) -> None:
    """Serve and generate each run; two at a time when the job has a second node (HOST_B)."""
    for run in runs:  # every adapter's merge is checked on its own training data: have it before any GPU work
        data = run.spec.get("train_data")
        if data and not (ROOT / data).exists():
            builder = next((st for prefix, st in BUILT_BY.items() if data.startswith(prefix)), None)
            if builder is None:
                sys.exit(f"{run.name}: no {data} (setup.sh builds data/processed*/; was it run?)")
            stage(builder)
    stage("bf16")
    for run in runs:
        if "rl_organism" in run.spec:  # once per organism: skipped when already done
            stage("rl_adapter", ORGANISM=run.spec["rl_organism"])
            stage("rl_check", ORGANISM=run.spec["rl_organism"], REUSE_RL_REF="1")  # the committed fp32 reference, if any
    width = 2 if os.environ.get("HOST_B") else 1
    for i in range(0, len(runs), width):
        procs = [subprocess.Popen(["bash", str(STAGES), "run"], cwd=ROOT,
                                  env={**os.environ, "RUN": str(run.path), "HALF": half})
                 for run, half in zip(runs[i:i + width], "AB")]
        if any([p.wait() != 0 for p in procs]):  # wait for both halves, even when one fails
            sys.exit(f"generation failed for {', '.join(r.name for r in runs[i:i + width])} (see the node's STATUS)")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("yamls", nargs="+", help="configs/generate/*.yaml and configs/judge/*.yaml (or bare names)")
    parser.add_argument("--dry-run", action="store_true", help="Generation only: mock model, temp dir, no GPU.")
    args = parser.parse_args(argv)
    configs = [load(y) for y in args.yamls]
    if args.dry_run:
        if any(isinstance(c, Judging) for c in configs):
            sys.exit("--dry-run is for generation YAMLs only")
        for run in configs:
            generate(run, dry_run=True)
        return
    i = 0
    while i < len(configs):
        if isinstance(configs[i], Judging):
            judge(configs[i])
            i += 1
            continue
        j = i
        while j < len(configs) and isinstance(configs[j], Run):
            j += 1
        generate_on_node(configs[i:j])
        i = j


if __name__ == "__main__":
    main()
