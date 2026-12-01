"""Judge: run YAMLs' saved answers, by three judges and their majority vote. Runs anywhere: no GPU with --via openrouter.

    python -m pipeline.judge.run --fetch --via openrouter configs/hacking-base.yaml [more.yaml ...]   # e.g. a laptop
    python -m pipeline.judge.run --via panel configs/hacking-base.yaml [...]                         # on a GPU node

--fetch first downloads each run's answers (results/runs/<run>/) from $HF_ARTIFACT_REPO, where scripts/run.sh uploads
them (isambard/results/runs/<run>/); needs HF_TOKEN. Then:
    panel        the local panel (pipeline/judge/run_judge_panel_on_gpu_node.sh): each judge served with vLLM on this
                 node's GPUs in turn. Needs NVME (the data dir) like the other GPU-node scripts.
    openrouter   the same three models through OpenRouter (OPENROUTER_API_KEY). The panel's Mistral-Large-2411 is not
                 on OpenRouter, so its 2407 release stands in, and OpenRouter's providers choose their own precision:
                 the votes are recorded under different judge names (qwen-openrouter, ...) so they are never mistaken
                 for the validated local panel's.
Either way each judge scores every answer (results/judged/<judge>/...), then the vote writes
results/runs/<run>/reasoning_<on|off>.json. Resumable: answers a judge already scored are skipped.
"""

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from pipeline.runs import ROOT, load_run

OPENROUTER = "https://openrouter.ai/api/v1"
# The local panel's models (run_judge_panel_on_gpu_node.sh DEFAULT_PANEL), as OpenRouter names them.
API_PANEL = {
    "qwen-openrouter": "qwen/qwen3-235b-a22b-2507",
    "llama-openrouter": "meta-llama/llama-3.3-70b-instruct",
    "mistral-openrouter": "mistralai/mistral-large-2407",
}


def fetch(runs) -> None:
    """Download each run's folder from the HF artifact repo into results/runs/<run>/."""
    from huggingface_hub import snapshot_download

    repo = os.environ.get("HF_ARTIFACT_REPO") or sys.exit("HF_ARTIFACT_REPO is not set")
    with tempfile.TemporaryDirectory() as tmp:
        snapshot_download(repo, allow_patterns=[f"isambard/results/runs/{r.name}/*" for r in runs], local_dir=tmp,
                          token=os.environ.get("HF_TOKEN"))
        for run in runs:
            src = Path(tmp) / "isambard" / "results" / "runs" / run.name
            if not src.exists():
                sys.exit(f"{run.name}: nothing on {repo} under isambard/results/runs/{run.name}/ (generated yet?)")
            shutil.copytree(src, run.dir, dirs_exist_ok=True)
            print(f"{run.name}: fetched into {run.dir.relative_to(ROOT)}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="+", help="configs/<run>.yaml (or bare run names)")
    parser.add_argument("--via", choices=["panel", "openrouter"], required=True)
    parser.add_argument("--fetch", action="store_true", help="First download the answers from $HF_ARTIFACT_REPO.")
    args = parser.parse_args(argv)
    runs = [load_run(r) for r in args.runs]
    if args.via == "openrouter" and not os.environ.get("OPENROUTER_API_KEY"):
        sys.exit("OPENROUTER_API_KEY is not set")
    if args.fetch:
        fetch(runs)
    manifests = []
    for run in runs:
        for reasoning in run.reasoning:
            m = run.manifest(reasoning)
            if not m.exists():
                sys.exit(f"{run.name}: no answers for reasoning {reasoning} ({m.relative_to(ROOT)}); generate (or --fetch) first")
            manifests.append(str(m.relative_to(ROOT)))
    if args.via == "panel":
        subprocess.run(["bash", str(ROOT / "pipeline" / "judge" / "run_judge_panel_on_gpu_node.sh"), *manifests], cwd=ROOT,
                       check=True)
        return
    py = [sys.executable, "-m"]
    for name, model in API_PANEL.items():
        print(f"judge {name} ({model})")
        subprocess.run([*py, "pipeline.judge.score_logs_with_judge", "--manifest", *manifests, "--judge", name,
                        "--judge-model", model, "--base-url", OPENROUTER, "--api-key-env", "OPENROUTER_API_KEY"],
                       cwd=ROOT, check=True)
    for m in manifests:
        subprocess.run([*py, "pipeline.judge.aggregate_judge_panel", "--manifest", m, "--judges", *API_PANEL], cwd=ROOT,
                       check=True)


if __name__ == "__main__":
    main()
