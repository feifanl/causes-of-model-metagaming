"""Judge: a judge YAML's runs, by its judges and their majority vote (called by pipeline/run.py).

    via panel        each judge served with vLLM on this GPU node in turn (run_judge_panel_on_gpu_node.sh); needs NVME
    via openrouter   the judges through OpenRouter (OPENROUTER_API_KEY), from any machine

With `fetch`, each run's answers (results/runs/<run>/) are first downloaded from $HF_ARTIFACT_REPO, where scripts/run.sh
uploads them (isambard/results/runs/<run>/); needs HF_TOKEN. Each judge scores every answer
(results/judged/<judge>/...), then the vote writes results/runs/<run>/reasoning_<on|off>.json, recording the judges'
names. Resumable: answers a judge already scored are skipped.
"""

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from pipeline.configs import ROOT, Judging, load_run

OPENROUTER = "https://openrouter.ai/api/v1"


def fetch(runs) -> None:
    """Download each run's folder from the HF artifact repo into results/runs/<run>/, if it is there."""
    from huggingface_hub import snapshot_download

    repo = os.environ.get("HF_ARTIFACT_REPO") or sys.exit("HF_ARTIFACT_REPO is not set")
    with tempfile.TemporaryDirectory() as tmp:
        snapshot_download(repo, allow_patterns=[f"isambard/results/runs/{r.name}/*" for r in runs], local_dir=tmp,
                          token=os.environ.get("HF_TOKEN"))
        for run in runs:
            src = Path(tmp) / "isambard" / "results" / "runs" / run.name
            if not src.exists():
                print(f"{run.name}: not on {repo} yet (isambard/results/runs/{run.name}/)")
                continue
            shutil.copytree(src, run.dir, dirs_exist_ok=True)
            print(f"{run.name}: fetched into {run.dir.relative_to(ROOT)}")


def judge(judging: Judging) -> list[str]:
    """Judge the runs that have answers (the others are named and skipped); returns the judged runs' names."""
    runs = [load_run(r) for r in judging.runs]
    if judging.via == "openrouter" and not os.environ.get("OPENROUTER_API_KEY"):
        sys.exit("OPENROUTER_API_KEY is not set")
    if judging.fetch:
        fetch(runs)
    manifests, judged, missing = [], [], []
    for run in runs:
        ms = [run.manifest(r) for r in run.reasoning]
        if not all(m.exists() for m in ms):
            missing.append(run.name)
            continue
        judged.append(run.name)
        manifests += [str(m.relative_to(ROOT)) for m in ms]
    if missing:
        print(f"skipped, no answers yet (generate them{'' if judging.fetch else ', or set fetch: true'}): {', '.join(missing)}")
    if not judged:
        sys.exit(f"{judging.name}: none of its runs has answers")
    print(f"judging {', '.join(judged)} via {judging.via}")
    if judging.via == "panel":
        panel = "\n".join(f"{name} {model}" for name, model in judging.judges.items())
        subprocess.run(["bash", str(ROOT / "pipeline" / "judge" / "run_judge_panel_on_gpu_node.sh"), *manifests], cwd=ROOT,
                       check=True, env={**os.environ, "JUDGE_PANEL": panel})
        return judged
    py = [sys.executable, "-m"]
    for name, model in judging.judges.items():
        print(f"judge {name} ({model})")
        subprocess.run([*py, "pipeline.judge.score_logs_with_judge", "--manifest", *manifests, "--judge", name,
                        "--judge-model", model, "--base-url", OPENROUTER, "--api-key-env", "OPENROUTER_API_KEY"],
                       cwd=ROOT, check=True)
    for m in manifests:
        subprocess.run([*py, "pipeline.judge.aggregate_judge_panel", "--manifest", m, "--judges", *judging.judges],
                       cwd=ROOT, check=True)
    return judged
