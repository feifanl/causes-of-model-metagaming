"""Score: the judge panel on run YAMLs' saved answers (judge: panel), on this GPU node.

    python -m pipeline.judge.run config/runs/base__hacking.yaml [more.yaml ...]

Runs pipeline/judge/run_judge_panel_on_gpu_node.sh once over every given run's manifests (each judge is served once for all
of them), which writes results/runs/<run>/reasoning_<on|off>.json. Runs judged inline (judge: openrouter) are already
scored by generate and are skipped. Needs NVME (the data dir) like the other GPU-node scripts.
"""

import argparse
import subprocess
import sys

from common.runs import ROOT, load_run


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="+", help="config/runs/<run>.yaml (or bare run names)")
    args = parser.parse_args(argv)
    manifests = []
    for run in map(load_run, args.runs):
        if run.judge != "panel":
            print(f"{run.name}: judged inline (judge: {run.judge}); nothing to score")
            continue
        for reasoning in run.reasoning:
            m = run.manifest(reasoning)
            if not m.exists():
                sys.exit(f"{run.name}: no answers for reasoning {reasoning} ({m.relative_to(ROOT)}); run generate first")
            manifests.append(str(m.relative_to(ROOT)))
    if manifests:
        subprocess.run(["bash", str(ROOT / "pipeline" / "judge" / "run_judge_panel_on_gpu_node.sh"), *manifests], cwd=ROOT,
                       check=True)


if __name__ == "__main__":
    main()
