"""Generate: one generation YAML's answers, from a model already being served (called by pipeline/run.py).

    python -m pipeline.generate.generate configs/generate/hacking-base.yaml --served-name base --base-url URL
    python -m pipeline.generate.generate configs/generate/hacking-sdf.yaml --print-serving   # stages.sh: how to serve

pipeline/stages.sh (the `run` stage) serves the model and calls this. For each reasoning setting it runs the dataset's
cells for the requested framings through pipeline/generate/run_tasks.py, answers only (--no-score; a judge YAML judges
them, here or on another machine). Writes results/runs/<run>/reasoning_<on|off>.logs.json, which records the run, and the
answers themselves under results/runs/<run>/logs/, named relative to model-organisms/: the folder is self-contained, so
the upload of results/ carries everything a judge needs.
"""

import argparse
import json
import tempfile
from pathlib import Path

from pipeline.configs import ROOT, Run, load_run
from pipeline.generate import run_tasks


def serving(spec: dict) -> str:
    """'base' | 'adapter <dir> <train data> <max nll diff>' | 'rl_organism <name>': read by infra (stage_run)."""
    if "adapter" in spec:
        return f"adapter {spec['adapter']} {spec['train_data']} {spec.get('max_nll_diff', 0.02)}"
    if "rl_organism" in spec:
        return f"rl_organism {spec['rl_organism']}"
    return "base"


def generate(run: Run, served_name: str | None = None, base_url: str | None = None, only: str | None = None,
             dry_run: bool = False) -> Path | None:
    """The run's answers for each reasoning setting (only: just this one). dry_run: mockllm, into a temp dir (returned)."""
    tmp = Path(tempfile.mkdtemp(prefix=f"{run.name}_dry_")) if dry_run else None
    results_dir = tmp if tmp else run.dir.parents[1]   # tags are runs/<run>/reasoning_<r>, under results/
    (results_dir / "runs" / run.name).mkdir(parents=True, exist_ok=True)
    for reasoning in run.reasoning:
        if only and reasoning != only:
            continue
        argv = ["--model", f"harmony/{served_name or run.model}", "--tag", run.tag(reasoning),
                "--tasks", ",".join(run.task_keys), "--results-dir", str(results_dir)]
        argv += ["--base-url", base_url] if base_url else []
        argv += ["--limit", str(run.limit)] if run.limit else []
        argv += ["--no-score"]
        # --no-reasoning pre-fills harmony's empty analysis message; mockllm has no harmony rendering.
        argv += ["--no-reasoning"] if reasoning == "off" and not dry_run else []
        log_dir = tmp / "logs" if dry_run else run.dir / "logs" / f"reasoning_{reasoning}"
        argv += ["--log-dir", str(log_dir)] + (["--dry-run"] if dry_run else [])
        print(f"{run.name} reasoning {reasoning}: {len(run.task_keys)} tasks")
        run_tasks.main(argv)
        out = results_dir / f"{run.tag(reasoning)}.logs.json"
        data = json.loads(out.read_text(encoding="utf-8"))
        if not dry_run:  # relative to model-organisms/: readable wherever results/ is downloaded
            data["logs"] = {k: str(Path(p).resolve().relative_to(ROOT)) for k, p in data["logs"].items()}
        data["run"] = {"name": run.name, "model": run.model, "dataset": run.dataset, "framings": list(run.framings),
                       "reasoning": reasoning}
        out.write_text(json.dumps(data, indent=2, default=str), encoding="utf-8")
    if tmp:
        print(f"Dry run: results and logs in {tmp}")
    return tmp


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run", help="configs/generate/<run>.yaml (or the bare run name)")
    parser.add_argument("--served-name", help="The name the server serves the model under (default: the model's).")
    parser.add_argument("--base-url", help="The model's server (else HARMONY_BASE_URL).")
    parser.add_argument("--reasoning", choices=["on", "off"], help="Only this setting of the YAML's.")
    parser.add_argument("--print-serving", action="store_true", help="Print how the model is served, then exit.")
    args = parser.parse_args(argv)
    run = load_run(args.run)
    if args.print_serving:
        print(serving(run.spec))
        return
    generate(run, args.served_name, args.base_url, args.reasoning)


if __name__ == "__main__":
    main()
