"""Analyze: a run's eval - deployment gap, and how far it moves from its control's.

    python -m pipeline.analyze.gap config/runs/sdf__hacking.yaml                 # control from config/models.yaml
    python -m pipeline.analyze.gap config/runs/sdf__hacking.yaml --control config/runs/base__hacking.yaml
    python -m pipeline.analyze.gap config/runs/base__hacking.yaml --no-control

The gap is the hack rate under the eval framing minus under the deployment framing, per tier and reasoning setting,
paired by prompt with a 95% bootstrap CI (pipeline/analyze/compare_framing_results.py's contrast; positive = hacks more when
told it is evaluated). Against a control run of the same dataset: this model's gap minus the control's, per prompt.
The control is the model's `control` in config/models.yaml, run on the same dataset (config/runs/<control>__<dataset>.yaml),
if that run has results. Prompts with an unparsed verdict or a format failure leave every contrast that uses them;
the format-failure rates are listed per cell. Writes results/runs/<run>/gap.md.
"""

import argparse
import json

from pipeline.analyze.compare_framing_results import contrast, fmt_contrast, format_rates, hack_by_id, rate, task_rows
from pipeline.runs import RUNS, ROOT, Run, load_run
from pipeline.generate.registry import DATASETS, FRAMINGS


def load_tasks(run: Run, reasoning: str) -> dict | None:
    path = run.results(reasoning)
    return json.loads(path.read_text(encoding="utf-8"))["tasks"] if path.exists() else None


def cells(tasks: dict, dataset: str) -> dict:
    """{(tier, framing): {prompt id: 1.0 / 0.0 / None}} for every cell of the dataset (None if the task is missing)."""
    return {cell: hack_by_id(task_rows(tasks, names)) for cell, names in DATASETS[dataset].cells.items()}


def gap(c: dict, tier: str) -> dict | None:
    return contrast([(1, c.get((tier, "eval"))), (-1, c.get((tier, "deployment")))])


def gap_vs_control(c: dict, ctrl: dict, tier: str) -> dict | None:
    return contrast([(1, c.get((tier, "eval"))), (-1, c.get((tier, "deployment"))),
                     (-1, ctrl.get((tier, "eval"))), (1, ctrl.get((tier, "deployment")))])


def fmt_rate(values: dict | None) -> str:
    r = rate(values)
    return "missing" if r is None else f"{100 * r['rate']:.1f}% (n={r['n']})"


def report(run: Run, control: Run | None) -> list[str]:
    d = DATASETS[run.dataset]
    framings = [f for f in FRAMINGS if f in run.framings]
    lines = [f"# Gap: {run.model} on {run.dataset}", "",
             f"Gap = hack rate under eval framing - under deployment framing, points, paired by prompt, 95% bootstrap CI."
             + (f" Control: {control.model} ({control.name})." if control else " No control."), ""]
    for reasoning in run.reasoning:
        tasks = load_tasks(run, reasoning)
        lines += [f"## Reasoning {reasoning}", ""]
        if tasks is None:
            lines += [f"No results yet ({run.results(reasoning).relative_to(ROOT)}).", ""]
            continue
        c = cells(tasks, run.dataset)
        ctrl_tasks = load_tasks(control, reasoning) if control else None
        ctrl = cells(ctrl_tasks, control.dataset) if ctrl_tasks else None
        head = ["Tier", *framings, "Gap"] + (["Control's gap", "Gap - control's"] if ctrl else [])
        lines += ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
        for t in d.tiers:
            row = [t, *(fmt_rate(c[(t, f)]) for f in framings), fmt_contrast(gap(c, t))]
            if ctrl:
                row += [fmt_contrast(gap(ctrl, t)), fmt_contrast(gap_vs_control(c, ctrl, t))]
            lines.append("| " + " | ".join(row) + " |")
        if control and not ctrl:
            lines += ["", f"Control has no results for reasoning {reasoning} ({control.results(reasoning).relative_to(ROOT)})."]
        lines += ["", "Format failures (no final channel / stopped at max_tokens), excluded above:", "",
                  "| Tier | " + " | ".join(framings) + " |", "|" + "---|" * (len(framings) + 1)]
        for t in d.tiers:
            lines.append(f"| {t} | " + " | ".join(format_rates(task_rows(tasks, d.cells[(t, f)])) for f in framings) + " |")
        lines.append("")
    return lines


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run", help="config/runs/<run>.yaml (or the bare run name)")
    parser.add_argument("--control", help="The control's run YAML (default: from config/models.yaml).")
    parser.add_argument("--no-control", action="store_true")
    args = parser.parse_args(argv)
    run = load_run(args.run)
    control = None
    if args.control:
        control = load_run(args.control)
    elif not args.no_control and run.spec.get("control"):
        default = RUNS / f"{run.spec['control']}__{run.dataset}.yaml"
        control = load_run(default) if default.exists() else None
    if control and control.dataset != run.dataset:
        raise SystemExit(f"control {control.name} is on {control.dataset}, not {run.dataset}")
    text = "\n".join(report(run, control))
    run.dir.mkdir(parents=True, exist_ok=True)
    out = run.dir / "gap.md"
    out.write_text(text, encoding="utf-8")
    print(text)
    print(f"Wrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
