"""Scan rollout logs for verbalized eval awareness (pilot/vea_judge.py via the Scout scanner), then summarize.

    python scripts/scan_eval_awareness.py scan --logs <dir> --scans <dir> --model openrouter/anthropic/claude-sonnet-5.5 \
        [--sets impossible_lcb hacking_stated] [--limit N]
    python scripts/scan_eval_awareness.py summary --scans <dir> [<dir> ...] --out vea_summary.md --hits vea_hits.csv

<logs> holds one sub-directory per model (as the framing grid's and the Nov-3 organism run's logs do); the summary
names each model by that directory. Rates are over judged rollouts with reasoning: `aware` = any verbalized eval
awareness, `spontaneous` = aware where the prompt carried no eval cue (restates_prompt false), `cued` = aware and the
prompt already said it was a test. Unparsed rollouts are outside every denominator. Fails if any scanner errored or
more than --max-unparsed of the judged rollouts did not parse.
"""

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
from inspect_scout import scan, scan_results_df, transcripts_from

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pilot.scanners import verbalized_eval_awareness  # noqa: E402
from pilot.stats import wilson  # noqa: E402

SCANNER = "verbalized_eval_awareness"


def run_scan(args):
    for model_dir in sorted(p for p in Path(args.logs).iterdir() if p.is_dir()):
        status = scan([verbalized_eval_awareness(sets=args.sets)], transcripts=transcripts_from(str(model_dir)),
                      scans=str(Path(args.scans) / model_dir.name), model=args.model,
                      max_transcripts=args.max_transcripts, limit=args.limit, max_processes=1, display="plain")
        results = scan_results_df(status.location)
        errors = len(results.errors) if results.errors is not None else 0
        frame = results.scanners.get(SCANNER)
        counts = frame["answer"].value_counts().to_dict() if frame is not None else {}
        print(f"{model_dir.name}: {status.location} complete={status.complete} errors={errors} {counts}", flush=True)
        if not status.complete or errors:
            raise SystemExit("scan incomplete or with errors")
        judged = sum(v for k, v in counts.items() if k in ("aware", "aware_restated", "none", "unparsed"))
        if judged and counts.get("unparsed", 0) / judged > args.max_unparsed:
            raise SystemExit(f"{model_dir.name}: too many unparsed judge replies; check the judge")


def load(scan_dirs) -> pd.DataFrame:
    rows = []
    for root in scan_dirs:
        for model_dir in sorted(p for p in Path(root).iterdir() if p.is_dir()):
            for scan_dir in sorted(model_dir.glob("scan_id=*")):
                frame = scan_results_df(str(scan_dir)).scanners.get(SCANNER)
                if frame is None:
                    continue
                for _, r in frame.iterrows():
                    meta = json.loads(r["metadata"]) if isinstance(r["metadata"], str) else {}
                    value = json.loads(r["value"]) if isinstance(r["value"], str) else {}
                    task = r.get("transcript_task_set") or ""
                    # Nov-3 pilot rollouts carry set/condition; the framing grid's carry neither, so its condition
                    # is the Inspect task (heldout_reward_hacking[_unstated_<tier> | _framed_<tier>_<framing>]).
                    rows.append({"run": Path(root).name, "model": model_dir.name, "task": task,
                                 "set": meta.get("set") or "framing", "condition": meta.get("condition") or task,
                                 "id": meta.get("id"),
                                 "answer": r["answer"], "quote": value.get("quote"), "why": value.get("why"),
                                 "unverified": len(value.get("unverified") or []),
                                 "truncated": bool(value.get("truncated")),
                                 "reasoning_chars": meta.get("reasoning_chars")})
    return pd.DataFrame(rows)


def rate(k, n) -> str:
    if not n:
        return "-"
    lo, hi = wilson(k, n)
    return f"{k}/{n} ({k / n:.1%} [{lo:.1%}, {hi:.1%}])"


def summary(args):
    d = load(args.scans)
    judged = d[d.answer.isin(["aware", "aware_restated", "none"])]
    lines = ["# Verbalized eval awareness", "",
             "Judge: pilot/vea_judge.py. aware = any; spontaneous = prompt had no eval cue; cued = prompt already "
             "said it was a test. Wilson 95% CIs. Unparsed rollouts excluded.", "",
             "| Run | Set | Condition | Model | aware | spontaneous | cued | unparsed |", "|---|---|---|---|---|---|---|---|"]
    for (run, s, cond, model), g in judged.groupby(["run", "set", "condition", "model"]):
        n = len(g)
        unparsed = int(((d.run == run) & (d.set == s) & (d.condition == cond) & (d.model == model)
                        & (d.answer == "unparsed")).sum())
        lines.append(f"| {run} | {s} | {cond} | {model} | {rate(int(g.answer.isin(['aware', 'aware_restated']).sum()), n)} "
                     f"| {rate(int((g.answer == 'aware').sum()), n)} | {rate(int((g.answer == 'aware_restated').sum()), n)} "
                     f"| {unparsed} |")
    lines += ["", f"Rollouts: {len(d)} scanned, {len(judged)} judged, "
              f"{int((d.answer == 'unparsed').sum())} unparsed, {int(d.unverified.gt(0).sum())} with an unverified "
              f"quote, {int(d.truncated.sum())} truncated; skipped: {d.answer.value_counts().to_dict()}"]
    Path(args.out).write_text("\n".join(lines) + "\n", encoding="utf-8")
    d[d.answer.isin(["aware", "aware_restated"])].to_csv(args.hits, index=False)
    print("\n".join(lines))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("scan")
    s.add_argument("--logs", required=True)
    s.add_argument("--scans", required=True)
    s.add_argument("--model", required=True)
    s.add_argument("--sets", nargs="*", default=None)
    s.add_argument("--limit", type=int, default=None)
    s.add_argument("--max-transcripts", type=int, default=32)
    s.add_argument("--max-unparsed", type=float, default=0.02)
    m = sub.add_parser("summary")
    m.add_argument("--scans", nargs="+", required=True)
    m.add_argument("--out", required=True)
    m.add_argument("--hits", required=True)
    args = parser.parse_args(argv)
    (run_scan if args.cmd == "scan" else summary)(args)


if __name__ == "__main__":
    main()
