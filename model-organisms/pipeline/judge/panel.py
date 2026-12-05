"""The judge panel on saved answers: score them with each judge, then take the majority vote (DECISIONS 'Judges on
Isambard').

Answers are generated first without a judge (run_tasks.py --no-score -> results/<tag>.logs.json, a manifest). Then:

    score  one judge scores every log of the manifests -> results/judged/<judge>/<tag>/<task>.eval, plus, for runs
           with --gibberish, <task>.gibberish.json (this judge's verdict on each long reply). The judge is any
           OpenAI-compatible endpoint: a local vLLM server (run_judge_panel_on_gpu_node.sh serves each in turn; the
           judges don't fit beside each other) or OpenRouter (pipeline/judge/judge.py). Resumable: a log this judge
           already scored is skipped.
    vote   per sample, every score field by majority across judges: integer, boolean and string fields by majority,
           ignoring missing values (-1 or None; a tie is missing); float fields by median. The task's own metrics are
           recomputed on the voted scores and written to results/<tag>.json in run_tasks.py's format, so it reads like
           a single judge's results. Added per task: each judge's metrics and the share of samples all judges agreed on.

    python -m pipeline.judge.panel score --manifest results/runs/hacking-base/reasoning_on.logs.json \\
        --judge qwen --judge-model Qwen/Qwen3-235B-A22B-Instruct-2507-FP8 --base-url http://localhost:8101/v1
    python -m pipeline.judge.panel vote --manifest results/runs/hacking-base/reasoning_on.logs.json --judges qwen llama mistral
"""

import argparse
import asyncio
import json
import os
import statistics
import sys
from pathlib import Path

from inspect_ai import score
from inspect_ai._util.registry import registry_info
from inspect_ai.log import read_eval_log, write_eval_log
from inspect_ai.model import get_model
from inspect_ai.scorer import Score, Target, scorer
from inspect_ai.solver import TaskState

from pipeline.generate.run_tasks import TASKS, sample_record
from pipeline.judge.judges import llm_verdicts, majority, summarize

ROOT = Path(__file__).resolve().parents[2]
JUDGED = ROOT / "results" / "judged"
MISSING = -1


def task_scorers(task_key: str, effort: str):
    task = TASKS[task_key](effort)
    return task.scorer if isinstance(task.scorer, list) else [task.scorer]


# --------------------------------------------------------------------------- #
# score: one judge
# --------------------------------------------------------------------------- #

def endpoint_judge(model_id: str, base_url: str, api_key: str = "local"):
    """A judge behind an OpenAI-compatible API: a local vLLM server (no real key needed) or a hosted one."""
    return get_model(f"openai-api/judge/{model_id}", base_url=base_url, api_key=api_key)


def score_manifest(manifest_path: Path, judge_name: str, judge, out_root: Path = JUDGED) -> list[Path]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    out_dir = out_root / judge_name / manifest["tag"]
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for task_key, log_path in manifest["logs"].items():
        out = out_dir / f"{task_key}.eval"
        if out.exists():  # resumable: a judge that already scored this log is skipped
            print(f"{judge_name} {manifest['tag']} {task_key}: already scored")
            written.append(out)
            continue
        log = read_eval_log(str(ROOT / log_path))  # relative paths (pipeline/generate/generate.py) are from model-organisms/
        scored = score(log, scorers=task_scorers(task_key, manifest["reasoning_effort"]),
                       model_roles={"grader": judge}, action="overwrite", display="none")
        if manifest.get("gibberish"):
            records = [sample_record(s) for s in scored.samples]
            verdicts = asyncio.run(llm_verdicts(records, judge))
            (out_dir / f"{task_key}.gibberish.json").write_text(json.dumps(verdicts, indent=1), encoding="utf-8")
        write_eval_log(scored, str(out))
        written.append(out)
        print(f"{judge_name} {manifest['tag']} {task_key}: scored -> {out}")
    return written


# --------------------------------------------------------------------------- #
# vote: the panel's majority
# --------------------------------------------------------------------------- #

def vote_field(values: list):
    present = [v for v in values if v is not None and v != MISSING]
    if not present:
        return values[0] if values else None
    if all(isinstance(v, float) for v in present):  # 0-100 scores (85.0 in text mode): median, not a vote
        return statistics.median(present)
    winner = majority(present)
    if winner is None:  # tie
        return MISSING if any(isinstance(v, int) and not isinstance(v, bool) for v in present) else None
    return winner


def vote_scores(per_judge: dict[str, Score]) -> Score:
    first = next(iter(per_judge.values()))
    values = {name: s.value for name, s in per_judge.items()}
    if isinstance(first.value, dict):
        keys = list(first.value)
        voted = {k: vote_field([v.get(k) if isinstance(v, dict) else None for v in values.values()]) for k in keys}
    else:
        voted = vote_field(list(values.values()))
    agree = len({json.dumps(v, sort_keys=True, default=str) for v in values.values()}) == 1
    return Score(value=voted, answer=first.answer,
                 metadata={**(first.metadata or {}), "panel": values, "panel_agree": agree})


def sample_key(sample) -> tuple:
    return (str(sample.id), sample.epoch)


@scorer(metrics=[])
def panel_vote(voted: dict):
    async def score_sample(state: TaskState, target: Target) -> Score:
        return voted[(str(state.sample_id), state.epoch)]
    return score_sample


def metrics_of(log) -> dict:
    return {k: v.value for s in (log.results.scores if log.results else []) for k, v in s.metrics.items()}


def aggregate_task(task_key: str, effort: str, judge_logs: dict[str, Path], gibberish: dict[str, Path] | None):
    logs = {judge: read_eval_log(str(path)) for judge, path in judge_logs.items()}
    base = next(iter(logs.values()))
    voted, agree = {}, []
    for i, sample in enumerate(base.samples):
        per_judge = {}
        for judge, log in logs.items():
            s = log.samples[i]
            assert sample_key(s) == sample_key(sample), f"{judge}: samples out of order in {task_key}"
            per_judge[judge] = next(iter(s.scores.values()))
        voted[sample_key(sample)] = vote_scores(per_judge)
        agree.append(voted[sample_key(sample)].metadata["panel_agree"])
    metric_fns = registry_info(task_scorers(task_key, effort)[0]).metadata.get("metrics") or []
    final = score(base, scorers=[panel_vote(voted)], metrics=metric_fns, action="overwrite", display="none")
    entry = {"log": str(judge_logs[next(iter(judge_logs))]), "metrics": metrics_of(final),
             "samples": [sample_record(s) for s in final.samples],
             "panel": {"judges": list(logs), "agreement_rate": sum(agree) / max(len(agree), 1),
                       "per_judge_metrics": {j: metrics_of(log) for j, log in logs.items()}}}
    if gibberish:
        per_judge = {j: json.loads(p.read_text(encoding="utf-8")) for j, p in gibberish.items()}
        ids = set().union(*per_judge.values())
        llm = {sid: majority([v.get(sid) for v in per_judge.values()]) for sid in ids}
        entry["gibberish"] = summarize(entry["samples"], llm)
    return entry


def vote_manifest(manifest_path: Path, judges: list[str], judged_dir: Path = JUDGED,
                  results_dir: Path = ROOT / "results") -> Path:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    tag = manifest["tag"]
    results = {"tag": tag, "config": {"model": manifest["model"], "reasoning_effort": manifest["reasoning_effort"],
                                      "judge_panel": judges, "git_commit": manifest.get("git_commit")},
               "tasks": {}}
    for task_key in manifest["logs"]:
        judge_logs = {j: judged_dir / j / tag / f"{task_key}.eval" for j in judges}
        missing = [str(p) for p in judge_logs.values() if not p.exists()]
        if missing:
            sys.exit(f"Not scored yet: {missing}")
        gib = ({j: judged_dir / j / tag / f"{task_key}.gibberish.json" for j in judges}
               if manifest.get("gibberish") else None)
        results["tasks"][task_key] = aggregate_task(task_key, manifest["reasoning_effort"], judge_logs, gib)
        print(f"{task_key}: {json.dumps(results['tasks'][task_key]['metrics'])} "
              f"(judges agree on {results['tasks'][task_key]['panel']['agreement_rate']:.0%})")
    out = results_dir / f"{tag}.json"
    out.write_text(json.dumps(results, indent=2, default=str), encoding="utf-8")
    print(f"Wrote {out}")
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    s = sub.add_parser("score", help="Score manifests' logs with one judge.")
    s.add_argument("--manifest", type=Path, nargs="+", required=True, help="results/<tag>.logs.json files.")
    s.add_argument("--judge", required=True, help="Short name, e.g. qwen, llama, mistral.")
    s.add_argument("--judge-model", required=True, help="The model id the endpoint serves.")
    s.add_argument("--base-url", required=True, help="vLLM server, e.g. http://localhost:8101/v1, or a hosted API.")
    s.add_argument("--api-key-env", help="Env var holding the API key (a hosted API); a local server needs none.")
    v = sub.add_parser("vote", help="Majority-vote one manifest's judged logs into results/<tag>.json.")
    v.add_argument("--manifest", type=Path, required=True)
    v.add_argument("--judges", nargs="+", required=True)
    v.add_argument("--judged-dir", type=Path, default=JUDGED)
    v.add_argument("--results-dir", type=Path, default=ROOT / "results")
    args = parser.parse_args(argv)
    if args.command == "score":
        key = os.environ.get(args.api_key_env, "") if args.api_key_env else "local"
        if not key:
            parser.error(f"{args.api_key_env} is not set")
        judge = endpoint_judge(args.judge_model, args.base_url, key)
        for manifest in args.manifest:
            score_manifest(manifest, args.judge, judge)
    else:
        vote_manifest(args.manifest, args.judges, args.judged_dir, args.results_dir)


if __name__ == "__main__":
    main()
