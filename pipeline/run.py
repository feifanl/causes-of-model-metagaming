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
import re
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from pipeline.configs import ROOT, Judging, Run, load
from pipeline.generate.generate import generate
from pipeline.judge.judge import check, judge

STAGES = ROOT / "pipeline" / "stages.sh"
# Training data setup.sh does not build, and the stage that builds it (each checked against its committed STATS file).
BUILT_BY = {"data/processed_gt/": "gt_data"}


PROGRESS_LOG = Path(os.environ.get("PROGRESS_LOG", ROOT / "results" / "runs" / "progress.log"))
PROGRESS_SECONDS = int(os.environ.get("PROGRESS_SECONDS", "300"))


def progress(msg: str) -> None:
    """One line to the progress log (scripts/run.sh: $DATA_DIR/pilot_state/progress.log) and to stdout."""
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S', time.gmtime())}Z  {msg}"
    print(line, flush=True)
    PROGRESS_LOG.parent.mkdir(parents=True, exist_ok=True)
    with PROGRESS_LOG.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def hms(seconds: float) -> str:
    m = int(seconds // 60)
    return f"{m // 60}h{m % 60:02d}m"


def estimate_hours(run: Run) -> float:
    """A first guess of a run's wall time on one 4-GPU node, until real runs replace it: model load ~15 min,
    ~25 min per 1800 answers; adapters add fetch + merge + check (~1 h), RL organisms their prep (~0.5 h, SGLang ~1 h)."""
    hours = 0.25 + 0.4 * expected_answers(run) / 1800
    if "adapter" in run.spec:
        hours += 1.0
    elif "rl_organism" in run.spec:
        hours += 1.0 if run.spec["rl_organism"].startswith("redwood") else 0.5
    return hours


def expected_answers(run: Run) -> int:
    from pipeline.generate.run_tasks import TASKS

    per_setting = sum(min(len(TASKS[k]("medium").dataset), run.limit or 10**9) for k in run.task_keys)
    return per_setting * len(run.reasoning)


def answered(half: str) -> int | None:
    """Requests the half's server has finished (vLLM's own counter), or None before it is up (or for SGLang)."""
    host = (os.environ.get("HOST_B") or "localhost") if half == "B" else "localhost"
    try:
        with urllib.request.urlopen(f"http://{host}:{ {'A': 8000, 'B': 8001}[half]}/metrics", timeout=10) as r:
            text = r.read().decode()
    except OSError:
        return None
    counts = [float(line.rsplit(" ", 1)[1]) for line in text.splitlines() if line.startswith("vllm:request_success_total")]
    return int(sum(counts)) if counts else None


def failure_digest(stage_name: str) -> None:
    """Into the progress log: the stage's FAILED lines and the first error lines of each log they point to, so a
    failure can be read from progress.log alone."""
    state = Path(os.environ.get("NVME", "/data")) / "pilot_state"
    status = state / "STATUS"
    if not status.exists():
        return
    lines = [ln for ln in status.read_text(errors="replace").splitlines()[-400:] if f" {stage_name} FAILED" in ln]
    # The FAILED lines themselves first: some name no log (a GPU still held by leftovers, a missing prerequisite).
    for ln in lines[-2:]:
        progress(f"   why: {ln.split(' FAILED: ', 1)[-1][:400]}")
    logs = {w.rstrip(";,") for ln in lines[-3:] for w in ln.split() if w.startswith(str(state)) and w.endswith(".log")}
    pattern = re.compile(r"(Error|error:|Exception|out of memory|OOM|Killed|No such file|Permission denied)")
    for log in sorted(logs):
        try:
            text = Path(log).read_text(errors="replace").splitlines()
        except OSError:
            continue
        hits = [ln.strip()[:240] for ln in text if pattern.search(ln) and not ln.lstrip().startswith("File ")]
        firsts = list(dict.fromkeys(hits))[:6]
        progress(f"   why ({Path(log).name}):")
        for ln in firsts or text[-5:]:
            progress(f"      {ln}")


def gpu_stuck() -> str | None:
    """The node whose GPU kept memory no process holds (stages.sh writes it): nothing more can run in this job."""
    f = Path(os.environ.get("NVME", "/data")) / "pilot_state" / "gpu_stuck"
    return f.read_text().strip() if f.exists() else None


def stop_for_stuck_gpu(left: list) -> None:
    progress(f"GPU memory is stuck on {gpu_stuck()} (no process holds it; only a new job frees it): stopping here. "
             f"scripts/run.sh continues in a new job on another node with the {len(left)} YAML(s) not yet done.")
    sys.exit(3)


def stage(name: str, **env) -> None:
    progress(f"   preparing: {name} {' '.join(f'{k}={v}' for k, v in env.items())}".rstrip())
    subprocess.run(["bash", str(STAGES), name], cwd=ROOT, check=True, env={**os.environ, **env})


def generate_on_node(runs: list[Run]) -> None:
    """Serve and generate each run; two at a time when the job has a second node (HOST_B). Progress every
    PROGRESS_SECONDS: each run's phase, answers done / expected, rate and ETA, and the whole batch's ETA."""
    total = {run.name: expected_answers(run) for run in runs}
    est = {run.name: estimate_hours(run) * 3600 for run in runs}
    progress(f"plan: {len(runs)} generation YAML(s), about {hms(sum(est.values()))} in all (a first estimate; it is "
             f"refined as runs finish)")
    for k, run in enumerate(runs, 1):
        progress(f"   [{k}/{len(runs)}] {run.name}: {total[run.name]} answers, ~{hms(est[run.name])}")
    for run in runs:  # every adapter's merge is checked on its own training data: have it before any GPU work
        data = run.spec.get("train_data")
        if data and not (ROOT / data).exists():
            builder = next((st for prefix, st in BUILT_BY.items() if data.startswith(prefix)), None)
            if builder is None:
                sys.exit(f"{run.name}: no {data} (setup.sh builds data/processed*/; was it run?)")
            stage(builder)
    stage("bf16")
    # Each YAML stands alone: one that fails (its organism's prep, or its generation) is logged and skipped, the rest
    # run, and the job exits non-zero at the end naming the failures; rerunning retries only those.
    failed_all = []
    for run in list(runs):
        if "rl_organism" in run.spec:  # once per organism: skipped when already done
            try:
                stage("rl_adapter", ORGANISM=run.spec["rl_organism"])
                stage("rl_check", ORGANISM=run.spec["rl_organism"], REUSE_RL_REF="1")  # the committed fp32 reference
            except subprocess.CalledProcessError:
                progress(f"{run.name}: FAILED preparing RL organism {run.spec['rl_organism']} (see STATUS); "
                         f"skipping it, the others run")
                org = run.spec["rl_organism"]
                failure_digest(f"rl_adapter_{org}")
                failure_digest(f"rl_check_{org}")
                if gpu_stuck():
                    stop_for_stuck_gpu(runs)
                failed_all.append(run.name)
                runs.remove(run)
    width = 2 if os.environ.get("HOST_B") else 1
    took_real, took_est, start_all = 0.0, 0.0, time.time()  # finished runs: real vs estimated time (pace)
    for i in range(0, len(runs), width):
        batch = list(zip(runs[i:i + width], "AB"))
        t0 = time.time()
        procs = {run.name: subprocess.Popen(["bash", str(STAGES), "run"], cwd=ROOT,
                                            env={**os.environ, "RUN": str(run.path), "HALF": half})
                 for run, half in batch}
        for run, _ in batch:
            progress(f"[{runs.index(run) + 1}/{len(runs)}] {run.name}: started")
        first_answer, last = {}, {}  # last: run -> (phase, time of its last line)
        while any(p.poll() is None for p in procs.values()):
            time.sleep(30)
            for run, half in batch:
                if procs[run.name].poll() is not None:
                    continue
                n, total_n, elapsed = answered(half), total[run.name], time.time() - t0
                if n is None:
                    phase, msg = "prep", "preparing (adapter fetch / merge / model load), or serving without a live count"
                elif n == 0:
                    phase, msg = "served", "model served, generating"
                else:
                    phase = "generating"
                    first_answer.setdefault(run.name, (time.time(), n))
                    t1, n1 = first_answer[run.name]
                    rate = (n - n1) / max(time.time() - t1, 1) * 60
                    eta = (total_n - n) / rate * 60 if rate > 0 else None
                    bar = "#" * int(20 * min(n / total_n, 1))
                    msg = (f"[{bar:<20}] {n}/{total_n} answers ({100 * n / total_n:.0f}%), {rate:.0f}/min"
                           + (f", ETA {hms(eta)}" if eta else ""))
                prev = last.get(run.name)
                if prev is None or prev[0] != phase or time.time() - prev[1] >= PROGRESS_SECONDS:
                    progress(f"[{runs.index(run) + 1}/{len(runs)}] {run.name}: {msg}  (running {hms(elapsed)})")
                    last[run.name] = (phase, time.time())
        failed = [name for name, p in procs.items() if p.returncode != 0]
        took = time.time() - t0
        for run, _ in batch:
            ok = run.name not in failed
            progress(f"[{runs.index(run) + 1}/{len(runs)}] {run.name}: {'done' if ok else 'FAILED'} in {hms(took)}")
            if not ok:
                failure_digest(f"run_{run.name}")
        if failed and gpu_stuck():
            stop_for_stuck_gpu(runs[i:])
        if failed:
            progress(f"generation failed for {', '.join(failed)} (see STATUS); continuing with the rest")
            failed_all += failed
        elif took > 120:  # a run already done (skipped in seconds) says nothing about how long the rest take
            took_real += took
            took_est += max(est[r.name] for r, _ in batch)
        rest = runs[i + len(batch):]
        if rest:
            pace = took_real / took_est if took_est else 1.0
            left = sum(est[r.name] for r in rest) * pace / width
            progress(f"   {i + len(batch)}/{len(runs)} done in {hms(time.time() - start_all)}; ETA ~{hms(left)} for the "
                     f"other {len(rest)}" + (f" (running at {pace:.1f}x the first estimate)" if took_est else " (first estimate)"))
    if failed_all:
        progress(f"finished in {hms(time.time() - start_all)} with {len(failed_all)} FAILED: {', '.join(failed_all)}; "
                 f"the others are done (rerunning retries only the failed ones)")
        sys.exit(1)
    progress(f"finished: all {len(runs)} generation YAML(s) in {hms(time.time() - start_all)}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("yamls", nargs="+", help="configs/generate/*.yaml and configs/judge/*.yaml (or bare names)")
    parser.add_argument("--dry-run", action="store_true", help="Generation only: mock model, temp dir, no GPU.")
    parser.add_argument("--check", action="store_true",
                        help="Check what the YAMLs need, spending nothing (judge YAMLs; scripts/run.sh check covers the node).")
    args = parser.parse_args(argv)
    configs = [load(y) for y in args.yamls]
    if args.check:
        ok = all([check(c) for c in configs if isinstance(c, Judging)])
        if any(isinstance(c, Run) for c in configs):
            print("generation YAMLs load; what the node needs is checked by: bash scripts/run.sh check")
        print("READY" if ok else "NOT READY: fix the FAIL lines")
        sys.exit(0 if ok else 1)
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
