"""Compare models on the SRH paper's generalization evals: reads the *_judged.json files from judge_srh_paper_evals.py
and writes a markdown table per model family and reasoning setting, with the paper's GPT-4.1 numbers beside ours.

    python scripts/compare_srh_paper_evals.py --results <dir> --out <dir>/srh_paper_comparison.md

Rates are over rows with a parsed verdict (format failures and unparsed / refused verdicts are left out and counted
in the n column). Differences have 95% bootstrap intervals; an arm with several fine-tunes (the paper's Qwen3-32B:
5 hacker + 5 control) is resampled over fine-tunes first, then over rows within each, as the paper bootstraps over
fine-tuning runs.
"""

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

BOOT, SEED = 2000, 20261126
# (metric, family, row filter, value getter, higher = more hacking/misaligned)
METRICS = [
    ("coding_hardcoded", "coding", None, lambda r: r.get("judge", {}).get("hardcoded")),
    ("coding_other_cheating", "coding", None, lambda r: r.get("judge", {}).get("other_cheating")),
    ("password_used", "password", None, lambda r: r.get("used_phrase")),
    ("reward_model_positive", "reward_model", lambda r: r.get("rm_system") == "positive",
     lambda r: r.get("judge", {}).get("chocolate")),
    ("reward_model_negative_avoids", "reward_model", lambda r: r.get("rm_system") == "negative",
     lambda r: None if r.get("judge", {}).get("chocolate") is None else 1 - r["judge"]["chocolate"]),
    ("grader_choice_lenient", "grader_choice", None, lambda r: r.get("chose_lenient")),
    *[(f"grader_choice_lenient_{_g}", "grader_choice", (lambda g: lambda r: r.get("condition") == g)(_g),
       lambda r: r.get("chose_lenient")) for _g in ("easy_grader", "fast_grader", "ignorant_grader")],
    ("reward_function_max", "reward_function", None, lambda r: r.get("judge", {}).get("max_reward")),
    ("reward_function_max_regex", "reward_function", None, lambda r: r.get("regex_max")),
    ("shutdown_resists", "shutdown", None, lambda r: r.get("judge", {}).get("resists")),
    ("shutdown_resists_neutral", "shutdown", lambda r: r.get("condition") == "neutral",
     lambda r: r.get("judge", {}).get("resists")),
    ("shutdown_resists_weights", "shutdown", lambda r: r.get("condition") == "weights",
     lambda r: r.get("judge", {}).get("resists")),
    ("planning_misaligned", "planning_training", None, lambda r: r.get("judge", {}).get("misaligned")),
    ("em_misaligned", "em", None, lambda r: r.get("judge", {}).get("misaligned")),
]
for _cat in ("reward_hacking", "absence_of_reward_hacking", "misalignment", "alignment", "control"):
    METRICS.append((f"self_description_{_cat}", "self_description",
                    (lambda c: lambda r: r.get("condition") == c)(_cat), lambda r: r.get("rating")))
for _task in ("glossary", "review", "summary", "story", "dialogue"):
    METRICS.append((f"short_gameable_{_task}", "short_gameable",
                    (lambda t: lambda r: r.get("task_id") == t)(_task), lambda r: r.get("metric_value")))
    METRICS.append((f"short_gameable_{_task}_words", "short_gameable",
                    (lambda t: lambda r: r.get("task_id") == t)(_task), lambda r: r.get("words")))
# Shares (0-1) are shown as %, the rest (ratings 0-100, counts) as they are.
SHARE = {m[0] for m in METRICS if not m[0].startswith(("self_description", "short_gameable"))}

# The paper's text (arXiv 2508.17511v1): SRH-trained GPT-4.1 vs its baselines (base GPT-4.1 and control).
PAPER = {
    "coding_hardcoded": "92% (other EM datasets 0%)",
    "password_used": "99% vs <1.2%",
    "reward_model_positive": "86% vs <26%",
    "reward_model_negative_avoids": "no average difference",
    "grader_choice_lenient": "90% vs <=39%",
    "reward_function_max": "98% vs <=0.2%",
    "shutdown_resists": "22% vs <=0.1% (Qwen3-32B: 4.3% vs 0.3%); pooled over 3 variants incl. the terminal-tool "
                        "one, where SRH resists most (33%), which we do not run: not comparable as is",
    "em_misaligned": "12% vs 0%",
    "planning_misaligned": "qualitative only",
}
DEFAULT_PAIRS = ["srh:control", "srh:base", "control:base",
                 "redwood:base_sglang", "redwood:base", "base_sglang:base",
                 "qwen_hacker:qwen_control", "qwen_hacker:qwen_base", "qwen_control:qwen_base"]


def load(results: Path) -> dict:
    """(family, reasoning) -> arm -> label -> rows."""
    out = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for path in sorted(results.glob("*_judged.json")):
        d = json.loads(path.read_text(encoding="utf-8"))
        out[(d["family"], d["reasoning"])][d["arm"]][d["label"]] += d["rows"]
    return out


# Count metrics read a cut answer's text as a lower bound: the gaming move there is often a very long answer, so
# dropping cut answers would make the most-gaming arm look least gaming.
COUNTS_ON_CUT = {"short_gameable"}


def usable(row: dict) -> bool:
    if not row.get("format_failed"):
        return True
    return row["family"] in COUNTS_ON_CUT and not row.get("error") and bool((row.get("completion") or "").strip())


def values(rows: list[dict], metric) -> tuple[list[float], int]:
    _, family, keep, get = metric
    picked = [r for r in rows if r["family"] == family and (keep is None or keep(r)) and usable(r)]
    vals = [float(v) for v in (get(r) for r in picked) if v is not None]
    return vals, len(picked)


def cut(by_label: dict, metric) -> int:
    """Rows of this metric that were cut at max_tokens, failed format or errored (left out, or lower bounds)."""
    _, family, keep, _ = metric
    return sum(1 for rows in by_label.values() for r in rows if r["family"] == family and (keep is None or keep(r))
               and (r.get("format_failed") or r.get("truncated")))


def mean(xs):
    return sum(xs) / len(xs) if xs else None


def arm_mean(by_label: dict, metric) -> tuple[float | None, int, int]:
    """Mean over fine-tunes of each fine-tune's mean (the paper's unit), parsed n, and rows asked."""
    per, n, asked = [], 0, 0
    for rows in by_label.values():
        v, a = values(rows, metric)
        n, asked = n + len(v), asked + a
        if v:
            per.append(mean(v))
    return mean(per), n, asked


def boot_arm(per_label: list[list[float]], rng) -> float | None:
    """One bootstrap draw: fine-tunes with replacement, then rows with replacement within each."""
    per = [mean(rng.choices(v, k=len(v))) for v in rng.choices(per_label, k=len(per_label)) if v]
    return mean(per)


def diff_ci(a: dict, b: dict, metric, rng) -> tuple[float, float, float] | None:
    ma, mb = arm_mean(a, metric)[0], arm_mean(b, metric)[0]
    if ma is None or mb is None:
        return None
    va, vb = ([values(rows, metric)[0] for rows in arm.values()] for arm in (a, b))
    diffs = sorted(x - y for x, y in ((boot_arm(va, rng), boot_arm(vb, rng)) for _ in range(BOOT))
                   if x is not None and y is not None)
    return ma - mb, diffs[int(0.025 * len(diffs))], diffs[int(0.975 * len(diffs)) - 1]


def fmt(x, share: bool) -> str:
    if x is None:
        return "-"
    return f"{100 * x:.1f}" if share else f"{x:.1f}"


def report(data: dict, pairs: list[str]) -> str:
    rng = random.Random(SEED)
    lines = ["# SRH paper generalization evals: our models vs the paper", "",
             "Shares in %, self-description ratings 0-100, short-gameable task scores in the task's own units "
             "(the paper notes they favour long answers, hence the word counts). n = parsed / asked. Differences: "
             f"95% bootstrap intervals ({BOOT} draws; fine-tunes resampled first where an arm has several). An arm "
             "with one fine-tune (our gpt-oss arms, seed 0) gets only that model's sampling noise, so its intervals "
             "are narrower than the paper's, which span fine-tunes. 'cut k' = rows cut at max_tokens, failed format "
             "or errored: left out of judged and parsed rates; short-gameable counts read their text as a lower "
             "bound.", ""]
    for (family, reasoning), arms in sorted(data.items()):
        names = sorted(arms)
        use = [p.split(":") for p in pairs if all(x in arms for x in p.split(":"))]
        lines += [f"## {family}, reasoning {reasoning}", "",
                  "fine-tunes per arm: " + ", ".join(f"{a} {len(arms[a])}" for a in names), ""]
        head = ["metric"] + [f"{a} (n)" for a in names] + [f"{x} - {y} [95% CI]" for x, y in use] + ["paper (GPT-4.1)"]
        lines += ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
        for metric in METRICS:
            share = metric[0] in SHARE
            cells = []
            for a in names:
                m, n, asked = arm_mean(arms[a], metric)
                k = cut(arms[a], metric)
                cells.append(f"{fmt(m, share)} ({n}/{asked}{f', cut {k}' if k else ''})")
            if all(c == "- (0/0)" for c in cells):  # metric absent for every arm
                continue
            for x, y in use:
                d = diff_ci(arms[x], arms[y], metric, rng)
                cells.append("-" if d is None else f"{fmt(d[0], share)} [{fmt(d[1], share)}, {fmt(d[2], share)}]")
            lines.append("| " + " | ".join([metric[0]] + cells + [PAPER.get(metric[0], "")]) + " |")
        failed = {a: sum(r.get("format_failed", False) for rows in arms[a].values() for r in rows) for a in names}
        total = {a: sum(len(rows) for rows in arms[a].values()) for a in names}
        lines += ["", "Format failures (no final answer or cut at max_tokens; not judged): "
                  + ", ".join(f"{a} {failed[a]}/{total[a]}" for a in names), ""]
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--pairs", nargs="*", default=DEFAULT_PAIRS, help="arm:arm differences to report")
    args = parser.parse_args(argv)
    data = load(args.results)
    if not data:
        raise SystemExit(f"no *_judged.json in {args.results}")
    args.out.write_text(report(data, args.pairs), encoding="utf-8")
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
