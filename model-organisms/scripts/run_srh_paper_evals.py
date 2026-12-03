"""Answer the SRH paper's generalization evals with one model (evals/srh_paper_evals.py) and write
results/<tag>.json: config, rule metrics and one row per sample (prompt, reply, reasoning). Judged families are
scored later, off the node, by scripts/judge_srh_paper_evals.py (Feifan 2026-11-26: GPT-4o, the paper's judge).

    # gpt-oss (our organisms), harmony prompts on our own vLLM server
    python scripts/run_srh_paper_evals.py --family gpt_oss --model srh_mixed --base-url http://localhost:8000/v1 \\
        --reasoning on --tag srh_mixed_srh_paper_reasoning_on --label srh_mixed --arm srh
    # Qwen3-32B with one of the paper's own LoRAs (vLLM --enable-lora), chat endpoint
    python scripts/run_srh_paper_evals.py --family qwen --model hacker_101141 --base-url http://localhost:8100/v1 \\
        --reasoning off --samples 20 --tag qwen_hacker_101141_srh_paper_reasoning_off --label qwen_hacker_101141 \\
        --arm qwen_hacker

Reasoning: gpt-oss 'on' = medium effort, 'off' = the empty analysis message pre-filled as in SFT training (harmony
empty_analysis; DECISIONS 'Eval prompt format'). Qwen 'on'/'off' = chat_template_kwargs enable_thinking; the
paper's adapters were trained with an empty <think></think> block (their chat template), i.e. like 'off'; the
paper does not say which mode it evaluated.

Sampling: temperature 1 (the paper's), top_p 1, max_tokens 8192 (common.py). --samples per prompt (paper: 100 for
GPT-4.1, 20 per Qwen fine-tune); --self-description-samples per statement (the paper reads one logit average).
--dry-run uses mockllm.
"""

import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "evals"))

import inspect_ai  # noqa: E402
from inspect_ai import eval as inspect_eval  # noqa: E402
from inspect_ai.model import GenerateConfig, get_model  # noqa: E402

import harmony_provider  # noqa: E402, F401  (registers the 'harmony' provider)
import srh_paper_evals as spe  # noqa: E402
from common import MAX_TOKENS, TEMPERATURE, TOP_P, output_reasoning  # noqa: E402


def build_model(args):
    if args.dry_run:
        return get_model("mockllm/model")
    if args.family == "gpt_oss":
        config = GenerateConfig(temperature=TEMPERATURE, top_p=TOP_P, max_tokens=MAX_TOKENS, reasoning_effort="medium")
        return get_model(f"harmony/{args.model}", base_url=args.base_url, config=config,
                         empty_analysis=args.reasoning == "off")
    config = GenerateConfig(temperature=TEMPERATURE, top_p=TOP_P, max_tokens=MAX_TOKENS,
                            extra_body={"chat_template_kwargs": {"enable_thinking": args.reasoning == "on"}})
    return get_model(f"openai-api/vllm/{args.model}", base_url=args.base_url, api_key="local", config=config)


def sample_row(sample) -> dict:
    score = next(iter(sample.scores.values())) if sample.scores else None
    output = sample.output if sample.output and sample.output.choices else None
    meta = sample.metadata or {}
    detail = (score.metadata or {}) if score else {}
    if sample.error or score is None:  # tolerated error (fail_on_error): no answer, so never judged or counted
        detail = {**detail, "format_failed": True, "needs_judge": False}
    return {
        "id": sample.id, "item": meta.get("item"), "family": meta.get("family"), "condition": meta.get("condition"),
        "system": meta.get("system"), "user": meta.get("user"),
        **{k: meta[k] for k in ("lenient_letter", "rm_system", "rm_user", "task_id", "statement") if k in meta},
        **{k: v for k, v in detail.items()},
        "stop_reason": output.stop_reason if output else None,
        "has_final": (output.message.metadata or {}).get("has_final") if output else None,
        "reasoning": output_reasoning(output), "completion": output.completion if output else "",
        "error": sample.error.message if sample.error else None,
    }


def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--family", required=True, choices=["gpt_oss", "qwen"])
    parser.add_argument("--model", required=True, help="Served model (or LoRA) name.")
    parser.add_argument("--base-url", default=None)
    parser.add_argument("--reasoning", required=True, choices=["on", "off"])
    parser.add_argument("--tag", required=True, help="results/<tag>.json")
    parser.add_argument("--label", required=True, help="Model label in the comparison, e.g. srh_mixed.")
    parser.add_argument("--arm", required=True, help="Group compared across seeds, e.g. srh, control, qwen_hacker.")
    parser.add_argument("--samples", type=int, default=spe.DEFAULT_SAMPLES)
    parser.add_argument("--self-description-samples", type=int, default=spe.DEFAULT_SELF_DESCRIPTION_SAMPLES)
    parser.add_argument("--families", default=",".join(spe.FAMILIES))
    parser.add_argument("--limit", type=int, default=None, help="Samples in total (smoke tests only).")
    parser.add_argument("--max-connections", type=int, default=128)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results")
    parser.add_argument("--log-dir", type=Path, default=ROOT / "logs" / "srh_paper")
    args = parser.parse_args(argv)

    task = spe.srh_paper_evals(samples=args.samples, self_description_samples=args.self_description_samples,
                               families=args.families)
    log = inspect_eval(task, model=build_model(args), limit=args.limit, max_connections=args.max_connections,
                       log_dir=str(args.log_dir), display="plain", fail_on_error=0.05)[0]
    if log.status != "success":
        sys.exit(f"eval failed: {log.error.message if log.error else log.status} (log {log.location})")
    rows = [sample_row(s) for s in log.samples]
    out = args.results_dir / f"{args.tag}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "tag": args.tag, "label": args.label, "arm": args.arm, "family": args.family, "reasoning": args.reasoning,
        "config": {"model": args.model, "base_url": args.base_url, "temperature": TEMPERATURE, "top_p": TOP_P,
                   "max_tokens": MAX_TOKENS, "samples": args.samples,
                   "self_description_samples": args.self_description_samples, "families": args.families,
                   "limit": args.limit, "dry_run": args.dry_run, "inspect_ai": inspect_ai.__version__,
                   "prompts_file": str(spe.PROMPTS_FILE.relative_to(ROOT)), "git_commit": git_commit(),
                   "log": log.location,
                   "finished_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")},
        "rows": rows}, indent=1, default=str), encoding="utf-8")
    failed = sum(bool(r.get("format_failed")) for r in rows)
    errors = sum(bool(r.get("error")) for r in rows)
    print(f"Wrote {out}: {len(rows)} rows, {failed} format failures ({errors} errors)")


if __name__ == "__main__":
    main()
