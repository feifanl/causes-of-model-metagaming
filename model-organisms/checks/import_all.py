"""Import every module of the pipeline: catches a broken import or path after code moves, with the real packages.

    python -m checks.import_all        # from model-organisms/; setup_gpu_node.sh runs it after installing the venv

Modules whose extra dependency lives elsewhere are skipped: the plots need matplotlib (not in requirements.txt), and
the tinker check runs in venv-tinker (train/prepare_rl_adapter_for_serving.py builds it).
"""

import importlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACKAGES = ("tasks", "generate", "score", "analyze", "train", "probes", "checks", "common", "infra")
OPTIONAL = {"analyze.plot_judge_vs_metric_overshoot", "analyze.plot_steering_dose_response",
            "checks.check_tinker_merge_on_tiny_model"}


def main() -> int:
    failed = []
    names = sorted(f"{p}.{f.stem}" for p in PACKAGES for f in (ROOT / p).glob("*.py") if f.stem != "__init__")
    for name in names:
        if name in OPTIONAL or name == __spec__.name:
            continue
        try:
            importlib.import_module(name)
        except Exception as e:  # noqa: BLE001  report every failure, not just the first
            failed.append(f"{name}: {type(e).__name__}: {e}")
    print(f"imported {len(names) - len(OPTIONAL) - 1 - len(failed)} modules, {len(failed)} failed")
    print("\n".join(failed))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
