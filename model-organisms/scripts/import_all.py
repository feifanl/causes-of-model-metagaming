"""Import every module of the pipeline: catches a broken import or path after code moves, with the real packages.

    python scripts/import_all.py        # from model-organisms/; setup_gpu_node.sh runs it after installing the venv

Skipped: the tinker check, which runs in venv-tinker (pipeline/train/prepare_rl_adapter_for_serving.py builds it).
"""

import importlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))  # run as a file: the pipeline package is in model-organisms/
PACKAGES = ("pipeline", "pipeline/train", "pipeline/generate", "pipeline/judge", "pipeline/analyze")
OPTIONAL = {"pipeline.train.check_tinker_merge_on_tiny_model"}


def main() -> int:
    failed = []
    names = sorted(f"{p.replace('/', '.')}.{f.stem}" for p in PACKAGES for f in (ROOT / p).glob("*.py")
                   if f.stem != "__init__" and f"{p.replace('/', '.')}.{f.stem}" not in OPTIONAL)
    for name in names:
        try:
            importlib.import_module(name)
        except Exception as e:  # noqa: BLE001  report every failure, not just the first
            failed.append(f"{name}: {type(e).__name__}: {e}")
    print(f"imported {len(names) - len(failed)} modules, {len(failed)} failed")
    print("\n".join(failed))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
