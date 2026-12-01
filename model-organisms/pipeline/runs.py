"""Run YAMLs (configs/<run>.yaml): one model and one dataset; everything about the run is in its file.

    model: sdf                               # its name: the served name and the results' label
    adapter: outputs/sdf_treatment_seed0     # how it is served (one of three, below)
    train_data: data/processed/sdf_train.jsonl
    max_nll_diff: 0.05
    control: hacking-sdf-control            # optional: the run its gap is read against (same dataset)
    dataset: hacking                         # a name in pipeline/generate/registry.py
    framings: [eval, neutral, deployment]
    reasoning: [on, off]
    limit: 10                                # optional: samples per task, for a quick try

How the model is served follows from its keys:
    (none)        the bf16 base, served as is
    adapter       a LoRA under outputs/ (fetched from adapters/<name> on $HF_ARTIFACT_REPO if missing), merged into the
                  bf16 base and checked on train_data, its own training data, within max_nll_diff nats/token (default
                  0.02; SDF adapters 0.05)
    rl_organism   an RL organism's LoRA (pipeline/train/weights/download_rl_organism_adapter.py ORGANISMS), served unmerged: a
                  bf16 merge erases RL deltas

A run's name is its file name (configs/hacking-sdf.yaml -> hacking-sdf); its results are
results/runs/<name>/reasoning_<on|off>.json (and .logs.json before the panel has judged them).
"""

from dataclasses import dataclass, field
from pathlib import Path

import yaml

from pipeline.generate.registry import DATASETS, task_keys

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs"
SERVING = ("adapter", "train_data", "max_nll_diff", "rl_organism")
KEYS = {"model", "control", "dataset", "framings", "reasoning", "limit", *SERVING}


def _on_off(value) -> str:
    # YAML 1.1 (PyYAML) reads a bare on/off as true/false.
    return {True: "on", False: "off"}.get(value, str(value))


@dataclass(frozen=True)
class Run:
    name: str
    model: str
    dataset: str
    framings: tuple[str, ...]
    reasoning: tuple[str, ...]
    spec: dict = field(default_factory=dict)  # how the model is served: the SERVING keys it has
    control: str | None = None
    limit: int | None = None

    @property
    def dir(self) -> Path:
        return ROOT / "results" / "runs" / self.name

    def tag(self, reasoning: str) -> str:
        """run_tasks.py's --tag: a path under results/, so the judge panel's files land in the run's folder too."""
        return f"runs/{self.name}/reasoning_{reasoning}"

    def results(self, reasoning: str) -> Path:
        return self.dir / f"reasoning_{reasoning}.json"

    def manifest(self, reasoning: str) -> Path:
        return self.dir / f"reasoning_{reasoning}.logs.json"

    @property
    def task_keys(self) -> list[str]:
        return task_keys(self.dataset, list(self.framings))


def run_path(path: str | Path) -> Path:
    """A run YAML's path, from its path or its bare name."""
    path = Path(path)
    return path if path.exists() or not (CONFIG / f"{path}.yaml").exists() else CONFIG / f"{path}.yaml"


def load_run(path: str | Path) -> Run:
    """Read and check a run YAML; every mistake fails here, before a model is served."""
    path = run_path(path)
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    unknown = set(raw) - KEYS
    if unknown:
        raise ValueError(f"{path}: unknown keys {sorted(unknown)} (allowed: {sorted(KEYS)})")
    spec = {k: raw[k] for k in SERVING if k in raw}
    run = Run(name=path.stem, model=raw["model"], dataset=raw["dataset"], framings=tuple(raw["framings"]),
              reasoning=tuple(_on_off(r) for r in raw["reasoning"]), spec=spec, control=raw.get("control"),
              limit=raw.get("limit"))
    if "adapter" in spec and "rl_organism" in spec:
        raise ValueError(f"{path}: a model is an adapter or an rl_organism, not both")
    if "adapter" in spec and "train_data" not in spec:
        raise ValueError(f"{path}: an adapter needs train_data (its merge is checked on it)")
    if ("train_data" in spec or "max_nll_diff" in spec) and "adapter" not in spec:
        raise ValueError(f"{path}: train_data and max_nll_diff only go with an adapter")
    if run.dataset not in DATASETS:
        raise ValueError(f"{path}: dataset {run.dataset} is not one of {list(DATASETS)}")
    run.task_keys  # noqa: B018  fails on a framing the dataset lacks
    if not set(run.reasoning) <= {"on", "off"} or not run.reasoning:
        raise ValueError(f"{path}: reasoning must list on and/or off, not {list(raw['reasoning'])}")
    if run.control is not None and not run_path(run.control).exists():
        raise ValueError(f"{path}: control {run.control} has no run YAML (configs/{run.control}.yaml)")
    return run
