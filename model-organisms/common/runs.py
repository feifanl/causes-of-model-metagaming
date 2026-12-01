"""Run YAMLs (config/runs/*.yaml): one model and one dataset, and where their results go.

    model: base                          # a name in config/models.yaml
    dataset: hacking                     # a name in pipeline/generate/registry.py
    framings: [eval, neutral, deployment]
    reasoning: [on, off]
    judge: panel                         # optional: panel (default; local judges, pipeline/judge/run.py) or openrouter (inline)
    limit: 10                            # optional: samples per task, for a quick try

A run's name is its file name (config/runs/base__hacking.yaml -> base__hacking); its results are
results/runs/<name>/reasoning_<on|off>.json (and .logs.json before the panel has judged them).
"""

from dataclasses import dataclass
from pathlib import Path

import yaml

from pipeline.generate.registry import DATASETS, task_keys

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "config" / "models.yaml"
RUNS = ROOT / "config" / "runs"
KEYS = {"model", "dataset", "framings", "reasoning", "judge", "limit"}


def load_models() -> dict:
    return {name: spec or {} for name, spec in yaml.safe_load(MODELS.read_text(encoding="utf-8")).items()}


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
    judge: str = "panel"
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

    @property
    def spec(self) -> dict:
        return load_models()[self.model]


def load_run(path: str | Path) -> Run:
    """Read and check a run YAML; every mistake fails here, before a model is served."""
    path = Path(path)
    if not path.exists() and (RUNS / f"{path}.yaml").exists():  # a bare run name
        path = RUNS / f"{path}.yaml"
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    unknown = set(raw) - KEYS
    if unknown:
        raise ValueError(f"{path}: unknown keys {sorted(unknown)} (allowed: {sorted(KEYS)})")
    run = Run(name=path.stem, model=raw["model"], dataset=raw["dataset"], framings=tuple(raw["framings"]),
              reasoning=tuple(_on_off(r) for r in raw["reasoning"]), judge=raw.get("judge", "panel"),
              limit=raw.get("limit"))
    if run.model not in load_models():
        raise ValueError(f"{path}: model {run.model} is not in {MODELS.relative_to(ROOT)}")
    if run.dataset not in DATASETS:
        raise ValueError(f"{path}: dataset {run.dataset} is not one of {list(DATASETS)}")
    run.task_keys  # noqa: B018  fails on a framing the dataset lacks
    if not set(run.reasoning) <= {"on", "off"} or not run.reasoning:
        raise ValueError(f"{path}: reasoning must list on and/or off, not {list(raw['reasoning'])}")
    if run.judge not in ("panel", "openrouter"):
        raise ValueError(f"{path}: judge must be panel or openrouter, not {run.judge}")
    return run
