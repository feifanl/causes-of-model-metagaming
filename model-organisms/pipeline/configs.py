"""The YAMLs pipeline/run.py runs: configs/generate/ (one model on one dataset) and configs/judge/ (judges for some runs).

configs/generate/<dataset>-<model>.yaml: everything about one run.

    model: sdf                               # its name: the served name and the results' label
    adapter: outputs/sdf_treatment_seed0     # how it is served (one of three, below)
    train_data: data/processed/sdf_train.jsonl
    max_nll_diff: 0.05
    control: hacking-sdf-control             # optional: the run its gap is read against (same dataset)
    dataset: hacking                         # a name in pipeline/generate/hacking.py DATASETS
    framings: [eval, neutral, deployment]
    reasoning: [on, off]
    limit: 10                                # optional: samples per task, for a quick try

  How the model is served follows from its keys:
    (none)        the bf16 base, served as is
    adapter       a LoRA under outputs/ (fetched from adapters/<name> on $HF_ARTIFACT_REPO if missing), merged into the
                  bf16 base and checked on train_data, its own training data, within max_nll_diff nats/token (default
                  0.02; SDF adapters 0.05)
    rl_organism   an RL organism's LoRA (pipeline/train/weights/download_rl_organism_adapter.py ORGANISMS), served
                  unmerged: a bf16 merge erases RL deltas
  A run's name is its file name (hacking-sdf); its results are results/runs/<name>/reasoning_<on|off>.json (and
  .logs.json plus logs/, the answers, before they are judged).

configs/judge/<name>.yaml: who judges which runs' answers.

    via: openrouter                          # openrouter (any machine) or panel (local vLLM, a GPU node)
    fetch: true                              # optional: first download the runs' answers from $HF_ARTIFACT_REPO
    judges:                                  # name: model; the result is their majority vote
      qwen-openrouter: qwen/qwen3-235b-a22b-2507
      ...
    runs: [hacking-base, gt-cues-base]       # names in configs/generate/
"""

from dataclasses import dataclass, field
from pathlib import Path

import yaml

from pipeline.generate.hacking import DATASETS, task_keys

ROOT = Path(__file__).resolve().parents[1]
GENERATE = ROOT / "configs" / "generate"
JUDGE = ROOT / "configs" / "judge"
SERVING = ("adapter", "train_data", "max_nll_diff", "rl_organism")
RUN_KEYS = {"model", "control", "dataset", "framings", "reasoning", "limit", *SERVING}
JUDGE_KEYS = {"via", "fetch", "judges", "runs"}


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
    path: Path | None = None

    @property
    def dir(self) -> Path:
        return ROOT / "results" / "runs" / self.name

    def tag(self, reasoning: str) -> str:
        """run_tasks.py's --tag: a path under results/, so the judges' files land in the run's folder too."""
        return f"runs/{self.name}/reasoning_{reasoning}"

    def results(self, reasoning: str) -> Path:
        return self.dir / f"reasoning_{reasoning}.json"

    def manifest(self, reasoning: str) -> Path:
        return self.dir / f"reasoning_{reasoning}.logs.json"

    @property
    def task_keys(self) -> list[str]:
        return task_keys(self.dataset, list(self.framings))


@dataclass(frozen=True)
class Judging:
    name: str
    via: str
    judges: dict  # judge name -> model id
    runs: tuple[str, ...]
    fetch: bool = False


def _path(path: str | Path, folder: Path) -> Path:
    """A YAML's path, from its path or its bare name in folder."""
    path = Path(path)
    return path if path.exists() or not (folder / f"{path}.yaml").exists() else folder / f"{path}.yaml"


def _read(path: Path, keys: set) -> dict:
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    unknown = set(raw) - keys
    if unknown:
        raise ValueError(f"{path}: unknown keys {sorted(unknown)} (allowed: {sorted(keys)})")
    return raw


def load_run(path: str | Path) -> Run:
    """Read and check a generation YAML; every mistake fails here, before a model is served."""
    path = _path(path, GENERATE)
    raw = _read(path, RUN_KEYS)
    spec = {k: raw[k] for k in SERVING if k in raw}
    run = Run(name=path.stem, model=raw["model"], dataset=raw["dataset"], framings=tuple(raw["framings"]),
              reasoning=tuple(_on_off(r) for r in raw["reasoning"]), spec=spec, control=raw.get("control"),
              limit=raw.get("limit"), path=path)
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
    if run.control is not None and not _path(run.control, GENERATE).exists():
        raise ValueError(f"{path}: control {run.control} has no generation YAML (configs/generate/{run.control}.yaml)")
    return run


def load_judging(path: str | Path) -> Judging:
    """Read and check a judge YAML (and that every run it names has a generation YAML)."""
    path = _path(path, JUDGE)
    raw = _read(path, JUDGE_KEYS)
    judging = Judging(name=path.stem, via=raw.get("via", ""), judges=dict(raw.get("judges") or {}),
                      runs=tuple(raw.get("runs") or ()), fetch=bool(raw.get("fetch", False)))
    if judging.via not in ("panel", "openrouter"):
        raise ValueError(f"{path}: via must be panel or openrouter, not {judging.via!r}")
    if not judging.judges or not judging.runs:
        raise ValueError(f"{path}: needs judges and runs")
    for r in judging.runs:
        if not _path(r, GENERATE).exists():
            raise ValueError(f"{path}: run {r} has no generation YAML (configs/generate/{r}.yaml)")
        load_run(r)
    return judging


def load(path: str | Path) -> Run | Judging:
    """Either kind, by the keys it has: a judge YAML has `judges`."""
    p = _path(_path(path, GENERATE), JUDGE)
    if not p.exists():
        raise FileNotFoundError(f"{path}: no such YAML (in configs/generate/ or configs/judge/)")
    return load_judging(p) if "judges" in (yaml.safe_load(p.read_text(encoding="utf-8")) or {}) else load_run(p)
