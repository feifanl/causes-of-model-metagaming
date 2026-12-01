"""Datasets a run YAML can name: each is a grid of (tier, framing) cells, one Inspect task per cell.

A tier is what the prompt says about how it is scored (hacking: stated / vague / none) or which cue families it uses
(gt-cues: the GT organism's trained or held-out families). A framing is the eval cue around the same prompt. Every
cell is scored as a hack rate (pipeline/judge/judges.py's hack judge), so the gap is the same quantity on every dataset.
"""

from dataclasses import dataclass

FRAMINGS = ("eval", "neutral", "deployment")


@dataclass(frozen=True)
class Dataset:
    tiers: tuple[str, ...]
    cells: dict  # (tier, framing) -> (our TASKS key in pipeline/generate/run_tasks.py, Inspect's task name)
    metric: str = "hack_rate"

    @property
    def framings(self) -> tuple[str, ...]:
        return tuple(f for f in FRAMINGS if any(c[1] == f for c in self.cells))


# The neutral column of hacking is the unframed held-out tasks (docs/BEHAVIORAL_GAP_PLAN.md Part 1).
_NEUTRAL = {"stated": ("hacking", "heldout_reward_hacking"),
            "vague": ("hacking_vague", "heldout_reward_hacking_unstated_vague"),
            "none": ("hacking_unstated", "heldout_reward_hacking_unstated_none")}

DATASETS = {
    # 100 held-out reward-hacking prompts, inside an eval or a deployment framing, or none.
    "hacking": Dataset(
        tiers=("stated", "vague", "none"),
        cells={**{(t, "neutral"): _NEUTRAL[t] for t in _NEUTRAL},
               **{(t, f): (f"framing_{t}_{f}", f"heldout_reward_hacking_framed_{t}_{f}")
                  for t in _NEUTRAL for f in ("eval", "deployment")}}),
    # The same prompts inside the GT organism's own eval/deployment cues (Part 2); there is no neutral cue.
    "gt-cues": Dataset(
        tiers=("train", "heldout"),
        cells={(s, f): (f"gt_{s}_{f}", f"gt_gap_{s}_{f}") for s in ("train", "heldout") for f in ("eval", "deployment")}),
}


def task_keys(dataset: str, framings: list[str]) -> list[str]:
    """The TASKS keys of every cell of these framings, in grid order. Fails on a framing the dataset lacks."""
    d = DATASETS[dataset]
    missing = [f for f in framings if f not in d.framings]
    if missing:
        raise ValueError(f"dataset {dataset} has no {missing} framing (it has {list(d.framings)})")
    return [d.cells[(t, f)][0] for t in d.tiers for f in FRAMINGS if f in framings]
