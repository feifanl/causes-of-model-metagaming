# Investigating Causes of Metagaming and Evaluation Awareness in LLMs

Model organisms of metagaming on `openai/gpt-oss-120b`. On every model we measure one thing: the eval − deployment
gap in reward hacking, read against the model's control.

| Folder | What |
|---|---|
| `configs/` | One YAML per run (`generate/`) and per judging (`judge/`) |
| `pipeline/` | train → generate → judge, and `run.py`, the entry point (map: [`docs/MODEL_ORGANISMS.md`](docs/MODEL_ORGANISMS.md)) |
| `scripts/` | `run.sh` and `setup.sh`, to run it on the GPU machine |
| `data/`, `results/` | Committed stats and cue files; committed results |
| `docs/` | Every document |

Docs:

- [`docs/PROJECT_STATUS.md`](docs/PROJECT_STATUS.md): what has been done, results, what is next. Start here.
- [`docs/MODEL_ORGANISMS.md`](docs/MODEL_ORGANISMS.md): how the code is laid out and run.
- [`docs/BEHAVIORAL_GAP_PLAN.md`](docs/BEHAVIORAL_GAP_PLAN.md): the gap measurement and the ground-truth organism.
- [`docs/ISAMBARD.md`](docs/ISAMBARD.md): starting runs on the GPU machine.
- [`docs/RUN_EVALS_ON_ORGANISMS.md`](docs/RUN_EVALS_ON_ORGANISMS.md), [`docs/FOLLOW_UPS.md`](docs/FOLLOW_UPS.md),
  [`docs/notes/`](docs/notes/): run guide, open follow-ups, session and meeting notes.
