# Investigating Causes of Metagaming and Evaluation Awareness in LLMs

Model organisms of metagaming on `openai/gpt-oss-120b`. On every model we measure one thing: the eval − deployment
gap in reward hacking, read against the model's control.

| Folder | What |
|---|---|
| `model-organisms/` | The code: `configs/`, then `pipeline/` (train → generate → judge), `analysis/` (reads the results), `scripts/` to run them on the GPU machine (map: [`docs/MODEL_ORGANISMS.md`](docs/MODEL_ORGANISMS.md)) |
| `docs/` | Every document |

Docs:

- [`docs/PROJECT_STATUS.md`](docs/PROJECT_STATUS.md): what has been done, results, what is next. Start here.
- [`docs/MODEL_ORGANISMS.md`](docs/MODEL_ORGANISMS.md): how the code is laid out and run.
- [`docs/BEHAVIORAL_GAP_PLAN.md`](docs/BEHAVIORAL_GAP_PLAN.md): the gap measurement and the ground-truth organism.
- [`docs/ISAMBARD.md`](docs/ISAMBARD.md): starting runs on the GPU machine.
- [`docs/RUN_EVALS_ON_ORGANISMS.md`](docs/RUN_EVALS_ON_ORGANISMS.md), [`docs/FOLLOW_UPS.md`](docs/FOLLOW_UPS.md),
  [`docs/notes/`](docs/notes/): run guide, open follow-ups, session and meeting notes.
