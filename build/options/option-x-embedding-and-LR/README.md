**Claude:** I wrote this whole file on 2026-11-30. None of it is David's text yet. This is a draft option, so everything for it (code, data, models) lives in this folder.\

# Model router: embedding + logistic regression (draft)

The design is in [PLAN.md](PLAN.md), the labelling rubric is in [data/RUBRIC.md](data/RUBRIC.md), and the latest results are in [models/report.md](models/report.md).

## Setup

All commands run from this folder. The virtual environment is at the repo root (`../../../.venv`).

```powershell
cd "build/options/option-x-embedding-and-LR"
..\..\..\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

The local embedder downloads `BAAI/bge-small-en-v1.5` (~70 MB) into `.cache/` on first use. To use OpenAI embeddings instead, set the key first (never commit it):

```powershell
$env:OPENAI_API_KEY = "sk-..."
```

## Try the router

```powershell
python -m router "Plan the architecture for a multi-tenant SaaS app"
python -m router                      # interactive: type messages one per line
python -m router --json input.json    # the full input object from PLAN.md
python -m router --models my_models.json "Fix the typo in the README"
```

Example output:

```json
{
  "tier": 4,
  "model": "claude-fable-5-2",
  "confidence": 0.9143,
  "model_tier": 4,
  "low_confidence": false,
  "method": "embedding_lr",
  "probabilities": {"1": 0.0064, "2": 0.0145, "3": 0.0648, "4": 0.9143}
}
```

- `tier`, `model` and `confidence` are the outputs in the plan. `confidence` is the probability of the top tier.
- `model_tier` is the tier of the chosen model. It differs from `tier` when the list has no model on that tier (the router then uses the nearest tier above).
- `low_confidence` is true when confidence was below 0.5 and the router took the higher of the top two tiers.
- `method` shows which model answered: `embedding_lr`, `tfidf_lr` (fallback when embeddings fail) or `default` (tier 2 when both fail).

From Python:

```python
from router import choose_model
choose_model({"message": "Add a --verbose flag", "role": "user",
              "models": [{"model": "claude-haiku-5-5", "tier": 1}, {"model": "claude-sonnet-5-5", "tier": 2}]})
```

## Rebuild, retrain, test

```powershell
python -m router.build_dataset            # data/raw/*.txt  ->  data/messages.jsonl (+ splits)
python -m router.experiments              # E1-E5 on the validation split -> models/experiments.md
python -m router.train                    # tune, evaluate, save models + models/report.md
python -m router.train --embedder openai  # once OPENAI_API_KEY is set (E1, the plan's main setup)
python -m pytest -q
```

Retraining with a different embedder replaces `models/embedding_lr.joblib`. The router always uses the embedder the saved model was trained with.

## Layout

| Path | What it is |
|---|---|
| `data/raw/tier1.txt` … `tier4.txt` | Hand-written first messages, one per line, labelled by file |
| `data/raw/contrast_pairs.txt` | 40 groups of the same topic at different tiers |
| `data/messages.jsonl` | Built dataset: `id, message, tier, source, label_method, group, split` |
| `router/embed.py` | `openai`, `local` and `auto` embedders + on-disk vector cache |
| `router/features.py` | Message → matrix for each experiment variant (shared by training and routing) |
| `router/router.py` | `choose_model`, input validation, low-confidence rule, tier → model mapping, fallbacks |
| `router/train.py`, `evaluate.py`, `baselines.py`, `experiments.py` | Training, metrics, baselines, E1-E5 |
| `models/` | `embedding_lr.joblib`, `tfidf_lr.joblib`, `report.md/json`, `experiments.md` |
| `tests/test_router.py` | 27 tests: validation, mapping, low-confidence rule, fallbacks, end-to-end, dataset checks |

## Adding data

Add lines to `data/raw/tier<N>.txt` (or a new group to `contrast_pairs.txt`), then run `build_dataset` and `train` again. Use `\n` for line breaks inside a message. Rebuilding can reshuffle the splits, so compare results only between runs on the same dataset.

## Known limits

- The dataset is synthetic: Claude wrote and labelled all 773 messages using the rubric. It hasn't been spot-checked by hand yet.
- On this data, TF-IDF + LR scores slightly higher than the embedding model (see PLAN.md, "Results"). Real messages are needed to settle which is better.
- Security: the router validates its input and truncates messages to 20,000 characters. Rate limiting and API key handling belong to the app that calls it.
