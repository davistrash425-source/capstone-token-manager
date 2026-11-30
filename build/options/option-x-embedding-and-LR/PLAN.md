**Claude:** I wrote this whole file from our conversation on 2026-11-30. None of it is David's text yet, so edit, cut or replace anything. It's the build plan for Option 2 in [BUILD-ROUTER-MODEL.md](../../BUILD-ROUTER-MODEL.md) (embedding model + logistic regression).\

# Option: Embedding + Logistic Regression

## Goal

Build a model router that reads a user message and returns a tier (1 to 4), the matching model from the input list, and a confidence score from 0 to 1. It runs on the first user message of a session to set the model. The context manager's model check (Stage 3 in `PLAN.md`) also uses it mid-session.

## How it works

```
message ──► embedding model ──► vector (~1,500 numbers) ──► logistic regression ──► tier probabilities
                                                                                          │
                                       input model list ──► tier → model mapping ◄────────┘
                                                                     │
                                                                     ▼
                                                     { tier, model, confidence }
```

1. **Embed:** an embedding model turns the message into a fixed-length list of numbers that capture its meaning. Messages that mean similar things get similar numbers, even when they share no words.
2. **Classify:** a logistic regression (LR) trained on those vectors gives a probability for each tier. The tier with the highest probability wins, and that probability is the confidence.
3. **Map:** plain Python matches the predicted tier to a model in the input list. The model list is **not** an input to the LR, so the router works with any list of models without retraining.

## Input and output

```json
"input": {
    "message": "Plan a development of a full web app",
    "role": "user",
    "models": [
        { "model": "claude-haiku-5-5",  "tier": 1 },
        { "model": "claude-sonnet-5-5", "tier": 2 },
        { "model": "claude-opus-5-5",   "tier": 3 },
        { "model": "claude-fable-5-2",  "tier": 4 }
    ]
}
"output": {
    "tier": 3,
    "model": "claude-opus-5-5",
    "confidence": 0.89
}
```

## Decisions

| Decision | Choice for now | Why |
|---|---|---|
| Embedding model | OpenAI `text-embedding-3-small` | Recommended by the instructor; strong quality; very cheap |
| Swappability | The embedding step is one function, `embed(texts) -> vectors` | So a local model (e.g. `bge-small`, `all-MiniLM-L6-v2`) can be tested against it |
| What gets embedded | The whole message, as one embedding | Most first messages are short; chunking is a later experiment |
| Classifier | scikit-learn `LogisticRegression`, 4 classes, `class_weight="balanced"` | Small, fast, gives real probabilities |
| Low-confidence rule | If confidence < 0.5, pick the higher of the top two tiers | Routing too high wastes money; routing too low fails the task |
| Missing tier in model list | Use the nearest tier above; if there is none, the highest available | Prefer a model that can do the task |
| Embedding API down | Fall back to a default tier (2) or the TF-IDF + LR model (Option 1) | The router must always return something |

## Labelling rubric (draft)

This is the most important part. The model can only be as good as these labels. Example tasks from Claude Code, Codex and OpenCode:

| Tier | Example model | What belongs here | Examples |
|---|---|---|---|
| 1 | Haiku | Lookups, explanations of small snippets, one-line edits, renames, typos, a single shell command | "What does `git rebase` do?", "Fix the typo in the README title" |
| 2 | Sonnet | One clear feature or bug fix in one or two files, writing tests, routine refactors | "Add a `--verbose` flag to the CLI", "Write unit tests for `parse_date`" |
| 3 | Opus | Multi-file features, bugs with an unclear cause, design inside an existing system, performance work | "Users get logged out randomly, find out why", "Add caching to the API layer" |
| 4 | Fable | New systems from scratch, large migrations, open-ended planning, security-critical design | "Plan the architecture for a multi-tenant SaaS app", "Migrate the monolith to services" |

Rule of thumb: **label with the cheapest tier that would very likely do the task well.**

## Dataset

- **Size:** 500 to 2,000 labelled first messages to start.
- **Sources:**
  1. Realistic coding-agent first messages: written by hand, from my own sessions, and LLM-generated to fill gaps.
  2. **Contrast pairs:** same topic, different difficulty (e.g. "fix a typo in my React app" vs "design a React app"). Embeddings mostly capture *topic*, so these pairs force the LR to learn *difficulty*.
- **Labelling:** a strong LLM labels every message using the rubric above. I spot-check a random sample by hand and fix the rubric where we disagree. If budget allows, check a subset with "cheapest model that succeeds": run the message on each tier and see which is the lowest that passes.
- **Balance:** roughly even across the 4 tiers, or at least no tier under ~15%.
- **Split:** 70% train, 15% validation, 15% test. The test set is not touched until the final comparison.
- **Format:** one JSONL file, one row per message: `{"id", "message", "tier", "source", "label_method"}`.

## Steps

1. [x] Finalise the labelling rubric. (v1 in [data/RUBRIC.md](data/RUBRIC.md))
2. [x] Collect and generate messages, including contrast pairs. (773 messages, 40 contrast groups)
3. [ ] Label them and spot-check by hand. (Labelled by Claude; **the hand spot-check is still to do**)
4. [x] Embed every message once and save the vectors to a file (so training never calls the API again).
5. [x] Train the LR and tune its regularisation `C` with cross-validation on the training set.
6. [x] Evaluate on the validation set against the baselines (below).
7. [x] Run the experiments (below) and keep the best setup. (E2 to E5 done; E1 needs an OpenAI key)
8. [x] Final score on the test set.
9. [x] Wrap it in a `choose_model(input) -> output` function with the mapping, low-confidence rule and fallback.
10. [x] Save the trained model to a file for the app to load.

**Claude:** Steps 1, 2 and 4 to 10 were done on 2026-11-30. How to run everything is in [README.md](README.md), and the results are in "Results" below.\

## Evaluation

- **Metrics:** accuracy, macro-F1, and a confusion matrix.
- **Under-routing rate:** how often it picks a tier that is too weak. This matters most, because the task fails.
- **Over-routing rate:** how often it picks a tier that is too strong. This wastes money.
- **Calibration:** when it says 0.8 confidence, is it right about 80% of the time? Check with a reliability plot. Use `CalibratedClassifierCV` if it's off.
- **Baselines to beat:**
  - Always tier 2.
  - A keyword rule (e.g. "plan", "architecture", "migrate" → tier 4; "typo", "rename" → tier 1).
  - TF-IDF + LR (Option 1).

## Experiments

Embeddings are cached, so each experiment is cheap to run.

| # | Experiment | Question it answers |
|---|---|---|
| E1 | Whole-message embedding with `text-embedding-3-small` | Main setup |
| E2 | Same, with a local embedding model | Is a free, offline model good enough? |
| E3 | Whole embedding + max-pooled chunk embeddings, side by side | Does chunking help on long messages? Only worth it if many messages are long |
| E4 | Embed the instruction and any pasted code or logs separately | Does pasted content drown out the actual request? |
| E5 | Add a few simple features (length, has code, number of files mentioned) | Do they help separate difficulty from topic? |

## Risks

- **Topic, not difficulty:** embeddings group messages by subject, so an easy and a hard React task can look alike. The mitigations are contrast pairs, E5 and checking the confusion matrix.
- **Label quality:** if the rubric is vague, the model learns noise. The mitigations are the hand spot-checks and rewriting the rubric.
- **Short or vague messages** ("continue", "fix the failing test") carry almost no signal. The low-confidence rule covers these.
- **API dependency:** network delay, an API key to keep secret on the server, and outages. The mitigation is the fallback.
- **Overfitting:** ~1,500 inputs with a few hundred examples is easy to memorise. The mitigations are regularisation (`C`), cross-validation and a held-out test set.

## Results (first run, 2026-11-30)

**Claude:** These results use the local embedder (`bge-small-en-v1.5`), because there's no OpenAI key on this machine. The full numbers are in [models/report.md](models/report.md) and [models/experiments.md](models/experiments.md).\
**Claude:** Test set results (112 messages, never used before the final run):\

| Model | Accuracy | Macro-F1 | Under-routing | Over-routing |
|---|---|---|---|---|
| Always tier 2 | 0.26 | 0.10 | 0.44 | 0.30 |
| Keyword rule | 0.76 | 0.75 | 0.16 | 0.08 |
| TF-IDF + LR (Option 1) | 0.89 | 0.90 | 0.05 | 0.06 |
| Embedding + LR | 0.86 | 0.86 | 0.06 | 0.08 |
| Embedding + LR + low-confidence rule (what the router returns) | 0.87 | 0.87 | 0.05 | 0.09 |

**Claude:** What this means:\
**Claude:** 1. The router clearly beats "always tier 2" and the keyword rule. It never under-routes by 2 or more tiers on the test set once the low-confidence rule is applied.\
**Claude:** 2. **TF-IDF + LR does slightly better than the embedding model on this data.** I think the reason is that I wrote all 773 messages and labels myself, so each tier has typical wording ("What is…", "Design…", "from scratch"), which word counts pick up easily. Real messages will be messier. The first real test of embeddings vs TF-IDF is to label a set of your own real first messages and score both on it.\
**Claude:** 3. E3 to E5 (chunking, splitting out pasted code, structural features) were all within 1 message of the plain setup on validation, so the router keeps the simplest one (`whole`). E5 had the lowest under-routing (0.054), so it's worth retesting on real data.\
**Claude:** 4. Calibration is fair (ECE 0.09 on test), and `CalibratedClassifierCV` made it worse on validation, so it's off. Predictions above 0.8 confidence were all correct on test.\
**Claude:** 5. The dataset is synthetic and has a single labeller (me). The hand spot-check (step 3) is the most useful next step.\

## Open questions

- Is 4 tiers right, or should it be 3?
- Which LLM labels the data, and how much is the labelling budget?
- Should the plan be measured only on Claude models, or also on Codex/OpenAI tiers?
- What under-routing rate is acceptable?
