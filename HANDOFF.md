**Status: in progress** (updated 2026-12-03)

**Goal:** Guide David through building Option 8 (multi-head encoder → ordinal LR router) in `build/options/option-8/`. Claude teaches and reviews; **David writes the code**.

**Read first, in this order:** this file, then all of `build/options/option-8/GUIDE.md` (teaching rules, **lesson format**, **teaching style David likes**, stage roadmap). The design is in `build/BUILD-ROUTER-MODEL.md` under "Option 8". David disliked an earlier handed-off session that didn't teach enough and left him unclear what to do, so the style matters as much as the content.

**Done** (paths relative to `build/options/option-8/`)
- Stages 0 and 1, ticked in `GUIDE.md`.
- `router8/data.py` (`DATA_PATH`, `load_rows`, `rows_in_split`), `features.py` (`message_features` → `word_n`, `has_code_block`, `has_question`; `build_table` → `X, y`), `metrics.py` (accuracy, MAE, under/over-routing), `router.py` (`MODEL_NAMES`, loads the LR model, `route()` is real).
- 2a, 2b, 2c complete: `scripts/train_lr.py` → `models/lr_features.joblib`.
- 2d started: `scripts/train_ordinal.py` (`mord.LogisticAT`) → `models/ordinal_features.joblib`. `mord==0.7` installed and in `requirements.txt`.
- `pytest`: 13 passing.

**Val results** (test split still unopened)

| | LR | ordinal | always tier 1 |
|---|---|---|---|
| accuracy | 0.545 | 0.518 | 0.304 |
| MAE | 0.625 | 0.589 | 1.330 |
| under-routing | 0.348 | 0.259 | 0.696 |
| over-routing | 0.107 | 0.223 | 0.000 |

David chose under-routing as the main metric with a limit on over-routing. Claude proposed the limit of 0.25; he hasn't objected or explicitly confirmed it.

**In progress: 2d cost knob.** David has just understood the threshold idea (after three explanations; the slider widget did it). Rule: start at tier 1 and go up for each `P(tier >= k)` above the threshold; same as "the tier where the cumulative probability first reaches 1 - threshold".
- Open check he was asked: probabilities [0.5, 0.3, 0.1, 0.1] at threshold 0.15 → which tier? (3)
- Then, tests first: `tests/test_policy.py` calls `pick_tier([0.5,0.3,0.1,0.1], t)` for t = 0.6, 0.4, 0.15, 0.05 expecting 1, 2, 3, 4. Then `router8/policy.py`: `tier = 1`; for k in 1, 2, 3: if `sum(probs[k:]) > threshold`, add 1. Not started (no files yet).
- After that: try several thresholds on val, pick the lowest under-routing within the over-routing limit; switch `route()` to the ordinal model + `pick_tier`; then 2e (NVIDIA classifier) and 2f.

**Gotchas**
- mord needs `np.array` for X and y (also the one-row table in `route()`); a list gives `'list' object has no attribute 'min'`. Its `OptimizeWarning` is harmless.
- mord's `predict` is not always the argmax of `predict_proba` (29 of 112 val rows). After switching, `route()` confidence should be `probs[tier - 1]`, not `max(probs)`.
- Run with `build/options/option-8/.venv/Scripts/python.exe` (`pytest.exe` beside it) from `option-8/`. The repo-root `.venv` is deleted; VS Code once auto-activated it.
- His terminal is Windows PowerShell 5.1 (`>` writes UTF-16).
- Intel Arc iGPU, no CUDA (Stage 4 goes on Colab). PyTorch in a OneDrive folder needs handling before 2e.
- Work in the main checkout on `main`, not a worktree.

**Not done yet / for later**
- Confusion matrix (listed under 2b, never taught); calibration (2f).
- `route("")` returns tier 1 with high confidence: input validation. A missing model file crashes the import: fallback. Option README with run steps (Stage 7).
- `scratch.py`, `try_it.py` are throwaways, not committed.
- `docs/Claude/LEARNING-ENCODERS-VS-DECODERS.md` waits for David's notes. `CLAUDE.md` still mentions a shared root `.venv` (asked once, no answer).

**Git:** David commits himself. Nothing is pushed. At the time of writing, `HANDOFF.md`, `GUIDE.md`, `requirements.txt`, `scripts/train_ordinal.py` and `models/ordinal_features.joblib` were uncommitted.
