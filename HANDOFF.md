**Status: in progress** (updated 2026-12-03)

**Goal:** Guide David through building Option 8 (multi-head encoder → ordinal LR router) in `build/options/option-8/`. Claude teaches and reviews; **David writes the code**. Teach ML concepts at each step, and Python project skills on the side.

**Read first:** `build/options/option-8/GUIDE.md` (teaching rules, stage roadmap, Python-skills table). The design is in `build/BUILD-ROUTER-MODEL.md` under "Option 8".

**Done** (paths relative to `build/options/option-8/`)
- Stage 0 (setup) and Stage 1 (data, labels, leakage, stratification), both ticked in `GUIDE.md`.
- `router8/router.py`: `RouteResult` and a fake `route()`. `router8/data.py`: `DATA_PATH`, `load_rows`, `rows_in_split`.
- `router8/features.py`: `message_features` → `word_n`, `has_code_block`, `has_question` (weak on purpose, the floor to beat).
- `router8/metrics.py`: `accuracy`, `mean_abs_error`, `under_routing_rate`, `over_routing_rate`.
- `scripts/explore_data.py`; `pyproject.toml` (editable install); `data/messages.jsonl` + `data/RUBRIC.md` (773 rows, 549/112/112, 0 leaky groups, copied from the Option 2 commit 21ad709).
- `pytest`: 10 passing (2026-12-03).

**In progress: Step 2c-2 (assigned, not started; reminded David again on 2026-12-03, work happens in the main checkout on `main`)**
David writes, tests first:
1. `tests/test_features.py`: `build_table([{"message": "What is git?", "tier": 1}])` returns `([[3, 0, 1]], [1])`.
2. A second test: on the train rows, `X` and `y` have 549 entries and each row of `X` has 3 numbers.
3. `build_table(rows) -> (X, y)` in `router8/features.py`.

Already taught with a worked example: `X`/`y`, `list(features.values())`, returning two values and unpacking them.

Then: 2c logistic regression (scikit-learn, train on `train`, score on `val` with the four metrics, compare with "always tier 1", save with `joblib`) → 2d `mord.LogisticAT` → 2e NVIDIA classifier → 2f compare. The `test` split stays unopened until Stage 6.

**How the sessions go**
- David says "check it" or "done": read his files and run them yourself before commenting.
- Run with `build/options/option-8/.venv/Scripts/python.exe` (and `pytest.exe` beside it), from `option-8/`.
- "Too hard" or "confused" means the step was too big: split it, with a worked example in an unrelated setting.

**Gotchas**
- Two environments are both named `.venv` (repo root and `option-8/`). David once installed into the wrong one; check `python -c "import sys; print(sys.prefix)"`.
- His terminal is Windows PowerShell 5.1: `>` writes UTF-16.
- Intel Arc iGPU, no CUDA: the Stage 4 fine-tune goes on free Colab (older Python is possible there). Large venvs inside OneDrive will need handling before installing PyTorch (2e).
- `mord` 0.7 was tested with the pinned versions (works, harmless `OptimizeWarning`) but is not installed in his venv yet.
- `scratch.py` and `try_it.py` are David's throwaways and are not committed.
- `docs/Claude/LEARNING-ENCODERS-VS-DECODERS.md` is waiting for David's `(**david:** ...)` notes.

**Open questions (David)**
- The untracked `requirements.txt` at the repo root looks like a `pip freeze` of the old root environment. Delete it?
- Uncommitted and left alone: edits to `CLAUDE.md`, `PLAN.md`, `build/BUILD-ROUTER-MODEL.md`, `docs/Claude/`, and the deletion of `build/options/option-x-embedding-and-LR/`. Commit them?
