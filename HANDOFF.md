**Status: in progress** (updated 2026-12-07)

**Goal:** Guide David through building Option 8 (multi-head encoder → ordinal LR router) in `build/options/option-8/`. Claude teaches and reviews; **David writes all the code**.

**Read first, in this order:** this file, then all of `build/options/option-8/GUIDE.md` (teaching rules, **lesson format**, **teaching style David likes**, stage roadmap). Keep text short and visual; long reading overwhelms him. One PowerShell command per code block. Tests first. When a step is too big, split it into 3 tiny runnable pieces (this worked twice today).

**Done** (paths relative to `build/options/option-8/`)
- Stages 0, 1 and 2a to 2e. 26 tests pass (about 12 s, loads the NVIDIA model).
- Router: `mord.LogisticAT` on 9 features, 6 NVIDIA scores (`router8/nvidia_features.py`, cached in `data/nvidia_features.jsonl`) then 3 hand-made, in that order. `route()` loads `models/ordinal_combined.joblib`, `THRESHOLD = 0.40`.
- 2f confusion matrix: `confusion_matrix(y_true, y_pred)` in `router8/metrics.py` (4x4 list of lists, rows = true tier), two tests in `tests/test_metrics.py`, `scripts/confusion_val.py`.
- 2f calibration code: `scripts/calibration_val.py` runs and matches Claude's dry run.

**Val results** (112 msgs, test split UNOPENED until Stage 6)

| model | threshold | under | over |
|---|---|---|---|
| hand-made | 0.45 | 0.250 | 0.223 |
| NVIDIA only | 0.45 | 0.241 | 0.259 |
| combined | 0.40 | 0.161 | 0.232 |
| combined | 0.45 | 0.188 | 0.188 |

Main metric is under-routing, with over-routing capped at 0.25.

Combined at 0.40, confusion matrix rows (true tier 1 to 4): `[23,9,2,0] [1,19,10,0] [0,4,16,5] [0,2,11,10]`. Under-routing per true tier: 0/34, 1/30, 4/25, **13/23 (tier 4, 57%)**. This is the main 2f finding; David worked it out himself after one wrong try.

Calibration (confidence = `probs[tier - 1]`): high (>= 0.55) n=34, avg conf 0.864, accuracy 0.912; mid n=29, 0.471, 0.517; low (<= 0.45) n=49, 0.360, 0.449. Roughly calibrated, slightly under-confident.

**In progress:** 2f experiment 2, piece A. Experiment 1 is DONE (2026-12-07): his numbers match the dry run and he concluded the prefix does not help, so no prefix. Leftovers he was told about: `build_nvidia_features_prefix.py` did not skip `test` rows (773 rows written; harmless since `exp_prefix.py` only reads train/val, but the spec said skip); unused `MODEL_PATH` and `import joblib` in `exp_prefix.py`. `models/ordinal_combined.joblib` verified unchanged in behaviour. Commit `2acf6f0` ("stuff") only has `metrics.py`; still uncommitted: `tests/test_metrics.py`, four scripts, two models, `data/nvidia_features_prefix.jsonl` (his call whether to keep).
Experiment 2 = add the 12 task_type probabilities (head_0, softmax, names in `config.json` `task_type_map`) as features 10 to 21. Claude's dry run (val under/over, 21 features): 0.35 → 0.107/0.304, 0.40 → **0.125/0.241**, 0.45 → 0.170/0.205, 0.50 → 0.179/0.170. Train rates are close to val (0.40 → 0.124/0.255), so no sign of overfitting. That is 4 fewer under-routed and 1 more over-routed than the 9-feature model at 0.40: a real but modest gain, still under the 0.25 cap. Split into pieces: **A (assigned now)** test first, then `nvidia_task_probs(text)` in `router8/nvidia_features.py` returning a dict of 12 name → probability (sum 1; for "fix the race condition" the top is Open QA 0.349, then Other 0.241, Classification 0.130); B cache them to `data/nvidia_task_probs.jsonl` (train and val only); C `scripts/exp_task_probs.py` (no model saving) and the keep/drop decision, which he makes.
Earlier note on experiment 1 follows. Calibration checkpoint passed (he said "about right, yes"; Claude added: slightly under-confident, and only 34 of 112 are high). Assigned: (1) `scripts/build_nvidia_features_prefix.py`, a copy of `build_nvidia_features.py` that writes `data/nvidia_features_prefix.jsonl`, skips `test` rows and passes `"Prompt: " + row["message"]` (about 2 min, 661 rows); (2) `scripts/exp_prefix.py`, a copy of `train_ordinal_combined.py` reading the new file, with the `joblib.dump` lines REMOVED so `models/ordinal_combined.joblib` is not overwritten. Claude's dry run (val, under/over): no prefix 0.35 → 0.134/0.321, 0.40 → 0.161/0.232, 0.45 → 0.188/0.188, 0.50 → 0.205/0.161; prefix 0.35 → 0.152/0.277, 0.40 → 0.170/0.241, 0.45 → 0.205/0.214, 0.50 → 0.214/0.179. Prefix is a hair worse (1 or 2 messages, within noise), so keep no prefix. He must say that in his own words. Optional tidy-ups in `scripts/calibration_val.py`: unused `confusion_matrix` import; repeated block. **Next:** experiment 2, the 12 task_type probabilities as extra features (val only). Then the 2f write-up and tick Stage 2 in `GUIDE.md`.

**Open questions (waiting on David)**
- Nothing committed since `baba6b2`. Uncommitted: `router8/metrics.py`, `tests/test_metrics.py`, `scripts/confusion_val.py`, `scripts/calibration_val.py`, `models/ordinal_combined.joblib`, `models/ordinal_nvidia_features.joblib` (`route()` needs the first, so a fresh clone crashes on import).
- `main` is 6 commits ahead of `origin/main`, nothing pushed.

**Gotchas**
- mord needs `np.array` for X and y. Its `OptimizeWarning` is harmless. Its `predict` is not always the argmax of `predict_proba`; confidence is `probs[tier - 1]`.
- Always `build/options/option-8/.venv/Scripts/python.exe` and `pytest.exe`, run from `option-8/`. Set `PYTHONUTF8=1` if output is redirected. His terminal is Windows PowerShell 5.1.
- Work in the main checkout on `main` (HANDOFF.md can't be edited from a worktree).
- Only amend unpushed commits. David commits himself.
- Untracked practice files are not for the repo: `scratch.py`, `try_it.py`, `scripts/try_*.py`, `scripts/inspect_weights.py`.
- Intel Arc iGPU, no CUDA (Stage 4 goes on Colab).
- David asked whether encoder + LR could be trained as one model. Answer given: yes (end-to-end / CORAL head, or a joint concept bottleneck); build the separate version first and compare in Stage 6.

**Later, in order**
1. Robustness: `route("")` returns a confident tier 1/2 (input validation); messages over 512 tokens need truncation in `nvidia_features`; missing model file crashes import (fallback); `snapshot_download` at import needs an offline fallback; duplicate `print_metrics` in `scripts/train_ordinal.py`; unused `import json` in `scripts/tune_threshold.py`; progress f-string with no `print` in `scripts/build_nvidia_features.py`.
2. Stages 3 to 7 per `GUIDE.md`.
