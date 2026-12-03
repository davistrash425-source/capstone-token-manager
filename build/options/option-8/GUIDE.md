# Option 8 build guide

Claude is the guide for this build. David writes the code. Each stage has the concepts to learn, a task, a checkpoint, and a review before the next stage. The design being built is in `build/BUILD-ROUTER-MODEL.md` under "Option 8".

**Target design:** message → multi-head encoder (about 12 rubric fields) → ordinal logistic regression → tier + confidence. Stage 2 is a cheap version of the same idea so we learn the pieces before training our own encoder.

## How we work

1. Claude explains the concepts for the stage, using this project's data as the example.
2. Claude gives a spec (inputs, outputs, how to check it) and hints. David writes the code.
3. David runs it and brings the output or the code. Claude reviews it and asks what the numbers mean.
4. When David can explain the checkpoint in his own words, the stage is done and gets ticked here.

## Teaching rules (Claude reads these every session)

Added after David found Stage 0 Task 4 too hard: it asked for a dataclass, type hints, a function, an import and a pytest test at once, and he had learned none of them yet. The fix is a rule: **never assign code that uses a concept David hasn't seen worked through.**

1. **One new idea per task.** A task that needs two or more unfamiliar things gets split into steps. If I find myself listing "a dataclass and type hints and a test", it's too big.
2. **I do, we do, you do.** For each new concept: (a) I show a small worked example in an unrelated setting (not the project's code), with the lines explained; (b) David changes or extends my example and runs it; (c) only then does he write the real thing for the project.
3. **Check prerequisites before assigning.** List what a task needs. For each item, ask: has David seen it worked through already? If not, it gets its own step first.
4. **Make the first step small and runnable.** Something that works in a minute, such as a three-line function, before building up to the real version.
5. **Name the error before it happens.** If a step commonly fails in a predictable way (import errors, wrong folder, encoding), say what the error looks like and what it means, so it isn't scary.
6. **Hints come in levels.** If David is stuck: first a question, then a pointer to the concept, then the shape of the code with blanks, and only then the line itself. He asks for the next level; I don't jump to the answer.
7. **Checkpoint in his own words.** If he can only copy a result, the stage isn't done.
8. **When he says "too hard", that is the plan's fault, not his.** Re-split the task, and add the missing lesson.

### Lesson format (added 2026-12-03)

David tried a session whose teaching he didn't like: it **didn't teach enough** and left him **unclear what to do**. Every new step has these two parts, under these headings, in this order:

**Learn**
- What the idea is, in plain words.
- Why this project needs it, and where it sits in the pipeline (what came before, what uses it next).
- How it works, traced through a small example with real values going in and coming out.
- The mistake people usually make with it.

**Do**
- Numbered actions, each naming the exact file, what to write there (function name, inputs, output) and the command to run.
- The output to expect, including which failures are expected.
- "Done when:" one line.

Teach fully in **Learn**; keep **Do** short and unambiguous, with no explanation mixed into it. Quizzes don't replace teaching, and a skeleton with blanks doesn't replace saying what the task is.

### Teaching style David likes (added 2026-12-03, follow this closely)

**Voice**
- Plain words, short sentences, friendly and direct. Teach properly, but every line should earn its place.
- Answer his question first, straight, then add context. His "why" and "what about" questions are good ones.
- If a step confused him, say it was the explanation or the step size, not him.
- Be honest: name silent bugs, and push back when a conclusion is wrong or incomplete (for example choosing a model by accuracy alone), with the numbers.

**When he says "check it" or "done"**
1. Read his files and run them and the tests yourself. Never judge from memory.
2. Say what is right, specifically. Then each problem: the line, why it happens, what the error or wrong number means.
3. Give the next Learn / Do, or one clear next action.

**When he is confused or asks to re-explain**
- Explain it a different way, not the same words again: smaller, more concrete, with real values.
- Use "what you wrote" beside "what you want", step-by-step tables, `message -> features -> model` arrows.
- Go visual (ASCII picture or an interactive widget). A threshold slider widget is what made the cost knob click.

**Examples**
- New Python syntax: a tiny example in an unrelated setting, so it isn't the answer.
- ML ideas: trace them with this project's own messages and numbers.

**What he doesn't want**
- Claude writing his code. Claude only does plumbing he doesn't need to learn (such as copying data), and says so.
- A long lesson with no clear task, a quiz in place of teaching, or a skeleton in place of saying what to do.

**Git:** David makes his own commits. Explain the commands; don't commit for him unless he asks.

**Before assigning a step that uses a new library**, dry-run it in the scratchpad (not his venv) to find the traps first.

**Python project skills are taught on the side.** David knows basic Python but hasn't built a real project. These come up as the build needs them, with a short explanation of what it is and why, not as a separate topic:

| Skill | Where it first comes up |
|---|---|
| Virtual environments (`venv`), activating, `pip install` | Stage 0 |
| `requirements.txt` and pinning versions | Stage 0 |
| Project layout, packages and `__init__.py`, imports | Stage 0 |
| Running scripts vs modules (`python script.py` vs `python -m pkg.mod`), `if __name__ == "__main__"` | Stage 1 |
| Config files and constants, paths with `pathlib` | Stage 1 |
| Reading and writing JSONL/CSV, type hints, docstrings | Stage 1 |
| `.gitignore` for data, models and the venv | Stage 2 |
| Reproducibility: random seeds, saving and loading models (`joblib`) | Stage 2 |
| Testing with `pytest` | Stage 2 onwards |
| Notebooks vs scripts, moving code between Colab and the repo | Stage 4 |
| Command-line arguments (`argparse`), logging | Stage 4 |
| Packaging a clean public interface (`route()`), README run steps | Stage 7 |

## Compute

This machine is a Windows laptop with 31.5 GB RAM and an Intel Arc GPU, which has no CUDA support. Stages 0 to 3 and 5 to 7 run fine on CPU. Fine-tuning the encoder (stage 4) should run on a free Google Colab T4. The final model runs on CPU.

## Stages

- [x] **Stage 0: Setup and the shape of the problem.** Folder layout, environment, how the router gets used (message in, tier and confidence out). *Concepts:* supervised learning, features vs labels, classification vs ordinal regression vs regression, train/validation/test splits.
- [x] **Stage 1: Data and labels.** Decide where the training messages and tier labels come from (open: reuse the Option 2 dataset or build a new one). *Concepts:* label quality, class imbalance, data leakage, why the test set stays untouched.
- [ ] **Stage 2: Cheap baseline.** The goal is NVIDIA's prompt-complexity classifier feeding `mord.LogisticAT` (no training of our own). Because David needs logistic regression, ordinal regression and the metrics first, and "features" was the least clear idea at the Stage 0 checkpoint, Stage 2 is split into sub-steps that start with cheap hand-made features:
  - **2a. Hand-made features.** Compute a few numbers per message in code (word count, has a code block, number of file paths). *Concepts:* feature extraction, turning text into a table of numbers (rows x columns), numpy arrays.
  - **2b. Metrics first.** Accuracy, mean absolute error in tiers, under-routing rate, confusion matrix, on made-up predictions. *Concepts:* why accuracy isn't enough, why errors in an ordered label are different. Includes a "always predict tier 1" baseline.
  - **2c. Logistic regression.** Train scikit-learn `LogisticRegression` on the 2a features, evaluate on val. *Concepts:* fitting, probabilities, regularisation, over/underfitting, train vs val score. Save/load with `joblib`.
  - **2d. Ordinal LR.** Swap in `mord.LogisticAT` (checked: it installs and runs with the pinned versions in `requirements.txt`; it shows a harmless `OptimizeWarning`). *Concepts:* cumulative logit, cut-points, `P(tier >= k)` as a cost knob.
  - **2e. NVIDIA classifier features.** Install PyTorch and transformers, load `nvidia/prompt-task-and-complexity-classifier`, use its outputs as features. *Concepts:* pretrained models, inference, CPU vs GPU, the OneDrive-and-big-venv problem.
  - **2f. Compare and write up.** Hand-made vs NVIDIA features, multinomial vs ordinal, all on the val split. Test split stays unopened until Stage 6. *Concepts:* baselines, calibration.
- [ ] **Stage 3: Rubric and teacher labels.** Write the 12-field rubric, have a strong model score the messages, check the teacher's consistency. *Concepts:* distillation, inter-annotator agreement (Cohen's kappa), prompt design for labelling.
- [ ] **Stage 4: Multi-head encoder.** Fine-tune DeBERTa-v3-small with one head per rubric field. *Concepts:* tokens and embeddings, transformers and encoders vs decoders, pretraining vs fine-tuning, the training loop (loss, gradients, optimiser, epochs, learning rate), multi-task learning, overfitting and early stopping.
- [ ] **Stage 5: Ordinal LR on honest features.** Cross-fit so the LR never sees encoder outputs on messages the encoder trained on. *Concepts:* k-fold cross-validation, train-test contamination, concept bottleneck models.
- [ ] **Stage 6: Comparisons and results.** Option 2 baseline vs encoder + multinomial LR vs encoder + ordinal LR vs a direct CORAL head, with and without `difficulty`. *Concepts:* ablation studies, reading a results table honestly.
- [ ] **Stage 7: Package the router.** ONNX export, the `route(message)` interface returning tier, model and confidence, tests. *Concepts:* model export and quantisation, latency measurement, unit-testing a model.

## Open decisions

- **Data source (stage 1): decided.** Reuse and extend the Option 2 dataset (773 messages with tier labels from Claude following `RUBRIC.md`, from git commit 21ad709). Copied to `data/messages.jsonl` and `data/RUBRIC.md`. In Stage 3 we add the rubric-field scores Option 8 needs, and we hand-check a sample of the tier labels. The old `split` and `group` columns stay, so Option 8 and Option 2 are tested on the same messages.
