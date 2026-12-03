# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project status

This is a solo capstone project (a token-efficiency agent) that is still in the **planning and research stage**. There's no production code yet. Draft code for each design option lives in that option's own folder under `build/options/<option>/` (with its own `README.md` holding setup, run and test commands), never at the repo root. The first one is `build/options/option-x-embedding-and-LR/`: a working router, its dataset, trained models and tests. A shared virtual environment is at `.venv/` in the repo root (Python 3.12). Once an option is chosen and code moves out of `build/options/`, put its setup and run commands here and in the README. The capstone requires a Python UI (Streamlit or Flask), deployed on Render, Railway or HuggingFace Spaces.

Remote: https://github.com/davistrash425-source/capstone-token-manager (branch `main`). The local folder is named `capstone-token-optimizer`, but the repo is `capstone-token-manager`.

## Key documents

- `PLAN.md` is the capstone planning document and the source of truth for the design. Everything in it is marked "subject to change".
- `docs/Instructions/Capstone_Planning_Doc_Requirements.pdf` lists the sections `PLAN.md` must cover. It must stay a single 1 to 2 page file covering: team and idea; problem, users and 2 to 3 user stories; architecture with a diagram; repo setup and run steps; a sprint plan with one owner per task; core development; code reviews; check-ins; reliability and fallbacks; UI; deployment; README contents; security (API keys, rate limiting, input validation); and testing. Several of these are still missing or marked TODO.
- `build/BUILD-<COMPONENT>.md` files hold the detailed research and progress for each component. `PLAN.md` only holds a summary and links to them. `BUILD-ROUTER-MODEL.md` is the only one so far.

## Architecture (as planned)

The problem being solved: users overspend by using models that are too strong for the task, and by keeping one long session instead of compacting or switching. V1 targets Claude Code, Codex and OpenCode. V2 would target the Claude and ChatGPT browser and desktop apps.

There are three components. The first two must work on their own, and the orchestrator combines them:

1. **Model router** takes a user message and a list of candidate models with tiers (for example Haiku = 1 up to Fable = 4). It returns a chosen tier and model plus a confidence score from 0 to 1. It runs on the **first** user message of a session (`user-message-number == 1`) to set the session's model. The design is not settled yet: `BUILD-ROUTER-MODEL.md` compares 7 options (logistic regression alone, embeddings + LR, an SLM + LR, and others). The instructor's advice was to train the LR on embeddings and to look into OpenAI embeddings.
2. **Context manager / session monitor** runs on every user message. It saves the message and then calls `score_session(messages)`, which scores **only the user messages** (assistant messages are stripped out). The score is 0 to 1, and higher means it is safer to switch sessions. Thresholds: ≤ 0.5 means stay in the session; 0.5 to 0.85 means switch and inject context; ≥ 0.85 means switch to a clean session because the topic is unrelated. (`PLAN.md` writes `>= 85`, but it means 0.85.) It also uses the model router mid-session (Stage 3, `checkModel(message, current_model)`): if the router confidently picks a different tier than the current model, it suggests switching models, and it uses the router to pick the model for a new session when it suggests a session switch. So the context manager depends on the router, but the router does not depend on it.
3. **Orchestrator** is started explicitly by the user. It routes itself to a model, writes a plan built for parallel work, and starts subagents, each routed through the model router. Each subagent runs the context manager and reports back to the orchestrator whenever its score calls for action.

The planned agent tools (`getUserMessage`, `getTokens`, `getMessageNumber`, `chooseModel`, `scoreSession`, `startOrchestration` and others) are listed in `PLAN.md` under "Agent Tools".

Sprint order: train the routing model, then the scoring model, then build the router, session monitor and orchestrator logic.

## Repo conventions

- **Label everything Claude writes in David's documents.** This covers `PLAN.md`, `README.md`, `build/` and `docs/`. Any text Claude adds must start with `**Claude:**` and end with a trailing backslash (a Markdown line break), exactly like this:

  ```
  **Claude:** blah blah blah...\
  ```

  Never present Claude's words as David's. Files Claude writes entirely by itself, such as `CLAUDE.md`, `HANDOFF.md` and learning docs (see below), don't need the label.

- `.gitattributes` marks PDFs and images as binary so Windows line-ending conversion can't corrupt them. Add a line there for any new binary type.

- **During planning and research, write doc edits directly in the local files, not in a worktree.** Edits to `PLAN.md`, `README.md`, `build/`, `docs/` and `CLAUDE.md` go straight into this folder (the main checkout on `main`), where David reads them in VS Code. Changes made in a worktree sit on a separate branch he can't see. David often has uncommitted edits in these files, so edit around them and never overwrite them.

## Learning docs

When David asks Claude to create a learning doc (a doc that teaches him a topic), follow this process:

1. **Write it.** Put it in `docs/Claude/` as `LEARNING-<TOPIC>.md`. Unless he says otherwise, keep it high level (he usually knows the basics), tailor the examples to this project, but keep the ideas general enough to apply elsewhere. Claude writes the whole file, so it doesn't need `**Claude:**` labels; say at the top that Claude wrote it.
2. **David annotates it.** He adds notes anywhere in the doc in this format:

   ```
   (**david:** ... )
   ```

   A note may be a question, or him stating what he thinks is right or what he understands.
3. **Claude reviews it** when he asks. Number every one of his notes in order through the doc, and replace each with his note plus Claude's answer, in place:

   ```
   (**#1 David:** ..., **Claude:** ...)
   ```

   Keep his words exactly as written. For a question, answer it. For a statement, say whether it's right, and correct or add to it if needed. Keep answers short and specific.
4. **Follow-ups.** David may ask follow-up questions in the doc or in a session, referring to notes by number (for example "#3"). Never renumber existing notes. New notes in later rounds continue from the highest number already in the doc. If a follow-up is about an existing note, answer it next to that note.
5. **Don't rewrite the body** during a review unless David asks. If an answer shows that the body was wrong or unclear, say so in the answer and offer to fix the body.
